"""one-launch mixed-precision GPTQ (g128) matvec, warp-per-row layout (standard fast
batch-1 decode design). Rows sorted by bit-width; per row, row-major bit planes:
  lo  int32 [N, K/16]  low 2 bits of codes (16 k / word)
  hi1 int32 [N3, K/32] bit 2 of 3-bit rows (32 k / word)
  hi2 int32 [N4, K/16] bits 2-3 of 4-bit rows
  scales fp16 [N, K/128], zeros uint8 [N, K/128], perm int32 [N] (sorted row -> output row)
One warp per row; lanes stride over words; x read through the read-only cache; warp reduce;
lane 0 writes out[b, perm[r]] directly (no zeroing, no atomics, no scatter pass)."""

import torch
from kernels.extensions import gptq


def _pack_rows(codes, bits_per, per_word):
    """codes [R, K] -> int32 [R, K/per_word] (row-major)"""
    R, K = codes.shape
    c = codes.to(torch.int64).view(R, K // per_word, per_word)
    w = (c << (torch.arange(per_word, device=codes.device) * bits_per)).sum(-1)
    w = torch.where(w >= 2**31, w - 2**32, w)
    return w.to(torch.int32).contiguous()


class FusedMixedLinear(torch.nn.Module):
    """parts: {b: (q uint8 [R_b,K], scale fp16 [R_b,K/128], zero uint8 [R_b,K/128], rows LongTensor [R_b])}"""

    def __init__(self, parts, K, Nout, device="cuda", wpb=4):
        super().__init__()
        if (
            not parts
            or K <= 0
            or K % 128
            or Nout <= 0
            or not 1 <= wpb <= 32
            or set(parts) - {2, 3, 4}
        ):
            raise ValueError("Expected positive g128 dimensions, 2/3/4-bit rows and 1–32 warps")
        qs, sc, zs, pm = [], [], [], []
        self.n = {2: 0, 3: 0, 4: 0}
        for b in (2, 3, 4):
            if b in parts:
                q, s, z, rows = parts[b]
                if (
                    q.shape != (len(rows), K)
                    or s.shape != (len(rows), K // 128)
                    or z.shape != s.shape
                ):
                    raise ValueError(f"Invalid {b}-bit group shapes")
                qs.append(q.to(device))
                sc.append(s.to(device))
                zs.append(z.to(device))
                pm.append(rows.to(device))
                self.n[b] = q.shape[0]
        q = torch.cat(qs)
        self.K, self.Nout = K, Nout
        n2, n3 = self.n[2], self.n[3]
        self.register_buffer("lo", _pack_rows(q & 3, 2, 16))
        e = torch.zeros(1, 1, dtype=torch.int32, device=device)
        self.register_buffer("hi1", _pack_rows((q[n2 : n2 + n3] >> 2) & 1, 1, 32) if n3 else e)
        self.register_buffer(
            "hi2", _pack_rows((q[n2 + n3 :] >> 2) & 3, 2, 16) if self.n[4] else e.clone()
        )
        self.register_buffer("scales", torch.cat(sc).half().contiguous())
        self.register_buffer("zeros", torch.cat(zs).to(torch.uint8).contiguous())
        self.register_buffer("perm", torch.cat(pm).to(torch.int32).contiguous())
        if not torch.equal(self.perm.sort().values, torch.arange(Nout, device=device)):
            raise ValueError("Output rows must form a permutation")
        self.wpb = wpb

    def weight_bytes(self):
        return sum(
            t.numel() * t.element_size()
            for t in (self.lo, self.hi1, self.hi2, self.scales, self.zeros, self.perm)
        )

    def forward(self, x):
        if x.shape[-1] != self.K or not x.is_cuda or x.device != self.lo.device:
            raise ValueError("Input must match the packed layer width and CUDA device")
        shp = x.shape
        x2 = x.reshape(-1, self.K).half().contiguous()
        M = x2.shape[0]
        if M == 0:
            return x2.new_empty((*shp[:-1], self.Nout))
        outs = []
        for i in range(0, M, 16):
            xc = x2[i : i + 16]
            m = xc.shape[0]
            # The CUDA template specializes for powers of two up to 16.
            Bp = 1 << (m - 1).bit_length()
            if Bp != m:
                xc = torch.cat([xc, xc.new_zeros(Bp - m, self.K)])
            out = torch.empty(Bp, self.Nout, dtype=torch.float16, device=x.device)
            gptq().mixmv(
                xc,
                out,
                self.lo,
                self.hi1,
                self.hi2,
                self.scales,
                self.zeros,
                self.perm,
                self.n[2],
                self.n[3],
                self.wpb,
            )
            outs.append(out[:m])
        y = outs[0] if len(outs) == 1 else torch.cat(outs)
        return y.reshape(*shp[:-1], self.Nout)
