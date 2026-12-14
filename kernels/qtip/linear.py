"""Batch-one QTIP inference with 16-row assignments in the stored basis.

The input and output transforms surround a single mixed matvec. Output
buffers are reused, so clone the result before the next call if needed.
"""

import torch
from kernels.extensions import qtip
from scripts import qtip_quant
from lib.utils import get_hadK

dev = "cuda"
_HADK = {}


def lookup_table():
    # The quantlut_sym table is shared by all three trellis rates.
    return qtip_quant.get_codebook(2, dev).tlut.to(dev, torch.float16).reshape(-1).contiguous()


def to_kernel_layout(packed16, m, n, K):
    """finetune.py transform (non-kernel int16 tiles -> kernel order); m multiple of 32."""
    return (
        packed16.view(torch.uint8)
        .view(-1, 2)
        .flip((-1,))
        .reshape(m // 32, 2, n // 32, 2, 32, K)
        .permute(0, 2, 4, 3, 1, 5)
        .flip((-1,))
        .contiguous()
        .flatten()
        .view(torch.int16)
        .reshape(packed16.shape)
    )


def hadk(n):
    if n not in _HADK:
        hk, K = get_hadK(n)
        if hk is None:
            _HADK[n] = (torch.empty(0, device=dev), torch.empty(0, device=dev), 1)
        else:
            hk = hk.float()
            _HADK[n] = (hk.T.contiguous().to(dev), hk.contiguous().to(dev), K)
    return _HADK[n]


class FusedQTIPLinear:
    def __init__(self, m, n, group_formats, packed_by_K, wscale_by_K, SU, SV, tlut, bits=(2, 3, 4)):
        self.m, self.n = m, n
        gf = torch.as_tensor(group_formats, device="cpu")
        if (m, n) not in {(4096, 4096), (1024, 4096), (4096, 12288), (12288, 4096)}:
            raise ValueError("Only Qwen3-8B decoder shapes are supported")
        if gf.shape != (m // 16,) or not ((gf >= 0) & (gf < 3)).all() or tuple(bits) != (2, 3, 4):
            raise ValueError("Expected one format index (0, 1 or 2) per 16 output rows")
        if SU.numel() != n or SV.numel() != m or tlut.numel() != 1024:
            raise ValueError("Expected one sign per column and row, and 512 lookup pairs")
        # Each warp group consumes two 16-row tiles. Pad odd groups and
        # assign their dummy outputs the sentinel -1 in the permutation.
        tpg = n // 16
        segs, perm, rowscale = {}, [], torch.empty(m, dtype=torch.float32)
        for fi, K in enumerate(bits):
            gs = (gf == fi).nonzero().flatten()
            ng = len(gs)
            ngp = ng + (ng % 2)
            if ng == 0:
                segs[K] = (torch.zeros(1, dtype=torch.int32, device=dev), 0)
                continue
            src = packed_by_K[K]
            sub = torch.zeros(ngp * tpg, 16 * K, dtype=torch.int16, device=src.device)
            sub[: ng * tpg] = src[
                (gs[:, None] * tpg + torch.arange(tpg)[None]).flatten().to(src.device)
            ]
            comp = (
                to_kernel_layout(sub, ngp * 16, n, K)
                .to(dev)
                .reshape(-1)
                .view(torch.int32)
                .contiguous()
            )
            segs[K] = (comp, ngp // 2)
            rows = (gs[:, None] * 16 + torch.arange(16)[None]).flatten()
            perm.append(rows)
            rowscale[rows] = float(wscale_by_K[K])
            if ngp > ng:
                perm.append(torch.full((16,), -1, dtype=torch.long))
        self.codes = [segs[K][0] for K in bits]
        self.pair_counts = [segs[K][1] for K in bits]
        self.perm = torch.cat(perm).to(torch.int32).to(dev).contiguous()
        self.rowscale = rowscale.to(dev)
        self.SU = SU.float().to(dev).contiguous()
        self.SV = SV.float().to(dev).contiguous()
        self.tlut = tlut.to(dev, torch.float16).contiguous()
        self.hin_T, _, self.Kin = hadk(n)
        _, self.hout, self.Kout = hadk(m)
        self.xr = torch.empty(n, dtype=torch.float16, device=dev)
        self.yp = torch.zeros(m, dtype=torch.float32, device=dev)
        self.y = torch.empty(m, dtype=torch.float16, device=dev)
        self.empty = torch.empty(0, device=dev)
        self.grid = 128 if n == 12288 else 108  # tuned per shape on A100

    def __call__(self, x):  # x: [n] fp16
        if (
            x.shape != (self.n,)
            or x.dtype != torch.float16
            or x.device != self.xr.device
            or not x.is_contiguous()
        ):
            raise ValueError("Expected one contiguous CUDA fp16 input vector")
        qtip().rht(x, self.SU, self.empty, self.hin_T, self.Kin, self.xr)
        self.matvec(self.yp, self.xr)
        qtip().rht(self.yp, self.rowscale, self.SV, self.hout, self.Kout, self.y)
        return self.y

    def matvec(self, output, rotated_input):
        """Multiply in the stored basis, between the two Hadamard transforms."""
        qtip().mixed_matvec(
            output,
            *self.codes,
            *self.pair_counts,
            self.perm,
            rotated_input.view(-1, 1),
            self.tlut,
            self.grid,
        )
