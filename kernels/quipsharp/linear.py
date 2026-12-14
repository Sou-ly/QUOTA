"""Mixed matvec for the official QuIP# E8P format."""

import torch
from kernels.extensions import quipsharp


# --- official codebooks (copied from quip-sharp lib/codebook/latticee8_padded12*.py, pure torch) ---
def _norm12():
    return (
        torch.tensor(
            [
                [3, 1, 1, 1, 3, 3, 3, 3],
                [1, 3, 1, 1, 3, 3, 3, 3],
                [1, 1, 3, 1, 3, 3, 3, 3],
                [1, 1, 1, 3, 3, 3, 3, 3],
                [3, 3, 3, 1, 3, 3, 1, 1],
                [3, 3, 3, 1, 3, 1, 3, 1],
                [3, 3, 3, 1, 1, 3, 3, 1],
                [3, 3, 3, 1, 3, 1, 1, 3],
                [3, 3, 3, 1, 1, 3, 1, 3],
                [3, 3, 3, 1, 1, 1, 3, 3],
                [3, 3, 1, 3, 3, 3, 1, 1],
                [3, 3, 1, 3, 3, 1, 3, 1],
                [3, 3, 1, 3, 1, 3, 3, 1],
                [3, 3, 1, 3, 3, 1, 1, 3],
                [3, 3, 1, 3, 1, 3, 1, 3],
                [3, 3, 1, 3, 1, 1, 3, 3],
                [3, 1, 3, 3, 3, 3, 1, 1],
                [3, 1, 3, 3, 3, 1, 3, 1],
                [3, 1, 3, 3, 1, 3, 3, 1],
                [3, 1, 3, 3, 3, 1, 1, 3],
                [3, 1, 3, 3, 1, 3, 1, 3],
                [1, 3, 3, 3, 1, 1, 3, 3],
                [1, 3, 3, 3, 3, 3, 1, 1],
                [1, 3, 3, 3, 3, 1, 3, 1],
                [1, 3, 3, 3, 1, 3, 3, 1],
                [1, 3, 3, 3, 3, 1, 1, 3],
                [1, 3, 3, 3, 1, 3, 1, 3],
                [1, 1, 3, 3, 1, 3, 3, 3],
                [3, 3, 1, 1, 3, 3, 3, 1],
            ]
        )
        / 2
    )


def packed_abs_grid():
    # At squared norm <= 10, absolute coordinates can only be 0.5, 1.5
    # or 2.5. Each tuple has an even-sum sign choice, so enumerate just
    # the absolute values in the upstream lexicographic order.
    coords = torch.tensor([0.5, 1.5, 2.5])
    grid = torch.cartesian_prod(*[coords] * 8)
    d8abs = grid[grid.square().sum(dim=1) <= 10]
    cba = torch.concat([d8abs, _norm12()], dim=0)
    cba = cba[:, [0, 2, 4, 6, 1, 3, 5, 7]]
    cba[:, 7] *= 1 - 2 * (cba.sum(1) % 2)
    cba = (cba * 2 + 8).to(torch.int32)
    acc = cba[:, 0]
    for i in range(7):
        acc = acc | (cba[:, (i + 1)] << ((i + 1) * 4))
    return acc


def e81b_grid():
    # Residual vectors have squared norm <= 2, so the integer
    # coordinates are in {-1,0,1} and half-integers are +/- 0.5.
    intr = torch.arange(-1, 2)
    hintr = torch.tensor([-0.5, 0.5])
    ge8 = torch.concat(
        [torch.cartesian_prod(*[intr] * 8), torch.cartesian_prod(*[hintr] * 8)], dim=0
    )
    e8 = ge8[torch.where((ge8.sum(dim=-1) % 2 == 0) * (ge8.norm(dim=-1) ** 2 <= 2))[0]]
    n4 = torch.zeros(15, 8)
    for i in range(8):
        n4[i, i] = 2
    for i in range(7):
        n4[8 + i, i] = -2
    return torch.concat([e8.float(), n4], dim=0)  # 256 x 8


RS3, RS4 = 2.04, 3.45  # official opt_resid_scale (3-bit, 4-bit)


class Codebooks:
    def __init__(self, dev="cuda"):
        self.cb_abs = packed_abs_grid().to(dev)
        self.e81b = e81b_grid()
        assert self.e81b.shape == (256, 8)
        self.lut = (
            self.e81b.half().contiguous().view(torch.int32).reshape(-1).to(dev)
        )  # 256*4 half2


def pad16(n):
    return (n + 15) // 16 * 16


class MixQS:
    """codes: e1 int64 [T, K/64, 32] (all tiles), e2 int64 [T4, K/64, 32], r3 int32 [T3, K/64, 32];
    rows: {b: LongTensor of output rows with bit-width b}. Tiles ordered 2|3|4, each group padded to 16."""

    def __init__(
        self, K, Nout, rows, cbs, codes=None, scales=(1.0, 1.0, 1.0), dev="cuda", gen=None
    ):
        self.K, self.Nout, self.cbs = K, Nout, cbs
        perm, T = [], {}
        for b in (2, 3, 4):
            r = rows.get(b, torch.zeros(0, dtype=torch.long))
            p = torch.full((pad16(len(r)),), -1, dtype=torch.int32)
            p[: len(r)] = r.to(torch.int32)
            perm.append(p)
            T[b] = pad16(len(r)) // 16
        if K <= 0 or K % 64 or Nout <= 0:
            raise ValueError("Expected a positive input width divisible by 64")
        order = torch.cat(perm)
        if not torch.equal(order[order >= 0].sort().values, torch.arange(Nout)):
            raise ValueError("Output rows must form a permutation")
        self.T = T
        self.perm = order.to(dev)
        KB = K // 64
        if codes is None:
            g = gen or torch.Generator().manual_seed(0)

            def ri(*s):
                return torch.randint(-(2**62), 2**62, s, dtype=torch.int64, generator=g)

            codes = {
                "e1": ri(sum(T.values()), KB, 32),
                "e2": ri(max(T[4], 1), KB, 32),
                "r3": torch.randint(
                    -(2**31), 2**31 - 1, (max(T[3], 1), KB, 32), dtype=torch.int32, generator=g
                ),
            }
        self.e1, self.e2, self.r3 = (codes[k].contiguous().to(dev) for k in ("e1", "e2", "r3"))
        for data, count in ((self.e1, sum(T.values())), (self.e2, T[4]), (self.r3, T[3])):
            if data.shape != (max(1, count), KB, 32):
                raise ValueError("Invalid packed E8P tile dimensions")
        self.s = scales

    def bytes(self):
        return (
            self.e1.numel() * 8
            + (self.e2.numel() * 8 if self.T[4] else 0)
            + (self.r3.numel() * 4 if self.T[3] else 0)
            + self.perm.numel() * 4
        )

    def __call__(self, x):
        if (
            x.shape != (self.K,)
            or not x.is_contiguous()
            or not x.is_cuda
            or x.device != self.perm.device
        ):
            raise ValueError("Expected one contiguous input vector on the layer CUDA device")
        return quipsharp().mix_matvec_e8p(
            x,
            self.e1,
            self.e2,
            self.r3,
            self.cbs.cb_abs,
            self.cbs.lut,
            self.perm,
            self.T[2],
            self.T[3],
            self.T[4],
            self.Nout,
            self.s[0],
            self.s[1],
            self.s[2],
            RS3,
            RS4,
        )
