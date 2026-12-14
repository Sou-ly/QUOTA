"""Compare mixed GPTQ outputs with fp16 and fp32 dense projections."""

import torch
from .linear import FusedMixedLinear


def main():
    torch.manual_seed(0)
    for N, K in [(4096, 4096), (12288, 4096), (4096, 12288), (1024, 4096)]:
        sel = torch.multinomial(torch.tensor([0.88, 0.11, 0.01]), N, replacement=True)
        parts, W = {}, torch.zeros(N, K)
        for fi, b in enumerate((2, 3, 4)):
            rows = (sel == fi).nonzero().flatten()
            if len(rows) == 0:
                continue
            q = torch.randint(0, 2**b, (len(rows), K), dtype=torch.uint8)
            s = (torch.rand(len(rows), K // 128) * 0.02 + 0.001).half()
            z = torch.randint(0, 2**b, (len(rows), K // 128), dtype=torch.uint8)
            parts[b] = (q, s, z, rows)
            W[rows] = (
                (q.view(len(rows), -1, 128).float() - z.float()[..., None]) * s.float()[..., None]
            ).view(len(rows), K)
        lin = FusedMixedLinear(parts, K, N)
        Wd = W.cuda()
        Wh = Wd.half()
        for B in (1, 4, 16, 37):
            x = torch.randn(B, K, device="cuda").half()
            y = lin(x).float()
            ref = x.float() @ Wd.T
            err = float((y - ref).norm() / ref.norm())

            ref16 = (x @ Wh.T).float()
            err16 = float((y - ref16).norm() / ref16.norm())
            print(f"{N}x{K}, batch {B}: fp16 {err16:.3g}, fp32 {err:.3g}")
            if not (err16 < 6e-4 and err < 6e-4):
                raise AssertionError("GPTQ relative error above tolerance")


if __name__ == "__main__":
    main()
