"""Synthetic E8P codes for the uniform reference and mixed kernel."""

import torch
from .linear import MixQS, Codebooks
from kernels.extensions import quipsharp
from kernels.benchmark_utils import decoder_linears


class QSLinear(torch.nn.Module):
    def __init__(self, fn_mod, N, K):
        super().__init__()
        self.m, self.N, self.K = fn_mod, N, K

    def forward(self, x):
        shp = x.shape
        x2 = x.reshape(-1, self.K).half()
        ys = [self.m(x2[i].contiguous()) for i in range(x2.shape[0])]
        return torch.stack(ys).half().reshape(*shp[:-1], self.N)


def swap(model, schema, official=False):
    cbs = Codebooks()
    E = quipsharp()
    g = torch.Generator().manual_seed(0)
    for name, holder, nm in decoder_linears(model):
        old = getattr(holder, nm)
        N, K = old.out_features, old.in_features
        if official:
            c = torch.randint(
                -(2**62), 2**62, (N // 16, K // 64, 8, 4), dtype=torch.int64, generator=g
            ).cuda()

            def mod(x, c=c):
                return E.decode_matvec_e8p(x, c, cbs.cb_abs)
        else:
            ch = torch.tensor(schema[name]) if schema else torch.zeros(N, dtype=torch.long)
            rows = {b: (ch == i).nonzero().flatten() for i, b in enumerate((2, 3, 4))}
            mod = MixQS(K, N, rows, cbs, gen=g)
        setattr(holder, nm, QSLinear(mod, N, K))
