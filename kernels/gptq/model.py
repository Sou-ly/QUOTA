"""Generate GPTQ weights with the requested assignments for timing."""

import torch
from .linear import FusedMixedLinear
from kernels.benchmark_utils import decoder_linears


@torch.no_grad()
def swap(model, schema=None, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    for name, holder, n in decoder_linears(model):
        lin = getattr(holder, n)
        N, K = lin.out_features, lin.in_features
        if schema is not None:
            bits = torch.tensor(schema[name], device="cuda") + 2
        else:
            bits = torch.full((N,), 2, device="cuda")
        parts = {}
        for b in (2, 3, 4):
            rows = (bits == b).nonzero().flatten()
            if len(rows):
                parts[b] = (
                    torch.randint(
                        0, 2**b, (len(rows), K), dtype=torch.uint8, device="cuda", generator=g
                    ),
                    (torch.rand(len(rows), K // 128, device="cuda", generator=g) * 1e-3).half(),
                    torch.randint(
                        0,
                        2**b,
                        (len(rows), K // 128),
                        dtype=torch.uint8,
                        device="cuda",
                        generator=g,
                    ),
                    rows,
                )
        setattr(holder, n, FusedMixedLinear(parts, K, N))
