"""Decode the same synthetic trellises through upstream QTIP and the fused kernel."""

import torch
from .linear import FusedQTIPLinear, lookup_table
from .model import synth, SHAPES
from kernels.benchmark_utils import assignments
from .codes import qq, decode_packed, derotate


def main():
    torch.manual_seed(0)
    g = torch.Generator(device="cuda").manual_seed(0)
    table = lookup_table()
    schema = assignments("qtip", "Qwen3-8B", "2.2")
    for name in ("self_attn.q_proj", "self_attn.k_proj", "mlp.down_proj", "mlp.gate_proj"):
        m, n = SHAPES[name]
        groups = schema[f"model.layers.0.{name}"]
        indices = torch.tensor(groups, device="cuda").repeat_interleave(16)
        signs_in = torch.randn(n, device="cuda").sign()
        signs_out = torch.randn(m, device="cuda").sign()
        packed = {}
        scales = {2: 0.9, 3: 0.5, 4: 0.3}
        weight = torch.empty(m, n, device="cuda", dtype=torch.float64)
        for b in scales:
            packed[b] = synth(m, n, b, g)
            cb = qq.get_codebook(b, "cuda").half()
            decoded = decode_packed(cb, packed[b].view(torch.uint16), m, n)
            mask = indices == b - 2
            weight[mask] = decoded[mask].double() * scales[b]
        linear = FusedQTIPLinear(m, n, groups, packed, scales, signs_in, signs_out, table)
        x = torch.randn(n, device="cuda", dtype=torch.float16)
        y = linear(x).float()
        raw = weight @ linear.xr.double()
        raw_error = float((linear.yp.double() * linear.rowscale - raw).norm() / raw.norm())
        dense = derotate(weight, signs_in.double(), signs_out.double())
        ref = (x[None] @ dense.half().T)[0].float()
        error = float((y - ref).norm() / ref.norm())
        print(f"{name}: fp16 {error:.3g}, rotated matvec {raw_error:.3g}")
        if not (error < 6e-4 and raw_error < 2e-6):
            raise AssertionError(name)


if __name__ == "__main__":
    main()
