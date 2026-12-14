"""Batch the Hadamard transforms shared by Q/K/V and gate/up projections.

Transformers evaluates Q before K/V and gate before up. Later projections
read the corresponding slices of the buffers populated by the first call.
"""

import torch
from kernels.extensions import qtip
from .linear import FusedQTIPLinear, lookup_table

dev = "cuda"
SHAPES = {
    "self_attn.q_proj": (4096, 4096),
    "self_attn.k_proj": (1024, 4096),
    "self_attn.v_proj": (1024, 4096),
    "self_attn.o_proj": (4096, 4096),
    "mlp.gate_proj": (12288, 4096),
    "mlp.up_proj": (12288, 4096),
    "mlp.down_proj": (4096, 12288),
}


def synth(m, n, K, g):
    return torch.randint(
        -(2**15),
        2**15 - 1,
        (m // 16 * (n // 16), 16 * K),
        dtype=torch.int16,
        device=dev,
        generator=g,
    )


class DecoderProjections:
    def __init__(self, li, schema, g, table):
        self.projections = {}
        self.empty = torch.empty(0, device=dev)
        for nm, (m, n) in SHAPES.items():
            gf = [0] * (m // 16) if schema is None else schema[f"model.layers.{li}.{nm}"]
            used = set(gf)
            packed = {
                K: (synth(m, n, K, g) if fi in used else None) for fi, K in enumerate((2, 3, 4))
            }
            lin = FusedQTIPLinear(
                m,
                n,
                gf,
                packed,
                {2: 1.0, 3: 1.0, 4: 1.0},
                torch.randn(n, device=dev).sign(),
                torch.randn(m, device=dev).sign(),
                table,
            )
            self.projections[nm.split(".")[1]] = lin

        projections = self.projections

        def grp(names, attr):
            return torch.stack([getattr(projections[k], attr) for k in names]).contiguous()

        # grouped buffers
        self.SU_qkv = grp(["q_proj", "k_proj", "v_proj"], "SU")
        self.xr_qkv = torch.empty(3, 4096, dtype=torch.float16, device=dev)
        self.SU_gu = grp(["gate_proj", "up_proj"], "SU")
        self.xr_gu = torch.empty(2, 4096, dtype=torch.float16, device=dev)
        self.yp_kv = torch.zeros(2, 1024, device=dev)
        self.rs_kv = grp(["k_proj", "v_proj"], "rowscale")
        self.SV_kv = grp(["k_proj", "v_proj"], "SV")
        self.y_kv = torch.empty(2, 1024, dtype=torch.float16, device=dev)
        self.yp_gu = torch.zeros(2, 12288, device=dev)
        self.rs_gu = grp(["gate_proj", "up_proj"], "rowscale")
        self.SV_gu = grp(["gate_proj", "up_proj"], "SV")
        self.y_gu = torch.empty(2, 12288, dtype=torch.float16, device=dev)
        self.hk12_out = projections["gate_proj"].hout


class Projection(torch.nn.Module):
    def __init__(self, ql, role):
        super().__init__()
        self.ql, self.role = ql, role

    def _one(self, x):  # x [n] fp16 -> output tensor for this role (static buffer)
        q, projections = self.ql, self.ql.projections
        if self.role == "q":
            qtip().rht(x, q.SU_qkv, q.empty, q.empty, 1, q.xr_qkv)
            projections["q_proj"].matvec(projections["q_proj"].yp, q.xr_qkv[0])
            projections["k_proj"].matvec(q.yp_kv[0], q.xr_qkv[1])
            projections["v_proj"].matvec(q.yp_kv[1], q.xr_qkv[2])
            qtip().rht(
                projections["q_proj"].yp,
                projections["q_proj"].rowscale,
                projections["q_proj"].SV,
                q.empty,
                1,
                projections["q_proj"].y,
            )
            qtip().rht(q.yp_kv, q.rs_kv, q.SV_kv, q.empty, 1, q.y_kv)
            return projections["q_proj"].y
        if self.role == "k":
            return q.y_kv[0]
        if self.role == "v":
            return q.y_kv[1]
        if self.role == "gate":
            qtip().rht(x, q.SU_gu, q.empty, q.empty, 1, q.xr_gu)
            projections["gate_proj"].matvec(q.yp_gu[0], q.xr_gu[0])
            projections["up_proj"].matvec(q.yp_gu[1], q.xr_gu[1])
            qtip().rht(q.yp_gu, q.rs_gu, q.SV_gu, q.hk12_out, 12, q.y_gu)
            return q.y_gu[0]
        if self.role == "up":
            return q.y_gu[1]
        return projections[self.role](x)

    def forward(self, x):
        shp = x.shape
        x2 = x.reshape(-1, shp[-1]).half()
        if x2.shape[0] == 1:
            return self._one(x2[0].contiguous()).view(*shp[:-1], -1)
        # prefill (outside timing): token by token; k/v/up read results produced by q/gate for the same token
        raise RuntimeError("QTIP requires token-by-token prefill")


def swap(model, schema):
    table = lookup_table()
    g = torch.Generator(device="cuda").manual_seed(0)
    for li, layer in enumerate(model.model.layers):
        ql = DecoderProjections(li, schema, g, table)
        a, m = layer.self_attn, layer.mlp
        a.q_proj, a.k_proj, a.v_proj, a.o_proj = (
            Projection(ql, "q"),
            Projection(ql, "k"),
            Projection(ql, "v"),
            Projection(ql, "o_proj"),
        )
        m.gate_proj, m.up_proj, m.down_proj = (
            Projection(ql, "gate"),
            Projection(ql, "up"),
            Projection(ql, "down_proj"),
        )
    return model
