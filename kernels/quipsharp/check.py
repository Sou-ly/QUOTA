"""Correctness of the fused kernel vs a dense decode of the SAME codes:
E8P stages via the official decompress_packed_e8p; E8-1bit residual via the official e81b grid
placed at the E8P byte positions (row = 16t + 2*(lane>>2) + (j&1), col = 64*kb + 16*(lane&3) + 8*(j>>1))."""

import torch
import json
from . import linear as qm
from kernels.benchmark_utils import assignments
from kernels.extensions import quipsharp


def dense_e8p(codes_t, cbs):  # [Tt, KB, 32] int64 -> [16Tt, K] fp32
    Tt, KB, _ = codes_t.shape
    return (
        quipsharp()
        .decompress_packed_e8p(codes_t.view(Tt, KB, 8, 4).contiguous(), cbs.cb_abs)
        .float()
    )


def dense_r3(r3, K, cbs):
    Tt, KB, _ = r3.shape
    W = torch.zeros(16 * Tt, K, device="cuda")
    grid = cbs.e81b.cuda()
    c = r3.view(torch.int32)
    t, kb, L = torch.meshgrid(torch.arange(Tt), torch.arange(KB), torch.arange(32), indexing="ij")
    t, kb, L = t.cuda(), kb.cuda(), L.cuda()
    for j in range(4):
        e = ((c.to(torch.int64) & 0xFFFFFFFF) >> (8 * j)) & 255
        row = 16 * t + 2 * (L >> 2) + (j & 1)
        col = 64 * kb + 16 * (L & 3) + 8 * (j >> 1)
        for q in range(8):
            W[row.flatten(), (col + q).flatten()] = grid[e.flatten(), q]
    return W


def main():
    torch.manual_seed(0)
    cbs = qm.Codebooks()
    S = assignments("quipsharp", "Qwen3-8B", "2.2")
    for name in [
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.5.mlp.gate_proj",
        "model.layers.5.mlp.down_proj",
    ]:
        ch = torch.tensor(S[name])
        N = ch.numel()
        K = 12288 if "down_proj" in name else 4096
        rows = {b: (ch == i).nonzero().flatten() for i, b in enumerate((2, 3, 4))}
        lin = qm.MixQS(K, N, rows, cbs, scales=(0.9, 0.5, 0.3))
        T2, T3, T4 = lin.T[2], lin.T[3], lin.T[4]
        W1 = dense_e8p(lin.e1, cbs)
        Wd = torch.zeros(N, K, device="cuda")
        perm = lin.perm.long()
        Wt = W1.clone()
        Wt[: 16 * T2] *= 0.9
        if T3:
            Wt[16 * T2 : 16 * (T2 + T3)] = 0.5 * (
                W1[16 * T2 : 16 * (T2 + T3)] + dense_r3(lin.r3[:T3], K, cbs) / qm.RS3
            )
        if T4:
            Wt[16 * (T2 + T3) :] = 0.3 * (
                W1[16 * (T2 + T3) :] + dense_e8p(lin.e2[:T4], cbs) / qm.RS4
            )
        keep = perm >= 0
        Wd[perm[keep]] = Wt[keep]
        x = torch.randn(K, device="cuda").half()
        y = lin(x)
        ref = Wd @ x.float()
        ref16 = (x.unsqueeze(0) @ Wd.half().T)[0].float()  # plain fp16 dense layer (cuBLAS)
        r = {
            "matrix": name,
            "rows_2_3_4": [len(rows[b]) for b in (2, 3, 4)],
            "rel_err_vs_fp16_dense": float((y - ref16).norm() / ref16.norm()),
            "rel_err_vs_fp32_dense": float((y - ref).norm() / ref.norm()),
            "fp16_dense_vs_fp32_dense": float((ref16 - ref).norm() / ref.norm()),
        }
        # also: uniform 2-bit fused == official decode_matvec_e8p
        u = qm.MixQS(K, N, {2: torch.arange(N)}, cbs)
        yo = quipsharp().decode_matvec_e8p(x, u.e1.view(N // 16, K // 64, 8, 4), cbs.cb_abs)
        r["uniform2_vs_official_rel"] = float((u(x) - yo).norm() / yo.norm())

        print(json.dumps(r))
        if not (
            r["rel_err_vs_fp16_dense"] < 5e-4
            and r["rel_err_vs_fp32_dense"] < 1e-5
            and r["uniform2_vs_official_rel"] < 1e-5
        ):
            raise AssertionError(name)


if __name__ == "__main__":
    main()
