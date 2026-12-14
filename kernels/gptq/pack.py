#!/usr/bin/env python3
"""Real packed checkpoint for QuaRot/GPTQ-g128 candidates and per-channel mixtures.

Format (AutoGPTQ-equivalent information content, one safetensors file):
  per decoder linear, per bit-width b present in the layer:
    {name}.b{b}.qweight : uint8, the b-bit integer codes of the rows using b,
                          bit-packed along the input dim (exactly b*in/8 bytes/row)
    {name}.b{b}.scales  : fp16 [rows_b, in/128]       (one per row per group)
    {name}.b{b}.qzeros  : uint8, b-bit zero points bit-packed (b bits per group)
  {name}.sel             : uint8, per-row selector bit-packed at 2 bits/row
                          (only for mixed layers; fixed-length; entropy bound reported separately)
Embeddings / lm_head / norms go to a SEPARATE fp16 file so they can be reported apart.

Codes are recovered from the fake-quant candidate: within each (row, 128-group)
the fake-quant values are fp16(s*(q-z)); s is the level spacing, k=q-z integer,
z chosen so q in [0, 2^b-1]. Dequant (AutoGPTQ style, fp16): fp16(k * fp16(s)).
"""

import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from safetensors.torch import save_file

GS = 128


def packbits(codes, b):
    """codes uint8/int [R, C] with values < 2^b -> uint8 [R, ceil(C*b/8)]."""
    c = codes.to(torch.uint8).numpy()
    bits = np.unpackbits(c[..., None], axis=-1, bitorder="little")[..., :b]  # [R,C,b]
    bits = bits.reshape(c.shape[0], -1)
    return torch.from_numpy(np.packbits(bits, axis=-1, bitorder="little"))


def unpackbits(packed, b, C):
    p = packed.numpy()
    bits = np.unpackbits(p, axis=-1, bitorder="little")[:, : C * b].reshape(p.shape[0], C, b)
    w = (bits * (1 << np.arange(b, dtype=np.uint8))).sum(-1).astype(np.uint8)
    return torch.from_numpy(w)


def recover(W16, b):
    """W16 fp16 [R, n] fake-quant (n % 128 == 0) -> (q uint8 [R,n], scale fp16 [R,ng],
    zero uint8 [R,ng], stats)."""
    maxq = (1 << b) - 1
    R, n = W16.shape
    ng = n // GS
    v = W16.float().view(R, ng, GS)
    sv, _ = v.sort(-1)
    d = sv[..., 1:] - sv[..., :-1]
    d = torch.where(d > 0, d, torch.full_like(d, float("inf")))
    s0 = d.min(-1).values  # [R, ng]
    const = torch.isinf(s0)
    vmax = v.abs().amax(-1)
    s0 = torch.where(const, torch.where(vmax > 0, vmax, torch.ones_like(vmax)), s0)
    ok = torch.zeros_like(const)
    s_ref = s0.clone()
    for div in (1, 2, 3, 4):  # level gap may be a multiple of s
        cand = s0 / div
        k = torch.round(v / cand[..., None])
        nz = (k * k).sum(-1)
        s_ls = torch.where(nz > 0, (v * k).sum(-1) / nz.clamp_min(1), cand)  # least-squares refine
        res = (v - s_ls[..., None] * k).abs().amax(-1) <= 0.02 * s_ls.abs()
        rng = (k.amax(-1) - k.amin(-1)) <= maxq
        good = res & rng & ~ok
        s_ref = torch.where(good, s_ls, s_ref)
        ok |= good
    k = torch.round(v / s_ref[..., None])
    z = (-k.amin(-1)).clamp(0, maxq)
    q = (k + z[..., None]).clamp(0, maxq)
    sh = s_ref.half()
    deq = ((q - z[..., None]) * sh.float()[..., None]).half()
    exact = deq == W16.view(R, ng, GS)
    st = {
        "groups": R * ng,
        "unresolved_groups": int((~ok).sum()),
        "exact_frac": float(exact.float().mean()),
        "max_abs_err": float((deq.float() - v).abs().max()),
        "rel_fro_err": float((deq.float() - v).norm() / v.norm().clamp_min(1e-12)),
    }
    return q.view(R, n).to(torch.uint8), sh, z.to(torch.uint8), st


def dequant(q, sh, z, n):
    R = q.shape[0]
    return (
        ((q.view(R, -1, GS).float() - z.float()[..., None]) * sh.float()[..., None])
        .half()
        .view(R, n)
    )


def linear_keys(sd):
    return [
        k[:-7]
        for k in sd
        if k.startswith("model.layers.") and k.endswith(".weight") and sd[k].dim() == 2
    ]


BITS = (2, 3, 4)


def unpack(t, name):
    """-> bits_per_row LongTensor [R], {b: (q[R_b,n] u8, scale[R_b,ng] f16, zero[R_b,ng] u8)}"""
    parts = {}
    for b in BITS:
        if f"{name}.b{b}.scales" in t:
            sh = t[f"{name}.b{b}.scales"]
            R, ng = sh.shape
            n = ng * GS
            parts[b] = (
                unpackbits(t[f"{name}.b{b}.qweight"], b, n),
                sh,
                unpackbits(t[f"{name}.b{b}.qzeros"], b, ng),
            )
    nrow = sum(p[0].shape[0] for p in parts.values())
    if f"{name}.sel" in t:
        ch = unpackbits(t[f"{name}.sel"], 2, nrow)[0].long()
        bpr = torch.tensor(BITS)[ch]
    else:
        (b,) = parts.keys()
        bpr = torch.full((nrow,), b)
    return bpr, parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", nargs="+", required=True)
    ap.add_argument("--bits", nargs="+", type=int, required=True)
    ap.add_argument("--schema", default=None)
    ap.add_argument("--uniform", type=int, default=None)
    ap.add_argument("--out", required=True, help="output .safetensors (decoder linears)")
    ap.add_argument("--nonlin_out", default=None, help="fp16 embeddings/lm_head/norms file")
    args = ap.parse_args()
    if not args.out.endswith(".safetensors"):
        ap.error("--out must end in .safetensors")
    if args.bits not in ([2, 3], [2, 3, 4]) or len(args.bits) != len(args.cands):
        ap.error("Supply one candidate per bit in order 2 3 or 2 3 4")
    if (args.schema is None) == (args.uniform is None) or (
        args.uniform is not None and args.uniform not in args.bits
    ):
        ap.error("Choose a schema or one uniform bit-width from --bits")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    sds = [torch.load(p, map_location="cpu", mmap=True, weights_only=True) for p in args.cands]
    sds = [s["model_state_dict"] if "model_state_dict" in s else s for s in sds]
    schema = json.loads(Path(args.schema).read_text()) if args.schema else None
    if schema is not None and schema.get("gptq_bits", args.bits) != args.bits:
        ap.error("Schema candidate order must match --bits")
    names = linear_keys(sds[0])
    if not names:
        ap.error("No decoder projections found in the checkpoint")
    out, stats = {}, {"layers": {}}
    acc = {
        "codes": 0,
        "scales": 0,
        "zeros": 0,
        "sel_fixed2": 0,
        "sel_log2_menu": 0.0,
        "sel_entropy": 0.0,
        "params": 0,
    }
    t0 = time.time()
    for name in names:
        Ws = [s[name + ".weight"] for s in sds]
        R, n = Ws[0].shape
        if n % GS or any(weight.shape != (R, n) for weight in Ws):
            raise ValueError(f"Expected matching g128 candidate shapes for {name}")
        if schema is not None:
            ch = torch.tensor(schema["layers"][name]["channel_formats"])
            if ch.shape != (R,) or ch.min() < 0 or ch.max() >= len(args.bits):
                raise ValueError(f"Invalid allocation for {name}")
        else:
            ch = torch.full((R,), args.bits.index(args.uniform))
        acc["params"] += R * n
        for fi, b in enumerate(args.bits):
            rows = (ch == fi).nonzero().flatten()
            if len(rows) == 0:
                continue
            q, sh, z, st = recover(Ws[fi][rows], b)
            out[f"{name}.b{b}.qweight"] = packbits(q, b)
            out[f"{name}.b{b}.scales"] = sh.contiguous()
            out[f"{name}.b{b}.qzeros"] = packbits(z, b)
            stats["layers"][f"{name}.b{b}"] = st
            acc["codes"] += out[f"{name}.b{b}.qweight"].numel()
            acc["scales"] += sh.numel() * 2
            acc["zeros"] += out[f"{name}.b{b}.qzeros"].numel()
        if schema is not None:
            out[f"{name}.sel"] = packbits(ch.view(1, -1), 2)
            acc["sel_fixed2"] += out[f"{name}.sel"].numel()
            acc["sel_log2_menu"] += R * math.log2(len(args.bits)) / 8
            p = torch.bincount(ch, minlength=len(args.bits)).float() / R
            acc["sel_entropy"] += R * float(-(p[p > 0] * p[p > 0].log2()).sum()) / 8
    save_file(
        out,
        args.out,
        metadata={
            "format": "gptq_g128_bitpacked",
            "bits": json.dumps(args.bits),
            "schema": str(args.schema),
            "uniform": str(args.uniform),
        },
    )
    fsize = os.path.getsize(args.out)
    P = acc["params"]
    rep = {
        "file": args.out,
        "file_bytes": fsize,
        "file_bpw": fsize * 8 / P,
        "params": P,
        "codes_bpw": acc["codes"] * 8 / P,
        "scales_bpw": acc["scales"] * 8 / P,
        "zeros_bpw": acc["zeros"] * 8 / P,
        "sel_fixed2_bpw": acc["sel_fixed2"] * 8 / P,
        "sel_log2_menu_bpw": acc["sel_log2_menu"] * 8 / P,
        "sel_entropy_bpw": acc["sel_entropy"] * 8 / P,
        "min_exact_frac": min(s["exact_frac"] for s in stats["layers"].values()),
        "mean_exact_frac": float(np.mean([s["exact_frac"] for s in stats["layers"].values()])),
        "max_rel_fro_err": max(s["rel_fro_err"] for s in stats["layers"].values()),
        "unresolved_groups": sum(s["unresolved_groups"] for s in stats["layers"].values()),
        "seconds": time.time() - t0,
    }
    if args.nonlin_out:
        nl = {
            k: v.to(torch.float16).contiguous()
            for k, v in sds[0].items()
            if not (k.startswith("model.layers.") and k.endswith(".weight") and v.dim() == 2)
        }
        Path(args.nonlin_out).parent.mkdir(parents=True, exist_ok=True)
        save_file(nl, args.nonlin_out)
        rep["nonlin_file_bytes"] = os.path.getsize(args.nonlin_out)
        rep["nonlin_breakdown_bytes"] = {
            k: v.numel() * 2 for k, v in nl.items() if v.numel() > 10**7
        }
    Path(args.out).with_suffix(".json").write_text(
        json.dumps({"summary": rep, "per_layer": stats["layers"]}, indent=2) + "\n"
    )
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
