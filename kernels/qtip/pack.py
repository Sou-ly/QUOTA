#!/usr/bin/env python3
"""Serialized QTIP checkpoints (Qwen3-8B) from the rotated-basis codes.

File layout (safetensors), per decoder linear:
  {name}.K{k}.trellis : int16 [n_groups_k * n/16, 16*k]  QTIP packed trellis rows of the
                         16x16 tiles of every 16-row group that uses k bits (tile-row-major)
  {name}.K{k}.Wscale  : fp64 scalar (one per bit-width actually used in the matrix)
  {name}.SU / .SV     : uint8 bit-packed sign vectors (n and m bits)
  {name}.sel          : uint8, 2-bit selector per 16-row group (mixed files only)
Use the group_formats exported by kernels.qtip.search.
"""

import argparse
import json
import math
import os
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import save_file, load_file
from . import codes as qc

BITS = [2, 3, 4]


def pack_bool(x):
    return torch.from_numpy(np.packbits(x.numpy().astype(np.uint8), bitorder="little"))


def unpack_bool(p, n):
    return torch.from_numpy(np.unpackbits(p.numpy(), bitorder="little")[:n].astype(bool))


def write(codes_dir, out, schema=None, uniform=None, nlayers=36):
    t = {}
    acc = {
        "codes": 0,
        "wscale": 0,
        "signs": 0,
        "sel_fixed2": 0,
        "sel_log2_3": 0.0,
        "sel_entropy": 0.0,
        "params": 0,
    }
    for li in range(nlayers):
        ent = qc.load_layer(codes_dir, BITS, li)
        for nm in qc.LIN_ORDER:
            name = f"model.layers.{li}.{nm}"
            e = {K: ent[K][nm] for K in BITS}
            m, n = e[2]["m"], e[2]["n"]
            assert all(
                torch.equal(e[K]["SU"], e[2]["SU"]) and torch.equal(e[K]["SV"], e[2]["SV"])
                for K in BITS
            )
            ng = m // 16
            tpg = n // 16  # tiles per 16-row group
            if schema is not None:
                gf = torch.tensor(schema["layers"][name]["group_formats"])
            else:
                gf = torch.full((ng,), BITS.index(uniform))
            if gf.shape != (ng,) or not ((gf >= 0) & (gf < 3)).all():
                raise ValueError(f"Expected one format per 16 rows for {name}")
            acc["params"] += m * n
            for fi, K in enumerate(BITS):
                gs = (gf == fi).nonzero().flatten()
                if len(gs) == 0:
                    continue
                P = e[K]["packed"]  # int16 [ng*tpg, 16K]
                rows = (gs[:, None] * tpg + torch.arange(tpg)[None]).flatten()
                t[f"{name}.K{K}.trellis"] = P[rows].contiguous()
                t[f"{name}.K{K}.Wscale"] = (
                    e[K]["Wscale"].double().reshape(1)
                )  # fp64: bit-exact with the dense evaluation
                acc["codes"] += t[f"{name}.K{K}.trellis"].numel() * 2
                acc["wscale"] += 8
            t[f"{name}.SU"] = pack_bool(e[2]["SU"])
            t[f"{name}.SV"] = pack_bool(e[2]["SV"])
            acc["signs"] += t[f"{name}.SU"].numel() + t[f"{name}.SV"].numel()
            if schema is not None:
                sel = gf.to(torch.uint8)
                bits2 = np.unpackbits(sel.numpy()[:, None], axis=1, bitorder="little")[
                    :, :2
                ].reshape(-1)
                t[f"{name}.sel"] = torch.from_numpy(np.packbits(bits2, bitorder="little"))
                acc["sel_fixed2"] += t[f"{name}.sel"].numel()
                acc["sel_log2_3"] += ng * math.log2(3) / 8
                p = torch.bincount(gf, minlength=3).float() / ng
                acc["sel_entropy"] += ng * float(-(p[p > 0] * p[p > 0].log2()).sum()) / 8
    save_file(
        t,
        out,
        metadata={
            "format": "qtip_rotated_basis_rowgroup",
            "schema": str(schema is not None),
            "uniform": str(uniform),
        },
    )
    P = acc["params"]
    fs = os.path.getsize(out)
    return {
        "file": out,
        "file_bytes": fs,
        "file_bpw": fs * 8 / P,
        "params": P,
        "codes_bpw": acc["codes"] * 8 / P,
        "wscale_bpw": acc["wscale"] * 8 / P,
        "signs_bpw": acc["signs"] * 8 / P,
        "sel_fixed2_bpw": acc["sel_fixed2"] * 8 / P,
        "sel_log2_3_bpw": acc["sel_log2_3"] * 8 / P,
        "sel_entropy_bpw": acc["sel_entropy"] * 8 / P,
    }


def load_weight_fn(path, device="cuda"):
    t = load_file(path)
    for K in BITS:
        qc.qq.get_codebook(K, device)

    def fn(li, nm):
        name = f"model.layers.{li}.{nm}"
        SUb, SVb = t[f"{name}.SU"], t[f"{name}.SV"]
        parts = {K: t[f"{name}.K{K}.trellis"] for K in BITS if f"{name}.K{K}.trellis" in t}
        n = SUb.numel() * 8
        m = SVb.numel() * 8
        SU = unpack_bool(SUb, n).to(device, torch.float64) * 2 - 1
        SV = unpack_bool(SVb, m).to(device, torch.float64) * 2 - 1
        hat = torch.empty(m, n, dtype=torch.float64, device=device)
        if f"{name}.sel" in t:
            bits = np.unpackbits(t[f"{name}.sel"].numpy(), bitorder="little")[: (m // 16) * 2]
            gf = torch.from_numpy(bits.reshape(-1, 2) @ np.array([1, 2])).long()
        else:
            gf = torch.full((m // 16,), BITS.index(next(iter(parts))))
        for fi, K in enumerate(BITS):
            if K not in parts:
                continue
            gs = (gf == fi).nonzero().flatten()
            cb = qc.qq.get_codebook(K, device).to(torch.float16)
            sub = qc.decode_packed(cb, parts[K].view(torch.uint16), len(gs) * 16, n, device=device)
            rows = (gs[:, None] * 16 + torch.arange(16)[None]).flatten().to(device)
            hat[rows] = sub.double() * t[f"{name}.K{K}.Wscale"].double().to(device)
        return qc.derotate(hat, SU, SV).to(torch.float16)

    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes_dir", default=qc.CODES)
    ap.add_argument("--schema", default=None)
    ap.add_argument("--uniform", type=int, choices=BITS, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if not args.out.endswith(".safetensors") or (args.schema is None) == (args.uniform is None):
        ap.error("Specify a .safetensors output and either --schema or --uniform")
    Path(args.out).parent.mkdir(exist_ok=True, parents=True)
    schema = json.loads(Path(args.schema).read_text()) if args.schema else None
    rep = write(args.codes_dir, args.out, schema, args.uniform)
    rep["schema"] = args.schema
    Path(args.out).with_suffix(".json").write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
