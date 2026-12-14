"""Learn one precision per 16-row group before inverting QTIP's rotations.

The budget projection downgrades entire groups to preserve trellis tiles.
"""

import os
import gc
import argparse
import collections
import heapq
import json
import math
import random
import time

import torch

import torch.nn.functional as F
import transformers

from . import codes as qc
from quota.diff_search import MixLinear, avg_bits, get_windows, calib_provenance


class RotMixLinear(MixLinear):
    def __init__(self, cand, bias, bits, SU, SV, block=16, packed=True, group=128):
        super().__init__(
            cand, bias, bits, granularity="block", block=block, packed=packed, group=group
        )
        self.register_buffer("SU", SU.float(), persistent=False)
        self.register_buffer("SV", SV.float(), persistent=False)

    def forward(self, x):
        cand = self._cand()
        p = self._row_probs(self.tau).to(cand.dtype)
        if self.hard:
            idx = p.argmax(-1, keepdim=True)
            hard = torch.zeros_like(p).scatter_(-1, idx, 1.0)
            p = hard + (p - p.detach())
        Wr = torch.einsum("ok,koi->oi", p, cand)  # rotated-basis blend
        W = qc.derotate_fast(Wr.float(), self.SU, self.SV)  # stored -> original basis
        return F.linear(x, W.to(x.dtype), self.bias)


def swap_in(model, codes_dir, bits, device, block, packed):
    modules = dict(model.named_modules())
    mixes = {}
    nl = len(model.model.layers)
    for li in range(nl):
        ent = qc.load_layer(codes_dir, [int(b) for b in bits], li)
        for n in qc.LIN_ORDER:
            name = f"model.layers.{li}.{n}"
            lin = modules[name]
            cands, SU, SV = qc.rotated_candidates(
                {K: ent[K][n] for K in ent}, device, dtype=torch.float32
            )
            cands = cands.to(torch.float16)
            bias = lin.bias.detach() if lin.bias is not None else None
            mix = RotMixLinear(cands, bias, bits, SU, SV, block=block, packed=packed).to(device)
            del cands
            parent, child = name.rsplit(".", 1)
            lin.weight = None
            setattr(modules[parent], child, mix)
            mixes[name] = mix
        torch.cuda.empty_cache()
    return mixes


def export_schema_groups(mixes, bits, budget, codes_dir, model_name):
    """Group-level schema + exact-budget repair on whole groups (same heap rule
    as diff_search.export_schema, unit = one 16-row group)."""
    layers = {}
    for name, m in mixes.items():
        g = m.logits.argmax(-1).tolist()
        layers[name] = {
            "rotated_basis": True,
            "block": m.block,
            "group_formats": g,
            "formats": [f"qtip_{b}bit" for b in bits],
            "num_param": m.nparam,
            "out": m.out_features,
            "in": m.in_features,
        }

    def gsize(m, gi):
        return min(m.block, m.out_features - gi * m.block) * m.in_features

    def lbits(name):
        m = mixes[name]
        L = layers[name]
        return sum(float(bits[c]) * gsize(m, gi) for gi, c in enumerate(L["group_formats"]))

    total_p = sum(m.nparam for m in mixes.values())
    wb = sum(lbits(n) for n in layers)
    eff_pre = wb / total_p
    psoft = {n: F.softmax(m.logits, dim=-1) for n, m in mixes.items()}
    heap, uid, ndown = [], 0, 0
    for name, m in mixes.items():
        for gi, ci in enumerate(layers[name]["group_formats"]):
            if ci > 0:
                c = (psoft[name][gi, ci] - psoft[name][gi, ci - 1]).item()
                heapq.heappush(heap, (c, uid, name, gi, ci))
                uid += 1
    while heap and wb / total_p > budget:
        c, _u, name, gi, ci = heapq.heappop(heap)
        m = mixes[name]
        wb += (float(bits[ci - 1]) - float(bits[ci])) * gsize(m, gi)
        layers[name]["group_formats"][gi] = ci - 1
        ndown += 1
        if ci - 1 > 0:
            c2 = (psoft[name][gi, ci - 1] - psoft[name][gi, ci - 2]).item()
            heapq.heappush(heap, (c2, uid, name, gi, ci - 1))
            uid += 1
    for name in layers:
        layers[name]["bits_per_value"] = lbits(name) / mixes[name].nparam
    nsel = sum(m.nlog for m in mixes.values())
    sel_bpw = nsel * math.log2(len(bits)) / total_p
    return {
        "effective_bits": wb / total_p,
        "effective_bits_before_repair": eff_pre,
        "repair_downgrades": ndown,
        "selector_overhead_bpw": sel_bpw,
        "effective_bits_overhead": wb / total_p + sel_bpw,
        "num_selectors": nsel,
        "layers": layers,
        "codes_dir": codes_dir,
        "bits": list(bits),
        "model_name": model_name,
        "method": "diff_search_alm_rotated_basis_qtip",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="out/rotated/Qwen3-8B")
    ap.add_argument("--codes_dir", default=qc.CODES)
    ap.set_defaults(bits=[2.0, 3.0, 4.0])
    ap.add_argument("--budget", type=float, required=True)
    ap.add_argument("--out", required=True)

    ap.add_argument("--nsamples", type=int, default=128)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--rho", type=float, default=1.0)
    ap.add_argument("--tau_start", type=float, default=2.0)
    ap.add_argument("--tau_end", type=float, default=0.05)
    ap.add_argument("--hard_warmup", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--calib", default="c4:train")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument(
        "--max_steps", type=int, default=None, help="Stop after N optimizer steps without exporting"
    )
    ap.add_argument(
        "--max_layers", type=int, default=None, help="Limit the search to the first N layers"
    )
    args = ap.parse_args()
    if not 2 <= args.budget <= 4:
        ap.error("Budget must be between 2 and 4 bits")
    for K in args.bits:
        qc.qq.get_codebook(int(K), args.device)
    transformers.set_seed(args.seed)
    device = args.device
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map=device
    )
    if args.max_layers:
        model.model.layers = model.model.layers[: args.max_layers]
    for p in model.parameters():
        p.requires_grad = False
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.train()
    tok = transformers.AutoTokenizer.from_pretrained(args.model, use_fast=True)
    mixes = swap_in(model, args.codes_dir, args.bits, device, 16, packed=True)

    gc.collect()
    torch.cuda.empty_cache()
    nlog = sum(m.nlog for m in mixes.values())
    print(
        f"[rot] {len(mixes)} RotMixLinear, {nlog} row-group selectors (block=16); "
        f"mem {torch.cuda.memory_allocated() / 1e9:.1f}GB",
        flush=True,
    )
    windows = get_windows(tok, args.seqlen, args.nsamples, args.seed, calib=args.calib)
    teacher = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map=device
    )
    if args.max_layers:
        teacher.model.layers = teacher.model.layers[: args.max_layers]
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    logits = [m.logits for m in mixes.values()]
    opt = torch.optim.Adam(logits, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(windows))
    lam, rho, step = 0.0, args.rho, 0
    t0 = time.time()
    for epoch in range(args.epochs):
        frac = epoch / max(args.epochs - 1, 1)
        tau = args.tau_end + 0.5 * (args.tau_start - args.tau_end) * (1 + math.cos(math.pi * frac))
        hard_now = frac >= args.hard_warmup
        for m in mixes.values():
            m.tau = tau
            m.hard = hard_now
        order = list(range(len(windows)))
        random.Random(epoch).shuffle(order)
        gsum = 0.0
        for wi in order:
            w = windows[wi].to(device)
            logit = model(w).logits.float()
            with torch.no_grad():
                t_lp = F.log_softmax(teacher(w).logits.float(), dim=-1)
            s_lp = F.log_softmax(logit, dim=-1)
            task = (t_lp.exp() * (t_lp - s_lp)).sum(-1).mean()
            b = avg_bits(mixes, mode="ste")
            g = b - args.budget
            loss = task + lam * g + 0.5 * rho * g * g
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(logits, 1.0)
            opt.step()
            sched.step()
            gsum += g.item()
            step += 1
            if args.max_steps and step >= args.max_steps:
                print(
                    f"[short run] {step} steps {time.time() - t0:.0f}s kl={task.item():.4f} "
                    f"peak={torch.cuda.max_memory_allocated() / 1e9:.1f}GB",
                    flush=True,
                )
                return
        lam += rho * gsum / len(windows)
        print(
            f"[E{epoch + 1}/{args.epochs}] kl={task.item():.4f} soft_bits={avg_bits(mixes, 'soft').item():.4f} "
            f"hard_bits={avg_bits(mixes, 'hard').item():.4f} g={gsum / len(windows):+.4f} lam={lam:.4f} "
            f"tau={tau:.2f} ({time.time() - t0:.0f}s)",
            flush=True,
        )
    train_s = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1e9
    schema = export_schema_groups(mixes, args.bits, args.budget, args.codes_dir, args.model)
    schema.update(
        {
            "search_seconds": round(train_s, 1),
            "peak_gpu_gb": round(peak, 1),
            "hparams": vars(args),
            "calibration": calib_provenance(
                args.nsamples, args.seqlen, args.seed, calib=args.calib
            ),
        }
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as output:
        json.dump(schema, output)
    hist = collections.Counter()
    for L in schema["layers"].values():
        for c in L["group_formats"]:
            hist[args.bits[c]] += 1
    tot = sum(hist.values())
    print(
        f"[rot] search {train_s:.0f}s peak {peak:.1f}GB; exported eff_bits={schema['effective_bits']:.5f} "
        f"(pre-repair {schema['effective_bits_before_repair']:.4f}, {schema['repair_downgrades']} downgrades) "
        f"frac={ {b: round(c / tot, 3) for b, c in sorted(hist.items())} } -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
