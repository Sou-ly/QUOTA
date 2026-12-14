#!/usr/bin/env python3
"""Learn a bit allocation over fixed candidate weights.

MixLinear blends weights with temperature-scaled softmax gates. With the
paper settings, the forward pass switches to hard choices after warmup and
uses the soft mixture for gradients. An augmented Lagrangian penalizes the
difference between the parameter-weighted bit-width and the target. Export
downgrades low-confidence choices if the hard allocation exceeds the budget.
The resulting JSON drives both perplexity and zero-shot evaluation.
"""

import os
import sys

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import heapq
import json
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers

from quota.gptq_utils import load_gptq_checkpoints


class MixLinear(nn.Module):
    """Frozen linear whose weight is a differentiable blend of K candidates."""

    def __init__(
        self,
        cand: torch.Tensor,
        bias,
        bits,
        granularity="layer",
        block=1,
        group_in=128,
        packed=False,
        group=128,
    ):
        super().__init__()
        # cand is [K, out, in] fp16; packed mode stores it as int8 levels with per-group fp16 scales and dequantizes one layer at a time in forward.
        K, out, inf = cand.shape
        self.packed = packed
        self.group = group
        if packed:
            g = group
            ng = (inf + g - 1) // g
            pad = ng * g - inf
            cpad = cand if pad == 0 else F.pad(cand, (0, pad))
            cg = cpad.view(K, out, ng, g)
            scale = cg.abs().amax(dim=3, keepdim=True) / 127.0  # [K,out,ng,1]
            scale = scale.clamp_min(1e-8)
            level = (cg / scale).round().clamp_(-127, 127).to(torch.int8)  # [K,out,ng,g]
            self.register_buffer(
                "cand_q", level.view(K, out, ng * g)[:, :, :inf].contiguous(), persistent=False
            )
            self.register_buffer(
                "cand_scale", scale.squeeze(3).to(torch.float16), persistent=False
            )  # [K,out,ng]
            self._ng = ng
        else:
            self.register_buffer("cand", cand, persistent=False)
        self.register_buffer("bits", torch.tensor(bits, dtype=torch.float32, device=cand.device))
        self.bias = bias  # frozen tensor or None
        self.tau = 1.0
        self.hard = False  # set per-epoch by the training loop (hard-forward STE)
        self.out_features = out
        self.in_features = inf
        self.nparam = out * inf
        # granularity picks the logit-group axis: output rows for layer, channel and block, input column groups for vector.
        self.granularity = granularity
        self.block = block
        self.group_in = group_in
        if granularity == "layer":
            nlog = 1
        elif granularity == "channel":
            nlog = out
        elif granularity == "block":
            nlog = (out + block - 1) // block
        elif granularity == "vector":
            nlog = (inf + group_in - 1) // group_in
        else:
            raise ValueError(granularity)
        self.nlog = nlog
        self.logits = nn.Parameter(torch.zeros(nlog, K, device=cand.device))
        # group_w is the fraction of the layer's params each logit group controls, used for bit accounting.
        if granularity == "block":
            counts = torch.full((nlog,), float(block))
            counts[-1] = out - block * (nlog - 1)
            self.register_buffer("group_w", counts / out)
        elif granularity == "vector":
            counts = torch.full((nlog,), float(group_in))
            counts[-1] = inf - group_in * (nlog - 1)
            self.register_buffer("group_w", counts / inf)
        else:
            self.register_buffer("group_w", torch.full((nlog,), 1.0 / nlog))

    def _row_probs(self, tau):
        """[out, K] probabilities per output row."""
        p = F.softmax(self.logits / tau, dim=-1)  # [nlog, K]
        if self.granularity == "layer":
            return p.expand(self.out_features, -1)
        if self.granularity == "channel":
            return p
        return p.repeat_interleave(self.block, dim=0)[: self.out_features]

    def _col_probs(self, tau):
        """[in, K] probabilities per input column (vector / per-input-group)."""
        p = F.softmax(self.logits / tau, dim=-1)  # [ngi, K]
        return p.repeat_interleave(self.group_in, dim=0)[: self.in_features]

    def probs(self):  # kept for compat (layer-level mean)
        return F.softmax(self.logits / self.tau, dim=-1).mean(0)

    def expected_bits(self, mode="soft"):
        """Average bits over the layer (param-weighted across logit groups)."""
        if mode == "soft":
            p = F.softmax(self.logits, dim=-1)  # [nlog,K]
            b = (p * self.bits).sum(-1)  # [nlog]
        elif mode == "hard":
            idx = self.logits.argmax(-1)  # [nlog]
            b = self.bits[idx]
        else:  # ste
            p = F.softmax(self.logits, dim=-1)
            hard = torch.zeros_like(p)
            hard.scatter_(-1, self.logits.argmax(-1, keepdim=True), 1.0)
            p_st = hard + (p - p.detach())
            b = (p_st * self.bits).sum(-1)
        return (b * self.group_w).sum()

    def _cand(self):
        """[K, out, in] fp16 candidate weights (dequantized on the fly if packed).
        For packed mode this materializes only the current layer's K candidates,
        which are freed after the layer's forward — resident storage stays int8."""
        if not self.packed:
            return self.cand
        g = self.group
        # [K,out,ng] -> [K,out,ng,g] (each group's scale broadcast to its g cols) -> [K,out,in]
        scale = self.cand_scale.unsqueeze(-1).expand(-1, -1, -1, g)
        scale = scale.reshape(scale.shape[0], scale.shape[1], -1)[:, :, : self.in_features]
        return self.cand_q.to(torch.float16) * scale.to(torch.float16)

    def forward(self, x):
        cand = self._cand()
        vector = self.granularity == "vector"
        # selection probs along the input axis for vector, else the output axis
        p = (self._col_probs(self.tau) if vector else self._row_probs(self.tau)).to(cand.dtype)
        if self.hard:
            # the forward pass uses the argmax candidate while gradients flow through the soft probabilities, so training matches the deployed weights.
            idx = p.argmax(-1, keepdim=True)
            hard = torch.zeros_like(p).scatter_(-1, idx, 1.0)
            p = hard + (p - p.detach())
        if vector:
            # W[o,i] = sum_k p[i,k] cand[k,o,i], one format per input column
            W = torch.einsum("ik,koi->oi", p, cand)
        else:
            # W[o,i] = sum_k p[o,k] cand[k,o,i], one format per output row
            W = torch.einsum("ok,koi->oi", p, cand)
        return F.linear(x, W.to(x.dtype), self.bias)


def swap_in_mixlinears(
    model,
    layer_weights,
    bits,
    device="cuda",
    granularity="layer",
    block=1,
    group_in=128,
    packed=False,
    group=128,
    shard=False,
):
    # shard=True places each layer's candidates on the device its original linear lives on, so a sharded forward never crosses devices inside a layer.
    modules = dict(model.named_modules())
    mixes = {}
    for name in list(layer_weights.keys()):
        if name not in modules or not isinstance(modules[name], nn.Linear):
            continue
        lin = modules[name]
        dev = lin.weight.device if shard else device
        cand = torch.stack(
            [w.to(device=dev, dtype=torch.float16) for w in layer_weights[name]], dim=0
        )
        bias = lin.bias.detach() if lin.bias is not None else None
        mix = MixLinear(
            cand,
            bias,
            bits,
            granularity=granularity,
            block=block,
            group_in=group_in,
            packed=packed,
            group=group,
        ).to(dev)
        del cand  # fp16 stack freed; packed mode keeps only int8 + scales
        parent_name = name.rsplit(".", 1)[0]
        child = name.rsplit(".", 1)[1]
        # free the original fp16 weight before installing the MixLinear
        lin.weight = None
        setattr(modules[parent_name], child, mix)
        mixes[name] = mix
    del modules
    import gc

    gc.collect()
    torch.cuda.empty_cache()
    return mixes


# calibration windows come from quota.calib so every pipeline stage uses the same C4 train shard, and get_windows is re-imported here because scripts/codebook_ldlq.py imports it from this module.
from quota.calib import get_windows, provenance as calib_provenance  # noqa: E402


def avg_bits(mixes, mode="ste", acc_device=None):
    """Average bits over all quantized params. mode: 'ste'|'hard'|'soft'.
    'ste' makes the constraint control the *exported* (argmax) allocation while
    still giving gradients — fixes the soft/hard budget drift. Works for any
    granularity via MixLinear.expected_bits.
    acc_device: device to accumulate on (needed when layers are sharded across
    GPUs so cross-device tensors don't clash); defaults to the first layer's."""
    if acc_device is None:
        acc_device = next(iter(mixes.values())).logits.device
    tot_b, tot_p = 0.0, 0
    for m in mixes.values():
        tot_b = tot_b + m.expected_bits(mode).to(acc_device) * m.nparam
        tot_p += m.nparam
    return tot_b / tot_p


def _row_choices(m):
    """Per-output-row candidate index [out]."""
    idx = m.logits.argmax(-1)  # [nlog]
    if m.granularity == "layer":
        return idx.expand(m.out_features)
    if m.granularity == "channel":
        return idx
    return idx.repeat_interleave(m.block)[: m.out_features]


def export_schema(mixes, model_name, ckpt_paths, bits, budget=None):
    """Emit a schema. Per-layer -> {format_idx}; finer -> {channel_wise,
    channel_formats}. Compatible with Supernet.apply_schema."""
    layers = {}

    def _vec_counts(m):  # params per input-group [nlog]
        cnt = [m.group_in] * (m.nlog - 1) + [m.in_features - m.group_in * (m.nlog - 1)]
        return [m.out_features * c for c in cnt]

    for name, m in mixes.items():
        if m.granularity == "layer":
            idx = int(m.logits.argmax(-1).item())
            layers[name] = {
                "format": f"gptq_{float(bits[idx])}bit",
                "format_idx": idx,
                "bits_per_value": float(bits[idx]),
                "num_param": m.nparam,
            }
        elif m.granularity == "vector":
            igf = m.logits.argmax(-1).tolist()  # [ngi] one format per input-group
            npc = _vec_counts(m)
            bpv = sum(float(bits[igf[gi]]) * npc[gi] for gi in range(m.nlog)) / m.nparam
            layers[name] = {
                "vector_wise": True,
                "group_in": m.group_in,
                "formats": [f"gptq_{float(b)}bit" for b in bits],
                "input_group_formats": igf,
                "bits_per_value": float(bpv),
                "num_param": m.nparam,
            }
        else:  # channel / block  (per output row)
            ch = _row_choices(m).tolist()
            bpv = sum(bits[i] for i in ch) / len(ch)
            layers[name] = {
                "channel_wise": True,
                "formats": [f"gptq_{float(b)}bit" for b in bits],
                "channel_formats": ch,
                "bits_per_value": float(bpv),
                "num_param": m.nparam,
            }
    total_b = sum(layer["bits_per_value"] * layer["num_param"] for layer in layers.values())
    total_p = sum(layer["num_param"] for layer in layers.values())
    eff = total_b / total_p
    # downgrade the least confident units until the effective bits fit the budget, so the exported allocation matches the target.
    if budget is not None and eff > budget:
        # a min-heap keyed on confidence lets a unit descend several bit levels, which a single pass over units could not do.
        assert list(bits) == sorted(bits), "gptq_bits must be ascending for budget projection"
        psoft = {name: F.softmax(m.logits, dim=-1) for name, m in mixes.items()}  # [nlog,K]

        def _conf(name, grp, ci):
            p = psoft[name]
            return (p[grp, ci] - p[grp, ci - 1]).item()

        heap = []  # (conf, uid, name, kind, key, ci, npar_in_unit, grp)
        uid = 0
        for name, m in mixes.items():
            L = layers[name]
            if m.granularity == "layer":
                ci = L["format_idx"]
                if ci > 0:
                    heapq.heappush(
                        heap, (_conf(name, 0, ci), uid, name, "layer", None, ci, m.nparam, 0)
                    )
                    uid += 1
            elif m.granularity == "vector":
                npc = _vec_counts(m)
                for gi, ci in enumerate(L["input_group_formats"]):
                    if ci > 0:
                        heapq.heappush(
                            heap, (_conf(name, gi, ci), uid, name, "vec", gi, ci, npc[gi], gi)
                        )
                        uid += 1
            else:
                inf = m.in_features
                for r, ci in enumerate(L["channel_formats"]):
                    if ci > 0:
                        grp = r if m.granularity == "channel" else r // m.block
                        heapq.heappush(
                            heap, (_conf(name, grp, ci), uid, name, "row", r, ci, inf, grp)
                        )
                        uid += 1
        wb = total_b
        while heap and wb / total_p > budget:
            conf, _u, name, kind, key, ci, npar, grp = heapq.heappop(heap)
            newb = float(bits[ci - 1])
            oldb = float(bits[ci])
            L = layers[name]
            if kind == "layer":
                wb += (newb - oldb) * L["num_param"]
                L["format_idx"] = ci - 1
                L["bits_per_value"] = newb
                L["format"] = f"gptq_{newb}bit"
            elif kind == "vec":
                wb += (newb - oldb) * npar
                L["input_group_formats"][key] = ci - 1
            else:
                wb += (newb - oldb) * npar
                L["channel_formats"][key] = ci - 1
            if ci - 1 > 0:  # can descend further next time it surfaces
                heapq.heappush(
                    heap, (_conf(name, grp, ci - 1), uid, name, kind, key, ci - 1, npar, grp)
                )
                uid += 1
        for name, m in mixes.items():  # refresh avg bpv after downgrades
            L = layers[name]
            if L.get("channel_wise"):
                L["bits_per_value"] = sum(bits[i] for i in L["channel_formats"]) / len(
                    L["channel_formats"]
                )
            elif L.get("vector_wise"):
                npc = _vec_counts(m)
                L["bits_per_value"] = (
                    sum(float(bits[L["input_group_formats"][gi]]) * npc[gi] for gi in range(m.nlog))
                    / m.nparam
                )
        eff = wb / total_p
    # effective_bits_overhead adds the log2(K) bits each independent selector costs, which the nominal effective_bits omits.
    K = len(bits)
    sel_bits = math.log2(K) if K > 1 else 0.0
    overhead_b = sum(m.nlog * sel_bits for m in mixes.values())
    sel_overhead_bpw = overhead_b / total_p
    return {
        "block_level": False,
        "effective_bits": eff,
        "effective_bits_overhead": eff + sel_overhead_bpw,
        "selector_overhead_bpw": sel_overhead_bpw,
        "num_selectors": sum(m.nlog for m in mixes.values()),
        "num_layers": len(layers),
        "layers": layers,
        "gptq_checkpoints": ckpt_paths,
        "gptq_bits": list(bits),
        "model_name": model_name,
        "method": "diff_search_alm",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--gptq_checkpoints", nargs="+", required=True)
    ap.add_argument("--gptq_bits", nargs="+", type=float, required=True)
    ap.add_argument("--budget", type=float, required=True)
    ap.add_argument("--out", required=True, help="schema.json output path")
    # defaults come from a hyperparameter sweep on the 1.7B per-channel setting, where nsamples mattered most.
    ap.add_argument("--nsamples", type=int, default=128)
    ap.add_argument(
        "--calib",
        default="c4:train",
        help="calibration corpus:split (default c4:train, the paper protocol; "
        "wikitext2:train exists for the AMQ-matched Llama head-to-head)",
    )
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument(
        "--objective",
        choices=["ce", "kl"],
        default="kl",
        help="ce = data cross-entropy (overfits ppl, hurts downstream); "
        "kl = distill toward fp16 teacher logits (preserves capability)",
    )
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--rho", type=float, default=1.0)
    ap.add_argument("--tau_start", type=float, default=2.0)
    ap.add_argument("--tau_end", type=float, default=0.05)
    ap.add_argument("--batch_tokens", type=int, default=2048)
    ap.add_argument(
        "--granularity",
        choices=["layer", "channel", "block", "vector"],
        default="layer",
        help="format-selection granularity: per-layer, per-output-channel, per output "
        "row-block, or per input-column-group (vector, shared across rows)",
    )
    ap.add_argument(
        "--block", type=int, default=128, help="row-block size when --granularity block"
    )
    ap.add_argument(
        "--group_in",
        type=int,
        default=128,
        help="input-column-group size when --granularity vector (align with g128 quant groups)",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--student_device", default="cuda", help="device for the student+candidates (e.g. cuda:0)"
    )
    ap.add_argument(
        "--student_devices",
        default=None,
        help="comma-separated GPU list to SHARD the student across (e.g. '0,1'). "
        "Needed for K=3 menus at 32B where all candidate sets can't fit on "
        "one 80GB GPU. Candidates are co-located per-layer with the sharded "
        "weights; embeddings/first layer sit on the first listed GPU (which "
        "must differ from --teacher_device). Overrides --student_device.",
    )
    ap.add_argument(
        "--teacher_device",
        default=None,
        help="device for the fp16 KL teacher; default = student_device. "
        "Put on a 2nd GPU (e.g. cuda:1) to fit large models, since "
        "the K candidate copies dominate the student GPU's memory.",
    )
    ap.add_argument(
        "--hard_forward",
        action="store_true",
        help="use the argmax candidate weight in the forward (STE gradients) "
        "instead of the soft weight-blend. Makes the training objective "
        "equal the DEPLOYED (argmax) objective — removes the blend bias "
        "that lets low-bit channels hide behind high-bit neighbors.",
    )
    ap.add_argument(
        "--hard_warmup",
        type=float,
        default=0.4,
        help="fraction of epochs to keep the soft blend before switching to "
        "hard-forward (lets logits differentiate under high tau first)",
    )
    ap.add_argument(
        "--grad_checkpoint",
        action="store_true",
        help="gradient checkpointing to cut activation memory (slower)",
    )
    ap.add_argument(
        "--packed",
        action="store_true",
        help="store candidates as int8 levels + per-group fp16 scale "
        "(near-lossless, ~2x less resident memory); dequant per layer "
        "in forward. Enables 12-16B supernets on 80GB GPUs.",
    )
    ap.add_argument("--group", type=int, default=128, help="quant group size for --packed")
    args = ap.parse_args()

    transformers.set_seed(args.seed)
    # when sharding, build a device_map restricted to the student GPUs so no student layer lands on the teacher GPU.
    shard = False
    sdevs = None
    if args.student_devices:
        sdevs = [f"cuda:{d.strip().replace('cuda:', '')}" for d in args.student_devices.split(",")]
        shard = len(sdevs) > 1
    if shard:
        device = sdevs[0]
        tdev = args.teacher_device or None
        assert tdev is not None and tdev not in sdevs, (
            "--teacher_device must be a GPU NOT in --student_devices when sharding"
        )
        student_ids = {int(d.split(":")[1]) for d in sdevs}
        max_memory = {}
        for i in range(torch.cuda.device_count()):
            free_gb = torch.cuda.get_device_properties(i).total_memory / 1e9
            # leave ~6GB headroom on student GPUs for activations/KL vocab tensors
            max_memory[i] = f"{int(free_gb - 6)}GiB" if i in student_ids else "0GiB"
        device_map_arg = "auto"
        model_kwargs = dict(device_map=device_map_arg, max_memory=max_memory)
    else:
        device = args.student_device
        tdev = args.teacher_device or device
        model_kwargs = dict(device_map=device)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, **model_kwargs
    )
    for p in model.parameters():
        p.requires_grad = False
    if args.grad_checkpoint:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
        # gradient checkpointing only activates in train() mode, and train() is safe here because the model has no dropout.
        model.train()
    else:
        model.eval()
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, use_fast=True)

    layer_weights, bits = load_gptq_checkpoints(args.gptq_checkpoints, args.gptq_bits, device="cpu")
    mixes = swap_in_mixlinears(
        model,
        layer_weights,
        bits,
        device,
        granularity=args.granularity,
        block=args.block,
        group_in=args.group_in,
        packed=args.packed,
        group=args.group,
        shard=shard,
    )
    del layer_weights
    import gc

    gc.collect()
    torch.cuda.empty_cache()
    nlog = sum(m.nlog for m in mixes.values())
    student_ids_list = (
        [int(d.split(":")[1]) for d in sdevs] if shard else [torch.device(device).index or 0]
    )
    if torch.cuda.is_available():
        mem = " ".join(
            f"cuda:{i}={torch.cuda.memory_allocated(i) / 1e9:.1f}GB" for i in student_ids_list
        )
        print(
            f"[diff] student GPU mem after setup: {mem} "
            f"(/{torch.cuda.get_device_properties(student_ids_list[0]).total_memory / 1e9:.0f}GB each)"
        )
    print(
        f"[diff] {len(mixes)} MixLinear layers, K={len(bits)} candidates {bits}, "
        f"granularity={args.granularity} ({nlog} logit groups), student={device} teacher={tdev}"
    )

    windows = get_windows(tokenizer, args.seqlen, args.nsamples, args.seed, calib=args.calib)
    print(f"[diff] {len(windows)} calib windows x {args.seqlen} ({args.calib})")

    # the KL objective uses a frozen fp16 teacher, optionally on a second GPU so it does not share memory with the candidates.
    teacher = None
    if args.objective == "kl":
        teacher = transformers.AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.float16, device_map=tdev
        )
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False
        print(f"[diff] fp16 teacher on {tdev} for KL distillation")

    logits = [m.logits for m in mixes.values()]
    opt = torch.optim.Adam(logits, lr=args.lr)
    total_steps = args.epochs * len(windows)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    lam = 0.0
    rho = args.rho
    loss_fct = nn.CrossEntropyLoss()
    step = 0
    t0 = time.time()
    for epoch in range(args.epochs):
        frac = epoch / max(args.epochs - 1, 1)
        tau = args.tau_end + 0.5 * (args.tau_start - args.tau_end) * (1 + math.cos(math.pi * frac))
        hard_now = args.hard_forward and (frac >= args.hard_warmup)
        for m in mixes.values():
            m.tau = tau
            m.hard = hard_now
        import random

        order = list(range(len(windows)))
        random.Random(epoch).shuffle(order)
        gsum = 0.0
        for wi in order:
            w = windows[wi].to(device)
            out = model(w)
            logit = out.logits.float()
            # when sharded, logits live on the lm_head device, so all loss math happens there.
            odev = logit.device
            if teacher is not None:
                with torch.no_grad():
                    t_logit = teacher(w.to(tdev)).logits.float().to(odev)
                # forward KL(teacher || student), summed over vocab, mean over tokens
                t_lp = F.log_softmax(t_logit, dim=-1)
                s_lp = F.log_softmax(logit, dim=-1)
                task = (t_lp.exp() * (t_lp - s_lp)).sum(-1).mean()
            else:
                task = loss_fct(logit[:, :-1, :].reshape(-1, logit.size(-1)), w[:, 1:].reshape(-1))
            ce = task
            b = avg_bits(mixes, mode="ste").to(odev)  # constrain the argmax allocation
            g = b - args.budget
            loss = ce + lam * g + 0.5 * rho * g * g
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(logits, 1.0)
            opt.step()
            sched.step()
            gsum += g.item()
            step += 1
        # ALM dual update
        gmean = gsum / len(windows)
        lam += rho * gmean
        hard_b = avg_bits(mixes, mode="hard").item()
        soft_b = avg_bits(mixes, mode="soft").item()
        print(
            f"[E{epoch + 1}/{args.epochs}] ce={ce.item():.4f} soft_bits={soft_b:.4f} "
            f"hard_bits={hard_b:.4f} g={gmean:+.4f} lam={lam:.4f} tau={tau:.2f} "
            f"({time.time() - t0:.0f}s)"
        )

    train_s = time.time() - t0
    peak_gb = (
        max(torch.cuda.max_memory_allocated(i) for i in student_ids_list) / 1e9
        if torch.cuda.is_available()
        else 0.0
    )
    if torch.cuda.is_available():
        per = " ".join(
            f"cuda:{i}={torch.cuda.max_memory_allocated(i) / 1e9:.1f}GB" for i in student_ids_list
        )
        print(
            f"[diff] search wall-clock={train_s:.0f}s  peak student GPU mem (max)={peak_gb:.1f}GB [{per}]"
        )

    schema = export_schema(mixes, args.model, args.gptq_checkpoints, bits, budget=args.budget)
    schema["search_seconds"] = round(train_s, 1)
    schema["peak_gpu_gb"] = round(peak_gb, 1)
    schema["hparams"] = {
        "lr": args.lr,
        "epochs": args.epochs,
        "nsamples": args.nsamples,
        "rho": args.rho,
        "tau_start": args.tau_start,
        "tau_end": args.tau_end,
        "seqlen": args.seqlen,
        "granularity": args.granularity,
        "block": args.block,
        "group_in": args.group_in,
    }
    # record the calibration provenance in the schema file.
    schema["calibration"] = calib_provenance(
        args.nsamples, args.seqlen, args.seed, calib=args.calib
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(schema, f, indent=2)
    import collections

    # global histogram over all logit groups (rows for fine granularity)
    hist = collections.Counter()
    for m in mixes.values():
        for i in m.logits.argmax(-1).tolist():  # per selector-group (rows or input-groups)
            hist[float(bits[i])] += 1
    total = sum(hist.values())
    frac = {b: round(c / total, 3) for b, c in sorted(hist.items())}
    print(
        f"[diff] exported schema eff_bits={schema['effective_bits']:.4f} "
        f"granularity={args.granularity} choice_frac={frac} -> {args.out}"
    )


if __name__ == "__main__":
    main()
