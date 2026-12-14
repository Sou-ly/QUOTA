#!/usr/bin/env python3
"""Downstream lm-eval accuracy for fp16 / uniform ckpt / mixed schema.

Reuses scripts/ppl_eval.py loaders so the exact same quantized model is
scored on both perplexity and zero-shot tasks.
"""

import os
import sys

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import json

import torch
import transformers
import ppl_eval  # local


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=["fp16", "uniform", "schema"], required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--schema", default=None)
    ap.add_argument("--gptq_checkpoints", nargs="+", default=None)
    ap.add_argument("--gptq_bits", nargs="+", type=float, default=None)
    ap.add_argument(
        "--tasks",
        nargs="+",
        default=["lambada_openai", "arc_easy", "arc_challenge", "piqa", "winogrande"],
    )
    ap.add_argument("--batch_size", default="auto")
    ap.add_argument("--num_fewshot", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument(
        "--dtype",
        choices=["float16", "bfloat16"],
        default="float16",
        help="bfloat16 avoids fp16 activation overflow (NaN logits) seen at 32B uniform",
    )
    args = ap.parse_args()

    transformers.set_seed(42)
    model = ppl_eval.load_model(args.model, dtype=getattr(torch, args.dtype))
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, use_fast=True)

    eff_bits = None
    if args.mode == "uniform":
        model = ppl_eval.apply_uniform(model, args.checkpoint)
    elif args.mode == "schema":
        model, eff_bits, schema = ppl_eval.apply_schema(
            model, args.schema, args.gptq_checkpoints, args.gptq_bits
        )
        tb = sum(v["bits_per_value"] * v["num_param"] for v in schema["layers"].values())
        tp = sum(v["num_param"] for v in schema["layers"].values())
        eff_bits = tb / tp

    model.eval()
    from lm_eval import evaluator
    from lm_eval.models.huggingface import HFLM

    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=args.batch_size)
    results = evaluator.simple_evaluate(
        model=lm, tasks=args.tasks, num_fewshot=args.num_fewshot, batch_size=args.batch_size
    )
    # extract main acc metric + stderr per task
    acc, stderr = {}, {}
    for t, v in results["results"].items():
        for key in ("acc_norm,none", "acc,none"):
            if key in v:
                acc[t] = round(v[key], 4)
                se = v.get(key.replace(",none", "_stderr,none"))
                if isinstance(se, (int, float)):
                    stderr[t] = round(se, 4)
                break
    mean = round(sum(acc.values()) / len(acc), 4) if acc else None
    # pooled stderr of the mean (tasks independent): sqrt(sum se^2)/n
    import math

    mean_se = (
        round(math.sqrt(sum(s * s for s in stderr.values())) / len(acc), 4) if stderr else None
    )
    out = {
        "model": args.model,
        "mode": args.mode,
        "tag": args.tag,
        "eff_bits": eff_bits,
        "num_fewshot": args.num_fewshot,
        "acc": acc,
        "stderr": stderr,
        "mean_acc": mean,
        "mean_stderr": mean_se,
        "checkpoint": args.checkpoint,
        "schema": args.schema,
    }
    print("TASKRESULT " + json.dumps(out))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
