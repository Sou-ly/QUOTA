#!/usr/bin/env python3
"""Fast perplexity evaluator for the bit-allocation inner loop.

Computes wikitext2 (and optionally c4) perplexity for one of:
  --mode fp16     : the unquantized model
  --mode uniform  : a single fake-quant checkpoint (load_state_dict)
  --mode schema   : a mixed-precision schema applied via the supernet provider

Standard GPTQ/OWQ protocol: concatenate the test split, slide a seqlen window,
sum NLL over all non-overlapping windows, report exp(mean NLL).

Kept deliberately independent of the training pipeline so numbers reflect only
the quantized weights.
"""

import os
import sys

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# project root (parent of scripts/) so `import quota` works
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import json
import time

import torch
import torch.nn as nn
import transformers


def get_wikitext2_testenc(tokenizer, seqlen):
    from datasets import load_dataset

    test = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    enc = tokenizer("\n\n".join(test["text"]), return_tensors="pt")
    return enc.input_ids


def get_c4_testenc(tokenizer, seqlen, nsamples=256, seed=0):
    from datasets import load_dataset

    val = load_dataset(
        "allenai/c4",
        "en",
        data_files={"validation": "en/c4-validation.00000-of-00008.json.gz"},
        split="validation",
    )
    import random

    random.seed(seed)
    parts = []
    for _ in range(nsamples):
        while True:
            i = random.randint(0, len(val) - 1)
            enc = tokenizer(val[i]["text"], return_tensors="pt")
            if enc.input_ids.shape[1] > seqlen:
                break
        j = random.randint(0, enc.input_ids.shape[1] - seqlen - 1)
        parts.append(enc.input_ids[:, j : j + seqlen])
    return torch.cat(parts, dim=1)


@torch.no_grad()
def eval_ppl(model, input_ids, seqlen, device="cuda"):
    n = input_ids.shape[1] // seqlen
    nlls = []
    loss_fct = nn.CrossEntropyLoss(reduction="sum")
    model.eval()
    for i in range(n):
        batch = input_ids[:, i * seqlen : (i + 1) * seqlen].to(device)
        out = model(batch)
        logits = out.logits.float()
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = batch[:, 1:].contiguous()
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        nlls.append(loss.item())
    total_tokens = n * (seqlen - 1)
    ppl = torch.exp(torch.tensor(sum(nlls) / total_tokens))
    return ppl.item()


def load_model(model_name, dtype=torch.float16):
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="cuda",
        trust_remote_code=False,
    )
    model.eval()
    return model


def apply_uniform(model, ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
    missing, unexpected = model.load_state_dict(sd, strict=False)
    # these checkpoints always contain a full state_dict, so any missing or unexpected key means the load failed and part of the model would stay fp16
    real_missing = [k for k in missing if k.endswith(".weight") or k.endswith(".bias")]
    if real_missing or unexpected:
        raise RuntimeError(
            f"[uniform] state_dict from {ckpt_path} did not match the model: "
            f"{len(real_missing)} missing param key(s) (first: {real_missing[:3]}), "
            f"{len(unexpected)} unexpected key(s) (first: {list(unexpected)[:3]}). "
            f"The model would be left partially or entirely FP16."
        )
    del ck, sd
    return model


def apply_schema(model, schema_path, ckpt_paths, bits):
    from quota import Supernet, provider_from_schema

    with open(schema_path) as f:
        schema = json.load(f)
    ckpt_paths = ckpt_paths or schema.get("gptq_checkpoints")
    bits = bits or schema.get("gptq_bits")
    provider = provider_from_schema(schema, ckpt_paths, bits)
    model, eff_bits = Supernet.apply_schema(model, schema, provider)
    return model, eff_bits, schema


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=["fp16", "uniform", "schema"], required=True)
    ap.add_argument("--checkpoint", default=None, help="uniform fake ckpt")
    ap.add_argument("--schema", default=None)
    ap.add_argument("--gptq_checkpoints", nargs="+", default=None)
    ap.add_argument("--gptq_bits", nargs="+", type=float, default=None)
    ap.add_argument("--datasets", nargs="+", default=["wikitext2"])
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None, help="write result json here")
    ap.add_argument("--tag", default="", help="label for the result")
    ap.add_argument(
        "--dtype",
        choices=["float16", "bfloat16"],
        default="float16",
        help="bfloat16 avoids fp16 activation overflow (NaN logits) seen at 32B uniform",
    )
    args = ap.parse_args()

    transformers.set_seed(args.seed)
    t0 = time.time()
    model = load_model(args.model, dtype=getattr(torch, args.dtype))
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, use_fast=True)

    eff_bits = None
    if args.mode == "uniform":
        assert args.checkpoint, "--checkpoint required for uniform"
        model = apply_uniform(model, args.checkpoint)
    elif args.mode == "schema":
        assert args.schema, "--schema required"
        model, eff_bits, schema = apply_schema(
            model, args.schema, args.gptq_checkpoints, args.gptq_bits
        )
        total_b = sum(v["bits_per_value"] * v["num_param"] for v in schema["layers"].values())
        total_p = sum(v["num_param"] for v in schema["layers"].values())
        eff_bits = total_b / total_p

    load_s = time.time() - t0
    results = {}
    for ds in args.datasets:
        te = (get_wikitext2_testenc if ds == "wikitext2" else get_c4_testenc)(
            tokenizer, args.seqlen
        )
        t1 = time.time()
        ppl = eval_ppl(model, te, args.seqlen)
        results[ds] = round(ppl, 4)
        print(f"[{args.tag or args.mode}] {ds} ppl={ppl:.4f}  ({time.time() - t1:.1f}s eval)")

    out = {
        "model": args.model,
        "mode": args.mode,
        "tag": args.tag,
        "checkpoint": args.checkpoint,
        "schema": args.schema,
        "eff_bits": eff_bits,
        "ppl": results,
        "load_s": round(load_s, 1),
    }
    print("RESULT " + json.dumps(out))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    main()
