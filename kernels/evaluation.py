"""Quality measurements on packed models using the paper evaluation protocol."""

import json
import math
import time
from scripts import ppl_eval
import argparse
from pathlib import Path
import torch
import transformers
from safetensors.torch import load_file
from .benchmark_utils import decoder_linears


def run_eval(model, tok, what, tasks, out, tag, extra):
    res = {"tag": tag, **extra}
    if "ppl" in what:
        te = ppl_eval.get_wikitext2_testenc(tok, 2048)
        t1 = time.time()
        res["ppl_wikitext2"] = round(ppl_eval.eval_ppl(model, te, 2048), 4)
        print(
            f"[{tag}] wikitext2 ppl={res['ppl_wikitext2']:.4f} ({time.time() - t1:.0f}s)",
            flush=True,
        )
    if "tasks" in what:
        from lm_eval import evaluator
        from lm_eval.models.huggingface import HFLM

        lm = HFLM(pretrained=model, tokenizer=tok, batch_size=8)
        r = evaluator.simple_evaluate(model=lm, tasks=tasks, num_fewshot=0, batch_size=8)
        acc, se = {}, {}
        for t, v in r["results"].items():
            for key in ("acc_norm,none", "acc,none"):
                if key in v:
                    acc[t] = round(v[key], 4)
                    s = v.get(key.replace(",none", "_stderr,none"))
                    if isinstance(s, (int, float)):
                        se[t] = round(s, 4)
                    break
        res["acc"] = acc
        res["stderr"] = se
        res["mean_acc"] = round(sum(acc.values()) / len(acc), 4)
        res["mean_stderr"] = round(math.sqrt(sum(s * s for s in se.values())) / len(acc), 4)
        print(f"[{tag}] mean 0-shot acc={res['mean_acc']} {acc}", flush=True)
    print("RESULT " + json.dumps(res), flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=2) + "\n")
    return res


def install_gptq(model, path):
    """Replace the decoder projections with packed CUDA linears."""
    from .gptq.linear import FusedMixedLinear
    from .gptq.pack import unpack

    t = load_file(path)
    for name, holder, attr in decoder_linears(model):
        lin = getattr(holder, attr)
        bpr, parts = unpack(t, name)
        fp = {b: (q, s, z, (bpr == b).nonzero().flatten()) for b, (q, s, z) in parts.items()}
        setattr(holder, attr, FusedMixedLinear(fp, lin.in_features, lin.out_features))


def install_qtip(model, path):
    """Decode stored QTIP trellises for the dense quality evaluation."""
    from .qtip.pack import load_weight_fn

    weight = load_weight_fn(path)
    for name, holder, attr in decoder_linears(model):
        _, _, idx, projection = name.split(".", 3)
        getattr(holder, attr).weight.data.copy_(weight(int(idx), projection))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("family", choices=["gptq", "qtip"])
    ap.add_argument("--file", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--what", nargs="+", choices=["ppl", "tasks"], default=["ppl"])
    a = ap.parse_args()
    transformers.set_seed(42)
    model = ppl_eval.load_model(a.model, dtype=torch.float16)
    tok = transformers.AutoTokenizer.from_pretrained(a.model, use_fast=True)

    if a.family == "gptq":
        install_gptq(model, a.file)
        execution = "fused GPTQ"
    else:
        install_qtip(model, a.file)
        execution = "dense QTIP decoded from trellises"
    model.eval()
    torch.cuda.empty_cache()
    run_eval(
        model,
        tok,
        a.what,
        ["arc_challenge", "arc_easy", "boolq", "hellaswag", "openbookqa", "piqa", "winogrande"],
        a.out,
        a.tag,
        {"file": a.file, "execution": execution},
    )


if __name__ == "__main__":
    main()
