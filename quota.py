#!/usr/bin/env python3
"""Reproduce one cell of the results table, end to end, from a fresh clone:
rotate the model (once per model), run the backbone quantizer once per
bit-width to get frozen candidate checkpoints, evaluate the uniform
baselines, run the allocation search at each budget, evaluate the result.

    python quota.py --backbone quip --model Qwen/Qwen3-8B
    python quota.py --backbone quarot --model Qwen/Qwen3-8B \\
        --calib c4:train --search-calib c4:train --budgets "2.1 2.2" \\
        --menu "2 3 4" --tasks "arc_challenge boolq piqa"

Defaults are the paper protocol. Runs on whatever GPU CUDA_VISIBLE_DEVICES
selects; for models whose search does not fit one card (14B/32B on 80 GB),
expose two GPUs and set TEACHER_DEV=cuda:1 to move the fp16 teacher.
Idempotent: every stage is skip-guarded on its output, so a re-run after an
interruption resumes where it stopped.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"
SEARCH = ROOT / "quota" / "diff_search.py"


def say(*a):
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())}]", *a, flush=True)


def have(p: Path) -> bool:
    # a crashed step can leave a 0-byte file behind, redo those
    return p.is_file() and p.stat().st_size > 0


def run_stage(what, cmd, log: Path):
    with open(log, "w") as f:
        rc = subprocess.call(
            [sys.executable, "-u"] + [str(c) for c in cmd],
            stdout=f,
            stderr=subprocess.STDOUT,
            cwd=ROOT,
        )
    if rc != 0:
        say(f"FAIL {what} (see {log})")
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--backbone", required=True, choices=["quarot", "quip", "quipsharp", "qtip"])
    ap.add_argument(
        "--model", required=True, help="Hugging Face id (Qwen/Qwen3-8B) or a local model directory"
    )
    ap.add_argument(
        "--calib", default="c4:train", help="corpus:split the backbone quantizer calibrates on"
    )
    ap.add_argument(
        "--search-calib",
        default=None,
        help="corpus:split the allocation search reads (default: --calib)",
    )
    ap.add_argument("--budgets", default="2.1 2.2", help="average-bit targets for the search")
    ap.add_argument("--menu", default="2 3 4", help="candidate bit-widths")
    ap.add_argument(
        "--tasks",
        default="arc_challenge arc_easy boolq hellaswag openbookqa piqa winogrande",
        help="lm-eval task list for the 0-shot suite",
    )
    ap.add_argument("--nsamples", type=int, default=128)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument(
        "--keep-candidates",
        action="store_true",
        help="keep candidate checkpoints when the cell finishes",
    )
    ap.add_argument(
        "--no-baselines",
        action="store_true",
        help="skip the uniform baseline evaluations, run only the search and its evals",
    )
    args = ap.parse_args()

    bb = args.backbone
    search_calib = args.search_calib or args.calib
    budgets = args.budgets.replace(",", " ").split()
    menu_bits = args.menu.replace(",", " ").split()
    tasks = args.tasks.replace(",", " ").split()

    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    model = os.path.basename(args.model.rstrip("/"))
    rot = ROOT / "out" / "rotated" / model
    cand = ROOT / "out" / "candidates" / bb / model
    run = ROOT / "results" / f"{bb}_{model}"
    cand.mkdir(parents=True, exist_ok=True)
    run.mkdir(parents=True, exist_ok=True)

    # 32B is scored in bf16 because fp16 overflows on long prompts
    dtype = "bfloat16" if "32B" in model else "float16"

    say(f"=== {bb} / {model} (candidates={cand} results={run} dtype={dtype}) ===")

    # rotation, reads no data and is shared by all four backbones
    if not (rot / "config.json").is_file():
        say(f"rotate {args.model} -> {rot}")
        rot.parent.mkdir(parents=True, exist_ok=True)
        run_stage(
            "rotate",
            [
                SCRIPTS / "rotate_model.py",
                "--model",
                args.model,
                "--out_dir",
                rot,
                "--seed",
                args.seed,
            ],
            rot.parent / f"rotate_{model}.err",
        )

    # candidate checkpoints, one backbone run per bit-width, written to a
    # temporary name and renamed on success
    def cand_path(b):
        name = {
            "quarot": f"gptq_{b}bit_fake.pth",
            "quip": f"e8_{b}.0bit.pth",
            "quipsharp": f"residual_{b}.0bit.pth",
            "qtip": f"qtip_{b}.0bit.pth",
        }[bb]
        return cand / name

    def gen_candidate(b):
        out = cand_path(b)
        if have(out):
            say(f"  skip candidate {b}bit (have)")
            return
        say(f"  generate {b}bit candidate ({args.calib})")
        if bb == "quarot":
            # OWQ's loader takes a bare corpus name and appends _fake to --save
            ds = {"c4:train": "c4", "wikitext2:train": "wikitext2"}.get(args.calib)
            if ds is None:
                say(f"FAIL: no OWQ mapping for --calib {args.calib}")
                sys.exit(1)
            tmp = cand / f".partial_gptq_{b}bit"
            for t in (f"{tmp}.pth", f"{tmp}_fake.pth"):
                Path(t).unlink(missing_ok=True)
            run_stage(
                f"gptq-{b}bit",
                [
                    SCRIPTS / "run_owq_entry.py",
                    rot,
                    ds,
                    "--wbits",
                    b,
                    "--groupsize",
                    128,
                    "--nsamples",
                    args.nsamples,
                    "--seed",
                    args.seed,
                    "--fake",
                    "--save",
                    f"{tmp}.pth",
                    "--no-eval",
                ],
                cand / f"gen_{b}bit.err",
            )
            os.replace(f"{tmp}_fake.pth", out)
        else:
            fam = {"quip": "e8", "quipsharp": "residual", "qtip": "qtip"}[bb]
            tmp = cand / f".partial_{fam}_{b}.pth"
            tmp.unlink(missing_ok=True)
            run_stage(
                f"{fam}-{b}bit",
                [
                    SCRIPTS / "codebook_ldlq.py",
                    "--model",
                    rot,
                    "--family",
                    fam,
                    "--target_bits",
                    f"{b}.0",
                    "--groupsize",
                    128,
                    "--nsamples",
                    args.nsamples,
                    "--seed",
                    args.seed,
                    "--calib",
                    args.calib,
                    "--save",
                    tmp,
                    "--device",
                    "cuda:0",
                ],
                cand / f"gen_{b}bit.err",
            )
            os.replace(tmp, out)

    for b in menu_bits:
        gen_candidate(b)
    menu = [cand_path(b) for b in menu_bits]

    # evaluation, WikiText-2 test perplexity plus the 0-shot suite
    def evaluate(tag, mode_args):
        if not have(run / f"ppl_{tag}.json"):
            say(f"  eval ppl {tag}")
            run_stage(
                f"ppl {tag}",
                [SCRIPTS / "ppl_eval.py", "--model", rot]
                + mode_args
                + ["--tag", tag, "--dtype", dtype, "--out", run / f"ppl_{tag}.json"],
                run / f"ppl_{tag}.err",
            )
        if not have(run / f"tasks0_{tag}.json"):
            say(f"  eval tasks {tag}")
            run_stage(
                f"tasks {tag}",
                [SCRIPTS / "eval_tasks.py", "--model", rot]
                + mode_args
                + ["--tasks"]
                + tasks
                + [
                    "--num_fewshot",
                    0,
                    "--batch_size",
                    8,
                    "--tag",
                    tag,
                    "--dtype",
                    dtype,
                    "--out",
                    run / f"tasks0_{tag}.json",
                ],
                run / f"tasks0_{tag}.err",
            )

    def schema_args(tag):
        return (
            ["--mode", "schema", "--schema", run / f"schema_{tag}.json", "--gptq_checkpoints"]
            + menu
            + ["--gptq_bits"]
            + menu_bits
        )

    # uniform baselines from the same candidate files, skippable because they
    # cost two full evaluations and the table already reports them
    if not args.no_baselines:
        for b in menu_bits[:2]:
            evaluate(f"u{b}", ["--mode", "uniform", "--checkpoint", cand_path(b)])

    # the search, one run per budget
    for budget in budgets:
        tag = "mix_b" + budget.replace(".", "_")
        if not have(run / f"schema_{tag}.json"):
            say(f"  search @{budget} bits ({search_calib})")
            run_stage(
                f"search {tag}",
                [SEARCH, "--model", rot, "--gptq_checkpoints"]
                + menu
                + ["--gptq_bits"]
                + menu_bits
                + [
                    "--budget",
                    budget,
                    "--objective",
                    "kl",
                    "--granularity",
                    "channel",
                    "--out",
                    run / f"schema_{tag}.json",
                    "--nsamples",
                    args.nsamples,
                    "--seqlen",
                    args.seqlen,
                    "--epochs",
                    args.epochs,
                    "--lr",
                    args.lr,
                    "--seed",
                    args.seed,
                    "--calib",
                    search_calib,
                    "--packed",
                    "--grad_checkpoint",
                    "--hard_forward",
                    "--hard_warmup",
                    0.4,
                    "--student_device",
                    "cuda:0",
                    "--teacher_device",
                    os.environ.get("TEACHER_DEV", "cuda:0"),
                ],
                run / f"search_{tag}.err",
            )
        evaluate(tag, schema_args(tag))

    # nothing reads the candidates after the cell is done, so drop them
    if not args.keep_candidates:
        for p in cand.glob("*.pth"):
            p.unlink()
        say(f"pruned candidate checkpoints in {cand} (--keep-candidates disables this)")

    say(f"=== DONE {bb} / {model} -> {run} ===")
    for f in sorted(run.glob("ppl_*.json")):
        tag = f.name[4:-5]
        ppl = json.load(open(f))["ppl"]["wikitext2"]
        tf = run / f"tasks0_{tag}.json"
        acc = json.load(open(tf))["mean_acc"] if tf.is_file() else None
        line = f"  {tag:>10}  wikitext2 ppl {ppl:8.2f}"
        if acc is not None:
            line += f"  mean 0-shot acc {acc:.3f}"
        print(line)


if __name__ == "__main__":
    main()
