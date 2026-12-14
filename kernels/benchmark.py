"""Time full-model decode using synthetic weights and the paper's allocations."""

import argparse
import json
from pathlib import Path

import torch
import transformers

from .benchmark_utils import assignments, build_skeleton, decoder_linears, time_fullgraph

MODELS = {
    "Qwen3-8B": "Qwen/Qwen3-8B",
    "Qwen3-14B": "Qwen/Qwen3-14B",
    "Qwen3-32B": "Qwen/Qwen3-32B",
    "Llama-2-13B": "meta-llama/Llama-2-13b-hf",
}


def prepare(args, config):
    model = build_skeleton(args.model_dir or MODELS[args.model])
    if config == "fp16":
        return model.cuda()

    schema = assignments(args.family, args.model, config) if config.startswith("2.") else None
    reference = schema or assignments(args.family, args.model, "2.1")
    layers = list(decoder_linears(model))
    if set(reference) != {name for name, _, _ in layers}:
        raise ValueError("Decoder layer names do not match the requested allocation")
    for name, holder, attr in layers:
        linear = getattr(holder, attr)
        group = 16 if args.family == "qtip" else 1
        if len(reference[name]) * group != linear.out_features:
            raise ValueError(f"Wrong number of output rows for {name}")

    if args.family == "gptq":
        from .gptq.model import swap

        swap(model.cuda(), schema)
    elif args.family == "qtip":
        from .qtip.model import swap, SHAPES

        for name, holder, attr in layers:
            linear = getattr(holder, attr)
            if (linear.out_features, linear.in_features) != SHAPES[name.split(".", 3)[-1]]:
                raise ValueError(f"Unexpected QTIP dimensions for {name}")
            setattr(holder, attr, torch.nn.Identity())
        swap(model.cuda(), schema)
    else:
        from .quipsharp.model import swap

        swap(model, schema, official=config == "official-2")
        model.cuda()
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=("gptq", "qtip", "quipsharp"))
    parser.add_argument("--model", choices=MODELS, default="Qwen3-8B")
    parser.add_argument("--model-dir", help="Local directory containing the matching config.json")
    parser.add_argument("--batches", type=int, choices=(1, 4), nargs="+", default=[1])
    parser.add_argument("--out", type=Path, help="Write JSON results after each measurement")
    parser.add_argument("--smoke", action="store_true", help="Short run to check integration only")
    args = parser.parse_args()
    if args.family != "gptq" and (args.model != "Qwen3-8B" or args.batches != [1]):
        parser.error("QTIP and QuIP# support Qwen3-8B at batch one")
    configs = ["fp16", "uniform-2", "2.1"]
    if args.family != "gptq":
        configs.append("2.2")
    if args.family == "quipsharp":
        configs.insert(1, "official-2")
    torch.manual_seed(0)
    protocol = (
        dict(prefill=4, decode=4, warmup=2, repeats=1)
        if args.smoke
        else dict(prefill=64, decode=256, warmup=16, repeats=3)
    )
    results = {
        "model": args.model,
        "family": args.family,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "synthetic_weights": True,
        "smoke": args.smoke,
        "protocol": protocol,
        "rows": [],
    }
    baseline = {}
    for config in configs:
        model = prepare(args, config)
        for batch in args.batches:
            torch.cuda.empty_cache()
            speed = time_fullgraph(
                model, model.config.vocab_size, batch, sequential=args.family == "qtip", **protocol
            )
            if config == "fp16":
                baseline[batch] = speed
            row = dict(
                config=config,
                batch=batch,
                tokens_per_second=round(speed, 2),
                speedup=round(speed / baseline[batch], 3),
            )
            print(json.dumps(row), flush=True)
            results["rows"].append(row)
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(results, indent=2) + "\n")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
