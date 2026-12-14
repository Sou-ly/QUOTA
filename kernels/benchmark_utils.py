"""Shared model construction, allocation data and CUDA graph timing."""

import time
import gzip
import json
from pathlib import Path
import torch
from transformers import AutoConfig, AutoModelForCausalLM, StaticCache
from transformers.initialization import no_init_weights


def assignments(family, model, budget):
    path = Path(__file__).with_name("schemas") / f"{family}-{model}-{budget}.json.gz"
    with gzip.open(path, "rt") as source:
        return json.load(source)


LIN_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def build_skeleton(model_dir):
    cfg = AutoConfig.from_pretrained(model_dir)
    with no_init_weights():
        model = AutoModelForCausalLM.from_config(cfg)
    model = model.half().eval()
    with torch.no_grad():
        for n, p in model.named_parameters():
            p.data.fill_(1.0 if "norm" in n else 1e-3)
    return model


def decoder_linears(model):
    for li, layer in enumerate(model.model.layers):
        for holder in (layer.self_attn, layer.mlp):
            for name in LIN_NAMES:
                if hasattr(holder, name):
                    yield (
                        f"model.layers.{li}.{'self_attn' if holder is layer.self_attn else 'mlp'}.{name}",
                        holder,
                        name,
                    )


@torch.no_grad()
def time_fullgraph(model, vocab, B, prefill=64, decode=256, warmup=16, repeats=3, sequential=False):
    dev = next(model.parameters()).device
    total = prefill + 8 + warmup + decode * repeats + 16
    cache = (
        StaticCache(
            config=model.config,
            max_batch_size=B,
            max_cache_len=total,
            device=dev,
            dtype=torch.float16,
        )
        if _new_api()
        else StaticCache(config=model.config, max_cache_len=total)
    )
    tok = torch.full((B, 1), 7, device=dev, dtype=torch.long)
    pos = torch.tensor([0], device=dev)

    def step():
        model(input_ids=tok, past_key_values=cache, use_cache=True, cache_position=pos)
        pos.add_(1)

    if sequential:
        for _ in range(prefill):
            step()
    else:
        ids = torch.randint(0, vocab, (B, prefill), device=dev)
        model(
            input_ids=ids,
            past_key_values=cache,
            use_cache=True,
            cache_position=torch.arange(prefill, device=dev),
        )
        pos.fill_(prefill)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step()
    times = []
    for _ in range(repeats):
        for _ in range(warmup // repeats + 1):
            g.replay()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(decode):
            g.replay()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    times.sort()
    return B * decode / times[len(times) // 2]


def _new_api():
    import inspect

    return "max_batch_size" in inspect.signature(StaticCache.__init__).parameters
