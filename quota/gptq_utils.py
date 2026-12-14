"""
Utilities for loading fake-quantized checkpoints.
Supports OWQ/GPTQ .pth files and HuggingFace directories.
"""

import os
import re
import torch
from typing import Dict, List, Tuple
from collections import OrderedDict

_BLOCK_RE = re.compile(r"^(model\.layers\.\d+)\.")


def _is_linear_weight(key: str, all_keys: set, tensor=None) -> bool:
    if not key.endswith(".weight"):
        return False
    prefix = key[: -len(".weight")]
    if f"{prefix}.weight_orig" in all_keys:
        return False
    # only 2-D tensors are linear weights, this keeps norm weights out
    if tensor is not None and getattr(tensor, "dim", None) is not None and tensor.dim() != 2:
        return False
    return True


def _load_state_dict(path: str) -> dict:
    if os.path.isdir(path):
        safetensors_path = os.path.join(path, "model.safetensors")
        bin_path = os.path.join(path, "pytorch_model.bin")
        index_path = os.path.join(path, "model.safetensors.index.json")
        if os.path.exists(safetensors_path):
            from safetensors.torch import load_file

            return load_file(safetensors_path, device="cpu")
        elif os.path.exists(index_path):
            import json
            from safetensors.torch import load_file

            with open(index_path) as f:
                index = json.load(f)
            shard_files = sorted(set(index["weight_map"].values()))
            state_dict = {}
            for shard in shard_files:
                state_dict.update(load_file(os.path.join(path, shard), device="cpu"))
            return state_dict
        elif os.path.exists(bin_path):
            return torch.load(bin_path, map_location="cpu")
        else:
            raise FileNotFoundError(f"No model weights found in {path}")
    else:
        ckpt = torch.load(path, map_location="cpu")
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            return ckpt["model_state_dict"]
        return ckpt


def load_gptq_checkpoints(
    checkpoint_paths: List[str],
    bits_list: List[float],
    device: str = "cpu",
) -> Tuple[Dict[str, List[torch.Tensor]], List[float]]:
    assert len(checkpoint_paths) == len(bits_list)
    per_layer: Dict[str, List[torch.Tensor]] = OrderedDict()
    reference_keys: set = set()
    for idx, (ckpt_path, bits) in enumerate(zip(checkpoint_paths, bits_list)):
        print(f"Loading checkpoint ({bits}-bit): {ckpt_path}")
        state_dict = _load_state_dict(ckpt_path)
        all_keys = set(state_dict.keys())
        linear_keys = [
            k
            for k in state_dict.keys()
            if _is_linear_weight(k, all_keys, state_dict[k]) and _BLOCK_RE.match(k)
        ]
        for key in linear_keys:
            layer_name = key[: -len(".weight")]
            if idx == 0:
                per_layer[layer_name] = []
                reference_keys.add(layer_name)
            elif layer_name not in reference_keys:
                continue
            per_layer[layer_name].append(state_dict[key].to(device))
        del state_dict
        import gc

        gc.collect()
    n_bits = len(bits_list)
    incomplete = [k for k, v in per_layer.items() if len(v) != n_bits]
    if incomplete:
        # a layer missing from any checkpoint would silently stay fp16, so stop here
        raise RuntimeError(
            f"{len(incomplete)} layer(s) are not present in all {n_bits} candidate "
            f"checkpoints {checkpoint_paths} and would be left FP16: "
            f"{incomplete[:5]}{' ...' if len(incomplete) > 5 else ''}"
        )
    print(
        f"Loaded weights for {len(per_layer)} linear layers across {n_bits} bit-widths {bits_list}"
    )
    return per_layer, bits_list
