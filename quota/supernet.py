# supernet.py -*- Python -*-
#
# This file is licensed under the MIT License.
# SPDX-License-Identifier: MIT
#
# (c) Copyright 2023 Advanced Micro Devices, Inc.

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple
import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


@dataclass
class QuantCandidate:
    """One quantization option for a linear layer."""

    name: str
    bits: float
    weight: torch.Tensor  # [out_features, in_features]


class QuantProvider(ABC):
    """Creates quantization candidates for linear layers."""

    @abstractmethod
    def get_candidates(self, layer_name: str, module: nn.Linear) -> List[QuantCandidate]:
        """Return quantization candidates for *module*.  Return [] to skip."""

    def on_schema_applied(self, model: nn.Module, schema: dict):
        """Called after a schema is applied to a fresh model (eval time)."""
        pass


class Supernet:
    """Reassembles a searched allocation onto a fresh model for evaluation.

    The search exports a schema, a per-channel choice among the frozen
    candidate checkpoints; apply_schema writes that choice into the model.
    """

    @staticmethod
    def apply_schema(
        model: nn.Module, schema: Dict[str, Any], provider: "QuantProvider"
    ) -> Tuple[nn.Module, float]:
        layers_map = schema["layers"]
        all_modules = {name: mod for name, mod in model.named_modules()}
        applied = 0
        for layer_name, layer_info in layers_map.items():
            module = all_modules.get(layer_name)
            if module is None or not isinstance(module, nn.Linear):
                logger.warning(f"Schema layer '{layer_name}' not found – skipping")
                continue
            candidates = provider.get_candidates(layer_name, module)
            if not candidates:
                logger.warning(
                    f"Schema layer '{layer_name}' has no candidates – skipping (stays FP16!)"
                )
                continue
            with torch.no_grad():
                if layer_info.get("channel_wise"):
                    w = module.weight.data
                    # the assignment indexes output channels; a length mismatch would leave rows fp16
                    n_ch = len(layer_info["channel_formats"])
                    if n_ch != module.out_features:
                        raise ValueError(
                            f"Schema layer '{layer_name}': channel_formats has {n_ch} entries "
                            f"but the layer has {module.out_features} output channels "
                            f"(weight shape {tuple(w.shape)}). Rows would be left FP16."
                        )
                    for fi in range(len(candidates)):
                        rows = [i for i, d in enumerate(layer_info["channel_formats"]) if d == fi]
                        if rows:
                            idx = torch.tensor(rows, device=w.device)
                            # candidate weights may live on cpu, move them next to the model weight
                            src = candidates[fi].weight.to(device=w.device, dtype=w.dtype)
                            w[idx] = src[idx]
                elif layer_info.get("vector_wise"):
                    # each input column group takes its assigned candidate's columns
                    w = module.weight.data
                    gin = layer_info["group_in"]
                    igf = layer_info["input_group_formats"]
                    for fi in range(len(candidates)):
                        cols = [c for c in range(w.shape[1]) if igf[c // gin] == fi]
                        if cols:
                            idx = torch.tensor(cols, device=w.device)
                            src = candidates[fi].weight.to(device=w.device, dtype=w.dtype)
                            w[:, idx] = src[:, idx]
                else:
                    ci = layer_info.get("format_idx", layer_info.get("gptq_candidate_idx", None))
                    if ci is None:
                        fmt = layer_info.get("format", "")
                        ci = next((i for i, c in enumerate(candidates) if c.name == fmt), 0)
                    # clone so the model never aliases the provider's cached tensor
                    src = candidates[ci].weight.to(
                        device=module.weight.device, dtype=module.weight.dtype
                    )
                    module.weight.data = src.clone() if src is candidates[ci].weight else src
            applied += 1
        print(f"Applied quantization schema to {applied}/{len(layers_map)} linear layers")
        # a skipped layer would stay fp16 while the schema still bills it low bits
        if applied != len(layers_map):
            raise RuntimeError(
                f"Only {applied}/{len(layers_map)} schema layers were quantized; the rest "
                f"remain FP16 while the schema still charges them bits. Refusing to evaluate."
            )
        provider.on_schema_applied(model, schema)
        return model, schema["effective_bits"]
