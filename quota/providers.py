"""Quantization providers: serve frozen candidate weights to Supernet.apply_schema."""

from typing import List, Optional

import torch.nn as nn

from .supernet import QuantCandidate, QuantProvider
from .gptq_utils import load_gptq_checkpoints


class GptqProvider(QuantProvider):
    """Candidates read from fake-quantized checkpoints, one per bit-width."""

    def __init__(self, checkpoint_paths: List[str], bits: List[float]):
        self.checkpoint_paths = checkpoint_paths
        self.bits = bits
        self._layer_weights, _ = load_gptq_checkpoints(checkpoint_paths, bits, device="cpu")

    def get_candidates(self, layer_name: str, module: nn.Linear) -> List[QuantCandidate]:
        if layer_name not in self._layer_weights:
            return []
        return [
            QuantCandidate(name=f"gptq_{b}bit", bits=b, weight=w)
            for b, w in zip(self.bits, self._layer_weights[layer_name])
        ]


def provider_from_schema(
    schema: dict,
    checkpoint_paths: Optional[List[str]] = None,
    bits: Optional[List[float]] = None,
) -> QuantProvider:
    """Build the provider a schema needs, preferring explicit checkpoint paths
    and falling back to the paths the schema recorded at export time."""
    if checkpoint_paths is None and schema.get("mode") == "gptq":
        checkpoint_paths = schema.get("gptq_checkpoints")
        bits = schema.get("gptq_bits")
    if not checkpoint_paths:
        raise ValueError(
            "Schema carries no candidate checkpoint paths; pass --gptq_checkpoints/"
            "--gptq_bits explicitly."
        )
    assert bits is not None
    return GptqProvider(checkpoint_paths, bits)
