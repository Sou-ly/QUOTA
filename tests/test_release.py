"""CPU regression checks for allocation, storage and the published assignments."""

import gzip
import json
from pathlib import Path
import unittest

import torch

from kernels.gptq.linear import FusedMixedLinear
from kernels.gptq.pack import dequant, packbits, recover, unpack, unpackbits
from quota.diff_search import MixLinear, export_schema


class AllocationTest(unittest.TestCase):
    def test_export_repairs_over_budget_channels(self):
        bits = [2, 3, 4]
        layer = MixLinear(torch.zeros(3, 8, 128), None, bits, granularity="channel")
        with torch.no_grad():
            layer.logits[:, 2] = 10
        schema = export_schema({"projection": layer}, "toy", [], bits, budget=2.5)
        choices = schema["layers"]["projection"]["channel_formats"]
        self.assertEqual(sum(bits[i] for i in choices) / len(choices), 2.5)
        self.assertEqual(schema["effective_bits"], 2.5)

    def test_paper_allocations(self):
        # Parameter weights differ between down_proj and the other projections.
        sizes = {
            "Qwen3-8B": (36, 4096, 12288),
            "Qwen3-14B": (40, 5120, 17408),
            "Qwen3-32B": (64, 5120, 25600),
            "Llama-2-13B": (40, 5120, 13824),
        }
        paths = list((Path(__file__).resolve().parents[1] / "kernels/schemas").glob("*.json.gz"))
        self.assertEqual(len(paths), 8)
        for path in paths:
            with self.subTest(path=path.name), gzip.open(path, "rt") as f:
                family, rest = path.name.removesuffix(".json.gz").split("-", 1)
                model, budget = rest.rsplit("-", 1)
                depth, hidden, intermediate = sizes[model]
                layers = json.load(f)
                self.assertEqual(len(layers), 7 * depth)
                total = cost = 0
                for name, choices in layers.items():
                    self.assertTrue(set(choices) <= {0, 1, 2})
                    width = intermediate if name.endswith(".down_proj") else hidden
                    if name.endswith(".o_proj"):
                        width = len(layers[name.removesuffix("o_proj") + "q_proj"]) * (
                            16 if family == "qtip" else 1
                        )
                    count = 16 if family == "qtip" else 1
                    total += len(choices) * width * count
                    cost += (2 * len(choices) + sum(choices)) * width * count
                self.assertAlmostEqual(cost / total, float(budget), delta=1e-5)


class PackingTest(unittest.TestCase):
    def test_non_byte_aligned_roundtrip(self):
        for b in [2, 3, 4]:
            codes = (torch.arange(51).view(3, 17) % (1 << b)).byte()
            self.assertTrue(torch.equal(unpackbits(packbits(codes, b), b, 17), codes))

    def test_mixed_rows(self):
        selector = torch.tensor([[2, 0, 1, 0, 2]])
        data = {"w.sel": packbits(selector, 2)}
        expected = {}
        for b in (2, 3, 4):
            rows = int((selector == b - 2).sum())
            codes = (torch.arange(256).repeat(rows, 1) % (1 << b)).byte()
            weight = ((codes.float() - 1) / 16).half()
            q, s, z, stats = recover(weight, b)
            self.assertEqual(stats["unresolved_groups"], 0)
            data[f"w.b{b}.qweight"] = packbits(q, b)
            data[f"w.b{b}.scales"] = s
            data[f"w.b{b}.qzeros"] = packbits(z, b)
            expected[b] = weight
        bits, parts = unpack(data, "w")
        self.assertEqual(bits.tolist(), [4, 2, 3, 2, 4])
        for b, values in parts.items():
            self.assertTrue(torch.equal(dequant(*values, 256), expected[b]))

    def test_reject_duplicate_destinations(self):
        part = (
            torch.zeros(2, 128, dtype=torch.uint8),
            torch.ones(2, 1),
            torch.zeros(2, 1),
            torch.tensor([1, 1]),
        )
        with self.assertRaisesRegex(ValueError, "permutation"):
            FusedMixedLinear({2: part}, 128, 2, device="cpu")
