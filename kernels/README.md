# Storage and serving

Run these commands from the repository root after [installation](../README.md#install).
The paper used one A100-SXM4-80GB, PyTorch 2.4.1 with CUDA 12.1 and Transformers
5.2.0. Install a matching CUDA toolkit with nvcc, a C++17 compiler and Ninja.
PyTorch builds each extension on first use in its extension cache. Set
`MAX_JOBS=2` to limit host memory use during compilation.

## Check the kernels

These checks compare fused outputs with dense projections of the same codes.
They require a GPU and no downloaded model weights.

```bash
python -m kernels.gptq.check
python -m kernels.qtip.check
python -m kernels.quipsharp.check
```

Each check prints relative L2 errors and fails on large discrepancies. The
FP16 regression tolerances are 0.0006 for GPTQ and QTIP and 0.0005 for
QuIP#. Rounding depends on the projections, inputs and accumulation order.

## Reproduce decode throughput

The benchmark builds a model from its Hugging Face configuration, fills
weights synthetically and uses the allocation indices in [schemas/](schemas/).
These are gzip-compressed JSON maps from projection names to lists of
indices, with 0, 1 and 2 selecting 2, 3 and 4 bits. QTIP uses one index per
16 output rows. The other formats use one per output row.

```bash
for model in Qwen3-8B Qwen3-14B Qwen3-32B Llama-2-13B; do
    python -m kernels.benchmark gptq --model "$model" --batches 1 4 \
        --out "results/gptq-$model.json"
done
python -m kernels.benchmark qtip --out results/qtip.json
python -m kernels.benchmark quipsharp --out results/quipsharp.json
```

For offline runs pass `--model-dir` pointing to the matching local
configuration. Llama-2 may require Hub access. Add `--smoke` for a short
integration check. Use the default run for performance comparisons.

The harness prefills a StaticCache with 64 tokens, captures one decode step
in a CUDA graph, then reports the median throughput of three runs of 256
steps, excluding warmup. QTIP fills the cache one token at a time. Speedup
uses the FP16 baseline from the same run and batch size.

[Original measurements](throughput.csv) include the following Qwen3-8B
batch-one results in tokens per second.

| Format | FP16 | Uniform 2 | QUOTA 2.1 | Speedup |
|---|---:|---:|---:|---:|
| QuaRot / GPTQ | 56.55 | 77.48 | 74.16 | 1.31× |
| QTIP | 56.48 | 66.35 | 64.83 | 1.15× |
| QuIP# E8P | 56.57 | 75.68 | 70.31 | 1.24× |

GPTQ uses a warp per row and bit planes for the extra bits. QTIP uses one
mixed matvec between two Hadamard transforms. QuIP# uses 16-row E8P tiles
and residual stages at 3 and 4 bits. Its uniform reference above is the
official kernel (`official-2`). The mixed kernel also supports uniform
codes (`uniform-2`). The E8P timing uses the paper's row allocations with
synthetic codes. The lattice candidates used for QuIP# accuracy have a
different encoding and cannot be served by this kernel.

## Pack and evaluate QuaRot

Keep the candidates from the accuracy run. Packing recovers the scalar
codes, scales and zero points for groups of 128 weights and reports the
reconstruction error alongside the output file. Evaluation runs the fused
kernel with the matching rotated model's embeddings, norms and output head.

```bash
python quota.py --backbone quarot --model Qwen/Qwen3-8B --keep-candidates
dir=out/candidates/quarot/Qwen3-8B
python -m kernels.gptq.pack --bits 2 3 4 \
    --cands "$dir/gptq_2bit_fake.pth" "$dir/gptq_3bit_fake.pth" "$dir/gptq_4bit_fake.pth" \
    --schema results/quarot_Qwen3-8B/schema_mix_b2_2.json --out out/quarot.safetensors
python -m kernels.evaluation gptq --model out/rotated/Qwen3-8B \
    --file out/quarot.safetensors --what ppl tasks --out results/packed-quarot.json
```

## Reproduce QTIP in the stored basis

The main accuracy grid selects rows after de-rotation. To store a mixture,
select groups before de-rotation so each trellis tile has one precision.
The three rates share the [original lookup table](../scripts/qtip_lookup.json).
Use the same rotated model throughout. Skip rotation if it already exists.

```bash
rot=out/rotated/Qwen3-8B
python scripts/rotate_model.py --model Qwen/Qwen3-8B --out_dir "$rot"
for bits in 2 3 4; do
    python scripts/codebook_ldlq.py --model "$rot" --family qtip --target_bits "$bits" \
        --codes-dir out/qtip/codes --save "out/qtip/dense-$bits.pth"
done
python -m kernels.qtip.search --budget 2.2 --out results/qtip-stored.json
python -m kernels.qtip.pack --schema results/qtip-stored.json --out out/qtip.safetensors
python -m kernels.evaluation qtip --model "$rot" --file out/qtip.safetensors \
    --what ppl tasks --out results/packed-qtip.json
```

For the longer search use `--epochs 18 --rho 5`. Quality evaluation decodes
the stored QTIP weights into dense FP16 projections. The separate throughput
command uses the batch-one fused matvec.

## Upstream code

The QTIP matvec adapts [QTIP](../third_party/qtip/qtip-kernels/src/inference.cu).
The E8P kernel and codebooks adapt [QuIP#](../third_party/quip-sharp/).
See the pinned [versions](../third_party/VERSIONS) and the upstream
[QTIP](../third_party/qtip/LICENSE) and [QuIP#](../third_party/quip-sharp/LICENSE)
licenses.
