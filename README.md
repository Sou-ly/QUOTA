# QUOTA: Quantization of Output Channels via Teacher-Distilled Allocation

QUOTA learns which output channels benefit most from extra precision.
A quantizer first produces fixed candidate weights at 2, 3 and 4 bits.
Using 128 calibration sequences, QUOTA selects one candidate per channel
to match the full-precision teacher under an average bit budget.

At 2.2 bits per weight, QUOTA recovers a median of 78% of the accuracy gap
between uniform 2-bit and 3-bit models across the 20 Qwen3 configurations below.

- [Read the supplementary material (appendix)](supplement.pdf)
- [Install the dependencies](#install)
- [Reproduce an accuracy or perplexity result](#reproduce-a-cell)
- [Run the fused CUDA kernels and reproduce decode throughput](kernels/README.md)

## Method in three equations

Each linear layer gets one trainable logit vector $z_c$ per output channel
$c$. The forward pass blends the frozen candidates $W_d$ channel-wise,

$$\tilde W_c = \sum_{d} A_{c,d}\, W_d[c], \qquad A_c = \mathrm{softmax}(z_c/\tau),$$

and the gates are trained to match the fp16 teacher on 128 calibration
sequences, under a hard average-bit budget $B$:

$$\min_A\; \mathbb{E}_{x}\ \mathrm{KL}\!\left(p_{\mathrm{fp16}}(\cdot\mid x)\,\|\,p_{\tilde W(A)}(\cdot\mid x)\right) \quad \text{s.t.}\quad \mathcal{C}(A) = B,$$

where $\mathcal{C}(A)$ is the parameter-weighted average bit-width. The
equality constraint is enforced with an augmented Lagrangian,

$$\mathcal{L}_{\mathrm{ALM}} = \mathrm{KL} + \lambda\, g(A) + \tfrac{\rho}{2}\, g(A)^2, \qquad g(A)=\mathcal{C}(A)-B,$$

with a dual ascent step on $\lambda$ once per epoch. After warmup the forward
pass selects the highest-scoring candidate per channel. Gradients still flow
through the soft mixture. At export, QUOTA downgrades low-confidence choices
until the allocation fits the budget. Evaluation uses the resulting JSON
schema to assemble weights from the original candidate checkpoints.

## Results

WikiText-2 test perplexity (lower is better) and mean zero-shot accuracy over
seven tasks (ARC-C/E, BoolQ, HellaSwag, OBQA, PIQA, WinoGrande; higher is
better). The 2.1 and 2.2 columns are QUOTA allocations; 2.0 and 3.0 are the
same backbone's uniform checkpoints. The last column is the fraction of the
uniform-2→uniform-3 accuracy gap recovered at 2.2 bits († = within one joint
standard error of uniform 3-bit).

| Backbone | Model | ppl 2.0 | ppl 2.1 | ppl 2.2 | ppl 3.0 | acc 2.0 | acc 2.1 | acc 2.2 | acc 3.0 | gap closed |
|---|---|---|---|---|---|---|---|---|---|---|
| QuaRot | 0.6B | 284851 | 2061 | 272.5 | 42.99 | 0.366 | 0.384 | 0.394 | 0.411 | 63% |
|  | 1.7B | 12528 | 166.3 | 63.24 | 23.63 | 0.366 | 0.370 | 0.410 | 0.471 | 42% |
|  | 8B | 113.0 | 20.38 | 17.02 | 10.96 | 0.375 | 0.498 | 0.558 | 0.648 | 67% |
|  | 14B | 33.31 | 14.27 | 12.64 | 9.58 | 0.403 | 0.574 | 0.619 | 0.704 | 72% |
|  | 32B | 45.21 | 12.66 | 10.79 | 8.48 | 0.406 | 0.602 | 0.668 | 0.706 | 87% |
| QuIP | 0.6B | 156.1 | 32.51 | 30.00 | 26.36 | 0.392 | 0.417 | 0.421† | 0.426 | 86% |
|  | 1.7B | 39.62 | 20.64 | 19.18 | 19.01 | 0.416 | 0.505 | 0.520† | 0.524 | 97% |
|  | 8B | 12.20 | 10.99 | 10.67 | 10.28 | 0.613 | 0.655 | 0.667 | 0.680 | 81% |
|  | 14B | 10.01 | 9.49 | 9.33 | 8.88 | 0.676 | 0.697 | 0.706 | 0.723 | 64% |
|  | 32B | 9.60 | 8.52 | 8.19 | 7.94 | 0.686 | 0.726† | 0.729† | 0.723 | 116% |
| QuIP# | 0.6B | 642.5 | 37.21 | 32.84 | 28.44 | 0.365 | 0.411 | 0.413† | 0.420 | 88% |
|  | 1.7B | 82.32 | 21.64 | 19.70 | 19.73 | 0.398 | 0.482 | 0.491 | 0.519 | 77% |
|  | 8B | 12.95 | 11.71 | 11.11 | 10.51 | 0.596 | 0.651 | 0.657 | 0.679 | 74% |
|  | 14B | 10.78 | 9.72 | 9.38 | 9.00 | 0.665 | 0.700 | 0.701 | 0.725 | 61% |
|  | 32B | 9.91 | 8.52 | 8.57 | 8.09 | 0.668 | 0.721† | 0.722† | 0.722 | 100% |
| QTIP | 0.6B | 70.87 | 31.86 | 29.12 | 27.88 | 0.401 | 0.415 | 0.423† | 0.423 | 100% |
|  | 1.7B | 27.15 | 19.69 | 18.67 | 19.43 | 0.465 | 0.521† | 0.525† | 0.521 | 107% |
|  | 8B | 12.17 | 11.12 | 10.79 | 10.05 | 0.644 | 0.670 | 0.675 | 0.689 | 68% |
|  | 14B | 10.24 | 9.42 | 9.09 | 8.97 | 0.695 | 0.700 | 0.709 | 0.720 | 58% |
|  | 32B | 8.89 | 8.19 | 7.95 | 7.85 | 0.719 | 0.727 | 0.731† | 0.734 | 78% |

The QTIP accuracy table uses de-rotated rows. The QTIP kernel uses groups
of 16 rows in the stored basis. QuIP# accuracy uses our lattice quantizer,
while the throughput experiment uses the official E8P format.

## Install

From the repository root, use Python 3.10 and a CUDA-enabled PyTorch build.
For a Git checkout, initialize the pinned sources with
`git submodule update --init --recursive` first.

```bash
python -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
bash third_party/patches/apply.sh
# For QTIP, build the Hadamard extension after installing PyTorch.
python -m pip install --no-build-isolation fast-hadamard-transform==1.1.0
```

If you are starting from the archive instead of a clone, the third-party
sources are already vendored at their pinned commits (`third_party/VERSIONS`);
only `llm-awq` (used for the AWQ comparison, 180 MB) is omitted — clone it at
the listed commit if you want it.

Key dependencies are pinned (`lm-eval==0.4.3` in particular — task scores are not
comparable across harness versions). Models and datasets download from the
Hugging Face hub on first use; set `HF_HOME` if you want them somewhere
specific.

## Reproduce a cell

One command reproduces one (backbone, model) cell of the table — rotation,
candidate generation, uniform baselines, search at 2.1 and 2.2 bits, and
evaluation:

```bash
CUDA_VISIBLE_DEVICES=0 venv/bin/python quota.py --backbone quip --model Qwen/Qwen3-8B
```

To set the calibration data, budgets and evaluation tasks explicitly, run

```bash
python quota.py --backbone quarot --model Qwen/Qwen3-8B \
    --calib c4:train --search-calib c4:train \
    --budgets "2.1 2.2" --menu "2 3 4" \
    --tasks "arc_challenge arc_easy boolq hellaswag openbookqa piqa winogrande"
```

Results land in `results/<backbone>_<model>/` as one JSON per point
(`ppl_u2`, `tasks0_mix_b2_2`, …), each stamped with its calibration
provenance, and a summary is printed at the end. Stages are skip-guarded on
their outputs, so re-running after an interruption resumes.

On reruns, accuracies and the 3-bit / mixed perplexities reproduce closely,
but the rotation is seeded rather than bit-reproducible across GPUs and
library builds, so uniform 2-bit perplexity — deep in the collapse regime at
small scales — can shift noticeably between runs. Comparisons are unaffected:
all points in a cell share one rotation and one set of candidates. Pass
`--no-baselines` to skip the two uniform evaluations when you only want the
mixed points; the candidates are generated either way since the search selects
from them.

Cost: a 0.6B cell takes ~35 min on one 80 GB GPU, an 8B cell ~3 h. The 8B
search holds three packed candidate sets plus the fp16 teacher on one card;
for 14B/32B expose two GPUs and set `TEACHER_DEV=cuda:1`. Candidate
checkpoints are dense fp16 copies (~48 GB live at 8B) and are deleted when the
cell finishes unless you pass `--keep-candidates`. At 32B, pass
`--menu "2 3"` (the paper's 32B menu) — evaluation switches to bf16
automatically.

## What's here

```
quota.py               the entry point (above)
quota/                 the method
  diff_search.py       the search: per-channel gates, KL objective, ALM, exact export
  calib.py             calibration windows for the search
  supernet.py          the mixing module: one gate vector per linear layer
  providers.py         serves quantized weights from the candidate checkpoints
  gptq_utils.py        candidate checkpoint loading
scripts/               backbone and evaluation stages quota.py drives
  rotate_model.py      QuaRot-style R1+R2 rotation, data-free, shared by all backbones
  run_owq_entry.py     GPTQ g128 candidates, via third_party/owq
  codebook_ldlq.py     E8 / residual-E8 / trellis candidates with LDLQ
  codebook_quant.py    codebook primitives for the above
  qtip_quant.py        QTIP bitshift codebook (upstream code, via third_party/qtip)
  ppl_eval.py          WikiText-2 test perplexity (fp16 / uniform / schema)
  eval_tasks.py        zero-shot accuracy through lm-eval-harness
kernels/               fused CUDA matvecs, packing, checks and decode timing
third_party/           pinned submodules of the official baseline repos +
                       the patches the paper describes (third_party/patches/)
```

## Data protocol

For the Qwen3 grid, candidate generation and search use C4 training data.
Perplexity uses the WikiText-2 test split. For the Llama comparison, QUOTA
and AMQ calibrate on WikiText-2 training data and SliM-LLM uses C4.
Use `--calib wikitext2:train` to change QUOTA's calibration source.
Use a separate results and candidate directory for a new calibration run
because the driver reuses existing files by name.

## Local checks

```bash
python -m unittest discover -s tests
python scripts/codebook_quant.py --selftest
python scripts/codebook_ldlq.py --selftest
```

These checks run on CPU. See the [kernel guide](kernels/README.md) for the
CUDA checks, model requirements and benchmark protocol.

## License

QUOTA is free to use, modify and redistribute, including for research, under
the [GNU General Public License v3.0](LICENSE). The fused kernels adapt
GPL-3.0 code from QTIP and QuIP#. `quota/supernet.py` retains its MIT license
and copyright notice. The submodules in `third_party/` remain under their own
upstream terms.
