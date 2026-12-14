"""Compile each extension once on first use in PyTorch's extension cache."""

from functools import lru_cache
from pathlib import Path

from torch.utils.cpp_extension import load

HERE = Path(__file__).resolve().parent
VENDOR = HERE.parent / "third_party"


@lru_cache
def gptq():
    return load(
        "quota_gptq",
        [str(HERE / "gptq/matvec.cu")],
        extra_cuda_cflags=[
            "-O3",
            "--use_fast_math",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_HALF2_OPERATORS__",
        ],
    )


@lru_cache
def qtip():
    return load(
        "quota_qtip",
        [str(HERE / "qtip/qtip_fused.cu")],
        extra_include_paths=[str(VENDOR / "qtip/qtip-kernels/src")],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        extra_cflags=["-O3"],
    )


@lru_cache
def quipsharp():
    base = HERE / "quipsharp"
    reference = VENDOR / "quip-sharp/quiptools/quiptools_e8p_gemv.cu"
    return load(
        "quota_quipsharp",
        [str(base / "wrapper.cpp"), str(reference), str(base / "mix_e8p.cu")],
        extra_cuda_cflags=["-O3", "-lineinfo"],
    )
