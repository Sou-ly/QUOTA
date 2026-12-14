#!/usr/bin/env python3
"""Quantize one matrix using the pinned QTIP implementation, without fine-tuning.

We use 16 by 16 tiles, L=16, V=2, K equal to the target bits, quantlut_sym
with a shared 9-bit lookup table, sigma_reg=0.01 and scale_override=0.9.
The calibration Hessian comes from the same C4 pass as the other backbones.
For the 17408-wide Qwen3-14B MLP, a seeded orthogonal matrix of order 17
replaces the missing small Hadamard factor.

The search consumes dense weights after the inverse rotation. The serving
kernel in kernels/qtip operates on groups in the stored, rotated basis.
"""

import os
import json
from pathlib import Path
import sys
import types

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_QTIP = os.path.join(os.path.dirname(_HERE), "third_party", "qtip")

# qtip_kernels = their compiled CUDA *inference* kernels (packed matvec).
# They are irrelevant for quantization math but lib/codebook/__init__.py
# imports the module at top level; stub it so the official quantization code
# imports cleanly.  (The registered torch.library impls only touch
# qtip_kernels attributes lazily, inside function bodies we never call.)
if "qtip_kernels" not in sys.modules:
    sys.modules["qtip_kernels"] = types.ModuleType("qtip_kernels")
if _QTIP not in sys.path:
    sys.path.insert(0, _QTIP)

# their bitshift_codebook.update is @torch.compile'd; our torch's inductor
# fails to codegen it (static RBLOCK assert).  Fall back to EAGER on compile
# errors -- identical math, unmodified official code, just slower.
import torch._dynamo  # noqa: E402

torch._dynamo.config.suppress_errors = True

from lib.codebook import bitshift  # noqa: E402  (official)
from lib.algo import ldlq as qtip_ldlq  # noqa: E402  (official)
from lib.utils import (  # noqa: E402  (official)
    matmul_hadU,
    block_LDL,
    regularize_H,
)
from lib.utils.kernel_check import has_kernel  # noqa: E402  (official)

# ---- canonical hyperparameters (their example.sh / released models) -------- #
TD_X, TD_Y, L, V = 16, 16, 16, 2
DECODE_MODE, TLUT_BITS = "quantlut_sym", 9
SCALE_OVERRIDE = 0.9  # their 2-bit example; kept for all K (disclosed)
SIGMA_REG = 1e-2
_LOOKUP = Path(__file__).with_name("qtip_lookup.json")


class _Args(types.SimpleNamespace):
    pass


def _mk_args(K):
    return _Args(td_x=TD_X, td_y=TD_Y, L=L, K=K, V=V, tlut_bits=TLUT_BITS, decode_mode=DECODE_MODE)


_CB = {}


def get_codebook(K, device):
    """bitshift_codebook, canonical config, deterministic shared tlut."""
    if K not in _CB:
        # Reuse the paper's exact k-means centroids at every rate. Passing
        # them explicitly also isolates runs from upstream's global cache.
        lookup = torch.tensor(json.loads(_LOOKUP.read_text()), dtype=torch.float32)
        cb = bitshift.bitshift_codebook(
            L=L, K=K, V=V, tlut_bits=TLUT_BITS, decode_mode=DECODE_MODE, tlut=lookup
        )
        # The upstream constructor only registers automatically generated
        # tables as buffers. Keep explicitly supplied tables on the same
        # device and dtype as the rest of the codebook.
        for name in ("tlut", "lut"):
            value = getattr(cb, name)
            delattr(cb, name)
            cb.register_buffer(name, value)
        _CB[K] = cb
    return _CB[K].to(device)


# ---- Hadamard with Kronecker fallback for unsupported dims (14B: 17408) ---- #

_QODD = {}


def _ortho_odd(k, device, dtype):
    """Fixed-seed random orthogonal k x k (sign-fixed QR for uniqueness)."""
    if k not in _QODD:
        g = torch.Generator().manual_seed(171717)
        A = torch.randn(k, k, generator=g, dtype=torch.float64)
        Q, R = torch.linalg.qr(A)
        Q = Q * torch.sign(torch.diagonal(R))
        _QODD[k] = Q
    return _QODD[k].to(device, dtype)


def _hadU_gen(X, transpose=False):
    """Official matmul_hadU where their get_hadK supports the dim; otherwise
    an orthonormal Kronecker  Q_odd (x) H_pow2  fallback (disclosed)."""
    X = X.contiguous()
    n = X.shape[-1]
    try:
        return matmul_hadU(X, transpose)  # official path
    except AssertionError:
        k = n
        while k % 2 == 0:
            k //= 2
        pow2 = n // k
        Q = _ortho_odd(k, X.device, X.dtype)
        if transpose:
            Q = Q.T
        Y = matmul_hadU(X.reshape(-1, k, pow2).contiguous())  # official pow2 FHT
        Y = torch.einsum("ij,bjk->bik", Q, Y)
        return Y.reshape(X.shape)


def _hadUt_gen(X):
    return _hadU_gen(X, transpose=True)


# ---- the per-matrix quantize path of their finetune.py, minus finetuning --- #


@torch.no_grad()
def qtip_quantize_matrix(W, H, target_bits, device="cuda", selfcheck=False, stored=None):
    """Quantize one [out,in] weight with the official QTIP recipe.

    Mirrors lib/algo/finetune.py::quantize_finetune_decoder_layer (no-TP
    branch) line by line: SU/SV signs -> two-sided RHT on W and H ->
    Wscale normalization -> block_LDL -> official LDLQ+trellis -> rescale ->
    invert the RHT to a dense fake-quant weight.
    If supplied, stored receives the packed trellis and its rotation metadata.
    Returns (Wq [out,in] fp32 on cpu, stats dict).
    """
    K = int(round(target_bits))
    assert K in (2, 3, 4), f"QTIP K={K} unsupported"
    args = _mk_args(K)
    cb = get_codebook(K, device)
    orig_dtype = W.dtype
    cb = cb.to(orig_dtype)

    # Their --use_fp64 configuration (a supported official option).  fp32 (their
    # default) Cholesky-fails on some 5120-dim layers because our shared 128-seq
    # calibration Hessians are thinner than their official 33.5M-token ones; fp64
    # factors them at the OFFICIAL sigma_reg with no recipe change.
    dtype_ = torch.float64
    W64 = W.to(device, dtype_)
    (m, n) = W64.shape
    SU = (torch.randn(n, device=device).sign() + 1e-5).sign().to(dtype_)
    SV = (torch.randn(m, device=device).sign() + 1e-5).sign().to(dtype_)

    HR = regularize_H(H.to(device, dtype_), SIGMA_REG)

    Wr = _hadUt_gen(_hadUt_gen(W64.T * SV).T * SU)
    HRr = _hadUt_gen(_hadUt_gen(HR * SU).T * SU)

    Wscale = Wr.square().mean().sqrt() / (
        cb.lut.to(torch.float64).square().mean().sqrt().float() * SCALE_OVERRIDE
    )
    Wr = Wr / Wscale

    ldl = block_LDL(HRr, args.td_y)
    if ldl is None:
        raise RuntimeError(
            "block_LDL failed in fp64 at official sigma_reg — Hessian is bad, investigate"
        )
    LRr, _ = ldl
    diag = torch.arange(n, device=LRr.device)
    LRr[diag, diag] = 0

    fk = has_kernel(DECODE_MODE, L, K, V, TLUT_BITS, TD_X, TD_Y)
    hatWr, _Qidxs = qtip_ldlq.LDLQ(Wr, LRr, cb, args, for_kernel=fk)
    if stored is not None:
        if not fk:
            raise ValueError("The stored-basis path requires the QTIP kernel tile order")
        # Undo the matrix reshape in LDLQ to recover one trellis per 16x16 tile.
        tiles = _Qidxs.cpu().int().reshape(m // 16, 16, n // 16, 8).transpose(1, 2).reshape(-1, 128)
        packed = cb.pack_trellis(tiles)
        stored.update(
            packed=packed.view(torch.int16),
            SU=(SU > 0).cpu(),
            SV=(SV > 0).cpu(),
            Wscale=Wscale.cpu(),
            m=m,
            n=n,
            K=K,
        )
    hatWr = hatWr.to(dtype_) * Wscale
    Wr = Wr * Wscale

    # proxy error, exactly their printed diagnostic
    num = torch.trace((Wr - hatWr) @ HRr @ (Wr - hatWr).T)
    den = torch.trace(Wr @ HRr @ Wr.T)
    proxy_err = float(num / den)

    # invert the incoherence processing back to a dense fake-quant weight
    Wq = (_hadU_gen((_hadU_gen(hatWr) * SU).T) * SV).T

    if selfcheck:  # round-trip: forward transform of Wq must equal hatWr
        Wr2 = _hadUt_gen(_hadUt_gen(Wq.T * SV).T * SU)
        err = (Wr2 - hatWr).abs().max().item()
        assert err < 5e-3 * hatWr.abs().max().item(), f"RHT inversion self-check failed: {err}"

    stats = {
        "family": "qtip",
        "nominal_bits": float(K),
        "proxy_err": proxy_err,
        "scale_overhead_bits": (16.0 + m + n) / (m * n),
        "decode_mode": DECODE_MODE,
        "L": L,
        "V": V,
        "tlut_bits": TLUT_BITS,
        "scale_override": SCALE_OVERRIDE,
        "sigma_reg": SIGMA_REG,
        "for_kernel": bool(fk),
        "qtip_commit": "e90c668 (third_party/qtip submodule)",
        "had_fallback": _needs_fallback(n) or _needs_fallback(m),
    }
    return Wq.to("cpu", torch.float32), stats


def _needs_fallback(dim):
    try:
        from lib.utils.matmul_had import get_hadK

        get_hadK(dim)
        return False
    except AssertionError:
        return True


if __name__ == "__main__":
    # tiny GPU self-test: quantize a random matrix at K=2,3,4; check the
    # RHT round-trip and that higher K gives lower proxy/recon error.
    torch.manual_seed(0)
    dev = sys.argv[1] if len(sys.argv) > 1 else "cuda:0"
    m, n = 256, 512
    W = torch.randn(m, n, dtype=torch.float16)
    X = torch.randn(4096, n)
    H = (X.T @ X / len(X)).float()
    prev = None
    for K in (2, 3, 4):
        Wq, st = qtip_quantize_matrix(W, H, K, device=dev, selfcheck=True)
        rel = float((Wq.to(W.dtype) - W).float().norm() / W.float().norm())
        print(
            f"K={K}: proxy_err={st['proxy_err']:.5f} rel_werr={rel:.4f} "
            f"overhead={st['scale_overhead_bits']:.2e}"
        )
        assert prev is None or st["proxy_err"] < prev
        prev = st["proxy_err"]
    # fallback-dim path (odd factor 17, like Qwen3-14B MLP / 17408)
    m2, n2 = 272, 2176  # 17*16, 17*128 (n % 128 == 0)
    W2 = torch.randn(m2, n2, dtype=torch.float16)
    X2 = torch.randn(4096, n2)
    H2 = (X2.T @ X2 / len(X2)).float()
    Wq2, st2 = qtip_quantize_matrix(W2, H2, 2, device=dev, selfcheck=True)
    print(f"fallback dims ok: proxy_err={st2['proxy_err']:.5f} had_fallback={st2['had_fallback']}")
    print("SELFTEST-OK")
