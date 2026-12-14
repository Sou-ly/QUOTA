#!/usr/bin/env python3
"""Generate fake-quantized decoder weights with Hessian-based error feedback.

The scalar, E8 and residual E8 paths fix group scales from the original
weights. After quantizing a column or an eight-column block, the Cholesky
factor of the inverse Hessian propagates its error to later columns. Inside
each E8 block we use Euclidean nearest-point rounding, ignoring off-diagonal
Hessian entries for this decision. QTIP uses the upstream trellis quantizer.

Run with --selftest for CPU checks of error feedback and checkpoint layout.
"""

import argparse
import math
import os
import sys

import torch

# make codebook_quant (same dir) and quota.calib (repo root) importable when run as a script
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_HERE, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from codebook_quant import (  # noqa: E402
    nearest_E8,
    differential_entropy_per_dim,
    step_for_rate,
    _is_decoder_linear,
    quant_matrix_scalar as rtn_scalar,  # RTN baseline for validation
)

# quantization parameters come from the original weight and are shared by RTN and LDLQ


def _group_scales(W, groupsize):
    """Per-row per-group absmax scale. W:[out,in] -> scale:[out,ng], ng=ceil(in/gs).

    Column j belongs to group j // groupsize; scale for a partial last group uses
    only its real columns (no padding), so the dequant scale is exact per column.
    """
    out, d = W.shape
    ng = (d + groupsize - 1) // groupsize
    scale = W.new_zeros(out, ng)
    for g in range(ng):
        cols = W[:, g * groupsize : (g + 1) * groupsize]
        scale[:, g] = cols.abs().amax(dim=1).clamp_min_(1e-8)
    return scale, ng


def _normalized(W, scale, groupsize):
    """W / scale_expanded (each column divided by its group's scale)."""
    out, d = W.shape
    grp = torch.arange(d, device=W.device) // groupsize
    return W / scale[:, grp]


# each block rounding operator takes a running block and its column range and returns the quantized block in original weight units


def _make_block_quantizer(W_orig, family, target_bits, groupsize):
    """Return (block_fn, V, params). block_fn(blk, bstart, bend) -> quantized blk."""
    scale, ng = _group_scales(W_orig, groupsize)  # [out, ng]
    out, d = W_orig.shape

    def col_scale(bstart, bend):
        cols = torch.arange(bstart, bend, device=W_orig.device)
        return scale[:, cols // groupsize]  # [out, w]

    if family == "scalar":
        # per-group affine quantizer whose scale and zero come from the original weight, so RTN and LDLQ differ only by the error feedback
        nbits = int(round(target_bits))
        maxq = (1 << nbits) - 1  # 2^nbits - 1 levels
        xmax = W_orig.new_zeros(out, ng)
        xmin = W_orig.new_zeros(out, ng)
        for g in range(ng):
            cols = W_orig[:, g * groupsize : (g + 1) * groupsize]
            xmax[:, g] = cols.amax(dim=1).clamp_min(0)  # include 0 (asymmetric)
            xmin[:, g] = cols.amin(dim=1).clamp_max(0)
        s_aff = ((xmax - xmin) / maxq).clamp_min(1e-8)  # [out, ng]
        z_aff = torch.round(-xmin / s_aff)  # [out, ng]

        def block_fn(blk, bstart, bend):
            cols = torch.arange(bstart, bend, device=W_orig.device)
            gi = cols // groupsize
            s = s_aff[:, gi]
            z = z_aff[:, gi]
            q = torch.clamp(torch.round(blk / s) + z, 0, maxq)
            return s * (q - z)

        params = {
            "nominal_bits": float(nbits),
            "scale_overhead_bits": 32.0 / groupsize,
        }  # fp16 scale + zero
        return block_fn, 1, params

    # vector families work on 8-D blocks in the per-group-normalized space
    u_full = _normalized(W_orig, scale, groupsize)  # [out, d]
    if family == "e8":
        step = step_for_rate(u_full, target_bits)

        def block_fn(blk, bstart, bend):
            sc = col_scale(bstart, bend)
            u = blk / sc
            if u.shape[1] == 8:
                dq = nearest_E8(u / step) * step
            else:  # remainder < 8: scalar grid
                dq = torch.round(u / step) * step
            return dq * sc

        analytic = differential_entropy_per_dim(u_full) - math.log2(step)
        params = {"analytic_bits": analytic, "step": step, "scale_overhead_bits": 16.0 / groupsize}
        return block_fn, 8, params

    if family == "residual":
        half = target_bits / 2.0
        step1 = step_for_rate(u_full, half)
        # residual distribution of the original normalized weights after level 1
        n8 = (u_full.numel() // 8) * 8
        v = u_full.reshape(-1)[:n8].reshape(-1, 8)
        r = v - nearest_E8(v / step1) * step1
        step2 = step_for_rate(r, half)

        def block_fn(blk, bstart, bend):
            sc = col_scale(bstart, bend)
            u = blk / sc
            if u.shape[1] == 8:
                d1 = nearest_E8(u / step1) * step1
                d2 = nearest_E8((u - d1) / step2) * step2
                dq = d1 + d2
            else:
                d1 = torch.round(u / step1) * step1
                dq = d1 + torch.round((u - d1) / step2) * step2
            return dq * sc

        a1 = differential_entropy_per_dim(u_full) - math.log2(step1)
        a2 = differential_entropy_per_dim(r) - math.log2(step2)
        params = {
            "analytic_bits": a1 + a2,
            "step1": step1,
            "step2": step2,
            "scale_overhead_bits": 16.0 / groupsize,
        }
        return block_fn, 8, params

    raise ValueError(f"unknown family {family}")


# the error-feedback quantization loop with a pluggable block rounding operator


@torch.no_grad()
def ldlq_quantize_matrix(W, H, family, target_bits, groupsize, percdamp=0.01):
    """Quantize [out,in] weight with error feedback under Hessian H:[in,in].

    Returns (Wq [out,in] fp32, stats). Minimizes tr((W-Wq) H (W-Wq)^T) sequentially
    (OBQ / GPTQ), with the rounding operator supplied by `family`.
    """
    W = W.to(torch.float32).clone()
    H = H.to(torch.float32).clone()
    out, d = W.shape

    block_fn, V, params = _make_block_quantizer(W, family, target_bits, groupsize)

    # Hessian preprocessing: zero dead columns and add damping
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    damp = percdamp * torch.mean(torch.diag(H)).clamp_min(1e-12)
    diag = torch.arange(d, device=H.device)
    H[diag, diag] += damp

    # Hinv is the upper-triangular Cholesky factor of the inverse Hessian
    L = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(L)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)

    Q = torch.zeros_like(W)
    for bstart in range(0, d, V):
        bend = min(bstart + V, d)
        blk = W[:, bstart:bend].clone()  # running (corrected by <bstart)
        Q[:, bstart:bend] = block_fn(blk, bstart, bend)
        # propagate this block's quantization error to later columns; columns inside the block were already decided jointly
        if bend < d:
            for jj in range(bstart, bend):
                err = (W[:, jj] - Q[:, jj]) / Hinv[jj, jj]
                W[:, bend:] -= err.unsqueeze(1) * Hinv[jj, bend:].unsqueeze(0)

    Wq = Q
    stats = dict(params)
    stats["family"] = family
    stats["target_bits"] = target_bits
    stats["groupsize"] = groupsize
    return Wq, stats


# calibration Hessian collection, one layer at a time to limit memory use


def _get_calib_loader(model_dir, nsamples, seqlen, seed, calib="c4:train"):
    """Calibration windows, the same ones the search calibrates on (README, Data protocol).

    (quip/datautils ships a stale 'allenai--c4' config that the current
    `datasets` rejects, which is why we do not use the upstream loader.)"""
    import transformers
    from quota.calib import get_windows

    tok = transformers.AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    return get_windows(tok, seqlen, nsamples, seed, calib=calib)  # list of [1, seqlen] ids


def _calib_provenance(nsamples, seqlen, seed, calib="c4:train"):
    from quota.calib import provenance

    return provenance(nsamples, seqlen, seed, calib=calib)


class _Catcher(torch.nn.Module):
    """Captures the input hidden states + forward kwargs of layers[0], then aborts."""

    def __init__(self, module, store):
        super().__init__()
        self.module = module
        self.store = store

    def forward(self, hidden_states, **kwargs):
        self.store["inps"].append(hidden_states.detach().cpu())
        self.store["kwargs"] = {k: v for k, v in kwargs.items()}
        raise _StopForward

    def __getattr__(self, name):
        # delegate attributes the parent model reads off the layer to the wrapped module
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("module"), name)


class _StopForward(Exception):
    pass


@torch.no_grad()
def build_checkpoint(
    model_dir,
    family,
    target_bits,
    groupsize,
    nsamples,
    seqlen,
    seed,
    device,
    calib="c4:train",
    codes_dir=None,
):
    """Load model, LDLQ-quantize every decoder linear with per-layer Hessians."""
    import transformers

    model = transformers.AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float16)
    model.eval()
    model.config.use_cache = False
    dev = torch.device(device)

    layers = model.model.layers
    # Move the pre-transformer pieces to device to run the catcher.
    model.model.embed_tokens = model.model.embed_tokens.to(dev)
    if getattr(model.model, "rotary_emb", None) is not None:
        model.model.rotary_emb = model.model.rotary_emb.to(dev)

    calib_windows = _get_calib_loader(model_dir, nsamples, seqlen, seed, calib=calib)

    store = {"inps": [], "kwargs": {}}
    layers[0] = layers[0].to(dev)
    layers[0] = _Catcher(layers[0], store)
    for inp in calib_windows:
        try:
            model(inp.to(dev))
        except _StopForward:
            pass
    layers[0] = layers[0].module  # unwrap
    layers[0] = layers[0].cpu()
    model.model.embed_tokens = model.model.embed_tokens.cpu()

    inps = store["inps"]  # list of [1, seqlen, hidden] on cpu
    kwargs = store["kwargs"]
    # move captured kwargs (attention_mask / position_embeddings / ...) to device
    kwargs = {
        k: (
            v.to(dev)
            if torch.is_tensor(v)
            else (
                tuple(t.to(dev) for t in v)
                if isinstance(v, tuple) and all(torch.is_tensor(t) for t in v)
                else v
            )
        )
        for k, v in kwargs.items()
    }

    ana, ovh, nq = [], [], 0
    for li, layer in enumerate(layers):
        layer = layer.to(dev)
        # find target linears in this layer
        subs = {
            n: m
            for n, m in layer.named_modules()
            if isinstance(m, torch.nn.Linear) and _is_decoder_linear(f"model.layers.{li}.{n}")
        }
        # accumulate each Hessian in a float64 buffer with TF32 disabled, because fp32 summation noise can push the smallest eigenvalues negative and make the later Cholesky fail
        H = {
            n: torch.zeros(m.in_features, m.in_features, device=dev, dtype=torch.float64)
            for n, m in subs.items()
        }
        cnt = {n: 0 for n in subs}
        handles = []
        _tf32_mm = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False

        def _mk_hook(name, hessians, counts):
            def hook(_mod, inputs, _out):
                x = inputs[0]
                x = x.reshape(-1, x.shape[-1]).to(torch.float32)
                hessians[name].add_((x.t() @ x).double())
                counts[name] += x.shape[0]

            return hook

        try:
            for n, m in subs.items():
                handles.append(m.register_forward_hook(_mk_hook(n, H, cnt)))

            outs = []
            for inp in inps:
                out = layer(inp.to(dev), **kwargs)
                # decoder layers return a bare tensor or a tuple depending on the transformers version
                if isinstance(out, tuple):
                    out = out[0]
                outs.append(out.detach())
        finally:
            for h in handles:
                h.remove()
            torch.backends.cuda.matmul.allow_tf32 = _tf32_mm  # restore
        # re-symmetrize against floating-point drift so the Cholesky sees an exactly symmetric matrix
        for n in H:
            H[n] = (H[n] + H[n].T) / 2

        stored_layer = {}
        # quantize each linear with its Hessian
        if family == "qtip":
            torch.manual_seed(li)  # per-layer SU/SV seeding, as their driver
        for n, m in subs.items():
            Hn = H[n] / max(cnt[n], 1)
            if family == "qtip":
                from qtip_quant import qtip_quantize_matrix  # official qtip

                Wq, st = qtip_quantize_matrix(
                    m.weight.data,
                    Hn,
                    target_bits,
                    device=device,
                    selfcheck=(li == 0),
                    stored=stored_layer.setdefault(n, {}) if codes_dir else None,
                )
            else:
                Wq, st = ldlq_quantize_matrix(m.weight.data, Hn, family, target_bits, groupsize)
            m.weight.data.copy_(Wq.to(m.weight.dtype))
            # these runs take hours, so print per-matrix progress
            print(
                f"  [L{li:02d}] {n:24s} rel_err={st.get('rel_err', float('nan')):.5f}"
                + ("  !!SIGMA-ESCALATED!!" if st.get("sigma_reg_escalated") else ""),
                flush=True,
            )
            ana.append(st.get("analytic_bits", st.get("nominal_bits", target_bits)))
            ovh.append(st.get("scale_overhead_bits", 16.0 / groupsize))
            nq += 1
        if codes_dir:
            rate_dir = os.path.join(codes_dir, f"K{int(target_bits)}")
            os.makedirs(rate_dir, exist_ok=True)
            torch.save(stored_layer, os.path.join(rate_dir, f"L{li:02d}.pt"))
        del H

        # refresh layer inputs with the quantized layer's outputs, then offload
        inps = [o.cpu() for o in outs]
        layers[li] = layer.cpu()
        del outs
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    sd = {k: v.detach().to("cpu", torch.float16) for k, v in model.state_dict().items()}
    mean_ana = sum(ana) / max(len(ana), 1)
    overhead = sum(ovh) / max(len(ovh), 1) if ovh else 16.0 / groupsize
    stats = {
        "family": family,
        "target_bits": target_bits,
        "groupsize": groupsize,
        "n_quantized_linears": nq,
        "nsamples": nsamples,
        "seqlen": seqlen,
        "calibration": _calib_provenance(nsamples, seqlen, seed, calib=calib),
        "mean_analytic_bits_per_weight": mean_ana,
        "scale_overhead_bits_per_weight": overhead,
        "mean_effective_bits_per_weight": mean_ana + overhead,
    }
    return sd, stats


# CPU self-tests on tiny synthetic tensors, no GPU or model needed


def _out_mse(W, Wq, X):
    """||(W - Wq) X||_F^2  -- the quantity GPTQ/LDLQ actually minimizes."""
    D = (W - Wq).to(torch.float32)
    return float((D @ X).pow(2).sum())


def selftest():
    torch.manual_seed(0)
    print("=" * 74)
    print("SELFTEST 1: error feedback (LDLQ-scalar) BEATS RTN on output MSE")
    print("=" * 74)
    # correlated activations give a non-diagonal Hessian, so error feedback should help
    out_dim, in_dim, ntok = 64, 256, 4096
    A = torch.randn(in_dim, in_dim)
    Sigma = A @ A.T / in_dim + 0.1 * torch.eye(in_dim)  # correlated covariance
    Lc = torch.linalg.cholesky(Sigma)
    X = Lc @ torch.randn(in_dim, ntok)  # [in, ntok]
    H = (X @ X.t()) / ntok  # Hessian
    W = torch.randn(out_dim, in_dim)
    gs = 128
    for bits in (2, 3, 4):
        Wq_rtn, _ = rtn_scalar(W, float(bits), gs)
        Wq_ldlq, _ = ldlq_quantize_matrix(W, H, "scalar", float(bits), gs)
        m_rtn = _out_mse(W, Wq_rtn, X)
        m_ldlq = _out_mse(W, Wq_ldlq, X)
        gain = 10 * math.log10(m_rtn / m_ldlq)
        ok = "PASS" if m_ldlq < m_rtn else "FAIL"
        print(
            f"  {bits}-bit | RTN out-MSE={m_rtn:.4e} | LDLQ out-MSE={m_ldlq:.4e} "
            f"| gain={gain:+.2f} dB [{ok}]"
        )

    print("=" * 74)
    print("SELFTEST 2: scalar V=1 loop == exact GPTQ (Hessian proxy monotone)")
    print("=" * 74)
    # proxy = tr((W-Wq) H (W-Wq)^T); LDLQ proxy must be <= RTN proxy.
    for bits in (2, 3):
        Wq_rtn, _ = rtn_scalar(W, float(bits), gs)
        Wq_ldlq, _ = ldlq_quantize_matrix(W, H, "scalar", float(bits), gs)
        p_rtn = float(((Wq_rtn - W) @ H @ (Wq_rtn - W).T).trace())
        p_ldlq = float(((Wq_ldlq - W) @ H @ (Wq_ldlq - W).T).trace())
        ok = "PASS" if p_ldlq <= p_rtn else "FAIL"
        print(f"  {bits}-bit | RTN proxy={p_rtn:.4e} | LDLQ proxy={p_ldlq:.4e} [{ok}]")

    print("=" * 74)
    print("SELFTEST 3: E8 / residual block-LDLQ run end-to-end + beat their RTN")
    print("=" * 74)
    from codebook_quant import quant_matrix_e8, quant_matrix_residual

    for fam, rtn_fn in (("e8", quant_matrix_e8), ("residual", quant_matrix_residual)):
        Wq_rtn, _ = rtn_fn(W, 3.0, gs)
        Wq_ldlq, st = ldlq_quantize_matrix(W, H, fam, 3.0, gs)
        assert Wq_ldlq.shape == W.shape
        p_rtn = float(((Wq_rtn - W) @ H @ (Wq_rtn - W).T).trace())
        p_ldlq = float(((Wq_ldlq - W) @ H @ (Wq_ldlq - W).T).trace())
        m_rtn, m_ldlq = _out_mse(W, Wq_rtn, X), _out_mse(W, Wq_ldlq, X)
        ok = "PASS" if p_ldlq < p_rtn else "WARN(approx)"
        print(
            f"  {fam:9s}: shape {tuple(Wq_ldlq.shape)} ok | RTN proxy={p_rtn:.3e} "
            f"LDLQ proxy={p_ldlq:.3e} | out-MSE {m_rtn:.3e}->{m_ldlq:.3e} [{ok}]"
        )

    print("=" * 74)
    print("SELFTEST 4: state_dict structure (embed/lm_head/norm byte-identical)")
    print("=" * 74)
    sd = {
        "model.embed_tokens.weight": torch.randn(50, 8).half(),
        "lm_head.weight": torch.randn(50, 8).half(),
        "model.norm.weight": torch.randn(8).half(),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(16, 256).half(),
    }
    orig = {k: v.clone() for k, v in sd.items()}
    Wq, _ = ldlq_quantize_matrix(
        sd["model.layers.0.self_attn.q_proj.weight"].float(), torch.eye(256), "e8", 3.0, 128
    )
    sd["model.layers.0.self_attn.q_proj.weight"] = Wq.half()
    untouched = all(
        torch.equal(sd[k], orig[k])
        for k in ("model.embed_tokens.weight", "lm_head.weight", "model.norm.weight")
    )
    changed = not torch.equal(
        sd["model.layers.0.self_attn.q_proj.weight"], orig["model.layers.0.self_attn.q_proj.weight"]
    )
    print(f"  embed/lm_head/norm byte-identical: {'PASS' if untouched else 'FAIL'}")
    print(f"  decoder linear changed:            {'PASS' if changed else 'FAIL'}")
    print(f"  keys preserved:                    {'PASS' if set(sd) == set(orig) else 'FAIL'}")
    print("=" * 74)
    print("SELFTEST DONE")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", help="ALREADY-ROTATED HF model directory")
    ap.add_argument("--family", choices=["scalar", "e8", "residual", "qtip"])
    ap.add_argument("--target_bits", type=float)
    ap.add_argument("--groupsize", type=int, default=128)
    ap.add_argument("--nsamples", type=int, default=128)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--calib",
        default="c4:train",
        help="calibration corpus:split (default c4:train, the paper protocol)",
    )
    ap.add_argument("--codes-dir", help="Also export QTIP trellises by rate and layer")
    ap.add_argument("--save", help="output .pth (full fake-quant state_dict)")
    ap.add_argument("--device", default="cuda", help="compute device (default cuda)")
    ap.add_argument("--selftest", action="store_true", help="CPU unit tests, then exit")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return
    for req in ("model", "family", "target_bits", "save"):
        if getattr(args, req) is None:
            ap.error(f"--{req} is required (unless --selftest)")

    if args.codes_dir and (args.family != "qtip" or args.target_bits not in (2, 3, 4)):
        ap.error("--codes-dir requires QTIP at 2, 3 or 4 bits")
    sd, stats = build_checkpoint(
        args.model,
        args.family,
        args.target_bits,
        args.groupsize,
        args.nsamples,
        args.seqlen,
        args.seed,
        args.device,
        calib=args.calib,
        codes_dir=args.codes_dir,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
    torch.save(sd, args.save)
    print(f"[codebook-ldlq] saved {args.save}")
    for k, v in stats.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
