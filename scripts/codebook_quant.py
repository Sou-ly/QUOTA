#!/usr/bin/env python3
"""Rounding primitives and standalone round-to-nearest baselines.

For an eight-dimensional vector, compare the nearest points in D8 and its
half-integer translate. To find the nearest D8 point, round each coordinate
and repair odd parity by changing the coordinate with the largest rounding
error. The residual variant applies a second codebook to the first error.

The command reads a rotated checkpoint and quantizes only decoder linears.
Use --selftest to check the lattice implementation and model round trip.
"""

import argparse
import math
import os

import torch

# E8 lattice nearest-point search, vectorized over a leading batch of [..., 8] inputs


def nearest_D8(y: torch.Tensor) -> torch.Tensor:
    """Nearest point of D8 = { x in Z^8 : sum(x) is even } (the checkerboard lattice).

    Round each coordinate; if the rounded coordinate-sum is odd, replace the single
    worst-rounded coordinate with its second-nearest integer (this changes the sum
    by ±1, restoring even parity, and is the minimal-distortion parity fix).
    """
    r = torch.round(y)
    diff = y - r  # in [-0.5, 0.5]
    s = r.sum(dim=-1)  # integer (r is integer-valued)
    odd = s.round().long() % 2 != 0  # [...]
    # the worst-rounded coordinate's second-nearest integer lies one step toward the true value
    k = diff.abs().argmax(dim=-1, keepdim=True)  # [...,1]
    sgn = torch.sign(diff.gather(-1, k))
    sgn = torch.where(sgn == 0, torch.ones_like(sgn), sgn)  # tie -> +1
    adjust = torch.zeros_like(r).scatter_(-1, k, sgn)
    r_alt = r + adjust
    return torch.where(odd.unsqueeze(-1), r_alt, r)


def nearest_E8(y: torch.Tensor) -> torch.Tensor:
    """Nearest point of E8 = D8 ∪ (D8 + ½·1). Closer of the two cosets."""
    d0 = nearest_D8(y)
    d1 = nearest_D8(y - 0.5) + 0.5
    e0 = (y - d0).pow(2).sum(dim=-1)
    e1 = (y - d1).pow(2).sum(dim=-1)
    return torch.where((e1 < e0).unsqueeze(-1), d1, d0)


def is_valid_E8(pts: torch.Tensor, tol: float = 1e-4) -> torch.Tensor:
    """Boolean mask [...]: True where pts is a valid E8 point.

    Valid iff (2*x) is all-integer, all-integer-parts share parity (all even ->
    integer coset, all odd -> half-integer coset), and coordinate sum is even.
    """
    two = pts * 2.0
    all_half_int = (two - torch.round(two)).abs().max(dim=-1).values < tol
    tt = torch.round(two).long()
    par = tt % 2  # 0 (integer coord) or 1 (half)
    same_coset = par.min(dim=-1).values == par.max(dim=-1).values
    even_sum = (torch.round(pts.sum(dim=-1)).long() % 2 == 0) & (
        (pts.sum(dim=-1) - torch.round(pts.sum(dim=-1))).abs() < tol
    )
    return all_half_int & same_coset & even_sum


# entropy and rate estimation in bits per weight


def _entropy_bits_per_symbol(codes_int: torch.Tensor) -> float:
    """Shannon entropy (bits) of the empirical distribution over integer codewords.

    codes_int: [N, D] integer tensor (each row = one codeword). Returns H in bits.
    """
    uniq, counts = torch.unique(codes_int, dim=0, return_counts=True)
    p = counts.float() / counts.sum()
    return float(-(p * torch.log2(p)).sum())


def entropy_bits_per_weight_e8(lat: torch.Tensor) -> float:
    """bits/weight for an E8 assignment. lat: [N,8] lattice points (½-int allowed)."""
    codes = torch.round(lat * 2.0).long()  # exact integer identity of codeword
    return _entropy_bits_per_symbol(codes) / 8.0


def entropy_bits_per_weight_scalar(levels: torch.Tensor) -> float:
    """bits/weight for a scalar assignment. levels: [N] integer quantization levels."""
    return _entropy_bits_per_symbol(levels.reshape(-1, 1).long())


# low-level quantizers parameterized by a lattice step that sets the rate


def e8_quantize(vecs: torch.Tensor, step: float):
    """Quantize [...,8] vectors to E8 with spacing `step`. Returns (deq, lat)."""
    lat = nearest_E8(vecs / step)
    return lat * step, lat


def scalar_quantize(x: torch.Tensor, step: float):
    """Uniform scalar quantize with spacing `step`. Returns (deq, levels)."""
    lev = torch.round(x / step)
    return lev * step, lev


def differential_entropy_per_dim(x, bins=4096):
    """Estimate the per-dimension differential entropy h(X) in BITS via a histogram.

    h(X) = -∫ f log2 f  ≈  -Σ p_i log2(p_i / Δ)  = -Σ p_i log2 p_i + log2 Δ.
    x is flattened; assumed i.i.d.-ish (true after Hadamard incoherence rotation).
    """
    x = x.reshape(-1).float()
    lo, hi = float(x.min()), float(x.max())
    if hi <= lo:
        return 0.0
    delta = (hi - lo) / bins
    hist = torch.histc(x, bins=bins, min=lo, max=hi)
    p = hist / hist.sum()
    nz = p > 0
    return float(-(p[nz] * torch.log2(p[nz])).sum()) + math.log2(delta)


def step_for_rate(x, target_bits):
    """Entropy-constrained lattice scale for a target rate (bits/dim).

    High-resolution entropy-constrained quantization: R = h(X) - log2(s), where s
    is the lattice covolume^(1/d). Both Z (scalar) and E8 have determinant 1, so
    the SAME s yields the SAME rate -- E8 then wins purely on distortion via its
    smaller normalized second moment G(E8)/G(Z) = 0.86 (the 0.65 dB packing gain).
    This is robust (no empirical-entropy sample-size ceiling that collapses the
    step to ~0 / near-lossless).  s = 2^(h - R).
    """
    h = differential_entropy_per_dim(x)
    return float(2.0 ** (h - target_bits))


# weight-matrix quantizers that normalize per group by absmax and then apply a codebook


def _reshape_groups(W, groupsize):
    """[out,in] -> per-group absmax-normalized weights + scales for round-trip.

    Groups run along the in-dimension (columns), matching GPTQ groupsize=128.
    Returns (w_norm [out, ng, g], scale [out, ng, 1], in_pad, orig_in).
    """
    out, inf = W.shape
    g = groupsize
    ng = (inf + g - 1) // g
    pad = ng * g - inf
    Wp = W if pad == 0 else torch.nn.functional.pad(W, (0, pad))
    wg = Wp.view(out, ng, g)
    scale = wg.abs().amax(dim=2, keepdim=True).clamp_min(1e-8)  # [out,ng,1]
    return wg / scale, scale, pad, inf


def _restore(wg, scale, pad, inf):
    out, ng, g = wg.shape
    Wp = (wg * scale).reshape(out, ng * g)
    return Wp[:, :inf].contiguous()


def quant_matrix_scalar(W, target_bits, groupsize, nominal=True):
    """Per-group absmax symmetric uniform (GPTQ-RTN). nbits = round(target_bits)."""
    w_norm, scale, pad, inf = _reshape_groups(W, groupsize)
    nbits = int(round(target_bits))
    qmax = (1 << (nbits - 1)) - 1  # symmetric signed range
    step = 1.0 / qmax  # normalized weights in [-1,1]
    lev = torch.round(w_norm / step).clamp_(-qmax, qmax)
    wq = _restore(lev * step, scale, pad, inf)
    ach = entropy_bits_per_weight_scalar(lev.reshape(-1))
    return wq, {
        "nominal_bits": float(nbits),
        "entropy_bits": ach,
        "scale_overhead_bits": 16.0 / groupsize,
    }


def quant_matrix_e8(W, target_bits, groupsize):
    """E8-lattice VQ; rate matched to target_bits via analytic entropy-constrained step."""
    w_norm, scale, pad, inf = _reshape_groups(W, groupsize)
    step = step_for_rate(w_norm, target_bits)
    out, ng, g = w_norm.shape
    flat = w_norm.reshape(-1)
    n8 = (flat.numel() // 8) * 8
    vecs = flat[:n8].reshape(-1, 8)
    deq, lat = e8_quantize(vecs, step)
    flat = flat.clone()
    flat[:n8] = deq.reshape(-1)
    wq = _restore(flat.reshape(out, ng, g), scale, pad, inf)
    ach = entropy_bits_per_weight_e8(lat)
    analytic = differential_entropy_per_dim(w_norm) - math.log2(step)
    return wq, {
        "entropy_bits": ach,
        "analytic_bits": analytic,
        "step": step,
        "scale_overhead_bits": 16.0 / groupsize,
    }


def quant_matrix_residual(W, target_bits, groupsize):
    """2-level RVQ: coarse E8 (target/2) + E8 on the residual (target/2)."""
    w_norm, scale, pad, inf = _reshape_groups(W, groupsize)
    out, ng, g = w_norm.shape
    flat = w_norm.reshape(-1)
    n8 = (flat.numel() // 8) * 8
    vecs = flat[:n8].reshape(-1, 8)
    half = target_bits / 2.0
    # level 1: coarse E8
    step1 = step_for_rate(w_norm, half)
    deq1, lat1 = e8_quantize(vecs, step1)
    resid = vecs - deq1
    # level 2: E8 on the residual (its own differential entropy)
    step2 = step_for_rate(resid, half)
    deq2, lat2 = e8_quantize(resid, step2)
    deq = deq1 + deq2
    flat = flat.clone()
    flat[:n8] = deq.reshape(-1)
    wq = _restore(flat.reshape(out, ng, g), scale, pad, inf)
    b1 = entropy_bits_per_weight_e8(lat1)
    b2 = entropy_bits_per_weight_e8(lat2)
    a1 = differential_entropy_per_dim(w_norm) - math.log2(step1)
    a2 = differential_entropy_per_dim(resid) - math.log2(step2)
    return wq, {
        "entropy_bits": b1 + b2,
        "analytic_bits": a1 + a2,
        "level1_bits": b1,
        "level2_bits": b2,
        "step1": step1,
        "step2": step2,
        "scale_overhead_bits": 16.0 / groupsize,
    }


_FAMILIES = {
    "scalar": quant_matrix_scalar,
    "e8": quant_matrix_e8,
    "residual": quant_matrix_residual,
}


# checkpoint generation as a full model state_dict in the fake-quant format


def _is_decoder_linear(name):
    return name.startswith("model.layers.") and name.endswith(
        ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    )


def build_checkpoint(model_dir, family, target_bits, groupsize, device):
    """Load HF model, fake-quantize decoder linears, return (state_dict, stats)."""
    import transformers

    quant_fn = _FAMILIES[family]
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.float16, device_map=device
    )
    model.eval()
    emp, ana, nq = [], [], 0
    with torch.no_grad():
        for name, mod in model.named_modules():
            if isinstance(mod, torch.nn.Linear) and _is_decoder_linear(name):
                W = mod.weight.data.to(torch.float32)
                wq, stats = quant_fn(W, target_bits, groupsize)
                mod.weight.data.copy_(wq.to(torch.float16))
                emp.append(stats["entropy_bits"])
                ana.append(stats.get("analytic_bits", stats.get("nominal_bits", target_bits)))
                nq += 1
    sd = {k: v.detach().to("cpu", torch.float16) for k, v in model.state_dict().items()}
    mean_emp = sum(emp) / max(len(emp), 1)
    mean_ana = sum(ana) / max(len(ana), 1)
    overhead = 16.0 / groupsize
    # the analytic rate is the trustworthy achieved rate, while empirical entropy is a sanity check that under-reads at high rates on small matrices
    return sd, {
        "family": family,
        "target_bits": target_bits,
        "groupsize": groupsize,
        "n_quantized_linears": nq,
        "mean_analytic_bits_per_weight": mean_ana,
        "mean_empirical_entropy_bits_per_weight": mean_emp,
        "scale_overhead_bits_per_weight": overhead,
        "mean_effective_bits_per_weight": mean_ana + overhead,
    }


# CPU self-tests on tiny random tensors, safe to run without a GPU


def selftest():
    torch.manual_seed(0)
    print("=" * 70)
    print("SELFTEST 1: nearest_E8 validity + idempotency")
    print("=" * 70)
    y = torch.randn(20000, 8)
    e = nearest_E8(y)
    valid = is_valid_E8(e)
    print(
        f"  valid E8 points: {int(valid.sum())}/{valid.numel()} "
        f"({'PASS' if valid.all() else 'FAIL'})"
    )
    # idempotency: quantizing a lattice point returns itself
    e2 = nearest_E8(e)
    idem = torch.allclose(e, e2, atol=1e-5)
    print(
        f"  idempotent (Q(Q(y))==Q(y)): {'PASS' if idem else 'FAIL'} "
        f"(max diff {float((e - e2).abs().max()):.2e})"
    )
    # explicit lattice generators: origin, a D8 point, a half-integer point
    tests = torch.tensor(
        [
            [0.0] * 8,
            [1.0, 1.0, 0, 0, 0, 0, 0, 0],  # even-sum integer (D8)
            [0.5] * 8,
        ]
    )  # half-integer coset
    ti = nearest_E8(tests)
    print(f"  known-point fixation: {'PASS' if torch.allclose(ti, tests, atol=1e-5) else 'FAIL'}")

    print("=" * 70)
    print("SELFTEST 2: E8 vs scalar MSE at MATCHED bits/weight (Gaussian source)")
    print("=" * 70)
    print("  Entropy-constrained: Z and E8 both have det=1, so the SAME lattice")
    print("  covolume s => SAME rate. E8 must then WIN on MSE by the sphere-packing")
    print("  gain G(Z)/G(E8) = (1/12)/0.0717 = 1.16 => ~0.65 dB (the crux).")
    data = torch.randn(8_000_000)  # 1M 8-D vectors: entropy well-sampled at these R
    v = data.reshape(-1, 8)
    for tgt in (2.0, 3.0, 4.0):
        s = step_for_rate(data, tgt)  # matched covolume for both quantizers
        s_deq, s_lev = scalar_quantize(data, s)
        s_bits = entropy_bits_per_weight_scalar(s_lev)
        s_mse = float((data - s_deq).pow(2).mean())
        e_deq, e_lat = e8_quantize(v, s)
        e_bits = entropy_bits_per_weight_e8(e_lat)
        e_mse = float((v - e_deq).pow(2).mean())
        gain_db = 10 * math.log10(s_mse / e_mse)
        verdict = "PASS" if e_mse < s_mse else "FAIL"
        print(
            f"  target={tgt:.1f}b | scalar: {s_bits:.3f}b MSE={s_mse:.5e} | "
            f"E8: {e_bits:.3f}b MSE={e_mse:.5e} | gain={gain_db:+.2f}dB [{verdict}]"
        )
    print("  (theoretical high-res packing gain = 0.65 dB; expect matched entropies)")

    print("=" * 70)
    print("SELFTEST 3: matrix round-trip reproduces fp16 state_dict structure")
    print("=" * 70)
    # tiny fake decoder linear [out=16, in=128], groupsize 128 -> 16 E8 vecs/row
    W = torch.randn(16, 128)
    for fam in ("scalar", "e8", "residual"):
        wq, stats = _FAMILIES[fam](W, target_bits=3.0, groupsize=128)
        assert wq.shape == W.shape and wq.dtype == W.dtype
        mse = float((W - wq).pow(2).mean())
        print(
            f"  {fam:9s}: shape {tuple(wq.shape)} ok | "
            f"entropy_bits={stats['entropy_bits']:.3f} | MSE={mse:.4e}"
        )
    # simulate state_dict: lm_head/embed/norm untouched, layer linear quantized
    sd = {
        "model.embed_tokens.weight": torch.randn(50, 8).half(),
        "lm_head.weight": torch.randn(50, 8).half(),
        "model.norm.weight": torch.randn(8).half(),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(16, 128).half(),
    }
    orig = {k: v.clone() for k, v in sd.items()}
    wq, _ = quant_matrix_e8(sd["model.layers.0.self_attn.q_proj.weight"].float(), 3.0, 128)
    sd["model.layers.0.self_attn.q_proj.weight"] = wq.half()
    untouched = all(
        torch.equal(sd[k], orig[k])
        for k in ("model.embed_tokens.weight", "lm_head.weight", "model.norm.weight")
    )
    changed = not torch.equal(
        sd["model.layers.0.self_attn.q_proj.weight"], orig["model.layers.0.self_attn.q_proj.weight"]
    )
    print(f"  embed/lm_head/norm byte-identical: {'PASS' if untouched else 'FAIL'}")
    print(f"  decoder linear changed: {'PASS' if changed else 'FAIL'}")
    print(f"  keys match model state_dict: {'PASS' if set(sd) == set(orig) else 'FAIL'}")
    print("=" * 70)
    print("SELFTEST DONE")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", help="ALREADY-ROTATED HF model directory")
    ap.add_argument("--family", choices=list(_FAMILIES), help="codebook family")
    ap.add_argument("--target_bits", type=float, help="target bits/weight rate")
    ap.add_argument("--groupsize", type=int, default=128)
    ap.add_argument("--save", help="output .pth (full fake-quant state_dict)")
    ap.add_argument("--device", default="cuda", help="compute device (default cuda)")
    ap.add_argument("--selftest", action="store_true", help="run CPU unit tests and exit")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return
    for req in ("model", "family", "target_bits", "save"):
        if getattr(args, req) is None:
            ap.error(f"--{req} is required (unless --selftest)")

    sd, stats = build_checkpoint(
        args.model, args.family, args.target_bits, args.groupsize, args.device
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
    torch.save(sd, args.save)
    print(f"[codebook] saved {args.save}")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print(
        f"  NOTE: analytic rate EXCLUDES the {stats['scale_overhead_bits_per_weight']:.3f} "
        f"b/weight per-group fp16 scale; effective rate is "
        f"{stats['mean_effective_bits_per_weight']:.3f} b/weight."
    )


if __name__ == "__main__":
    main()
