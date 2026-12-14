#!/usr/bin/env python3
"""QuaRot-style residual Hadamard rotation (weight-only, R1), data-free.

Makes the weights incoherent (outliers spread out) so they quantize better,
while keeping the network function *identical* by fusing a fixed orthogonal
rotation Q into the residual stream:

  * fuse each RMSNorm scale gamma into the linears that read it (norm -> pure
    normalize, which commutes with an orthogonal Q);
  * rotate the residual by Q:
      - input-side reads (q,k,v,gate,up,lm_head, embed): W <- W @ Q
      - residual writes (o_proj, down_proj):             W <- Q^T @ W
      - embed_tokens.weight (rows are hidden vectors):   E <- E @ Q

Q = randomized Hadamard: (1/sqrt(n)) H diag(+-1). Orthogonal, so the residual
rotation cancels across read/write and the output is unchanged (verify with
--check: rotated fp16 ppl must equal original).

Saves a rotated fp16 HF checkpoint that can be calibrated/quantized like any model.
"""

import os
import sys

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import torch
import torch.nn as nn
import transformers


def hadamard(n):
    from scipy.linalg import hadamard as _h

    H = torch.tensor(_h(n), dtype=torch.float64)
    return H / (n**0.5)


def random_orthogonal(n, seed=0):
    """Haar-random orthogonal matrix via QR of a Gaussian (float64).

    Fallback for dimensions where a fast Hadamard is unavailable (n not a power
    of two, e.g. Qwen3-14B/32B hidden=5120). A random rotation is exactly
    orthogonal (so the residual rotation still cancels and the network function
    is preserved — gated by --check) and spreads outliers just like Hadamard:
    it is the same incoherence-processing family QuIP/QuaRot draw from (QuIP's
    analysis is for random orthogonal; Hadamard is a cheap deterministic proxy).
    """
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(n, n, generator=g, dtype=torch.float64)
    Qm, R = torch.linalg.qr(A)
    # fix signs so Q is Haar (diag(sign(R)) makes the decomposition unique)
    Qm = Qm * torch.sign(torch.diagonal(R)).unsqueeze(0)
    return Qm


def is_pow2(n):
    return n > 0 and (n & (n - 1)) == 0


def rotation_matrix(n, seed=0):
    """Orthogonal rotation for the residual stream: randomized Hadamard when n
    is a power of two, else a Haar-random orthogonal matrix (same effect for
    weight-only fake-quant; verified function-preserving via --check)."""
    if is_pow2(n):
        return randomized_hadamard(n, seed)
    return random_orthogonal(n, seed)


def randomized_hadamard(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    signs = torch.randint(0, 2, (n,), generator=g, dtype=torch.float64) * 2 - 1
    return hadamard(n) * signs.unsqueeze(0)  # (1/sqrt n) H diag(±1)


@torch.no_grad()
def fuse_norm_into(linears, norm):
    """Fold RMSNorm scale gamma into the linears reading it; set gamma=1."""
    gamma = norm.weight.data.double()
    for lin in linears:
        lin.weight.data = (lin.weight.data.double() * gamma.unsqueeze(0)).to(lin.weight.dtype)
    norm.weight.data = torch.ones_like(norm.weight.data)


@torch.no_grad()
def rot_in(lin, Q):  # W <- W @ Q  (rotate input/hidden dim)
    lin.weight.data = (lin.weight.data.double() @ Q).to(lin.weight.dtype)


@torch.no_grad()
def rot_out(lin, Q):  # W <- Q^T @ W (rotate output/hidden dim)
    lin.weight.data = (Q.t() @ lin.weight.data.double()).to(lin.weight.dtype)
    if lin.bias is not None:
        lin.bias.data = (Q.t() @ lin.bias.data.double()).to(lin.bias.dtype)


@torch.no_grad()
def _rotate_v_out_heads(v_proj, n_kv, hd, Hd):
    """R2: rotate each kv-head's value output by Hd (I_{n_kv} kron Hd) @ W_v."""
    W = v_proj.weight.data.double().view(n_kv, hd, -1)  # [n_kv, hd, in]
    v_proj.weight.data = (
        torch.einsum("ij,hjk->hik", Hd, W).reshape(n_kv * hd, -1).to(v_proj.weight.dtype)
    )
    if v_proj.bias is not None:
        b = v_proj.bias.data.double().view(n_kv, hd)
        v_proj.bias.data = torch.einsum("ij,hj->hi", Hd, b).reshape(-1).to(v_proj.bias.dtype)


@torch.no_grad()
def _rotate_o_in_heads(o_proj, n_head, hd, Hd):
    """R2 inverse: o_proj input per q-head rotated by Hd^T -> W_o @ (I_{n_head} kron Hd^T)."""
    W = o_proj.weight.data.double().view(-1, n_head, hd)  # [hidden, n_head, hd]
    o_proj.weight.data = (
        torch.einsum("ohj,ji->ohi", W, Hd.t())
        .reshape(W.shape[0], n_head * hd)
        .to(o_proj.weight.dtype)
    )


@torch.no_grad()
def rotate(model, seed=0, r2=True, Q=None):
    """Fuse residual rotation R1 (and optional R2). If Q is given (e.g. a LEARNED
    SpinQuant rotation) it is used for R1 instead of a random Hadamard; must be a
    [h,h] orthogonal matrix (function-preservation still verified via --check)."""
    cfg = model.config
    h = cfg.hidden_size
    inner = model.model
    dev = inner.embed_tokens.weight.device
    if Q is not None:
        Q = Q.to(device=dev, dtype=torch.float64)
        print(f"[rotate] R1 residual rotation: PROVIDED learned Q (hidden={h})")
    else:
        Q = rotation_matrix(h, seed).to(dev)
        print(
            f"[rotate] R1 residual rotation: "
            f"{'Hadamard' if is_pow2(h) else 'random-orthogonal'} (hidden={h})"
        )
    # R1: rotate the residual stream
    inner.embed_tokens.weight.data = (inner.embed_tokens.weight.data.double() @ Q).to(
        inner.embed_tokens.weight.dtype
    )
    for layer in inner.layers:
        a, m = layer.self_attn, layer.mlp
        fuse_norm_into([a.q_proj, a.k_proj, a.v_proj], layer.input_layernorm)
        fuse_norm_into([m.gate_proj, m.up_proj], layer.post_attention_layernorm)
        for lin in (a.q_proj, a.k_proj, a.v_proj, m.gate_proj, m.up_proj):
            rot_in(lin, Q)
        rot_out(a.o_proj, Q)
        rot_out(m.down_proj, Q)
    lm_head = model.lm_head if not cfg.tie_word_embeddings else model.get_output_embeddings()
    fuse_norm_into([lm_head], inner.norm)
    rot_in(lm_head, Q)
    # R2: per-head rotation on the value and output path
    if r2:
        n_head = cfg.num_attention_heads
        n_kv = getattr(cfg, "num_key_value_heads", n_head)
        hd = getattr(cfg, "head_dim", h // n_head)
        assert hd & (hd - 1) == 0, f"head_dim {hd} not power-of-2 for R2 Hadamard"
        Hd = randomized_hadamard(hd, seed + 1).to(dev)
        for layer in inner.layers:
            a = layer.self_attn
            _rotate_v_out_heads(a.v_proj, n_kv, hd, Hd)
            _rotate_o_in_heads(a.o_proj, n_head, hd, Hd)
    return model


@torch.no_grad()
def quick_ppl(model, tok, seqlen=2048, nwin=20):
    from datasets import load_dataset

    test = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    ids = tok("\n\n".join(test["text"]), return_tensors="pt").input_ids
    n = min(nwin, ids.shape[1] // seqlen)
    loss_fct = nn.CrossEntropyLoss(reduction="sum")
    tot = 0.0
    for i in range(n):
        b = ids[:, i * seqlen : (i + 1) * seqlen].to(model.device)
        lg = model(b).logits.float()
        tot += loss_fct(lg[:, :-1].reshape(-1, lg.size(-1)), b[:, 1:].reshape(-1)).item()
    return torch.exp(torch.tensor(tot / (n * (seqlen - 1)))).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", action="store_true", help="verify rotated fp16 ppl == original")
    args = ap.parse_args()

    tok = transformers.AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if args.check:
        m0 = transformers.AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.float16, device_map="cuda"
        )
        p0 = quick_ppl(m0, tok)
        print(f"[rotate] original fp16 ppl (20 win) = {p0:.4f}")
        del m0
        torch.cuda.empty_cache()

    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map="cuda"
    )
    if not is_pow2(model.config.hidden_size):
        print(
            f"[rotate] hidden_size {model.config.hidden_size} not power-of-2; "
            f"using random-orthogonal R1 (function-preserving, verify with --check)."
        )
    rotate(model, args.seed)
    if args.check:
        p1 = quick_ppl(model, tok)
        print(f"[rotate] rotated  fp16 ppl (20 win) = {p1:.4f}  (should match original)")

    os.makedirs(args.out_dir, exist_ok=True)
    model.save_pretrained(args.out_dir, safe_serialization=True)
    tok.save_pretrained(args.out_dir)
    print(f"[rotate] saved rotated model -> {args.out_dir}")


if __name__ == "__main__":
    main()
