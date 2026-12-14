"""Stored QTIP candidates and transforms shared by search, packing and validation."""

import os
import torch
from scripts import qtip_quant as qq
from lib.algo.ldlq import _INV_PERMUTE

CODES = "out/qtip/codes"
TD = 16  # td_x = td_y = 16
TILE = TD * TD  # 256 weights per trellis
LIN_ORDER = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
]


def unpack_states(cb, packed):
    return cb.unpack_trellis(packed, TILE)  # [ntiles, 128] int32


def decode_tiles(cb, states, m, n, for_kernel=True):
    """states [ntiles,128] -> normalized hatWr [m, n] (fp16 lut values)."""
    lut = cb.lut.to(states.device)  # [2, 2^16]
    v = lut[:, states.long()]  # [2, ntiles, 128]
    v = v.permute(1, 2, 0).reshape(-1, TILE)  # hatX order 2t+v
    if for_kernel:
        v = v[..., _INV_PERMUTE.to(v.device)]
    v = v.reshape(m // TD, n // TD, TD, TD).transpose(1, 2).reshape(m, n)
    return v


def decode_packed(cb, packed, m, n, device="cuda"):
    st = unpack_states(cb, packed.to(device))
    return decode_tiles(cb, st, m, n)


def derotate(hatWr, SU, SV):
    """Official inverse RHT (as in qtip_quantize_matrix): rotated -> original basis."""
    return (qq._hadU_gen((qq._hadU_gen(hatWr) * SU).T) * SV).T


_HADK = {}


def _hadk(n, device, dtype):
    from lib.utils.matmul_had import get_hadK

    key = (n, str(device), dtype)
    if key not in _HADK:
        hk, K = get_hadK(n)
        _HADK[key] = (None if hk is None else hk.to(device, dtype), K)
    return _HADK[key]


def had_fast(X):
    """== matmul_hadU(X) (official), differentiable, CUDA. X [..., n]."""
    import fast_hadamard_transform as fht

    n = X.shape[-1]
    hk, K = _hadk(n, X.device, X.dtype)
    if K == 1:
        return fht.hadamard_transform(X.contiguous(), n**-0.5)
    Y = X.reshape(-1, K, n // K)
    Y = fht.hadamard_transform(Y.contiguous(), n**-0.5)
    Y = hk @ Y
    return Y.reshape(X.shape)


def derotate_fast(hatWr, SU, SV):
    return (had_fast((had_fast(hatWr) * SU).T) * SV).T


def load_layer(codes_dir, bits, li):
    return {
        K: torch.load(os.path.join(codes_dir, f"K{K}", f"L{li:02d}.pt"), weights_only=True)
        for K in bits
    }


def rotated_candidates(entries, device, dtype=torch.float64):
    """entries: {K: rec} for one matrix -> (cands [Kn, m, n] in rotated basis incl. Wscale,
    SU, SV as +-1 float64). Asserts SU/SV identical across K."""
    Ks = sorted(entries)
    su0, sv0 = entries[Ks[0]]["SU"], entries[Ks[0]]["SV"]
    for K in Ks[1:]:
        assert torch.equal(entries[K]["SU"], su0) and torch.equal(entries[K]["SV"], sv0), (
            "SU/SV differ across bit-widths"
        )
    out = []
    for K in Ks:
        e = entries[K]
        cb = qq.get_codebook(K, device).to(torch.float16)
        hat = decode_packed(cb, e["packed"].view(torch.uint16), e["m"], e["n"], device=device)
        out.append(hat.to(dtype) * e["Wscale"].to(device, dtype))
    SU = su0.to(device, dtype) * 2 - 1
    SV = sv0.to(device, dtype) * 2 - 1
    return torch.stack(out), SU, SV
