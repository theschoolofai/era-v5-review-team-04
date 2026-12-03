"""Layer-attention gate (CPU): the six items of docs/LATTN_INTERFACE.md, parity of output, mix and every gradient against an
independent float64 implementation of the lattn.py docstring (H = 1; H = 4 with full-width and per-slice norm), and the shared
eps. Width and depth are inputs: V5_LATTN_WIDTH (default 64), V5_LATTN_LAYERS (default 8). Team 4 review."""
import math
import os

import pytest
import torch

from v5.model import lattn, norms
from v5.model.lattn import LayerAttention, lattn_mix

WIDTH = int(os.environ.get("V5_LATTN_WIDTH", "64"))
NLAYER = int(os.environ.get("V5_LATTN_LAYERS", "8"))
TOL = 1e-4


def inputs(k, g, B=2, T=12, dtype=torch.float32):
    x, y = torch.randn(B, T, WIDTH, generator=g).to(dtype), torch.randn(B, T, WIDTH, generator=g).to(dtype)
    return x, y, [(torch.randn(B, T, WIDTH, generator=g) * 0.3).to(dtype) for _ in range(k)]


def ref_forward(y, x, deltas, n_layers, H, per_slice, eps):
    """Loops over deltas and heads in float64; no einsum strings shared with lattn.py."""
    B, T, d = x.shape
    dh = d // H

    def rn_full(t):
        return t / torch.sqrt(t.pow(2).mean(-1, keepdim=True) + eps)

    def rn_slice(t):
        return rn_full(t.reshape(*t.shape[:-1], H, dh)).reshape(t.shape)

    nrm = rn_slice if per_slice else rn_full
    q = nrm(x).reshape(B, T, H, dh)
    logits = torch.stack([(q * nrm(dj).reshape(B, T, H, dh)).sum(-1) for dj in deltas], -1) / math.sqrt(dh)
    w = torch.softmax(logits, -1)
    mix = sum(w[..., j, None] * dj.reshape(B, T, H, dh) for j, dj in enumerate(deltas)).reshape(B, T, d)
    return y + (1.0 / math.sqrt(2 * n_layers)) * (rn_slice(mix) if per_slice else rn_full(mix)), mix


def rel(a, b):
    a, b = a.detach().double(), b.detach().double()
    return float((a - b).abs().max() / (b.abs().max() + 1e-30))


@pytest.mark.parametrize(("H", "per_slice"), [(1, False), (4, False), (4, True)])
def test_output_mix_and_gradients_match_the_docstring(H, per_slice):
    g = torch.Generator().manual_seed(0)
    k = NLAYER - 1
    x, y, deltas = inputs(k, g)
    r = torch.randn_like(x)
    m = LayerAttention(NLAYER, H, per_slice)
    xs, ys, ds = x.clone().requires_grad_(True), y.clone().requires_grad_(True), [t.clone().requires_grad_(True) for t in deltas]
    out = m(ys, xs, ds)
    (out * r).sum().backward()
    xd, yd, dd = x.double().requires_grad_(True), y.double().requires_grad_(True), [t.double().requires_grad_(True) for t in deltas]
    eps = float(torch.finfo(torch.float32).eps) if lattn.RN_EPS[0] is None else float(lattn.RN_EPS[0])
    out_ref, mix_ref = ref_forward(yd, xd, dd, NLAYER, H, per_slice, eps)
    (out_ref * r.double()).sum().backward()
    errs = {"out": rel(out, out_ref), "mix": rel(lattn_mix(x, deltas, H, per_slice), mix_ref), "grad_x": rel(xs.grad, xd.grad),
            "grad_y": rel(ys.grad, yd.grad), "grad_deltas": max(rel(a.grad, b.grad) for a, b in zip(ds, dd, strict=True))}
    assert out.shape == (2, 12, WIDTH) and out.dtype == torch.float32 and math.isclose(m.alpha, 1 / math.sqrt(2 * NLAYER))
    assert max(errs.values()) < TOL, errs


def test_item1_single_head_formula_and_item5_no_parameters():
    g = torch.Generator().manual_seed(1)
    x, y, deltas = inputs(3, g)
    qn = torch.nn.functional.rms_norm(x, (WIDTH,))
    logits = torch.stack([(qn * torch.nn.functional.rms_norm(d, (WIDTH,))).sum(-1) for d in deltas], -1) / math.sqrt(WIDTH)
    w = torch.softmax(logits, -1)
    mix = sum(w[..., j, None] * d for j, d in enumerate(deltas))
    assert rel(lattn_mix(x, deltas), mix) < 1e-5
    assert list(LayerAttention(8).parameters()) == [] and list(LayerAttention(8, 4, True).parameters()) == []


def test_item2_head_independence_only_with_per_slice_norm():
    g = torch.Generator().manual_seed(2)
    x, _, deltas = inputs(5, g)
    dh = WIDTH // 4
    x2, d2 = x.clone(), [t.clone() for t in deltas]
    x2[..., dh:] += 1.0
    for t in d2:
        t[..., dh:] += 1.0
    assert torch.equal(lattn_mix(x, deltas, 4, True)[..., :dh], lattn_mix(x2, d2, 4, True)[..., :dh])
    assert not torch.equal(lattn_mix(x, deltas, 4, False)[..., :dh], lattn_mix(x2, d2, 4, False)[..., :dh])
    with pytest.raises(ValueError):
        lattn_mix(x, deltas, 3)                                             # width not divisible by n_heads


def test_item3_no_deltas_and_one_delta():
    g = torch.Generator().manual_seed(3)
    x, y, deltas = inputs(1, g)
    assert torch.equal(LayerAttention(NLAYER)(y, x, []), y)
    assert torch.equal(lattn_mix(x, deltas), deltas[0])                    # softmax of one element is exactly 1.0
    assert torch.equal(lattn_mix(x, deltas, 4, True), deltas[0])


def test_item4_bf16_inputs():
    g = torch.Generator().manual_seed(4)
    x, y, deltas = inputs(5, g, dtype=torch.bfloat16)
    m = LayerAttention(NLAYER)
    out = m(y, x, deltas)
    assert out.dtype == torch.bfloat16 and lattn_mix(x, deltas).dtype == torch.bfloat16
    eps = float(torch.finfo(torch.float32).eps)
    ref, _ = ref_forward(y.double(), x.double(), [t.double() for t in deltas], NLAYER, 1, False, eps)
    assert rel(out, ref) < 2e-2                                             # bf16 inputs, fp32 softmax, weights cast to bf16


def test_item5_gradients_reach_x_every_delta_and_y():
    g = torch.Generator().manual_seed(5)
    x, y, deltas = inputs(4, g)
    xs, ys, ds = x.requires_grad_(True), y.requires_grad_(True), [t.requires_grad_(True) for t in deltas]
    LayerAttention(NLAYER)(ys, xs, ds).square().sum().backward()
    for t in [xs, ys, *ds]:
        assert t.grad is not None and torch.isfinite(t.grad).all() and (t.grad != 0).any()


def test_eps_is_shared_with_norms():
    """Fails at 402885f: lattn.py kept its own RN_EPS list, so norms.set_rn_eps() (set from V5Config.rn_eps) did not reach layer attention."""
    g = torch.Generator().manual_seed(6)
    x, y, deltas = inputs(3, g)
    base = LayerAttention(NLAYER)(y, x, deltas)
    old = norms.RN_EPS[0]
    try:
        norms.set_rn_eps(1e-2)
        assert lattn.RN_EPS is norms.RN_EPS
        assert not torch.equal(LayerAttention(NLAYER)(y, x, deltas), base)
    finally:
        norms.set_rn_eps(old)
