"""Gate for v5/model/lattn.py under bf16 autocast (era-v5-lab #1959). CPU, torch only.
Run: python -m pytest -q tests/gates/test_lattn_autocast.py   (from the repository root)

docs/LATTN_INTERFACE.md item 4: "with bf16 inputs the softmax logits are computed in fp32 and the weights are cast back to
the delta dtype". The trainer runs the model under torch.autocast(bfloat16). There, the score einsum is a matmul, which
autocast casts to bf16 even after .float(), so the logits are bf16. CPU autocast casts matmuls the same way as CUDA.
"""
import math
import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from v5.model.lattn import LayerAttention, lattn_mix, rn  # noqa: E402

B, T, D, K = 2, 8, 64, 6


def inputs(dtype=torch.float32, sharp=True):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(B, T, D, generator=g)
    deltas = [torch.randn(B, T, D, generator=g) for _ in range(K)]
    if sharp:  # a trained-like stack: one earlier delta lines up with x, so its logit is large and the weights are sharp
        deltas[2] = deltas[2] + 3 * x
    return x.to(dtype), [d.to(dtype) for d in deltas]


def reference(x, deltas, n_heads):
    """The documented formula in fp64, no autocast (per_slice_norm False: rn over the full width)."""
    xd, Kd = x.double(), torch.stack(deltas, 2).double()
    norm = lambda t: F.rms_norm(t, (t.size(-1),))  # noqa: E731
    dh = D // n_heads
    q = norm(xd).view(B, T, n_heads, dh)
    k = norm(Kd).view(B, T, K, n_heads, dh)
    w = torch.softmax(torch.einsum("bthd,btkhd->bthk", q, k) / math.sqrt(dh), dim=-1)
    return torch.einsum("bthk,btkhd->bthd", w, Kd.view(B, T, K, n_heads, dh)).reshape(B, T, D), w


def before_1959(x, deltas, n_heads):
    """lattn_mix as it was at 402885f, kept here to show that without autocast nothing changes."""
    Kt = torch.stack(list(deltas), dim=2)
    d = x.size(-1)
    if n_heads == 1:
        qn, kn = rn(x), rn(Kt)
        w = torch.softmax(torch.einsum("btd,btkd->btk", qn.float(), kn.float()) / math.sqrt(d), dim=-1)
        return torch.einsum("btk,btkd->btd", w.to(Kt.dtype), Kt)
    dh = d // n_heads
    qn, kn = rn(x).float().view(*x.shape[:2], n_heads, dh), rn(Kt).float().view(*Kt.shape[:3], n_heads, dh)
    w = torch.softmax(torch.einsum("bthd,btkhd->bthk", qn, kn) / math.sqrt(dh), dim=-1)
    return torch.einsum("bthk,btkhd->bthd", w.to(Kt.dtype), Kt.view(*Kt.shape[:3], n_heads, dh)).reshape(*x.shape)


@pytest.mark.parametrize("n_heads", [1, 4])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_without_autocast_nothing_changes(n_heads, dtype):
    x, deltas = inputs(dtype)
    assert torch.equal(lattn_mix(x, deltas, n_heads), before_1959(x, deltas, n_heads))


@pytest.mark.parametrize("n_heads", [1, 4])
def test_control_fp32_matches_the_formula(n_heads):
    x, deltas = inputs()
    ref, w = reference(x, deltas, n_heads)
    assert w.max() > 0.9  # the inputs are sharp, the case where bf16 logits hurt most
    torch.testing.assert_close(lattn_mix(x, deltas, n_heads).double(), ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("n_heads", [1, 4])
def test_under_bf16_autocast_fp32_inputs_give_the_fp32_mix(n_heads):
    x, deltas = inputs()
    ref, _ = reference(x, deltas, n_heads)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        mix = lattn_mix(x, deltas, n_heads)
    assert mix.dtype == torch.float32
    torch.testing.assert_close(mix.double(), ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("n_heads", [1, 4])
def test_under_bf16_autocast_bf16_inputs_follow_the_documented_rule(n_heads):
    # Item 4: fp32 logits, weights cast back to the delta dtype. The same as without autocast, bit for bit.
    x, deltas = inputs(torch.bfloat16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        mix = lattn_mix(x, deltas, n_heads)
    assert torch.equal(mix, lattn_mix(x, deltas, n_heads))


@pytest.mark.parametrize("n_heads", [1, 4])
def test_under_bf16_autocast_the_gradient_matches_fp32(n_heads):
    # The loss weights the output with fixed random numbers. sum(out**2) would not do: rn(mix) has RMS 1, so with y = 0
    # that loss is a constant and every gradient is about zero, which passes before the fix too (KE2 review on #7).
    weight = torch.randn(B, T, D, generator=torch.Generator().manual_seed(1))

    def grads(autocast):
        x, deltas = inputs()
        x.requires_grad_(True)
        for d in deltas:
            d.requires_grad_(True)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
            out = LayerAttention(8, n_heads)(torch.zeros_like(x), x, deltas)
        (out.float() * weight).sum().backward()
        return x.grad, torch.stack([d.grad for d in deltas])

    # Before the fix: off by 1.7 to 3.2% for x and about 0.5% for the deltas (bf16 logits). With it: the same numbers.
    for got, want in zip(grads(True), grads(False)):
        assert want.abs().max() > 1e-4  # a real gradient, not a near-zero one
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5 * want.abs().max().item())
