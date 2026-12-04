"""Check the opt-in one-hot lookup against the released input implementation."""

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from v5.model.embedding_head import KASCodec, KASInput


def input_pair(codec, dtype, residual=False):
    rows = torch.arange(5 * 32, dtype=torch.uint8).reshape(5, 32)
    lengths = torch.tensor([1, 2, 31, 5, 32])
    reference = KASInput(rows, lengths, 8, codec, input_residual=residual).to(dtype)
    fast = KASInput(rows, lengths, 8, codec, input_residual=residual, onehot_fastpath=True).to(dtype)
    fast.load_state_dict(reference.state_dict())
    return reference, fast


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("residual", [False, True])
def test_identity_input_forward_and_backward(dtype, residual):
    torch.manual_seed(19)
    codec = KASCodec.onehot8192()
    reference, fast = input_pair(codec, dtype, residual)
    if residual:
        with torch.no_grad():
            reference.res_w2.weight.normal_(std=0.02)
        fast.load_state_dict(reference.state_dict())
    ids = torch.tensor([[4, 0, 4, 1], [3, 2, 0, 4]])
    codes = codec.codes(fast.rows[ids], fast.lengths[ids])
    assert fast._use_onehot_lookup()
    before, after = reference(ids), fast(ids)
    torch.testing.assert_close(before, after, atol=0, rtol=0)
    upstream = torch.randn_like(before)
    before.backward(upstream)
    after.backward(upstream)
    for old, new in zip(reference.parameters(), fast.parameters(), strict=True):
        torch.testing.assert_close(old.grad, new.grad, atol=1e-6, rtol=1e-6)
    assert torch.equal(codes, codec.codes(fast.rows[ids], fast.lengths[ids]))
    assert fast(ids[:, :0]).shape == (2, 0, 8)


def test_nonidentity_and_codec_changes_fall_back():
    identity = KASCodec.onehot8192()
    cases = (
        (KASCodec(torch.eye(256)[:, :64], torch.eye(32)), "custom code width"),
        (identity, "changed after first use"),
    )
    ids = torch.tensor([0, 2, 4])
    for codec, case in cases:
        reference, fast = input_pair(codec, torch.float32)
        if case == "changed after first use":
            assert fast._use_onehot_lookup()
            with torch.no_grad():
                codec.Phi[0, 0] = 0.5
        assert not fast._use_onehot_lookup(), case
        torch.testing.assert_close(reference(ids), fast(ids), atol=0, rtol=0)


def test_checkpoint_load_rechecks_codec():
    codec = KASCodec.onehot8192()
    reference, fast = input_pair(codec, torch.float32)
    assert fast._use_onehot_lookup()
    state = {k: value.clone() for k, value in codec.state_dict().items()}
    state["G"][0, 0] = 0.5
    codec.load_state_dict(state)
    assert not fast._use_onehot_lookup()
    torch.testing.assert_close(reference(torch.tensor([0, 4])), fast(torch.tensor([0, 4])), atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_p1536_input_bitwise_at_width_512(dtype):
    explicit = os.environ.get("V5_TABLE")
    checkout = os.environ.get("V5_LAB")
    if not (explicit or checkout):
        pytest.skip("set V5_LAB or V5_TABLE to run the full-vocabulary input gate")
    path = Path(explicit) if explicit else Path(checkout) / "teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz"
    with np.load(path, allow_pickle=False) as table:
        rows = torch.from_numpy(table["bytes"].copy())
        lengths = torch.from_numpy(table["lengths"].astype("int64"))
    torch.manual_seed(432)
    ids = torch.randint(len(rows), (2, 512))
    ids[0, 0] = len(rows) - 1
    codec = KASCodec.onehot8192()
    reference = KASInput(rows, lengths, 512, codec).to(dtype)
    fast = KASInput(rows, lengths, 512, codec, onehot_fastpath=True).to(dtype)
    fast.load_state_dict(reference.state_dict())
    assert fast._use_onehot_lookup()
    before, after = reference(ids), fast(ids)
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    upstream = torch.randn_like(before)
    before.backward(upstream)
    after.backward(upstream)
    torch.testing.assert_close(reference.projection.weight.grad, fast.projection.weight.grad, rtol=0, atol=0)
