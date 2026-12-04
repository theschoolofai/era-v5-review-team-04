"""Team 4 review (CPU): two guards in the KAS input and KE-gram, each with a test that fails at the release and passes with the fix.

1. Negative token ids. KASInput (`self.rows[flat]`) and KEGram.memory (`tables.cell[src]`) used Python-style indexing, so id -k
   silently embedded token V - k; nn.Embedding raises. With -100 now the masking value for targets (head_ce, 2 Dec), one shared
   padded tensor reaching the input would train on the wrong embedding without an error. Fix: index_select (same values, raises).
2. Byte table on checkpoint load. The checkpoint carries input.rows / input.lengths (as in the lab) but the head's table is
   rebuilt from the constructor. Loading a checkpoint into a KAS built from another table of the same shape reported "All keys
   matched" and left the input and the head reading different bytes. Fix: KAS checks the two tables once per load.

Run:  PYTHONPATH=. python -m pytest -q tests/gates/test_review_ids_tables.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from v5.model.embedding_head import KAS  # noqa: E402
from v5.model.kegram import KEGram, KEGramTables  # noqa: E402

V, WIDTH = 300, 64


def table(seed: int):
    rng = np.random.default_rng(seed)
    lens = rng.integers(1, 33, size=V)
    rows = np.zeros((V, 32), dtype=np.uint8)
    for i, n in enumerate(lens):
        rows[i, :n] = rng.integers(0, 256, size=n)
    return torch.from_numpy(rows), torch.from_numpy(lens)


def model(seed: int = 0) -> KAS:
    rows, lens = table(seed)
    torch.manual_seed(0)
    return KAS(rows, lens, WIDTH)


def kegram():
    rows, lens = table(0)
    torch.manual_seed(0)
    return KEGram(torch.eye(256, dtype=torch.float64), torch.eye(32, dtype=torch.float64), WIDTH, 4, 2), KEGramTables(rows, lens)


# ---- 1. negative ids --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [-1, -100, V])
def test_input_rejects_ids_outside_vocabulary(bad):
    with pytest.raises(IndexError):
        model().input(torch.tensor([[5, bad, 7]]))


@pytest.mark.parametrize("bad", [-1, -100, V])
def test_kegram_rejects_ids_outside_vocabulary(bad):
    kg, tables = kegram()
    with pytest.raises(IndexError):
        kg.memory(torch.tensor([[5, bad, 7]]), tables)


def test_valid_ids_unchanged():
    """The input still equals the dense reference codes @ projection^T, at the largest id, length one and an empty batch."""
    m = model()
    rows, lens = m.input.rows, m.input.lengths
    ids = torch.tensor([[0, V - 1, int(torch.argmin(lens)), int(torch.argmax(lens))]])
    codes = m.codec.codes(rows[ids.reshape(-1)], lens[ids.reshape(-1)]).float()
    ref = codes @ m.input.projection.weight.t()
    assert (m.input(ids).reshape(-1, WIDTH) - ref).abs().max() < 1e-6
    assert m.input(torch.zeros((2, 0), dtype=torch.long)).shape == (2, 0, WIDTH)
    kg, tables = kegram()
    assert kg.memory(ids, tables).shape == (1, 4, WIDTH)


# ---- 2. byte table on checkpoint load ----------------------------------------------------------------------------------

def test_load_rejects_a_checkpoint_from_another_table():
    saved = model(seed=0).state_dict()
    other = model(seed=1)                                   # same V and P, different bytes and lengths
    with pytest.raises(RuntimeError, match="byte table mismatch"):
        other.load_state_dict(saved)


def test_load_accepts_the_same_table():
    saved = model(seed=0).state_dict()
    target = model(seed=0)
    with torch.no_grad():
        for p in target.parameters():
            p.add_(1.0)
    result = target.load_state_dict(saved, strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    for k, v in saved.items():
        assert torch.equal(target.state_dict()[k], v)


def test_load_without_the_table_keeps_the_constructor_table():
    """A non-strict load that leaves out input.rows / input.lengths keeps the constructor table, so the check passes."""
    saved = {k: v for k, v in model(seed=0).state_dict().items() if k not in ("input.rows", "input.lengths")}
    target = model(seed=1)
    result = target.load_state_dict(saved, strict=False)
    assert set(result.missing_keys) == {"input.rows", "input.lengths"}


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
