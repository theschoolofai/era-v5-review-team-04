"""Regression gates for segment boundaries, dtypes and CE dispatch."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from v5.model.embedding_head import KAS, KASCodec, init_unigram_from_counts
from v5.model.head_ce import fused_kas_ce_multi
from v5.model.kegram import KEGram, KEGramTables


def small_table():
    return torch.tensor([[0], [1], [2], [3], [4]], dtype=torch.uint8), torch.ones(5, dtype=torch.long)


def test_hash_history_matches_each_document_in_isolation():
    torch.manual_seed(72)
    rows, lengths = small_table()
    gram = KEGram(torch.eye(256)[:, :3], torch.eye(1), 4, 3, 3, hash_slots=31).eval()
    tables = KEGramTables(rows, lengths, L=1)
    ids = torch.tensor([[1, 2, 4, 3, 2, 4, 0, 1]])
    doc_ids = torch.tensor([[0, 0, 1, 0, 0, 0, 2, 2]])
    packed = gram.memory(ids, tables, doc_ids)
    independent = torch.cat([
        gram.memory(ids[:, lo:hi], tables)
        for lo, hi in ((0, 2), (2, 3), (3, 6), (6, 8))
    ], dim=1)
    torch.testing.assert_close(packed, independent, atol=1e-6, rtol=1e-6)
    packed.sum().backward()
    assert gram.U.weight.grad.abs().sum() > 0


def test_gram_empty_and_largest_id():
    rows, lengths = small_table()
    gram = KEGram(torch.eye(256)[:, :3], torch.eye(1), 4, 3, 3, hash_slots=31)
    tables = KEGramTables(rows, lengths, L=1)
    ids = torch.empty((2, 0), dtype=torch.long)
    assert gram.memory(ids, tables, ids).shape == (2, 0, 4)
    assert gram.memory(torch.tensor([[4]]), tables).shape == (1, 1, 4)
    with pytest.raises(ValueError, match="token lengths"):
        KEGramTables(rows, torch.tensor([0, 1, 1, 1, 1]), L=1)


def test_dropout_mask_and_fixed_tables_survive_bf16_cast():
    rows, lengths = small_table()
    model = KAS(rows, lengths, 2, KASCodec(torch.eye(256)[:, :2], torch.eye(32)), tok_dropout=0.3)
    model.head.begin_step(torch.Generator().manual_seed(10))
    expected = model.head._row_mask.clone()
    model.to(torch.bfloat16)
    actual = model.head._row_mask
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    model.head.end_step()
    model.head.begin_step(torch.Generator().manual_seed(10))
    torch.testing.assert_close(model.head._row_mask, expected, atol=0, rtol=0)
    assert not any(key.endswith("_row_mask") for key in model.state_dict())
    assert model.codec.G.dtype == model.codec.Phi.dtype == model.head.scales.dtype == torch.float64
    ids = torch.tensor([[len(rows) - 1]])
    assert model.input(ids).dtype == torch.bfloat16
    with torch.autocast("cpu", dtype=torch.bfloat16), torch.no_grad():
        assert model.head(torch.ones(1, 2)).dtype == torch.float32
    model.head.end_step()
    assert model.input(ids[:, :0]).shape == (1, 0, 2)
    model.eval()
    assert model.head(torch.empty(0, 2)).shape == (0, len(rows))
    with pytest.raises(ValueError, match="finite"):
        init_unigram_from_counts(model.head, [0, 1, 2, 3, float("nan")])


def test_gram_cells_stay_fp32_under_autocast():
    rows, lengths = small_table()
    gram = KEGram(torch.eye(256)[:, :3], torch.eye(1), 4, 3, 2).to(torch.bfloat16)
    tables = KEGramTables(rows, lengths, L=1).to(torch.bfloat16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert gram.cells().dtype == torch.float32
        assert gram.memory(torch.tensor([[4]]), tables).dtype == torch.float32
    assert tables.w.dtype == torch.float32


def test_ce_wrapper_validates_and_dispatches_one_shot_iterables(monkeypatch):
    # This release omits the kernel package. The fake captures only wrapper arguments.
    head = SimpleNamespace(training=True, tok_dropout=0.1, _row_mask=None, out_features=5)
    hidden = torch.zeros(2, 3)
    labels = torch.tensor([4, -100])
    with pytest.raises(ValueError, match="at least one"):
        fused_kas_ce_multi(head, iter(()))
    with pytest.raises(ValueError, match="targets must"):
        fused_kas_ce_multi(head, [(hidden, torch.tensor([5, -100]), 1.0)], check_targets=True)
    with pytest.raises(RuntimeError, match="open head step"):
        fused_kas_ce_multi(head, [(hidden, labels, 1.0)], check_targets=True)

    package = ModuleType("v5.kernels.kas_head")
    captured = {}

    def dispatch(head, pairs, cfg, keep):
        captured.update(pairs=pairs, cfg=cfg, keep=keep)
        return hidden.sum()

    package.stream = SimpleNamespace(Config=SimpleNamespace, kas_head_ce_multi=dispatch)
    monkeypatch.setitem(sys.modules, "v5.kernels", ModuleType("v5.kernels"))
    monkeypatch.setitem(sys.modules, "v5.kernels.kas_head", package)
    head._row_mask = torch.tensor([[0.0], [1.1], [0.0], [1.1], [1.1]])
    with torch.no_grad():
        fused_kas_ce_multi(head, iter([(hidden, labels, 1.0)]), softcap=0, check_targets=True)
    assert len(captured["pairs"]) == 1 and captured["pairs"][0][1] is labels
    assert captured["cfg"].softcap is None
    assert captured["cfg"].compute_dtype == torch.float32
    assert captured["cfg"].ignore_index == -100
    assert captured["keep"].flatten().tolist() == [False, True, False, True, True]
