"""Team 4 review: constructor and dtype seams found by the KE-gram gate. Each test fails at f4af28c and passes with the fix."""
import pytest
import torch

from v5.model.embedding_head import KASCodec, KASInput
from v5.model.kegram import KEGram, KEGramTables


def test_g0_with_another_row_count_is_rejected():
    """At f4af28c KEGram(G0 [64, 256]) built, cells() reshaped [3, 64, 32, d] into [3*256*32, d/4] and memory() returned width d/4."""
    with pytest.raises(ValueError):
        KEGram(torch.randn(64, 256), torch.eye(32), 16, 8, 3)


def test_phi0_must_be_square():
    with pytest.raises(ValueError):
        KEGram(torch.eye(256), torch.randn(32, 16), 16, 8, 3)


def test_tables_and_kegram_must_share_L():
    """At f4af28c a KEGramTables(L=32) fed to a KEGram(L=16) failed deep inside embedding_bag with an index-range message."""
    rows = torch.randint(0, 256, (10, 8), dtype=torch.uint8)
    lengths = torch.randint(1, 9, (10,))
    kg = KEGram(torch.eye(256), torch.eye(16), 16, 8, 3)
    with pytest.raises(ValueError, match="L="):
        kg.memory(torch.randint(0, 10, (2, 5)), KEGramTables(rows, lengths, L=32))


def test_kas_input_fp16_weights_are_computed_in_fp32():
    """At f4af28c only bf16 weights were widened; fp16 weights ran the codec contraction and the bag in fp16."""
    rows = torch.randint(0, 256, (40, 32), dtype=torch.uint8)
    lengths = torch.randint(1, 33, (40,))
    inp = KASInput(rows, lengths, 16, KASCodec.onehot8192())
    ids = torch.randint(0, 40, (3, 7))
    ref = KASInput(rows, lengths, 16, KASCodec.onehot8192())
    inp.half()
    with torch.no_grad():
        ref.projection.weight.copy_(inp.projection.weight.float())      # same (fp16-rounded) weights, fp32 arithmetic
        out, want = inp(ids), ref(ids)
    assert out.dtype == torch.float16
    assert torch.equal(out, want.half()), float((out.float() - want).abs().max())
