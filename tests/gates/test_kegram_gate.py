"""KE-gram gate (CPU): memory, gate increment and every gradient against an independent float64 reading of the kegram.py
docstring; document reset; dtypes under model.to(bf16) and autocast; edge lengths. Production settings (TSAI, 3 Dec):
onehot8192 codec (G = I(256), Phi = I(32)), n = 3 (n = 2 also run), hash terms off. Width and depth are inputs:
V5_KEGRAM_WIDTH (default 64), V5_KEGRAM_LAYERS (default 8); V5_TABLE = a raw byte table .npz (keys bytes, lengths) replaces
the synthetic table. Team 4 review, kegram_gate."""
import math
import os

import numpy as np
import pytest
import torch

from v5.model.kegram import KEGram, KEGramTables
from v5.model.norms import RN_EPS

WIDTH = int(os.environ.get("V5_KEGRAM_WIDTH", "64"))
NLAYER = int(os.environ.get("V5_KEGRAM_LAYERS", "8"))
L, TOL = 32, 1e-4


def table(g, V=300):
    path = os.environ.get("V5_TABLE")
    if path:
        t = np.load(path, allow_pickle=False)
        return torch.from_numpy(t["bytes"].copy()), torch.from_numpy(t["lengths"].astype(np.int64))
    lengths = torch.randint(1, L + 1, (V,), generator=g)
    rows = torch.zeros(V, L, dtype=torch.uint8)
    for i in range(V):
        rows[i, : lengths[i]] = torch.randint(0, 256, (int(lengths[i]),), generator=g, dtype=torch.uint8)
    return rows, lengths


def build(n, g):
    rows, lengths = table(g)
    kg = KEGram(torch.eye(256, dtype=torch.float64), torch.eye(L, dtype=torch.float64), WIDTH, NLAYER, n, hash_slots=0)
    return kg, KEGramTables(rows, lengths, L=L), rows, lengths


def ref_params(kg):
    return {k: p.detach().double().clone().requires_grad_(True) for k, p in kg.named_parameters()}


def ref_memory(P, kg, rows, lengths, ids, doc_ids):
    """e_t = sum_o sum_{p < len(x_{t-o})} A_o[byte_p(x_{t-o}), p] / sqrt(len), A_o[b,p] = sum_{c,q} G_o[b,c] Phi_o[p,q] W[c,q];
    an offset whose token lies in another document is skipped. Advanced indexing, no embedding_bag."""
    G, Phi, W = P["G"], P["Phi"], P["W"].view(kg.C, kg.L, -1)
    B, T = ids.shape
    e = torch.zeros(B, T, W.shape[-1], dtype=torch.float64)
    t_idx, p_idx = torch.arange(T), torch.arange(rows.shape[1]).view(1, 1, -1)
    for o in range(kg.n):
        A = torch.einsum("bc,cpm->bpm", G[o], torch.einsum("pq,cqm->cpm", Phi[o], W))
        s_idx = (t_idx - o).clamp(min=0)
        ok = (t_idx - o >= 0).view(1, T).expand(B, T)
        if doc_ids is not None:
            ok = ok & (doc_ids[:, s_idx] == doc_ids)
        src = ids[:, s_idx]
        tok_rows, ln = rows[src].long(), lengths[src]
        valid = (p_idx < ln.unsqueeze(-1)) & ok.unsqueeze(-1)
        e = e + (A[tok_rows, p_idx.expand_as(tok_rows)] * valid.unsqueeze(-1).double()).sum(2) / ln.double().sqrt().unsqueeze(-1)
    return e


def ref_gate(P, kg, h, e):
    eps = float(torch.finfo(torch.float32).eps) if RN_EPS[0] is None else float(RN_EPS[0])

    def rn(x):
        return x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + eps)

    a = torch.sigmoid((rn(h) * rn(e @ P["Wk.weight"].t())).sum(-1, keepdim=True) / math.sqrt(h.shape[-1]))
    return kg.scale * P["s"] * a * rn(e)


def rel(a, b):
    a, b = a.detach().double(), b.detach().double()
    return float((a - b).abs().max() / (b.abs().max() + 1e-30))


@pytest.mark.parametrize("n", [2, 3])
def test_memory_gate_and_gradients_match_the_docstring(n):
    g = torch.Generator().manual_seed(0)
    kg, tables, rows, lengths = build(n, g)
    V, B, T = rows.shape[0], 2, 24
    ids = torch.randint(0, V, (B, T), generator=g)
    ids[0, -1] = V - 1
    doc_ids = torch.zeros(B, T, dtype=torch.long)
    doc_ids[:, T // 2 :] = 1
    h = torch.randn(B, T, WIDTH, generator=g).requires_grad_(True)
    r = torch.randn(B, T, WIDTH, generator=g)
    e = kg.memory(ids, tables, doc_ids)
    inc = kg.gate(h, e)
    assert e.shape == inc.shape == (B, T, WIDTH) and e.dtype == inc.dtype == torch.float32
    assert kg.cells().shape == (n * 256 * L, WIDTH) and not hasattr(kg, "U")
    ((h + inc) * r).sum().backward()
    P = ref_params(kg)
    hd = h.detach().double().requires_grad_(True)
    e_ref = ref_memory(P, kg, rows, lengths, ids, doc_ids)
    inc_ref = ref_gate(P, kg, hd, e_ref)
    ((hd + inc_ref) * r.double()).sum().backward()
    errs = {"memory": rel(e, e_ref), "gate": rel(inc, inc_ref), "hidden_grad": rel(h.grad, hd.grad)}
    errs.update({k: rel(p.grad, P[k].grad) for k, p in kg.named_parameters()})
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and (p.grad != 0).any() for p in kg.parameters())
    assert max(errs.values()) < TOL, errs


def test_document_reset_equals_separate_documents():
    g = torch.Generator().manual_seed(1)
    kg, tables, rows, _ = build(3, g)
    ids = torch.randint(0, rows.shape[0], (3, 20), generator=g)
    doc_ids = torch.zeros_like(ids)
    doc_ids[:, 10:] = 1
    with torch.no_grad():
        packed = kg.memory(ids, tables, doc_ids)
        separate = torch.cat([kg.memory(ids[:, :10], tables), kg.memory(ids[:, 10:], tables)], 1)
        assert torch.equal(packed, separate)
        assert not torch.equal(kg.memory(ids, tables), packed)          # without doc_ids the memory reads across the boundary


def test_dtypes_under_bf16_model_and_autocast():
    g = torch.Generator().manual_seed(2)
    kg, tables, rows, _ = build(3, g)
    ids = torch.randint(0, rows.shape[0], (2, 8), generator=g)
    h = torch.randn(2, 8, WIDTH, generator=g)
    e32 = kg.memory(ids, tables)
    kg.to(torch.bfloat16)
    tables.to(torch.bfloat16)
    assert tables.w.dtype == torch.float32 and kg.W.dtype == torch.bfloat16      # 1/sqrt(len) weights stay fp32 (M11)
    e = kg.memory(ids, tables)
    inc = kg.gate(h.bfloat16().requires_grad_(True), e)
    assert e.dtype == torch.float32 and kg.cells().dtype == torch.float32 and inc.dtype == torch.bfloat16
    inc.float().sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in kg.parameters())
    assert rel(e, e32) < 2e-2                                                    # bf16 parameters, fp32 arithmetic
    kg32, tables32, _, _ = build(3, torch.Generator().manual_seed(2))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ea = kg32.memory(ids, tables32)
        assert ea.dtype == torch.float32 and torch.equal(ea, kg32.memory(ids, tables32))
        assert kg32.gate(h, ea).dtype == torch.float32 and kg32.gate(h.bfloat16(), ea).dtype == torch.bfloat16


@pytest.mark.parametrize("shape", [(2, 1), (2, 2), (1, 9)])
def test_short_sequences_and_largest_id(shape):
    g = torch.Generator().manual_seed(3)
    kg, tables, rows, lengths = build(3, g)
    ids = torch.randint(0, rows.shape[0], shape, generator=g)
    ids[0, 0] = rows.shape[0] - 1
    with torch.no_grad():
        e = kg.memory(ids, tables)
    assert e.shape == (*shape, WIDTH) and torch.isfinite(e).all()
    assert rel(e, ref_memory(ref_params(kg), kg, rows, lengths, ids, None)) < TOL
