"""Gates for v5/model/kas_fold.py and for the KAS head at the production codec (CPU).  [Team 4 review: new file]

Check ids (the script report prints each one):
  F1  fold in float64 == float64 reference from the definition (codec.positions; no gather, no fold), eval and training
      with the step mask, values and CE gradients, for the production codec onehot8192 (C 256) and a C 64 codec
  F2  fold in fp32 == KASHead.forward in fp32: logits and the CE gradients of every parameter and of h
  F3  step mask: the fold reads the head's mask, draws nothing, raises with no open step, has no mask in eval or at p = 0
  F4  edges: empty batch, length-1 and 32-byte tokens, the largest id, bf16 parameters
  R1  TSAI's head gates for KASHead (fp32) against the float64 reference, training, two micro-batches under one step:
      |loss - ref| <= 1e-4 and max|g - ref| / max|ref| <= 3e-2 for every tensor
  S1  softcap_logits: z for None / 0 / negative, cap * tanh(z / cap) otherwise, top-1 unchanged
  S2  the softcap seam: CE of the raw logits that head(h) returns vs the capped training loss, targets drawn from the
      capped distribution (measured; documents the finding)
  D1-D3  where a cast changes a result (review item 4): D1 hidden or parameters in bf16 (the head widens both to fp32),
      D2 the fold kept in fp32 or exported in bf16, D3 beta's gradient with the per-byte weight formed in float64 or fp32
  N1-N6  negative controls: each wrong fold fails F1 (N1 is the lab #1069 64-channel shape on the production codec)
  P0-P3  full p1536 table, when V5_KAS_TABLE points to raw_table_P32.npz (lab teams/04-ke2/results/tables/p1536-s0/):
      P1 fold fp32 == KASHead.forward on all 131,072 ids; P2 fold float64 == the definition on 2,048 ids;
      P3 TSAI's head gates for KASHead (fp32) against the float64 fold on the whole vocabulary; D1-D3 on the full table

The config is an input (environment variables, so nothing needs an edit once the 5 Dec briefing sets production values):
  V5_KAS_WIDTH (head width; default 48 on the synthetic table, 64 on p1536), V5_KAS_POSITIONS (rows of h in the P checks;
  16), V5_KAS_SOFTCAP (the trainer's cap for S2; 15), V5_KAS_TOK_DROPOUT (0.05). The codec is onehot8192, the production
  default; F1, F2, R1 and N6 also run a C 64 codec.

Run from the repository root:
    PYTHONPATH=. python -m pytest -q tests/gates/test_kas_fold.py
    PYTHONPATH=. python tests/gates/test_kas_fold.py [--json report.json]      (report, then KAS_FOLD_PASS)
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import platform
import subprocess
import sys

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from v5.model.embedding_head import KASCodec, KASHead, MAX_POS
from v5.model.kas_fold import BYTES, fold_kas_head, folded_logits, softcap_logits, step_mask

REPORT: dict = {}
TABLE_ENV = "V5_KAS_TABLE"
TRACE_ID = 115755                       # p1536: the first token of the lab's running example sentence
F64 = torch.float64


def _env(name: str, cast, default):
    value = os.environ.get(name, "")
    return default if value == "" else cast(value)


# The config is an input: set these to the production values once the 5 Dec briefing fixes them (defaults in brackets).
CONFIG = {
    "width": _env("V5_KAS_WIDTH", int, None),             # d_model of the head [48 on the synthetic table, 64 on p1536]
    "positions": _env("V5_KAS_POSITIONS", int, 16),       # rows of h in the full-table checks [16]
    "softcap": _env("V5_KAS_SOFTCAP", float, 15.0),       # the trainer's cap, used by S2 [15.0, head_ce's default]
    "tok_dropout": _env("V5_KAS_TOK_DROPOUT", float, 0.05),  # tok_u row dropout [0.05, KASHead's default]
}
WIDTH = CONFIG["width"] or 48
P_WIDTH = CONFIG["width"] or 64


# ---------------------------------------------------------------- helpers
def synthetic_table(V: int = 300, seed: int = 0):
    """Random byte table with the edge rows pinned: id 0 is one byte (0x00), id 1 is 32 bytes of 0xff, the last id is 32 bytes."""
    rng = np.random.default_rng(seed)
    L = rng.integers(1, MAX_POS + 1, size=V)
    L[0], L[1], L[V - 1] = 1, MAX_POS, MAX_POS
    rows = np.zeros((V, MAX_POS), dtype=np.uint8)
    for i, n in enumerate(L):
        rows[i, :n] = rng.integers(0, 256, size=n)
    rows[0, 0], rows[1, :] = 0, 255
    return torch.from_numpy(rows), torch.from_numpy(L.astype(np.int64))


def c64_codec(seed: int = 1) -> KASCodec:
    """A codec with the lab2048 shapes (G [256, 64], Phi [32, 32]) and a non-identity Phi."""
    g = torch.Generator().manual_seed(seed)
    G = torch.linalg.qr(torch.randn(BYTES, 64, generator=g, dtype=F64))[0]
    Phi = torch.linalg.qr(torch.randn(MAX_POS, MAX_POS, generator=g, dtype=F64))[0]
    return KASCodec(G, Phi)


CODECS = {"onehot8192": KASCodec.onehot8192, "c64": c64_codec}


def make_head(rows, lens, codec, width: int = WIDTH, seed: int = 0, dropout: float = CONFIG["tok_dropout"]) -> KASHead:
    """KASHead with every parameter moved off its init value, so each term of the logits is exercised."""
    torch.manual_seed(seed)
    head = KASHead(rows, lens, width, codec, tok_dropout=dropout)
    with torch.no_grad():
        head.beta.copy_(1 + 0.3 * torch.randn_like(head.beta))
        head.unigram.copy_(torch.randn_like(head.unigram))
        head.tok_u.mul_(50.0)
    return head


def params64(head) -> dict:
    return {n: p.detach().to(F64).clone().requires_grad_(True) for n, p in head.named_parameters()}


def reference_logits(P: dict, codec, rows, lens, h, mask=None, ids=None):
    """float64 logits from the definition: dense codes in the position basis (codec.positions), the head does not rotate by Phi."""
    ids = torch.arange(len(rows)) if ids is None else ids
    pos = codec.positions(rows[ids], lens[ids]).reshape(len(ids), -1)
    u = P["tok_u"][ids] if mask is None else P["tok_u"][ids] * mask[ids].to(F64)
    return ((h @ P["W_out"]) @ pos.t()) * P["beta"][lens[ids]] + P["unigram"][ids] + (h @ P["tok_c"].t()) @ u.t()


def rel(a, b) -> float:
    """max|a - b| / max|b| (the referee's measure)."""
    a, b = a.detach().to(F64), b.detach().to(F64)
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-300))


def grads_of(loss, tensors: dict) -> dict:
    names = list(tensors)
    gs = torch.autograd.grad(loss, [tensors[n] for n in names])
    return dict(zip(names, gs))


def head_tensors(head, h):
    return {**dict(head.named_parameters()), "h": h}


def hidden(n, width=WIDTH, seed=3, dtype=torch.float32):
    return torch.randn(n, width, generator=torch.Generator().manual_seed(seed), dtype=F64).to(dtype)


def targets(n, V, seed=4):
    return torch.randint(0, V, (n,), generator=torch.Generator().manual_seed(seed))


# ---------------------------------------------------------------- F1 fold == definition (float64)
@pytest.mark.parametrize("codec_name", list(CODECS))
def test_F1_fold_float64_equals_definition(codec_name):
    rows, lens = synthetic_table()
    codec = CODECS[codec_name]()
    head = make_head(rows, lens, codec).to(F64)
    h, y = hidden(13, dtype=F64).requires_grad_(True), targets(13, len(rows))
    out = {}
    for mode in ("eval", "train"):
        head.train(mode == "train")
        with head.step(torch.Generator().manual_seed(7)):
            mask = step_mask(head)
            W, b = fold_kas_head(head, F64)
            z = folded_logits(h, W, b)
            P = params64(head)
            hr = h.detach().clone().requires_grad_(True)
            zr = reference_logits(P, codec, rows, lens, hr, mask)
            g = grads_of(F.cross_entropy(z, y), head_tensors(head, h))
            gr = grads_of(F.cross_entropy(zr, y), {**P, "h": hr})
        out[mode] = {"logits_rel": rel(z, zr), "grad_rel_max": max(rel(g[n], gr[n]) for n in g),
                     "dropped_rows": None if mask is None else int((mask == 0).sum())}
        assert out[mode]["logits_rel"] <= 1e-12 and out[mode]["grad_rel_max"] <= 1e-10, out
    if CONFIG["tok_dropout"] > 0:
        assert out["train"]["dropped_rows"] > 0                  # the mask really drops rows in this test
    REPORT[f"F1_{codec_name}"] = out


# ---------------------------------------------------------------- F2 fold fp32 == KASHead.forward fp32
@pytest.mark.parametrize("codec_name", list(CODECS))
def test_F2_fold_fp32_equals_head(codec_name):
    rows, lens = synthetic_table()
    head = make_head(rows, lens, CODECS[codec_name]())
    y = targets(11, len(rows))
    out = {}
    for mode in ("eval", "train"):
        head.train(mode == "train")
        with head.step(torch.Generator().manual_seed(8)):
            h1, h2 = hidden(11).requires_grad_(True), hidden(11).requires_grad_(True)
            z_head = head(h1)
            z_fold = folded_logits(h2, *fold_kas_head(head))
            g1 = grads_of(F.cross_entropy(z_head, y), head_tensors(head, h1))
            g2 = grads_of(F.cross_entropy(z_fold, y), head_tensors(head, h2))
        out[mode] = {"logits_rel": rel(z_fold, z_head), "grad_rel": {n: rel(g2[n], g1[n]) for n in g1}}
        assert out[mode]["logits_rel"] <= 1e-5 and max(out[mode]["grad_rel"].values()) <= 1e-4, out
        assert all(float(g.abs().sum()) > 0 for g in g2.values())       # every parameter gets a gradient through the fold
    REPORT[f"F2_{codec_name}"] = out


# ---------------------------------------------------------------- F3 the step mask
def test_F3_fold_uses_the_step_mask_and_draws_nothing():
    rows, lens = synthetic_table()
    head = make_head(rows, lens, KASCodec.onehot8192(), dropout=0.05).train()     # a mechanism test: dropout on
    with pytest.raises(RuntimeError, match="open head step"):
        fold_kas_head(head)                                             # training, dropout on, no step: raises like head(h)
    with head.step(torch.Generator().manual_seed(9)):
        state = torch.get_rng_state()
        W1, _ = fold_kas_head(head)
        W2, _ = fold_kas_head(head)
        same_rng = torch.equal(state, torch.get_rng_state())
        mask = head._row_mask.clone()
    assert torch.equal(W1, W2) and same_rng                            # one mask per step, reused, no new draw
    head.eval()
    head.begin_step(torch.Generator().manual_seed(9))
    assert step_mask(head) is None                                     # eval: no mask
    head.end_step()
    head.train()
    head.tok_dropout = 0.0
    W0, _ = fold_kas_head(head)                                        # p = 0: no step needed
    REPORT["F3"] = {"raises_without_step": True, "same_weight_twice_in_one_step": True, "global_rng_untouched": same_rng,
                    "mask_values": sorted({round(float(v), 6) for v in mask.unique()}), "eval_mask": None,
                    "p0_needs_no_step": bool(W0.shape == W1.shape)}


# ---------------------------------------------------------------- F4 edges
def test_F4_edges():
    rows, lens = synthetic_table()
    V = len(rows)
    assert int(lens[0]) == 1 and int(lens[1]) == MAX_POS and int(lens[V - 1]) == MAX_POS
    head = make_head(rows, lens, KASCodec.onehot8192()).eval()
    W, b = fold_kas_head(head)
    empty = folded_logits(torch.empty(0, WIDTH), W, b)
    assert empty.shape == (0, V) and head(torch.empty(0, WIDTH)).shape == (0, V)
    h = hidden(9)
    per_id = {int(i): rel(folded_logits(h, W, b)[:, i], head(h)[:, i]) for i in (0, 1, V - 1)}
    assert max(per_id.values()) <= 1e-5
    head16 = make_head(rows, lens, KASCodec.onehot8192()).to(torch.bfloat16).eval()
    W16, b16 = fold_kas_head(head16)
    bf16_rel = rel(folded_logits(h, W16, b16), head16(h))
    assert W16.dtype == torch.float32 and head16.scales.dtype == F64 and bf16_rel <= 1e-5
    REPORT["F4"] = {"empty_batch_shape": list(empty.shape), "rel_by_id(len1,len32,largest)": per_id,
                    "bf16_params_fold_vs_head_rel": bf16_rel, "fold_dtype_with_bf16_params": str(W16.dtype)}


# ---------------------------------------------------------------- R1 TSAI's head gates for KASHead
@pytest.mark.parametrize("codec_name", list(CODECS))
def test_R1_head_gates_against_float64_reference(codec_name):
    rows, lens = synthetic_table()
    codec = CODECS[codec_name]()
    head = make_head(rows, lens, codec).train()
    P = params64(head)
    hs = [hidden(10, seed=s) for s in (21, 22)]
    ys = [targets(10, len(rows), seed=s) for s in (31, 32)]
    with head.step(torch.Generator().manual_seed(10)):                 # two micro-batches share the step's mask
        mask = head._row_mask.clone()
        h32 = [x.clone().requires_grad_(True) for x in hs]
        loss = sum(F.cross_entropy(head(x), y) for x, y in zip(h32, ys)) / 2
        g = grads_of(loss, {**dict(head.named_parameters()), "h0": h32[0], "h1": h32[1]})
    h64 = [x.to(F64).requires_grad_(True) for x in hs]
    ref = sum(F.cross_entropy(reference_logits(P, codec, rows, lens, x, mask), y) for x, y in zip(h64, ys)) / 2
    gr = grads_of(ref, {**P, "h0": h64[0], "h1": h64[1]})
    out = {"loss_abs": float(abs(loss.detach().to(F64) - ref.detach())), "grad_rel": {n: rel(g[n], gr[n]) for n in g}}
    assert out["loss_abs"] <= 1e-4 and max(out["grad_rel"].values()) <= 3e-2, out
    REPORT[f"R1_{codec_name}"] = out


# ---------------------------------------------------------------- S1 / S2 softcap
def test_S1_softcap_logits():
    z = torch.linspace(-60, 60, 241).reshape(1, -1)
    assert softcap_logits(z, None) is z and softcap_logits(z, 0) is z and softcap_logits(z, -1.0) is z
    zc = softcap_logits(z, 15.0)
    assert torch.equal(zc, 15.0 * torch.tanh(z / 15.0)) and float(zc.abs().max()) < 15.0
    assert torch.equal(zc.argmax(-1), z.argmax(-1))
    REPORT["S1"] = {"identity_for": ["None", "0", "-1"], "cap15_max_abs": float(zc.abs().max()), "top1_same": True}


def softcap_seam(head, V, max_logits=(None, 10.0, 15.0, 20.0, 30.0), cap=CONFIG["softcap"], n=256):
    """Logits head(h), rescaled so that max|z| is 10, 15, 20, 30 (None = as drawn), stand for a head after training.
    Training calibrates the capped logits, so targets are drawn from softmax(cap(z)); compare the loss the trainer
    optimises with the loss of the raw logits that head(h) returns."""
    rows = []
    z0 = head.eval()(hidden(n, width=head.in_features, seed=5)).detach().to(F64)
    for m in max_logits:
        s = 1.0 if m is None else m / float(z0.abs().max())
        z = s * z0
        zc = softcap_logits(z, cap)
        y = torch.multinomial(zc.softmax(-1), 1, generator=torch.Generator().manual_seed(6)).squeeze(-1)
        ce_cap, ce_raw = float(F.cross_entropy(zc, y)), float(F.cross_entropy(z, y))
        kl = float((zc.softmax(-1) * (zc.log_softmax(-1) - z.log_softmax(-1))).sum(-1).mean())
        rows.append({"max_abs_logit": round(float(z.abs().max()), 3), "ce_capped": round(ce_cap, 5),
                     "ce_raw": round(ce_raw, 5), "ce_diff_nats": round(ce_raw - ce_cap, 5),
                     "kl_capped_to_raw": round(kl, 5), "top1_same": bool(torch.equal(z.argmax(-1), zc.argmax(-1)))})
    return rows


def test_S2_head_logits_are_not_the_capped_training_loss():
    rows, lens = synthetic_table()
    out = softcap_seam(make_head(rows, lens, KASCodec.onehot8192()), len(rows))
    assert abs(out[0]["ce_diff_nats"]) < 1e-2                         # logits as drawn (max |z| about 6): the cap barely matters
    assert out[-1]["ce_diff_nats"] > 0.05                              # max |z| 30: raw head(h) is not the training loss
    assert all(r["top1_same"] for r in out)                            # greedy decoding is unaffected
    REPORT["S2_synthetic_V300"] = out


# ---------------------------------------------------------------- D1-D3 where a cast changes a result (review item 4)
def dtype_casts(head, h) -> dict:
    """Eval logits after one cast, against the fp32 head on fp32 inputs: max|dz| / max|z| and how often the top-1 token stays."""
    head = head.eval()
    with torch.no_grad():
        z = head(h)
        W, b = fold_kas_head(head)
        head16 = copy.deepcopy(head).to(torch.bfloat16)
        cases = {
            "D1_hidden_bf16": head(h.bfloat16()),                            # the trunk hands the head bf16; the head widens it
            "D1_parameters_bf16": head16(h),                                 # model.to(bf16): W_out, beta, unigram, tok_u, tok_c rounded
            "D2_fold_fp32": folded_logits(h, W, b),                          # the fold kept in fp32 (export)
            "D2_fold_bf16": folded_logits(h.bfloat16(), W.bfloat16(), b.bfloat16()),   # the fold exported in bf16
        }
        top = z.argmax(-1)
        return {k: {"logits_rel": rel(v.float(), z), "top1_same": round(float((v.float().argmax(-1) == top).double().mean()), 4)}
                for k, v in cases.items()}


def dtype_gate(casts: dict) -> bool:
    """fp32 fold: rounding only. Each bf16 cast changes the logits (> 1e-4) but stays within 2e-2 of the row maximum."""
    bf16 = [v["logits_rel"] for k, v in casts.items() if k != "D2_fold_fp32"]
    return casts["D2_fold_fp32"]["logits_rel"] <= 1e-5 and all(1e-4 < x <= 2e-2 for x in bf16)


def fold_fp32_per_byte(head):
    """kas_fold.fold_kas_head with the per-byte weight beta[L] / sqrt(L) formed in fp32 instead of float64 (D3 only)."""
    d, C, L = head.in_features, head.codec.C, MAX_POS
    Q = torch.einsum("dcp,bc->pbd", head.W_out.reshape(d, C, L), head.codec.G.float()).reshape(L * BYTES, d)
    per_byte = head.scales.float() * head.beta[head.lengths.repeat_interleave(head.lengths)]
    bw = F.embedding_bag(head.indices, Q, head.offsets, mode="sum", per_sample_weights=per_byte, include_last_offset=True)
    u, mask = head.tok_u, step_mask(head)
    return torch.addmm(bw, u if mask is None else u * mask, head.tok_c), head.unigram


def test_D_casts_that_change_the_logits():
    rows, lens = synthetic_table()
    out = dtype_casts(make_head(rows, lens, KASCodec.onehot8192()), hidden(256, seed=44))
    assert dtype_gate(out), out
    REPORT["D1_D2_synthetic_V300"] = out


# ---------------------------------------------------------------- N1-N6 negative controls
def wrong_fold(head, variant: str):
    """The fold in float64 with one deliberate mistake."""
    d, C, L = head.in_features, head.codec.C, MAX_POS
    W, G = head.W_out.to(F64), head.codec.G.to(F64)
    if variant == "N1_c64_fixed":
        Wr = W.reshape(d, 64, L)                                       # lab #1069: CODE_CHANNELS = 64
    elif variant == "N2_channels_positions_swapped":
        Wr = W.reshape(d, L, C).transpose(1, 2)
    elif variant == "N6_phi_rotated":
        Wr = torch.einsum("dcq,pq->dcp", W.reshape(d, C, L), head.codec.Phi.to(F64))   # the head does not rotate by Phi
    else:
        Wr = W.reshape(d, C, L)
    Q = torch.einsum("dcp,bc->pbd", Wr, G).reshape(L * BYTES, d)
    beta = head.beta.to(F64)[head.lengths.repeat_interleave(head.lengths)]
    per = {"N3_beta_missing": head.scales.to(F64), "N4_sqrt_len_missing": beta}.get(variant, head.scales.to(F64) * beta)
    bw = F.embedding_bag(head.indices, Q, head.offsets, mode="sum", per_sample_weights=per, include_last_offset=True)
    u, mask = head.tok_u.to(F64), step_mask(head)
    if mask is not None and variant != "N5_mask_ignored":
        u = u * mask.to(F64)
    return torch.addmm(bw, u, head.tok_c.to(F64)), head.unigram.to(F64)


@pytest.mark.parametrize("variant,codec_name", [("N1_c64_fixed", "onehot8192"), ("N2_channels_positions_swapped", "onehot8192"),
                                                ("N3_beta_missing", "onehot8192"), ("N4_sqrt_len_missing", "onehot8192"),
                                                ("N5_mask_ignored", "onehot8192"), ("N6_phi_rotated", "c64")])
def test_N_wrong_folds_fail(variant, codec_name):
    rows, lens = synthetic_table()
    codec = CODECS[codec_name]()
    head = make_head(rows, lens, codec, dropout=0.05).to(F64).train()               # dropout on, so N5 can fail
    h = hidden(13, dtype=F64)
    with head.step(torch.Generator().manual_seed(7)):
        if variant == "N1_c64_fixed":
            with pytest.raises(RuntimeError, match="invalid for input of size"):
                wrong_fold(head, variant)
            REPORT[variant] = {"result": "RuntimeError (shape [d, 64, 32] on a [d, 8192] W_out)"}
            return
        err = rel(folded_logits(h, *wrong_fold(head, variant)), reference_logits(params64(head), codec, rows, lens, h, step_mask(head)))
    assert err > 1e-3, (variant, err)
    REPORT[variant] = {"logits_rel": err}


# ---------------------------------------------------------------- P0-P3 full p1536 table (optional)
def p1536():
    path = os.environ.get(TABLE_ENV)
    if not path:
        pytest.skip(f"set {TABLE_ENV} to the lab's teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz")
    data = open(path, "rb").read()
    t = np.load(path)
    rows, lens = torch.from_numpy(t["bytes"].copy()), torch.from_numpy(t["lengths"].astype(np.int64))
    REPORT["P0"] = {"file": os.path.basename(path), "sha256": hashlib.sha256(data).hexdigest(), "V": len(rows),
                    "sum_L": int(lens.sum()), "mean_L": round(float(lens.double().mean()), 4), "max_L": int(lens.max())}
    return rows, lens


def test_P_full_p1536_table():
    rows, lens = p1536()
    V, d, n = len(rows), P_WIDTH, CONFIG["positions"]
    codec = KASCodec.onehot8192()
    head = make_head(rows, lens, codec, width=d)
    y = targets(n, V, seed=41)
    out = {"width": d, "positions": n}
    for mode in ("eval", "train"):                                     # P1: all 131,072 ids, fold fp32 vs KASHead.forward fp32
        head.train(mode == "train")
        with head.step(torch.Generator().manual_seed(11)), torch.no_grad():
            h = hidden(n, width=d, seed=40)
            out[f"P1_{mode}_logits_rel"] = rel(folded_logits(h, *fold_kas_head(head)), head(h))
    assert max(out["P1_eval_logits_rel"], out["P1_train_logits_rel"]) <= 1e-5, out
    ids = torch.cat([torch.tensor([V - 1, int(lens.argmin()), int(lens.argmax())]),
                     torch.randperm(V, generator=torch.Generator().manual_seed(12))[:2045]])
    head64 = make_head(rows, lens, codec, width=d).to(F64).train()     # P2: float64 fold vs the definition on 2,048 ids
    with head64.step(torch.Generator().manual_seed(11)), torch.no_grad():
        h = hidden(n, width=d, seed=40, dtype=F64)
        W, b = fold_kas_head(head64, F64)
        zr = reference_logits(params64(head64), codec, rows, lens, h, step_mask(head64), ids=ids)
        out["P2_fold64_vs_definition_rel"] = rel(folded_logits(h, W, b)[:, ids], zr)
        v = TRACE_ID                                                   # trace one token through the formula, by hand
        L, bs = int(lens[v]), [int(x) for x in rows[v, :int(lens[v])]]
        cols = [b_ * MAX_POS + p for p, b_ in enumerate(bs)]           # onehot8192: Q[p, b] = W_out[:, b * 32 + p]
        u_v = head64.tok_u[v] * head64._row_mask[v]
        by_hand = (head64.beta[L] / L ** 0.5 * (h[0] @ head64.W_out[:, cols]).sum() + head64.unigram[v] + (h[0] @ head64.tok_c.t()) @ u_v)
        out["trace"] = {"id": v, "text": bytes(bs).decode("utf-8", "replace"), "L": L, "bytes_hex": bytes(bs).hex(),
                        "W_out_columns": cols, "kept": bool(head64._row_mask[v] > 0), "logit_by_hand": float(by_hand.detach()),
                        "logit_fold64": float(folded_logits(h, W, b)[0, v].detach()),
                        "logit_definition": float(reference_logits(params64(head64), codec, rows, lens, h, step_mask(head64),
                                                                   ids=torch.tensor([v]))[0, 0].detach())}
        t = out["trace"]
        t["by_hand_vs_fold64"] = abs(t["logit_by_hand"] - t["logit_fold64"])
        t["by_hand_vs_definition"] = abs(t["logit_by_hand"] - t["logit_definition"])
    assert out["P2_fold64_vs_definition_rel"] <= 1e-12 and max(t["by_hand_vs_fold64"], t["by_hand_vs_definition"]) <= 1e-12, out
    del head64, W, b, zr
    head.train()                                                       # P3: TSAI's gates, KASHead fp32 vs the float64 fold
    P = params64(head)
    with head.step(torch.Generator().manual_seed(13)):
        mask = head._row_mask.clone()
        h32 = hidden(n, width=d, seed=42).requires_grad_(True)
        loss = F.cross_entropy(head(h32), y)
        g = grads_of(loss, head_tensors(head, h32))
    ref64 = make_head(rows, lens, codec, width=d).to(F64).train()
    with torch.no_grad():
        for n, p in ref64.named_parameters():
            p.copy_(P[n])
    ref64._row_mask = mask.to(F64)
    h64 = h32.detach().to(F64).requires_grad_(True)
    ref = F.cross_entropy(folded_logits(h64, *fold_kas_head(ref64, F64)), y)
    gr = grads_of(ref, head_tensors(ref64, h64))
    out["P3_loss_abs"] = float(abs(loss.detach().to(F64) - ref.detach()))
    out["P3_grad_rel"] = {n: rel(g[n], gr[n]) for n in g}
    out["P3_dropped_rows"] = int((mask == 0).sum())
    assert out["P3_loss_abs"] <= 1e-4 and max(out["P3_grad_rel"].values()) <= 3e-2, out
    for name, fold in (("float64_formed", fold_kas_head), ("fp32_formed", fold_fp32_per_byte)):   # D3: beta's gradient
        with head.step(torch.Generator().manual_seed(13)):
            assert torch.equal(head._row_mask, mask)
            hh = h32.detach().clone().requires_grad_(True)
            gb = grads_of(F.cross_entropy(folded_logits(hh, *fold(head)), y), {"beta": head.beta})["beta"]
        out[f"D3_beta_grad_rel_{name}"] = rel(gb, gr["beta"])
    del ref64, gr, g
    out["D1_D2_p1536"] = dtype_casts(make_head(rows, lens, codec, width=d), hidden(256, width=d, seed=43))
    assert dtype_gate(out["D1_D2_p1536"]), out["D1_D2_p1536"]
    out["S2_p1536"] = softcap_seam(make_head(rows, lens, codec, width=d), V, n=64)
    REPORT["P1_P3"] = out


# ---------------------------------------------------------------- script mode: one report
def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True,
                              cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def main(argv) -> int:
    torch.set_num_threads(4)
    checks = [(f"F1_{c}", test_F1_fold_float64_equals_definition, (c,)) for c in CODECS]
    checks += [(f"F2_{c}", test_F2_fold_fp32_equals_head, (c,)) for c in CODECS]
    checks += [("F3", test_F3_fold_uses_the_step_mask_and_draws_nothing, ()), ("F4", test_F4_edges, ())]
    checks += [(f"R1_{c}", test_R1_head_gates_against_float64_reference, (c,)) for c in CODECS]
    checks += [("S1", test_S1_softcap_logits, ()), ("S2", test_S2_head_logits_are_not_the_capped_training_loss, ())]
    checks += [("D1_D2", test_D_casts_that_change_the_logits, ())]
    checks += [(v, test_N_wrong_folds_fail, (v, c)) for v, c in [("N1_c64_fixed", "onehot8192"), ("N2_channels_positions_swapped", "onehot8192"),
                                                                  ("N3_beta_missing", "onehot8192"), ("N4_sqrt_len_missing", "onehot8192"),
                                                                  ("N5_mask_ignored", "onehot8192"), ("N6_phi_rotated", "c64")]]
    if os.environ.get(TABLE_ENV):
        checks.append(("P1_P3", test_P_full_p1536_table, ()))
    status = {}
    for name, fn, args in checks:
        try:
            fn(*args)
            status[name] = "PASS"
        except AssertionError as e:
            status[name] = f"FAIL {str(e)[:300]}"
    report = {"base_commit": _commit(), "torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version(),
              "device": "cpu", "threads": torch.get_num_threads(), "config": CONFIG, "status": status, "values": REPORT,
              "overall": "PASS" if all(s == "PASS" for s in status.values()) else "FAIL"}
    text = json.dumps(report, indent=1)
    print(text)
    if "--json" in argv:
        with open(argv[argv.index("--json") + 1], "w", encoding="utf-8", newline="\n") as f:
            f.write(text + "\n")
    print("KAS_FOLD_PASS" if report["overall"] == "PASS" else "KAS_FOLD_FAIL")
    return 0 if report["overall"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
