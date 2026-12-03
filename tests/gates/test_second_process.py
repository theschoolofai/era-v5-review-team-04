"""Second-process gate (CPU): the KAS input, head and KE-gram give bit-identical results in a fresh process, and the
step dropout mask depends only on the generator the trainer passes to begin_step(), not on each rank's global RNG.

Why: the README asks for "a second process" edge case. Data-parallel ranks and a resumed run are separate processes; the
head contract is ONE dropout mask per optimizer step, so every rank must draw the same mask, and a restart must redraw it.

Each case runs this file as a child process (`--child ...`) and compares a sha256 over the child's output tensors.
Only the public API is used (begin_step / step / forward / KEGram.memory), so the test does not depend on how the mask is stored.

Run:  PYTHONPATH=. python -m pytest -q tests/gates/test_second_process.py
  or: PYTHONPATH=. python tests/gates/test_second_process.py      (prints SECOND_PROCESS_PASS / SECOND_PROCESS_FAIL)
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from v5.model.embedding_head import KASCodec, KASHead, KASInput, onehot_codec  # noqa: E402
from v5.model.kegram import KEGram, KEGramTables  # noqa: E402

V, W, N_LAYER = 300, 64, 4


def _table():
    rng = np.random.default_rng(0)
    lens = rng.integers(1, 33, size=V)
    rows = np.zeros((V, 32), dtype=np.uint8)
    for i, n in enumerate(lens):
        rows[i, :n] = rng.integers(0, 256, size=n)
    return torch.from_numpy(rows), torch.from_numpy(lens)


def _digest(tensors) -> str:
    h = hashlib.sha256()
    for t in tensors:
        t = t.detach().contiguous().cpu()
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def run(mask_seed: int | None, rank_seed: int) -> dict:
    """One 'rank': build the modules from seed 0, then reseed the global RNG per rank (as a trainer does for data order),
    then draw the step mask from an explicit generator (mask_seed) or from the global RNG (mask_seed None)."""
    torch.set_num_threads(1)
    torch.manual_seed(0)
    rows, lens = _table()
    codec = KASCodec.onehot8192()
    inp, head = KASInput(rows, lens, W, codec), KASHead(rows, lens, W, codec)
    G0, Phi0 = onehot_codec(torch.float32)
    kg, tables = KEGram(G0, Phi0, W, N_LAYER, n=2), KEGramTables(rows, lens)
    ids = torch.randint(0, V, (2, 24))
    doc_ids = torch.tensor([[0] * 10 + [1] * 14, [5] * 24])
    h = torch.randn(48, W)
    y = torch.randint(0, V, (48,))

    torch.manual_seed(rank_seed)                     # rank-local global RNG (differs between ranks)
    head.eval(); inp.eval()
    with torch.no_grad():
        emb, eval_logits, mem = inp(ids), head(h), kg.memory(ids, tables, doc_ids)

    head.train()
    gen = None if mask_seed is None else torch.Generator().manual_seed(mask_seed)
    with head.step(gen):
        h1, h2 = h[:24].clone().requires_grad_(True), h[24:].clone().requires_grad_(True)
        l1 = torch.nn.functional.cross_entropy(head(h1), y[:24])          # micro-batch 1
        l2 = torch.nn.functional.cross_entropy(head(h2), y[24:])          # micro-batch 2, same step, same mask
        (l1 + l2).backward()
        train_logits = torch.cat([head(h[:24]), head(h[24:])]).detach()
    grads = [p.grad for _, p in sorted(head.named_parameters())]
    return {
        "eval": _digest([emb, eval_logits, mem]),
        "train": _digest([train_logits, l1.detach(), l2.detach(), h1.grad, h2.grad, *grads]),
    }


def child(mask_seed: int | None, rank_seed: int, rank: int) -> dict:
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""), RANK=str(rank))
    arg = "none" if mask_seed is None else str(mask_seed)
    out = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", arg, str(rank_seed)],
                         capture_output=True, text=True, env=env, timeout=600)
    if out.returncode != 0:
        raise RuntimeError(f"child failed ({out.returncode}):\n{out.stderr[-2000:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_two_ranks_same_generator_bit_identical():
    """Ranks with different global RNG states but the same step generator: identical mask, logits, losses and grads."""
    a, b = child(1234, 11, rank=0), child(1234, 22, rank=1)
    assert a == b


def test_fresh_process_matches_this_process():
    """A restarted process reproduces the run bit for bit (eval path and the training step)."""
    assert child(1234, 11, rank=0) == run(1234, 11)


def test_other_step_seed_changes_training_only():
    """A different step seed changes the training step (a new mask) and leaves eval unchanged (no mask in eval)."""
    a, b = child(1234, 11, rank=0), child(1235, 11, rank=0)
    assert a["eval"] == b["eval"] and a["train"] != b["train"]


def test_without_generator_mask_follows_rank_global_rng():
    """begin_step() with no generator draws from the global RNG: ranks with different global seeds get DIFFERENT masks.
    This is the documented hazard: the trainer must pass the same generator on every rank."""
    a, b = child(None, 11, rank=0), child(None, 22, rank=1)
    assert a["eval"] == b["eval"] and a["train"] != b["train"]
    assert child(None, 11, rank=0) == a                                    # same global seed: reproducible


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--child":
        print(json.dumps(run(None if sys.argv[2] == "none" else int(sys.argv[2]), int(sys.argv[3]))))
        sys.exit(0)
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = []
    for t in tests:
        try:
            t(); print("ok  ", t.__name__)
        except Exception as e:                                             # report every case, then the verdict
            failed.append(t.__name__); print("FAIL", t.__name__, repr(e)[:300])
    print("SECOND_PROCESS_PASS" if not failed else "SECOND_PROCESS_FAIL")
    sys.exit(1 if failed else 0)
