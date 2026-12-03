"""V5 KAS head + softcapped cross-entropy: Team 6 kas_v10 (CUDA, Triton) is THE production head loss, kas_stream (PyTorch) runs on CPU or without Triton.
[v5prod/v5/model/head_ce.py]

DECISION (the lead 2 Dec 2026, the lead relay): kas_v10 (class PR 1167, lab main d5aaaf0) is the default and only fused head. The earlier liger chunked path and the KE2
atomic / det1 kernels are gone from production; the old head_ce is kept as a test reference in tests/ref/head_ce_old.py. No environment variable or config
field selects the head. The only dispatch is by device: CUDA with Triton -> v5/kernels/kas_head/v10.py, anything else -> v5/kernels/kas_head/stream.py.

What the kernels compute (same maths as KASHead.forward, the fp32 gather reference): z = w_v * (cell-table byte scores) + unigram_v + tok_c(h) . u_v,
zc = cap tanh(z / cap) (cap 0 = no softcap), loss = mean over valid targets of (logsumexp(zc) - zc[y]). Gradients flow by ordinary autograd to h, W_out, tok_c,
tok_u, unigram and beta: v10's backward is a fixed-order gather with NO atomics, so every run is bit-reproducible by default (no det flag).

Contract kept from the old head_ce:
 - the dropout mask is drawn ONCE per optimizer step by head.begin_step() (27 Nov fused-CE bug) and passed to the kernel as keep = (head._row_mask > 0);
   in training with dropout > 0 and no open step this function RAISES (review R02 M1);
 - head.eval() uses no dropout. A no_grad pass in training mode still uses the step's mask,
   so activation checkpointing can recompute with the same mask.
Contract CHANGED (decision 2 Dec, the lead): targets equal to ignore_index (-100) are skipped (the mean is over the valid rows; all ignored = loss 0 and zero
gradients); any other target outside [0, V) is a device-side assert, or a ValueError with check_targets=True (one host sync, for debug runs). The old code
raised on -100; callers now mask by setting targets to -100 instead of boolean indexing (no host sync, static shapes).
Unlike the old path this function is an ordinary autograd op: it may sit inside checkpoint / reversible recompute regions.
"""
from __future__ import annotations

import torch

IGNORE_INDEX = -100


def _keep(head):
    """The step's row mask as the 0/1 keep vector the kernels expect (None = no dropout)."""
    if not head.training or head.tok_dropout == 0.0:
        return None
    if head._row_mask is None:
        raise RuntimeError("fused_kas_ce in training mode needs an open head step (head.begin_step() once per optimizer step, by the trainer)")
    return head._row_mask > 0


def fused_kas_ce_multi(head, pairs, softcap: float = 15.0, *, ignore_index: int = IGNORE_INDEX, check_targets: bool = False):
    """sum_k w_k * mean softcapped CE of head k, pairs = [(h_k [N_k, H], y_k [N_k], w_k), ...]: the NTP head and the MTP heads share ONE cell-table build."""
    pairs = list(pairs)
    if not pairs:
        raise ValueError("at least one head pair is required")
    for h, y, _ in pairs:
        if h.ndim != 2 or y.shape != (h.shape[0],):
            raise ValueError("each h must be [N, H] and y [N]")
    cap = float(softcap) if softcap and softcap > 0 else None
    if pairs[0][0].is_cuda:
        from v5.kernels.kas_head import v10 as _v10

        if _v10.triton is not None:
            return _v10.kas_head_ce_multi(head, pairs, softcap=cap, keep=_keep(head), ignore_index=ignore_index,
                                         cfg=_v10.Config(softcap=cap, check_targets=check_targets))
    if check_targets:
        for _, y, _ in pairs:
            invalid = (y != ignore_index) & ((y < 0) | (y >= head.out_features))
            if bool(invalid.any()):
                raise ValueError("targets must be in [0, V) or equal to ignore_index")
    keep = _keep(head)
    from v5.kernels.kas_head import stream as _stream

    cfg = _stream.Config(softcap=cap, compute_dtype=torch.float32, ignore_index=ignore_index, compiled=False)
    return _stream.kas_head_ce_multi(head, pairs, cfg, keep)


def fused_kas_ce(head, h, y, softcap: float = 15.0, chunk=None, impl=None, *, ignore_index: int = IGNORE_INDEX, check_targets: bool = False):
    """h [N, H] hidden, y [N] targets (ignore_index = skipped), head: KASHead. Mean softcapped CE over the valid rows (scalar, differentiable).
    `chunk` and `impl` are accepted and IGNORED (old call sites); nothing selects the head."""
    return fused_kas_ce_multi(head, [(h, y, 1.0)], softcap, ignore_index=ignore_index, check_targets=check_targets)
