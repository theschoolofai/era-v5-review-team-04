"""Folded KAS head for any codec, and the softcap that the training loss applies.  [Team 4 review: new file]

For a fixed vocabulary the KAS head is one dense layer:

    head(h)   = h @ W_fold.T + unigram
    W_fold[v] = beta[L_v] / sqrt(L_v) * sum_{p < L_v} Q[p, b_{v,p}]  +  (tok_u * mask)[v] @ tok_c
    Q[p, b]   = sum_c G[b, c] * W_out[:, c * 32 + p]            (cell table [32 * 256, d])

so KASHead.forward (byte scores gathered per position, [N, V] work) and this fold (one gather over the vocabulary, then a
matrix multiply) give the same logits. This is the fold of lab PR #1069 (teams/04-ke2/handoff/kas_v2_fold/kas_fold.py)
with two changes for V5:
  1. The channel count C comes from the codec. Lab #1069 fixed C = 64 (the lab2048 codec); the production default
     onehot8192 has C = 256, and the lab fold raises "shape '[d, 64, 32]' is invalid" on it.
  2. The mask is the head's step mask (head._row_mask, drawn once per optimizer step by begin_step), not a new draw.
     In training mode with dropout on and no open step this raises, as KASHead.forward does.

Uses: export as nn.Embedding + nn.Linear(d, V, bias=True); eval and sampling without the Triton kernel; a float64 reference
of the head (dtype=torch.float64), since KASHead.forward computes in fp32 whatever the parameter dtype (M1).

SOFTCAP. head_ce.fused_kas_ce trains on zc = cap * tanh(z / cap), cap = 15 by default. KASHead.forward and this fold return
the raw z. Anything that should score the way training does (eval loss and bpb, sampling, an exported model) applies
softcap_logits(z, cap) with the trainer's cap. The cap is monotone, so the top-1 token does not change; the probabilities do.

DTYPES. The fold runs in `dtype` (fp32 by default) with autocast off. bf16 parameters are widened first, as in KASHead.forward.
The per-byte weight beta[L] / sqrt(L) is formed in float64 and cast once, so beta's gradient (a sum over all 1,033,989
bytes of the p1536 table) is not summed from rounded per-byte products. G and the scales stay float64 in the head (S2).
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

from v5.model.embedding_head import MAX_POS

BYTES = 256


def softcap_logits(z: torch.Tensor, softcap: float | None) -> torch.Tensor:
    """cap * tanh(z / cap), the logits the training loss sees. softcap None or <= 0 returns z (same rule as head_ce)."""
    cap = float(softcap) if softcap and softcap > 0 else None
    return z if cap is None else cap * torch.tanh(z / cap)


def step_mask(head) -> torch.Tensor | None:
    """The head's [V, 1] inverted row mask for this optimizer step, or None in eval or with dropout 0."""
    if not head.training or head.tok_dropout == 0.0:
        return None
    if head._row_mask is None:
        raise RuntimeError("fold_kas_head in training mode needs an open head step (head.begin_step() once per optimizer step)")
    return head._row_mask


def fold_kas_head(head, dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
    """(weight [V, d], bias [V]) with head(h) == h @ weight.T + bias, under the head's step mask in training.

    Differentiable: gradients reach W_out, beta, unigram, tok_u and tok_c exactly as through KASHead.forward.
    """
    d, C, L = head.in_features, head.codec.C, MAX_POS
    with torch.autocast(device_type=head.W_out.device.type, enabled=False):
        W_out = head.W_out.to(dtype)
        Q = torch.einsum("dcp,bc->pbd", W_out.reshape(d, C, L), head.codec.G.to(dtype)).reshape(L * BYTES, d)
        beta_per_byte = head.beta.to(torch.float64)[head.lengths.repeat_interleave(head.lengths, output_size=head.indices.numel())]
        per_byte = (head.scales.to(torch.float64) * beta_per_byte).to(dtype)
        byte_weight = F.embedding_bag(head.indices, Q, head.offsets, mode="sum", per_sample_weights=per_byte,
                                      include_last_offset=True)
        u = head.tok_u.to(dtype)
        mask = step_mask(head)
        if mask is not None:
            u = u * mask.to(dtype)
        weight = torch.addmm(byte_weight, u, head.tok_c.to(dtype))
    return weight, head.unigram.to(dtype)


def folded_logits(hidden: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, softcap: float | None = None) -> torch.Tensor:
    """hidden [..., d] -> logits [..., V] from a fold. Pass the trainer's softcap to score as the training loss does."""
    return softcap_logits(F.linear(hidden.to(weight.dtype), weight, bias), softcap)
