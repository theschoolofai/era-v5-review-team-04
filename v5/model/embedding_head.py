"""V5 KAS input embedding and KAS v2 head.  [v5prod/v5/model/embedding_head.py]

SOURCES (read-only copies in $V5_ROOT/_v4_ref/other/):
  kas_v2.py   KASCodec / KASInput / KASHead (lab week2, "Team 4 public #765 KAS V2 contract")
  kas_terms.py correction_row_dropout (inverted row dropout, one mask [V,1] per invocation), initialize_unigram_
  bench_prof.py GKASInput / GKASHead (my generalisation to a codec of any (C, L); parity-checked against the lab KASInput)
V4 KroneckerEmbeddings / PureHybridEmbeddingTorch are NOT used (decision 8f, ERA_V5 architecture doc).

CHANGES vs the lab code (each one deliberate):
  1. Codec is a parameter. Default "onehot8192": G = I(256), Phi = I(32), so the code dimension is D = C*L = 256*32 = 8192
     (decided 8f: pos_dim 32, code dimension 8192). "lab2048" (G 256x64, Phi 32x32 from the public fixture) stays available for parity.
  2. Row dropout of tok_u is INVERTED (divide by keep), as in lab kas_terms.correction_row_dropout. bench_prof.GKASHead
     did NOT divide by keep (a difference from the lab head that the X1/X3 profile runs carried; it does not change speed or memory).
  3. ONE dropout mask per optimizer step: begin_step() draws it, every micro-batch and every CE chunk reuses it, end_step() clears it.
     (27 Nov fused-CE bug: a mask drawn per CE chunk. Forward in training mode WITHOUT begin_step() raises, so the bug cannot return silently.)
  4. No dependency on the lab repo layout or fixture hash unless codec="lab2048" is requested.
  5. Head maths runs in fp32 whatever the parameter dtype (review R01 M1); the row mask applies only in training mode (M2); a guard stops a
     plain N x V logits tensor above max_logit_bytes from being built under autograd (use head_ce.fused_kas_ce) (N2);
     `scales` stays float64 under model.to(bf16) (S2); KAS() registers the codec exactly once (S3).
NOTE (R01 N1): the head does NOT rotate by Phi on purpose (lab contract): W_out learns in the position basis. Do not 'fix' it.
Everything else (maths, parameter names W_out, beta, unigram, tok_u, tok_c, projection) is the lab's, so lab checkpoints load.

INIT RULES (rule, source):
  KASInput.projection  N(0, D^-1/2)             lab KASInput (std 2048^-0.5); RMSNorm follows in the model, Muon updates are scale-free.
  KASHead.W_out        N(0, D^-1/2)             lab KASHead (randn * 2048^-0.5); optional w_out_std override (proposal, see below).
  KASHead.beta         ones(33)                 lab: per-length scale, index = byte length 0..32 (index 0 unused).
  KASHead.unigram      zeros, then init_unigram_from_counts(): log((c+1)/(sum+V)) minus its mean, float64 arithmetic, stored fp32 (lab initialize_unigram_).
  KASHead.tok_u        N(0, (0.02 * 64^-1/2)^2) lab; rank-64 correction, small so the byte code dominates at step 0.
  KASHead.tok_c        N(0, width^-1/2)         lab.
"""
from __future__ import annotations

import contextlib
import math

import torch
from torch import nn

from v5.model.norms import RN_EPS
from torch.nn import functional as F

MAX_POS = 32          # byte positions per token (pos_dim, decided 8f)
RANK = 64             # tok_u / tok_c rank of the token correction (lab)


def onehot_codec(dtype=torch.float64):
    """Decided V5 codec: identity byte code (C = 256) over 32 positions -> D = 8192."""
    return torch.eye(256, dtype=dtype), torch.eye(MAX_POS, dtype=dtype)


def checked_rows(rows, lengths):
    rows = torch.as_tensor(rows).clone()
    lengths = torch.as_tensor(lengths).clone()
    if rows.dtype != torch.uint8 or lengths.is_floating_point() or lengths.dtype == torch.bool:
        raise ValueError("KAS needs raw uint8 bytes and integer lengths")
    lengths = lengths.long()
    if rows.ndim != 2 or rows.shape[1] > MAX_POS or lengths.shape != (len(rows),):
        raise ValueError(f"KAS requires a byte table with at most {MAX_POS} positions and one length per ID")
    if bool(((lengths <= 0) | (lengths > rows.shape[1])).any()):
        raise ValueError("KAS token lengths must be in [1, P] without truncation")
    return rows, lengths


class KASCodec(nn.Module):
    """Fixed G [256, C] and Phi [L, L] (float64, never trained, never tied). Precision casts keep them float64."""

    def __init__(self, G: torch.Tensor, Phi: torch.Tensor):
        super().__init__()
        if G.shape[0] != 256 or Phi.shape != (MAX_POS, MAX_POS):
            raise ValueError("codec needs G [256, C] and Phi [32, 32]")
        self.register_buffer("G", G.detach().double().clone())
        self.register_buffer("Phi", Phi.detach().double().clone())

    @property
    def C(self) -> int:
        return self.G.shape[1]

    @property
    def D(self) -> int:
        return self.C * MAX_POS

    def _apply(self, fn, recurse=True):
        keep = {n: v for n, v in self._buffers.items()}
        super()._apply(fn, recurse=recurse)
        for n, v in keep.items():                      # model.to(bf16) must not touch the fixed codebook
            self._buffers[n] = v.to(device=self._buffers[n].device, dtype=torch.float64)
        return self

    @classmethod
    def onehot8192(cls):
        return cls(*onehot_codec())

    def positions(self, rows, lengths):
        """[..., P] bytes -> [..., C, 32] occupancy: G[byte] / sqrt(length), zero past the length."""
        p = rows.shape[-1]
        valid = torch.arange(p, device=rows.device) < lengths[..., None]
        values = self.G[rows.long()] * valid[..., None]
        values = values / lengths.double().sqrt()[..., None, None]
        return F.pad(values.transpose(-1, -2), (0, MAX_POS - p))

    def codes(self, rows, lengths):
        """Dense reference codes [..., D] = positions @ Phi (used by tests and exports, not by training)."""
        return (self.positions(rows, lengths) @ self.Phi).reshape(*rows.shape[:-1], self.D)


class KAS(nn.Module):
    """Owns the codec ONCE (state_dict holds G and Phi once, .to(device) moves them) and builds input and head that use it."""

    def __init__(self, rows, lengths, width: int, codec: KASCodec | None = None, tok_dropout: float = 0.05,
                 w_out_std: float | None = None, input_residual: bool = False, residual_mult: int = 2, residual_w1_std: float | None = None,
                 input_onehot_fastpath: bool = False):
        super().__init__()
        self.codec = codec if codec is not None else KASCodec.onehot8192()
        self.input = KASInput(rows, lengths, width, self.codec, input_residual=input_residual,
                              residual_mult=residual_mult, residual_w1_std=residual_w1_std,
                              onehot_fastpath=input_onehot_fastpath)
        self.head = KASHead(rows, lengths, width, self.codec, tok_dropout=tok_dropout, w_out_std=w_out_std)


class KASInput(nn.Module):
    """ids -> embedding [.., width] = codes(ids) @ projection^T, evaluated through a byte lookup table
    (never materialises token x D codes)."""

    def __init__(self, rows, lengths, width: int, codec: KASCodec, input_residual: bool = False,
                 residual_mult: int = 2, residual_w1_std: float | None = None, *, onehot_fastpath: bool = False):
        super().__init__()
        rows, lengths = checked_rows(rows, lengths)
        self.register_buffer("rows", rows)
        self.register_buffer("lengths", lengths)
        object.__setattr__(self, "codec", codec)            # the model owns the codec once
        self.onehot_fastpath = onehot_fastpath
        self._identity_cache = None
        self.D = codec.D
        self.projection = nn.Linear(self.D, width, bias=False)
        nn.init.normal_(self.projection.weight, std=self.D ** -0.5)
        # OPTIONAL input residual (X36, from arXiv 2601.22040 'Leviathan': a small nonlinear generator on top of the linear low-rank input was better than the linear input alone):
        #   emb = P(code) + W2 SiLU(W1 RMSNorm(P(code))), hidden = residual_mult x width. W2 is ZERO-initialised, so at init the output is bit-identical to the plain KAS input
        #   (gate: test_embedding_head_residual.py). Off by default: the default model has no extra parameter.
        self.input_residual = bool(input_residual)
        if self.input_residual:
            with torch.random.fork_rng(devices=[]):      # nn.Linear default init draws from the global RNG: restore it (the lead 30 Nov, X36a default)
                self.res_w1 = nn.Linear(width, residual_mult * width, bias=False)
                self.res_w2 = nn.Linear(residual_mult * width, width, bias=False)
            # the lead 30 Nov (X36a IN as default): W1 from its OWN generator, so switching the residual on does not move the global RNG (every other parameter keeps
            # its init bit for bit); std residual_w1_std (the tested arm: 0.02) or width^-0.5 when None.
            _g = torch.Generator().manual_seed(36001)
            with torch.no_grad():
                self.res_w1.weight.copy_(torch.randn(self.res_w1.weight.shape, generator=_g) * (residual_w1_std if residual_w1_std is not None else width ** -0.5))
            nn.init.zeros_(self.res_w2.weight)

    def _use_onehot_lookup(self) -> bool:
        """Check identity buffers once per version. Compilation uses the general path."""
        if not self.onehot_fastpath or torch.compiler.is_compiling():
            return False
        g, phi = self.codec.G, self.codec.Phi
        if g.shape != (256, 256) or phi.shape != (MAX_POS, MAX_POS):
            return False
        if g.is_inference() or phi.is_inference():
            return False  # These tensors have no mutation version to invalidate the cache.
        versions = (g._version, phi._version)
        cached = self._identity_cache
        if cached is not None and cached[0] is g and cached[1] is phi and cached[2] == versions:
            return cached[3]
        identity = (torch.equal(g, torch.eye(256, device=g.device, dtype=g.dtype))
                    and torch.equal(phi, torch.eye(MAX_POS, device=phi.device, dtype=phi.dtype)))
        self._identity_cache = (g, phi, versions, identity)
        return identity

    def forward(self, ids):
        shape = ids.shape
        flat = ids.reshape(-1)
        rows, lengths = self.rows[flat], self.lengths[flat]
        C, L = self.codec.C, MAX_POS
        with torch.autocast(device_type=ids.device.type, enabled=False):
            w = self.projection.weight.float() if self.projection.weight.dtype == torch.bfloat16 else self.projection.weight
            positions = torch.arange(rows.shape[1], device=ids.device)[None, :]
            valid = positions < lengths[:, None]
            if self._use_onehot_lookup():
                # Keep the reference's position-major bag rows and indices, including gradient reduction order.
                lookup = w.reshape(-1, C, L).permute(2, 1, 0).contiguous().view(L * 256, -1)
            else:
                rotated = torch.einsum("pk,dck->pcd", self.codec.Phi.to(w.dtype), w.reshape(-1, C, L))
                lookup = torch.einsum("bc,pcd->pbd", self.codec.G.to(w.dtype), rotated).reshape(L * 256, -1)
            indices = (positions * 256 + rows.long())[valid]
            offsets = F.pad(lengths.cumsum(0), (1, 0))
            scales = lengths.to(w.dtype).rsqrt().repeat_interleave(lengths)
            out = F.embedding_bag(indices, lookup, offsets, mode="sum", per_sample_weights=scales,
                                  include_last_offset=True)
        e = out.reshape(*shape, self.projection.out_features).to(self.projection.weight.dtype)
        if self.input_residual:
            e = e + self.res_w2(F.silu(self.res_w1(F.rms_norm(e.float(), (e.size(-1),), eps=RN_EPS[0]).to(e.dtype))))
        return e


class KASHead(nn.Module):
    """hidden [.., width] -> logits [.., V] (fp32): byte-code score * beta[len] + unigram + low-rank token correction."""

    def __init__(self, rows, lengths, width: int, codec: KASCodec, tok_dropout: float = 0.05, max_logit_bytes: int = 4 * 2**30,
                 w_out_std: float | None = None):
        super().__init__()
        rows, lengths = checked_rows(rows, lengths)
        self.max_logit_bytes = int(max_logit_bytes)
        if not 0.0 <= tok_dropout < 1.0:
            raise ValueError("tok_dropout must be in [0, 1)")
        object.__setattr__(self, "codec", codec)
        V = len(rows)
        self.out_features, self.in_features, self.tok_dropout = V, width, float(tok_dropout)
        self.D = codec.D
        # w_out_std=None keeps the lab rule D^-1/2 (step-0 logit std = sqrt(width/D): 0.50 at width 2048, 0.69 at 4096, measured in
        # tests/gates/test_embedding_head_r01.py). A smaller value is a PROPOSAL (e.g. 0.3 / sqrt(width) gives logit std 0.3), untested in training.
        std = self.D ** -0.5 if w_out_std is None else float(w_out_std)
        self.W_out = nn.Parameter(torch.randn(width, self.D) * std)
        self.beta = nn.Parameter(torch.ones(MAX_POS + 1))
        self.unigram = nn.Parameter(torch.zeros(V))
        self.tok_u = nn.Parameter(torch.randn(V, RANK) * (0.02 * RANK ** -0.5))
        self.tok_c = nn.Parameter(torch.randn(RANK, width) * width ** -0.5)
        valid = torch.arange(rows.shape[1])[None, :] < lengths[:, None]
        indices = torch.arange(rows.shape[1])[None, :] * 256 + rows.long()
        self.register_buffer("indices", indices[valid], persistent=False)
        self.register_buffer("offsets", F.pad(lengths.cumsum(0), (1, 0)), persistent=False)
        self.register_buffer("lengths", lengths, persistent=False)
        self.register_buffer("scales", lengths.double().rsqrt().repeat_interleave(lengths), persistent=False)
        self._row_mask = None

    def _apply(self, fn, recurse=True):
        keep = self._buffers["scales"]
        super()._apply(fn, recurse=recurse)
        self._buffers["scales"] = keep.to(device=self._buffers["scales"].device, dtype=torch.float64)   # S2: never bf16
        return self

    # ---- one dropout mask per optimizer step ------------------------------------------------------------
    def begin_step(self, generator: torch.Generator | None = None):
        """Draw the [V,1] inverted row-dropout mask for this optimizer step (no-op in eval or when p == 0)."""
        if not self.training or self.tok_dropout == 0.0:
            self._row_mask = None
            return
        keep = 1.0 - self.tok_dropout
        mask = torch.rand((self.out_features, 1), generator=generator) < keep      # red-team H6: drawn on the CPU (the trainer's generator is a CPU generator; also device-independent for resume)
        self._row_mask = (mask.to(self.tok_u.dtype) / keep).to(self.tok_u.device)

    def end_step(self):
        self._row_mask = None

    @contextlib.contextmanager
    def step(self, generator: torch.Generator | None = None):
        self.begin_step(generator)
        try:
            yield self
        finally:
            self.end_step()

    def forward(self, hidden):
        shape = hidden.shape[:-1]
        C, L = self.codec.C, MAX_POS
        if self.training and self.tok_dropout > 0.0 and self._row_mask is None:
            raise RuntimeError("KASHead in training mode needs begin_step() (one dropout mask per optimizer step)")
        n_rows = hidden.numel() // self.in_features
        if torch.is_grad_enabled() and n_rows * self.out_features * 4 > self.max_logit_bytes:
            raise RuntimeError(f"plain head logits [{n_rows} x {self.out_features}] would need "
                               f"{n_rows * self.out_features * 4 / 2**30:.1f} GiB under autograd; use head_ce.fused_kas_ce")
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            f32 = torch.float32                                              # M1: the head is fp32 whatever the parameter dtype
            h = hidden.reshape(-1, self.in_features).to(f32)
            position_scores = (h @ self.W_out.to(f32)).reshape(-1, C, L)
            byte_scores = torch.einsum("ncp,bc->npb", position_scores, self.codec.G.to(f32))
            scores = F.embedding_bag(self.indices, byte_scores.flatten(1).t().contiguous(), self.offsets,
                                     mode="sum", per_sample_weights=self.scales.to(f32),
                                     include_last_offset=True).t()
            u = self.tok_u.to(f32)
            if self.training and self._row_mask is not None:                 # M2: the mask is for training mode only
                u = u * self._row_mask.to(f32)
            logits = scores * self.beta.to(f32)[self.lengths] + self.unigram.to(f32) + (h @ self.tok_c.to(f32).t()) @ u.t()
        return logits.reshape(*shape, self.out_features)


@torch.no_grad()
def init_unigram_from_counts(head: KASHead, counts) -> None:
    """lab initialize_unigram_: add one to every ID, normalise, log, subtract the vocabulary mean (float64), store fp32."""
    c = torch.as_tensor(counts, dtype=torch.float64)
    if c.shape != (head.out_features,) or bool((c < 0).any()):
        raise ValueError("counts must be one non-negative number per vocabulary ID")
    p = (c + 1.0) / (c + 1.0).sum()
    v = p.log()
    head.unigram.copy_((v - v.mean()).to(torch.float32))
