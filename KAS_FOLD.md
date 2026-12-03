# Team 4 review: the KAS head against the #1069 fold, and the softcap

Review base: `f4af28c`. Scope: `v5/model/embedding_head.py` (KASHead) and `v5/model/head_ce.py`, checked against the #765 contract and the lab's #1069 fold (`teams/04-ke2/handoff/kas_v2_fold/kas_fold.py`), as the README asks. The four review items are covered in order below.

**Summary.** I found no defect in the head code of the three files. At the production codec (onehot8192, the full p1536 vocabulary), KASHead equals the fold and passes TSAI's head gates. Both findings sit at seams around that code:
- Team 4's own lab fold (#1069), which is not one of the three files, does not run on the production codec.
- The training loss caps the logits, but `head(h)` does not.

This PR adds files only and changes no existing file, so it applies on `main` beside #1, #2 and #3. `MANIFEST.json` is left alone, because #1 and #2 both edit it.

| File | What it is |
|---|---|
| `v5/model/kas_fold.py` | `fold_kas_head` (any codec, the step mask), `folded_logits`, `softcap_logits` |
| `tests/gates/test_kas_fold.py` | 18 gates (check ids below); pytest, or a script that prints a report |
| `tests/profile_kas_head.py` | the CPU profile for item 3 (each case in its own process) |
| `results/kas_fold_report_cpu.json` | the gate report on the full p1536 table |
| `results/kas_head_profile_cpu.json` | the profile report |

## 1. Correctness

**The lab fold does not run on the production codec.** #1069 fixes 64 code channels (`W_out.view(d, 64, 32)`), which is the lab2048 codec. Production defaults to `onehot8192` with 256 channels, so the fold raises `shape '[d, 64, 32]' is invalid for input of size 8192·d` (check N1). An export to nn.Embedding + nn.Linear(d, V, bias=True), or an eval that scores through the fold, stops there.

*Fix:* `v5/model/kas_fold.py`.
- It takes C from the codec.
- In training it uses the head's step mask (`_row_mask` from `begin_step`): it draws nothing and raises without an open step, as `KASHead.forward` does.
- It matches the definition to 5e-16 in float64 (F1, P2) and `KASHead.forward` to 4e-7 in fp32 on all 131,072 ids (P1).

**The training loss caps the logits, but `head(h)` does not.** `head_ce.fused_kas_ce` trains on `zc = 15 · tanh(z / 15)` by default, while `KASHead.forward` (and any fold) returns the raw `z`. So an eval loss, bpb, sampling or export that uses `head(h)` scores a different distribution from the one training fitted. The cap is monotone, so top-1 and greedy decoding do not change. The probabilities do.

Measured on the p1536 table (S2). Logits from `head(h)` are rescaled to a given largest value, and targets are drawn from the capped distribution, which stands in for a head calibrated under the cap:

| max \|z\| | CE capped (what training fits) | CE raw `head(h)` | difference (nats) |
|---:|---:|---:|---:|
| 7.7 (as drawn) | 10.5938 | 10.5907 | -0.003 |
| 10 | 10.3506 | 10.3691 | 0.019 |
| 15 | 9.6812 | 9.9212 | 0.240 |
| 20 | 8.8737 | 9.6244 | 0.751 |
| 30 | 8.5563 | 11.7410 | 3.185 |

*Fix offered:* `softcap_logits(z, cap)` (head_ce's rule: None or <= 0 means no cap) and `folded_logits(h, W, b, softcap=cap)`. `KASHead.forward` is not changed here. **Question for TSAI:** which cap does the trainer pass, and should eval and export apply it?

## 2. Tests

- **TSAI's head gates at the production codec (R1).** KASHead (fp32) is checked against a float64 reference built from the definition (`codec.positions`; no gather, no fold), in training with two micro-batches under one `head.step()`.
  - Loss 4.6e-7 (gate 1e-4); worst gradient 2.8e-7 (gate 3e-2), for every parameter and h.
  - On the full vocabulary, against the float64 fold (P3): loss 4.0e-7, gradient 1.6e-5 (W_out), with 6,654 rows dropped.
- **Edge cases from the README (F4):** empty batch, a length-1 token, a 32-byte token, the largest id, bf16 parameters. The second-process case is #3.
- **Negative controls (N1 to N6):** a fold with 64 channels, channels and positions swapped, beta missing, 1/sqrt(L) missing, the mask ignored, or Phi applied (the head does not rotate by Phi). Each one fails.
- **Note:** `KASHead.forward` computes in fp32 even on a float64 model (M1, by design), so `head.double()` cannot serve as a float64 reference. The reference is built from the definition instead.
- **TSAI's own gates pass unchanged:** `test_embedding_head.py` GATES_PASS. `test_embedding_head_parity.py` gives PARITY_PASS: input and head are bitwise equal to Team 5's lab KASInput and KASHead with the lab2048 codec over the full p1536 table. `$V5_LAB` points at a folder holding a lab checkout and the table.

## 3. Speed: CPU profile at the p1536 scale

Setup: production codec onehot8192, V = 131,072, width 512, CPU with 4 threads. Each figure is the median of 3 runs after a warm-up. Peak memory is the process's peak working set above its level before the case, and each case runs in a fresh process. On CUDA, training runs kas_v10 (not in this repository). `KASHead.forward` is the fp32 reference and the eval and CPU path.

| Case | 256 positions | 1,024 positions |
|---|---:|---:|
| `KASHead.forward` + CE, forward and backward, step mask | 701 ms, +604 MiB | 3,129 ms, +2,139 MiB |
| the same through the fold (rebuilt every step) | 963 ms, +773 MiB | 1,950 ms, +1,833 MiB |
| `KASHead.forward`, eval | 145 ms, +487 MiB | 1,049 ms, +2,086 MiB |
| fold build, eval (once per export or eval pass) | 166 ms, +500 MiB | 164 ms, +501 MiB |
| folded logits with a built fold, eval | 94 ms | 400 ms, +485 MiB |

**What dominates.** In `KASHead.forward`, the elementwise passes over the [N, V] logits dominate:
- **Forward and backward at 1,024 positions:** mul 22%, add 20% and copy 13%, so 55% of self time; the byte gather's backward is 14%.
- **Eval at 1,024 positions:** add 57%, then the byte gather at 19%.
- **At 256 positions:** the gather's backward is the largest single op (19%).

The forward writes `scores * beta[L]`, `+ unigram`, the token-term product and `+`: four [N, V] tensors, each of them 512 MiB at 1,024 positions.

**The fold is the lever.** It replaces those passes with one matrix multiply (89 to 92% of its eval time):
- With a built fold, eval is 2.6× faster at 1,024 positions and 1.5× faster at 256.
- Rebuilt every step in training, it is 1.6× faster at 1,024 positions but 0.73× at 256, because the rebuild (about 165 ms) costs more than it saves.

**Two smaller options, measured, not applied:**
- *Fewer passes* (`FewerPassesHead` in the profile script): `addmm(unigram, h tok_cᵀ, uᵀ)` followed by an in-place `addcmul_(scores, beta[L])` gives the same maths, with logits within 1.1e-7 and gradients within 2.3e-6.
  - In eval it halves peak memory: 2,086 → 1,062 MiB at 1,024 positions, 487 → 222 MiB at 256.
  - Time barely moves: 0.90× at 1,024 positions, 1.32× at 256.
  - In training it is within ±6% in time and uses more memory.
  - Worth it only if CPU eval memory matters.
- *The identity contraction:* with onehot8192, G = I(256), and `einsum("ncp,bc->npb", ·, G)` is a transpose done as a matrix multiply. A transpose gives the same bits and takes 4.0 ms instead of 15.2 ms at 1,024 positions. That is about 1% of the eval forward, so it is not worth a change on its own. #2 does the same for the input side.

## 4. Dtype audit: where a cast changes a result

Measured on the full p1536 table at width 64, over 256 rows, eval. Each cast is compared with the fp32 head on fp32 inputs:

| Check | Cast | max\|dz\| / max\|z\| | top-1 unchanged |
|---|---|---:|---:|
| D1 | hidden state in bf16 (the trunk's dtype; the head widens it to fp32) | 1.7e-3 | 99.6% |
| D1 | parameters in bf16 (`model.to(bf16)`; the head widens them) | 2.9e-3 | 96.9% |
| D2 | fold kept in fp32 (rounding only) | 4.6e-7 | 100% |
| D2 | fold exported in bf16 (weight and bias stored in bf16) | 4.6e-3 | 94.1% |

The top-1 rates are for these test weights, whose margins are small. A trained head has larger margins.

**D3, beta's gradient (P3 setting):**
- with the per-byte weight beta[L] / sqrt(L) formed in float64 and cast once, as `kas_fold` does: 9.2e-8 from the float64 reference;
- formed in fp32: 7.6e-6. It varies between runs (7.0e-6 has also been seen), because a multithreaded fp32 sum over 1,033,989 bytes is not reproducible.

**Dtypes inside the fold:**

| Tensor | Dtype |
|---|---|
| G, scales | float64 in the head (S2 keeps them through `model.to(bf16)`), cast to the fold dtype |
| per-byte weight beta[L] / sqrt(L) | formed in float64, cast once |
| W_out, tok_u, tok_c, unigram | widened to the fold dtype (fp32 by default), as `KASHead.forward` does; autocast off |
| step mask | the head's fp32 `[V, 1]` mask, cast to the fold dtype |
| W_fold, bias | the fold dtype (fp32 by default; float64 for a reference) |

## Config as an input

The tests read the config from the environment, so they run at the production values once the 5 Dec briefing sets them, with no edit:

| Variable | Default |
|---|---|
| `V5_KAS_WIDTH` | 48 on the synthetic table, 64 on p1536 |
| `V5_KAS_POSITIONS` | 16 |
| `V5_KAS_SOFTCAP` | 15 |
| `V5_KAS_TOK_DROPOUT` | 0.05 |
| `V5_KAS_TABLE` | (the p1536 table) |

Also run at `V5_KAS_WIDTH=1024 V5_KAS_POSITIONS=64`: 18 passed. The profile takes `--width` and `--positions`.

## Evidence by check id (CPU, torch 2.14.1, 4 threads)

| Check | What | Result |
|---|---|---|
| F1 | fold float64 vs the definition, eval and training (15 of 300 rows dropped), logits and CE gradients | onehot8192 4.9e-16 / 1.6e-15; C 64 codec 6.1e-16 / 1.6e-15 |
| F2 | fold fp32 vs `KASHead.forward` fp32, logits and gradients of every parameter and h | onehot8192 2.6e-7 / 6.1e-7; C 64 codec 3.5e-7 / 6.8e-7 |
| F3 | step mask: raises with no open step; same weight twice in one step; global RNG untouched; no mask in eval or at p = 0 | pass |
| F4 | empty batch; length 1, length 32, largest id; bf16 parameters | pass, all <= 2.7e-7 |
| R1 | TSAI's gates, KASHead fp32 vs the float64 definition, two micro-batches, one step | loss 4.6e-7, gradient 2.8e-7 |
| S1 | `softcap_logits`: z for None / 0 / -1; `15 · tanh(z / 15)` exactly; top-1 same | pass |
| S2 | the softcap seam (table in item 1; also on a 300-id table) | 0.24 nats at max \|z\| 15 |
| D1, D2 | casts that change the logits (table in item 4; also on a 300-id table) | bf16 within 2e-2, fp32 fold rounding only |
| D3 | beta's gradient, per-byte weight formed in float64 or fp32 | 9.2e-8 vs 7.6e-6 |
| N1 | the #1069 64-channel shape on onehot8192 | raises (the finding) |
| N2-N6 | wrong folds | each fails: 8.7e-2, 3.2e-2, 2.3e-1, 5.6e-1, 9.6e-2 |
| P0 | `raw_table_P32.npz`, sha256 `e19a6cae8a6e9e5f74c47748f459df4b156bb61b8cec2af485b439c7132a39b0` (the table dry run 2 pins) | V 131,072, sum L 1,033,989, max L 32 |
| P1 | fold fp32 vs `KASHead.forward`, all ids, eval and training | 3.8e-7 / 3.7e-7 |
| P2 | fold float64 vs the definition, 2,048 ids (the largest id, the shortest and longest tokens) | 5.5e-16 |
| P3 | TSAI's gates, KASHead fp32 vs the float64 fold, whole vocabulary | loss 4.0e-7, gradient 1.6e-5 |

Numbers are max\|a - b\| / max\|b\| unless marked otherwise.

## Trace one token

Id 115755 is भारत, 12 bytes (`e0a4ad e0a4be e0a4b0 e0a4a4`). With onehot8192, `Q[p, b] = W_out[:, b·32 + p]`, so its row of the fold reads W_out columns 7168, 5249, 5538, 7171, 5252, 6085, 7174, 5255, 5640, 7177, 5258 and 5259. Its logit is computed three ways:
- by hand, `beta[12] / sqrt(12) · Σ h·W_out[:, col] + unigram + (h·tok_cᵀ)·(tok_u · mask)`;
- by the float64 fold;
- by the definition.

All three agree to 2.2e-16 (report `values.P1_P3.trace`).

## Not covered

- CUDA: TSAI keeps the fused CUDA parity.
- The kas_v10 and stream kernels are not in this repository, so the cap is checked against head_ce's documented formula, and the profile covers `KASHead.forward` and the fold, not the kernels.
- CPU only.

## Commands

```
PYTHONPATH=. python -m pytest -q tests/gates/test_kas_fold.py                          # 17 passed, 1 skipped (no table)
export V5_KAS_TABLE=<lab>/teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz
PYTHONPATH=. python -m pytest -q tests/gates/test_kas_fold.py                          # 18 passed
V5_KAS_WIDTH=1024 V5_KAS_POSITIONS=64 PYTHONPATH=. python -m pytest -q tests/gates/test_kas_fold.py   # 18 passed
PYTHONPATH=. python tests/gates/test_kas_fold.py --json results/kas_fold_report_cpu.json             # KAS_FOLD_PASS
PYTHONPATH=. python tests/profile_kas_head.py --json results/kas_head_profile_cpu.json                # width 512, 256 and 1,024 positions
PYTHONPATH=. python tests/gates/test_embedding_head.py                                 # GATES_PASS (unchanged)
V5_LAB=<folder with repo_val = a lab checkout, inputs/raw_table_P32.npz> \
  PYTHONPATH=. python tests/gates/test_embedding_head_parity.py                        # PARITY_PASS, bitwise
```

`<lab>` is a checkout of theschoolofai/era-v5-lab.
