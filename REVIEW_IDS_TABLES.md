# Team 4 review: two guards (negative ids, byte table on load) and one question (host syncs in the KAS input)

Review base `402885f`. Scope: `v5/model/embedding_head.py` and `v5/model/kegram.py`. Files reviewed in full: the five sources under
`v5/model/`, against their docstrings; and open review PRs #1 to #5, so nothing here repeats them. Both findings are **low severity**:
neither changes a result on correct input. Each turns a silent wrong result into an error, at no cost per step.

## 1. A negative token id is accepted and embeds another token

`KASInput.forward` reads `self.rows[flat]` and `KEGram.memory` reads `tables.cell[src]`. Torch indexing wraps negative values, so id
`-k` silently embeds token `V - k`. `nn.Embedding` raises on the same input, and so does id `V` here. Input ids from the token shards
are never negative, so this needs a bug upstream. It matters more now that `-100` is the masking value for targets (`head_ce`, decision
of 2 Dec): one padded tensor shared between inputs and targets would train on the embedding of token `V - 100` with no error.

| Input | at `402885f` | with the fix |
|---|---|---|
| `KASInput`, id `-1` / `-100` | embeds token `V-1` / `V-100` (equal bit for bit) | `IndexError` |
| `KEGram.memory`, id `-1` / `-100` | reads the cells of token `V-1` / `V-100` | `IndexError` |
| id `V` (both) | `IndexError` | `IndexError` |

*Fix:* `index_select(0, ids)` in both places. It gathers the same rows, raises on CPU and device-asserts on CUDA, with no host sync,
the same policy `head_ce` documents for out-of-range targets.

## 2. A checkpoint can leave the input and the head on different byte tables

The checkpoint holds `input.rows` and `input.lengths` (persistent buffers, as in the lab `KASInput`), but the head's `indices`,
`offsets`, `lengths` and `scales` are non-persistent and always come from the constructor table. Loading a checkpoint into a `KAS`
built from another table of the same shape (`V`, `P`) gives `load_state_dict(strict=True)` -> "All keys matched", after which the
input embeds the checkpoint's bytes and the head scores the constructor's bytes. With the tokenizer frozen at p1536 this needs a
mistake (Team 4 has built other tables this month: the 262k unit list, rebuilt p1536 tables), but nothing would report it.

*Fix:* a load-state-dict post-hook on `KAS` rebuilds the head's byte indices from the loaded `input.rows` / `input.lengths` and
raises `RuntimeError("KAS byte table mismatch ...")` if they differ. Once per load, nothing per step. It also fires when `KAS` is a
submodule of a larger model. A checkpoint with the same table loads as before, and a non-strict load without the table keeps the
constructor table.

## Tests

`tests/gates/test_review_ids_tables.py` (10 tests): ids `-1`, `-100`, `V` for the input and KE-gram; valid ids still equal the dense
reference `codes @ projection^T` (largest id, length one, longest token, empty batch); a checkpoint from another table is refused; the
same table loads and restores every tensor; a non-strict load without the table passes.

```
$ PYTHONPATH=. python -m pytest -q tests/gates/test_review_ids_tables.py
10 passed
$ git stash; PYTHONPATH=. python -m pytest -q tests/gates/test_review_ids_tables.py      # the release, same tests
5 failed, 5 passed            # the four negative-id cases and the checkpoint case
$ PYTHONPATH=. python tests/gates/test_embedding_head.py                                # released gate, unchanged
GATES_PASS
$ V5_LAB=<folder with repo_val = a lab checkout, inputs/raw_table_P32.npz> PYTHONPATH=. python tests/gates/test_embedding_head_parity.py
V 131072 codec D 2048 input maxdiff 0.0 head maxdiff 0.0 bitwise input True bitwise head True
PARITY_PASS
```

CPU, torch 2.15.0, 2 threads.

## Speed and dtypes

No change for valid ids. On the p1536 table (131,072 ids), width 512, 4 x 1,024 tokens, KE-gram n = 3: the input embedding, its
projection gradient, the KE-gram memory and its W gradient are **bitwise equal** before and after. Time, forward plus backward, median
of 5 after 2 warm-ups: input 64.8 to 75.1 ms before and 63.2 to 78.8 ms after (four alternating runs each); KE-gram 216 ms before,
215 ms after (one run each). Both are within run-to-run noise. `index_select` returns the same dtypes as indexing (uint8 bytes, int64 lengths and cells, fp32 weights).

## Question for TSAI (no code change): the KAS input has data-dependent shapes

`KASInput.forward` builds its bag with `indices = (...)[valid]` (boolean indexing) and `scales.repeat_interleave(lengths)`. Both
outputs have a size that depends on the token lengths in the batch, so on CUDA each forward waits for the GPU (two host syncs per
micro-batch), and the input cannot be captured as one graph. `KASHead` (precomputed buffers) and `KEGram.memory` (a fixed `[N, L]`
bag with zero weights past the length) avoid this, and `head_ce` states the aim ("no host sync, static shapes").

```
>>> torch.compile(kas.input, backend="eager", fullgraph=True)(ids)
torch._dynamo.exc.UserError: Could not guard on data-dependent expression Eq(u0, u1)
>>> torch.compile(kas.head, ...)(h), torch.compile(lambda i: kegram.memory(i, tables), ...)(ids)     # both run
```

In eager PyTorch the cost is probably small (the wait comes at the start of each micro-batch's forward). It matters if the trainer
compiles the model with full graphs or uses CUDA graphs. A static form (a `[N, 32]` bag with zero weights past the length, as
KE-gram does) gives bitwise-equal embeddings, but gradients differ by 1.9e-6 relative (summation order) and CPU time rises 8 to 13%
(32 bag slots per token instead of about 8), so it is not proposed here. **Question:** does the production trainer compile or graph
the input? If yes, we can send the static form with a GPU timing.

## Merge notes

Adds two files and changes 22 lines in two sources; `MANIFEST.json` is left alone. The `kegram.py` hunk replaces the one line
`c, w = tables.cell[src], tables.w[src]` inside `memory()`; #1 keeps that line in its rewritten loop, so the two apply together by
hand. The `embedding_head.py` hunks are the `rows, lengths` line in `KASInput.forward` (#2 and #5 change other lines of that method)
and new lines in `KAS.__init__` plus a module-level function.
