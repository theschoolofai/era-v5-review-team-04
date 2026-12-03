# ERA V5 code review: Team 4

This repository holds the part of the V5 training code that matches your lab work. It is one of 12 repositories. The rest of the stack comes at the 5 December briefing.

## How to send a review
1. Fork this repository.
2. Change files only in this repository.
3. Open a pull request against main. Start the title with Team 4.
4. In the description: what you found, the test or measurement that shows it, and the fix.

Do not copy private data, keys or personal details into a pull request.

---

# team04-ke2: what to review

This folder holds the part of the V5 training code that matches your lab work. Nothing else of the stack is here on purpose.

## Files

- `v5/model/embedding_head.py`
- `v5/model/kegram.py`
- `v5/model/head_ce.py`

Released gates:
- `tests/gates/test_embedding_head.py`
- `tests/gates/test_embedding_head_parity.py`

Helper files that are not part of your review: they are in this folder only so that the test(s) above can run: `v5/model/norms.py`, `v5/__init__.py`, `v5/model/__init__.py`.

Run on our side, inside this folder, CPU only (counts only): 2 test file(s): 2 passed, 0 failed, 0 skipped, 0 timed out.
- `tests/gates/test_embedding_head.py`: pass (GATES_PASS)
- `tests/gates/test_embedding_head_parity.py`: pass (PARITY_PASS)

## What we ask you to review: the KAS input and head against your #765 contract and #1069 fold: codec, fp32 head, one dropout mask per optimizer step, KE-gram hashing.

## The four review items, in this order

1. Correctness: read each file against its own docstring and its tests; say where the code does something the text does not say.
2. Tests: run them; add the edge case that is missing (empty input, length one, the largest id, a second process).
3. Speed: one profile at your own scale; say what dominates.
4. Dtype audit: which tensors are fp32, bf16, fp64; where a cast changes a result.

## What we do NOT ask or tell: why KAS was chosen, KE research results.

## How to run the tests

Paths that begin with a dollar sign inside the files (`$V5_LAB`, `$V5_BENCH`, `$V5_ROOT`, `$V5_PORTAL`, `$V5_SUPERTOK`, `$V5_EXPERIMENTS`, `$V5_NOTES`, `$HOME`) are PLACEHOLDERS for places on our own machines. Export the variable to your own location, or edit the line; code that reads an environment variable first (for example `V5_TOKENIZER`, `V5_CORPUS_V1`) needs no edit.
Run from the root of this checkout:

```sh
PYTHONPATH=. OMP_NUM_THREADS=4 python -m pytest -q tests/gates
PYTHONPATH=. OMP_NUM_THREADS=4 V5_LAB=/path/to/public/era-v5-lab python -m pytest -q tests/gates
PYTHONPATH=. python tests/profile_kas.py
```

Without `V5_LAB`, the lab2048 parity gate skips. Point `V5_LAB` at a public
lab checkout with the week2 harness, fixture, and p1536 raw-byte table.
`V5_LAB_HARNESS` and `V5_TABLE` can override the default public paths.
The CE gate tests the wrapper with a mock backend. The full CUDA/Triton
and streaming loss implementations are outside this release.

See [REVIEW.md](REVIEW.md) for the findings, CPU profile, and dtype audit.

Most tests need torch (CPU is enough). GPU scripts under `tests/gpu/` need a CUDA GPU and triton 3.8. A test that imports a module outside this folder cannot run here; those are not included.
If a file ran on our side but not on yours because of a placeholder path, tell us which line; do not guess a value.

MANIFEST.json lists every file with its sha256, its line count, and whether the text was rewritten (machine names and home paths are replaced by placeholders before release).
