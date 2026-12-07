# Opt-in identity codec input lookup

For the built-in identity byte and position bases, the projection already
contains the lookup values. Reshape its weight and permute it into the
reference's position-major order. Materialize one contiguous lookup and use
the same bag indices, offsets, length scales, output cast, and residual path.
This avoids both dense identity contractions and the intermediate rotated
table. Byte code generation and the output head keep their existing
implementation.

Enable with `KAS(..., input_onehot_fastpath=True)` or
`KASInput(..., onehot_fastpath=True)`. The default path is unchanged.
The shortcut checks both fixed matrices for exact identity and caches that
check until a buffer is replaced or its mutation version changes. The
existing contractions handle nonidentity codebooks, tensors without
version counters, and compiled execution.

## Correctness

Both FP32 and BF16 produced bitwise-identical input embeddings and projection
gradients on CPU for 1,024 targets, width 512, from the public p1536 raw-byte
table. The gates also cover the optional residual, largest ID, empty input,
unchanged dense byte codes, custom codecs, and fallback after codec mutation
or checkpoint load. Set `V5_LAB` to the root of a public lab checkout that
holds the p1536 byte table, or point `V5_TABLE` to the table directly:

```sh
PYTHONPATH=. V5_LAB=/path/to/public/lab OMP_NUM_THREADS=4 python -m pytest -q tests/gates/test_onehot_input.py
```

All eight dedicated gates passed. The original embedding gate also printed
`GATES_PASS`.

## CPU measurements

PyTorch 2.15.0 on one laptop, four threads, 4,096 synthetic tokens in the
vocabulary. Each method ran in its own fresh process, twice in reference,
direct, direct, reference order for each shape and dtype. Each process used
three warm-ups and 15 timed repeats. Values are the median of the two
process medians. RSS is whole-process peak memory, including PyTorch and
setup. It differs from isolated operator memory and GPU peak allocation.

| Storage dtype, width, batch tokens | Inference, ref / direct | Forward + backward, ref / direct | Peak RSS, ref / direct |
|---|---:|---:|---:|
| FP32, 128, 64 | 1.565 / 0.535 ms | 2.815 / 0.953 ms | 274.23 / 265.77 MiB |
| FP32, 512, 1,024 | 11.983 / 5.515 ms | 22.815 / 10.401 ms | 338.00 / 305.54 MiB |
| BF16, 512, 1,024 | 11.945 / 5.601 ms | 24.177 / 10.198 ms | 339.03 / 304.69 MiB |

Raw timing samples and command arguments are in
[`onehot-input-cpu.json`](onehot-input-cpu.json). Run from the checkout root:

```sh
PYTHONPATH=. python tests/bench_onehot_input.py --variant reference --width 512 --tokens 1024
PYTHONPATH=. python tests/bench_onehot_input.py --variant direct --width 512 --tokens 1024
```

## CUDA measurements

The Colab run used the full p1536 P=32 raw-byte table (SHA-256
`e19a6cae8a6e9e5f74c47748f459df4b156bb61b8cec2af485b439c7132a39b0`) and
PR source commit `40aff5256b4a5e865af8aeba639d185caf8e4e11`. It ran on
a GPU with PyTorch `2.14.1`.
The comparison is batch size 1; each variant received 40 warm-ups and 20
timed repeats in alternating order. Timings use CUDA events. The benchmark
measures the input embedding module only, not tokenization, the output head,
or a complete model step.

Outputs and projection gradients were bitwise equal in all four parity cases:
FP32 and BF16 at width/tokens 512/1,024 and 4,096/4,096. Maximum absolute
differences were zero.

The direct lookup can differ from the einsum path when projection weights
contain NaN or Inf: multiplication by zero in an einsum can propagate NaNs.

| Dtype | Width × tokens | Mode | Reference / fast (ms) | Speedup | Incremental peak allocation, reference / fast (MiB) |
|---|---:|---|---:|---:|---:|
| FP32 | 512 × 1,024 | Inference | 3.202 / 2.269 | 1.41× | 48.3 / 18.2 |
| FP32 | 512 × 1,024 | Forward + backward | 4.754 / 3.085 | 1.54× | 48.3 / 36.6 |
| FP32 | 4,096 × 4,096 | Inference | 26.216 / 19.131 | 1.37× | 384.5 / 193.0 |
| FP32 | 4,096 × 4,096 | Forward + backward | 43.883 / 30.088 | 1.46× | 384.5 / 371.8 |
| BF16 | 512 × 1,024 | Inference | 3.153 / 2.375 | 1.33× | 64.3 / 35.2 |
| BF16 | 512 × 1,024 | Forward + backward | 4.885 / 3.295 | 1.48× | 64.3 / 37.6 |
| BF16 | 4,096 × 4,096 | Inference | 27.377 / 20.400 | 1.34× | 512.5 / 352.7 |
| BF16 | 4,096 × 4,096 | Forward + backward | 46.691 / 32.889 | 1.42× | 512.5 / 403.8 |

Peak allocation is the increase over the persistent baseline; both variants
remain resident during measurement. The baseline and per-repeat samples are
in [`onehot-input-cuda.json`](onehot-input-cuda.json). Reproduce the run in
Colab by running all cells in
[`tests/bench_onehot_input_cuda_colab.ipynb`](tests/bench_onehot_input_cuda_colab.ipynb).
