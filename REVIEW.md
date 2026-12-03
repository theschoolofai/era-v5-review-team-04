# Team 4 review

Review base: `f4af28c`. The parity comparison uses the public lab2048
fixture and week2 implementation. The performance profile uses synthetic
inputs and does not use a checkpoint or corpus.

## Correctness

- **KE-gram packing.** The byte-cell path masked an offset when the source
  document ID differed, but the optional bigram and trigram hashes still
  included tokens from the preceding document or synthetic token-zero padding. Changing
  only the preceding document changed the first token's memory by 2.43
  in the local reproduction. Now each term requires enough contiguous
  history in the current document. The packed output matches separate
  document calls, including when a document label is reused later in the
  row. Empty sequences retain the expected output shape.
- **Step dropout.** The old head rounded the inverse keep probability
  to the storage dtype before the fp32 multiplication. The mask is now
  calculated on CPU in fp32 and is a nonpersistent buffer, so it follows
  device moves and retains fp32 under a bf16 cast. The fused wrapper still
  forwards its boolean keep vector. A training `no_grad` forward retains
  the open mask, which is needed for recomputation.
- **CE wrapper.** Materialize the pairs once so generators and sequences
  dispatch consistently. Reject an empty pair collection and honor
  `check_targets=True` for the stream path while allowing `ignore_index`.
  Lazy imports let the checkout test validation and dispatch without the
  unpublished kernel package. Numerical parity, all-ignored gradients and
  CUDA determinism still need the real kernels.
- **Input validation.** Reject malformed or empty byte tables, invalid
  byte lengths and nonfinite unigram counts before they can reach lookup
  or normalization.

## Tests

The original gates printed their result at module scope and could finish
without a failing pytest test. They now expose assertion-based tests.
The CPU regressions cover length one, largest ID, empty input, document
isolation with hashing, a cast during an open step and CE dispatch.
With the public fixture, the lab2048 input and logits had **zero maximum
absolute difference**. The onehot8192 gate also checks forward and backward
through the separate input and output projections.

## CPU speed

PyTorch 2.15.0, one laptop, four CPU threads, V=4,096, width=128, N=64,
fp32, inference only. Medians are over seven calls after three warm-ups.
Operator shares are from three separately profiled calls.

| Operation | Median wall time | Largest self CPU costs |
|---|---:|---|
| Input embedding | 2.138 ms | Batched matmul 53%, copies 37% |
| Plain logits head | 1.311 ms | Copies 29%, matmul 20%, batched matmul 17%, embedding bag 16% |
| KE-gram memory, n=2 | 3.206 ms | Batched matmul 76%, copies 18% |

The two table-building contractions and their layout conversions dominate
input and KE-gram at this scale. The plain head also spends time on layout
copies and the byte gather. The profile measures forward calls and gives
no throughput estimate for the production fused training step.

## Dtype audit

| Path | Dtypes and observable casts |
|---|---|
| IDs, byte tables, offsets | Token IDs and gather indices are integral, the raw byte rows are uint8, and validity masks are boolean. |
| Fixed codec and head scales | G, Phi and inverse-square-root head scales remain fp64 across model casts. Lookup/head arithmetic consumes narrower copies; casting can round fractional codebook entries and scales. |
| Input embedding | The lookup promotes bf16 weights to fp32 for the contractions and bag, then converts the embedding to projection storage dtype. The optional residual uses an fp32 RMS norm and returns the projection dtype. |
| Plain head | Autocast is disabled inside the head. Hidden states, available parameter values, byte scores and logits are fp32. Promoting an already rounded bf16 parameter does not recover its original fp32 value. |
| Step dropout and counts | The inverse keep multiplier is fp32. Unigram initialization normalizes and centers log-counts in fp64, then rounds when copied into the parameter storage dtype. |
| KE-gram and gate | Table weights and byte-cell contractions are fp32, including under autocast. The optional hash projection follows the ambient dtype policy and adds into the fp32 memory. The gate computes each RMS norm in fp32, returns that value in its input dtype, and promotes it again for the dot product. A bf16 intermediate therefore rounds before the fp32 dot. The residual increment follows the hidden dtype. |
| Fused CE | The wrapper requests fp32 for stream and passes a boolean keep mask. The omitted CUDA kernel's internal accumulation dtype requires integration verification. |
