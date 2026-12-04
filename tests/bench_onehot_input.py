"""Measure single-process peak RSS and optional CUDA allocator peaks by variant."""

import argparse
import json
import platform
import resource
import statistics
import time

import torch

from v5.model.embedding_head import KASCodec, KASInput


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("reference", "direct"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(93)
    device = torch.device(args.device)
    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    gpu = device.type == "cuda"
    vocab = 4096
    rows = torch.randint(256, (vocab, 32), dtype=torch.uint8)
    lengths = torch.randint(1, 33, (vocab,))
    codec = KASCodec.onehot8192().to(device)
    module = KASInput(rows, lengths, args.width, codec,
                      onehot_fastpath=args.variant == "direct").to(device=device, dtype=dtype)
    assert module._use_onehot_lookup() == (args.variant == "direct")
    ids = torch.randint(vocab, (args.tokens,), device=device)
    grad = torch.randn((args.tokens, args.width), device=device, dtype=dtype)
    timings = {"inference_ms": [], "train_forward_ms": [], "train_backward_ms": [], "train_total_ms": []}
    peaks = {}

    def tick():
        if gpu:
            torch.cuda.synchronize()
        return time.perf_counter()

    for i in range(-3, args.repeats):
        if gpu and i >= 0:
            torch.cuda.reset_peak_memory_stats()
        start = tick()
        with torch.inference_mode():
            module(ids)
        end = tick()
        if gpu and i >= 0:
            peaks["inference"] = max(peaks.get("inference", 0), torch.cuda.max_memory_allocated())
            torch.cuda.reset_peak_memory_stats()
        module.zero_grad(set_to_none=True)
        start_train = tick()
        values = module(ids)
        mid = tick()
        values.backward(grad)
        finish = tick()
        if gpu and i >= 0:
            peaks["training"] = max(peaks.get("training", 0), torch.cuda.max_memory_allocated())
        if i >= 0:
            times = [end - start, mid - start_train, finish - mid, finish - start_train]
            for key, elapsed in zip(timings, times, strict=True):
                timings[key].append(elapsed * 1000)
        del values
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps({
        **vars(args), "torch": torch.__version__, "vocab": vocab, "warmup": 3,
        "median_ms": {key: statistics.median(values) for key, values in timings.items()},
        "raw_ms": timings,
        "peak_rss_bytes": int(rss if platform.system() == "Darwin" else rss * 1024),
        "cuda_peak_allocated_bytes": peaks or None,
    }))


if __name__ == "__main__":
    main()
