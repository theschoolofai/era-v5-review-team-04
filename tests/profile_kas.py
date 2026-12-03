"""Reproduce a small, synthetic CPU forward profile for the review."""

import statistics
import time

import torch
from torch.profiler import ProfilerActivity, profile

from v5.model.embedding_head import KAS
from v5.model.kegram import KEGram, KEGramTables


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.manual_seed(4)
    vocab, width, targets = 4096, 128, 64
    rows = torch.randint(256, (vocab, 32), dtype=torch.uint8)
    lengths = torch.randint(1, 33, (vocab,))
    model = KAS(rows, lengths, width).eval()
    gram = KEGram(model.codec.G, model.codec.Phi, width, n_layer=4, n=2).eval()
    tables = KEGramTables(rows, lengths)
    ids = torch.randint(vocab, (2, targets // 2))
    hidden = torch.randn(targets, width)
    docs = torch.arange(ids.size(1)).div(16, rounding_mode="floor").expand_as(ids)
    print(f"torch={torch.__version__} CPU threads=4 V={vocab} width={width} N={targets}")
    for name, fn, args in (
        ("input", model.input, (ids,)),
        ("head", model.head, (hidden,)),
        ("kegram", gram.memory, (ids, tables, docs)),
    ):
        for _ in range(3):
            fn(*args)
        times = []
        for _ in range(7):
            start = time.perf_counter()
            fn(*args)
            times.append((time.perf_counter() - start) * 1000)
        with profile(activities=[ProfilerActivity.CPU]) as trace:
            for _ in range(3):
                fn(*args)
        stats = trace.key_averages()
        print(f"{name}: median {statistics.median(times):.3f} ms, "
              f"range {min(times):.3f} to {max(times):.3f} ms")
        print(stats.table(sort_by="self_cpu_time_total", row_limit=5))


if __name__ == "__main__":
    main()
