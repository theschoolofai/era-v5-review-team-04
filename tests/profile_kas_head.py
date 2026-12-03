"""CPU profile of the KAS head at the p1536 scale: KASHead.forward against the fold.  [Team 4 review: new file]

Review item 3: "one profile at your own scale; say what dominates". On CUDA, training runs kas_v10, which is not in this
repository. KASHead.forward is the fp32 gather reference and the eval/CPU path, and the fold is the export path, so both
are profiled here. The setting is the production codec onehot8192 and the full p1536 vocabulary (V = 131,072).

Cases, each in a fresh process so its peak memory is its own:
  head_train   CE forward + backward through KASHead.forward, under one head.step() (step mask)
  fold_train   the same through fold_kas_head + folded_logits (the fold rebuilt every step, as training would)
  head_eval    KASHead.forward, no_grad
  fold_build   fold_kas_head once, no_grad (once per export or eval pass)
  fold_eval    folded_logits with a built fold, no_grad
  identity     KASHead.forward's byte-score einsum with G = I(256) against a transpose of the same tensor

Run from the repository root:
    V5_KAS_TABLE=<lab>/teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz \
      PYTHONPATH=. python tests/profile_kas_head.py [--width 512] [--positions 256,1024] [--threads 4] [--repeats 3] [--json out.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.profiler import ProfilerActivity, profile

from v5.model.embedding_head import KASCodec, KASHead, MAX_POS
from v5.model.kas_fold import fold_kas_head, folded_logits

CASES = ("head_train", "fold_train", "head_eval", "fold_build", "fold_eval", "identity",
         "head_train_fewer", "head_eval_fewer", "fewer_parity")
TOP = 6


class FewerPassesHead(KASHead):
    """A measured PROPOSAL, not part of this PR's code: KASHead.forward with its three [N, V] terms written in two passes.

    KASHead.forward: scores * beta[L] (pass 1), + unigram (pass 2), (h tok_c^T) u^T (pass 3, a GEMM), + (pass 4).
    Here: addmm(unigram, h tok_c^T, u^T) (pass 1, the GEMM adds the bias), then addcmul_(scores, beta[L]) in place (pass 2).
    Same maths; the additions happen in another order, so the result agrees to fp32 rounding, not bit for bit.
    """

    def forward(self, hidden):
        shape = hidden.shape[:-1]
        C, L = self.codec.C, MAX_POS
        if self.training and self.tok_dropout > 0.0 and self._row_mask is None:
            raise RuntimeError("KASHead in training mode needs begin_step() (one dropout mask per optimizer step)")
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            f32 = torch.float32
            h = hidden.reshape(-1, self.in_features).to(f32)
            position_scores = (h @ self.W_out.to(f32)).reshape(-1, C, L)
            byte_scores = torch.einsum("ncp,bc->npb", position_scores, self.codec.G.to(f32))
            scores = F.embedding_bag(self.indices, byte_scores.flatten(1).t().contiguous(), self.offsets,
                                     mode="sum", per_sample_weights=self.scales.to(f32), include_last_offset=True).t()
            u = self.tok_u.to(f32)
            if self.training and self._row_mask is not None:
                u = u * self._row_mask.to(f32)
            logits = torch.addmm(self.unigram.to(f32), h @ self.tok_c.to(f32).t(), u.t())
            logits.addcmul_(scores, self.beta.to(f32)[self.lengths])
        return logits.reshape(*shape, self.out_features)


def peak_mib() -> float:
    """Peak memory of this process in MiB: peak working set on Windows, max RSS elsewhere."""
    if sys.platform == "win32":
        import ctypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
                (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                                               "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]

        k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        return pmc.PeakWorkingSetSize / 2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 2**10)


def load(table: str):
    t = np.load(table)
    return torch.from_numpy(t["bytes"].copy()), torch.from_numpy(t["lengths"].astype(np.int64))


def make_step(case: str, head: KASHead, h: torch.Tensor, y: torch.Tensor):
    gen = torch.Generator()

    def zero():
        for p in head.parameters():
            p.grad = None

    if case in ("head_train", "head_train_fewer"):
        head.train()

        def step():
            zero()
            with head.step(gen.manual_seed(1)):
                F.cross_entropy(head(h.clone().requires_grad_(True)), y).backward()
    elif case == "fold_train":
        head.train()

        def step():
            zero()
            with head.step(gen.manual_seed(1)):
                F.cross_entropy(folded_logits(h.clone().requires_grad_(True), *fold_kas_head(head)), y).backward()
    elif case in ("head_eval", "head_eval_fewer"):
        head.eval()

        def step():
            with torch.no_grad():
                head(h)
    elif case == "fold_build":
        head.eval()

        def step():
            with torch.no_grad():
                fold_kas_head(head)
    elif case == "fold_eval":
        head.eval()
        with torch.no_grad():
            W, b = fold_kas_head(head)

        def step():
            with torch.no_grad():
                folded_logits(h, W, b)
    else:
        raise ValueError(case)
    return step


def timed(fn, repeats: int) -> list[float]:
    fn()                                                                   # warm-up
    out = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t0) * 1e3)
    return out


def top_ops(fn) -> tuple[float, list]:
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        fn()
    ev = [(e.key, e.self_cpu_time_total / 1e3) for e in prof.key_averages()]
    total = sum(ms for _, ms in ev)
    ev.sort(key=lambda x: -x[1])
    return total, [{"op": k, "self_ms": round(ms, 2), "share": round(ms / total, 3)} for k, ms in ev[:TOP]]


def run_case(a) -> dict:
    torch.set_num_threads(a.threads)
    rows, lens = load(a.table)
    torch.manual_seed(0)
    cls = FewerPassesHead if a.case.endswith("_fewer") else KASHead
    head = cls(rows, lens, a.width, KASCodec.onehot8192())                  # production defaults: onehot8192, tok_dropout 0.05
    g = torch.Generator().manual_seed(2)
    h = torch.randn(a.positions, a.width, generator=g)
    y = torch.randint(0, len(rows), (a.positions,), generator=g)
    res = {"case": a.case, "width": a.width, "positions": a.positions}
    if a.case == "fewer_parity":                                           # the proposal against KASHead, same weights and mask
        with torch.no_grad():                                              # off the init values (unigram 0, beta 1), so every term counts
            head.beta.copy_(1 + 0.3 * torch.randn_like(head.beta))
            head.unigram.copy_(torch.randn_like(head.unigram))
            head.tok_u.mul_(50.0)
        torch.manual_seed(0)
        other = FewerPassesHead(rows, lens, a.width, KASCodec.onehot8192())
        other.load_state_dict(head.state_dict())
        out = {}
        for m in (head, other):
            m.train()
            with m.step(torch.Generator().manual_seed(1)):
                hh = h.clone().requires_grad_(True)
                z = m(hh)
                F.cross_entropy(z, y).backward()
            out[m is other] = (z.detach(), {n: p.grad for n, p in m.named_parameters()} | {"h": hh.grad})

        def rel(x, r):
            return float((x.double() - r.double()).abs().max() / r.double().abs().max())
        (z0, g0), (z1, g1) = out[False], out[True]
        res.update(logits_rel=rel(z1, z0), grad_rel={n: rel(g1[n], g0[n]) for n in g0})
        return res
    if a.case == "identity":                                               # the head's byte-score contraction with G = I(256)
        with torch.no_grad():
            ps = (h @ head.W_out).reshape(-1, head.codec.C, MAX_POS)
            G = head.codec.G.float()
            ein = timed(lambda: torch.einsum("ncp,bc->npb", ps, G).contiguous(), a.repeats)
            tra = timed(lambda: ps.transpose(1, 2).contiguous(), a.repeats)
            same = torch.equal(torch.einsum("ncp,bc->npb", ps, G), ps.transpose(1, 2))
        res.update(einsum_ms=round(statistics.median(ein), 3), transpose_ms=round(statistics.median(tra), 3), bitwise_equal=same)
        return res
    step = make_step(a.case, head, h, y)
    before = peak_mib()
    ms = timed(step, a.repeats)
    res.update(median_ms=round(statistics.median(ms), 2), min_ms=round(min(ms), 2), max_ms=round(max(ms), 2),
               peak_extra_mib=round(peak_mib() - before, 1))
    total, ops = top_ops(step)
    res.update(profiled_self_ms=round(total, 2), top_ops=ops)
    return res


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--table", default=os.environ.get("V5_KAS_TABLE", ""))
    p.add_argument("--width", type=int, default=int(os.environ.get("V5_KAS_WIDTH", "") or 512))
    p.add_argument("--positions", default="256,1024")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--case", default="")
    p.add_argument("--json", default="")
    a = p.parse_args(argv)
    if not a.table:
        sys.exit("set V5_KAS_TABLE (or --table) to the lab's teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz")
    if a.case:
        a.positions = int(a.positions)
        print(json.dumps(run_case(a)))
        return 0
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {**os.environ, "PYTHONPATH": root + os.pathsep + os.environ.get("PYTHONPATH", "")}
    cases = []
    for n in [int(x) for x in a.positions.split(",")]:
        for case in CASES:
            cmd = [sys.executable, "-B", os.path.abspath(__file__), "--case", case, "--table", a.table, "--width", str(a.width),
                   "--positions", str(n), "--threads", str(a.threads), "--repeats", str(a.repeats)]
            out = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=root)
            if out.returncode:
                sys.exit(f"{case} N={n} failed:\n{out.stderr[-2000:]}")
            cases.append(json.loads(out.stdout.strip().splitlines()[-1]))
            print(json.dumps(cases[-1]), flush=True)
    with open(a.table, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    report = {"what": "KAS head CPU profile, onehot8192, full p1536 vocabulary", "table": os.path.basename(a.table), "table_sha256": sha,
              "torch": torch.__version__, "python": platform.python_version(), "device": "cpu", "threads": a.threads,
              "repeats": a.repeats, "width": a.width,
              "command": "V5_KAS_TABLE=<lab>/teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz PYTHONPATH=. python tests/profile_kas_head.py "
                         f"--width {a.width} --positions {a.positions} --threads {a.threads} --repeats {a.repeats}",
              "cases": cases}
    if a.json:
        with open(a.json, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
