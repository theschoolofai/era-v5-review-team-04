"""CPU forward, backward, dropout and dtype gates against dense references."""
import json

import numpy as np
import torch

from v5.model.embedding_head import KASCodec, KASHead, KASInput, init_unigram_from_counts

def table(V, rng):
    L = rng.integers(1, 33, size=V); rows = np.zeros((V, 32), dtype=np.uint8)
    for i, l in enumerate(L): rows[i, :l] = rng.integers(0, 256, size=l)
    return torch.from_numpy(rows), torch.from_numpy(L)


def test_embedding_head():
    torch.manual_seed(0)
    rng = np.random.default_rng(0); V, W = 300, 64
    rows, lens = table(V, rng)
    codec = KASCodec.onehot8192(); print("codec D", codec.D)
    inp = KASInput(rows, lens, W, codec); head = KASHead(rows, lens, W, codec)
    res = {}
    # ---- gate 1: forward vs dense reference
    ids = torch.randint(0, V, (3, 17))
    codes = codec.codes(rows[ids.reshape(-1)], lens[ids.reshape(-1)]).float()                 # [N, D] dense reference codes
    ref_emb = codes @ inp.projection.weight.t()
    out = inp(ids).reshape(-1, W)
    res["input_fwd_maxerr"] = float((out - ref_emb).detach().abs().max())
    h = torch.randn(11, W)
    pos = codec.positions(rows, lens).float().reshape(V, -1)                                   # [V, D] occupancy in position basis (head does not rotate by Phi)
    head.eval()
    ref_scores = (h @ head.W_out) @ pos.t()
    ref_logits = ref_scores * head.beta[lens] + head.unigram + (h @ head.tok_c.t()) @ head.tok_u.t()
    res["head_fwd_maxerr"] = float((head(h) - ref_logits).detach().abs().max())
    # ---- gate 2: backward vs reference (autograd through reference graph)
    head.train(); inp.train()
    with head.step():                                                                            # mask fixed for the comparison
        mask = head._row_mask.clone()
        ids2 = torch.randint(0, V, (5,)); y = torch.randint(0, V, (11,))
        h1 = h.clone().requires_grad_(True)
        l1 = torch.nn.functional.cross_entropy(head(h1), y); l1.backward(); g1 = [p.grad.clone() for p in head.parameters()]; gh1 = h1.grad.clone()
        for p in head.parameters(): p.grad = None
        h2 = h.clone().requires_grad_(True)
        sc = (h2 @ head.W_out) @ pos.t(); lg = sc * head.beta[lens] + head.unigram + (h2 @ head.tok_c.t()) @ (head.tok_u * mask).t()
        l2 = torch.nn.functional.cross_entropy(lg, y); l2.backward(); g2 = [p.grad.clone() for p in head.parameters()]; gh2 = h2.grad.clone()
    res["head_bwd_param_maxrel"] = max(float((a - b).abs().max() / (b.abs().max() + 1e-12)) for a, b in zip(g1, g2))
    res["head_bwd_h_maxrel"] = float((gh1 - gh2).abs().max() / (gh2.abs().max() + 1e-12))
    for p in head.parameters(): p.grad = None
    e = inp(ids2); (e ** 2).sum().backward(); g_in = inp.projection.weight.grad.clone(); inp.projection.weight.grad = None
    codes2 = codec.codes(rows[ids2], lens[ids2]).float(); (((codes2 @ inp.projection.weight.t()) ** 2).sum()).backward()
    res["input_bwd_maxrel"] = float((g_in - inp.projection.weight.grad).abs().max() / (inp.projection.weight.grad.abs().max() + 1e-12))
    # ---- gate 3: every parameter has a gradient (head and input)
    for p in head.parameters(): p.grad = None
    with head.step(): torch.nn.functional.cross_entropy(head(h), y).backward()
    res["head_params_without_grad"] = [n for n, p in head.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0.0]
    res["input_params_without_grad"] = [n for n, p in inp.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0.0]
    # ---- gate 4: init statistics at step 0
    with torch.no_grad():
        res["input_out_rms"] = float(inp(torch.randint(0, V, (4000,))).pow(2).mean().sqrt())
        res["head_logit_std"] = float(head.eval()(torch.randn(512, W)).std())
    # ---- dropout rules: needs begin_step; mask shared by chunks; inverted scaling; eval/p=0 no mask
    head.train(); raised = False
    try: head(h)
    except RuntimeError: raised = True
    res["train_without_begin_step_raises"] = raised
    head.begin_step(); m = head._row_mask; res["mask_values"] = sorted(set(float(x) for x in m.unique())); res["mask_mean"] = float(m.mean())
    a = head(h); b = head(h); res["same_mask_same_output"] = bool(torch.equal(a, b)); head.end_step()
    head.eval(); head.begin_step(); res["eval_has_no_mask"] = head._row_mask is None
    # ---- unigram init
    counts = torch.randint(0, 1000, (V,)); init_unigram_from_counts(head, counts); res["unigram_mean_abs"] = float(head.unigram.detach().mean().abs())
    # ---- dtype guard: codec stays float64 after model.to(bf16)
    mod = torch.nn.ModuleDict({"i": inp, "c": codec}); mod.to(torch.bfloat16); res["codec_dtype_after_bf16"] = str(codec.G.dtype)
    print(json.dumps(res, indent=1))
    ok = (res["input_fwd_maxerr"] < 1e-4 and res["head_fwd_maxerr"] < 1e-3 and res["head_bwd_param_maxrel"] < 1e-4 and res["head_bwd_h_maxrel"] < 1e-4
          and res["input_bwd_maxrel"] < 1e-4 and not res["head_params_without_grad"] and not res["input_params_without_grad"]
          and res["train_without_begin_step_raises"] and res["same_mask_same_output"] and res["eval_has_no_mask"] and res["codec_dtype_after_bf16"] == "torch.float64")
    assert ok, res
    print("GATES_PASS")


if __name__ == "__main__":
    test_embedding_head()
