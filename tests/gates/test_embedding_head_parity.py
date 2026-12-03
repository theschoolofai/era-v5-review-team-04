"""Gate against the public week2 lab2048 implementation and byte table."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from v5.model.embedding_head import KASCodec, KASHead, KASInput


def test_lab2048_parity(monkeypatch):
    checkout = os.environ.get("V5_LAB")
    if not checkout:
        pytest.skip("set V5_LAB to a public lab checkout for the lab2048 gate")
    lab_root = Path(checkout)
    harness = Path(os.environ.get("V5_LAB_HARNESS", lab_root / "teams/05-architecture/harness"))
    table = Path(os.environ.get("V5_TABLE", lab_root / "teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz"))
    if not (harness / "week2/kas_v2.py").is_file() or not table.is_file():
        pytest.fail("configured public lab harness or byte table is missing")
    monkeypatch.syspath_prepend(str(harness))
    from week2.kas_v2 import KASCodec as LabCodec, KASHead as LabHead, KASInput as LabInput

    with np.load(table, allow_pickle=False) as data:
        rows = torch.from_numpy(data["bytes"].copy())
        lengths = torch.from_numpy(data["lengths"].astype("int64"))
    lab = LabCodec()
    codec = KASCodec(lab.G, lab.Phi)
    torch.manual_seed(1)
    width = 128
    lab_in, lab_head = LabInput(rows, lengths, width, lab), LabHead(rows, lengths, width, lab)
    model_in = KASInput(rows, lengths, width, codec)
    model_head = KASHead(rows, lengths, width, codec)
    model_in.load_state_dict(lab_in.state_dict())
    model_head.load_state_dict(lab_head.state_dict())
    ids = torch.randint(0, len(rows), (4, 33))
    ids[0, 0] = len(rows) - 1
    hidden = torch.randn(40, width)
    with torch.no_grad():
        inputs = (lab_in.eval()(ids), model_in.eval()(ids))
        logits = (lab_head.eval()(hidden), model_head.eval()(hidden))
        errors = [float((a - b).abs().max()) for a, b in (inputs, logits)]
    assert errors[0] < 1e-6 and errors[1] < 1e-5, errors
    print(f"PARITY_PASS: input max diff {errors[0]:.3g}, head max diff {errors[1]:.3g}")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-s"]))
