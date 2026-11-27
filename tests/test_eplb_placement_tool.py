# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# tools/eplb_placement_from_counts.py: the per-step samples an emax placement is
# fitted on (all-decode global steps, summed over the DP ranks, scaled).

import importlib.util
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("torch")

TOOL = Path(__file__).resolve().parents[1] / "tools/eplb_placement_from_counts.py"


def _tool():
    try:
        spec = importlib.util.spec_from_file_location("eplb_tool", TOOL)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except ImportError as e:  # aiter/triton absent under bare non-GPU pytest
        pytest.skip(f"requires full atom import env: {e}")
    return mod


def _write_run(path, ranks=8, experts=4, layers=2):
    """Three global steps: all-decode (10 tokens a rank), one rank prefilling,
    all-decode (20 tokens a rank). Rank r routes r+1 rows to expert 1."""
    labels = [
        "decode[dp=[{}]]".format(",".join("10d" for _ in range(ranks))),
        "decode[dp=[{}]]".format(",".join(["7p"] + ["10d"] * (ranks - 1))),
        "decode[dp=[{}]]".format(",".join("20d" for _ in range(ranks))),
    ]
    for r in range(ranks):
        own = [lab.replace("d", "d*", 1) if r == 0 else lab for lab in labels]
        counts = np.zeros((3, layers, experts), np.int16)
        counts[:, 1, 1] = r + 1
        np.savez(path / f"dp{r}_100{r}_00000.npz", counts=counts, label=np.array(own))


def test_samples_are_all_decode_steps_summed_and_scaled(tmp_path):
    tool = _tool()
    _write_run(tmp_path)
    s = tool.decode_step_samples(
        [str(tmp_path)], num_layers=2, tokens=160, max_samples=8
    )
    assert s.shape == (2, 2, 4)  # the prefill step is dropped
    # Sum over ranks of r+1 rows = 36; scaled by 160 tokens / (8 x 10) and / (8 x 20).
    assert s[0, 1, 1] == pytest.approx(36 * 2.0)
    assert s[1, 1, 1] == pytest.approx(36 * 1.0)
    assert s[:, 0].sum() == 0
