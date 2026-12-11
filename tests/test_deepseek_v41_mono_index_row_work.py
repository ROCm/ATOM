# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Each row's TP work as the step's metadata launch writes it (the one decision
the indexer kernel reads: ``tp_work.row_work``) against the host reference
(``tp_plan.reference_work``), with no GPU: the launch runs under Triton's
interpreter in a child process. Needs Triton (skipped where it is not
installed, as in the CPU CI lane)."""

import importlib.util
import json
import os
import subprocess
import sys

import pytest

from atom.mono.dsa_indexer import tp_plan as tp

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("triton") is None, reason="Triton required"
)

_CHILD = """
import json, sys
from types import SimpleNamespace
import torch
from atom.mono.dsa_indexer import tp_plan as tp
from atom.mono.dsa_indexer.metadata import KMETA, write_step_meta

out = []
for world, rank, ratio, owners, positions in json.loads(sys.argv[1]):
    n = len(owners)
    step = SimpleNamespace(
        batch_ids=torch.tensor(owners, dtype=torch.int32),
        slots=torch.arange(n, dtype=torch.int32),
        positions=torch.tensor(positions, dtype=torch.int64),
        block_tables=torch.zeros(n, 8, dtype=torch.int32),
    )
    ix = {ratio: torch.zeros(n, tp.IX_WORDS, dtype=torch.int32)}
    write_step_meta(
        step,
        SimpleNamespace(window_size=512),
        SimpleNamespace(slot_rows=8192, ring_slots=4096),
        torch.empty(n, dtype=torch.int32),
        torch.empty(n, KMETA, dtype=torch.int32),
        {ratio: torch.zeros(768, 4, dtype=torch.int32)},
        (0, n),
        parallel_plans=False,
        ix_meta=ix,
        tp_world=world,
        tp_rank=rank,
    )
    out.append(ix[ratio].tolist())
print("IX " + json.dumps(out))
"""

LONG = 163839  # a 160K context's last position
# (owners, positions): a request's rows adjacent, -1 a pad row
STEPS = [
    ([0], [LONG]),  # one long request: split over the ranks
    ([0, 0, 0, 0, 0, 0], [LONG - 5 + i for i in range(6)]),  # a long verify
    ([0, 1, 2, 3], [8191, 40000, LONG, 511]),  # mixed, short first row
    ([0, 1, 2, 3, -1], [40000, 70000, LONG, 300000, 0]),  # long steps, a pad
    ([0, 0, 1, 1, 2, 2, -1, -1], [9000, 9001, 50000, 50001, 20000, 20001, 0, 0]),
    ([i for i in range(9)], [33000 + 1000 * i for i in range(9)]),  # many owned
    ([0, 1], [5000, 6000]),  # a short (local) step
]


def _cases():
    cases = []
    for world in (2, 4, 8):
        for ratio in (1, 2):
            for owners, positions in STEPS:
                for rank in sorted({0, world - 1}):
                    cases.append((world, rank, ratio, owners, positions))
    return cases


def _device_rows(cases):
    env = dict(os.environ, TRITON_INTERPRET="1")
    out = subprocess.run(
        [sys.executable, "-c", _CHILD, json.dumps(cases)],
        env=env,
        capture_output=True,
        check=False,
        text=True,
        timeout=1800,
    )
    lines = [x for x in out.stdout.splitlines() if x.startswith("IX ")]
    assert out.returncode == 0 and lines, out.stderr[-4000:]
    return json.loads(lines[-1][3:])


def test_metadata_row_work_is_the_reference():
    cases = _cases()
    for (world, rank, ratio, owners, positions), rows in zip(
        cases, _device_rows(cases)
    ):
        bounds = [(p + 1) // ratio if o >= 0 else 0 for o, p in zip(owners, positions)]
        want = tp.reference_work(bounds, owners, world, rank)
        for t, (row, ref) in enumerate(zip(rows, want)):
            assert (row[4], row[5], row[6]) == (ref.kind, ref.first, ref.count), (
                world,
                rank,
                ratio,
                owners,
                positions,
                t,
                row,
                ref,
            )
