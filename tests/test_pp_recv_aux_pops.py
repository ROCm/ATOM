# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The PP receive's pops belong to the NCCL receive alone.

`run_model` receives a downstream stage's tensors over HIP IPC (which hands
the aux block back itself) or NCCL (whose payload carries the top-k and the
aux block, popped right after). A trace-only timing block once took those
pops under its own `if`: with ATOM_REQ_TRACE on, the IPC path's aux block was
overwritten with None (PPAuxRelay: "expected aux rows ... got none"), and with
it off the NCCL path skipped them."""

import ast
import re
from pathlib import Path

_SRC = Path(__file__).parents[1] / "atom" / "model_engine" / "model_runner.py"


def _lines():
    """`ModelRunner.run_model`'s source lines, read without importing it."""
    text = _SRC.read_text()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.ClassDef) and node.name == "ModelRunner":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "run_model":
                    seg = text.splitlines()[item.lineno - 1 : item.end_lineno]
                    return seg
    raise AssertionError("ModelRunner.run_model not found")


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def test_recv_pops_sit_in_the_nccl_branch():
    lines = _lines()
    (nccl,) = [i for i, l in enumerate(lines) if "= recv_intermediate_tensors()" in l]
    body = _indent(lines[nccl])
    assert lines[nccl - 1].strip() == "else:"
    for key in ('"sparse_kv_indices"', "PP_AUX_KEY"):
        (pop,) = [
            i
            for i, l in enumerate(lines)
            if re.search(r"tensors\.pop\(", l) and key in (l + lines[i + 1])
        ]
        assert pop > nccl
        # Every line between the receive and the pop is in that branch.
        for line in lines[nccl + 1 : pop + 1]:
            if line.strip():
                assert _indent(line) >= body, line


def test_recv_timing_is_outside_both_branches():
    lines = _lines()
    (timing,) = [i for i, l in enumerate(lines) if "self._rt_recv_ms = (" in l]
    (guard,) = [i for i in range(timing, 0, -1) if lines[i].strip() == "if rt_recv:"][
        :1
    ]
    (ipc,) = [i for i, l in enumerate(lines) if "if self._pp_ipc:" in l]
    assert _indent(lines[guard]) == _indent(lines[ipc])
