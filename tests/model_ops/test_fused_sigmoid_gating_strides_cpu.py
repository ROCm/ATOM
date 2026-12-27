# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""fused_sigmoid_gating reads views of the gate and beta at the right addresses.

No GPU: the wrapper runs with a stand-in for the kernel, and the kernel's own
start address lines are evaluated for the tensors and strides it was given.
"""

import ast
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from aiter_stub import atom_under_stubs

KERNEL = "fused_sigmoid_gating_delta_rule_update_kernel"
SOURCE = (
    Path(__file__).resolve().parents[2]
    / "atom/model_ops/fla_ops/fused_sigmoid_gating.py"
)
HV, D = 3, 8
LENS = [4, 1, 3, 4]
T = sum(LENS)
BETA_COL = 4 * HV * D
TRITON = SimpleNamespace(
    next_power_of_2=lambda n: 1 << (n - 1).bit_length(),
    cdiv=lambda a, b: -(-a // b),
)


def _start_addresses():
    """The kernel's p_a for GDN, its p_a for KDA, and its p_b."""
    found = [
        node
        for node in ast.walk(ast.parse(SOURCE.read_text(encoding="utf-8")))
        if isinstance(node, ast.Assign)
        and getattr(node.targets[0], "id", None) in ("p_a", "p_b")
    ]
    found.sort(key=lambda node: node.lineno)
    assert [node.targets[0].id for node in found] == ["p_a", "p_a", "p_b"]
    return [compile(ast.Expression(n.value), str(SOURCE), "eval") for n in found]


def _launch(a, b, is_kda):
    """The arguments the wrapper gives the kernel."""
    given = {}
    q, k, v = torch.zeros(3, 1, T, HV, D)
    with atom_under_stubs() as load:
        module = load("atom.model_ops.fla_ops.fused_sigmoid_gating")
        with (
            patch.object(module, "triton", TRITON),
            patch.object(module, KERNEL, defaultdict(lambda: given.update)),
        ):
            module.fused_sigmoid_gating_delta_rule_update(
                torch.zeros(HV),
                a,
                b,
                torch.zeros(HV * D if is_kda else HV),
                q,
                k,
                v,
                initial_state=torch.zeros(len(LENS), HV, D, D),
                cu_seqlens=torch.tensor([0] + LENS).cumsum(0),
                is_kda=is_kda,
            )
    return given


@pytest.mark.parametrize("gap", ["no_gap", "gate_gap", "beta_gap"])
@pytest.mark.parametrize("is_kda", [True, False], ids=["kda", "gdn"])
def test_views_are_read_at_their_own_addresses(is_kda, gap):
    gate_step, beta_step = 1 + (gap == "gate_gap"), 1 + (gap == "beta_gap")
    fused = torch.arange(T * (BETA_COL + 2 * HV)).view(T, -1)
    if is_kda:
        a = fused[:, BETA_COL - gate_step * HV * D : BETA_COL]
        a = a.view(1, T, HV, gate_step * D)[..., :D]
    else:
        a = fused[:, : gate_step * HV : gate_step].unsqueeze(0)
    b = fused[:, BETA_COL : BETA_COL + beta_step * HV : beta_step].unsqueeze(0)

    given = _launch(a, b, is_kda)
    if gate_step == 1:
        assert given["a"] is a, "a gate with dense heads needs no copy"
    if beta_step == 1:
        assert given["b"] is b, "a beta with dense heads needs no copy"

    gdn_gate, kda_gate, beta = _start_addresses()
    for name, view, start in (
        ("a", a, kda_gate if is_kda else gdn_gate),
        ("b", b, beta),
    ):
        memory = given[name].new_empty(0).set_(given[name].untyped_storage())
        stride = given[f"stride_{name}_token"]
        bos = 0
        for length in LENS:
            for i_hv in range(HV):
                values = {
                    name: given[name].storage_offset(),
                    "bos": bos,
                    "i_hv": i_hv,
                    "HV": HV,
                    "K": D,
                    "o_k": torch.arange(D),
                    f"stride_{name}_token": stride,
                }
                p = eval(start, values)
                for i_t in range(length):
                    want = view[0, bos + i_t, i_hv]
                    got = memory[p + i_t * stride]
                    assert torch.equal(got, want), f"token {bos + i_t} of {name}"
            bos += length
