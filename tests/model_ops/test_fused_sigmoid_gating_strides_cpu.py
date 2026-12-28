# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What the fused_sigmoid_gating wrapper gives its kernel for views of the gate
and beta. No GPU: the kernel is replaced by a recorder.

The kernel finds token j of all batch rows at j * stride_a_token in `a`, with the
values of one token dense, and `b` alike. A view that fits is not copied.
"""

from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from aiter_stub import atom_under_stubs

KERNEL = "fused_sigmoid_gating_delta_rule_update_kernel"
HV, D = 3, 8
N = 4
TRITON = SimpleNamespace(
    next_power_of_2=lambda n: 1 << (n - 1).bit_length(),
    cdiv=lambda a, b: -(-a // b),
)
# Cuts of 24 rows of tokens. Uneven: no single token stride fits all batch rows.
WITH_CU_SEQLENS = {
    "varlen": lambda x: x[None, :12],
    "varlen_2d": lambda x: x[:12],
}
EVEN = {
    "batch": lambda x: x[:12].unflatten(0, (N, 3)),
    "rows_of_1": lambda x: x[:20].unflatten(0, (N, 5))[:, :1],
    "tokens_first": lambda x: x[:20].unflatten(0, (5, N))[:1].transpose(0, 1),
}
UNEVEN = {
    "rows_of_3": lambda x: x[:20].unflatten(0, (N, 5))[:, :3],
    "every_2nd_row": lambda x: x[:24].unflatten(0, (2 * N, 3))[::2],
}
CUTS = WITH_CU_SEQLENS | EVEN | UNEVEN


def _views(cut, columns, is_kda):
    """A gate and a beta: packed, columns of a wider tensor, or with gaps."""
    step = 2 if columns == "gaps" else 1
    gate_size = HV * D if is_kda else HV
    if columns == "packed":
        gate = torch.arange(24 * gate_size).view(24, -1)
        beta = torch.arange(24 * HV).view(24, -1)
    else:
        fused = torch.arange(24 * 4 * HV * D).view(24, -1)
        gate, beta = fused[:, : step * gate_size], fused[:, -step * HV :]
    gate, beta = CUTS[cut](gate), CUTS[cut](beta)[..., ::step]
    if is_kda:
        return gate.unflatten(-1, (HV, step * D))[..., :D], beta
    return gate[..., ::step], beta


def _launch(a, b, is_kda, batch, cu_seqlens):
    """The arguments the wrapper gives the kernel."""
    given = {}
    q, k, v = torch.zeros(3, *batch, HV, D)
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
                initial_state=torch.zeros(N, HV, D, D),
                cu_seqlens=cu_seqlens,
                is_kda=is_kda,
            )
    return given


@pytest.mark.parametrize("columns", ["packed", "columns", "gaps"])
@pytest.mark.parametrize("cut", CUTS)
@pytest.mark.parametrize("is_kda", [True, False], ids=["kda", "gdn"])
def test_kernel_gets_every_token_at_its_stride(is_kda, cut, columns):
    a, b = _views(cut, columns, is_kda)
    if cut in WITH_CU_SEQLENS:
        batch, cu_seqlens = (1, 12), torch.tensor([0, 4, 5, 8, 12])
    else:
        batch, cu_seqlens = b.shape[:2], None

    given = _launch(a, b, is_kda, batch, cu_seqlens)

    assert (given["B"], given["T"], given["N"]) == (*batch, N)
    for name, view, dense in (("a", a, (D, 1) if is_kda else (1,)), ("b", b, (1,))):
        passed, stride = given[name], given[f"stride_{name}_token"]
        tokens = view.reshape(-1, *view.shape[-len(dense) :])
        read = passed.as_strided(tokens.shape, (stride, *dense))
        assert torch.equal(read, tokens), f"{name} is not at its token stride"
        shared = passed.data_ptr() == view.data_ptr()
        assert shared == (cut not in UNEVEN and columns != "gaps"), f"copy of {name}"
        if shared and cut in WITH_CU_SEQLENS:
            assert passed is view, f"{name} needs no new view"


def test_cu_seqlens_takes_one_batch_row():
    a, b = _views("batch", "packed", True)
    with pytest.raises(ValueError, match="batch size"):
        _launch(a, b, True, (N, 3), torch.tensor([0, 1, 2, 3]))
