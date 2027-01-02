# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Row strides that the Lumen cross-entropy hands to its kernels, without aiter."""

import importlib
import sys
import types

import pytest
import torch

AITER_NAMES = {
    "aiter.ops.triton._triton_kernels.cross_entropy": (
        "_ce_fused_loss_grad_kernel",
        "_ce_local_softmax_stats_kernel",
    ),
    "aiter.ops.triton.cross_entropy": (
        "cross_entropy_backward",
        "cross_entropy_forward",
        "cross_entropy_forward_chunked",
    ),
}


@pytest.fixture
def cross_entropy(monkeypatch):
    for module_name, names in AITER_NAMES.items():
        module = types.ModuleType(module_name)
        for name in names:
            setattr(module, name, None)
        monkeypatch.setitem(sys.modules, module_name, module)
    # The entry made by the import below is removed again after the test.
    module_name = "atomrl.lumen.ops.cross_entropy"
    monkeypatch.setitem(sys.modules, module_name, None)
    del sys.modules[module_name]
    return importlib.import_module(module_name)


@pytest.mark.parametrize("use_sdma", [False, True])
def test_size_one_axis_gets_packed_row_strides(cross_entropy, monkeypatch, use_sdma):
    seq_len, vocab = 8, 16
    seen = {}

    def forward(logits, target, *args, **kwargs):
        seen["strides"] = (logits.stride(-2), target.stride(-1))
        seen["target"] = target.flatten().tolist()
        seen["same_memory"] = logits.data_ptr() == rows.data_ptr()
        return logits.new_zeros(seq_len, 1), logits

    name = "_cross_entropy_forward_sdma" if use_sdma else "_aiter_ce_forward"
    monkeypatch.setattr(cross_entropy, name, forward)

    # One row of tokens, and logits with a size-1 middle axis.
    rows = torch.randn(1, seq_len, vocab)
    logits = rows.transpose(0, 1)
    tokens = torch.arange(seq_len + 1).unsqueeze(0)
    target = tokens[:, 1:].transpose(0, 1).contiguous()
    assert logits.is_contiguous() and target.is_contiguous()
    assert (logits.stride(-2), target.stride(-1)) == (seq_len * vocab, seq_len + 1)

    group = object() if use_sdma else None
    loss = cross_entropy.parallel_cross_entropy(
        logits, target, 0.0, False, group, -100, False, use_sdma
    )

    assert loss.shape == (seq_len, 1)
    assert seen["strides"] == (vocab, 1)
    assert seen["target"] == list(range(1, seq_len + 1))
    assert seen["same_memory"]
