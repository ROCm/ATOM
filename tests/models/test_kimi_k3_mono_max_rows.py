# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Kimi-K3 mono at 16 rows.

A bs=2 x MTP7 verify is 16 rows. Under a cap of 8 every such step, and the
bs=2 CUDA graph's warmup and capture, would be declined back to the production
path; at the shipped cap of 16 they run on the kernels. These tests pin what
the routing wrapper decides at each cap (the cap is patched here). That the
runner's buffers follow the cap, and the kernels' own arithmetic for the wider
build, are in tests/gpu/models/test_kimi_k3_mono_max_rows.py: importing the
runner and its kernel modules needs FlyDSL and aiter.
"""

import logging
from types import SimpleNamespace

import torch

from atom.models.kimi_k3.mono import plan


def _metadata(requests: int, qlen: int):
    return SimpleNamespace(
        spec_sequence_masks=object(),
        num_prefills=0,
        num_decodes=0,
        num_spec_decodes=requests,
        num_actual_tokens=requests * qlen,
        spec_state_indices_tensor=torch.zeros(requests, qlen, dtype=torch.int32),
        num_accepted_tokens=torch.ones(requests, dtype=torch.int32),
        replayssm=False,
        has_state_fork=False,
    )


def _wrapper(monkeypatch, cap: int, requests: int, qlen: int):
    """The routing wrapper over a stub model, in a decode step of that shape."""
    from atom.models.kimi_k3.mono import dispatch

    monkeypatch.setattr(plan, "MAX_ROWS", cap)
    context = SimpleNamespace(
        context=SimpleNamespace(is_prefill=False),
        ubatch_slices=None,
        attn_metadata=SimpleNamespace(kda_metadata=_metadata(requests, qlen)),
    )
    monkeypatch.setattr(dispatch, "get_forward_context", lambda: context)
    return dispatch.MonoDecodeModel(torch.nn.Identity()), torch.zeros(requests * qlen)


def test_the_bs2_step_is_routed_only_at_cap_16(monkeypatch):
    for cap, qlen_served in ((8, None), (16, 8)):
        wrapper, ids = _wrapper(monkeypatch, cap, requests=2, qlen=8)
        assert wrapper._qlen(ids, None, None) == qlen_served


def test_a_declined_width_is_logged_once_per_distinct_row_count(monkeypatch, caplog):
    """So N log lines name N different row counts, not N declined steps."""
    wrapper, ids = _wrapper(monkeypatch, 8, requests=2, qlen=8)
    with caplog.at_level(logging.INFO, logger="atom"):
        for _ in range(5):
            wrapper._qlen(ids, None, None)
    lines = [
        r.getMessage() for r in caplog.records if "declined a step" in r.getMessage()
    ]
    assert lines == ["Kimi-K3 mono decode declined a step: 16 rows > the 8-row buffers"]
