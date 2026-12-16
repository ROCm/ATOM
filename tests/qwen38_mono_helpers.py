# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The Qwen3.8-Flash-Next mono step as both halves of its tests see it (the
forward context of a verify step and the QSA metadata of a drafter step):
tests/test_qwen38_mono.py and tests/gpu/test_qwen38_mono.py."""

from types import SimpleNamespace

import torch


def _fwd(batch=2, spec=4, prefill=False, replayssm=False, decodes=0, idx_rows=None):
    gdn = SimpleNamespace(
        replayssm=replayssm,
        num_prefills=0,
        num_decodes=decodes,
        num_spec_decodes=batch,
        spec_state_indices_tensor=torch.zeros(
            idx_rows or batch, spec, dtype=torch.int32
        ),
    )
    md = SimpleNamespace(gdn_metadata=gdn, image_mask=None)
    return SimpleNamespace(
        context=SimpleNamespace(is_prefill=prefill),
        ubatch_slices=None,
        attn_metadata=md,
    )


def _qsa(requests):
    return SimpleNamespace(block_tables=torch.zeros(requests, 4096, dtype=torch.int32))
