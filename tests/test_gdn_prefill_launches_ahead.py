# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_GDN_PREFILL_NO_WAIT: a prefill's GDN metadata names its query offsets on the
host too, so that a kernel wrapper which plans from them reads nothing back from the
device. (The cursors it parks: tests/test_gdn_state_relocation.py.)"""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def gdn():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.attentions.gdn_attn")


@pytest.mark.parametrize("lengths", [[3, 2], [128], [1, 1, 1, 61], [4096, 7]])
@pytest.mark.parametrize("no_wait", [None, "0", "1"])
def test_the_host_offsets_are_the_published_ones(gdn, monkeypatch, lengths, no_wait):
    if no_wait is None:
        monkeypatch.delenv("ATOM_GDN_PREFILL_NO_WAIT", raising=False)
    else:
        monkeypatch.setenv("ATOM_GDN_PREFILL_NO_WAIT", no_wait)
    monkeypatch.setattr(
        gdn, "compute_causal_conv1d_metadata", lambda *a, **k: (None, None, None)
    )
    builder = object.__new__(gdn.GDNAttentionMetadataBuilder)
    slots = SimpleNamespace(gpu=torch.arange(8))
    builder.__dict__.update(
        model_runner=SimpleNamespace(
            forward_vars={
                "non_spec_state_indices": slots,
                "non_spec_state_indices_in": slots,
            }
        ),
        use_spec_decode=True,  # a drafting server's prefill, as a P/D producer's
        device="cpu",
        _has_state_fork=False,
        replayssm=False,
    )
    total = sum(lengths)
    batch = SimpleNamespace(
        total_seqs_num=len(lengths),
        total_seqs_num_decode=0,
        total_seqs_num_prefill=len(lengths),
        total_tokens_num=total,
        total_tokens_num_decode=0,
        total_tokens_num_prefill=total,
        num_scheduled_tokens=lengths,
    )
    ends = torch.tensor([0, *lengths]).cumsum(0).tolist()
    # Published out to two padding requests, which are zero long.
    published = torch.tensor([*ends, total, total], dtype=torch.int32)
    metadata = builder.prepare_gdn_metadata(
        batch,
        SimpleNamespace(cu_seqlens_q=published, num_cached_tokens=None),
        is_prefill=True,
        prepare_block_tables=False,
    )
    assert metadata.non_spec_query_start_loc.tolist() == ends
    host = metadata.non_spec_query_start_loc_cpu
    if no_wait != "1":
        assert host is None
        return
    assert host.device.type == "cpu" and host.dtype == published.dtype
    assert host.tolist() == ends
