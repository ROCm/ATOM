# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_GDN_FUSED_SPEC_TAIL's routing, on the CPU: the builder takes the
switch only with spec decode, and a step takes the fused tail only as a pure
decode without a state fork. The tail's values are checked against the
separate launches in tests/gpu/model_ops/test_gdn_fused_spec_tail.py."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def gdn():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.attentions.gdn_attn")


@pytest.mark.parametrize(
    "switch, num_spec, fused",
    [("1", 3, True), ("1", 0, False), ("0", 3, False), (None, 3, False)],
)
def test_the_builder_takes_the_switch_only_with_spec_decode(
    gdn, monkeypatch, switch, num_spec, fused
):
    """Without spec decode the decode refreshes `non_spec_query_start_loc`,
    which the fused tail does not write."""
    if switch is None:
        monkeypatch.delenv("ATOM_GDN_FUSED_SPEC_TAIL", raising=False)
    else:
        monkeypatch.setenv("ATOM_GDN_FUSED_SPEC_TAIL", switch)
    builder = object.__new__(gdn.GDNAttentionMetadataBuilder)
    builder.max_bs, builder.device = 4, "cpu"
    builder.model_runner = SimpleNamespace(
        config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_next")),
        num_spec_tokens=num_spec,
        forward_vars={},
    )
    builder._init_gdn_state(builder.model_runner)
    assert builder._fused_spec_tail is fused


@pytest.mark.parametrize(
    "fork, prefills, fused",
    [(False, 0, True), (True, 0, False), (False, 1, False)],
)
def test_a_step_takes_the_fused_tail_only_as_a_pure_decode_without_a_fork(
    gdn, fork, prefills, fused
):
    builder = object.__new__(gdn.GDNAttentionMetadataBuilder)
    builder._fused_spec_tail = builder.use_spec_decode = True
    builder._has_state_fork = fork
    seen, tails = {}, []

    def prepare(batch, attn_metadata, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(spec_query_start_loc=attn_metadata.cu_seqlens_q)

    # Instance attributes over the methods: this builder only.
    builder.prepare_gdn_metadata = prepare
    builder._spec_decode_tail = lambda metadata, num_decodes: tails.append(num_decodes)
    builder.spec_sequence_masks = torch.ones(4, dtype=torch.bool)
    builder.spec_query_start_loc = torch.zeros(5, dtype=torch.int32)
    builder.num_accepted_tokens = torch.ones(4, dtype=torch.int32)
    batch = SimpleNamespace(total_seqs_num=2 + prefills, total_seqs_num_decode=2)
    attn_metadata = SimpleNamespace(
        cu_seqlens_q=torch.tensor([0, 5, 10, 11], dtype=torch.int32)
    )
    builder._attach_gdn_decode_metadata(
        batch, attn_metadata, prepare_block_tables=False
    )
    assert seen["fused_spec_tail"] is fused
    assert tails == ([2] if fused else [])
