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


STEPS = {
    "a verify": {},
    "a dummy step": {"is_dummy_run": True},
    "a mixed step": {"total_seqs_num": 3},
    "a decode without drafts": {"num_spec_step": 0},
}


ON_DEVICE = "a verify, its counts on the device"


@pytest.mark.parametrize(
    "what", [*STEPS, ON_DEVICE, "a state fork", "another indexer", "off"]
)
def test_a_step_takes_the_one_launch_only_as_a_verify_alone(gdn, what):
    """ATOM_DECODE_TAIL_ONE_LAUNCH: the staging, the KV indices, the token tables and
    the tail all ask `_takes_tail_one`, and the counts go up with the metadata on the
    steps it takes and on no other, whose graphs find them by a copy of their own; nor
    where the device has them already and the host's may be an older step's."""
    builder = object.__new__(gdn.GDNAttentionMetadataBuilder)
    builder._counts_on_device = lambda: what == ON_DEVICE
    builder._tail_one = what != "off"
    builder.use_spec_decode = builder.replayssm = True
    builder._has_state_fork = what == "a state fork"
    builder.indexes_by_token_table = what != "another indexer"
    builder.prepare_state_indices = lambda batch, with_spec: None
    staged = SimpleNamespace(np=torch.full((4,), -9, dtype=torch.int32).numpy())
    others = ("spec_state_indices", "non_spec_state_indices")
    buffers = {name: name for name in (*others, "non_spec_state_indices_in")}
    builder.model_runner = SimpleNamespace(
        forward_vars={**buffers, "staged_accepted_tokens": staged},
        tokenID_processor=SimpleNamespace(num_bonus=torch.tensor([3, 0]).numpy()),
    )
    batch = SimpleNamespace(
        **{
            "is_dummy_run": False,
            "total_seqs_num": 2,
            "total_seqs_num_decode": 2,
            "num_spec_step": 3,
            **STEPS.get(what, {}),
        }
    )
    counts = {}
    group = SimpleNamespace(set_count=lambda buffer, n: counts.update({id(buffer): n}))
    assert builder._takes_tail_one(batch) is (what in ("a verify", ON_DEVICE))
    builder._stage_decode_state_indices(batch, 4, group)
    goes_up = what == "a verify"
    if what == "off":
        assert id(staged) not in counts
    else:
        assert counts[id(staged)] == (4 if goes_up else None)
    # the last step's accepted drafts and the token behind them; 1 on the pad rows
    assert staged.np.tolist() == ([4, 1, 1, 1] if goes_up else [-9] * 4)


@pytest.mark.parametrize("on_device", [False, True])
def test_the_one_launch_reads_the_counts_where_they_are(gdn, monkeypatch, on_device):
    """In the step's upload, or where a launch behind it has stored them."""
    launched = []

    class Launch:
        def __getitem__(self, grid):
            return lambda *args, **shape: launched.append((grid, args))

    monkeypatch.setattr(gdn, "_decode_tail_launch", Launch())
    builder = object.__new__(gdn.GDNAttentionMetadataBuilder)
    builder._counts_on_device = lambda: on_device
    builder.max_bs, builder.replayssm = 4, False
    builder.replayssm_max_query_len = builder.replayssm_cache_len = 0
    builder.spec_sequence_masks = torch.ones(4, dtype=torch.bool)
    builder.spec_query_start_loc = torch.zeros(5, dtype=torch.int32)
    builder.num_accepted_tokens = torch.ones(4, dtype=torch.int32)
    uploaded, slots, owners = (
        SimpleNamespace(gpu=torch.zeros(4, dtype=torch.int32)) for _ in range(3)
    )
    builder.model_runner = SimpleNamespace(
        forward_vars={
            "staged_accepted_tokens": uploaded,
            "batch_id_per_q_token": owners,
            "non_spec_state_indices": slots,
        }
    )
    tables = torch.zeros(4, 2, dtype=torch.int32)
    attn_metadata = SimpleNamespace(token_block_tables=tables, block_tables=tables[:1])
    metadata = SimpleNamespace(spec_query_start_loc=torch.zeros(5, dtype=torch.int32))
    builder._spec_decode_tail(metadata, 1, attn_metadata)
    ((grid, args),) = launched
    assert grid == (5,)  # the tail and a program a token
    source, target = args[3], args[4]
    assert target is builder.num_accepted_tokens
    assert source is (target if on_device else uploaded.gpu)


@pytest.mark.parametrize("one", [True, False])
def test_the_counts_go_up_once(gdn, one):
    builder = object.__new__(gdn.GDNAttentionMetadataBuilder)
    builder._fused_spec_tail = builder.use_spec_decode = builder._tail_one = True
    builder._has_state_fork, builder.replayssm = False, False
    builder.indexes_by_token_table, builder.num_spec = one, 3
    copied, tails = [], []
    builder.prepare_num_accepted_tokens = lambda batch: copied.append(batch)
    builder._spec_decode_tail = lambda *a: tails.append(len(a))
    builder.spec_token_indx = builder.non_spec_token_indx = torch.zeros(16)
    builder.spec_sequence_masks = torch.ones(4, dtype=torch.bool)
    builder.num_accepted_tokens = torch.ones(4, dtype=torch.int32)
    indices = SimpleNamespace(gpu=torch.zeros(4, 4, dtype=torch.int32))
    builder.model_runner = SimpleNamespace(
        forward_vars={
            "spec_state_indices": indices,
            "non_spec_state_indices": indices,
            "non_spec_state_indices_in": indices,
        }
    )
    batch = SimpleNamespace(
        is_dummy_run=False,
        total_seqs_num=2,
        total_seqs_num_decode=2,
        total_seqs_num_prefill=0,
        total_tokens_num=8,
        total_tokens_num_decode=8,
        total_tokens_num_prefill=0,
        num_spec_step=3,
    )
    attn_metadata = SimpleNamespace(cu_seqlens_q=torch.tensor([0, 4, 8]))
    builder._attach_gdn_decode_metadata(
        batch, attn_metadata, prepare_block_tables=False
    )
    assert len(copied) == (not one) and tails == [3 if one else 2]
