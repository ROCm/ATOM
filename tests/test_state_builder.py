# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The PP agreement over per-request state checkpoints, with stages that hold
none of the state."""

from types import SimpleNamespace

import pytest
from aiter_stub import atom_without_aiter

from atom.model_engine.page_unit_checkpoint import PagedStateCheckpointSpec


@pytest.fixture(scope="module")
def runner_module():
    with atom_without_aiter() as load:
        yield load("atom.model_engine.model_runner")


def _pp(monkeypatch, runner_module, stages):
    """Stand in for the PP group: `all_gather_object` answers `stages`."""

    def gather(out, _mine, group=None):
        out[:] = stages

    monkeypatch.setattr(
        runner_module,
        "get_pp_group",
        lambda: SimpleNamespace(world_size=len(stages), cpu_group=None),
    )
    monkeypatch.setattr(runner_module.torch.distributed, "all_gather_object", gather)


def _pp_runner(runner_module, monkeypatch, page_unit_bytes=10):
    monkeypatch.setattr(
        runner_module, "published_page_unit_bytes", lambda builder: page_unit_bytes
    )
    ModelRunner = runner_module.ModelRunner
    runner = ModelRunner.__new__(ModelRunner)
    runner.attn_metadata_builder = SimpleNamespace()
    runner.config = SimpleNamespace(kv_transfer_config=None)
    return runner


def test_a_stage_holding_none_of_the_state_takes_the_joint_units_at_no_bytes(
    runner_module, monkeypatch
):
    _pp(monkeypatch, runner_module, [None, ("layout", 25, 10, 3)])
    runner = _pp_runner(runner_module, monkeypatch)
    spec = runner._agree_pipeline_checkpoint_spec(None)
    assert (spec.slot_bytes, spec.image_bytes) == (0, 0)
    assert (spec.units_per_checkpoint, spec.op_bytes) == (3, 25)
    holder = PagedStateCheckpointSpec(10, 25, "layout", image_bytes=25)
    joint = runner._agree_pipeline_checkpoint_spec(holder)
    assert joint.layout_id == spec.layout_id and joint.op_bytes == 25


def test_no_stage_holding_any_state_is_refused(runner_module, monkeypatch):
    _pp(monkeypatch, runner_module, [None, None])
    runner = _pp_runner(runner_module, monkeypatch)
    with pytest.raises(RuntimeError, match="none of the 2 PP stages"):
        runner._agree_pipeline_checkpoint_spec(None)


def test_a_stage_holding_none_is_refused_with_an_offload_state_tier(
    runner_module, monkeypatch
):
    """Every stage refuses alike: the tier keeps no 0-byte image."""
    _pp(monkeypatch, runner_module, [None, ("layout", 25, 10, 3)])
    runner = _pp_runner(runner_module, monkeypatch)
    # Kimi-K3 at PP2 with LMCache offload: the one tier that spans PP stages.
    runner.config = SimpleNamespace(
        kv_transfer_config={"kv_connector": "lmcache_offload", "kv_role": "kv_both"},
        hf_config=SimpleNamespace(model_type="kimi_linear", architectures=[]),
        pipeline_parallel_size=2,
    )
    holder = PagedStateCheckpointSpec(10, 25, "layout", image_bytes=25)
    for spec in (None, holder):
        with pytest.raises(RuntimeError, match=r"PP stages \[0\] hold no"):
            runner._agree_pipeline_checkpoint_spec(spec)


def test_a_stage_holding_none_of_the_state_copies_no_byte():
    """Its ops pass the joint checks and stop there: no decode image, slot base
    or staging of a state pool this stage does not have."""
    with atom_without_aiter() as load:
        gdn = load("atom.model_ops.attentions.gdn_attn")
    spec = PagedStateCheckpointSpec(
        page_unit_bytes=10,
        slot_bytes=0,
        image_bytes=0,
        layout_id="pp2-joint:x",
        pipeline_units=3,
        pipeline_op_bytes=25,
    )
    builder = object.__new__(gdn.GDNAttentionMetadataBuilder)
    builder.model_runner = SimpleNamespace(
        state_runtime=SimpleNamespace(checkpoint_spec=spec),
        config=SimpleNamespace(num_kvcache_blocks=64),
        mamba_k_cache=None,
        mamba_v_cache=None,
    )
    op = SimpleNamespace(
        layout_id=spec.layout_id,
        total_bytes=spec.op_bytes,
        unit_ids=[0, 1, 2],
        scratch_slot=0,
        src_slot=0,
        dst_slot=1,
    )
    builder.execute_paged_state_copies([op], [op])
    other = SimpleNamespace(**{**vars(op), "layout_id": "other"})
    with pytest.raises(RuntimeError, match="layout mismatch"):
        builder.execute_paged_state_copies([other], [])
