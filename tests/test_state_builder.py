# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`ModelRunner.state_builder`: the builder whose per-request state the runner
sizes, allocates, checkpoints and hands to transfers, and the PP agreement over
stages that hold none of it."""

from types import SimpleNamespace

import pytest
from aiter_stub import atom_without_aiter

from atom.model_engine.page_unit_checkpoint import PagedStateCheckpointSpec
from atom.model_engine.state_runtime import StateTransfer
from atom.model_ops.attentions.pool_layout.sub_pool_spec import (
    page_pool,
    state_pool,
)


@pytest.fixture(scope="module")
def runner_module():
    with atom_without_aiter() as load:
        yield load("atom.model_engine.model_runner")


class _Builder:
    state_owner = None

    def __init__(self, *specs):
        self._specs = list(specs)

    def sub_pool_specs(self):
        return self._specs


def _runner(runner_module, target, draft=None):
    """A runner past `__init__`'s owner settlement."""
    ModelRunner = runner_module.ModelRunner
    runner = ModelRunner.__new__(ModelRunner)
    runner.attn_metadata_builder = target
    if draft is not None:
        runner.draft_kv_builder = draft
    target.state_owner = runner._draft_state_owner()
    return runner


def _state(entry_bytes):
    return state_pool("state", entry_bytes, entries_per_req=1)


def test_the_target_holds_the_state_without_a_stateful_draft(runner_module):
    target = _Builder(page_pool(64), _state(128))
    assert _runner(runner_module, target).state_builder is target
    target = _Builder(page_pool(64), _state(128))
    draft = _Builder(page_pool(16))
    assert _runner(runner_module, target, draft).state_builder is target


def test_a_draft_declaring_state_holds_it(runner_module):
    target, draft = _Builder(page_pool(64)), _Builder(_state(128))
    assert _runner(runner_module, target, draft).state_builder is draft


def test_both_declaring_state_is_refused(runner_module):
    with pytest.raises(RuntimeError, match="both declare per-request state"):
        _runner(
            runner_module,
            _Builder(page_pool(64), _state(8)),
            _Builder(_state(128)),
        )


class _Owner(_Builder):
    """A draft holding the state: records the state work the target hands it."""

    def __init__(self):
        super().__init__(_state(128))
        self.calls = []

    def relocate_state_slots(self, pairs):
        self.calls.append(("relocate", list(pairs)))

    def execute_paged_state_copies(self, stores, restores):
        self.calls.append(("copies", list(stores), list(restores)))

    def stage_step(self, batch, running_bs, running_tokens):
        self.calls.append(("stage", running_bs, running_tokens))


@pytest.mark.parametrize("is_prefill", [True, False])
def test_the_targets_build_hands_the_owner_its_state_work(is_prefill):
    with atom_without_aiter() as load:
        backends = load("atom.model_ops.attentions.backends")
    owner, staged = _Owner(), []
    metadata = SimpleNamespace(batch_id_per_q_token="published")
    target = SimpleNamespace(
        state_owner=owner,
        copy_paged_blocks=lambda copies: None,
        prepare_prefill=lambda *a: staged.append("prefill") or (metadata,),
        prepare_decode=lambda *a: staged.append("decode") or (metadata,),
    )
    ops = SimpleNamespace(
        relocations=[(1, 2)],
        checkpoint_stores=["store"],
        checkpoint_restores=[],
        block_copies=[],
    )
    batch = SimpleNamespace(state_maintenance_ops=ops, is_mixed=False)
    backends.CommonAttentionBuilder.build(target, batch, 2, 5, 1, is_prefill=is_prefill)
    assert staged == ["prefill" if is_prefill else "decode"]
    assert owner.calls == [
        ("relocate", [(1, 2)]),
        ("copies", ["store"], []),
        ("stage", 2, 5),
    ]


# -- PP stages that hold none of the state -------------------------------------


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
    # The stages holding image parts travel with the spec, for the Store's probe.
    assert spec.pipeline_holders == joint.pipeline_holders == (1,)
    assert PagedStateCheckpointSpec.from_wire(joint.to_wire()) == joint


def test_every_stage_holding_state_names_no_holders(runner_module, monkeypatch):
    _pp(monkeypatch, runner_module, [("a", 25, 10, 3), ("b", 25, 10, 3)])
    runner = _pp_runner(runner_module, monkeypatch)
    holder = PagedStateCheckpointSpec(10, 25, "a", image_bytes=25)
    joint = runner._agree_pipeline_checkpoint_spec(holder)
    assert joint.pipeline_holders == ()
    assert "pipeline_holders" not in joint.to_wire()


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


def test_the_mooncake_store_tier_keeps_a_stage_holding_none(runner_module, monkeypatch):
    """Its no-op codec answers for that stage, so it joins at no bytes."""
    _pp(monkeypatch, runner_module, [None, ("layout", 25, 10, 3)])
    runner = _pp_runner(runner_module, monkeypatch)
    runner.config = SimpleNamespace(
        kv_transfer_config={"kv_connector": "mooncake_store", "kv_role": "kv_both"},
        hf_config=SimpleNamespace(model_type="kimi_linear", architectures=[]),
        pipeline_parallel_size=2,
    )
    spec = runner._agree_pipeline_checkpoint_spec(None)
    assert spec.image_bytes == 0 and spec.pipeline_holders == (1,)


def test_stages_declaring_different_transfers_are_refused(runner_module, monkeypatch):
    _pp(monkeypatch, runner_module, ["copy", "none"])
    runner = _pp_runner(runner_module, monkeypatch)
    with pytest.raises(RuntimeError, match="different per-request state transfers"):
        runner._agree_pipeline_transfer(StateTransfer.copy("layout"))


def test_a_plan_at_pp2_on_a_stage_holding_none_joins_both_agreements(
    runner_module, monkeypatch
):
    """`_state_runtime_for_plan` on a stage with no state slot: it agrees on
    the transfer, then joins the checkpoint agreement with no image and takes
    the holders' joint layout."""
    answers = iter([["copy", "copy"], [None, ("layout", 25, 10, 3)]])

    def gather(out, _mine, group=None):
        out[:] = next(answers)

    monkeypatch.setattr(
        runner_module,
        "get_pp_group",
        lambda: SimpleNamespace(world_size=2, cpu_group=None),
    )
    monkeypatch.setattr(runner_module.torch.distributed, "all_gather_object", gather)
    monkeypatch.setattr(runner_module.torch.distributed, "is_initialized", lambda: True)
    runner = _pp_runner(runner_module, monkeypatch)
    runner.config = SimpleNamespace(
        kv_transfer_config=None, pipeline_parallel_size=2, enable_rapidserve=False
    )
    runner.attn_metadata_builder = SimpleNamespace(
        state_owner=None,
        paged_checkpoints_span_pipeline=True,
        state_transfer=lambda: StateTransfer.copy("draft-window"),
    )
    plan = SimpleNamespace(
        paged_class="page", entry_bytes={runner_module.STATE_SLOT_CLASS: 0}
    )
    runtime = runner._state_runtime_for_plan(plan)
    assert runtime.checkpoint_spec.image_bytes == 0
    assert runtime.checkpoint_spec.pipeline_holders == (1,)
    assert runtime.transfer.paged_layout_id == runtime.checkpoint_spec.layout_id
    assert next(answers, None) is None
