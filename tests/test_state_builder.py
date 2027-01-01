# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`ModelRunner.state_builder`: the builder whose per-request state the runner
sizes, allocates, checkpoints and hands to transfers, and the PP agreement over
stages that hold none of it."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.kv_transfer.disaggregation.types import KVTransferTensors
from atom.model_engine.kv_block import STATE_SLOT_CLASS
from atom.model_engine.kv_block_pool import LocalPoolMemory
from atom.model_engine.page_unit_checkpoint import PagedStateCheckpointSpec
from atom.model_engine.state_runtime import StateTransfer
from atom.model_ops.attentions.mha_kv_pool import MhaKvPool
from atom.model_ops.attentions.pool_layout.sub_pool_spec import (
    page_pool,
    state_pool,
)
from atom.spec_decode.draft_kv import DRAFT_KV_ROWS
from atom.spec_decode.draft_window import draft_window
from atom.spec_decode.draft_window_state import (
    DRAFT_STATE_GROUP,
    DraftWindowStateBuilder,
)
from atom.utils import CpuGpuBuffer


@pytest.fixture(scope="module")
def load():
    """Every module taken from the stand-ins, in one block: a test entering
    `atom_without_aiter()` again would find them and skip."""
    with atom_without_aiter() as importer:
        yield importer


@pytest.fixture(scope="module")
def runner_module(load):
    return load("atom.model_engine.model_runner")


BLOCK = 16


def _config(*, window_state=False):
    """An M3.1 config with a DSpark draft; `window_state` keeps its window as
    per-request state (a ring of 4 entries)."""
    draft = SimpleNamespace(
        architectures=["DSparkMiniMaxDraftModel"], sliding_window=40
    )
    return SimpleNamespace(
        speculative_config=SimpleNamespace(
            draft_model_hf_config=draft, num_speculative_tokens=2
        ),
        dspark=SimpleNamespace(draft_window_state=window_state),
        kv_cache_block_size=BLOCK,
        decode_context_parallel_size=1,
        max_num_seqs=4,
        hf_config=SimpleNamespace(model_type="minimax_m3"),
    )


class _Builder:
    state_owner = None

    def __init__(self, *specs):
        self._specs = list(specs)
        self.calls = []

    def sub_pool_specs(self):
        return self._specs

    def allocate_per_req_cache(self, entries):
        self.calls.append(("allocate", dict(entries)))
        return {"target_cache": "target"}

    def warmup_per_req_cache(self):
        self.calls.append(("warmup",))


def _runner(runner_module, target, draft=None):
    """A runner past `__init__`'s owner settlement, its draft window off."""
    ModelRunner = runner_module.ModelRunner
    runner = ModelRunner.__new__(ModelRunner)
    runner.config = _config()
    runner.attn_metadata_builder = target
    if draft is not None:
        runner.draft_kv_builder = draft
    runner._bind_draft_state()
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


# -- a draft window kept as state ------------------------------------------------


class _Binding:
    """A draft attention module as the pool walk sees it."""

    def __init__(self, layer_num, page_tokens):
        self.layer_num, self.page_tokens = layer_num, page_tokens


def _buffer(*shape, dtype):
    return CpuGpuBuffer(*shape, dtype=dtype, device="cpu", pin_memory=False)


def _window_runner(runner_module, *, pool, window_state=True):
    """A runner before `_bind_draft_state`; `pool`: on the stage holding the
    draft's layers, which built its builder."""
    ModelRunner = runner_module.ModelRunner
    runner = ModelRunner.__new__(ModelRunner)
    runner.config = _config(window_state=window_state)
    runner.device = torch.device("cpu")
    runner.block_size = BLOCK
    runner.forward_vars = {
        "block_tables": _buffer(4, 12, dtype=torch.int32),
        "slot_mapping": _buffer(64, dtype=torch.int64),
    }
    runner.attn_metadata_builder = _Builder(page_pool(64))
    if pool:
        draft = DraftWindowStateBuilder(
            runner, lambda **_: None, draft_window(runner.config)
        )
        draft._kv_pool = MhaKvPool(
            layers=2,
            block_size=BLOCK,
            num_kv_heads=1,
            head_dim=16,
            kv_dtype=torch.bfloat16,
        )
        draft._pool_rows = {DRAFT_KV_ROWS: {_Binding(n, 16): n for n in range(2)}}
        runner.draft_kv_builder = draft
    return runner


@pytest.mark.parametrize("pool", [True, False], ids=["draft-stage", "other-stage"])
def test_a_draft_window_kept_as_state_is_bound_as_the_owner(runner_module, pool):
    """On every stage: its builder holds the state and declares the step
    buffers, the ring starts and slots going up as a group of their own."""
    runner = _window_runner(runner_module, pool=pool)
    built = vars(runner).get("draft_kv_builder")
    runner._bind_draft_state()
    owner = runner.draft_kv_builder
    assert isinstance(owner, DraftWindowStateBuilder) and owner.has_pool is pool
    assert built is (owner if pool else None)
    assert runner.attn_metadata_builder.state_owner is owner
    assert runner.state_builder is owner
    fv = runner.forward_vars
    assert fv["draft_ring_starts"].cpu.shape == (4, 2)
    assert fv["draft_ring_slots"].cpu.shape == (64,)
    assert fv["draft_block_tables"].shape == (4, 12)
    grouped = {
        name
        for name, buffer in fv.items()
        if isinstance(buffer, CpuGpuBuffer)
        and buffer.publication_group == DRAFT_STATE_GROUP
    }
    assert grouped == {"draft_ring_starts", "draft_ring_slots"}


def test_without_the_window_no_draft_state_is_bound(runner_module):
    runner = _window_runner(runner_module, pool=False, window_state=False)
    runner._bind_draft_state()
    assert runner.attn_metadata_builder.state_owner is None
    assert "draft_kv_builder" not in vars(runner)
    assert set(runner.forward_vars) == {"block_tables", "slot_mapping"}


def test_the_owner_allocates_its_rings_and_only_it_warms(runner_module):
    """The target still gets its call; the rings are the owner's to allocate,
    and its state copies the owner's to warm."""
    runner = _window_runner(runner_module, pool=True)
    runner._bind_draft_state()
    target, owner = runner.attn_metadata_builder, runner.draft_kv_builder
    warmed = []
    owner.warmup_per_req_cache = lambda: warmed.append(owner)
    entries = {STATE_SLOT_CLASS: 3, "page": 100}
    runner.pool_plan = SimpleNamespace(entries=entries)
    runner._allocate_per_req_state()
    assert target.calls == [("allocate", entries)]
    assert runner.target_cache == "target"
    assert owner.num_state_slots == 3
    assert owner.kv_pool.entries == 1 + 3 * owner.window.ring_blocks
    assert warmed == [owner]


@pytest.mark.parametrize("single", [True, False])
def test_the_rings_end_a_single_allocation(runner_module, monkeypatch, single):
    """A fabric registers that one and reaches nothing outside it. The connector is
    told of the rings, no page moves for them, and none shares a byte with a page."""
    tensors = KVTransferTensors()
    runner = _window_runner(runner_module, pool=True)
    runner._bind_draft_state()
    vars(runner.attn_metadata_builder).update(
        invalidate_pool_rows=lambda: None,
        paged_pool_bytes=lambda blocks: 64 * blocks,
        allocate_kv_cache_tensors=lambda blocks, buf: {"pages": buf},
        row_counts=dict,
        get_kv_transfer_tensors=lambda: tensors,
    )
    runner.draft_kv_builder.invalidate_pool_rows = lambda: None  # keep its stub rows
    runner._kv_pool_memory_provider = LocalPoolMemory()
    runner._kv_pool_memory_provider.single_allocation = single
    plan = SimpleNamespace(entries={STATE_SLOT_CLASS: 3}, total_reserved_bytes=0)
    runner.pool_plan = plan
    runner.state_runtime = SimpleNamespace(checkpoint_spec=None)
    runner._recapture = SimpleNamespace()
    runner._get_num_kv_heads = lambda: 1
    monkeypatch.setattr(runner_module, "kv_cache_bindings", lambda runner: [])
    monkeypatch.setattr(runner_module, "set_kv_cache_data", lambda *a, **k: None)
    stats = {"allocated_bytes.all.current": 0}
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda: stats)
    runner.allocate_kv_cache(16, barrier=False)

    rings, pool = runner.draft_kv_builder.kv_pool, runner.kv_cache
    start, end = pool.data_ptr(), pool.data_ptr() + pool.numel()
    assert (runner.pages.data_ptr(), runner.pages.numel()) == (start, 1024)
    assert pool.numel() == 1024 + (rings.pool_bytes(rings.entries) if single else 0)
    assert len(tensors.slot_regions) == 4  # K and V of two layers
    for ring in tensors.slot_regions:
        assert (start + 1024 <= ring.base_addr <= end - ring.total_bytes) is single


@pytest.mark.parametrize("window_state", [True, False])
def test_the_engine_gives_requests_a_state_slot_for_the_window(load, window_state):
    """`has_per_req_cache` for an M3.1 DSpark config, whose model type is not
    among the stateful ones: the window kept as state is its state."""
    engine = load("atom.model_engine.llm_engine")
    config = _config(window_state=window_state)
    config.enable_prefix_caching = False
    processor = engine.InputOutputProcessor(config, tokenizer=None, block_size=BLOCK)
    assert processor.has_per_req_cache is window_state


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
def test_the_targets_build_hands_the_owner_its_state_work(load, is_prefill):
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
        window_stores=[],
        window_restores=[],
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


def test_a_stage_holding_none_of_the_state_copies_no_byte(load):
    """Its ops pass the joint checks and stop there: no decode image, slot base
    or staging of a state pool this stage does not have."""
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
