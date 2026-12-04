# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""EPLB on decode load (ATOM_EPLB_DECODE_STATS and its arm point), the
DeepSeek-V4.1 knobs a decode-only server uses with it, and the MegaMoE decode
capacity on an EPLB redundant layout.

The modules are imported against the stand-in AITER, so Pre Checkin (no AITER)
runs this file. Scheduling, window commits and layout decisions only; the
rebalance itself is replaced by a recorder."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs
from torch import nn

with atom_under_stubs() as load:
    eplb = load("atom.model_ops.eplb")
    v41_runtime = load("atom.models.deepseek_v41.runtime")
    v41_dspark = load("atom.models.deepseek_v41.dspark")
    mega = load("atom.model_ops.fused_moe.flydsl_mega_experts")
    moe = load("atom.model_ops.moe")

ENVS = (
    "ATOM_EPLB_DECODE_STATS",
    "ATOM_EPLB_DECODE_ARM_TOKENS",
    "ATOM_EPLB_DECODE_ARM_FORWARDS",
    "ATOM_EPLB_DECODER_LAYERS",
    "ATOM_EPLB_MAX_REBALANCES",
)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setattr(eplb, "get_tp_group", lambda: SimpleNamespace(world_size=1))
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)


def _setup(interval=8, window=4, *, dp_is_migration_group=True):
    """A monitor over one layer of two physical experts, and its manager with
    the rebalance replaced by a recorder of the load window it would plan on."""
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=window)
    monitor.initialize(num_layers=1, num_physical=2, device=torch.device("cpu"))
    manager = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=interval,
        rebalance_min_balancedness=2.0,  # the gate always passes
        rebalance_balancedness_agg="min",
    )
    manager.live_metadata = SimpleNamespace(ep_size=2)
    manager._dp_is_migration_group = dp_is_migration_group
    fired = []

    def _rebalance():
        fired.append(manager.monitor.dump_global_physical_load().clone())
        return
        yield  # pragma: no cover - makes this a generator

    manager._execute_runtime_rebalance = _rebalance
    return monitor, manager, fired


def _step(monitor, manager, group_tokens, counts=(3, 1), *, prefill=False):
    """One forward: this rank routes ``counts`` tokens to the two experts when
    the DP group ran real tokens, then the wrapper's two calls."""
    monitor.on_forward_start()
    if group_tokens:
        ids = [e for e, n in enumerate(counts) for _ in range(n)]
        monitor.record(
            layer_id=0,
            topk_physical=torch.tensor(ids, dtype=torch.int32).view(-1, 1),
            num_physical=2,
        )
    monitor.on_forward_end(
        is_dummy_run=False, is_pure_prefill=prefill, has_tokens=group_tokens > 0
    )
    manager.on_forward_pass_end(prefill, prefill, dp_group_tokens=group_tokens)


def test_default_ignores_decode_load_and_decode_steps():
    monitor, manager, fired = _setup()
    assert not monitor.count_all_steps and not manager.decode_stats
    for _ in range(100):
        _step(monitor, manager, 10)
    assert monitor._filled == 0 and fired == [] and manager.rebalance_count == 0


def test_decode_load_learns_once_and_freezes(monkeypatch):
    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", "1")
    monkeypatch.setenv("ATOM_EPLB_MAX_REBALANCES", "1")
    monitor, manager, fired = _setup(interval=8, window=4)
    assert manager.armed  # no arm point: the schedule starts at once
    # interval // 4 = 2 warm real-token forwards, the third plans.
    _step(monitor, manager, 10)
    _step(monitor, manager, 10)
    assert fired == []
    _step(monitor, manager, 10)
    assert [t.tolist() for t in fired] == [[[9, 3]]]
    assert manager.rebalancing_stopped
    for _ in range(50):
        _step(monitor, manager, 10)
    assert len(fired) == 1


def test_forwards_without_real_tokens_neither_commit_nor_advance(monkeypatch):
    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", "1")
    monitor, manager, fired = _setup(interval=8)
    for _ in range(1000):  # KV receive / idle DP dummies: no real rows
        _step(monitor, manager, 0)
    assert monitor._filled == 0 and manager._real_forwards == 0 and fired == []


def test_dummy_runs_do_not_commit(monkeypatch):
    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", "1")
    monitor, _, _ = _setup()
    monitor.on_forward_start()
    monitor.record(
        layer_id=0,
        topk_physical=torch.tensor([[0], [0]], dtype=torch.int32),
        num_physical=2,
    )
    monitor.on_forward_end(is_dummy_run=True, is_pure_prefill=False, has_tokens=True)
    assert monitor._filled == 0


def test_arm_tokens_hold_the_schedule_then_drop_the_window(monkeypatch):
    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", "1")
    monkeypatch.setenv("ATOM_EPLB_MAX_REBALANCES", "1")
    monkeypatch.setenv("ATOM_EPLB_DECODE_ARM_TOKENS", "100")
    monitor, manager, fired = _setup(interval=8, window=4)
    for _ in range(9):  # 90 group tokens of warm-up load on expert 1
        _step(monitor, manager, 10, counts=(0, 5))
    assert not manager.armed and fired == []
    _step(monitor, manager, 10, counts=(0, 5))  # 100: arms, drops the window
    assert manager.armed and monitor._filled == 0 and fired == []
    for _ in range(20):  # forwards with no real rows do not advance
        _step(monitor, manager, 0)
    _step(monitor, manager, 10, counts=(3, 0))
    _step(monitor, manager, 10, counts=(3, 0))
    assert fired == []
    _step(monitor, manager, 10, counts=(3, 0))
    # Only post-arm load: none of the warm-up traffic on expert 1.
    assert [t.tolist() for t in fired] == [[[9, 0]]]
    assert manager.rebalancing_stopped


def test_arm_forwards_arm_first_when_tokens_are_few(monkeypatch):
    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", "1")
    monkeypatch.setenv("ATOM_EPLB_DECODE_ARM_TOKENS", "1000000")
    monkeypatch.setenv("ATOM_EPLB_DECODE_ARM_FORWARDS", "5")
    monitor, manager, _ = _setup()
    for _ in range(4):
        _step(monitor, manager, 1)
        _step(monitor, manager, 0)
    assert not manager.armed
    _step(monitor, manager, 1)  # the 5th real-token forward
    assert manager.armed


def test_arm_needs_decode_stats(monkeypatch):
    monkeypatch.setenv("ATOM_EPLB_DECODE_ARM_TOKENS", "100")
    _, manager, _ = _setup()
    assert manager.armed and not manager.decode_stats


def test_decode_steps_issue_no_collective(monkeypatch):
    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", "1")
    monitor, manager, fired = _setup(interval=4)

    def _collective(*args, **kwargs):  # pragma: no cover - must not run
        raise AssertionError("a collective ran on a decode step")

    monkeypatch.setattr(torch.distributed, "all_reduce", _collective)
    for _ in range(2):
        _step(monitor, manager, 10)
    assert len(fired) == 1


@pytest.mark.parametrize(
    "group_tokens, dp_is_migration_group", [(None, True), (10, False)]
)
def test_decode_stats_without_a_group_uniform_count_fails_loud(
    monkeypatch, group_tokens, dp_is_migration_group
):
    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", "1")
    _, manager, _ = _setup(dp_is_migration_group=dp_is_migration_group)
    with pytest.raises(RuntimeError, match="ATOM_EPLB_DECODE_STATS"):
        manager.on_forward_pass_end(False, False, dp_group_tokens=group_tokens)


# ------------------------------- decode statistics need each rank's own rows


class _PastTheCheck(Exception):
    """EPLB start-up went on past the decode-stats check."""


class _MoELayer(SimpleNamespace):
    """An EP MoE layer judged by FusedMoE's own gather-path predicate."""

    gathers_dp_rows = moe.FusedMoE.gathers_dp_rows

    @property
    def global_num_experts(self):
        # The first thing EPLB start-up reads off a layer after the check.
        raise _PastTheCheck


def _moe_layer(
    monkeypatch, backend, *, has_mori=True, disable_mori=False, dp_logical_ratio=1
):
    """A DP8 + EP8 MoE layer under DP attention, on ``backend`` (the
    ``moe_all2all_backend`` the CLI maps --all2all-backend to)."""
    monkeypatch.setattr(moe, "_has_module", lambda name: has_mori)
    monkeypatch.setattr(moe.envs, "ATOM_DISABLE_MORI_EP", disable_mori)
    monkeypatch.setattr(
        moe,
        "get_current_atom_config",
        lambda: SimpleNamespace(enable_dp_attention=True),
    )
    config = moe.FusedMoEParallelConfig(
        tp_size=1,
        tp_rank=0,
        dp_size=8,
        dp_rank=0,
        ep_size=8,
        ep_rank=0,
        use_ep=True,
        local_ep_size=8,
        requested_all2all_backend=backend,
        dp_logical_ratio=dp_logical_ratio,
    )
    return _MoELayer(dp_size=8, moe_parallel_config=config)


def _bind(monkeypatch, layer):
    """Run the manager's start-up over three EP MoE layers like ``layer``,
    stopping at the step that follows the decode-stats check."""
    _, manager, _ = _setup()
    manager.live_metadata = None
    monkeypatch.setattr(
        eplb, "collect_ep_moe_layers", lambda model: {i: layer for i in (3, 4, 5)}
    )
    manager.bind_runtime_owner(SimpleNamespace(model=nn.Module()))


@pytest.mark.parametrize(
    "backend, has_mori, disable_mori",
    [
        ("none", True, False),  # --all2all-backend none
        ("auto", False, False),  # default, MoRI not installed
        ("auto", True, True),  # default, ATOM_DISABLE_MORI_EP=1
    ],
)
def test_decode_stats_refused_on_the_dp_gather_path(
    monkeypatch, backend, has_mori, disable_mori
):
    """Every rank records the whole DP group's gathered rows but commits only
    when it ran tokens of its own: refused at start-up, naming the backends
    that record each rank's own rows."""
    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", "1")
    layer = _moe_layer(
        monkeypatch, backend, has_mori=has_mori, disable_mori=disable_mori
    )
    assert layer.gathers_dp_rows
    with pytest.raises(RuntimeError, match="ATOM_EPLB_DECODE_STATS=1") as err:
        _bind(monkeypatch, layer)
    message = str(err.value)
    assert "gathers the DP group's routed rows" in message
    assert "first 3" in message and "3 EPLB layer(s)" in message
    assert "MoRI" in message and "--all2all-backend rccl" in message


@pytest.mark.parametrize(
    "backend, has_mori", [("mori", True), ("rccl", False), ("auto", True)]
)
def test_decode_stats_allowed_with_an_all2all_backend(monkeypatch, backend, has_mori):
    """MoRI and RCCL place and record each rank's own rows before the
    dispatch: decode statistics start up."""
    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", "1")
    layer = _moe_layer(monkeypatch, backend, has_mori=has_mori)
    assert not layer.gathers_dp_rows
    with pytest.raises(_PastTheCheck):
        _bind(monkeypatch, layer)


def test_decode_stats_refused_under_simulated_dp_whatever_the_backend(
    monkeypatch,
):
    """Simulated DP (dp_logical_size above the real DP size) takes the gather
    path even with MoRI or RCCL requested: the refusal names simulated DP and
    does not send the user to an all-to-all backend that cannot help."""
    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", "1")
    for backend in ("rccl", "mori", "auto"):
        layer = _moe_layer(monkeypatch, backend, has_mori=True, dp_logical_ratio=2)
        assert layer.gathers_dp_rows
        with pytest.raises(RuntimeError, match="under simulated DP") as err:
            _bind(monkeypatch, layer)
        message = str(err.value)
        assert "first 3" in message and "3 EPLB layer(s)" in message
        assert "Use an all-to-all backend" not in message


def test_gather_path_unchanged_without_decode_stats(monkeypatch):
    """Flag off, the DP gather path is still the gather path and EPLB (the
    prefill schedule) starts up on it as before."""
    layer = _moe_layer(monkeypatch, "none")
    assert layer.gathers_dp_rows
    with pytest.raises(_PastTheCheck):
        _bind(monkeypatch, layer)


def test_no_dp_attention_or_one_dp_rank_gathers_nothing(monkeypatch):
    layer = _moe_layer(monkeypatch, "none")
    monkeypatch.setattr(
        moe,
        "get_current_atom_config",
        lambda: SimpleNamespace(enable_dp_attention=False),
    )
    assert not layer.gathers_dp_rows
    assert not _MoELayer(dp_size=1, moe_parallel_config=None).gathers_dp_rows


# ------------------------------------------------ the forward wrapper's gates


def _wrapped_forward(monkeypatch, manager, counts=(3, 1)):
    """A model runner forward under ``with_eplb_forward_monitor`` that routes
    ``counts`` tokens to the two experts, bound to ``manager``."""
    monkeypatch.setattr(eplb, "_MANAGER", manager)

    @eplb.with_eplb_forward_monitor
    def forward(runner, batch):
        ids = [e for e, n in enumerate(counts) for _ in range(n)]
        manager.monitor.record(
            layer_id=0,
            topk_physical=torch.tensor(ids, dtype=torch.int32).view(-1, 1),
            num_physical=2,
        )

    return forward


def _batch(tokens, *, prefill=0, dummy=False):
    return SimpleNamespace(
        is_dummy_run=dummy,
        total_tokens_num=tokens,
        total_tokens_num_prefill=prefill,
        total_tokens_num_decode=tokens - prefill,
    )


def _runner(group_tokens, *, has_prefill=False):
    """A runner after ``prepare_model``: the step's DP sync stashed, this
    rank's row and an idle rank's."""
    sync = SimpleNamespace(
        scheduled_tokens_per_dp_rank=torch.tensor([group_tokens, 0]).numpy()
    )
    return SimpleNamespace(_eplb_dp_sync=sync, _eplb_any_rank_has_prefill=has_prefill)


def test_dummy_forwards_do_not_arm_or_advance(monkeypatch):
    """Start-up warm-up and the chunk-size sweep run dummy forwards that carry
    rows on every rank (so the DP-gathered count is not 0): they must not
    reach the arm point or the schedule."""
    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", "1")
    monkeypatch.setenv("ATOM_EPLB_DECODE_ARM_TOKENS", "100")
    monitor, manager, fired = _setup(interval=4)
    forward = _wrapped_forward(monkeypatch, manager)
    warmup = _runner(8 * 16384, has_prefill=True)
    for _ in range(3):
        forward(warmup, _batch(16384, prefill=16384, dummy=True))
    assert not manager.armed and manager._real_forwards == 0
    assert monitor._filled == 0 and fired == []
    # Serving: a busy rank and an idle rank (0 tokens of its own, not a dummy
    # forward) read the same group count, so both advance on the same step.
    forward(_runner(120), _batch(0))
    assert manager.armed and manager._real_forwards == 1


def test_prefill_schedule_is_unchanged(monkeypatch):
    """Flag off, a prefill step still commits and advances as before; a
    decode step does neither."""
    monitor, manager, fired = _setup(interval=4, window=4)
    _step(monitor, manager, 10, prefill=False)
    assert monitor._filled == 0
    _step(monitor, manager, 10, prefill=True)
    assert monitor._filled == 1 and fired == []
    _step(monitor, manager, 10, prefill=True)
    assert len(fired) == 1


def test_wrapper_counts_the_dp_group_tokens_of_the_step(monkeypatch):
    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", "1")
    monkeypatch.setenv("ATOM_EPLB_DECODE_ARM_TOKENS", "25")
    monitor, manager, _ = _setup()
    forward = _wrapped_forward(monkeypatch, manager)
    runner = _runner(10)
    forward(runner, _batch(4))
    forward(runner, _batch(4))
    assert manager._group_tokens_seen == 20 and not manager.armed
    forward(runner, _batch(4))
    assert manager.armed and monitor._filled == 0  # armed: window dropped


def test_wrapper_reads_no_dp_sync_without_decode_stats(monkeypatch):
    """Flag off, the step's DP sync is never read (a sync without the token
    row is fine), and the prefill schedule runs as before."""
    monitor, manager, fired = _setup(interval=4, window=4)
    forward = _wrapped_forward(monkeypatch, manager)
    runner = SimpleNamespace(
        _eplb_dp_sync=SimpleNamespace(), _eplb_any_rank_has_prefill=True
    )
    forward(runner, _batch(4, prefill=4))
    assert monitor._filled == 1 and fired == []
    forward(runner, _batch(4, prefill=4))
    assert len(fired) == 1


@pytest.mark.parametrize("decode_stats", ["0", "1"])
def test_profile_forwards_neither_commit_nor_advance(monkeypatch, decode_stats):
    """The start-up mixed memory profile runs synthetic requests that are not
    dummy runs (prefill and decode rows on every rank): with the runner marked
    excluded they are not load and not steps, whatever their shape."""
    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", decode_stats)
    monkeypatch.setenv("ATOM_EPLB_MAX_REBALANCES", "1")
    monitor, manager, fired = _setup(interval=4, window=4)
    forward = _wrapped_forward(monkeypatch, manager, counts=(0, 5))
    runner = _runner(10, has_prefill=True)
    setattr(runner, eplb.EPLB_EXCLUDED_ATTR, True)
    for prefill in (4, 0, 2) * 10:
        forward(runner, _batch(4, prefill=prefill))
    assert monitor._filled == 0 and fired == [] and manager.rebalance_count == 0
    assert manager._real_forwards == 0 and manager._group_tokens_seen == 0
    # Back to serving: the same forwards count again.
    setattr(runner, eplb.EPLB_EXCLUDED_ATTR, False)
    forward(runner, _batch(4, prefill=4))
    assert monitor._filled == 1


# ------------------------------------------------- DeepSeek-V4.1 decode knobs


@pytest.mark.parametrize(
    "flag, decode_stats, replay, end",
    [
        ("0", "0", True, 40),
        ("0", "0", False, None),
        ("1", "1", True, None),
        ("0", "1", True, 40),
        # Without decode statistics the decoder layers would be placed on the
        # prefill load they see only part of: the flag alone changes nothing.
        ("1", "0", True, 40),
    ],
)
def test_decoder_layers_flag_places_every_layer(
    monkeypatch, flag, decode_stats, replay, end
):
    monkeypatch.setenv("ATOM_EPLB_DECODER_LAYERS", flag)
    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", decode_stats)
    model = SimpleNamespace(replay=replay, decoder_start=40)
    prop = v41_runtime.DeepseekV41RuntimeModel.eplb_layer_end
    assert prop.fget(model) == end


def test_dspark_draft_layers_get_no_eplb_slots(monkeypatch):
    """EPLB never places a draft layer, so its MoE must not take redundant
    slots (they would widen its layout off MegaMoE's fused routes)."""
    seen = {}

    def _block_init(self, config, spec, prefix="", **kwargs):
        nn.Module.__init__(self)
        seen.update(kwargs)

    monkeypatch.setattr(v41_dspark.Block, "__init__", _block_init)
    config = SimpleNamespace(num_nextn_predict_layers=3)
    v41_dspark.DraftBlock(config, SimpleNamespace(), 1, moe_quant_config=None)
    assert seen["enable_eplb"] is False


# --------------------------------------- MegaMoE decode capacity, EPLB layout


@pytest.fixture
def fused(monkeypatch):
    """AITER's fused-route answer for ``layouts``, recording each layout
    asked about."""
    state = SimpleNamespace(asked=[], layouts=set())

    def _fused_route(**kwargs):
        state.asked.append(kwargs["experts"])
        return kwargs["experts"] in state.layouts

    mega._redundant_layout_fused.cache_clear()
    monkeypatch.setattr(mega, "mega_builds_fused_route", _fused_route)
    yield state
    mega._redundant_layout_fused.cache_clear()


def _layout(layer, experts, world=8):
    return mega._decode_capacity_layout(
        layer,
        world=world,
        model_dim=4096,
        inter_dim=2048,
        experts=experts,
        topk=6,
        quant="a8w4",
        swiglu_limit=0.0,
    )


def test_decode_capacity_serves_a_fused_redundant_layout(fused):
    fused.layouts = {392}
    layer = SimpleNamespace(num_redundant_experts=8)
    assert _layout(layer, 392)
    assert _layout(layer, 392)
    assert fused.asked == [392]  # asked once per layout, not once per call


def test_decode_capacity_stays_off_where_aiter_does_not_fuse(fused):
    assert not _layout(SimpleNamespace(num_redundant_experts=8), 392)


@pytest.mark.parametrize(
    "redundant, experts, world",
    [(0, 392, 8), (8, 400, 8), (0, 256, 8), (4, 196, 4)],
)
def test_decode_capacity_other_layouts_unchanged(fused, redundant, experts, world):
    fused.layouts = {experts}
    layer = SimpleNamespace(num_redundant_experts=redundant)
    assert not _layout(layer, experts, world)


def test_decode_capacity_native_layout_needs_no_query(fused):
    assert _layout(SimpleNamespace(num_redundant_experts=0), 384)
    assert fused.asked == []
