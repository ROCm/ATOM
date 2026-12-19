# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""EPLB on decode load (ATOM_EPLB_DECODE_STATS and its arm point), the
DeepSeek-V4.1 knobs a decode-only server uses with it, and the MegaMoE decode
capacity on an EPLB redundant layout.

The modules are imported against the stand-in AITER, so Pre Checkin (no AITER)
runs this file. Scheduling, window commits and layout decisions only; the
rebalance itself is replaced by a recorder."""

import inspect
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_under_stubs, atom_without_aiter
from torch import nn

with atom_under_stubs() as load:
    eplb = load("atom.model_ops.eplb")
    v41_runtime = load("atom.models.deepseek_v41.runtime")
    v41_dspark = load("atom.models.deepseek_v41.dspark")
    mega = load("atom.model_ops.fused_moe.flydsl_mega_experts")
    moe = load("atom.model_ops.moe")
    topk = load("atom.model_ops.topK")
    quant_spec = load("atom.quant_spec")
    expert_layout = load("atom.model_ops.fused_moe.expert_layout")
    mori_pf = load("atom.model_ops.fused_moe.mori_prepare_finalize")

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
    manager._ep_group = object()
    fired = []

    # The gate and the counting are the manager's; the policy's plan and the
    # migration are faked.
    def _plan(monitor, ctx):
        fired.append(monitor.dump_global_physical_load().clone())
        return SimpleNamespace(layer_ids=[0])

    def _migrate(plan, placement=None):
        return
        yield  # pragma: no cover - makes this a generator

    manager.policy.plan = _plan
    manager._execute_runtime_rebalance = _migrate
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
        is_dummy_run=False, is_pure_prefill=prefill, dp_group_tokens=group_tokens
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
    monitor.on_forward_end(is_dummy_run=True, is_pure_prefill=False, dp_group_tokens=8)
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


def test_start_again_rearms_the_decode_schedule(monkeypatch):
    """`reset_placement` / `restore_placement` start the schedule again: the
    arm point holds it again too, on load seen from then on only."""
    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", "1")
    monkeypatch.setenv("ATOM_EPLB_MAX_REBALANCES", "1")
    monkeypatch.setenv("ATOM_EPLB_DECODE_ARM_TOKENS", "100")
    monitor, manager, fired = _setup(interval=8, window=4)
    for _ in range(13):  # arms at 100 tokens, then the first rebalance
        _step(monitor, manager, 10, counts=(0, 5))
    assert manager.armed and len(fired) == 1 and manager.rebalancing_stopped
    manager._start_again()
    assert not manager.armed and not manager.rebalancing_stopped
    assert manager._real_forwards == 0 and manager._group_tokens_seen == 0
    assert monitor._filled == 0
    for _ in range(9):  # 90 tokens: held again
        _step(monitor, manager, 10, counts=(0, 5))
    assert not manager.armed and len(fired) == 1
    _step(monitor, manager, 10, counts=(0, 5))  # 100: armed again
    assert manager.armed and monitor._filled == 0
    for _ in range(3):
        _step(monitor, manager, 10, counts=(4, 0))
    # The second learning planned on post-re-arm load only.
    assert [t.tolist() for t in fired[1:]] == [[[12, 0]]]


def test_start_again_without_an_arm_point_stays_armed(monkeypatch):
    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", "1")
    _, manager, _ = _setup()
    manager._start_again()
    assert manager.armed


def _group_check(monkeypatch, *, dp_size, tp_size=1, dp_attention=True):
    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", "1")
    _, manager, _ = _setup(dp_is_migration_group=False)
    manager.replica_spread = (dp_size, 0)
    monkeypatch.setattr(
        eplb, "get_tp_group", lambda: SimpleNamespace(world_size=tp_size)
    )
    monkeypatch.setattr(
        eplb,
        "get_current_atom_config",
        lambda: SimpleNamespace(enable_dp_attention=dp_attention),
    )
    return manager


@pytest.mark.parametrize(
    "dp_size, tp_size, dp_attention, layout",
    [
        (4, 2, True, "TP=2 inside each DP rank"),
        (1, 1, True, "one real DP rank (simulated DP"),
        (1, 8, False, "no DP attention"),
    ],
)
def test_decode_stats_refused_at_init_unless_dp_is_the_migration_group(
    monkeypatch, dp_size, tp_size, dp_attention, layout
):
    manager = _group_check(
        monkeypatch, dp_size=dp_size, tp_size=tp_size, dp_attention=dp_attention
    )
    with pytest.raises(RuntimeError, match="ATOM_EPLB_DECODE_STATS=1") as err:
        manager._check_decode_stats_group(8)
    assert layout in str(err.value) and "EP size 8" in str(err.value)


def test_decode_stats_group_check_passes_on_the_migration_group(monkeypatch):
    manager = _group_check(monkeypatch, dp_size=8)
    manager._dp_is_migration_group = True
    manager._check_decode_stats_group(8)
    monkeypatch.delenv("ATOM_EPLB_DECODE_STATS")
    _, manager, _ = _setup(dp_is_migration_group=False)
    manager._check_decode_stats_group(8)  # flag off: not checked


def test_eplb_init_runs_the_group_check():
    """The check runs at EPLB init (once the DP/EP groups are known), not on
    the first warm-up forward."""
    source = inspect.getsource(eplb.EPLBManager._maybe_initialize_runtime)
    assert "self._check_decode_stats_group(" in source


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
        eplb,
        "collect_ep_moe_layers",
        lambda model, all_layers=False: {i: layer for i in (3, 4, 5)},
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
    ``counts`` tokens (or the batch's own ``counts``) to the two experts,
    bound to ``manager``."""
    monkeypatch.setattr(eplb, "_MANAGER", manager)

    @eplb.with_eplb_forward_monitor
    def forward(runner, batch):
        routed = counts if batch.counts is None else batch.counts
        ids = [e for e, n in enumerate(routed) for _ in range(n)]
        manager.monitor.record(
            layer_id=0,
            topk_physical=torch.tensor(ids, dtype=torch.int32).view(-1, 1),
            num_physical=2,
        )

    return forward


def _batch(tokens, *, prefill=0, dummy=False, counts=None):
    return SimpleNamespace(
        is_dummy_run=dummy,
        total_tokens_num=tokens,
        total_tokens_num_prefill=prefill,
        total_tokens_num_decode=tokens - prefill,
        counts=counts,
    )


def _sync(tokens_per_rank, *, has_prefill=False):
    """The step's DP sync (`DPSyncResult`): every rank's scheduled tokens."""
    return SimpleNamespace(
        scheduled_tokens_per_dp_rank=np.asarray(tokens_per_rank, np.int32),
        any_rank_has_prefill=has_prefill,
    )


def _runner(group_tokens, *, has_prefill=False):
    """A runner after ``prepare_model``: the step's DP sync stashed, this
    rank's row and an idle rank's."""
    return SimpleNamespace(
        step_dp_sync=_sync([group_tokens, 0], has_prefill=has_prefill)
    )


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


def test_idle_rank_commits_zero_passes_with_the_group(monkeypatch):
    """Two DP ranks, window 4. Rank 1 routes to expert 1 for 4 steps, then
    has no request for 20 while rank 0 keeps routing to expert 0. Every rank
    commits on the group's real-token steps, the idle rank its zero pass, so
    both windows cover the last 4 steps: the plan sees the real [40, 0], not
    rank 1's stale [0, 40] on top."""
    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", "1")
    ranks = []
    for _ in range(2):
        monitor, manager, fired = _setup(interval=64, window=4)
        forward = _wrapped_forward(monkeypatch, manager)
        # Bind the wrapper to this rank's manager (resolved on the first
        # call): a dummy forward neither commits nor advances.
        forward(_runner(0), _batch(0, dummy=True, counts=()))
        ranks.append((monitor, manager, fired, forward))
    for step in range(24):
        rank1 = 10 if step < 4 else 0
        sync = SimpleNamespace(step_dp_sync=_sync([10, rank1]))
        ranks[0][3](sync, _batch(10, counts=(10, 0)))
        ranks[1][3](sync, _batch(rank1, counts=(0, rank1)))
    plan = sum(monitor.dump_global_physical_load() for monitor, *_ in ranks)
    assert plan.tolist() == [[40, 0]]
    assert ranks[0][0]._slot == ranks[1][0]._slot  # the windows roll together
    assert all(manager._real_forwards == 24 for _, manager, *_ in ranks)


def test_wrapper_commits_nothing_when_the_group_ran_no_token(monkeypatch):
    """A non-dummy forward in which no DP rank ran a token (KV receive, idle
    DP dummies) is neither load nor a step, on any rank."""
    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", "1")
    monitor, manager, fired = _setup(interval=4)
    forward = _wrapped_forward(monkeypatch, manager)
    for _ in range(10):
        forward(_runner(0), _batch(0))
    assert monitor._filled == 0 and manager._real_forwards == 0 and fired == []
    forward(_runner(6), _batch(0))  # another rank ran tokens: commits
    assert monitor._filled == 1 and manager._real_forwards == 1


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


def test_wrapper_reads_no_dp_tokens_without_decode_stats(monkeypatch):
    """Flag off, only the sync's prefill OR is read (a sync without the token
    row is fine), and the prefill schedule runs as before: a local prefill
    commits, a decode step neither commits nor advances."""
    monitor, manager, fired = _setup(interval=4, window=4)
    forward = _wrapped_forward(monkeypatch, manager)
    prefill = SimpleNamespace(step_dp_sync=SimpleNamespace(any_rank_has_prefill=True))
    decode = SimpleNamespace(step_dp_sync=SimpleNamespace(any_rank_has_prefill=False))
    forward(decode, _batch(4))
    assert monitor._filled == 0
    forward(prefill, _batch(4, prefill=4))
    assert monitor._filled == 1 and fired == []
    forward(prefill, _batch(4, prefill=4))
    assert len(fired) == 1


@pytest.mark.parametrize("decode_stats", ["0", "1"])
@pytest.mark.parametrize("published", [False, True])
def test_a_failed_forward_commits_nothing_and_raises_its_own_error(
    monkeypatch, decode_stats, published
):
    """A forward that raises neither commits load nor advances either
    schedule, and its own exception reaches the caller: on the first forward
    no DP sync is stashed yet (a missing sync must not mask the error), later
    the last step's is (its tokens must not commit or advance)."""
    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", decode_stats)
    monitor, manager, fired = _setup(interval=4, window=4)
    advanced = []
    manager._gen = iter(lambda: advanced.append(1), object())  # counts steps
    monkeypatch.setattr(eplb, "_MANAGER", manager)
    error = ValueError("forward failed")

    @eplb.with_eplb_forward_monitor
    def forward(runner, batch):
        manager.monitor.record(
            layer_id=0,
            topk_physical=torch.tensor([[0], [1]], dtype=torch.int32),
            num_physical=2,
        )
        raise error

    runner = (
        _runner(16, has_prefill=True)
        if published
        else SimpleNamespace(step_dp_sync=None)
    )
    for _ in range(3):
        with pytest.raises(ValueError) as raised:
            forward(runner, _batch(8, prefill=8))
        assert raised.value is error
    assert monitor._filled == 0 and monitor._slot == 0
    assert advanced == [] and fired == []
    assert manager._real_forwards == 0 and manager._group_tokens_seen == 0


# ------------------------------------- the step's DP sync, from prepare_model


@pytest.fixture(scope="module")
def runner_module():
    with atom_without_aiter() as load:
        yield load("atom.model_engine.model_runner")


def _prepared_runner(runner_module, monkeypatch, sync):
    """A ModelRunner whose real `prepare_model` runs a decode step with
    ``sync`` as the step's DP sync, every other producer stubbed (as in
    test_spec_prefill_status_wait)."""
    status = (np.zeros(2, np.int32), np.zeros(2, np.int32))
    carried = SimpleNamespace(deferred_curr=np.arange(2), deferred_prev=np.arange(2))
    processor = object.__new__(runner_module.tokenIDProcessor)
    processor.runner = SimpleNamespace(h2d_groups=None)
    processor.batch_info = SimpleNamespace(np=np.zeros(3, np.int32))
    processor.draft_tokens_per_seq = 0
    processor.draft_query_rows_per_seq = 0
    processor._stage_input_ids = lambda b, q, group: ("ids", carried)
    processor.recv_spec_status = lambda: tuple(a.copy() for a in status)
    processor.prev_batch = SimpleNamespace(total_seqs_num=2)
    processor.prev_rejected_num = processor.prev_bonus_num = None
    processor.spec_status_owed = False
    mode = SimpleNamespace(
        sync=sync,
        is_prefill=False,
        running_bs=2,
        running_tokens=4,
        decode_ubatch_slices=None,
        max_seqlen_q=2,
    )
    monkeypatch.setattr(
        runner_module, "ForwardMode", SimpleNamespace(decide=lambda **_: mode)
    )
    runner = runner_module.ModelRunner.__new__(runner_module.ModelRunner)
    runner.config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=1),
        enable_tbo=False,
        enable_tbo_decode=False,
        enable_dwdp=False,
    )
    runner.enforce_eager = True
    runner.capture_sizes_np = np.array([], np.int64)
    runner.running_tokens_per_dp_rank = np.zeros(1, np.int64)
    runner.tbo_decode_graphs = False
    runner.step_dp_sync = None  # as `__init__` leaves it
    runner.attn_metadata_builder = SimpleNamespace(
        step_needs_eager=lambda b: False,
        query_lengths=lambda *a: None,
        prepare_query_metadata=lambda *a: {},
        consumes_device_verdict=lambda *a: False,
        settles_spec_status=lambda *a: False,
        take_spec_status=lambda processor: None,
    )
    runner.h2d_groups = {"token_inputs": SimpleNamespace(set_counts=lambda c: None)}
    runner.tokenID_processor = processor
    runner._dspark_apply_q_bucket = lambda b: None
    runner._local_tbo_eligibility = lambda b: (False, False, 0, 0)
    runner._producer_graph_shapes = lambda: None
    runner._cut_ubatches = lambda m, b: m
    runner.prepare_sample = lambda b, group: (None, None, None, True, False)
    runner.prepare_inputs = lambda *a, **k: None
    return runner


def _decode_batch():
    return SimpleNamespace(
        total_seqs_num=2,
        total_seqs_num_prefill=0,
        req_ids=[7, 8],
        is_dummy_run=False,
        is_mixed=False,
        total_tokens_num=4,
        total_tokens_num_prefill=0,
        total_tokens_num_decode=4,
        has_prefill=False,
        num_spec_step=1,
        produces_output=lambda: True,
        num_rejected=np.zeros(2, np.int32),
        num_bonus=np.zeros(2, np.int32),
        counts=None,
    )


@pytest.mark.parametrize("decode_stats", ["0", "1"])
def test_wrapper_reads_the_sync_prepare_model_stashed(
    runner_module, monkeypatch, decode_stats
):
    """Through the real `ModelRunner.prepare_model`: the wrapper reads the
    step's DP sync it stashed, the group's tokens under decode stats (the arm
    point counts them) and its prefill OR otherwise (a prefill on another
    rank advances the prefill schedule of this decode rank)."""
    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", decode_stats)
    monkeypatch.setenv("ATOM_EPLB_DECODE_ARM_TOKENS", "30")
    monitor, manager, _ = _setup(interval=4, window=4)
    advanced = []
    manager._gen = iter(lambda: advanced.append(1), object())  # counts steps
    sync = _sync([4, 12], has_prefill=True)
    runner = _prepared_runner(runner_module, monkeypatch, sync)
    monkeypatch.setattr(eplb, "_MANAGER", manager)

    @eplb.with_eplb_forward_monitor
    def forward(runner, batch):
        runner_module.ModelRunner.prepare_model(runner, batch)
        manager.monitor.record(
            layer_id=0,
            topk_physical=torch.tensor([[0], [0], [1], [0]], dtype=torch.int32),
            num_physical=2,
        )

    forward(runner, _decode_batch())
    assert runner.step_dp_sync is sync
    forward(runner, _decode_batch())
    if decode_stats == "1":
        # Held until 30 group tokens, armed on the second step (32).
        assert manager._group_tokens_seen == 32 and manager.armed
        assert advanced == []
    else:
        # Not committed (a local decode), but the DP group's prefill advanced
        # the prefill schedule on both steps.
        assert monitor._filled == 0 and len(advanced) == 2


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


def _fusion_quant_config():
    """V4.1's MXFP4 routed experts with an MXFP8 shared expert."""
    mx = quant_spec.QuantType.per_1x32

    dtypes = {"mtp.1.ffn.shared_experts": "fp8", "mtp.1.ffn.experts": "fp4x2"}

    def _spec(prefix, check_children=False):
        # Only the draft layer's own prefixes: a gate that asks another one
        # (e.g. without ``.ffn``) fails rather than reading a fallback spec.
        if prefix not in dtypes:
            raise KeyError(f"unexpected quant prefix {prefix!r}")
        dtype = dtypes[prefix]
        return SimpleNamespace(
            quant_type=mx, quant_dtype=quant_spec.d_dtypes.get(dtype), is_dynamic=False
        )

    return SimpleNamespace(get_layer_quant_config=_spec)


@pytest.fixture
def aiter_stand_ins():
    """The stand-in AITER these tests' modules were loaded against, for the
    `quant_spec.QuantType` they resolve at call time (the fake quant config
    and the fusion gate both read it). It is lazy and put back after the
    module-level load, so without this its first read imports AITER: run
    alone, or on another xdist worker, the test failed with no `aiter`, and
    passed only behind a test that had installed the stand-ins first."""
    with atom_under_stubs():
        yield


@pytest.fixture
def eplb_mori_dp(monkeypatch, aiter_stand_ins):
    """A global EPLB on MoRI DP + EP (8 ranks): the config the fusion gate
    reads, under the stand-in AITER."""
    # Distinct dtypes (the stand-in AITER's are one object).
    monkeypatch.setattr(quant_spec, "d_dtypes", {"fp8": "fp8", "fp4x2": "fp4x2"})
    monkeypatch.setattr(
        topk,
        "get_current_atom_config",
        lambda: SimpleNamespace(
            parallel_config=SimpleNamespace(data_parallel_size=8),
            moe_ep_flatten_tp_across_dp=False,
            moe_all2all_backend="mori",
            enable_expert_parallel=True,
            eplb_enable=True,
            quant_config=None,
        ),
    )


@pytest.mark.parametrize("fuse_mxfp8", ["0", "1"])
def test_dspark_draft_layers_get_eplb_slots_only_with_a_fused_shared_expert(
    monkeypatch, eplb_mori_dp, fuse_mxfp8
):
    """EPLB never places a draft layer, so its MoE takes no redundant slots
    (they would widen its layout off MegaMoE's fused routes) -- unless its
    shared expert is fused, as ATOM_FUSE_MXFP8_SHARED_INTO_MXFP4 makes it:
    then it keeps EPLB's layout, as before decode statistics."""
    monkeypatch.setenv("ATOM_FUSE_MXFP8_SHARED_INTO_MXFP4", fuse_mxfp8)
    seen = {}

    def _block_init(self, config, spec, prefix="", **kwargs):
        nn.Module.__init__(self)
        seen.update(kwargs)

    monkeypatch.setattr(v41_dspark.Block, "__init__", _block_init)
    config = SimpleNamespace(num_nextn_predict_layers=3)
    v41_dspark.DraftBlock(
        config,
        SimpleNamespace(),
        1,
        prefix="mtp.1",
        moe_quant_config=_fusion_quant_config(),
    )
    assert seen["enable_eplb"] is (fuse_mxfp8 == "1")


@pytest.mark.parametrize("fuse_mxfp8", ["0", "1"])
def test_dspark_draft_layout_passes_the_mori_v2_local_replica_check(
    monkeypatch, eplb_mori_dp, fuse_mxfp8
):
    """Global EPLB, MegaMoE's MoRI dispatch outside the compact plan (no
    LOCAL_REPLICA rows), the draft's shared expert fused or not: the draft
    layer's layout is never the LOCAL_REPLICA that dispatch refuses. Built off
    EPLB, a fused one would be."""
    monkeypatch.setenv("ATOM_FUSE_MXFP8_SHARED_INTO_MXFP4", fuse_mxfp8)
    monkeypatch.setattr(mori_pf, "accepts_local_replica_shared_expert", lambda: False)
    qc = _fusion_quant_config()
    fused = topk.is_rocm_aiter_fusion_shared_expert_enabled_for_quant_config(
        qc, "mtp.1.ffn.shared_experts", "mtp.1.ffn.experts"
    )
    assert fused is (fuse_mxfp8 == "1")

    def _layout(eplb_enabled):
        return expert_layout.MoEExpertLayout.make(
            num_routed=256,
            num_fused_shared_experts=int(fused),
            num_configured_redundant=8,
            ep_size=8,
            use_all2all=True,
            eplb_enabled=eplb_enabled,
        )

    draft = _layout(v41_dspark.draft_eplb_slots(qc, "mtp.1"))
    mori_pf.refuse_unsupported_local_replica(draft)
    mode = expert_layout.SharedExpertMode
    assert draft.mode is (mode.EPLB_ROUTED if fused else mode.NONE)
    if fused:
        with pytest.raises(NotImplementedError):
            mori_pf.refuse_unsupported_local_replica(_layout(False))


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


def _layout(redundant, experts):
    return mega._redundant_decode_layout(
        SimpleNamespace(num_redundant_experts=redundant),
        world=8,
        model_dim=4096,
        inter_dim=2048,
        experts=experts,
        topk=6,
        quant="a8w4",
        swiglu_limit=0.0,
    )


def test_decode_capacity_serves_a_fused_redundant_layout(fused):
    fused.layouts = {392}
    assert _layout(8, 392)
    assert _layout(8, 392)
    assert fused.asked == [392]  # asked once per layout, not once per call


def test_decode_capacity_stays_off_where_aiter_does_not_fuse(fused):
    assert not _layout(8, 392)


def test_decode_capacity_needs_48_routed_experts_a_rank(fused):
    fused.layouts = {400}
    assert not _layout(8, 400)
    assert fused.asked == []
