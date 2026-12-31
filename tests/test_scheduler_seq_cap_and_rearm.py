# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU unit tests for scheduler_max_num_seqs and PrefillDelayer re-arming."""

import argparse
from types import SimpleNamespace
from unittest import mock

from aiter_stub import stubbed_aiter
from conftest import MockConfig

from atom.model_engine.prefill_delayer import PrefillDelayer, PrefillProbe

with stubbed_aiter():
    from atom.model_engine.arg_utils import EngineArgs
    from atom.model_engine.scheduler import Scheduler

MAX_BATCHED = 16384
PREFILL_ONLY = 11
PREFILL_BUDGET = 12
FULL_CHUNK = 13
QUEUED_PREFILL = 14


def _make_delayer(**kw):
    defaults = {
        "dp_size": 4,
        "cpu_group": SimpleNamespace(rank=lambda: 0),
        "max_num_batched_tokens": MAX_BATCHED,
        "target_fill": 0.9,
        "ttft_max_ticks": 200,
        "partial_max_ticks": 100,
        "stall_ticks": 10,
        "kv_high_watermark": 0.9,
        "prefill_decode_interval": 12,
        "prefill_ramp": True,
        "prefill_rearm_target": 1024,
        "admit_policy": "interval",
    }
    defaults.update(kw)
    return PrefillDelayer(**defaults)


def _call(
    delayer,
    *,
    g_running_dec,
    n_full,
    kv_usage=0.5,
    prefill_only=0,
    prefillable=True,
):
    def fake_all_reduce(tensor, op=None, group=None):
        tensor[0] = delayer.dp_size if prefillable else 0
        tensor[1] = MAX_BATCHED * delayer.dp_size if prefillable else 0
        tensor[2] = g_running_dec
        tensor[3] = 1 if kv_usage >= delayer.kv_high_watermark else 0
        tensor[PREFILL_ONLY] = prefill_only
        tensor[PREFILL_BUDGET] = MAX_BATCHED * delayer.dp_size if prefillable else 0
        tensor[FULL_CHUNK] = n_full
        tensor[QUEUED_PREFILL] = tensor[1]
        return tensor

    found = PrefillProbe(True, MAX_BATCHED if n_full else 0, int(bool(n_full)), False)
    with mock.patch("torch.distributed.all_reduce", fake_all_reduce):
        return delayer.should_allow_prefill(
            prefillable=prefillable,
            pending_tokens=MAX_BATCHED if prefillable else 0,
            running_decode_batch=g_running_dec // delayer.dp_size,
            kv_usage=kv_usage,
            has_partial=False,
            oldest_waiting_age_ms=0.0,
            prefill_budget=MAX_BATCHED,
            free_slots=1,
            probe=lambda: found,
            read_kv_usage=lambda: kv_usage,
        ).allow


def test_rearm_disabled_unless_ramp_interval_and_dp_gt_1():
    assert _make_delayer(prefill_rearm_target=0)._rearm_target == 0
    assert _make_delayer(prefill_ramp=False)._rearm_target == 0
    assert _make_delayer(dp_size=1, cpu_group=None)._rearm_target == 0
    assert _make_delayer(admit_policy="adaptive")._rearm_target == 0
    assert _make_delayer(dp_size=4, prefill_rearm_target=1024)._rearm_target == 4096


def test_rearm_state_transitions_and_firing():
    d = _make_delayer(dp_size=4, prefill_rearm_target=1024, prefill_decode_interval=12)

    # First call is the unconditional warmup seed.
    assert _call(d, g_running_dec=0, n_full=4) is True

    # Below target (4096) and 3/4 ranks full (n_full=3): fires via ramp
    # immediately when decode_interval_remaining == 0.
    assert _call(d, g_running_dec=2000, n_full=3) is True
    assert d._rearm_reason == "active"

    # A prefill-only step arms decode_interval_remaining=12; the very next
    # tick holds once so at least one decode step runs before re-firing.
    assert _call(d, g_running_dec=2000, n_full=4, prefill_only=4) is False
    assert d._rearm_reason == "active"
    # On the subsequent tick, remaining (11) < interval (12) -> re-arm fires.
    assert _call(d, g_running_dec=2000, n_full=4, prefill_only=0) is True
    assert d._decode_interval_remaining == 0

    # At or above target (4096) with interval armed: does NOT ramp-fire.
    assert _call(d, g_running_dec=4096, n_full=4, prefill_only=4) is False
    assert d._rearm_reason == "target"

    # Low backlog (2/4 < 3/4): transitions to low_backlog and respects interval.
    assert _call(d, g_running_dec=2000, n_full=2, prefill_only=0) is False
    assert d._rearm_reason == "low_backlog"

    # KV high watermark suppresses ramp re-arming so decode interval still holds.
    assert (
        _call(d, g_running_dec=2000, n_full=4, kv_usage=0.95, prefill_only=0) is False
    )
    assert d._rearm_reason == "kv_high"


def test_cli_args_parse_scheduler_cap_and_rearm_target():
    parser = argparse.ArgumentParser()
    EngineArgs.add_cli_args(parser)
    parsed = parser.parse_args(
        [
            "--max-num-seqs",
            "2048",
            "--scheduler-max-num-seqs",
            "1024",
            "--prefill-rearm-target",
            "1024",
        ]
    )
    ea = EngineArgs.from_cli_args(parsed)
    assert ea.max_num_seqs == 2048
    assert ea.scheduler_max_num_seqs == 1024
    assert ea.prefill_rearm_target == 1024


def test_scheduler_enforces_scheduler_max_num_seqs_cap():
    cfg = MockConfig(max_num_seqs=2048, max_num_batched_tokens=16384)
    cfg.scheduler_max_num_seqs = 1024
    sched = Scheduler(cfg)
    assert sched.max_num_seqs == 1024

    cfg2 = MockConfig(max_num_seqs=2048, max_num_batched_tokens=16384)
    cfg2.scheduler_max_num_seqs = 4096
    sched2 = Scheduler(cfg2)
    assert sched2.max_num_seqs == 2048


def test_prefill_delayer_from_config_wires_rearm_target(monkeypatch):
    monkeypatch.setenv("ATOM_PREFILL_DECODE_INTERVAL", "4")
    monkeypatch.setenv("ATOM_PREFILL_INITIAL_RAMP", "1")
    cfg = MockConfig(
        max_num_batched_tokens=MAX_BATCHED,
        prefill_admit_policy="interval",
        prefill_rearm_target=512,
    )
    d = PrefillDelayer.from_config(
        cfg,
        dp_size=4,
        cpu_group=SimpleNamespace(rank=lambda: 0),
        exchange_prefill_costs=False,
    )
    assert d._rearm_target == 2048


def test_scheduler_max_num_seqs_caps_prefill_admission():
    from atom.model_engine.sequence import Sequence

    cfg = MockConfig(
        max_num_seqs=8,
        scheduler_max_num_seqs=2,
        max_num_batched_tokens=1024,
        num_kvcache_blocks=64,
        kv_cache_block_size=16,
    )
    sched = Scheduler(cfg)
    assert sched.max_num_seqs == 2
    for i in range(4):
        sched.add(Sequence([i + 1] * 8, block_size=16))
    batch, _ = sched.schedule()
    assert batch.total_seqs_num_prefill == 2
    assert len(sched.running) == 2
    assert len(sched.waiting) == 2


def test_prefill_scheduler_enforces_scheduler_max_num_seqs_cap():
    from atom.model_engine.scheduler import PrefillScheduler

    cfg = MockConfig(
        max_num_seqs=2048,
        scheduler_max_num_seqs=512,
        max_num_batched_tokens=16384,
    )
    sched = PrefillScheduler(cfg)
    assert sched.max_num_seqs == 512

    cfg2 = MockConfig(
        max_num_seqs=2048,
        scheduler_max_num_seqs=4096,
        max_num_batched_tokens=16384,
    )
    sched2 = PrefillScheduler(cfg2)
    assert sched2.max_num_seqs == 2048


def test_config_validation_rejects_invalid_cap_and_rearm_target():
    import pytest

    from atom.config import Config, resolve_scheduler_max_num_seqs

    assert (
        resolve_scheduler_max_num_seqs(
            SimpleNamespace(max_num_seqs=2048, scheduler_max_num_seqs=1024)
        )
        == 1024
    )
    assert (
        resolve_scheduler_max_num_seqs(
            SimpleNamespace(max_num_seqs=2048, scheduler_max_num_seqs=None)
        )
        == 2048
    )

    ea = EngineArgs(
        model="dummy",
        max_num_seqs=2048,
        scheduler_max_num_seqs=1024,
        prefill_rearm_target=512,
    )
    kwargs = ea._get_engine_kwargs()
    assert kwargs["scheduler_max_num_seqs"] == 1024
    assert kwargs["prefill_rearm_target"] == 512

    # Real Config.__post_init__ rejection checks using monkeypatched model loading.
    with (
        mock.patch("atom.config.os.path.isdir", return_value=False),
        mock.patch("atom.config.AutoConfig.from_pretrained") as mock_ac,
    ):
        mock_ac.return_value = SimpleNamespace(
            max_position_embeddings=4096,
            model_type="llama",
            architectures=["LlamaForCausalLM"],
            num_hidden_layers=2,
            num_attention_heads=8,
            num_key_value_heads=8,
            hidden_size=512,
        )
        with pytest.raises(ValueError, match="prefill_rearm_target must be >= 0"):
            Config(model="dummy", prefill_rearm_target=-1)
        with pytest.raises(ValueError, match="scheduler_max_num_seqs must be >= 1"):
            Config(model="dummy", scheduler_max_num_seqs=0)


def test_config_warns_when_prefill_rearm_target_prerequisites_unmet(
    monkeypatch, caplog
):
    import logging

    from atom.config import Config

    fake_hf = SimpleNamespace(
        max_position_embeddings=4096,
        model_type="llama",
        architectures=["LlamaForCausalLM"],
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=8,
        hidden_size=512,
    )

    def _build(**kw):
        with (
            mock.patch("atom.config.os.path.isdir", return_value=False),
            mock.patch("atom.config.AutoConfig.from_pretrained", return_value=fake_hf),
            mock.patch.object(Config, "_init_moe_backend", side_effect=StopIteration),
        ):
            try:
                Config(model="dummy", **kw)
            except StopIteration:
                pass

    # Unmet env prerequisites (default interval=0, ramp=0) emit warning.
    monkeypatch.setenv("ATOM_ENABLE_PREFILL_DELAYER", "1")
    monkeypatch.setenv("ATOM_PREFILL_DECODE_INTERVAL", "0")
    monkeypatch.setenv("ATOM_PREFILL_INITIAL_RAMP", "0")
    with caplog.at_level(logging.WARNING):
        _build(prefill_rearm_target=512)
    assert any(
        "prefill_rearm_target=512 will be ignored" in r.message for r in caplog.records
    )

    # All prerequisites met (including DP-attention before layout_engines folds dp_size): no warning.
    caplog.clear()
    monkeypatch.setenv("ATOM_PREFILL_DECODE_INTERVAL", "8")
    monkeypatch.setenv("ATOM_PREFILL_INITIAL_RAMP", "1")
    with caplog.at_level(logging.WARNING):
        _build(
            prefill_rearm_target=512,
            tensor_parallel_size=4,
            enable_dp_attention=True,
            prefill_admit_policy="interval",
        )
    assert not any("prefill_rearm_target" in r.message for r in caplog.records)


def test_rearm_warns_when_prerequisites_unmet_and_fires_on_zero_decode(caplog):
    import logging

    with caplog.at_level(logging.WARNING):
        d_off = _make_delayer(prefill_decode_interval=0, prefill_rearm_target=512)
    assert d_off._rearm_target == 0
    assert any("prefill_rearm_target=512 ignored" in r.message for r in caplog.records)

    # After warmup with interval armed, g_running_dec==0 fires immediately while active.
    d = _make_delayer(dp_size=4, prefill_rearm_target=1024, prefill_decode_interval=12)
    assert _call(d, g_running_dec=0, n_full=4) is True  # warmup
    assert _call(d, g_running_dec=0, n_full=4, prefill_only=4) is True
    assert d._rearm_reason == "active"
    assert d._decode_interval_remaining == 0


def test_prefix_spread_router_uses_scheduler_max_num_seqs_cap(monkeypatch):
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
    from atom.kv_transfer.offload.tier import OffloadTierProfile
    from atom.model_engine.engine_core_mgr import CoreManager

    monkeypatch.setenv("ATOM_FRONTEND_PREFIX_HASH", "1")
    cfg = MockConfig(
        max_num_seqs=2048,
        scheduler_max_num_seqs=1024,
        dp_load_balance="prefix_spread",
        enable_prefix_caching=True,
    )
    tier = OffloadTierProfile(loads=False, min_load_tokens=0, load_chunk_tokens=1)
    mgr = object.__new__(CoreManager)
    mgr._dp_lb_strategy = "prefix_spread"
    mgr.local_engine_count = 4
    mgr._dp_session_affinity_enabled = False
    with (
        mock.patch.object(KVConnectorFactory, "offload_tier", return_value=tier),
        mock.patch.object(KVConnectorFactory, "pool_sharing", return_value=None),
    ):
        router = mgr._build_prefix_router(cfg)
    assert router.max_seqs == 1024
