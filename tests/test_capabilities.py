# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Capability discovery: the worker report and the engine-wide intersection.

The load-bearing decision is that engine-wide features are the **intersection**
of the per-rank sets, never the union. A feature present on only some ranks
cannot be driven by a collective -- the ranks that have it would sit in one
collective while the rest went elsewhere, deadlocking the group with no error.
So advertising it is worse than not knowing about it.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from atom.model_engine.capabilities import (
    COLLECTIVE_RPC_PROTOCOL_VERSION,
    EngineCapabilities,
    WorkerCapabilities,
)
from atom.rollout.capabilities import CapabilityProviderMixin
from atom.rollout.weight_updater import WeightUpdaterMixin
from atom.utils.selector import Family

# ── harness ────────────────────────────────────────────────────────────────


class _Parallel:
    data_parallel_size = 2
    data_parallel_rank_local = 1
    pipeline_parallel_size = 1


class _Config:
    tp_world_size = 4
    pipeline_parallel_size = 3
    prefill_context_parallel_size = 2
    kv_cache_dtype = "fp8"
    speculative_config = None
    parallel_config = _Parallel()


def _model(fp8):
    layer = nn.Module()
    dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    layer.weight = nn.Parameter(torch.zeros(2, 2, dtype=dtype), requires_grad=False)
    if fp8:
        layer.weight_scale = nn.Parameter(torch.ones(1), requires_grad=False)
        layer.quant_type = SimpleNamespace(name="per_Token")
    model = nn.Module()
    model.layer = layer
    return model


def _fp8_experts_model():
    """An MoE whose FP8 experts a sync requantizes, and nothing else in FP8:
    FusedMoE keeps ``w13_weight_scale`` / ``w2_weight_scale``, no ``weight_scale``."""
    experts = nn.Module()
    for name in ("w13_weight", "w2_weight"):
        fp8 = torch.zeros(2, 4, 4, dtype=torch.float8_e4m3fn)
        setattr(experts, name, nn.Parameter(fp8, requires_grad=False))
        scale = nn.Parameter(torch.ones(2, 4, 1), requires_grad=False)
        setattr(experts, f"{name}_scale", scale)
    experts.requantizes_synced_experts = lambda: True
    model = nn.Module()
    model.experts = experts
    return model


class _Runner(CapabilityProviderMixin):
    """A runner exposing a chosen subset of the advertised methods."""

    # Inherited by every RLHFModelRunner, quantised or not.
    _is_fp8_param = staticmethod(WeightUpdaterMixin._is_fp8_param)
    _requantized_on_sync = WeightUpdaterMixin._requantized_on_sync
    _sync_target_model = WeightUpdaterMixin._sync_target_model
    _reload_topology_refusal = WeightUpdaterMixin._reload_topology_refusal
    _checkpoint_format_refusal = WeightUpdaterMixin._checkpoint_format_refusal
    attn_family = Family.MHA

    def __init__(self, rank=0, methods=(), fp8=False, vocab=0):
        self.rank = rank
        self.config = _Config()
        self.model = _model(fp8)
        self._true_vocab_size = vocab
        for name in methods:
            setattr(self, name, lambda *a, **k: None)

    # Every RLHFModelRunner has both; these take any sync.
    def _reload_refusal(self):
        return None

    def _rdma_receive_refusal(self):
        return None


def _worker(rank, methods=(), features=(), version=None):
    return WorkerCapabilities(
        protocol_version=(
            COLLECTIVE_RPC_PROTOCOL_VERSION if version is None else version
        ),
        tp_rank=rank,
        dp_rank_local=0,
        methods=frozenset(methods),
        features=frozenset(features),
    )


# ── the worker report ──────────────────────────────────────────────────────


def test_a_worker_reports_its_version_and_position():
    report = _Runner(rank=3).get_worker_capabilities()
    assert report["protocol_version"] == COLLECTIVE_RPC_PROTOCOL_VERSION
    assert report["tp_rank"] == 3
    assert report["dp_rank_local"] == 1  # from parallel_config, not guessed


def test_it_reports_only_safe_methods_that_actually_exist():
    report = _Runner(
        methods=(
            "configure_hidden_states",
            "clear_kv_cache",
            "release_memory",
            "update_weights_from_ipc",
        )
    ).get_worker_capabilities()
    # The other methods need EngineUtilityHandler to maintain engine state
    # around them, so offering them through collective_rpc would bypass it.
    assert set(report["methods"]) == {
        "configure_hidden_states",
        "get_worker_capabilities",
    }
    assert "update_weights" not in report["methods"]


def test_it_does_not_advertise_private_helpers():
    """A dir() sweep would turn every refactor into a capability change, and
    would offer methods that are not safe to drive from outside."""
    runner = _Runner(methods=("clear_kv_cache",))
    runner._secret_helper = lambda: None
    report = runner.get_worker_capabilities()
    assert all(not m.startswith("_") for m in report["methods"])
    assert "_secret_helper" not in report["methods"]


def test_features_are_reported_separately_from_methods():
    """`_is_fp8_param` existing says the code path is there; it does not say
    this particular runner is quantised. Features carry that."""
    plain = _Runner().get_worker_capabilities()
    assert "fp8_weight_update" not in plain["features"]
    assert "vocab_masking" not in plain["features"]

    rich = _Runner(fp8=True, vocab=151936).get_worker_capabilities()
    assert "fp8_weight_update" in rich["features"]
    assert "vocab_masking" in rich["features"]


def test_pause_generation_is_asked_for_where_every_feature_is():
    assert "pause_generation" in _Runner().get_worker_capabilities()["features"]


def test_fp8_is_claimed_by_the_weights_not_by_the_helper():
    """The helper's existence was the test, and every runner has it, so every
    BF16 runner advertised FP8 weight updates it does not do."""
    bf16 = _Runner()
    assert callable(bf16._is_fp8_param)
    assert "fp8_weight_update" not in bf16.get_worker_capabilities()["features"]

    bf16.model = None  # nothing loaded: nothing claimed, and no raise
    assert "fp8_weight_update" not in bf16.get_worker_capabilities()["features"]


def test_fp8_experts_a_sync_requantizes_claim_fp8_weight_update():
    """A rollout whose only FP8 weights are the experts a sync requantizes
    (ptpc_fp8 with the experts alone quantized) does FP8 weight updates;
    asking ``_is_fp8_param`` alone missed it, FusedMoE having no
    ``weight_scale``."""
    runner = _Runner()
    runner.model = _fp8_experts_model()
    assert "fp8_weight_update" in runner.get_worker_capabilities()["features"]

    runner.model.experts.requantizes_synced_experts = lambda: False
    assert "fp8_weight_update" not in runner.get_worker_capabilities()["features"]


def test_rdma_is_claimed_where_the_receiver_takes_a_stream():
    """The receiver decides, and says why where it does not take one."""
    runner = _Runner()
    assert "rdma_weight_receive" in runner.get_worker_capabilities()["features"]

    runner._rdma_receive_refusal = lambda: "pipeline_parallel_size=2"
    report = runner.get_worker_capabilities()
    assert "rdma_weight_receive" not in report["features"]
    assert report["unavailable"]["rdma_weight_receive"] == "pipeline_parallel_size=2"


def test_checkpoint_format_sync_is_claimed_only_where_every_layer_restores():
    class _PostProcesses(nn.Module):
        def process_weights_after_loading(self):
            pass

    runner = _Runner(fp8=True)
    runner.config.prefill_context_parallel_size = 1
    report = runner.get_worker_capabilities()
    assert "checkpoint_format_weight_update" in report["features"]
    assert "checkpoint_format_weight_update" not in report["unavailable"]

    runner.model.layer.extra = _PostProcesses()  # and says nothing of a sync
    report = runner.get_worker_capabilities()
    assert "checkpoint_format_weight_update" not in report["features"]
    # With the reason, for a caller that needs the sync.
    assert "_PostProcesses" in report["unavailable"]["checkpoint_format_weight_update"]

    runner.model = None
    report = runner.get_worker_capabilities()
    assert "checkpoint_format_weight_update" not in report["features"]


def test_the_report_is_plain_data():
    """It crosses the worker boundary, so it must not require both sides to
    share a class definition."""
    import pickle

    report = _Runner(fp8=True).get_worker_capabilities()
    assert isinstance(report, dict)
    assert pickle.loads(pickle.dumps(report)) == report


def test_weight_digests_cover_every_tensor_and_see_one_flipped_bit():
    """A sync check compares them before and after an update, so one bit of
    one tensor must show, under that tensor's name and no other."""

    class _Digester(_Runner):
        weight_digests = WeightUpdaterMixin.weight_digests

    runner = _Digester(fp8=True)
    runner.model.layer.register_buffer("cos_cache", torch.arange(4.0))
    before = runner.weight_digests()
    assert set(before) == {"layer.weight", "layer.weight_scale", "layer.cos_cache"}
    assert runner.weight_digests() == before
    runner.model.layer.weight.data.view(torch.uint8)[1, 1] ^= 1
    after = runner.weight_digests()
    assert {name for name in before if after[name] != before[name]} == {"layer.weight"}
    assert "weight_digests" in runner.get_worker_capabilities()["methods"]


def test_block_digests_compare_values_not_just_codes_and_scales():
    class _Digester(_Runner):
        weight_digests = WeightUpdaterMixin.weight_digests

    runner = _Digester(fp8=True)
    layer = runner.model.layer
    layer.quant_type = SimpleNamespace(name="per_1x128")
    layer.weight.data = torch.full((129, 256), 224.0).to(torch.float8_e4m3fn)
    layer.weight_scale.data = torch.tensor([[2.0, 1.0], [4.0, 2.0]])
    key = "layer.weight.dequantized"
    base = runner.weight_digests(dequantize_blocks=True)
    layer.weight.data[128:, 128:] = torch.full((1, 128), 448.0).to(layer.weight.dtype)
    layer.weight_scale.data[1, 1] = 1.0
    synced = runner.weight_digests(dequantize_blocks=True)
    assert synced[key] == base[key]
    assert synced["layer.weight"] != base["layer.weight"]
    assert synced["layer.weight_scale"] != base["layer.weight_scale"]
    layer.weight_scale.data[1, 1] = 0.5
    assert runner.weight_digests(dequantize_blocks=True)[key] != base[key]


def test_the_provider_is_mixed_into_the_rlhf_runner():
    """Otherwise get_capabilities() reaches a runner that cannot answer."""
    import ast
    import pathlib

    src = (
        pathlib.Path(__file__).resolve().parent.parent
        / "atom"
        / "rollout"
        / "model_runner_ext.py"
    ).read_text()
    cls = next(
        n
        for n in ast.parse(src).body
        if isinstance(n, ast.ClassDef) and n.name == "RLHFModelRunner"
    )
    bases = {b.id for b in cls.bases if isinstance(b, ast.Name)}
    assert "CapabilityProviderMixin" in bases, f"bases are {bases}"


# ── parsing a report ───────────────────────────────────────────────────────


def test_a_missing_field_degrades_rather_than_fails():
    """An older worker should report less, not break the negotiation."""
    caps = WorkerCapabilities.from_payload({"tp_rank": 2})
    assert caps.tp_rank == 2
    assert caps.protocol_version == 0
    assert caps.methods == frozenset()


def test_a_non_dict_report_is_rejected():
    with pytest.raises(TypeError, match="must be a dict"):
        WorkerCapabilities.from_payload(["not", "a", "dict"])


# ── the engine-wide intersection ───────────────────────────────────────────


def test_features_are_intersected_not_unioned():
    workers = [
        _worker(0, methods=("a", "b"), features=("fp8_weight_update",)),
        _worker(1, methods=("a",), features=()),
    ]
    caps = EngineCapabilities.from_workers(config=_Config(), workers=workers)

    assert caps.methods == frozenset({"a"})
    assert caps.features == frozenset()
    assert not caps.supports("b")
    assert not caps.supports("fp8_weight_update")


def test_what_was_dropped_is_still_reportable():
    """So someone debugging a 'missing' feature can tell present-but-partial
    from absent-everywhere."""
    workers = [
        _worker(0, methods=("a", "b"), features=("x",)),
        _worker(1, methods=("a",), features=()),
    ]
    caps = EngineCapabilities.from_workers(config=_Config(), workers=workers)
    assert caps.partial() == ("b", "x")


def test_a_capability_on_every_rank_is_advertised():
    workers = [_worker(r, methods=("a",), features=("x",)) for r in range(4)]
    caps = EngineCapabilities.from_workers(config=_Config(), workers=workers)
    assert caps.supports("a")
    assert caps.supports("x")
    assert caps.partial() == ()
    assert caps.worker_count == 4


def test_topology_comes_from_config_not_from_the_workers():
    caps = EngineCapabilities.from_workers(
        config=_Config(), workers=[_worker(0), _worker(1)]
    )
    assert caps.tp_world_size == 4  # config says 4 even though 2 workers replied
    assert caps.data_parallel_size == 2
    assert caps.pipeline_parallel_size == 3  # on Config, not parallel_config
    assert caps.prefill_context_parallel_size == 2
    assert caps.sequence_parallel_size == 1
    assert caps.workers_per_engine == 8
    assert caps.kv_cache_dtype == "fp8"

    # Ulysses SP keeps -pcp at 1 and runs over the PCP group's ranks.
    sp = _Config()
    sp.prefill_context_parallel_size, sp.sequence_parallel_size = 1, 4
    caps = EngineCapabilities.from_workers(config=sp, workers=[_worker(0)])
    assert caps.prefill_context_parallel_size == 1
    assert caps.sequence_parallel_size == 4
    assert caps.workers_per_engine == 16


def test_disagreeing_protocol_versions_are_fatal():
    """Negotiating across an incompatible wire contract is worse than refusing."""
    workers = [_worker(0), _worker(1, version=COLLECTIVE_RPC_PROTOCOL_VERSION + 1)]
    with pytest.raises(RuntimeError, match="disagree on the RPC protocol version"):
        EngineCapabilities.from_workers(config=_Config(), workers=workers)


def test_no_workers_is_an_error_not_an_empty_answer():
    with pytest.raises(ValueError, match="no worker capabilities"):
        EngineCapabilities.from_workers(config=_Config(), workers=[])


def test_negotiation_types_import_without_aiter():
    """Both layers must be importable on a machine with no GPU build; this
    module imported them at the top without stubbing AITER."""
    import sys

    for name in ("atom.model_engine.capabilities", "atom.rollout.capabilities"):
        assert name in sys.modules
        assert not hasattr(sys.modules[name], "MessageQueue")
