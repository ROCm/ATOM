# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""EP recording with CPU tensors, a synchronous copy and the real writer."""

import ast
import inspect
import logging
import textwrap
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from aiter_stub import atom_under_stubs

from atom.model_ops import ep_load
from atom.model_ops import ep_load_format as fmt
from atom.model_ops.expert_load_stats import ExpertLoadStats, count_physical_load
from atom.model_ops.fused_moe.expert_layout import MoEExpertLayout, determine_expert_map
from atom.models.muse_spark import ep_place
from tools import analyze_ep_load as analyzer


def _layer(
    index=0,
    rank=0,
    *,
    ep_size=2,
    dp=False,
    gathered=False,
    num_routed=4,
    top_k=2,
    shared=0,
    redundant=0,
    placed=False,
):
    layout = MoEExpertLayout.make(
        num_routed=num_routed,
        num_fused_shared_experts=shared,
        num_configured_redundant=redundant,
        ep_size=ep_size,
        use_all2all=dp and not gathered,
        eplb_enabled=placed,
    )
    _, expert_map = determine_expert_map(ep_size, rank, layout.num_routed_physical)
    layer = torch.nn.Module()
    layer.layer_id = index
    layer.prefix = f"model.layers.{index}.mlp.experts"
    layer.ep_load = None
    layer.use_ep = True
    layer.ep_size, layer.ep_rank = ep_size, rank
    layer.tp_size = 1
    layer.dp_size, layer.dp_rank = (ep_size, rank) if dp else (1, 0)
    layer.top_k = top_k
    layer.gathers_dp_rows = gathered
    layer.expert_map = expert_map
    layer.expert_layout = layout
    layer.moe_parallel_config = SimpleNamespace(
        pcp_merge=False, dp_logical_ratio=1, use_all2all_kernels=dp and not gathered
    )
    layer.quant_method = SimpleNamespace(
        apply=lambda **kwargs: kwargs["topk_ids"],
        decode_m_tile=lambda *args, **kwargs: 32,
    )
    layer._map_global_expert_id_to_local_expert_id = lambda expert: int(
        expert_map[expert]
    )
    return layer


def _runner(*layers, dp_size=1, rank=0, ep_size=2, **config):
    settings = {
        "torch_profiler_dir": "unused",
        "compilation_config": SimpleNamespace(traced_files=set()),
        "pipeline_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "sequence_parallel_size": 1,
        "tensor_parallel_size": ep_size // dp_size,
        "enable_dp_attention": dp_size > 1,
        "enable_tbo": False,
        "enable_tbo_decode": False,
        "enable_rapidserve": False,
        "enable_dwdp": False,
        "fake_eplb": False,
        "eplb_enable": False,
        "is_multinode_tp": False,
        "parallel_config": SimpleNamespace(
            data_parallel_size=dp_size,
            data_parallel_size_local=dp_size,
            data_parallel_rank=rank if dp_size > 1 else 0,
        ),
        **config,
    }

    def run_model(input_ids, batch):
        for layer, ids in zip(layers, input_ids):
            if hasattr(layer, "experts"):
                layer._route(ids)
            else:
                layer.quant_method.apply(layer=layer, topk_ids=ids)
        return "output"

    return SimpleNamespace(
        model=SimpleNamespace(modules=lambda: iter(layers)),
        config=SimpleNamespace(**settings),
        run_model=run_model,
        step_dp_sync=_sync([1] * dp_size),
    )


def _sync(tokens, *, prefill=False, finals=0):
    return SimpleNamespace(
        scheduled_tokens_per_dp_rank=np.array(tokens, dtype=np.int32),
        any_rank_has_prefill=prefill,
        prefill_across_dp=(prefill,) * len(tokens),
        max_final_requests_across_dp=finals,
    )


def _batch(tokens=1, *, prefill=False, dummy=False):
    return SimpleNamespace(
        is_dummy_run=dummy,
        total_tokens_num=tokens,
        total_seqs_num_prefill=int(prefill),
        total_seqs_num_decode=0 if prefill else tokens,
        total_tokens_num_prefill=tokens if prefill else 0,
        total_tokens_num_decode=0 if prefill else tokens,
    )


def _count(ids, *, counts, record_on, num_columns, gathered):
    if record_on.item():
        counts.add_(count_physical_load(ids[:, :num_columns], counts.numel()))


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    def slot(stats):
        return torch.empty_like(stats.counts), Mock(), None

    monkeypatch.setattr(ep_load, "_slot", slot)
    monkeypatch.setattr(ep_load, "triton", object())
    # Exercise the real binding, only replace the device op.
    with atom_under_stubs() as load:
        counter = load("atom.model_ops.ep_load_counter")
        monkeypatch.setattr(counter, "record_physical_load", _count)
        yield


def _read(directory):
    (path,) = directory.glob("ep_load_*.bin")
    return fmt.read_dump(path)


def _drain(dump):
    # Tiny CPU passes can fill the two slots faster than the OS schedules
    # the writer. Pace only tests that require a complete file.
    for _, _, pending in dump.slots:
        if pending is not None:
            pending.result(timeout=5)


def _start(runner, directory, manager=None):
    ep_load.attach_ep_load(runner, manager)
    dump = runner.ep_load_dump
    dump.start(directory)
    assert dump.active
    return dump


@pytest.mark.parametrize(
    "overrides, reason",
    [
        ({"enable_tbo": True}, "TBO"),
        ({"enable_tbo_decode": True}, "TBO"),
        ({"enable_rapidserve": True}, "RapidServe"),
        ({"enable_dwdp": True}, "DWDP"),
        ({"pipeline_parallel_size": 2}, "pipeline parallelism"),
        ({"prefill_context_parallel_size": 2}, "PCP"),
        ({"sequence_parallel_size": 2}, "Ulysses SP"),
        ({"fake_eplb": True}, "fake EPLB"),
        ({"eplb_enable": True}, "runtime and configuration"),
        ({"is_multinode_tp": True}, "multi-node TP"),
        ({"dp_size": 2, "enable_dp_attention": False}, "independent DP"),
        ({"dp_size": 2, "tensor_parallel_size": 2}, "TP=1"),
    ],
)
def test_unsupported_runner_is_unchanged(overrides, reason, caplog):
    layer = _layer()
    runner = _runner(layer, **overrides)
    original = runner.run_model, layer.quant_method.apply
    ep_load.attach_ep_load(runner)
    assert not hasattr(runner, "ep_load_dump") and layer.ep_load is None
    assert original == (runner.run_model, layer.quant_method.apply)
    assert reason in caplog.text


def test_off_never_inspects_or_wraps_the_model(monkeypatch):
    runner = _runner(torch_profiler_dir=None)
    runner.model.modules = Mock(side_effect=AssertionError("looked at model"))
    original = runner.run_model
    ep_load.attach_ep_load(runner)
    assert runner.run_model is original and not hasattr(runner, "ep_load_dump")
    runner.model.modules.assert_not_called()


def test_no_ep_is_info_only(caplog):
    runner = _runner(torch.nn.Linear(3, 2))
    with caplog.at_level(logging.INFO, logger="atom"):
        ep_load.attach_ep_load(runner)
    assert "no EP MoE layers" in caplog.text
    assert caplog.records[-1].levelno == logging.INFO


def test_no_profiler_dir_leaves_even_a_partial_eplb_placement_alone(monkeypatch):
    from atom.model_ops import eplb

    layers = [_layer(index, dp=True, placed=index < 20) for index in range(40)]
    manager = _manager(monkeypatch, layers[19])
    manager.target.layers = dict(enumerate(layers[:20]))
    eplb._bind_placed_layers([manager.target])
    runner = _runner(*layers, dp_size=2, eplb_enable=True, torch_profiler_dir=None)
    original = runner.run_model
    methods = [layer.quant_method.apply for layer in layers]
    bind = Mock(side_effect=AssertionError("unexpected standalone counter"))
    monkeypatch.setattr(ExpertLoadStats, "bind_record", bind)
    ep_load.attach_ep_load(runner, manager)
    bind.assert_not_called()
    assert original is runner.run_model and not hasattr(runner, "ep_load_dump")
    assert [layer.quant_method.apply for layer in layers] == methods
    assert all(layer.ep_load is None for layer in layers)
    assert not manager._commit_listeners
    assert not runner.config.compilation_config.traced_files
    manager.monitor.on_forward_start()
    ids = torch.tensor([[0, 3]], dtype=torch.int32)
    for layer in layers:
        eplb.eplb_map_and_record_fused(layer, ids)
    assert manager.monitor.stats.counts.tolist() == [[1, 0, 0, 1]] * 20
    assert all(not eplb.eplb_places(layer) for layer in layers[20:])


@pytest.mark.parametrize(
    "condition, reason",
    [
        ("missing_triton", "Triton"),
        ("mono", "mono-decode"),
        ("step_override", "StepOverride"),
        ("duplicate", "duplicate"),
        ("map", "expert map"),
        ("fused", "route_fused"),
        ("sp_mega", "SP MegaMoE"),
        ("simulated", "simulated DP"),
        ("replicas", "different local replicas"),
        ("shared_method", "share an expert method"),
        ("hooked", "already bound"),
        ("merge", "inconsistent EP"),
        ("unknown_dispatch", "unknown dispatch"),
        ("own_launch", "extension's launch"),
        ("nodes", "multi-node DP"),
        ("unknown_replay", "decoder replay"),
    ],
)
def test_a_late_refusal_leaves_all_layers_unbound(
    condition, reason, monkeypatch, caplog
):
    dp = condition in ("nodes", "unknown_dispatch")
    first = _layer(dp=dp)
    last = _layer(3, dp=dp, redundant=2 if condition == "replicas" else 0)
    runner = _runner(first, last, dp_size=2 if dp else 1)
    if condition == "missing_triton":
        monkeypatch.setattr(ep_load, "triton", None)
    elif condition == "step_override":
        runner._step_override = Mock()
    elif condition == "duplicate":
        last.layer_id = 0
    elif condition == "map":
        last.expert_map.fill_(-1)
    elif condition == "fused":
        outer = SimpleNamespace(
            experts=last,
            ep_load=None,
            use_native_slots=False,
            k1=True,
            prep_experts=True,
            use_k2_route=True,
            gate=SimpleNamespace(g1_w2=object()),
        )
        runner = _runner(first, outer, last)
    elif condition == "sp_mega":
        last.sp_mega_moe = object()
    elif condition == "simulated":
        last.moe_parallel_config.dp_logical_ratio = 2
    elif condition == "shared_method":
        last.quant_method = first.quant_method
    elif condition == "hooked":
        last.ep_load = object()
    elif condition == "merge":
        last.moe_parallel_config.pcp_merge = True
    elif condition == "unknown_dispatch":
        last.moe_parallel_config.use_all2all_kernels = False
    elif condition == "own_launch":
        from atom.model_ops import eplb

        eplb.own_expert_launch(last)
    elif condition == "nodes":
        runner.config.parallel_config.data_parallel_size_local = 1
    elif condition == "unknown_replay":
        last.replay = True
    original = first.quant_method.apply
    ep_load.attach_ep_load(runner, mono_decode_installed=condition == "mono")
    assert first.ep_load is None and first.quant_method.apply is original
    assert not hasattr(runner, "ep_load_dump") and reason in caplog.text


@pytest.mark.parametrize(
    "built, ready, enabled",
    [
        (False, None, False),
        (True, None, False),
        (True, True, False),
        (True, False, True),
    ],
)
def test_muse_sp_state_is_read_only(built, ready, enabled):
    text = SimpleNamespace(_sp_cfg_reason=None, _sp_built=built, _sp_ready=ready)
    experts = _layer()
    outer = SimpleNamespace(
        ep_load=None,
        experts=experts,
        top_k=2,
        use_native_slots=enabled,
        k1=False,
        _route=lambda x: (None, x),
        gate=SimpleNamespace(),
    )
    runner = _runner(outer, experts, text)
    ep_load.attach_ep_load(runner)
    assert (text._sp_built, text._sp_ready) == (built, ready)
    assert hasattr(runner, "ep_load_dump") == enabled
    assert experts.ep_load is None


def test_only_an_installed_counter_changes_the_traced_files(tmp_path):
    from atom.utils.backends import _hash_traced_files

    model = tmp_path / "model.py"
    model.write_text("# model source\n")
    base = {str(model)}
    for directory, allowed in ((None, True), ("one", False), ("two", True)):
        layer = _layer()
        del layer.ep_load  # no marker on an ordinary uninstrumented FusedMoE
        runner = _runner(layer, torch_profiler_dir=directory, enable_tbo=not allowed)
        files = runner.config.compilation_config.traced_files
        files.update(base)
        original = layer.quant_method.apply
        ep_load.attach_ep_load(runner)
        if directory is not None and allowed:
            assert layer.ep_load is not None
            assert files == base | {ep_load.__file__}
            assert _hash_traced_files(sorted(files)) != _hash_traced_files(sorted(base))
        else:
            assert not hasattr(layer, "ep_load")
            assert layer.quant_method.apply is original
            assert files == base


def test_muse_native_route_counts_original_topk_once_and_uses_checkpoint_ids(tmp_path):
    for rank in range(4):
        experts = _layer(0, rank, num_routed=256, ep_size=4, top_k=1)
        outer = SimpleNamespace(
            ep_load=None,
            experts=experts,
            top_k=8,
            gate=SimpleNamespace(),
            use_native_slots=True,
            _route=lambda x: (None, x),
        )
        assert ep_place.attach(outer, 0)
        runner = _runner(outer, experts, ep_size=4, rank=rank)
        original = experts.quant_method.apply
        dump = _start(runner, tmp_path / f"rank_{rank}")
        assert experts.ep_load is None and outer.ep_load is not None
        assert experts.quant_method.apply is original
        runner.run_model([torch.arange(8).reshape(1, 8)], _batch())
        dump.close()
        expected = np.argsort(ep_place.physical_ids(0)).tolist()
        layer = dump.header["layers"][0]
        assert layer["physical_to_logical"] == expected and layer["top_k"] == 8
    rows = list(analyzer.analyze(tmp_path))
    assert [row["routes"] for row in rows] == [8, 0, 0, 0]
    assert rows[0]["hottest_expert"] == expected[0]


def test_layer_binding_and_dummy_window_boundaries(tmp_path, monkeypatch):
    late = _layer(5, top_k=1)
    early = _layer(2)
    late.layer_id = None  # infer from prefix
    runner = _runner(late, early)
    labels = []

    @contextmanager
    def label(name):
        labels.append(name)
        yield

    monkeypatch.setattr(ep_load, "record_function", label)
    ep_load.attach_ep_load(runner)
    dump = runner.ep_load_dump
    inputs = [torch.tensor([[1, 0]]), torch.tensor([[2, 3]])]
    for _ in range(3):
        assert runner.run_model(inputs, _batch()) == "output"
    assert not labels and dump.forward_id == 0 and dump.stats.step_id == 3
    assert not list(tmp_path.iterdir())
    assert all(not event.record.called for _, event, _ in dump.slots)
    dump.stats.counts.fill_(2**31 - 2)
    dump.start(tmp_path)
    runner.run_model(inputs, _batch(dummy=True))
    assert runner.run_model(inputs, _batch()) == "output"
    dump.close()
    dump.close()
    runner.run_model(inputs, _batch())
    assert not dump.stats.profiling and dump.stats.step_id == 5 and len(labels) == 1
    assert analyzer.FORWARD.match(labels[0]).groups() == ("1", "0", "1", "3")
    header, records, closing = _read(tmp_path)
    assert [layer["layer_id"] for layer in header["layers"]] == [2, 5]
    assert records["step_id"].tolist() == [3]
    assert records["counts"].tolist() == [[[0, 0, 1, 1], [0, 1, 0, 0]]]
    assert closing["kind"] == fmt.END and closing["forward_id"] == 1
    dump.start(tmp_path / "next")
    runner.run_model(inputs, _batch())
    dump.close()
    _, rows, _ = _read(tmp_path / "next")
    assert rows["forward_id"].tolist() == [0] and rows["step_id"].tolist() == [5]


def test_target_failure_propagates_without_recording(tmp_path):
    runner = _runner(_layer())
    runner.run_model = Mock(side_effect=RuntimeError("target failure"))
    dump = _start(runner, tmp_path)
    with pytest.raises(RuntimeError, match="target failure"):
        runner.run_model([], _batch())
    dump.close()
    assert dump.stats.step_id == 0 and not len(_read(tmp_path)[1])


def test_v41_uses_the_published_tail_and_last_query_counts(tmp_path, monkeypatch):
    from atom.models.deepseek_v41 import decoder_graph

    model = SimpleNamespace(
        replay=True, decoder_start=2, last_layer=3, decoder=decoder_graph.DecoderGraph
    )
    plan = SimpleNamespace(filled=2, tail=SimpleNamespace(requests=[1]))
    step = SimpleNamespace(replay=plan)
    mode = SimpleNamespace(sync=None)
    context = SimpleNamespace(
        attn_metadata=SimpleNamespace(step=step),
        context=SimpleNamespace(forward_mode=mode),
    )
    monkeypatch.setattr(decoder_graph, "get_forward_context", lambda: context)
    step.replay = None
    assert model.decoder.expert_load_rows(6) == (6, 6, False)
    step.replay = plan
    for rank in range(2):
        runner = _runner(*(_layer(i, rank) for i in (1, 2, 3)), model, rank=rank)
        dump = _start(runner, tmp_path / f"rank_{rank}")
        ids = torch.tensor([[0, 1]] * 6)
        plan.filled, plan.tail.requests = 2, [1]
        mode.sync = runner.step_dp_sync = _sync([6], prefill=True, finals=1)
        runner.run_model([ids, ids[:2], ids[:1]], _batch(6, prefill=True))
        plan.filled, plan.tail.requests = 0, []
        mode.sync = runner.step_dp_sync = _sync([6], prefill=True)
        runner.run_model([ids], _batch(6, prefill=True))
        dump.close()
    rows = list(analyzer.analyze(tmp_path))
    assert [row["layer_tokens"] for row in rows[::2]] == [6, 2, 1, 6, 0, 0]
    assert [row["routes"] for row in rows[::2]] == [12, 4, 2, 12, 0, 0]


def test_dp_local_shared_and_gathered_legacy(tmp_path):
    for rank in range(2):
        local = _layer(0, rank, dp=True, shared=1)
        gathered = _layer(1, rank, dp=True, gathered=True, shared=1)
        runner = _runner(local, gathered, dp_size=2, rank=rank)
        dump = _start(runner, tmp_path / f"dp{rank}_tp0")
        assert (
            isinstance(gathered.ep_load, partial)
            and gathered.ep_load.keywords["gathered"]
        )
        runner.step_dp_sync = _sync([1, 0])
        sent = torch.tensor([[0, 3, 2]] if rank == 0 else [[-1] * 3])
        both = torch.tensor([[0, 2, 4, 5], [-1, -1, -1, -1]])
        runner.run_model([sent, both], _batch(1 - rank))
        dump.close()
    rows = list(analyzer.analyze(tmp_path))
    assert [row["routes"] for row in rows] == [1, 1, 1, 1]
    assert [row["shared_routes"] for row in rows] == [1, 0, None, None]
    assert [row["hottest_expert"] for row in rows] == [0, 2, 0, 2]


class _FailingFile:
    def __init__(self, file, fail, short=False):
        self.file, self.fail, self.writes = file, fail, 0
        self.short = short

    def write(self, data):
        self.writes += 1
        if self.writes == self.fail:
            if self.short:
                return self.file.write(data[: len(data) // 2])
            raise OSError("disk full")
        return self.file.write(data)

    def seek(self, offset, whence):
        return self.file.seek(offset, whence)

    def close(self):
        self.file.close()


@pytest.mark.parametrize("fail, passes", [(1, 1), (2, 1), (2, 8)])
@pytest.mark.parametrize("short", [True, False])
def test_writer_error_never_stops_serving(tmp_path, fail, passes, short, caplog):
    runner = _runner(_layer())
    dump = _start(runner, tmp_path)
    dump.file = _FailingFile(dump.file, fail, short)
    for index in range(passes):
        assert runner.run_model([torch.tensor([[0, 1]])], _batch()) == "output"
        if index + 1 == fail:
            # Ensure the writer has failed before the next enqueue. Otherwise
            # slot saturation could mask a missing writer-error check.
            _drain(dump)
            assert not dump.active
        if index >= fail:
            assert not dump.active and not dump.stats.profiling
            assert dump.forward_id == fail
            assert isinstance(dump.error[1], OSError)
    dump.close()
    assert not dump.active and not dump.stats.profiling
    assert dump.file is dump.writer is None
    assert caplog.text.count(f"stopped at forward {fail - 1}") == 1
    assert ("short EP load write" if short else "disk full") in caplog.text
    _, records, closing = _read(tmp_path)
    assert len(records) == fail - 1
    assert closing["kind"] == fmt.STOP and closing["forward_id"] == fail - 1
    dump.start(tmp_path / "next")
    assert runner.run_model([torch.tensor([[2, 2]])], _batch()) == "output"
    dump.close()
    _, records, closing = _read(tmp_path / "next")
    assert closing["kind"] == fmt.END and closing["forward_id"] == 1
    assert records["counts"].tolist() == [[[0, 0, 2, 0]]]


def test_failed_start_closes_the_file_and_next_window_works(
    tmp_path, monkeypatch, caplog
):
    runner = _runner(_layer())
    ep_load.attach_ep_load(runner)
    dump = runner.ep_load_dump
    blocked = tmp_path / "not_a_directory"
    blocked.write_text("x")
    dump.start(blocked)
    assert "could not start" in caplog.text and not dump.active
    with monkeypatch.context() as patch:
        patch.setattr(
            ep_load, "ThreadPoolExecutor", Mock(side_effect=OSError("thread failure"))
        )
        dump.start(tmp_path / "bad")
    assert not dump.active and dump.writer is dump.file is None
    assert "thread failure" in caplog.text
    assert not list((tmp_path / "bad").iterdir())
    dump.start(tmp_path / "good")
    dump.close()
    assert _read(tmp_path / "good")[2]["kind"] == fmt.END


def test_persistent_disk_failure_even_on_stop_leaves_an_incomplete_file(
    tmp_path, caplog
):
    runner = _runner(_layer())
    dump = _start(runner, tmp_path)
    output = dump.file
    dump.file = Mock(wraps=output)
    dump.file.write.side_effect = OSError("quota exceeded")
    assert runner.run_model([torch.tensor([[0, 1]])], _batch()) == "output"
    dump.close()
    assert output.closed and not dump.active
    assert "quota exceeded" in caplog.text and _read(tmp_path)[2] is None
    assert runner.run_model([torch.tensor([[0, 1]])], _batch()) == "output"


@pytest.mark.parametrize("attached", [False, True])
def test_exit_even_before_attach_or_when_close_fails(monkeypatch, attached, caplog):
    from atom.model_engine import model_runner as mr

    monkeypatch.setenv("ATOM_MORI_V2", "0")
    monkeypatch.setattr(mr, "get_kvconnector", lambda: None)
    monkeypatch.setattr(mr, "destroy_dist_env", Mock())
    monkeypatch.setattr(mr, "close_eplb_manager", Mock())
    monkeypatch.setattr(mr.torch.cuda, "empty_cache", Mock())
    runner = SimpleNamespace(
        still_running=True,
        vision_embeddings={},
        structured_compile_executor=None,
        model=object(),
        kv_cache=object(),
        req_graph=object(),
    )
    if attached:
        runner.ep_load_dump = SimpleNamespace(
            close=Mock(side_effect=OSError("disk full"))
        )
    mr.ModelRunner.exit(runner)
    assert ("disk full" in caplog.text) == attached
    assert runner.req_graph is None and not hasattr(runner, "model")
    mr.destroy_dist_env.assert_called_once()
    mr.torch.cuda.empty_cache.assert_called_once()


def test_frozen_record_flag_is_shared_but_host_policy_stays_frozen():
    stats = ExpertLoadStats(2, 4, "cpu", eplb_recording=True)
    counts, flag = stats.counts, stats.record_on
    stats.set_profiling(True)
    stats.set_eplb_recording(False)
    assert flag.item() == 1
    counts.fill_(11)
    stats.on_forward_start()
    assert not counts.any()
    stats.set_profiling(False)
    assert flag.item() == 0
    stats.set_eplb_recording(True)
    assert flag.item() == 1 and stats.counts is counts


def _manager(monkeypatch, layer, *, policy="naive"):
    from atom.model_ops import eplb

    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=2)
    manager = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=16,
        rebalance_min_balancedness=2.0,
        rebalance_balancedness_agg="min",
        placement_policy=policy,
    )
    manager.target.layers = {layer.layer_id: layer}
    manager.live_metadata = eplb.ExpertLocationMetadata.from_trivial(
        num_layers=layer.layer_id + 1,
        num_logical_experts=layer.expert_layout.num_logical,
        num_physical_experts=layer.expert_layout.num_physical,
        ep_size=layer.ep_size,
        ep_rank=layer.ep_rank,
        device=torch.device("cpu"),
    )
    manager.replica_spread = layer.dp_size, layer.dp_rank
    manager._dp_is_migration_group = True
    manager._ep_group = object()
    monitor.initialize_for_metadata(manager.live_metadata)
    monitor.set_load_group(SimpleNamespace(world_size=1))
    manager.policy.start(monitor, manager.live_metadata)
    monkeypatch.setattr(eplb, "_MANAGER", manager)
    monkeypatch.setattr(eplb, "_PLACED_LAYERS", {layer: manager.target})
    monkeypatch.setattr(eplb, "_EPLB_HAS_TRITON", False)
    return manager


def test_runner_initializes_expert_load_before_warmup():
    from atom.model_engine.model_runner import ModelRunner

    tree = ast.parse(textwrap.dedent(inspect.getsource(ModelRunner.__init__)))
    calls = [
        statement.value
        for statement in tree.body[0].body
        if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)
    ]
    (init,) = [
        call for call in calls if ast.unparse(call.func) == "self._init_expert_load"
    ]
    (warmup,) = [
        call for call in calls if ast.unparse(call.func) == "self._maybe_warmup"
    ]
    assert init.lineno < warmup.lineno
    assert ast.unparse(init) == "self._init_expert_load(mono_decode_installed)"


@pytest.mark.parametrize("mono", [False, True])
def test_runner_profiler_lifecycle(tmp_path, monkeypatch, mono, caplog):
    from atom.config import EPLBConfig, use_custom_atom_config
    from atom.model_engine import model_runner as mr
    from atom.model_ops import eplb

    layer = _layer(3, dp=True, placed=True)
    manager = _manager(monkeypatch, layer)
    monkeypatch.setattr(eplb, "_MONITOR", manager.monitor)
    runner = _runner(layer, dp_size=2, eplb_enable=True, torch_profiler_dir=tmp_path)
    runner.config.eplb_config = EPLBConfig(
        rebalance_interval=16, load_window_size=2, rebalance_balancedness_agg="min"
    )
    runner.config.model = "test-model"
    runner.rank = 0
    runner.profiler = None
    runner.profiler_dir = str(tmp_path / "dp0_tp0")
    runner.step_dp_sync = _sync([3, 0], prefill=True)
    runner.run_model = lambda ids, batch: eplb.eplb_map_and_record_fused(layer, ids)
    with use_custom_atom_config(runner.config):
        mr.ModelRunner._init_expert_load(runner, mono)
    if mono:
        assert "mono-decode" in caplog.text and not hasattr(runner, "ep_load_dump")
        return
    dump = runner.ep_load_dump
    assert dump.stats is manager.monitor.stats
    # Run the actual CPU profiler and trace export; only GPU devices are absent.
    original = mr.torch_profiler.profile

    def cpu_profiler(**kwargs):
        kwargs["activities"] = [mr.torch_profiler.ProfilerActivity.CPU]
        return original(**kwargs)

    monkeypatch.setattr(mr.torch_profiler, "profile", cpu_profiler)
    mr.ModelRunner.start_profiler(runner)
    try:
        assert dump.active
        runner.run_model(
            torch.tensor([[0, 1], [2, 0], [1, 2]]), _batch(3, prefill=True)
        )
    finally:
        mr.ModelRunner.stop_profiler(runner)
    assert not dump.active and dump.writer is dump.file is None
    directory = tmp_path / "dp0_tp0"
    assert list(directory.glob("*.pt.trace.json.gz"))
    _, rows, end = _read(directory)
    assert end["kind"] == fmt.END and end["forward_id"] == 1
    assert rows["counts"].tolist() == [[[2, 2, 2, 0]]]
    assert (rows[0]["tokens"], rows[0]["prefill"], rows[0]["decode"]) == (3, 1, 0)


def test_partial_eplb_keeps_only_placed_checkpoint_rows(tmp_path, monkeypatch, caplog):
    from atom.model_ops import eplb

    bind = Mock(side_effect=AssertionError("unexpected standalone counter"))
    monkeypatch.setattr(ExpertLoadStats, "bind_record", bind)
    for rank in range(2):
        layers = [
            _layer(i, rank, dp=True, placed=i < 20, num_routed=4 if i < 20 else 8)
            for i in range(40)
        ]
        manager = _manager(monkeypatch, layers[19])
        manager.target.layers = {i: layers[i] for i in (0, 19)}
        eplb._bind_placed_layers([manager.target])
        runner = _runner(*layers, dp_size=2, rank=rank, eplb_enable=True)
        unplaced = [i for i in range(40) if i not in (0, 19)]
        with caplog.at_level(logging.INFO, logger="atom"):
            dump = _start(runner, tmp_path / f"dp{rank}_tp0", manager)
        assert f"unplaced layer IDs: {unplaced}" in caplog.text
        assert dump.stats is manager.monitor.stats
        assert all(layer.ep_load is None for layer in layers)
        manager._committed(21)
        for layer in layers:
            eplb.eplb_map_and_record_fused(
                layer, torch.tensor([[0, 1 if layer.layer_id == 0 else 3]])
            )
        runner.run_model([], _batch())
        dump.close()
        header, records, closing = _read(tmp_path / f"dp{rank}_tp0")
        assert header["unplaced_layer_ids"] == unplaced
        assert [layer["layer_id"] for layer in header["layers"]] == [0, 19]
        assert records["counts"].tolist() == [[[1, 1, 0, 0], [1, 0, 0, 1]]]
        assert closing["kind"] == fmt.END
    bind.assert_not_called()
    assert [r["routes"] for r in analyzer.analyze(tmp_path)] == [4, 0, 2, 2]


@pytest.mark.parametrize("overflow", ["commit", "forward"])
def test_busy_slots_stop_without_waiting_for_writer(tmp_path, monkeypatch, overflow):
    layer = _layer(0, dp=True, placed=True)
    manager = _manager(monkeypatch, layer)
    runner = _runner(layer, dp_size=2, eplb_enable=True)
    dump = _start(runner, tmp_path, manager)
    entered, release = Event(), Event()
    first_host, first_event, _ = dump.slots[0]

    def wait_for_copy():
        entered.set()
        assert release.wait(10)

    first_event.synchronize.side_effect = wait_for_copy
    dump.stats.counts.fill_(3)
    with ThreadPoolExecutor(max_workers=1) as producer:
        try:
            runner.run_model([], _batch())
            assert entered.wait(3)
            manager._committed(0)
            dump.stats.counts.fill_(7)
            if overflow == "commit":
                future = producer.submit(manager._committed, 0)
            else:
                future = producer.submit(runner.run_model, [], _batch())
            future.result(timeout=3)
            assert not dump.active and dump.file is not None
            assert runner.run_model([], _batch()) == "output"
            assert first_host.tolist() == [[3, 3, 3, 3]]
            assert manager.monitor.recording and manager.monitor.record_flag().item()
            assert not dump.stats.profiling
            assert not dump.slots[0][2].done()
            assert dump.forward_id == dump.map_version == 1
        finally:
            release.set()
            dump.close()
    _, rows, end = _read(tmp_path)
    assert rows["kind"].tolist() == [fmt.STEP, fmt.MAP]
    assert rows[0]["counts"].tolist() == [[3, 3, 3, 3]]
    assert end["kind"] == fmt.STOP and end["forward_id"] == 1
    first_event.synchronize.assert_called_once()
    dump.slots[1][1].synchronize.assert_called_once()


@pytest.mark.parametrize("failure", ["record", "submit", "synchronize"])
def test_failed_copy_handoff_fences_before_reuse(tmp_path, monkeypatch, failure):
    runner = _runner(_layer())
    dump = _start(runner, tmp_path)
    event = dump.slots[0][1]
    failing = getattr(dump.writer if failure == "submit" else event, failure)
    fence = Mock(side_effect=[RuntimeError("busy"), None])
    monkeypatch.setattr(torch.cuda, "synchronize", fence)
    with monkeypatch.context() as patch:
        if failure == "submit":
            patch.setattr(
                dump.writer, "submit", Mock(side_effect=RuntimeError("submit"))
            )
        else:
            patch.setattr(failing, "side_effect", RuntimeError(failure))
        assert runner.run_model([torch.tensor([[1, 3]])], _batch()) == "output"
        fence.assert_not_called()
        dump.close()
    assert _read(tmp_path)[2]["kind"] == fmt.STOP
    assert fence.call_count == 1
    dump.start(tmp_path / "again")
    assert fence.call_count == 2 and dump.active
    runner.run_model([torch.tensor([[2, 3]])], _batch())
    dump.close()
    assert _read(tmp_path / "again")[1]["counts"].tolist() == [[[0, 0, 1, 1]]]


def test_failed_flag_cleanup_still_closes_writer_and_file(tmp_path, monkeypatch):
    runner = _runner(_layer())
    dump = _start(runner, tmp_path)
    output, writer = dump.file, dump.writer
    shutdown = Mock(wraps=writer.shutdown)
    monkeypatch.setattr(writer, "shutdown", shutdown)
    monkeypatch.setattr(
        dump.stats, "set_profiling", Mock(side_effect=RuntimeError("flag"))
    )
    runner.run_model([torch.tensor([[1, 3]])], _batch())
    dump.close()
    shutdown.assert_called_once()
    assert output.closed and dump.writer is dump.file is None
    assert _read(tmp_path)[2]["kind"] == fmt.STOP


def test_eplb_arm_freeze_and_commit_are_seen_in_the_correct_order(
    tmp_path, monkeypatch
):
    from atom.model_ops import eplb

    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", "1")
    monkeypatch.setenv("ATOM_EPLB_DECODE_ARM_TOKENS", "1")
    monkeypatch.setenv("ATOM_EPLB_DECODE_ARM_FORWARDS", "0")
    layer = _layer(2, dp=True, placed=True)
    manager = _manager(monkeypatch, layer)
    monitor = manager.monitor
    runner = _runner(layer, dp_size=2, eplb_enable=True)
    ids = torch.tensor([[0, 1]], dtype=torch.int32)

    def run_model(x, batch):
        # The GPU kernel reads the device flag even after the host policy
        # freezes. The CPU-only torch fallback has no profiler support.
        physical = eplb.eplb_map_logical_to_physical(layer, x)
        if monitor.record_flag().item():
            monitor.pass_count_buffer(2, 4).add_(count_physical_load(physical, 4))
        return physical

    runner.run_model = run_model
    original = layer.quant_method.apply
    dump = _start(runner, tmp_path, manager)
    assert dump.stats.counts is monitor._cur_pass_count
    assert dump.stats.record_on is monitor.record_flag()
    assert layer.quant_method.apply is original and layer.ep_load is None

    @eplb.with_eplb_forward_monitor
    def forward(runner, batch):
        return runner.run_model(ids, batch)

    forward(runner, _batch())
    assert manager.armed and not monitor._cur_pass_count.any()
    forward(runner, _batch())
    assert monitor._filled == 1
    _drain(dump)
    before = monitor._expert_load_window.clone()
    manager._stop_rebalancing("test")
    assert not monitor.recording and not eplb.eplb_records(layer)
    assert monitor.record_flag().item() == 1
    # Two commits can happen between passes. Reading the GPU view later on
    # the writer would give both records the second permutation.
    mapping = manager.live_metadata.physical_to_logical_map[2]
    mapping.copy_(torch.tensor([3, 2, 1, 0]))
    manager._committed(2)
    manager._committed(7)  # unrelated drafter
    mapping.copy_(torch.tensor([1, 0, 2, 3]))
    manager._committed(2)
    _drain(dump)
    forward(runner, _batch())
    forward(runner, _batch())
    dump.close()
    assert not monitor.recording and monitor.record_flag().item() == 0
    assert torch.equal(monitor._expert_load_window, before) and monitor._filled == 1
    header, records, closing = _read(tmp_path)
    assert header["layers"][0]["physical_to_logical"] == [0, 1, 2, 3]
    assert records["kind"].tolist() == [fmt.STEP] * 2 + [fmt.MAP] * 2 + [fmt.STEP] * 2
    assert records["layer_id"][records["kind"] == fmt.MAP].tolist() == [2, 2]
    assert records["map_version"].tolist() == [0, 0, 1, 2, 2, 2]
    assert records["counts"][2:4, 0].tolist() == [[3, 2, 1, 0], [1, 0, 2, 3]]
    assert records["counts"][[0, 1, 4, 5], 0].tolist() == [[1, 1, 0, 0]] * 4
    assert closing["forward_id"] == 4
    mapping.copy_(torch.tensor([2, 0, 1, 3]))
    manager._committed(2)
    dump.start(tmp_path / "again")
    dump.close()
    assert _read(tmp_path / "again")[0]["layers"][0]["physical_to_logical"] == [
        2,
        0,
        1,
        3,
    ]


def test_short_map_write_preserves_eplb_commit_and_next_forward(tmp_path, monkeypatch):
    from atom.model_ops import eplb

    layer = _layer(0, dp=True, placed=True)
    manager = _manager(monkeypatch, layer)
    runner = _runner(layer, dp_size=2, eplb_enable=True)
    runner.run_model = lambda ids, batch: eplb.eplb_map_and_record_fused(layer, ids)
    dump = _start(runner, tmp_path, manager)
    dump.file = _FailingFile(dump.file, fail=2, short=True)
    ids = torch.tensor([[0, 1]], dtype=torch.int32)
    assert runner.run_model(ids, _batch()).tolist() == [[0, 1]]
    live = manager.live_metadata
    permutation = torch.tensor([3, 2, 1, 0])
    updated = manager._new_metadata(
        permutation[live.physical_to_logical_map.long()].int(),
        live.logical_to_physical_map[:, permutation],
        live.logical_replica_count[:, permutation],
    )
    live.update(updated, [0])
    manager._committed(0)
    dump.close()
    _, records, closing = _read(tmp_path)
    assert records["kind"].tolist() == [fmt.STEP]
    assert closing["kind"] == fmt.STOP and closing["forward_id"] == 1
    assert manager.monitor.recording and manager.monitor.record_flag().item() == 1
    manager.monitor.on_forward_start()
    assert runner.run_model(ids, _batch()).tolist() == [[3, 2]]
    assert manager.monitor.stats.counts.tolist() == [[0, 0, 1, 1]]


@pytest.mark.parametrize(
    "condition, reason",
    [
        ("empty", "missing or unknown EPLB target"),
        ("extra", "missing or unknown EPLB target"),
        ("async", "asynchronous EPLB"),
        ("missing_table", "EPLB pass table"),
        ("different_layer", "unrecognized EPLB record"),
    ],
)
def test_eplb_refusal_keeps_hooks_and_recording_unchanged(
    condition, reason, tmp_path, monkeypatch, caplog
):
    layer = _layer(3, dp=True, placed=True, redundant=2)
    manager = _manager(monkeypatch, layer)
    layers = [layer]
    if condition == "empty":
        manager.target.layers.clear()
    elif condition == "extra":
        manager.target.layers[4] = _layer(4, dp=True, placed=True)
    elif condition == "async":
        manager.use_async = True
    elif condition == "missing_table":
        manager.monitor.stats = None
    elif condition == "different_layer":
        manager.target.layers[3] = _layer(3, dp=True, placed=True)
    runner = _runner(*layers, dp_size=2, eplb_enable=True, torch_profiler_dir=tmp_path)
    original = runner.run_model
    methods = [module.quant_method.apply for module in layers]
    ep_load.attach_ep_load(runner, manager)
    assert reason in caplog.text and runner.run_model is original
    assert all(module.ep_load is None for module in layers)
    assert [module.quant_method.apply for module in layers] == methods
    assert not runner.config.compilation_config.traced_files
    assert not manager._commit_listeners and manager.monitor.recording
    assert not hasattr(runner, "ep_load_dump") and not list(tmp_path.iterdir())


def test_dump_does_not_change_swap_plans_or_commits(tmp_path, monkeypatch):
    from atom.model_ops import eplb

    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", "0")
    monkeypatch.setenv("ATOM_EPLB_MAX_REBALANCES", "0")
    ids = torch.tensor([[0, 1]] * 35 + [[2, 3]] * 8 + [[4, 6]], dtype=torch.int32)

    def replay(profile):
        layer = _layer(dp=True, placed=True, num_routed=8)
        manager = _manager(monkeypatch, layer, policy="swap")
        monitor = manager.monitor
        observer = monitor._pass_observer
        runner = _runner(
            layer,
            dp_size=2,
            eplb_enable=True,
            torch_profiler_dir="window" if profile else None,
        )
        runner.run_model = lambda x, batch: eplb.eplb_map_and_record_fused(layer, x)
        original = runner.run_model
        ep_load.attach_ep_load(runner, manager)
        if profile:
            runner.ep_load_dump.start(tmp_path)
        else:
            assert original is runner.run_model and not hasattr(runner, "ep_load_dump")
        assert monitor._pass_observer is observer

        @eplb.with_eplb_forward_monitor
        def forward(runner, batch):
            return runner.run_model(ids, batch)

        plans = []
        for prefill in [True] + [False] * 8 + [True]:
            runner.step_dp_sync = _sync([len(ids), 0], prefill=prefill)
            forward(runner, _batch(len(ids), prefill=prefill))
            if profile:
                _drain(runner.ep_load_dump)
            if prefill:
                plan = manager._plan()
                assert plan is not None
                plans.append(
                    (tuple(plan.layer_ids), plan.physical_to_logical.numpy().tobytes())
                )
                new = manager._new_metadata(
                    plan.physical_to_logical,
                    plan.logical_to_physical,
                    plan.replica_count,
                )
                manager.policy.before_layers_commit(plan.layer_ids)
                manager.live_metadata.update(new, plan.layer_ids)
                for index in plan.layer_ids:
                    manager._committed(index)
        if profile:
            runner.ep_load_dump.close()
            assert _read(tmp_path)[2]["forward_id"] == 10
        assert plans[0][0] == (0,)  # the skew actually moved experts
        return (
            plans,
            manager.live_metadata.physical_to_logical_map.numpy().tobytes(),
            monitor._expert_load_window.numpy().tobytes(),
            monitor._filled,
            monitor._slot,
            manager.policy.prefill.numpy().tobytes(),
            manager.policy.decode.numpy().tobytes(),
            manager.policy.decode_passes,
            manager.policy.planned_prefill_picks,
        )

    assert replay(False) == replay(True)
