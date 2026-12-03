# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`AtomRLModelRunner`: where teacher hidden states go, and which rank sends them.

The ATOM engine is not installed where these tests run, so the runner module is
imported against a stand-in `RLHFModelRunner` that records what the subclass
delegates to it.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from atomrl.transfer.eagle_mooncake_store import SegmentedEagleMooncakeStore
from atomrl.transfer.mooncake_config import MooncakeConfig

_RUNNER_MODULE = "atomrl.engine.inference.atom_runner_ext"
_ATOM_SOURCE = Path(__file__).resolve().parents[3] / "atom"
_K3_TAPS = (2, 23, 47, 71, 89)
_PRO_TAPS = (75, 79, 83, 87, 91)


class _RecordingRLHFModelRunner:
    """The two `RLHFModelRunner` members `AtomRLModelRunner` builds on."""

    def __init__(self, rank=None):
        if rank is not None:
            self.rank = rank
        self.stored_batches = []

    def _build_hidden_state_store(self, mooncake_config):
        raise AssertionError("the TorchSpec default store must not be built")

    def _store_hidden_states(self, batch):
        self.stored_batches.append(batch)


@pytest.fixture
def runner_module(monkeypatch):
    atom = types.ModuleType("atom")
    rollout = types.ModuleType("atom.rollout")
    model_runner_ext = types.ModuleType("atom.rollout.model_runner_ext")
    model_runner_ext.RLHFModelRunner = _RecordingRLHFModelRunner
    atom.rollout = rollout
    rollout.model_runner_ext = model_runner_ext
    monkeypatch.setitem(sys.modules, "atom", atom)
    monkeypatch.setitem(sys.modules, "atom.rollout", rollout)
    monkeypatch.setitem(sys.modules, "atom.rollout.model_runner_ext", model_runner_ext)

    # The module binds its base class at import, so it must not outlive the
    # stand-in: a later import has to see the real engine, or its absence.
    sys.modules.pop(_RUNNER_MODULE, None)
    try:
        yield importlib.import_module(_RUNNER_MODULE)
    finally:
        sys.modules.pop(_RUNNER_MODULE, None)


def test_store_factory_builds_segmented_store_from_atomrl_transfer(
    runner_module, monkeypatch
):
    built = []

    class FakeSegmentedStore:
        def __init__(self, config):
            built.append(config)

    monkeypatch.setattr(
        runner_module, "SegmentedEagleMooncakeStore", FakeSegmentedStore
    )
    runner = runner_module.AtomRLModelRunner()

    store = runner._build_hidden_state_store(
        {"local_hostname": "node-a", "metadata_server": "node-a:8080"}
    )

    assert isinstance(store, FakeSegmentedStore)
    assert len(built) == 1
    assert isinstance(built[0], MooncakeConfig)
    assert built[0].local_hostname == "node-a"
    assert built[0].metadata_server == "node-a:8080"


def test_default_store_class_is_the_atomrl_segmented_store(runner_module):
    assert runner_module.SegmentedEagleMooncakeStore is SegmentedEagleMooncakeStore


@pytest.mark.parametrize(
    ("rank", "expected_writes"),
    [(0, 1), (1, 0), (7, 0), (None, 1)],
    ids=["rank0", "rank1", "rank7", "rank-unset"],
)
def test_only_tp_rank_zero_writes_hidden_states(runner_module, rank, expected_writes):
    runner = runner_module.AtomRLModelRunner(rank=rank)
    batch = object()

    runner._store_hidden_states(batch)

    assert runner.stored_batches == [batch] * expected_writes


def test_runner_does_not_override_run_model(runner_module):
    assert "run_model" not in runner_module.AtomRLModelRunner.__dict__


@pytest.fixture
def cpu_runners(monkeypatch):
    """Run the real RLHF hooks and Mooncake write path with a CPU base runner."""

    class ModelRunner:
        def forward(self, batch):
            output = self.run_model(torch.from_numpy(batch.scheduled_tokens), batch)
            # Scratch-buffer reuse after run_model but before the Mooncake put.
            if self._snapshot_hidden_states:
                output.fill_(-999)
            return output

    def stub(name, **attrs):
        module = types.ModuleType(name)
        vars(module).update(attrs)
        monkeypatch.setitem(sys.modules, name, module)

    stub(
        "aiter.dist.utils",
        get_distributed_init_method=None,
        update_environment_variables=None,
    )
    stub("atom.distributed.pp_comm", init_pp_aware_dist_env=None)
    stub("atom.model_engine.model_runner", ModelRunner=ModelRunner)
    stub(
        "atom.model_engine.scheduler",
        ScheduledBatch=object,
        ScheduledBatchOutput=object,
    )
    stub(
        "atom.rollout.capabilities",
        CapabilityProviderMixin=type("Capabilities", (), {}),
    )
    stub("atom.rollout.memory_manager", MemoryManagerMixin=type("Memory", (), {}))
    stub(
        "atom.rollout.rdma_weight_receiver",
        RDMAWeightReceiverMixin=type("RDMA", (), {}),
    )
    stub("atom.rollout.weight_updater", WeightUpdaterMixin=type("Weights", (), {}))
    context = types.SimpleNamespace(is_prefill=True, positions=torch.arange(5))
    stub(
        "atom.utils.forward_context",
        get_forward_context=lambda: types.SimpleNamespace(context=context),
    )

    upstream_name = "atom.rollout.model_runner_ext"
    spec = importlib.util.spec_from_file_location(
        upstream_name, _ATOM_SOURCE / "rollout/model_runner_ext.py"
    )
    upstream = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, upstream_name, upstream)
    spec.loader.exec_module(upstream)

    # Execute Kimi's real extractor without importing its GPU-only kernels.
    model_path = _ATOM_SOURCE / "models/kimi_k3/model.py"
    model_ast = ast.parse(model_path.read_text())
    decoder = next(
        node
        for node in model_ast.body
        if getattr(node, "name", "") == "KimiDecoderLayer"
    )
    extractor = next(
        node for node in decoder.body if getattr(node, "name", "") == "aux_hidden_state"
    )
    scope = {"torch": torch}
    code = compile(
        ast.Module(body=[extractor], type_ignores=[]), str(model_path), "exec"
    )
    # This is the checked-in Kimi extractor, without GPU dependencies.
    exec(code, scope)  # noqa: S102

    monkeypatch.delitem(sys.modules, _RUNNER_MODULE, raising=False)
    try:
        yield importlib.import_module(_RUNNER_MODULE), scope["aux_hidden_state"]
    finally:
        sys.modules.pop(_RUNNER_MODULE, None)


def _capture_batch():
    return types.SimpleNamespace(
        scheduled_tokens=np.array([5, 6, 8, 10, 12]),
        num_scheduled_tokens=[3, 2],
        req_ids=[1, 2],
        external_request_ids=["long", "short"],
    )


def _cpu_runner(runner_type, model, monkeypatch, module, rank=0):
    puts = []

    class RecordingStore:
        def __init__(self, _config):
            pass

        def put(self, **payload):
            puts.append(payload)

    monkeypatch.setattr(module, "SegmentedEagleMooncakeStore", RecordingStore)
    runner = object.__new__(runner_type)
    runner.rank = rank
    runner.label = f"tp{rank}"
    runner.model = model
    runner.device = torch.device("cpu")
    runner.gpu_forward_metrics = None
    return runner, puts


def _layer_stack(layer_type, num_layers):
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList(layer_type(i) for i in range(num_layers))
    return model


def test_k3_taps_include_the_deferred_shared_experts(cpu_runners, monkeypatch):
    module, extractor = cpu_runners

    class KimiLayer(torch.nn.Module):
        def __init__(self, idx):
            super().__init__()
            self.idx = idx

        def forward(self, rows):
            prefix = rows + self.idx
            # On this tap nothing is pending, so the extractor returns the prefix.
            if self.idx == 47:
                return prefix, None, None, torch.full_like(prefix, 1000)
            routed = torch.full_like(prefix, 10 + self.idx)
            shared = torch.full_like(prefix, 100 + self.idx)
            return prefix, routed, shared, torch.full_like(prefix, 1000)

        aux_hidden_state = staticmethod(extractor)

    class KimiModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _layer_stack(KimiLayer, 90)

        def forward(self, input_ids, positions):
            rows = torch.stack([input_ids, positions + 1], dim=1).float()
            for layer in self.model.layers:
                # A later layer reuses the prefix buffer in place.
                layer(rows)[0].fill_(-1)
            return rows

    runner, puts = _cpu_runner(
        module.AtomRLModelRunner, KimiModel(), monkeypatch, module
    )
    assert runner.configure_hidden_states(list(_K3_TAPS), {}) == list(_K3_TAPS)
    batch = _capture_batch()
    runner.forward(batch)

    rows = torch.stack(
        [torch.from_numpy(batch.scheduled_tokens), torch.arange(1, 6)], 1
    ).float()
    expected = torch.cat(
        [rows + (i if i == 47 else 3 * i + 110) for i in _K3_TAPS], dim=1
    )
    assert [put["key"] for put in puts] == ["long", "short"]
    for put, span in zip(puts, (slice(3), slice(3, 5)), strict=True):
        torch.testing.assert_close(put["hidden_states"], expected[span])


@pytest.mark.parametrize("rank", [0, 7])
def test_pro_forward_writes_settled_five_taps_and_independent_final_norm(
    cpu_runners, monkeypatch, rank
):
    module, extractor = cpu_runners
    call_order = []

    class Layer(torch.nn.Module):
        def __init__(self, idx):
            super().__init__()
            self.idx = idx

        def forward(self, token_rows):
            prefix = token_rows + self.idx
            routed = torch.full_like(prefix, 10 + self.idx)
            shared = torch.full_like(prefix, 100 + self.idx)
            bank = torch.full_like(prefix, 1000)
            # On this tap the extractor returns a view/alias of the prefix.
            if self.idx == 87:
                return prefix, None, None, bank
            return prefix, routed, shared, bank

        def aux_hidden_state(self, output):
            call_order.append(self.idx)
            return extractor(output)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = torch.nn.Module()
            self.language_model.model = torch.nn.Module()
            self.language_model.model.layers = torch.nn.ModuleList(
                Layer(i) for i in range(92)
            )

        def forward(self, input_ids, positions):
            rows = torch.stack([input_ids, positions + 1], dim=1).float()
            for layer in self.language_model.model.layers:
                out = layer(rows)
                out[0].fill_(-1)
            return F.rms_norm(rows, (2,), weight=torch.tensor([2.0, 3.0]), eps=1e-5)

    runner, puts = _cpu_runner(
        module.KimiK31ProTeacherRunner, Model(), monkeypatch, module, rank=rank
    )
    assert runner.configure_hidden_states(list(reversed(_PRO_TAPS)), {}) == list(
        _PRO_TAPS
    )
    assert runner._use_hook_capture
    batch = _capture_batch()
    runner.forward(batch)

    assert call_order == list(_PRO_TAPS)  # all ranks capture, even if they don't write
    assert runner._captured_hidden_states is None
    assert runner._captured_last_hidden_states is None
    assert runner._hook_captured_hidden_states == {}
    if rank:
        assert puts == []
        return

    rows = torch.stack(
        [torch.from_numpy(batch.scheduled_tokens), torch.arange(1, 6)], 1
    ).float()
    expected_aux = torch.cat(
        [rows + (i if i == 87 else 3 * i + 110) for i in _PRO_TAPS], dim=1
    )
    expected_final = F.rms_norm(rows, (2,), weight=torch.tensor([2.0, 3.0]), eps=1e-5)
    assert [put["key"] for put in puts] == ["long", "short"]
    for put, span in zip(puts, (slice(3), slice(3, 5)), strict=True):
        torch.testing.assert_close(put["hidden_states"], expected_aux[span])
        torch.testing.assert_close(put["last_hidden_states"], expected_final[span])
        torch.testing.assert_close(
            put["input_ids"], torch.from_numpy(batch.scheduled_tokens[span])
        )

    def failed_put(**_):
        raise RuntimeError("store unavailable")

    runner._mooncake_store.put = failed_put
    with pytest.raises(RuntimeError, match="store unavailable"):
        runner.forward(batch)
    assert runner._captured_hidden_states is None
    assert runner._captured_last_hidden_states is None
    assert runner._hook_captured_hidden_states == {}


def test_layer_without_extractor_keeps_the_stock_tuple_rule(cpu_runners, monkeypatch):
    module, _ = cpu_runners

    class PlainLayer(torch.nn.Module):
        def __init__(self, _idx):
            super().__init__()

        def forward(self, rows):
            return (rows, torch.zeros_like(rows)), rows + 2

    class PlainModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _layer_stack(PlainLayer, 1)

        def forward(self, input_ids, positions):
            (hidden, _), _ = self.model.layers[0](input_ids[:, None].float())
            return hidden / 2

    runner, puts = _cpu_runner(
        module.AtomRLModelRunner, PlainModel(), monkeypatch, module
    )
    runner.configure_hidden_states([0], {})
    runner.forward(_capture_batch())
    torch.testing.assert_close(
        puts[0]["hidden_states"], torch.tensor([[12.0], [14.0], [18.0]])
    )
    torch.testing.assert_close(
        puts[0]["last_hidden_states"], torch.tensor([[2.5], [3.0], [4.0]])
    )


def test_extractor_without_a_hidden_state_is_refused(cpu_runners, monkeypatch):
    module, extractor = cpu_runners

    class EmptyLayer(torch.nn.Module):
        def __init__(self, _idx):
            super().__init__()

        def forward(self, rows):
            return None, rows, None, rows

        aux_hidden_state = staticmethod(extractor)

    class EmptyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _layer_stack(EmptyLayer, 1)

        def forward(self, input_ids, positions):
            self.model.layers[0](input_ids[:, None].float())
            return input_ids[:, None].float()

    runner, puts = _cpu_runner(
        module.AtomRLModelRunner, EmptyModel(), monkeypatch, module
    )
    runner.configure_hidden_states([0], {})
    with pytest.raises(TypeError, match="returned no hidden state"):
        runner.forward(_capture_batch())
    assert puts == []
