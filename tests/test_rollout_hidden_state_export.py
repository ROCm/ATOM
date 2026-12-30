# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`RLHFModelRunner` hidden-state export: the store it writes through, the
rank that writes, and what a hook reads from a layer.

`configure_hidden_states()` used to import its Mooncake store from `torchspec`
inline, so a framework that ships its own store had to install a package under
that name. The caller now names the store: `mooncake_config["store_qualname"]`
is the dotted path of the callable that builds it, and the runner imports no
transfer package of its own.
"""

import sys
import types
from contextlib import nullcontext
from queue import Empty

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.mark.parametrize("failure", [None, "dead", "rejected"])
def test_export_only_returns_completed_prefill_keys(failure):
    with atom_without_aiter() as load:
        engine = object.__new__(load("atom.rollout.async_engine").AsyncLLMEngine)
        manager = object.__new__(load("atom.model_engine.engine_core_mgr").CoreManager)
        remaining = {"first", "second"}
        healthy = True
        reads = []

        def get(*, timeout):
            nonlocal healthy
            reads.append(timeout)
            if len(reads) == 1:
                return [
                    types.SimpleNamespace(
                        external_request_id="first", num_completion_tokens=1
                    )
                ]
            if failure == "dead":
                # The shutdown handler marks the engine unhealthy. It queues no output.
                healthy = False
                raise Empty
            return [
                types.SimpleNamespace(
                    external_request_id="second",
                    num_completion_tokens=0 if failure else 1,
                )
            ]

        def postprocess(seqs):
            remaining.difference_update(seq.external_request_id for seq in seqs)

        manager.reset_dp_router = lambda: None
        manager.offline_backpressure_batch = nullcontext
        manager.is_healthy = lambda: healthy
        manager.outputs_queue = types.SimpleNamespace(get=get)
        engine.core_mgr = manager
        engine.add_request = lambda *args, **kwargs: None
        engine.io_processor = types.SimpleNamespace(
            has_pending_requests=lambda: bool(remaining), postprocess=postprocess
        )

        if failure:
            message = "engine failed" if failure == "dead" else "without a prefill"
            with pytest.raises(RuntimeError, match=message):
                engine.generate_hidden_states([[1], [2]], ["first", "second"])
        else:
            assert engine.generate_hidden_states([[1], [2]], ["first", "second"]) == [
                {"data_id": key, "mooncake_key": key} for key in ("first", "second")
            ]
        assert reads == [1.0, 1.0]


_K3_TAPS = (2, 23, 47, 71, 89)


@pytest.fixture(scope="module")
def load():
    with atom_without_aiter() as load:
        yield load


@pytest.fixture(scope="module")
def rollout(load):
    return load("atom.rollout.model_runner_ext")


def _name_store(monkeypatch, build) -> str:
    """Make `build` importable, and return its dotted path."""
    module = types.ModuleType("hidden_state_store_under_test")
    module.build = build
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return f"{module.__name__}.build"


def _runner(rollout, model=None, rank=0):
    """A runner that skipped `__init__`, with what the export path reads."""
    runner = object.__new__(rollout.RLHFModelRunner)
    runner.rank = rank
    runner.label = f"tp{rank}"
    runner.model = torch.nn.Module() if model is None else model
    runner.device = torch.device("cpu")
    runner.gpu_forward_metrics = None
    return runner


def test_store_is_built_by_the_callable_the_config_names(rollout, monkeypatch):
    sentinel = object()
    seen = []

    def build(config):
        seen.append(config)
        return sentinel

    mooncake_config = {
        "store_qualname": _name_store(monkeypatch, build),
        "hidden_dim": 8,
        "protocol": "tcp",
    }
    given = dict(mooncake_config)

    store = _runner(rollout)._build_hidden_state_store(mooncake_config)

    assert store is sentinel
    # The callable takes the connection parameters, without its own name.
    assert seen == [{"hidden_dim": 8, "protocol": "tcp"}]
    assert mooncake_config == given


def test_config_that_names_no_store_is_refused(rollout):
    with pytest.raises(ValueError, match="store_qualname"):
        _runner(rollout)._build_hidden_state_store({"hidden_dim": 8})


def test_configure_hidden_states_keeps_the_store_it_was_named(rollout, monkeypatch):
    sentinel = object()
    runner = _runner(rollout)

    layers = runner.configure_hidden_states(
        [15, 1],
        {
            "store_qualname": _name_store(monkeypatch, lambda config: sentinel),
            "hidden_dim": 8,
        },
    )

    assert runner._mooncake_store is sentinel
    assert runner._extract_mode is True
    assert layers == [1, 15]


def _batch():
    return types.SimpleNamespace(
        scheduled_tokens=np.array([5, 6, 8, 10, 12]),
        num_scheduled_tokens=[3, 2],
        req_ids=[1, 2],
        external_request_ids=["long", "short"],
    )


@pytest.fixture
def export(rollout, monkeypatch):
    """Run the real hooks and the write path on the CPU.

    Returns a function that configures a runner over a model and gives back
    the runner and the list its store's ``put`` calls land in.
    """
    context = types.SimpleNamespace(is_prefill=True, positions=torch.arange(5))
    monkeypatch.setattr(
        rollout,
        "get_forward_context",
        lambda: types.SimpleNamespace(context=context),
    )
    # The engine's forward, down to the one call the export path hangs on.
    monkeypatch.setattr(
        rollout.ModelRunner,
        "forward",
        lambda self, batch: self.run_model(
            torch.from_numpy(batch.scheduled_tokens), batch
        ),
    )

    def configured(model, taps, rank=0):
        puts = []

        class RecordingStore:
            def __init__(self, _config):
                pass

            def put(self, **payload):
                puts.append(payload)

        runner = _runner(rollout, model, rank)
        runner.configure_hidden_states(
            list(taps), {"store_qualname": _name_store(monkeypatch, RecordingStore)}
        )
        return runner, puts

    return configured


def _layer_stack(layer_type, num_layers):
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList(layer_type(i) for i in range(num_layers))
    return model


def _k3_model(load):
    """Layers that return what a Kimi K3 layer does, read by its extractor."""
    extractor = load("atom.models.kimi_k3.model").KimiDecoderLayer.aux_hidden_state

    class KimiLayer(torch.nn.Module):
        def __init__(self, idx):
            super().__init__()
            self.idx = idx

        def forward(self, rows):
            prefix = rows + self.idx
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
                layer(rows)
            return rows

    return KimiModel()


def test_layer_with_an_extractor_is_read_through_it(load, export):
    """A Kimi K3 layer leaves its routed and shared FFN outputs for the next
    layer to fold in; its tap has to include them."""
    runner, puts = export(_k3_model(load), _K3_TAPS)
    batch = _batch()

    runner.forward(batch)

    rows = torch.stack(
        [torch.from_numpy(batch.scheduled_tokens), torch.arange(1, 6)], 1
    ).float()
    expected = torch.cat([rows + 3 * i + 110 for i in _K3_TAPS], dim=1)
    assert [put["key"] for put in puts] == ["long", "short"]
    for put, span in zip(puts, (slice(3), slice(3, 5)), strict=True):
        torch.testing.assert_close(put["hidden_states"], expected[span])


def test_only_tensor_parallel_rank_zero_writes(load, export):
    """Another rank runs the same capture, so the collectives stay in step,
    and writes nothing."""
    runner, puts = export(_k3_model(load), _K3_TAPS, rank=1)

    runner.forward(_batch())

    assert set(runner._hook_captured_hidden_states) == set(_K3_TAPS)
    assert puts == []


def test_layer_without_an_extractor_keeps_the_tuple_rule(export):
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

    runner, puts = export(PlainModel(), [0])

    runner.forward(_batch())

    torch.testing.assert_close(
        puts[0]["hidden_states"], torch.tensor([[12.0], [14.0], [18.0]])
    )
    torch.testing.assert_close(
        puts[0]["last_hidden_states"], torch.tensor([[2.5], [3.0], [4.0]])
    )


def _m3_paired_model(load, norm_delivers):
    """A layer that leaves its tap to the norm after it, as a MiniMax-M3 TP
    MegaMoE layer paired with that norm does. MiniMax-M3's own functions read
    the layer and deliver the norm's residual out."""
    m3 = load("atom.models.minimax_m3.model")

    class PairedLayer(torch.nn.Module):
        is_moe_layer = True

        def __init__(self, _idx):
            super().__init__()
            self.block_sparse_moe = types.SimpleNamespace(tp_small_layers=(self,))

        def forward(self, rows):
            return rows, rows  # TP-partial: not a value to keep

        aux_hidden_state = m3.MiniMaxM3DecoderLayer.aux_hidden_state

    class PairedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _layer_stack(PairedLayer, 1)

        def forward(self, input_ids, positions):
            rows = input_ids[:, None].float()
            layer = self.model.layers[0]
            layer(rows)
            if norm_delivers:
                m3._fire_paired_tap(layer.block_sparse_moe, positions, rows + 7)
            return rows

    return PairedModel()


def test_layer_that_records_nothing_is_read_from_the_later_call(load, export):
    runner, puts = export(_m3_paired_model(load, norm_delivers=True), [0])

    runner.forward(_batch())

    torch.testing.assert_close(
        puts[0]["hidden_states"], torch.tensor([[12.0], [13.0], [15.0]])
    )


def test_forward_that_leaves_a_tapped_layer_uncaptured_is_refused(load, export):
    runner, puts = export(_m3_paired_model(load, norm_delivers=False), [0])

    with pytest.raises(RuntimeError, match=r"no hidden state from layers \[0\]"):
        runner.forward(_batch())
    assert puts == []
