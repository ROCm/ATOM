# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Parameter offload and gradient release of the Megatron engine.

Megatron's DDP buffers copy the parameters to pinned host memory and free the
gradients (re-allocated, zeroed, on a reload that asks for them); these tests
pin when the engine asks them to, which is what lets a colocated rollout
engine use the memory.
"""

from __future__ import annotations

import ast
import inspect
import sys
import textwrap
from types import ModuleType, SimpleNamespace

import pytest
import torch
from atomrl.core.protocol import DataProto
from atomrl.engine.training import megatron_engine
from atomrl.engine.training.base_engine import BaseEngine
from atomrl.engine.training.fsdp_engine import FSDP2Engine
from atomrl.engine.training.megatron_engine import MegatronEngine
from atomrl.engine.training.megatron_lumen_dsv4_engine import MegatronLumenDSV4Engine
from atomrl.workers.actor_worker import AtomActorWorker


class _Buffer:
    """Records the calls a Megatron ``_ParamAndGradBuffer`` receives."""

    def __init__(self, name, events):
        self.name = name
        self.events = events
        self.param_data = torch.zeros(1)

    def offload_to_cpu(self, move_params=True, move_grads=True):
        self.events.append((self.name, "offload", move_params, move_grads))

    def reload_from_cpu(self, move_params=True, move_grads=True):
        self.events.append((self.name, "reload", move_params, move_grads))


@pytest.fixture
def events(monkeypatch):
    events = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append("synchronize"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty_cache"))
    return events


def _engine(events, param_offload=True):
    engine = object.__new__(MegatronEngine)
    engine.engine_config = {"param_offload": param_offload}
    engine.mode = None
    engine._ddp = SimpleNamespace(
        buffers=[_Buffer("dense", events)],
        expert_parallel_buffers=[_Buffer("expert", events)],
    )
    return engine


def _moved(direction, move_grads):
    return [
        ("dense", direction, True, move_grads),
        ("expert", direction, True, move_grads),
        "synchronize",
        "empty_cache",
    ]


def test_train_mode_reloads_params_and_grads_then_offloads_params_and_frees_grads(
    events,
):
    engine = _engine(events)

    with engine.train_mode():
        assert events == _moved("reload", move_grads=True)
        assert engine.mode == "train"

    assert events == _moved("reload", move_grads=True) + _moved(
        "offload", move_grads=True
    )


def test_eval_mode_leaves_grads_freed(events):
    engine = _engine(events)

    with engine.eval_mode():
        assert events == _moved("reload", move_grads=False)

    assert events[4:] == _moved("offload", move_grads=True)


def test_nothing_moves_without_param_offload(events):
    engine = _engine(events, param_offload=False)
    engine._save_dist_checkpoint = lambda path, step: True

    engine._offload_params_after_initialize()
    engine.offload_exported_params()
    with engine.train_mode():
        pass
    with engine.eval_mode():
        pass
    assert engine.save_dist_checkpoint("/ckpt")

    assert events == []


def test_initialize_offloads_params_and_frees_grads(events):
    engine = _engine(events)

    engine._offload_params_after_initialize()

    assert events == _moved("offload", move_grads=True)


def test_the_export_hands_back_the_params_it_reloaded(events):
    engine = _engine(events)

    engine.offload_exported_params()

    # Offloading always frees the gradients too (``MegatronEngine.to``).
    assert events == _moved("offload", move_grads=True)


@pytest.mark.parametrize("param_offload", [False, True])
def test_the_export_reloads_the_params_before_reading_them(
    events, monkeypatch, param_offload
):
    engine = _engine(events, param_offload=param_offload)
    engine._dims = None
    module = torch.nn.Linear(2, 2, bias=False)
    named_parameters = module.named_parameters
    monkeypatch.setattr(
        module,
        "named_parameters",
        lambda *a, **kw: events.append("read params") or named_parameters(*a, **kw),
    )
    engine.module = module
    parallel_state = ModuleType("megatron.core.parallel_state")
    parallel_state.get_tensor_model_parallel_world_size = lambda: 1
    parallel_state.get_expert_tensor_parallel_world_size = lambda: 1
    core = ModuleType("megatron.core")
    core.parallel_state = parallel_state
    monkeypatch.setitem(sys.modules, "megatron", ModuleType("megatron"))
    monkeypatch.setitem(sys.modules, "megatron.core", core)
    monkeypatch.setitem(sys.modules, "megatron.core.parallel_state", parallel_state)

    def convert(items, dims):
        events.append("convert")
        yield from items

    monkeypatch.setattr(megatron_engine, "megatron_to_hf", convert)

    params, _ = engine.get_per_tensor_param()
    assert [name for name, _ in params] == ["weight"]

    # Grads stay freed, and offloading again is the caller's job.
    reload = _moved("reload", move_grads=False) if param_offload else []
    assert events == [*reload, "read params", "convert"]


def test_the_base_engine_keeps_its_params_where_they_are_for_a_checkpoint():
    """FSDP's parameters stay usable where it keeps them; it inherits this no-op."""
    assert FSDP2Engine.params_on_gpu is BaseEngine.params_on_gpu
    with object.__new__(BaseEngine).params_on_gpu():
        pass


@pytest.mark.parametrize("engine_class", [MegatronEngine, MegatronLumenDSV4Engine])
def test_every_megatron_initialize_ends_by_offloading(engine_class):
    # initialize needs Megatron and a GPU; its last statement is the offload.
    source = textwrap.dedent(inspect.getsource(engine_class.initialize))
    last = ast.parse(source).body[0].body[-1]

    assert ast.unparse(last) == "self._offload_params_after_initialize()"


def test_offload_refuses_buffers_without_parameters(events):
    # Without the distributed optimizer the parameters live outside the buffers.
    engine = _engine(events)
    engine._ddp.buffers[0].param_data = None

    with (
        pytest.raises(RuntimeError, match="distributed optimizer"),
        engine.train_mode(),
    ):
        pass


def test_checkpoint_save_runs_with_params_on_gpu(events):
    engine = _engine(events)
    engine._save_dist_checkpoint = (
        lambda path, step: events.append(("save", path, step)) or True
    )

    assert engine.save_dist_checkpoint("/ckpt", global_step=3)

    assert events == (
        _moved("reload", move_grads=False)
        + [("save", "/ckpt", 3)]
        + _moved("offload", move_grads=True)
    )


def test_checkpoint_load_offloads_even_when_it_fails(events):
    engine = _engine(events)

    def fail(path):
        events.append("load")
        raise OSError("missing shard")

    engine._load_dist_checkpoint = fail

    with pytest.raises(OSError):
        engine.load_dist_checkpoint("/ckpt")

    assert events == _moved("reload", move_grads=False) + ["load"] + _moved(
        "offload", move_grads=True
    )


def test_rank_local_checkpoint_reloads_through_optimizer_collectives(
    events, monkeypatch, tmp_path
):
    monkeypatch.setenv("ATOMRL_CHECKPOINT_FORMAT", "rank_local")
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda: None)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(
        MegatronEngine,
        "_patch_hybrid_optimizer_checkpoint_load",
        staticmethod(lambda: None),
    )

    def phases(rank, world, **kwargs):
        yield [rank]
        yield [0]
        events.append("phases complete")

    monkeypatch.setattr("atomrl.workers.actor_worker.checkpoint_rank_phases", phases)

    class NonRootOptimizer:
        # DP non-roots still participate but never have a parameter-state file.
        def __init__(self):
            self.data_parallel_group = SimpleNamespace(rank=lambda: 1)

        def state_dict(self):
            return {"step": 3}

        def load_state_dict(self, state):
            assert state == {"step": 3}

        def save_parameter_state(self, path):
            events.append("gather")

        def load_parameter_state(self, path):
            events.append("scatter")

    module = torch.nn.Linear(2, 2)
    module.register_state_dict_pre_hook(lambda *_: events.append("save"))
    module.register_load_state_dict_pre_hook(lambda *_: events.append("load"))
    engine = _engine(events)
    engine.module = module
    engine.optimizer = NonRootOptimizer()
    worker = object.__new__(AtomActorWorker)
    worker._engine = engine
    worker.rank, worker.world_size = 1, 2
    original = module.weight.detach().clone()
    assert worker.save_checkpoint(str(tmp_path), global_step=3)
    assert events == [
        *_moved("reload", False),
        "save",
        "phases complete",
        "gather",
        *_moved("offload", True),
    ]
    events.clear()
    module.weight.data.zero_()
    assert worker.load_checkpoint(str(tmp_path)) == 3
    assert events == [
        *_moved("reload", False),
        "load",
        "phases complete",
        "scatter",
        *_moved("offload", True),
    ]
    torch.testing.assert_close(module.weight, original)

    events.clear()
    with pytest.raises(FileNotFoundError):
        worker.load_checkpoint(str(tmp_path / "missing"))
    assert events == [*_moved("reload", False), *_moved("offload", True)]


def test_the_parameter_state_gather_runs_as_a_checkpoint_phase(
    events, monkeypatch, tmp_path
):
    """Every rank enters it, and a failed write on the DP root reaches every
    rank through the phase's failure exchange, so none commits."""
    from atomrl.workers import actor_worker

    monkeypatch.setenv("ATOMRL_CHECKPOINT_FORMAT", "rank_local")
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda: None)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    real_phase = actor_worker.run_checkpoint_phase

    def phase(rank, world, action, **kwargs):
        events.append("phase")
        real_phase(rank, world, action, **kwargs)
        events.append("phase done")

    monkeypatch.setattr(actor_worker, "run_checkpoint_phase", phase)

    class Optimizer:
        def state_dict(self):
            return {}

        def save_parameter_state(self, path):
            events.append("gather")

    engine = _engine(events)
    engine.module = torch.nn.Linear(2, 2)
    engine.optimizer = Optimizer()
    worker = object.__new__(AtomActorWorker)
    worker._engine = engine
    worker.rank, worker.world_size = 0, 1
    worker.save_checkpoint(str(tmp_path), global_step=1)
    gather = events.index("gather")
    assert events[gather - 1 : gather + 2] == ["phase", "gather", "phase done"]


def test_the_worker_runs_the_megatron_passes_with_the_params_on_the_gpu(
    events, monkeypatch
):
    engine = _engine(events)
    monkeypatch.setattr(
        engine,
        "engine_compute_log_probs",
        lambda batch: events.append(("log_probs", engine.mode)) or batch,
        raising=False,
    )
    monkeypatch.setattr(
        engine,
        "engine_update_policy",
        lambda batch: events.append(("update", engine.mode)) or {},
        raising=False,
    )
    engine._tp_rank, engine._pp_rank, engine._pp_size = 0, 0, 1
    worker = object.__new__(AtomActorWorker)
    worker._engine = engine
    batch = DataProto(tensors={"input_ids": torch.ones(1, 2, dtype=torch.long)})

    worker.compute_log_probs(batch)
    assert events == [
        *_moved("reload", False),
        ("log_probs", "eval"),
        *_moved("offload", True),
    ]
    events.clear()
    worker.update_policy(batch)
    assert events == [
        *_moved("reload", True),
        ("update", "train"),
        *_moved("offload", True),
    ]
