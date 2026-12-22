# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Order of events when a colocated, sleeping vLLM rollout takes new weights over IPC."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest
from atomrl.trainer.rl_trainer import RLTrainer


class _Trainer(RLTrainer):
    _releases_memory_for_rollout = False


def test_actors_free_their_cache_before_a_sleeping_rollout_wakes(
    monkeypatch,
):
    events = []
    fake_ray = ModuleType("ray")
    fake_ray.wait = lambda pending, num_returns=1: ([pending[0]], pending[1:])
    fake_ray.get = lambda ref: {}
    monkeypatch.setitem(sys.modules, "ray", fake_ray)

    trainer = object.__new__(_Trainer)
    trainer.global_step = 0
    trainer.config = SimpleNamespace(
        weight_sync=SimpleNamespace(backend="auto", resolve_fp8_quantize=lambda: False),
        policy=SimpleNamespace(
            generation=SimpleNamespace(
                vllm_cfg=SimpleNamespace(
                    update_weights_bucket_megabytes=512, use_shm=False
                ),
            )
        ),
    )
    trainer._ray_rollout_mgr = SimpleNamespace(
        servers=[
            SimpleNamespace(
                update_weights_from_ipc=SimpleNamespace(remote=lambda *a: "recv")
            )
        ],
    )
    trainer._ipc_endpoints_match_actors = lambda mgr: True
    trainer._actor_wg = SimpleNamespace(
        execute_all_sync=lambda name, **kw: events.append(name) or [{}],
        execute_all_async=lambda name, **kw: events.append(name) or ["send"],
    )
    trainer._ray_vllm_engine = SimpleNamespace(
        enable_sleep=True,
        wake=lambda tags=None: events.append(f"wake {tags[0]}"),
    )

    trainer._sync_weights_ipc()

    assert events == [
        "free_cached_memory",
        "wake weights",
        "update_weights_ipc_send",
        "wake kv_cache",
    ]


def test_with_parameter_offload_the_kv_cache_wakes_into_the_parameters_memory(
    monkeypatch,
):
    events = []
    fake_ray = ModuleType("ray")
    fake_ray.wait = lambda pending, num_returns=1: ([pending[0]], pending[1:])
    fake_ray.get = lambda ref: {}
    monkeypatch.setitem(sys.modules, "ray", fake_ray)

    trainer = object.__new__(_Trainer)
    trainer.global_step = 0
    trainer.config = SimpleNamespace(
        weight_sync=SimpleNamespace(backend="auto", resolve_fp8_quantize=lambda: False),
        policy=SimpleNamespace(
            generation=SimpleNamespace(
                vllm_cfg=SimpleNamespace(
                    update_weights_bucket_megabytes=512, use_shm=False
                )
            ),
            training=SimpleNamespace(
                megatron_cfg=SimpleNamespace(offload_params_during_rollout=True)
            ),
        ),
    )
    trainer._ray_rollout_mgr = SimpleNamespace(
        servers=[
            SimpleNamespace(
                update_weights_from_ipc=SimpleNamespace(remote=lambda *a: "recv")
            )
        ],
    )
    trainer._ipc_endpoints_match_actors = lambda mgr: True
    trainer._actor_wg = SimpleNamespace(
        execute_all_sync=lambda name, **kw: events.append(name) or [{}],
        execute_all_async=lambda name, **kw: events.append(name) or ["send"],
    )
    trainer._ray_vllm_engine = SimpleNamespace(
        enable_sleep=True,
        wake=lambda tags=None: events.append(f"wake {tags[0]}"),
    )

    trainer._sync_weights_ipc()

    assert events == [
        "free_cached_memory",
        "wake weights",
        "update_weights_ipc_send",
        "offload_params",
        "free_cached_memory",
        "wake kv_cache",
    ]


@pytest.mark.parametrize("offload", [False, True])
def test_a_safetensors_sync_parks_the_parameters_before_the_rollout_weights_wake(
    monkeypatch, tmp_path, offload
):
    """The weights are on disk before the rollout wakes: its weights wake into the
    parameters' room when they park in host memory, not on top of them."""
    events = []
    monkeypatch.setenv("ATOMRL_WEIGHT_SYNC_DIR", str(tmp_path))
    trainer = object.__new__(_Trainer)
    trainer.config = SimpleNamespace(
        weight_sync=SimpleNamespace(backend="auto"),
        policy=SimpleNamespace(
            model_name=str(tmp_path / "model"),
            training=SimpleNamespace(
                megatron_cfg=SimpleNamespace(offload_params_during_rollout=offload)
            ),
        ),
    )
    trainer._actor_wg = SimpleNamespace(
        execute_all_sync=lambda name, **kw: events.append(name)
        or [{"num_params": 1, "total_bytes": 1}],
    )
    trainer._ray_vllm_engine = SimpleNamespace(
        enable_sleep=True,
        wake=lambda tags=None: events.append(f"wake {tags[0]}"),
    )
    mgr = SimpleNamespace(reload_weights_from_path=lambda path: events.append("reload"))

    trainer._sync_weights_safetensors(mgr)

    parked = ["offload_params", "free_cached_memory"] if offload else []
    assert events == [
        "export_state_dict_safetensors",
        *parked,
        "wake weights",
        "reload",
        "wake kv_cache",
    ]


def _ipc_tensor_trainer(monkeypatch, events, peer_rounds):
    fake_ray = ModuleType("ray")
    fake_ray.get = lambda refs: refs
    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    trainer = object.__new__(_Trainer)
    trainer.config = SimpleNamespace(
        weight_sync=SimpleNamespace(backend="ipc_tensors", bucket_size_mb=64),
        policy=SimpleNamespace(),
    )
    peers = iter(peer_rounds)

    def call(name, **kw):
        events.append(name)
        if name == "ipc_tensor_handles_local":
            return [
                {"device": f"gpu{r}", "handles": [(f"own{r}", "h")], "bytes": 10}
                for r in range(2)
            ]
        if name == "ipc_tensor_handles_peer_round":
            return next(peers)
        return [{}]

    trainer._actor_wg = SimpleNamespace(execute_all_sync=call)
    trainer._ray_vllm_engine = SimpleNamespace(
        enable_sleep=True,
        wake=lambda tags=None: events.append(f"wake {tags[0]}"),
    )

    def server(i):
        def method(name):
            def remote(*args):
                events.append((f"{name} {i}", *args))
                return 5 if name == "end" else True

            return SimpleNamespace(remote=remote)

        return SimpleNamespace(
            **{
                f"{n}_ipc_tensor{'_round' if n == 'push' else '_sync'}": method(n)
                for n in ("begin", "push", "end", "abort")
            }
        )

    mgr = SimpleNamespace(servers=[server(0), server(1)])
    return trainer, mgr


def test_an_ipc_tensor_sync_writes_the_local_round_then_each_peer_round_and_frees_it():
    events = []
    received = [
        {"device": "gpu0", "handles": [("peer0", "h")], "bytes": 4, "done": False},
        {"device": "gpu1", "handles": [], "bytes": 0, "done": False},
    ]
    done = [
        {"device": f"gpu{r}", "handles": [], "bytes": 0, "done": True} for r in range(2)
    ]
    monkeypatch = pytest.MonkeyPatch()
    trainer, mgr = _ipc_tensor_trainer(monkeypatch, events, [received, done])
    try:
        trainer._sync_weights_ipc_tensors(mgr)
    finally:
        monkeypatch.undo()

    local = {"gpu0": [("own0", "h")], "gpu1": [("own1", "h")]}
    peer = {"gpu0": [("peer0", "h")]}
    assert events == [
        "free_cached_memory",
        "wake weights",
        ("begin 0",),
        ("begin 1",),
        "ipc_tensor_handles_local",
        ("push 0", local),
        ("push 1", local),
        "ipc_tensor_handles_peer_round",
        ("push 0", peer),
        ("push 1", peer),
        "release_ipc_round",
        "ipc_tensor_handles_peer_round",
        "release_ipc_round",
        ("end 0",),
        ("end 1",),
        "wake kv_cache",
    ]
    assert trainer._last_weight_sync_metrics["weight_sync/ipc_tensor_rounds"] == 2.0
    assert trainer._last_weight_sync_metrics["weight_sync/bytes"] == 24.0


@pytest.mark.parametrize("kv_first", [False, True])
def test_an_ipc_tensor_sync_can_wake_the_kv_cache_before_parking_the_parameters(
    kv_first,
):
    events = []
    done = [
        {"device": f"gpu{r}", "handles": [], "bytes": 0, "done": True} for r in range(2)
    ]
    monkeypatch = pytest.MonkeyPatch()
    trainer, mgr = _ipc_tensor_trainer(monkeypatch, events, [done])
    trainer.config.weight_sync.wake_kv_before_offload = kv_first
    trainer.config.policy = SimpleNamespace(
        training=SimpleNamespace(
            megatron_cfg=SimpleNamespace(offload_params_during_rollout=True)
        ),
    )
    try:
        trainer._sync_weights_ipc_tensors(mgr)
    finally:
        monkeypatch.undo()

    parked = ["offload_params", "free_cached_memory"]
    assert events[-3:] == (
        ["wake kv_cache", *parked] if kv_first else [*parked, "wake kv_cache"]
    )


@pytest.mark.parametrize("settle_s", [0.0, 30.0])
def test_an_ipc_tensor_sync_can_let_the_cards_settle_before_the_kv_wake(settle_s):
    """A colocated ATOM that allocates while the driver is still reclaiming what the actors
    just parked was held in the driver: a two-node graph recapture stalled past 300 s.
    """
    events = []
    done = [
        {"device": f"gpu{r}", "handles": [], "bytes": 0, "done": True} for r in range(2)
    ]
    monkeypatch = pytest.MonkeyPatch()
    trainer, mgr = _ipc_tensor_trainer(monkeypatch, events, [done])
    trainer.config.weight_sync.settle_before_kv_wake_s = settle_s
    trainer.config.policy = SimpleNamespace(
        training=SimpleNamespace(
            megatron_cfg=SimpleNamespace(offload_params_during_rollout=True)
        ),
    )
    actors = trainer._actor_wg.execute_all_sync

    def call(name, **kw):
        if name != "settle_device_memory":
            return actors(name, **kw)
        events.append(f"settle {kw['max_wait_s']:g}")
        return [
            {"waited_s": 2.0, "free_before_gib": 100.0, "free_after_gib": 117.0}
        ] * 2

    trainer._actor_wg = SimpleNamespace(execute_all_sync=call)
    try:
        trainer._sync_weights_ipc_tensors(mgr)
    finally:
        monkeypatch.undo()

    settled = [f"settle {settle_s:g}"] if settle_s else []
    tail = ["offload_params", "free_cached_memory", *settled, "wake kv_cache"]
    assert events[-len(tail) :] == tail


def test_an_ipc_tensor_sync_brings_parked_parameters_back_before_handing_them_out():
    """After a validation rollout (`val_before_train`) the next rollout's sync came while the
    actors' parameters were still parked in host memory, and their views had no storage.
    """
    events = []
    done = [
        {"device": f"gpu{r}", "handles": [], "bytes": 0, "done": True} for r in range(2)
    ]
    monkeypatch = pytest.MonkeyPatch()
    trainer, mgr = _ipc_tensor_trainer(monkeypatch, events, [done])
    trainer.config.policy = SimpleNamespace(
        training=SimpleNamespace(
            megatron_cfg=SimpleNamespace(offload_params_during_rollout=True)
        ),
    )
    trainer._actor_params_parked = True
    try:
        trainer._sync_weights_ipc_tensors(mgr)
    finally:
        monkeypatch.undo()

    assert events.index("onload_params") < events.index("ipc_tensor_handles_local")
    assert events[-3:] == ["offload_params", "free_cached_memory", "wake kv_cache"]


def test_a_steps_update_reaches_the_callbacks_once_before_the_parameters_park():
    """A checkpoint of the updated weights has to be written there: by the step's end they are
    in host memory, and the sync before the update (after `val_before_train`) has old ones.
    """
    events = []
    done = [
        {"device": f"gpu{r}", "handles": [], "bytes": 0, "done": True} for r in range(2)
    ]
    monkeypatch = pytest.MonkeyPatch()
    trainer, mgr = _ipc_tensor_trainer(monkeypatch, events, [done, done])
    trainer.config.policy = SimpleNamespace(
        training=SimpleNamespace(
            megatron_cfg=SimpleNamespace(offload_params_during_rollout=True)
        ),
    )
    trainer.global_step = 3
    trainer.callbacks = [
        SimpleNamespace(
            on_params_parking=lambda t, step: events.append(f"parking {step}")
        )
    ]
    try:
        trainer._sync_weights_ipc_tensors(mgr)
        trainer._updated_step = 3
        trainer._sync_weights_ipc_tensors(mgr)
        trainer._onload_actor_params()
        trainer._offload_actor_params()
    finally:
        monkeypatch.undo()

    parks = [e for e in events if e == "offload_params" or str(e).startswith("parking")]
    assert parks == ["offload_params", "parking 3", "offload_params", "offload_params"]
    assert events.index("parking 3") > events.index(
        "ipc_tensor_handles_local", events.index("onload_params")
    )


def test_an_ipc_tensor_sync_that_fails_aborts_both_ends():
    events = []
    monkeypatch = pytest.MonkeyPatch()
    trainer, mgr = _ipc_tensor_trainer(
        monkeypatch, events, []
    )  # the first peer round raises
    try:
        with pytest.raises(StopIteration):
            trainer._sync_weights_ipc_tensors(mgr)
    finally:
        monkeypatch.undo()
    assert events[-3:] == ["abort_ipc_rounds", ("abort 0",), ("abort 1",)]


@pytest.mark.parametrize("r3", [False, True])
def test_an_atom_rollout_returns_its_routes_when_the_trainer_replays_them(
    monkeypatch, r3
):
    from atomrl.engine.inference import atom_ray_server, vllm_http_engine

    built = {}

    class Manager:
        num_replicas = 1

        def __init__(self, wg, model_name, engine_kwargs, **kw):
            built.update(engine_kwargs)

        def create(self):
            pass

    monkeypatch.setattr(atom_ray_server, "ATOMReplicaManager", Manager)
    monkeypatch.setattr(vllm_http_engine, "VLLMHttpEngine", lambda mgr, **kw: None)
    trainer = object.__new__(_Trainer)
    trainer.config = SimpleNamespace(
        seed=1,
        moe=SimpleNamespace(r3=SimpleNamespace(enabled=r3, rollout_replay=False)),
        weight_sync=SimpleNamespace(backend="ipc_tensors"),
    )
    trainer._actor_wg = object()
    vcfg = SimpleNamespace(
        gpu_memory_utilization=0.5,
        max_num_batched_tokens=8,
        max_num_seqs=4,
        enforce_eager=True,
        trust_remote_code=True,
        enable_chunked_prefill=True,
        max_model_len=64,
        quantization="",
        sleep_level=2,
        enable_sleep_mode=True,
    )
    atom_cfg = SimpleNamespace(
        tensor_parallel_size=8, expert_parallel_size=8, engine_kwargs={}
    )

    trainer._setup_ray_atom_rollout("model", vcfg, atom_cfg)

    assert built.get("enable_return_routed_experts", False) is r3
    assert (
        built["enable_expert_parallel"] is True and built["tensor_parallel_size"] == 8
    )


def _rollout_setup_trainer(monkeypatch, events, *, separated):
    fake_transformers = ModuleType("transformers")
    fake_transformers.AutoTokenizer = SimpleNamespace(
        from_pretrained=lambda name, trust_remote_code: SimpleNamespace(
            pad_token="<pad>", eos_token="</s>"
        ),
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    trainer = object.__new__(_Trainer)
    trainer.config = SimpleNamespace(
        policy=SimpleNamespace(
            generation_backend="vllm",
            generation=SimpleNamespace(
                vllm_cfg=SimpleNamespace(transport="ray_http"),
                atom_cfg=SimpleNamespace(transport="fifo"),
            ),
        )
    )
    trainer._use_ray_controller = True
    trainer._use_vllm = True
    trainer._gen_backend = "vllm"
    trainer._rollout_wg = object() if separated else None
    trainer._actor_wg = SimpleNamespace(
        execute_all_sync=lambda name, **kw: events.append(name) or [{}]
    )
    trainer._setup_ray_vllm_rollout = lambda model_name, vcfg: events.append(
        "start vllm"
    )
    return trainer


def test_a_colocated_vllm_starts_without_touching_the_actors(
    monkeypatch,
):
    events = []

    _rollout_setup_trainer(
        monkeypatch, events, separated=False
    )._setup_ray_rollout_engine("model")

    assert events == ["start vllm"]


def test_actors_free_their_cache_before_a_colocated_atom_starts(
    monkeypatch,
):
    """ATOM sizes its KV from the free device memory."""
    events = []
    trainer = _rollout_setup_trainer(monkeypatch, events, separated=False)
    trainer.config.policy.generation.atom_cfg.transport = "ray_http"
    trainer._use_vllm, trainer._gen_backend = False, "atom"
    trainer.config.policy.generation_backend = "atom"
    trainer._setup_ray_atom_rollout = lambda model_name, vcfg, atom_cfg: events.append(
        "start atom"
    )

    trainer._setup_ray_rollout_engine("model")

    assert events == ["free_cached_memory", "start atom"]


def test_with_parameter_offload_a_colocated_atom_starts_into_the_parameters_memory(
    monkeypatch,
):
    events = []
    trainer = _rollout_setup_trainer(monkeypatch, events, separated=False)
    trainer.config.policy.generation.atom_cfg.transport = "ray_http"
    trainer.config.policy.training = SimpleNamespace(
        megatron_cfg=SimpleNamespace(offload_params_during_rollout=True)
    )
    trainer._use_vllm, trainer._gen_backend = False, "atom"
    trainer.config.policy.generation_backend = "atom"
    trainer._setup_ray_atom_rollout = lambda model_name, vcfg, atom_cfg: events.append(
        "start atom"
    )

    trainer._setup_ray_rollout_engine("model")

    assert events == [
        "free_cached_memory",
        "offload_params",
        "free_cached_memory",
        "start atom",
    ]


def test_a_separated_rollout_starts_without_touching_the_actors(monkeypatch):
    events = []

    _rollout_setup_trainer(
        monkeypatch, events, separated=True
    )._setup_ray_rollout_engine("model")

    assert events == ["start vllm"]
