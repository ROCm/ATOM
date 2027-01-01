# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""An ATOM rollout's setup preflight: a Lumen DSV4 FP8 actor's rollout runs in
the FP8 formats the actor's fake quant follows, a checkpoint-format sync is
refused before any replica starts where the replicas' engine kwargs cannot carry
it, a weight sync a rank does not offer is refused once the replicas are up, and
so is a sleep level that releases weights a rank cannot reload, and a replica
whose ranks disagree on the protocol version; the replicas are registered on
the trainer before these checks."""

from __future__ import annotations

import asyncio
import re
import sys
from types import ModuleType, SimpleNamespace

import pytest
from atomrl.core.config import WeightSyncConfig
from atomrl.engine.inference import atom_ray_server, vllm_http_engine
from atomrl.engine.inference.atom_ray_server import (
    DSV4_ATOM_FORMATS,
    ATOMRayServer,
    ATOMReplicaManager,
)
from atomrl.trainer.rl_trainer import RLTrainer

E8M0_ENV = "ATOM_FP8_BLOCKSCALE_USE_E8M0_SCALE"
CHECKPOINT_FORMAT = "checkpoint_format_weight_update"
WEIGHT_RELOAD = "weight_reload"


def _trainer(training_backend, fp8="e4m3", fp8_sync=True, backend="auto"):
    """`fp8_sync`: the trainer quantizes the weight sync, so an ATOM rollout
    takes it in checkpoint format (the rollout loads a block-FP8 checkpoint,
    see `replicas`)."""
    trainer = object.__new__(RLTrainer)
    trainer.config = SimpleNamespace(
        seed=1,
        policy=SimpleNamespace(
            training_backend=training_backend,
            generation_backend="atom",
            draft=SimpleNamespace(enabled=False),
            training=SimpleNamespace(sampled_logprob_vocab_size=0),
        ),
        quantization=SimpleNamespace(training=SimpleNamespace(fp8=fp8)),
        moe=SimpleNamespace(r3=SimpleNamespace(enabled=False, rollout_replay=False)),
        weight_sync=WeightSyncConfig(
            backend=backend,
            fp8_quantization_location="trainer" if fp8_sync else None,
        ),
    )
    trainer._actor_wg = SimpleNamespace(num_workers=16)
    return trainer


def _atom_cfg(kv_cache_dtype="auto", tensor_parallel_size=8, **kwargs):
    engine_kwargs = kwargs.pop("engine_kwargs", {})
    return SimpleNamespace(
        tensor_parallel_size=tensor_parallel_size,
        kv_cache_dtype=kv_cache_dtype,
        engine_kwargs=engine_kwargs,
        **kwargs,
    )


VCFG = SimpleNamespace(
    seed=None,
    max_model_len=None,
    quantization="",
    use_shm=False,
    gpu_memory_utilization=0.5,
    max_num_batched_tokens=8192,
    max_num_seqs=256,
    enforce_eager=False,
    trust_remote_code=True,
    enable_chunked_prefill=True,
    sleep_level=1,
    enable_sleep_mode=True,
)


def _vcfg(**overrides):
    return SimpleNamespace(**{**vars(VCFG), **overrides})


@pytest.fixture
def replicas(monkeypatch):
    """Two fake ATOM replicas of 8 ranks each, of a checkpoint
    `fp8_checkpoint_refusal` accepts unless `checkpoint["is_accepted"]` says
    otherwise. The manager's own capability checks
    run; `formats[i]` is what replica i reports, and `ranks[i]` what each of
    its ranks reports to `get_worker_capabilities` (both weight syncs by
    default). `rdma` records the RDMA group the trainer builds."""
    formats = [dict(DSV4_ATOM_FORMATS), dict(DSV4_ATOM_FORMATS)]
    ranks = [
        [
            {
                "protocol_version": 1,
                "features": [CHECKPOINT_FORMAT, WEIGHT_RELOAD],
                "unavailable": {},
            }
            for _ in range(8)
        ]
        for _ in range(2)
    ]
    checkpoint = {"is_accepted": True}
    created = []
    rpcs = []
    rdma = []

    class _Manager(ATOMReplicaManager):
        def __init__(self, wg, model, engine_kwargs, *, extra_env=None, **kwargs):
            self.engine_kwargs = engine_kwargs
            self.extra_env = extra_env
            self.num_replicas = 2
            self.servers = [
                SimpleNamespace(
                    rollout_formats=SimpleNamespace(remote=lambda i=i: formats[i])
                )
                for i in range(2)
            ]
            created.append(self)

        def create(self):
            pass

        def collective_rpc(self, method, *args, **kwargs):
            rpcs.append(method)
            return ranks

        def init_rdma_weight_group(self, actor_wg, **kwargs):
            rdma.append(kwargs["group_name"])

    monkeypatch.delenv(E8M0_ENV, raising=False)
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(get=lambda refs: refs))
    monkeypatch.setattr(atom_ray_server, "ATOMReplicaManager", _Manager)
    monkeypatch.setattr(
        atom_ray_server,
        "fp8_checkpoint_refusal",
        lambda model: (
            None
            if checkpoint["is_accepted"]
            else f"{model!r} is not a block-FP8 checkpoint"
        ),
    )
    monkeypatch.setattr(
        vllm_http_engine,
        "VLLMHttpEngine",
        lambda mgr, **kw: SimpleNamespace(manager=mgr),
    )
    return SimpleNamespace(
        formats=formats,
        ranks=ranks,
        checkpoint=checkpoint,
        created=created,
        rpcs=rpcs,
        rdma=rdma,
    )


@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8"])
def test_a_lumen_dsv4_fp8_actor_gets_atom_in_its_formats(replicas, kv_cache_dtype):
    created = replicas.created
    RLTrainer._setup_ray_atom_rollout(
        _trainer("megatron_lumen_dsv4"), "model", VCFG, _atom_cfg(kv_cache_dtype)
    )
    assert created[0].engine_kwargs["kv_cache_dtype"] == "fp8"
    assert created[0].engine_kwargs["index_cache_dtype"] == "fp8"
    assert created[0].extra_env == {E8M0_ENV: "0"}


@pytest.mark.parametrize(
    ("training_backend", "fp8"),
    [
        ("megatron_native", "e4m3"),
        ("megatron_lumen_dsv4", None),
        # Not FP8 to FP8Config, as the DSV4 engine reads it.
        ("megatron_lumen_dsv4", "hybrid"),
    ],
)
def test_other_actors_keep_atoms_defaults(replicas, training_backend, fp8):
    """Nor are the replicas' formats compared with a Lumen DSV4 FP8 actor's."""
    created = replicas.created
    for formats in replicas.formats:
        formats.update(kv_cache_dtype="bf16", blockscale_e8m0_scale=True)
    RLTrainer._setup_ray_atom_rollout(
        _trainer(training_backend, fp8), "model", VCFG, _atom_cfg()
    )
    assert "kv_cache_dtype" not in created[0].engine_kwargs
    assert "index_cache_dtype" not in created[0].engine_kwargs
    assert created[0].extra_env == {}


@pytest.mark.parametrize(
    ("atom_cfg", "env", "got"),
    [
        (_atom_cfg("bf16"), None, "'kv_cache_dtype': 'bf16'"),
        (
            _atom_cfg(engine_kwargs={"index_cache_dtype": "fp4"}),
            None,
            "'index_cache_dtype': 'fp4'",
        ),
        (_atom_cfg(), "1", f"'{E8M0_ENV}': '1'"),
    ],
)
def test_other_formats_for_a_lumen_dsv4_fp8_actor_are_refused(
    replicas, monkeypatch, atom_cfg, env, got
):
    if env is not None:
        monkeypatch.setenv(E8M0_ENV, env)
    with pytest.raises(ValueError, match=re.escape(got)):
        RLTrainer._setup_ray_atom_rollout(
            _trainer("megatron_lumen_dsv4"), "model", VCFG, atom_cfg
        )
    assert replicas.created == []


def test_a_replica_in_other_formats_fails_setup(replicas):
    replicas.formats[1]["blockscale_e8m0_scale"] = True
    trainer = _trainer("megatron_lumen_dsv4")
    with pytest.raises(RuntimeError, match=r"ATOM replicas run in \{1: "):
        RLTrainer._setup_ray_atom_rollout(trainer, "model", VCFG, _atom_cfg())
    # Registered before the check, so the trainer's shutdown stops the replicas.
    (mgr,) = replicas.created
    assert trainer._ray_rollout_mgr is mgr
    assert trainer._ray_vllm_engine.manager is mgr


@pytest.mark.parametrize(
    ("trainer", "vcfg", "atom_cfg", "is_checkpoint_accepted", "match"),
    [
        (
            _trainer("megatron_native"),
            VCFG,
            _atom_cfg(online_quant_config={"global_quant_config": "per_block_fp8"}),
            True,
            "quantizes online",
        ),
        (
            _trainer("megatron_native"),
            VCFG,
            _atom_cfg(
                engine_kwargs={
                    "online_quant_config": {"global_quant_config": "per_block_fp8"}
                }
            ),
            True,
            "quantizes online",
        ),
        (
            _trainer("megatron_native"),
            _vcfg(quantization="fp8_per_block"),
            _atom_cfg(),
            True,
            "quantizes online",
        ),
        (
            _trainer("megatron_native"),
            VCFG,
            _atom_cfg(),
            False,
            "is not a block-FP8 checkpoint",
        ),
    ],
    ids=[
        "online_quant",
        "engine_kwargs_online_quant",
        "vllm_quantization",
        "checkpoint_refused",
    ],
)
def test_a_checkpoint_format_sync_the_config_cannot_carry_starts_no_replica(
    replicas, trainer, vcfg, atom_cfg, is_checkpoint_accepted, match
):
    replicas.checkpoint["is_accepted"] = is_checkpoint_accepted
    with pytest.raises(ValueError, match=re.escape(match)):
        RLTrainer._setup_ray_atom_rollout(trainer, "model", vcfg, atom_cfg)
    assert replicas.created == []


def test_a_checkpoint_format_sync_asks_every_rank_for_its_capability(replicas):
    """And not for the in-place reload, which it does not use."""
    for replica in replicas.ranks:
        for rank in replica:
            rank["features"] = [CHECKPOINT_FORMAT]
            rank["unavailable"] = {WEIGHT_RELOAD: "the runner cannot reload"}
    RLTrainer._setup_ray_atom_rollout(
        _trainer("megatron_lumen_dsv4"), "model", VCFG, _atom_cfg()
    )
    assert len(replicas.created) == 1
    assert replicas.rpcs == ["get_worker_capabilities"]


@pytest.mark.parametrize("use_shm", [False, True])
def test_a_bf16_sync_is_not_checked_as_a_checkpoint_format_one(replicas, use_shm):
    """Not even on a BF16 checkpoint, with shared memory, or with no rank
    offering the checkpoint format: none of it applies to a BF16 sync, which
    asks for the in-place reload alone."""
    replicas.checkpoint["is_accepted"] = False
    for rank in replicas.ranks[0]:
        rank["features"] = [WEIGHT_RELOAD]
    RLTrainer._setup_ray_atom_rollout(
        _trainer("megatron_native", fp8_sync=False),
        "model",
        _vcfg(use_shm=use_shm),
        _atom_cfg(tensor_parallel_size=1),
    )
    assert len(replicas.created) == 1
    assert replicas.rpcs == ["get_worker_capabilities"]


def test_without_weight_sync_no_format_or_capability_is_checked(replicas):
    """No weights go to the replicas then, in any format: not even a BF16
    checkpoint with no rank offering either way to take weights is refused."""
    replicas.checkpoint["is_accepted"] = False
    for replica in replicas.ranks:
        for rank in replica:
            rank["features"] = []
    trainer = _trainer("megatron_native")
    trainer.config.weight_sync.enabled = False
    RLTrainer._setup_ray_atom_rollout(trainer, "model", VCFG, _atom_cfg())
    assert len(replicas.created) == 1


@pytest.mark.parametrize("backend", ["auto", "shared_folder"])
def test_a_rank_that_cannot_reload_weights_refuses_a_bf16_sync(replicas, backend):
    """IPC, shared memory and the safetensors fallback all reload in place."""
    rank = replicas.ranks[1][4]
    rank["features"] = [CHECKPOINT_FORMAT]
    rank["unavailable"] = {WEIGHT_RELOAD: "the runner cannot reload"}
    with pytest.raises(
        RuntimeError,
        match=re.escape(
            f"capability {WEIGHT_RELOAD} is missing, by replica: "
            "{1: 'the runner cannot reload'}"
        ),
    ):
        RLTrainer._setup_ray_atom_rollout(
            _trainer("megatron_native", fp8_sync=False, backend=backend),
            "model",
            VCFG,
            _atom_cfg(),
        )


def test_an_rdma_sync_is_not_asked_for_the_in_place_reload(replicas):
    """init_rdma_weight_group asks for the RDMA receiver instead."""
    for replica in replicas.ranks:
        for rank in replica:
            rank["features"] = []
            rank["unavailable"] = {WEIGHT_RELOAD: "the runner cannot reload"}
    RLTrainer._setup_ray_atom_rollout(
        _trainer("megatron_native", fp8_sync=False, backend="rdma"),
        "model",
        VCFG,
        _atom_cfg(),
    )
    assert replicas.rpcs == []
    assert len(replicas.rdma) == 1


def test_a_replica_that_cannot_take_fp8_weights_fails_setup_with_atoms_reason(
    replicas,
):
    for replica in replicas.ranks:
        replica[3]["features"] = []
        replica[3]["unavailable"] = {CHECKPOINT_FORMAT: "a draft model is loaded"}
    # A rank that reports neither has no reason to give.
    replicas.ranks[1][5]["features"] = []
    with pytest.raises(
        RuntimeError,
        match=re.escape(
            f"capability {CHECKPOINT_FORMAT} is missing, by replica: "
            "{0: 'a draft model is loaded', "
            "1: 'a draft model is loaded; not reported'}"
        ),
    ):
        RLTrainer._setup_ray_atom_rollout(
            _trainer("megatron_lumen_dsv4"), "model", VCFG, _atom_cfg()
        )


def test_a_rank_that_cannot_reload_weights_refuses_a_level_2_sleep(replicas):
    replicas.ranks[1][2]["unavailable"]["weight_release"] = "FP8 cannot reload"
    with pytest.raises(
        RuntimeError,
        match=re.escape("sleep_level=2 releases the rollout's weights"),
    ) as error:
        RLTrainer._setup_ray_atom_rollout(
            _trainer("megatron_lumen_dsv4"),
            "model",
            _vcfg(sleep_level=2),
            _atom_cfg(),
        )
    assert "{1: 'FP8 cannot reload'}" in str(error.value)


@pytest.mark.parametrize(
    ("sleep_level", "enable_sleep_mode", "has_refusing_rank", "rpcs"),
    [
        # The first query is the BF16 sync's weight_reload check. No rank lists
        # weight_release as unavailable (a resident sleep lists it in neither
        # report).
        (2, True, False, ["get_worker_capabilities"] * 2),
        # Level 1 keeps the weights, and without sleep mode nothing sleeps,
        # whatever the ranks say.
        (1, True, True, ["get_worker_capabilities"]),
        (2, False, True, ["get_worker_capabilities"]),
    ],
)
def test_sleep_that_releases_no_unreloadable_weights_is_accepted(
    replicas, sleep_level, enable_sleep_mode, has_refusing_rank, rpcs
):
    if has_refusing_rank:
        replicas.ranks[0][0]["unavailable"]["weight_release"] = "cannot reload"
    RLTrainer._setup_ray_atom_rollout(
        _trainer("megatron_native", fp8_sync=False),
        "model",
        _vcfg(sleep_level=sleep_level, enable_sleep_mode=enable_sleep_mode),
        _atom_cfg(),
    )
    assert replicas.rpcs == rpcs


@pytest.mark.parametrize(
    ("trainer", "sleep_level"),
    [
        # The checkpoint-format sync's capability check asks first.
        (_trainer("megatron_lumen_dsv4"), 1),
        # An RDMA sync asks for its receiver in init_rdma_weight_group (stubbed
        # here), after the level-2 sleep check, which asks first.
        (_trainer("megatron_native", fp8_sync=False, backend="rdma"), 2),
    ],
)
def test_ranks_that_disagree_on_the_protocol_version_fail_setup(
    replicas, trainer, sleep_level
):
    """A rank without a version counts as version 0."""
    for rank in replicas.ranks[1]:
        rank["protocol_version"] = 1
    del replicas.ranks[1][6]["protocol_version"]
    with pytest.raises(
        RuntimeError,
        match=re.escape(
            "the ranks of ATOM replica 1 disagree on the RPC protocol version: [0, 1]"
        ),
    ):
        RLTrainer._setup_ray_atom_rollout(
            trainer,
            "model",
            _vcfg(sleep_level=sleep_level),
            _atom_cfg(),
        )


def test_ranks_that_agree_on_a_protocol_version_pass_setup(replicas):
    """Each replica may report its own version; only a replica's ranks must agree."""
    for replica_rank, replica in enumerate(replicas.ranks):
        for rank in replica:
            rank["protocol_version"] = replica_rank + 1
    RLTrainer._setup_ray_atom_rollout(
        _trainer("megatron_lumen_dsv4"), "model", _vcfg(sleep_level=2), _atom_cfg()
    )
    assert replicas.rpcs == ["get_worker_capabilities"] * 2


def test_a_report_without_features_or_reasons_is_read_as_offering_nothing(replicas):
    """Both keys read with empty defaults, as ATOM's
    WorkerCapabilities.from_payload reads ``features``: the capability check
    refuses the rank with no reason, and the sleep check finds no refusal."""
    replicas.ranks[0][1] = {"protocol_version": 1}
    with pytest.raises(
        RuntimeError,
        match=re.escape(
            f"capability {CHECKPOINT_FORMAT} is missing, by replica: "
            "{0: 'not reported'}"
        ),
    ):
        RLTrainer._setup_ray_atom_rollout(
            _trainer("megatron_lumen_dsv4"), "model", VCFG, _atom_cfg()
        )
    replicas.rpcs.clear()
    RLTrainer._setup_ray_atom_rollout(
        _trainer("megatron_native", fp8_sync=False, backend="rdma"),
        "model",
        _vcfg(sleep_level=2),
        _atom_cfg(),
    )
    assert replicas.rpcs == ["get_worker_capabilities"]


def _rdma_manager(ranks):
    mgr = object.__new__(ATOMReplicaManager)
    mgr.servers = []
    mgr.collective_rpc = lambda method, *a, **k: ranks
    return mgr


def test_rdma_needs_the_receiver_on_every_rank_before_the_rendezvous(monkeypatch):
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(get=lambda refs: refs))
    ranks = [
        [
            {
                "protocol_version": 1,
                "features": ["rdma_weight_receive"],
                "unavailable": {},
            }
        ],
        [
            {
                "protocol_version": 1,
                "features": [],
                "unavailable": {"rdma_weight_receive": "no MoRI"},
            }
        ],
    ]
    actor_wg = SimpleNamespace(
        execute_rank_zero_sync=lambda *a: pytest.fail("rendezvous reached")
    )
    with pytest.raises(
        RuntimeError,
        match=re.escape(
            "capability rdma_weight_receive is missing, by replica: {1: 'no MoRI'}"
        ),
    ):
        _rdma_manager(ranks).init_rdma_weight_group(
            actor_wg,
            interface="eth0",
            hca="mlx5_0",
            require_rdma=False,
            timeout_s=1,
            group_name="g",
        )


def test_ranks_that_disagree_on_the_protocol_version_refuse_rdma_before_the_rendezvous(
    monkeypatch,
):
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(get=lambda refs: refs))
    ranks = [
        [{"protocol_version": v, "features": ["rdma_weight_receive"]} for v in (1, 2)]
    ]
    actor_wg = SimpleNamespace(
        execute_rank_zero_sync=lambda *a: pytest.fail("rendezvous reached")
    )
    with pytest.raises(RuntimeError, match=re.escape("version: [1, 2]")):
        _rdma_manager(ranks).init_rdma_weight_group(
            actor_wg,
            interface="eth0",
            hca="mlx5_0",
            require_rdma=False,
            timeout_s=1,
            group_name="g",
        )


def test_the_server_reports_what_its_engine_resolved():
    server = ATOMRayServer("model", {}, replica_rank=0)
    server.engine = SimpleNamespace(
        config=SimpleNamespace(
            kv_cache_dtype="fp8",
            index_cache_dtype="fp4",
            quant_config=SimpleNamespace(blockscale_e8m0_scale=True),
        )
    )
    assert asyncio.run(server.rollout_formats()) == {
        "kv_cache_dtype": "fp8",
        "index_cache_dtype": "fp4",
        "blockscale_e8m0_scale": True,
    }
    # An ATOM without the scale-format switch reports no format, which fails setup.
    server.engine.config.quant_config = SimpleNamespace()
    assert asyncio.run(server.rollout_formats())["blockscale_e8m0_scale"] is None


@pytest.fixture
def server_envs(monkeypatch):
    envs = []

    class _ServerClass:
        def options(self, **options):
            envs.append(options["runtime_env"]["env_vars"])
            server = SimpleNamespace(launch=SimpleNamespace(remote=lambda: True))
            return SimpleNamespace(remote=lambda **kwargs: server)

    ray = ModuleType("ray")
    ray.get_runtime_context = lambda: SimpleNamespace(
        get_job_id=lambda: "job", get_node_id=lambda: "node"
    )
    ray.remote = lambda cls: _ServerClass()
    ray.get = lambda ref: ref
    util = ModuleType("ray.util")
    strategies = ModuleType("ray.util.scheduling_strategies")
    strategies.NodeAffinitySchedulingStrategy = lambda **kwargs: kwargs
    ray.util, util.scheduling_strategies = util, strategies
    for name, module in (
        ("ray", ray),
        ("ray.util", util),
        ("ray.util.scheduling_strategies", strategies),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(ATOMReplicaManager, "_get_true_vocab_size", lambda self: None)
    return envs


def test_the_manager_sets_its_extra_env_over_forwarded_ones(monkeypatch, server_envs):
    monkeypatch.setenv("ATOM_LOG_LEVEL", "INFO")
    monkeypatch.setenv(E8M0_ENV, "1")

    wg = SimpleNamespace(
        num_workers=1,
        execute_all_sync=lambda name: [{"node_id": "node", "gpu_ids": [3]}],
    )
    mgr = ATOMReplicaManager(
        wg,
        "model",
        {"tensor_parallel_size": 1},
        extra_env={"ATOM_LOG_LEVEL": "DEBUG", E8M0_ENV: "0"},
    )
    mgr.create()

    (env,) = server_envs
    assert env["ATOM_LOG_LEVEL"] == "DEBUG"
    assert env[E8M0_ENV] == "0"
    assert env["CUDA_VISIBLE_DEVICES"] == "3"


def test_tp_groups_keep_worker_order_on_each_node(server_envs):
    infos = [
        {"node_id": node, "gpu_ids": [gpu]}
        for node in ("a", "b", "c", "d")
        for gpu in reversed(range(8))
    ]
    wg = SimpleNamespace(num_workers=32, execute_all_sync=lambda name: infos)
    mgr = ATOMReplicaManager(wg, "model", {"tensor_parallel_size": 8})
    mgr.create()
    assert mgr.num_replicas == 4
    devices = [env["CUDA_VISIBLE_DEVICES"] for env in server_envs]
    assert devices == ["7,6,5,4,3,2,1,0"] * 4


@pytest.mark.parametrize(
    "last, error",
    [
        ({"node_id": "c", "gpu_ids": [1]}, "spans nodes"),
        ({"node_id": "b", "gpu_ids": [0]}, "distinct GPU"),
        ({"node_id": "b", "gpu_ids": []}, "distinct GPU"),
    ],
)
def test_bad_second_tp_group_starts_no_servers(server_envs, last, error):
    infos = [
        {"node_id": "a", "gpu_ids": [0]},
        {"node_id": "a", "gpu_ids": [1]},
        {"node_id": "b", "gpu_ids": [0]},
        last,
    ]
    wg = SimpleNamespace(num_workers=4, execute_all_sync=lambda name: infos)
    mgr = ATOMReplicaManager(wg, "model", {"tensor_parallel_size": 2})
    with pytest.raises(ValueError, match=error):
        mgr.create()
    assert server_envs == []


@pytest.mark.parametrize(
    "num_workers, tensor_parallel_size", [(3, 2), (4, -2)], ids=["uneven", "negative"]
)
def test_workers_that_do_not_split_into_tp_groups_start_no_servers(
    server_envs, num_workers, tensor_parallel_size
):
    infos = [{"node_id": "a", "gpu_ids": [i]} for i in range(num_workers)]
    wg = SimpleNamespace(num_workers=num_workers, execute_all_sync=lambda name: infos)
    mgr = ATOMReplicaManager(
        wg, "model", {"tensor_parallel_size": tensor_parallel_size}
    )
    with pytest.raises(ValueError, match="must be divisible by a positive"):
        mgr.create()
    assert server_envs == []
