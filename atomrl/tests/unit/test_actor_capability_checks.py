# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""An actor class from another package declares what it serves, and a generic
weight-sync backend what it supports; setup refuses, before a model loads, any
option or combination they do not declare, and the driver reads none of the
built-in actor's settings for such an actor."""

from __future__ import annotations

import inspect
import logging
import re
from types import SimpleNamespace

import pytest
from atomrl.architecture.abc.worker_roles import CAPABILITY_CALLS, actor_capabilities
from atomrl.architecture.assembly.runtime_assembler import RuntimeAssembler
from atomrl.architecture.config.assembly_config import DEFAULT_ACTOR_KEY, actor_key
from atomrl.core.config import AtomRLConfig
from atomrl.trainer.option_paths import (
    ACTOR_NEEDS,
    OPTIONS,
    TrainerPath,
    check_setup,
    known_capabilities,
)
from atomrl.trainer.rl_trainer import RLTrainer
from atomrl.workers import AtomActorWorker

# A small declared set, not any real actor's: what the options below need of
# a class that declares its capabilities.
DECLARED = frozenset(
    {
        "loss:grpo",
        "loss:dapo",
        "ref_in_actor",
        "weight_sync:shared_folder",
        "weight_sync:generic",
    }
)

SEPARATED_VLLM = """
controller:
  ray:
    enabled: true
    ref_in_actor: true
    actor: {num_workers: 1, gpus_per_worker: 4, resources: {jax_trainer: 4},
            runtime_env: {env_vars: {XLA_PYTHON_CLIENT_MEM_FRACTION: "0.9"}}}
    rollout: {num_workers: 4}
assembly:
  role_impl_keys: {actor: actor.jax_titan}
  role_options:
    actor:
      maxtext_model: qwen3-8b
      maxtext_overrides: {scan_layers: true, remat_policy: full}
policy:
  generation_backend: vllm
  generation: {vllm_cfg: {transport: ray_http}}
algorithm:
  name: grpo
  grpo: {kl_coeff: 0.01}
weight_sync:
  backend: {backend}
  options: {device_index: 0, library: /opt/rocm/lib/librccl.so}
"""


def _config(tmp_path, backend: str = "shared_folder", **edits) -> AtomRLConfig:
    """The run above; ``edits`` are set after loading, past the schema's own
    cross-checks, so that only check_setup judges them."""
    path = tmp_path / "run.yaml"
    path.write_text(SEPARATED_VLLM.replace("{backend}", backend))
    cfg = AtomRLConfig.from_yaml(path)
    for key, value in edits.items():
        *parents, field = key.split(".")
        target = cfg
        for part in parents:
            target = getattr(target, part)
        setattr(target, field, value)
    return cfg


def _path(capabilities=DECLARED, rollout="ray_http") -> TrainerPath:
    return TrainerPath(
        "rl", rollout=rollout, actor_capabilities=capabilities, actor="Declaring"
    )


def test_the_schema_takes_the_new_sections(tmp_path) -> None:
    cfg = _config(tmp_path)
    actor = cfg.controller.ray.actor
    assert (actor.gpus_per_worker, actor.resources) == (4.0, {"jax_trainer": 4})
    assert actor.runtime_env == {"env_vars": {"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.9"}}
    assert cfg.assembly.role_options["actor"]["maxtext_overrides"] == {
        "scan_layers": True,
        "remat_policy": "full",
    }
    assert cfg.weight_sync.options == {
        "device_index": 0,
        "library": "/opt/rocm/lib/librccl.so",
    }


@pytest.mark.parametrize("backend", ["shared_folder", "auto", "vllm_nccl"])
def test_an_actor_that_declares_what_the_run_needs_passes(tmp_path, backend) -> None:
    check_setup(_config(tmp_path, backend), _path())


@pytest.mark.parametrize(
    ("edits", "named"),
    [
        ({"algorithm.name": "ppo", "algorithm.ppo.kl_coeff": 0.01}, "'loss:ppo'"),
        ({"algorithm.score_centering.enabled": True}, "'score_centering'"),
        ({"quantization.training.fp8": "hybrid"}, "'fp8_training'"),
        ({"moe.r3.rollout_replay": True}, "'r3'"),
        ({"controller.ray.fuse_actor_ref": True}, "'fuse_actor_ref'"),
        ({"policy.draft.enabled": True}, "'draft_training'"),
        ({"policy.generation_backend": "atom"}, "'sampled_logprob_vocab_size'"),
    ],
)
def test_an_option_the_actor_does_not_declare_is_refused(
    tmp_path, edits, named
) -> None:
    cfg = _config(tmp_path, **edits)
    with pytest.raises(ValueError, match=f"Declaring does not serve this run.*{named}"):
        check_setup(cfg, _path())


def test_an_actor_that_scores_atoms_vocabulary_takes_an_atom_rollout(tmp_path) -> None:
    cfg = _config(tmp_path, **{"policy.generation_backend": "atom"})
    check_setup(cfg, _path(DECLARED | {"sampled_logprob_vocab_size"}))


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("algorithm.force_on_policy_ratio", True),
        ("policy.lr_warmup_init", 3e-8),
        ("policy.training.megatron_cfg.freeze_moe_router", True),
    ],
)
def test_a_megatron_native_option_is_keyed_on_the_actors_capability(
    tmp_path, option, value
) -> None:
    """The built-in actor honours these under megatron_native only (OPTIONS);
    another actor class honours each that it declares (ACTOR_NEEDS)."""
    cfg = _config(tmp_path, **{option: value})
    capability = option.rsplit(".", 1)[1]
    with pytest.raises(ValueError, match=f"{option} needs '{capability}'"):
        check_setup(cfg, _path())
    check_setup(cfg, _path(DECLARED | {capability}))
    with pytest.raises(ValueError, match=f"{option} needs RLTrainer.*megatron_native"):
        check_setup(cfg, TrainerPath("rl", rollout="ray_http"))


def test_a_capability_atomrl_does_not_read_is_logged_not_refused(
    tmp_path, caplog
) -> None:
    """An actor may declare what a newer AtomRL reads, or what no AtomRL does."""
    cfg = _config(tmp_path)
    with caplog.at_level(logging.WARNING, logger="atomrl.trainer.option_paths"):
        check_setup(cfg, _path(DECLARED | {"checkpoint"}))
    assert "does not read: ['checkpoint']" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="atomrl.trainer.option_paths"):
        check_setup(cfg, _path(DECLARED))
    assert "does not read" not in caplog.text


def test_every_capability_atomrl_reads_is_known() -> None:
    known = known_capabilities()
    assert set(CAPABILITY_CALLS) <= known
    assert {capability for _, capability in ACTOR_NEEDS.values()} <= known
    assert {"sampled_logprob_vocab_size", "loss:grpo", "loss:dapo", "loss:ppo"} <= known


@pytest.mark.parametrize(
    ("backend", "holds"), [("fsdp2", False), ("megatron_native", True)]
)
def test_the_built_in_actor_holds_the_reference_only_under_megatron_native(
    backend, holds
) -> None:
    """worker_roles.actor_capabilities states the rule the trainer reads."""
    cfg = AtomRLConfig()
    cfg.policy.training_backend = backend
    trainer = RLTrainer(cfg)
    assert trainer._actor_holds_reference is holds
    assert trainer._actor_sends_ipc and trainer._actor_exports_files
    served = actor_capabilities(AtomActorWorker, megatron_native=holds)
    assert ("ref_in_actor" in served) is holds


def test_a_declaring_class_serves_what_it_declares_under_any_backend() -> None:
    cfg = AtomRLConfig()
    cfg.policy.training_backend = "megatron_native"
    trainer = RLTrainer(cfg, actor_cls=_IpcOnly)
    assert not trainer._actor_holds_reference
    assert trainer._actor_sends_ipc
    assert not trainer._actor_exports_files


def test_an_empty_actor_key_is_the_built_in_actor() -> None:
    """The assembler, the trainer and the setup check read the key alike."""
    cfg = AtomRLConfig()
    cfg.assembly.role_impl_keys = {"actor": ""}
    assert actor_key(cfg) == DEFAULT_ACTOR_KEY
    assert RLTrainer(cfg)._actor_cls is AtomActorWorker
    assert RuntimeAssembler(cfg).build_graph()["actor_worker_cls"] is AtomActorWorker
    assert not OPTIONS["assembly.role_impl_keys.actor"].is_set(cfg)


def test_holding_the_reference_is_a_declared_capability(tmp_path) -> None:
    cfg = _config(tmp_path)
    with pytest.raises(ValueError, match="controller.ray.ref_in_actor needs"):
        check_setup(cfg, _path(DECLARED - {"ref_in_actor"}))
    cfg.algorithm.grpo.kl_coeff = 0.0
    check_setup(cfg, _path(DECLARED - {"ref_in_actor"}))


@pytest.mark.parametrize(
    ("backend", "rollout_workers", "senders"),
    [
        ("auto", 0, "['weight_sync:ipc', 'weight_sync:shared_folder']"),
        ("auto", 4, "['weight_sync:shared_folder']"),
        ("rdma", 4, "['weight_sync:rdma']"),
        ("vllm_nccl", 4, "['weight_sync:generic']"),
    ],
)
def test_the_weight_sync_needs_the_actors_sender(
    tmp_path, backend, rollout_workers, senders
) -> None:
    cfg = _config(
        tmp_path, backend, **{"controller.ray.rollout.num_workers": rollout_workers}
    )
    with pytest.raises(ValueError, match=re.escape(f"needs one of {senders}")):
        check_setup(cfg, _path(frozenset({"loss:grpo", "ref_in_actor"})))


def test_auto_syncs_a_rollout_on_workers_of_its_own_through_files(tmp_path) -> None:
    """There it has no replica on the actors' GPUs to send to by CUDA IPC."""
    ipc_only = DECLARED - {"weight_sync:shared_folder"} | {"weight_sync:ipc"}
    with pytest.raises(
        ValueError,
        match=re.escape(
            "'auto' with the rollout on workers of its own needs one of "
            "['weight_sync:shared_folder']"
        ),
    ):
        check_setup(_config(tmp_path, "auto"), _path(ipc_only))
    colocated = _config(tmp_path, "auto", **{"controller.ray.rollout.num_workers": 0})
    check_setup(colocated, _path(ipc_only))


def test_an_atom_rollout_left_unsynced_needs_no_sender(tmp_path) -> None:
    """weight_sync.enabled=false keeps an ATOM rollout on the checkpoint's
    weights, and the driver sends it none; a vLLM rollout is synced either way."""
    no_sender = frozenset({"loss:grpo", "ref_in_actor", "sampled_logprob_vocab_size"})
    unsynced = {"weight_sync.enabled": False}
    atom = {
        "policy.generation_backend": "atom",
        # Sleep that discards the weights would leave it none.
        "policy.generation.vllm_cfg.sleep_level": 1,
    }
    check_setup(_config(tmp_path, **unsynced, **atom), _path(no_sender))
    with pytest.raises(ValueError, match="needs one of"):
        check_setup(_config(tmp_path, **unsynced), _path(no_sender))


def test_the_fifo_rollout_takes_the_weights_without_a_sender(tmp_path) -> None:
    """It takes them through get_state_dict, which every actor has."""
    cfg = _config(
        tmp_path,
        **{
            "policy.generation_backend": "atom",
            "controller.ray.rollout.num_workers": 0,
        },
    )
    check_setup(cfg, _path(frozenset({"loss:grpo", "ref_in_actor"}), rollout="fifo"))


def test_another_actor_runs_only_on_rl_trainers_ray_path(tmp_path) -> None:
    cfg = _config(tmp_path)
    with pytest.raises(ValueError, match="assembly.role_impl_keys.actor needs"):
        check_setup(cfg, TrainerPath("rl", rollout="hf", actor_capabilities=DECLARED))


@pytest.mark.parametrize("backend", ["megatron_native", "megatron", "fsdp"])
def test_the_built_in_actors_training_backend_is_refused(tmp_path, backend) -> None:
    """policy.training_backend picks the built-in actor's engine, which the
    driver does not read for another actor class; set, it is refused rather
    than ignored."""
    cfg = _config(tmp_path, **{"policy.training_backend": backend})
    with pytest.raises(ValueError, match=f"policy.training_backend='{backend}' picks"):
        check_setup(cfg, _path())


class _Declaring:
    capabilities = DECLARED


class _ActorGroup:
    def __init__(self, infos: list[dict]) -> None:
        self.infos = infos
        self.calls: list[str] = []

    def execute_all_sync(self, method: str) -> list[dict]:
        self.calls.append(method)
        return self.infos


def _first_step_syncs(cfg, actor_cls, start_step, use_ray_rollout) -> list[str]:
    trainer = RLTrainer(cfg, actor_cls=actor_cls)
    calls: list[str] = []
    trainer._ensure_resumed_rollout_refit = lambda: calls.append("refit")
    trainer._sync_rollout_weights = lambda: calls.append("fifo sync")
    trainer._sync_before_first_step(start_step, use_ray_rollout)
    return calls


@pytest.mark.parametrize(
    ("actor_cls", "start_step", "use_ray_rollout", "sent"),
    [
        (_Declaring, 0, True, ["refit"]),
        (_Declaring, 0, False, ["fifo sync"]),
        (None, 0, True, []),
        (None, 0, False, []),
        (None, 3, True, ["refit"]),
        (None, 3, False, ["fifo sync"]),
        (_Declaring, 3, False, ["fifo sync"]),
    ],
)
def test_another_actor_sends_its_weights_before_the_first_rollout(
    actor_cls, start_step, use_ray_rollout, sent
) -> None:
    """It holds its own conversion of the checkpoint the rollout loaded, which
    the built-in actor shares; a resume reloads the restored weights into
    either rollout, for any actor."""
    assert (
        _first_step_syncs(AtomRLConfig(), actor_cls, start_step, use_ray_rollout)
        == sent
    )


@pytest.mark.parametrize(
    ("actor_cls", "start_step", "use_ray_rollout"),
    [(_Declaring, 0, True), (_Declaring, 0, False), (None, 3, True), (None, 3, False)],
)
def test_an_atom_rollout_left_unsynced_keeps_its_weights_at_the_first_rollout(
    actor_cls, start_step, use_ray_rollout
) -> None:
    cfg = AtomRLConfig()
    cfg.policy.generation_backend = "atom"
    cfg.weight_sync.enabled = False
    assert _first_step_syncs(cfg, actor_cls, start_step, use_ray_rollout) == []


class _IpcOnly:
    capabilities = frozenset({"loss:grpo", "weight_sync:ipc"})


def test_endpoints_that_do_not_match_the_actors_need_its_file_export(tmp_path) -> None:
    """Under weight_sync.backend=auto, a colocated rollout whose endpoints do
    not match the actors takes the weights through files; an actor that does not
    export them is refused there, before the export fails part-way."""
    trainer = RLTrainer(_config(tmp_path, backend="auto"), actor_cls=_IpcOnly)
    trainer._rollout_wg = None
    trainer._ray_rollout_mgr = SimpleNamespace(num_replicas=2, tensor_parallel_size=2)
    trainer._actor_wg = SimpleNamespace(num_workers=4)
    trainer._ray_vllm_engine = SimpleNamespace(enable_sleep=False, is_sleeping=False)
    trainer._ipc_endpoints_match_actors = lambda mgr: False
    trainer._sync_weights_safetensors = lambda mgr: pytest.fail("exported files")
    with pytest.raises(
        RuntimeError, match="does not declare 'weight_sync:shared_folder'"
    ):
        trainer._sync_weights_ipc()


def test_each_worker_group_takes_its_roles_placement(tmp_path, monkeypatch) -> None:
    """The actor, reference and rollout groups each get their own role's
    gpus_per_worker, resources and runtime_env, which is what lets one worker
    hold a node's trainer GPUs."""
    import transformers
    from atomrl.trainer import rl_trainer

    groups: dict[str, dict] = {}

    class Group:
        def __init__(self, **kwargs) -> None:
            groups[kwargs.get("role", "rollout")] = kwargs

        def start(self) -> None:
            pass

        def call_all(self, *args, **kwargs) -> list:
            return []

        def setup_dispatch_collect_info(self) -> None:
            pass

    class Cluster:
        def __init__(self, cfg) -> None:
            pass

        def init(self) -> None:
            pass

        def create_pool(self, name, **kwargs) -> str:
            return name

    monkeypatch.setattr(rl_trainer, "RayCluster", Cluster)
    monkeypatch.setattr(rl_trainer, "RayWorkerGroup", Group)
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: object()
    )
    monkeypatch.setenv("ATOMRL_SKIP_ROLLOUT_INIT", "1")
    cfg = _config(
        tmp_path,
        **{
            "controller.ray.ref_in_actor": False,
            "controller.ray.ref.gpus_per_worker": 1.0,
            "controller.ray.ref.resources": {"ref_node": 1},
            "controller.ray.rollout.gpus_per_worker": 1.0,
            "controller.ray.rollout.runtime_env": {"env_vars": {"ROLE": "rollout"}},
        },
    )
    trainer = RLTrainer(cfg, actor_cls=_Declaring)
    trainer._configure_tokenizer = lambda tokenizer: None
    trainer._rendezvous_ray_group = lambda group: None
    trainer._set_actor_mesh = lambda role: None
    trainer._try_resume_ray_checkpoint = lambda: None
    trainer._weight_sync_launch_hook = lambda: None
    trainer._setup_ray_controller()

    placement = {
        role: (group["gpus_per_worker"], group["resources"], group["runtime_env"])
        for role, group in groups.items()
    }
    assert placement == {
        "actor": (
            4.0,
            {"jax_trainer": 4},
            {"env_vars": {"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.9"}},
        ),
        "ref": (1.0, {"ref_node": 1}, {}),
        "rollout": (1.0, {}, {"env_vars": {"ROLE": "rollout"}}),
    }


def test_the_ray_loop_sends_the_weights_before_its_first_rollout() -> None:
    loop = inspect.getsource(RLTrainer._train_with_ray_controller)
    assert loop.index("self._sync_before_first_step(") < loop.index(
        "self._collect_rollout_batch("
    )


def test_megatron_native_is_the_built_in_actors_alone() -> None:
    """ref_in_actor, force_on_policy_ratio and the other megatron_native options
    go by the capabilities another actor class declares, not by
    policy.training_backend."""
    cfg = AtomRLConfig()
    cfg.policy.training_backend = "megatron_native"
    assert RLTrainer(cfg)._megatron_native
    assert not RLTrainer(cfg, actor_cls=_Declaring)._megatron_native


@pytest.mark.parametrize(
    ("dp_ranks", "dp_size", "mesh"),
    [([0], 1, None), ([0, 1, 2, 3], 4, None), ([0, 0, 1, 1], 2, [0, 0, 1, 1])],
)
def test_another_actor_reports_its_own_mesh(dp_ranks, dp_size, mesh) -> None:
    trainer = RLTrainer(AtomRLConfig(), actor_cls=_Declaring)
    trainer._actor_wg = _ActorGroup(
        [{"dp_rank": rank, "dp_size": dp_size} for rank in dp_ranks]
    )
    role = SimpleNamespace(mesh_mapping=None)
    trainer._set_actor_mesh(role)
    assert trainer._actor_wg.calls == ["get_mp_info"]
    assert trainer._actor_mp == len(dp_ranks) // dp_size
    assert role.mesh_mapping == mesh


@pytest.mark.parametrize("dp_sizes", [[2, 2, 2], [1, 2], [0]])
def test_dp_sizes_that_do_not_tile_the_workers_are_refused(dp_sizes) -> None:
    trainer = RLTrainer(AtomRLConfig(), actor_cls=_Declaring)
    trainer._actor_wg = _ActorGroup(
        [{"dp_rank": 0, "dp_size": size} for size in dp_sizes]
    )
    with pytest.raises(ValueError, match="report DP sizes"):
        trainer._set_actor_mesh(SimpleNamespace(mesh_mapping=None))


def test_the_built_in_fsdp2_actor_is_not_asked_for_a_mesh() -> None:
    trainer = RLTrainer(AtomRLConfig())
    trainer._actor_wg = _ActorGroup([])
    trainer._set_actor_mesh(SimpleNamespace(mesh_mapping=None))
    assert (trainer._actor_wg.calls, trainer._actor_mp) == ([], 1)


@pytest.mark.parametrize("backend", ["megatron_native", "megatron"])
def test_the_built_in_megatron_actor_takes_its_mesh_from_its_workers(backend) -> None:
    """With tensor parallelism, both members of a DP shard get its rows, by the
    DP ranks its workers report, and the loss is normalized by the DP size."""
    cfg = AtomRLConfig()
    cfg.policy.training_backend = backend
    cfg.policy.training.megatron_cfg.tensor_model_parallel_size = 2
    trainer = RLTrainer(cfg)
    trainer._actor_wg = _ActorGroup(
        [{"dp_rank": rank, "dp_size": 2} for rank in (0, 1, 0, 1)]
    )
    role = SimpleNamespace(mesh_mapping=None)
    trainer._set_actor_mesh(role)
    assert trainer._actor_wg.calls == ["get_mp_info"]
    assert (trainer._actor_mp, trainer._actor_dp_size) == (2, 2)
    assert role.mesh_mapping == [0, 1, 0, 1]


@pytest.mark.parametrize(
    ("edits", "named"),
    [
        ({"policy.generation_backend": "atom"}, "a rollout engine it receives on"),
        ({"controller.ray.rollout.num_workers": 0}, "the colocated placement"),
        ({"controller.ray.fully_async.partial_rollout": True}, "a paused engine"),
        (
            {"policy.generation.vllm_cfg.quantization": "fp8_per_block"},
            "an FP8 rollout",
        ),
    ],
)
def test_a_generic_backend_refuses_what_it_does_not_support(
    tmp_path, edits, named
) -> None:
    cfg = _config(tmp_path, "vllm_nccl", **edits)
    with pytest.raises(ValueError, match=f"'vllm_nccl' cannot serve this run.*{named}"):
        check_setup(cfg, _path(DECLARED | {"sampled_logprob_vocab_size"}))


def test_a_generic_backend_needs_an_actor_with_its_sender(tmp_path) -> None:
    cfg = _config(tmp_path, "vllm_nccl")
    cfg.assembly.role_impl_keys = {}
    with pytest.raises(ValueError, match="the built-in torch actor is not"):
        check_setup(cfg, TrainerPath("rl", rollout="ray_http"))


def test_a_generic_backend_runs_only_in_rl_trainers_ray_rollout(tmp_path) -> None:
    cfg = _config(tmp_path, "vllm_nccl")
    cfg.assembly.role_impl_keys = {}
    with pytest.raises(ValueError, match="transport=ray_http"):
        check_setup(cfg, TrainerPath("async"))


def test_an_unknown_backend_is_refused_by_name(tmp_path) -> None:
    with pytest.raises(KeyError, match="Unknown weight_sync 'carrier_pigeon'"):
        check_setup(_config(tmp_path, "carrier_pigeon"), _path())
