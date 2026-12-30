# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""An actor class from another package declares what it serves; setup refuses,
before a model loads, any option it does not declare, and the driver reads
none of the built-in actor's settings for it."""

from __future__ import annotations

import inspect
import re
from types import SimpleNamespace

import pytest
from atomrl.core.config import AtomRLConfig
from atomrl.trainer.option_paths import TrainerPath, check_setup
from atomrl.trainer.rl_trainer import RLTrainer

JAX_LIKE = frozenset(
    {
        "loss:grpo",
        "loss:dapo",
        "ref_in_actor",
        "weight_sync:shared_folder",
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


def _path(capabilities=JAX_LIKE, rollout="ray_http") -> TrainerPath:
    return TrainerPath(
        "rl", rollout=rollout, actor_capabilities=capabilities, actor="JaxLike"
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


@pytest.mark.parametrize("backend", ["shared_folder", "auto"])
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
    with pytest.raises(ValueError, match=f"JaxLike does not serve this run.*{named}"):
        check_setup(cfg, _path())


def test_an_actor_that_scores_atoms_vocabulary_takes_an_atom_rollout(tmp_path) -> None:
    cfg = _config(tmp_path, **{"policy.generation_backend": "atom"})
    check_setup(cfg, _path(JAX_LIKE | {"sampled_logprob_vocab_size"}))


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
    """The built-in actor honours these under megatron_native only; another
    actor class honours each that it declares."""
    cfg = _config(tmp_path, **{option: value})
    with pytest.raises(ValueError, match=f"{option} needs .* or an actor class"):
        check_setup(cfg, _path())
    capability = option.rsplit(".", 1)[1]
    check_setup(cfg, _path(JAX_LIKE | {capability}))


def test_holding_the_reference_is_a_declared_capability(tmp_path) -> None:
    cfg = _config(tmp_path)
    with pytest.raises(ValueError, match="controller.ray.ref_in_actor needs"):
        check_setup(cfg, _path(JAX_LIKE - {"ref_in_actor"}))
    cfg.algorithm.grpo.kl_coeff = 0.0
    check_setup(cfg, _path(JAX_LIKE - {"ref_in_actor"}))


@pytest.mark.parametrize(
    ("backend", "rollout_workers", "senders"),
    [
        ("auto", 0, "['weight_sync:ipc', 'weight_sync:shared_folder']"),
        ("auto", 4, "['weight_sync:shared_folder']"),
        ("rdma", 4, "['weight_sync:rdma']"),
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
    ipc_only = JAX_LIKE - {"weight_sync:shared_folder"} | {"weight_sync:ipc"}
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
        check_setup(cfg, TrainerPath("rl", rollout="hf", actor_capabilities=JAX_LIKE))


@pytest.mark.parametrize("backend", ["megatron_native", "megatron", "fsdp"])
def test_the_built_in_actors_training_backend_is_refused(tmp_path, backend) -> None:
    """policy.training_backend picks the built-in actor's engine, which the
    driver does not read for another actor class; set, it is refused rather
    than ignored."""
    cfg = _config(tmp_path, **{"policy.training_backend": backend})
    with pytest.raises(ValueError, match=f"policy.training_backend='{backend}' picks"):
        check_setup(cfg, _path())


class _Declaring:
    capabilities = JAX_LIKE


class _ActorGroup:
    def __init__(self, infos: list[dict]) -> None:
        self.infos = infos
        self.calls: list[str] = []

    def execute_all_sync(self, method: str) -> list[dict]:
        self.calls.append(method)
        return self.infos


@pytest.mark.parametrize(
    ("actor_cls", "start_step", "use_ray_rollout", "sent"),
    [
        (_Declaring, 0, True, ["refit"]),
        (_Declaring, 0, False, ["fifo sync"]),
        (None, 0, True, []),
        (None, 0, False, []),
        (None, 3, True, ["refit"]),
    ],
)
def test_another_actor_sends_its_weights_before_the_first_rollout(
    actor_cls, start_step, use_ray_rollout, sent
) -> None:
    """It holds its own conversion of the checkpoint the rollout loaded, which
    the built-in actor shares; a resume reloads the restored weights for any
    actor."""
    trainer = RLTrainer(AtomRLConfig(), actor_cls=actor_cls)
    calls: list[str] = []
    trainer._ensure_resumed_rollout_refit = lambda: calls.append("refit")
    trainer._sync_rollout_weights = lambda: calls.append("fifo sync")
    trainer._sync_before_first_step(start_step, use_ray_rollout)
    assert calls == sent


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
