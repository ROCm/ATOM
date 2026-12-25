# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import json
import sys
from collections import UserDict
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

try:
    import resource  # noqa: F401
except ModuleNotFoundError:
    sys.modules["resource"] = SimpleNamespace(
        RUSAGE_SELF=0,
        getrusage=lambda _: SimpleNamespace(ru_maxrss=0),
    )

from atomrl.core.protocol import DataProto
from atomrl.workers.actor_worker import AtomActorWorker


def _mock_checkpoint_control_group(monkeypatch) -> object:
    control_group = object()
    monkeypatch.setattr(
        torch.distributed,
        "new_group",
        lambda *, ranks, backend: control_group,
    )
    monkeypatch.setattr(
        torch.distributed,
        "destroy_process_group",
        lambda group: None,
    )
    return control_group


@pytest.mark.parametrize("worker_type", [AtomActorWorker])
def test_rank_local_checkpoint_format_bypasses_dist_checkpoint(
    worker_type,
    monkeypatch,
    tmp_path,
) -> None:
    module = torch.nn.Linear(2, 2)
    dist_save_calls = []
    engine = SimpleNamespace(
        module=module,
        optimizer=None,
        lr_scheduler=None,
        save_dist_checkpoint=lambda *args, **kwargs: dist_save_calls.append(
            (args, kwargs)
        ),
    )
    worker = object.__new__(worker_type)
    worker._engine = engine
    worker.rank = 0
    worker.world_size = 1
    monkeypatch.setenv("ATOMRL_CHECKPOINT_FORMAT", "rank_local")
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    assert worker.save_checkpoint(str(tmp_path), global_step=3)

    assert dist_save_calls == []
    assert (tmp_path / "model_world_size_1_rank_0.pt").is_file()
    extra = torch.load(
        tmp_path / "extra_state_world_size_1_rank_0.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert extra["global_step"] == 3


@pytest.mark.parametrize("worker_type", [AtomActorWorker])
def test_rank_local_checkpoint_format_bypasses_dist_checkpoint_load(
    worker_type,
    monkeypatch,
    tmp_path,
) -> None:
    module = torch.nn.Linear(2, 2)
    expected_weight = module.weight.detach().clone()
    torch.save(module.state_dict(), tmp_path / "model_world_size_1_rank_0.pt")
    torch.save(
        {"global_step": 3, "lr_scheduler": None, "rng": {}},
        tmp_path / "extra_state_world_size_1_rank_0.pt",
    )
    dist_load_calls = []
    engine = SimpleNamespace(
        module=module,
        optimizer=None,
        lr_scheduler=None,
        load_dist_checkpoint=lambda *args, **kwargs: dist_load_calls.append(
            (args, kwargs)
        ),
    )
    worker = object.__new__(worker_type)
    worker._engine = engine
    worker.rank = 0
    worker.world_size = 1
    module.weight.data.zero_()
    monkeypatch.setenv("ATOMRL_CHECKPOINT_FORMAT", "rank_local")
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    assert worker.load_checkpoint(str(tmp_path)) == 3

    assert dist_load_calls == []
    assert torch.equal(module.weight, expected_weight)


@pytest.mark.parametrize("worker_type", [AtomActorWorker])
def test_rank_local_checkpoint_serializes_ranks_with_barriers(
    worker_type,
    monkeypatch,
    tmp_path,
) -> None:
    worker = object.__new__(worker_type)
    worker._engine = SimpleNamespace(
        module=torch.nn.Linear(2, 2),
        optimizer=None,
        lr_scheduler=None,
    )
    worker.rank = 1
    worker.world_size = 2
    barriers = []
    monkeypatch.setenv("ATOMRL_CHECKPOINT_FORMAT", "rank_local")
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        lambda output, _, *, group=None: output.__setitem__(
            slice(None),
            ["node-a", "node-a"],
        ),
    )
    monkeypatch.setattr(torch.distributed, "barrier", lambda: barriers.append(1))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    assert worker.save_checkpoint(str(tmp_path), global_step=3)

    assert len(barriers) == 2
    assert (tmp_path / "model_world_size_2_rank_1.pt").is_file()


@pytest.mark.parametrize("worker_type", [AtomActorWorker])
def test_rank_local_checkpoint_saves_one_rank_per_node_in_parallel(
    worker_type,
    monkeypatch,
    tmp_path,
) -> None:
    worker = object.__new__(worker_type)
    worker._engine = SimpleNamespace(
        module=torch.nn.Linear(2, 2),
        optimizer=None,
        lr_scheduler=None,
    )
    worker.rank = 1
    worker.world_size = 4
    barriers = []
    monkeypatch.setenv("ATOMRL_CHECKPOINT_FORMAT", "rank_local")
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        lambda output, _, *, group=None: output.__setitem__(
            slice(None),
            ["node-a", "node-a", "node-b", "node-b"],
        ),
    )
    monkeypatch.setattr(torch.distributed, "barrier", lambda: barriers.append(1))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    assert worker.save_checkpoint(str(tmp_path), global_step=3)

    assert len(barriers) == 2
    assert (tmp_path / "model_world_size_4_rank_1.pt").is_file()


@pytest.mark.parametrize("worker_type", [AtomActorWorker])
def test_rank_local_checkpoint_load_preserves_restored_master_params(
    worker_type,
    monkeypatch,
    tmp_path,
) -> None:
    class OptimizerStub:
        def __init__(self):
            self.reload_calls = 0

        def state_dict(self):
            return {"step": 1}

        def load_state_dict(self, state):
            assert state == {"step": 1}

        def load_parameter_state(self, path):
            assert path.endswith("optim_parameter_state_world_size_1_rank_0.pt")

        def reload_model_params(self):
            self.reload_calls += 1

    module = torch.nn.Linear(2, 2)
    optimizer = OptimizerStub()
    torch.save(module.state_dict(), tmp_path / "model_world_size_1_rank_0.pt")
    torch.save(optimizer.state_dict(), tmp_path / "optim_world_size_1_rank_0.pt")
    (tmp_path / "optim_parameter_state_world_size_1_rank_0.pt").touch()
    torch.save(
        {"global_step": 3, "lr_scheduler": None, "rng": {}},
        tmp_path / "extra_state_world_size_1_rank_0.pt",
    )
    worker = object.__new__(worker_type)
    worker._engine = SimpleNamespace(
        module=module,
        optimizer=optimizer,
        lr_scheduler=None,
    )
    worker.rank = 0
    worker.world_size = 1
    monkeypatch.setenv("ATOMRL_CHECKPOINT_FORMAT", "rank_local")
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    assert worker.load_checkpoint(str(tmp_path)) == 3

    assert optimizer.reload_calls == 0


@pytest.mark.parametrize("worker_type", [AtomActorWorker])
def test_rank_local_checkpoint_patches_hybrid_optimizer_before_load(
    worker_type,
    monkeypatch,
    tmp_path,
) -> None:
    calls = []

    class OptimizerStub:
        def load_state_dict(self, state):
            assert state == {"step": 1}
            calls.append("load_optimizer")

        def load_parameter_state(self, path):
            assert path.endswith("optim_parameter_state_world_size_1_rank_0.pt")

    module = torch.nn.Linear(2, 2)
    optimizer = OptimizerStub()
    torch.save(module.state_dict(), tmp_path / "model_world_size_1_rank_0.pt")
    torch.save({"step": 1}, tmp_path / "optim_world_size_1_rank_0.pt")
    (tmp_path / "optim_parameter_state_world_size_1_rank_0.pt").touch()
    torch.save(
        {"global_step": 3, "lr_scheduler": None, "rng": {}},
        tmp_path / "extra_state_world_size_1_rank_0.pt",
    )
    worker = object.__new__(worker_type)
    worker._engine = SimpleNamespace(
        module=module,
        optimizer=optimizer,
        lr_scheduler=None,
        _patch_hybrid_optimizer_checkpoint_load=lambda: calls.append(
            "patch_hybrid_optimizer"
        ),
    )
    worker.rank = 0
    worker.world_size = 1
    monkeypatch.setenv("ATOMRL_CHECKPOINT_FORMAT", "rank_local")
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    assert worker.load_checkpoint(str(tmp_path)) == 3
    assert calls == ["patch_hybrid_optimizer", "load_optimizer"]


@pytest.mark.parametrize("worker_type", [AtomActorWorker])
def test_rank_local_checkpoint_propagates_peer_load_failure(
    worker_type,
    monkeypatch,
    tmp_path,
) -> None:
    module = torch.nn.Linear(2, 2)
    torch.save(module.state_dict(), tmp_path / "model_world_size_2_rank_1.pt")
    torch.save(
        {"global_step": 3, "lr_scheduler": None, "rng": {}},
        tmp_path / "extra_state_world_size_2_rank_1.pt",
    )
    worker = object.__new__(worker_type)
    worker._engine = SimpleNamespace(
        module=module,
        optimizer=None,
        lr_scheduler=None,
    )
    worker.rank = 1
    worker.world_size = 2
    barriers = []

    def fake_all_gather_object(output, value, *, group=None):
        if isinstance(value, str):
            output[:] = ["node-a", "node-a"]
        else:
            output[:] = [
                {"rank": 0, "type": "KeyError", "message": "missing master param"},
                None,
            ]

    monkeypatch.setenv("ATOMRL_CHECKPOINT_FORMAT", "rank_local")
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    _mock_checkpoint_control_group(monkeypatch)
    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        fake_all_gather_object,
    )
    monkeypatch.setattr(torch.distributed, "barrier", lambda: barriers.append(1))

    with pytest.raises(
        RuntimeError,
        match="checkpoint phase failed.*rank 0.*KeyError.*missing master param",
    ):
        worker.load_checkpoint(str(tmp_path))

    assert barriers == []


@pytest.mark.parametrize("worker_type", [AtomActorWorker])
def test_rank_local_checkpoint_load_serializes_ranks(
    worker_type,
    monkeypatch,
    tmp_path,
) -> None:
    module = torch.nn.Linear(2, 2)
    torch.save(module.state_dict(), tmp_path / "model_world_size_2_rank_1.pt")
    torch.save(
        {"global_step": 3, "lr_scheduler": None, "rng": {}},
        tmp_path / "extra_state_world_size_2_rank_1.pt",
    )
    worker = object.__new__(worker_type)
    worker._engine = SimpleNamespace(
        module=module,
        optimizer=None,
        lr_scheduler=None,
    )
    worker.rank = 1
    worker.world_size = 2
    barriers = []
    phase_syncs = []

    def fake_all_gather_object(output, value, *, group=None):
        if isinstance(value, str):
            output[:] = ["node-a", "node-a"]
        else:
            phase_syncs.append(value)
            output[:] = [None, None]

    monkeypatch.setenv("ATOMRL_CHECKPOINT_FORMAT", "rank_local")
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    _mock_checkpoint_control_group(monkeypatch)
    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        fake_all_gather_object,
    )
    monkeypatch.setattr(torch.distributed, "barrier", lambda: barriers.append(1))

    assert worker.load_checkpoint(str(tmp_path)) == 3

    assert phase_syncs == [None, None]
    assert barriers == []


def test_dsv4_indexer_launch_tuning_reaches_engine_config() -> None:
    worker = object.__new__(AtomActorWorker)
    worker.config = {}
    training_cfg = {
        "megatron_cfg": {
            "v4_indexer_block_n": 64,
            "v4_indexer_num_stages": 1,
        }
    }

    engine_config = worker._build_engine_config("megatron_lumen_dsv4", training_cfg, {})

    assert engine_config["v4_indexer_block_n"] == 64
    assert engine_config["v4_indexer_num_stages"] == 1


@pytest.mark.parametrize("worker_type", [AtomActorWorker])
def test_precision_aware_optimizer_reaches_dsv4_engine_config(worker_type) -> None:
    worker = object.__new__(worker_type)
    worker.config = {}

    engine_config = worker._build_engine_config(
        "megatron_lumen_dsv4",
        {"megatron_cfg": {"use_precision_aware_optimizer": True}},
        {},
    )

    assert engine_config["use_precision_aware_optimizer"] is True


@pytest.mark.parametrize("worker_type", [AtomActorWorker])
def test_streamed_optimizer_settings_reach_dsv4_engine_config(worker_type) -> None:
    worker = object.__new__(worker_type)
    worker.config = {}

    engine_config = worker._build_engine_config(
        "megatron_lumen_dsv4",
        {
            "megatron_cfg": {
                "streamed_optimizer_mode": "adam",
                "streamed_optimizer_chunk_size_mib": 64,
                "streamed_optimizer_moment_dtype": "bf16",
            }
        },
        {},
    )

    assert engine_config["streamed_optimizer_mode"] == "adam"
    assert engine_config["streamed_optimizer_chunk_size_mib"] == 64
    assert engine_config["streamed_optimizer_moment_dtype"] == "bf16"


@pytest.mark.parametrize("worker_type", [AtomActorWorker])
@pytest.mark.parametrize(
    ("megatron_cfg", "expected_mode", "expected_chunk_size_mib"),
    [
        ({}, "off", 256),
        (
            {
                "streamed_optimizer_mode": "ADAM",
                "streamed_optimizer_chunk_size_mib": "64",
            },
            "adam",
            64,
        ),
    ],
)
def test_streamed_optimizer_settings_are_normalized_with_defaults(
    worker_type,
    megatron_cfg,
    expected_mode,
    expected_chunk_size_mib,
) -> None:
    worker = object.__new__(worker_type)
    worker.config = {}

    engine_config = worker._build_engine_config(
        "megatron_lumen_dsv4",
        {"megatron_cfg": megatron_cfg},
        {},
    )

    assert engine_config["streamed_optimizer_mode"] == expected_mode
    assert engine_config["streamed_optimizer_chunk_size_mib"] == expected_chunk_size_mib


@pytest.mark.parametrize("worker_type", [AtomActorWorker])
@pytest.mark.parametrize(
    "config_factory",
    [
        pytest.param(OmegaConf.create, id="dict-config"),
        pytest.param(UserDict, id="user-dict"),
    ],
)
def test_mapping_megatron_config_reaches_dsv4_engine_config(
    worker_type,
    config_factory,
) -> None:
    worker = object.__new__(worker_type)
    worker.config = {}
    megatron_cfg = config_factory(
        {
            "streamed_optimizer_mode": "ADAM",
            "streamed_optimizer_chunk_size_mib": "64",
            "tensor_model_parallel_size": 8,
        }
    )

    engine_config = worker._build_engine_config(
        "megatron_lumen_dsv4",
        {"megatron_cfg": megatron_cfg},
        {},
    )

    assert engine_config["streamed_optimizer_mode"] == "adam"
    assert engine_config["streamed_optimizer_chunk_size_mib"] == 64
    assert engine_config["tensor_model_parallel_size"] == 8


@pytest.mark.parametrize("worker_type", [AtomActorWorker])
@pytest.mark.parametrize(
    "config_factory",
    [
        pytest.param(dict, id="dict"),
        pytest.param(OmegaConf.create, id="dict-config"),
    ],
)
@pytest.mark.parametrize("invalid_chunk_size_mib", [True, 1.5])
def test_streamed_optimizer_rejects_lossy_chunk_size_coercion(
    worker_type,
    config_factory,
    invalid_chunk_size_mib,
) -> None:
    worker = object.__new__(worker_type)
    worker.config = {}
    megatron_cfg = config_factory(
        {"streamed_optimizer_chunk_size_mib": invalid_chunk_size_mib}
    )

    with pytest.raises(
        (TypeError, ValueError),
        match="streamed_optimizer_chunk_size_mib",
    ):
        worker._build_engine_config(
            "megatron_lumen_dsv4",
            {"megatron_cfg": megatron_cfg},
            {},
        )


@pytest.mark.parametrize("worker_type", [AtomActorWorker])
@pytest.mark.parametrize(
    "config_factory",
    [
        pytest.param(dict, id="dict"),
        pytest.param(OmegaConf.create, id="dict-config"),
    ],
)
@pytest.mark.parametrize("chunk_size_mib", ["64", 64])
def test_streamed_optimizer_normalizes_integer_chunk_size(
    worker_type,
    config_factory,
    chunk_size_mib,
) -> None:
    worker = object.__new__(worker_type)
    worker.config = {}
    megatron_cfg = config_factory({"streamed_optimizer_chunk_size_mib": chunk_size_mib})

    engine_config = worker._build_engine_config(
        "megatron_lumen_dsv4",
        {"megatron_cfg": megatron_cfg},
        {},
    )

    assert engine_config["streamed_optimizer_chunk_size_mib"] == 64
    assert isinstance(engine_config["streamed_optimizer_chunk_size_mib"], int)


@pytest.mark.parametrize("worker_type", [AtomActorWorker])
def test_actor_grpo_loss_uses_miles_asymmetric_sequence_mean(worker_type) -> None:
    worker = object.__new__(worker_type)
    worker._engine = None
    worker._pol_meta = {
        "algorithm": "grpo",
        "algo_config": {
            "loss_agg_mode": "seq-mean-token-mean",
            "clip_ratio_high": 0.28,
            "grpo": {"clip_ratio": 0.2},
        },
        "global_batch_size": 4,
        "dp_size": 2,
    }
    ratios = torch.tensor([[2.0, 1.0], [0.5, 0.5]])
    log_probs = ratios.log().requires_grad_(True)
    data = {
        "old_log_probs": torch.zeros_like(log_probs),
        "advantages": torch.tensor([1.0, -1.0]),
        "response_mask": torch.tensor([[1, 0], [1, 1]]),
    }

    loss, metrics = worker._policy_loss_fn({"log_probs": log_probs}, data)

    torch.testing.assert_close(loss, torch.tensor((-1.28 + 0.8) / 2))
    assert metrics["loss"] == pytest.approx(float(loss.detach()))


@pytest.mark.parametrize("worker_type", [AtomActorWorker])
def test_actor_grpo_loss_applies_rollout_importance_weights(worker_type) -> None:
    worker = object.__new__(worker_type)
    worker._engine = None
    worker._pol_meta = {
        "algorithm": "grpo",
        "algo_config": {
            "loss_agg_mode": "seq-mean-token-mean",
            "clip_ratio_high": 0.28,
            "grpo": {"clip_ratio": 0.2},
        },
        "global_batch_size": 2,
        "dp_size": 1,
    }
    log_probs = torch.tensor([[2.0, 1.0], [0.5, 0.5]]).log().requires_grad_(True)
    data = {
        "old_log_probs": torch.zeros_like(log_probs),
        "advantages": torch.tensor([1.0, -1.0]),
        "response_mask": torch.tensor([[1, 0], [1, 1]]),
        "rollout_is_weights": torch.tensor([[0.5, 0.0], [2.0, 2.0]]),
    }

    loss, metrics = worker._policy_loss_fn({"log_probs": log_probs}, data)

    torch.testing.assert_close(loss, torch.tensor((-1.28 * 0.5 + 0.8 * 2.0) / 2))
    assert metrics["loss"] == pytest.approx(float(loss.detach()))


@pytest.mark.parametrize("worker_type", [AtomActorWorker])
def test_actor_grpo_reports_sum_of_global_microbatch_contributions(
    worker_type,
) -> None:
    class FakeEngine:
        @staticmethod
        def train_mode():
            return nullcontext()

        @staticmethod
        def train_batch(data, loss_fn):
            return {
                "loss": [0.2, 0.3],
                "metrics": {"loss": [0.2, 0.3]},
            }

        @staticmethod
        def lr_scheduler_step():
            return 1.0e-6

    worker = object.__new__(worker_type)
    worker._engine = FakeEngine()
    worker._logged_norm = True
    worker.config = {}
    batch = DataProto(
        tensors={"input_ids": torch.ones(2, 2, dtype=torch.long)},
        meta={"algorithm": "grpo"},
    )

    metrics = worker.update_policy(batch)

    assert metrics["loss"] == pytest.approx(0.5)


def test_megatron_native_memory_and_fusion_options_reach_engine_config() -> None:
    # The engine config is built from a list of keys; a key missing there is
    # dropped without a word, as these were the first time they were set.
    worker = object.__new__(AtomActorWorker)
    worker.config = {}
    options = {
        "reference_weights_on_cpu": True,
        "release_grads_between_updates": True,
        "apply_rope_fusion": True,
        "bias_activation_fusion": True,
        "ddp_bucket_size": 40_000_000,
        "overlap_grad_reduce": True,
    }

    engine_config = worker._build_engine_config(
        "megatron_native", {"megatron_cfg": options}, {}
    )

    assert {k: engine_config[k] for k in options} == options


@pytest.mark.parametrize("backend", ["megatron", "megatron_lumen_dsv4"])
def test_actor_keeps_grad_overlap_off_without_last_backward_sync(backend) -> None:
    worker = object.__new__(AtomActorWorker)
    worker.config = {}
    config = worker._build_engine_config(
        backend, {"megatron_cfg": {"overlap_grad_reduce": True}}, {}
    )
    assert not config.get("overlap_grad_reduce", False)
    assert config["grad_reduce_in_fp32"] is False


@pytest.mark.parametrize("backend", ["megatron_native", "megatron-native"])
def test_actor_preserves_native_fp32_reduction_unless_overridden(backend) -> None:
    worker = object.__new__(AtomActorWorker)
    worker.config = {}
    default = worker._build_engine_config(backend, {}, {})
    explicit = worker._build_engine_config(
        backend, {"megatron_cfg": {"grad_reduce_in_fp32": False}}, {}
    )
    assert default["grad_reduce_in_fp32"] is True
    assert explicit["grad_reduce_in_fp32"] is False


def test_megatron_native_nonfinite_guards_reach_engine_config() -> None:
    worker = object.__new__(AtomActorWorker)
    worker.config = {}
    options = {"skip_nonfinite_grad": True, "mask_nonfinite_rollout_logprobs": True}

    engine_config = worker._build_engine_config(
        "megatron_native", {"megatron_cfg": options}, {}
    )
    default = worker._build_engine_config("megatron_native", {"megatron_cfg": {}}, {})

    assert {k: engine_config[k] for k in options} == options
    assert not any(default[k] for k in options)


@pytest.mark.parametrize("backend", ["megatron", "megatron_lumen_dsv4"])
def test_non_native_reports_unsupported_options(backend, caplog):
    worker = object.__new__(AtomActorWorker)
    worker.config = {}
    options = {
        "reference_weights_on_cpu": True,
        "release_grads_between_updates": True,
        "apply_rope_fusion": True,
        "bias_activation_fusion": True,
        "ddp_bucket_size": 8192,
        "skip_nonfinite_grad": True,
        "mask_nonfinite_rollout_logprobs": True,
    }
    worker._build_engine_config(backend, {"megatron_cfg": options}, {})
    assert backend in caplog.text
    for key in options:
        assert key in caplog.text


@pytest.mark.parametrize(
    "custom_family,fp8", [(False, None), (True, None), (False, "e4m3")]
)
def test_native_initialization_and_grad_lifetime(
    monkeypatch, tmp_path, caplog, custom_family, fp8
):
    from dataclasses import replace

    from atomrl.engine.training import megatron_native_engine as native
    from atomrl.engine.training import megatron_te_gemm_compat, model_specs

    # Use the real actor -> engine configuration path and stop at Core's
    # constructor boundaries. This test also runs on hosts without Megatron.
    def core(path, **symbols):
        monkeypatch.setitem(
            sys.modules, "megatron.core" + path, SimpleNamespace(**symbols)
        )

    mpu = SimpleNamespace(
        is_initialized=lambda: True,
        is_pipeline_first_stage=lambda: True,
        is_pipeline_last_stage=lambda: False,
    )
    core("", parallel_state=mpu)
    core(".tensor_parallel.random", model_parallel_cuda_manual_seed=lambda seed: None)
    core(
        ".transformer.transformer_config",
        TransformerConfig=lambda **kw: SimpleNamespace(**{"fp8": None, **kw}),
    )
    core(
        ".models.gpt.gpt_layer_specs",
        get_gpt_decoder_block_spec=None,
        get_gpt_layer_with_transformer_engine_spec=lambda **kwargs: None,
    )
    model = torch.nn.Module()
    monkeypatch.setattr(model, "cuda", lambda: model)
    core(".models.gpt.gpt_model", GPTModel=lambda **kwargs: model)
    grads = torch.ones(4)

    def ddp(**kwargs):
        return SimpleNamespace(
            buffers=[SimpleNamespace(grad_data=grads)],
            expert_parallel_buffers=[],
            **kwargs,
        )

    core(
        ".distributed",
        DistributedDataParallel=ddp,
        DistributedDataParallelConfig=SimpleNamespace,
    )
    core(
        ".optimizer",
        OptimizerConfig=SimpleNamespace,
        get_megatron_optimizer=lambda *a, **kw: None,
    )
    core(".optimizer_param_scheduler", OptimizerParamScheduler=lambda *a, **kw: None)
    monkeypatch.setattr(megatron_te_gemm_compat, "install", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(native, "load_hf_safetensors", lambda path: {})
    monkeypatch.setattr(native, "_allow_rocm_te_recipes", lambda: None)
    # Where Megatron and TE are installed, an earlier test may have imported
    # them, and the FP8 recipe check would then read this fake config.
    core(".fp8_utils", get_fp8_recipe=lambda config: None)
    monkeypatch.setitem(
        sys.modules,
        "transformer_engine.pytorch.quantization",
        SimpleNamespace(check_recipe_support=lambda recipe: None),
    )
    if custom_family:
        spec = replace(
            model_specs.QWEN3_DENSE,
            name="custom_gpt",
            build_config=lambda *a, **kw: SimpleNamespace(fp8=None),
        )
        monkeypatch.setattr(native.MODEL_REGISTRY, "resolve", lambda *a: spec)
    hf = {
        "model_type": "qwen3",
        "num_hidden_layers": 6,
        "hidden_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "intermediate_size": 256,
        "vocab_size": 256,
    }
    (tmp_path / "config.json").write_text(json.dumps(hf))
    options = {
        "pipeline_model_parallel_size": 3,
        "num_layers_in_first_pipeline_stage": 1,
        "num_layers_in_last_pipeline_stage": 3,
        "apply_rope_fusion": True,
        "bias_activation_fusion": True,
        "ddp_bucket_size": 1024,
        "overlap_grad_reduce": True,
        "grad_reduce_in_fp32": False,
        "release_grads_between_updates": True,
    }
    worker = object.__new__(AtomActorWorker)
    worker.config = {
        "quantization": {"training": {"fp8": fp8, "fp8_recipe": "tensorwise"}}
    }

    def new_engine(options):
        engine = object.__new__(native.MegatronNativeEngine)
        engine.model_name = str(tmp_path)
        engine.engine_config = worker._build_engine_config(
            "megatron_native", {"megatron_cfg": options}, {}
        )
        engine.optimizer_config = {}
        engine._rank = lambda: 1
        engine._shard_hf_for_mp = lambda *a: {}
        return engine

    if custom_family:
        # A family that builds its own TransformerConfig refuses the fusions.
        with pytest.raises(ValueError, match="custom_gpt"):
            new_engine(options).initialize()
        for key in ("apply_rope_fusion", "bias_activation_fusion"):
            del options[key]
    engine = new_engine(options)
    engine.initialize()
    ddp_cfg = engine._ddp.ddp_config
    assert ddp_cfg.overlap_grad_reduce and not ddp_cfg.grad_reduce_in_fp32
    assert ddp_cfg.bucket_size == 1024
    cfg = engine._ddp.config
    if custom_family:
        assert "custom_gpt" in caplog.text
        for key in (
            "num_layers_in_first_pipeline_stage",
            "num_layers_in_last_pipeline_stage",
        ):
            assert key in caplog.text
    else:
        assert cfg.apply_rope_fusion and cfg.bias_activation_fusion
        assert cfg.num_layers_in_first_pipeline_stage == 1
        assert cfg.num_layers_in_last_pipeline_stage == 3
    assert cfg.fp8 == fp8

    def update(fail):
        assert grads.untyped_storage().nbytes() == 16
        assert torch.count_nonzero(grads) == 0
        grads.fill_(1)
        model._fp8_workspaces = {"cache": True}
        if fail:
            raise RuntimeError("update failed")
        return 42

    engine._update_policy = update
    assert grads.untyped_storage().nbytes() == 0
    assert engine.engine_update_policy(False) == 42
    assert grads.untyped_storage().nbytes() == 0
    assert model._fp8_workspaces
    with pytest.raises(RuntimeError, match="update failed"):
        engine.engine_update_policy(True)
    assert grads.untyped_storage().nbytes() == 0
    # The FP8 copies go only when the actor gives memory back to a rollout.
    assert model._fp8_workspaces
    core(
        ".models.common.embeddings.rotary_pos_embedding",
        RotaryEmbedding=type("RotaryEmbedding", (), {}),
    )
    engine.release_runtime_caches()
    assert bool(model._fp8_workspaces) == (fp8 is None)


def test_actor_releases_engine_caches_before_allocator_cleanup(monkeypatch):
    import gc

    from atomrl.engine.training.fsdp_engine import FSDP2Engine
    from atomrl.engine.training.megatron_base_engine import MegatronBaseEngine
    from atomrl.engine.training.megatron_engine import MegatronEngine

    calls = []
    worker = object.__new__(AtomActorWorker)
    rotary = type(
        "RotaryEmbedding",
        (),
        {"forward": SimpleNamespace(cache_clear=lambda: calls.append("rope"))},
    )
    monkeypatch.setitem(
        sys.modules,
        "megatron.core.models.common.embeddings.rotary_pos_embedding",
        SimpleNamespace(RotaryEmbedding=rotary),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("empty"))
    monkeypatch.setattr(gc, "collect", lambda: calls.append("gc"))
    for cls in (FSDP2Engine, MegatronEngine, MegatronBaseEngine):
        calls.clear()
        worker._engine = object.__new__(cls)
        worker.free_cached_memory(release_runtime_caches=True)
        expected = [] if cls is FSDP2Engine else ["rope"]
        assert calls == [*expected, "gc", "empty"]
        # Without release_grads_between_updates the trainer does not ask for
        # the engine's caches, and they stay.
        calls.clear()
        worker.free_cached_memory()
        assert calls == ["gc", "empty"]


def test_dsv41_quant_points_reach_the_engine() -> None:
    """The V4.1 bridge reads them from the engine config; left out of it, every
    run trained with the release's quantization points whatever it set."""
    worker = object.__new__(AtomActorWorker)
    worker.config = {}
    points = {"window_kv_fp8": False, "linear_act_fp8": False}

    engine_config = worker._build_engine_config(
        "megatron_native", {"megatron_cfg": {"dsv41_quant_points": points}}, {}
    )

    assert engine_config["dsv41_quant_points"] == points


def test_dsv41_lora_reaches_the_engine() -> None:
    worker = object.__new__(AtomActorWorker)
    worker.config = {}
    spec = {"rank": 16, "alpha": 32, "merge": False}

    engine_config = worker._build_engine_config(
        "megatron_native", {"megatron_cfg": {"dsv41_lora": spec}}, {}
    )

    assert engine_config["dsv41_lora"] == spec


@pytest.mark.parametrize("value", [None, True])
def test_the_dsv41_kv_gradient_path_reaches_the_engine(value) -> None:
    worker = object.__new__(AtomActorWorker)
    worker.config = {}
    meg = {} if value is None else {"dsv41_deterministic_kv_grad": value}

    engine_config = worker._build_engine_config(
        "megatron_native", {"megatron_cfg": meg}, {}
    )

    assert engine_config["dsv41_deterministic_kv_grad"] is bool(value)


@pytest.mark.parametrize("value,want", [(None, True), (False, False)])
def test_the_dsv41_stable_topk_reaches_the_engine(value, want) -> None:
    worker = object.__new__(AtomActorWorker)
    worker.config = {}
    meg = {} if value is None else {"dsv41_stable_topk": value}

    engine_config = worker._build_engine_config(
        "megatron_native", {"megatron_cfg": meg}, {}
    )

    assert engine_config["dsv41_stable_topk"] is want


@pytest.mark.parametrize(
    "key", ["dsv41_train_routed_experts", "moe_router_freeze_gate"]
)
@pytest.mark.parametrize("value,want", [(None, False), (True, True)])
def test_full_parameter_switches_reach_the_engine(key, value, want) -> None:
    worker = object.__new__(AtomActorWorker)
    worker.config = {}
    meg = {} if value is None else {key: value}

    engine_config = worker._build_engine_config(
        "megatron_native", {"megatron_cfg": meg}, {}
    )

    assert engine_config[key] is want


@pytest.mark.parametrize("value,want", [(None, True), (False, False)])
def test_the_expert_sync_switch_reaches_the_engine(value, want) -> None:
    worker = object.__new__(AtomActorWorker)
    worker.config = {}
    meg = {} if value is None else {"dsv41_sync_routed_experts": value}

    engine_config = worker._build_engine_config(
        "megatron_native", {"megatron_cfg": meg}, {}
    )

    assert engine_config["dsv41_sync_routed_experts"] is want


def test_the_expert_optimizer_stream_reaches_the_engine() -> None:
    worker = object.__new__(AtomActorWorker)
    worker.config = {}
    stream = {"dir": "/mnt/x", "master": "host"}

    engine_config = worker._build_engine_config(
        "megatron_native", {"megatron_cfg": {"expert_optimizer_stream": stream}}, {}
    )

    assert engine_config["expert_optimizer_stream"] == stream


@pytest.mark.parametrize("value,want", [(None, True), (False, False)])
def test_the_dsv41_part_recompute_reaches_the_engine(value, want) -> None:
    worker = object.__new__(AtomActorWorker)
    worker.config = {}
    meg = {} if value is None else {"dsv41_recompute_parts": value}

    engine_config = worker._build_engine_config(
        "megatron_native", {"megatron_cfg": meg}, {}
    )

    assert engine_config["dsv41_recompute_parts"] is want


@pytest.mark.parametrize("value", [None, True])
def test_compiling_the_dsv41_hc_split_reaches_the_engine(value) -> None:
    worker = object.__new__(AtomActorWorker)
    worker.config = {}
    meg = {} if value is None else {"dsv41_compile_hc": value}

    engine_config = worker._build_engine_config(
        "megatron_native", {"megatron_cfg": meg}, {}
    )

    assert engine_config["dsv41_compile_hc"] is bool(value)


@pytest.mark.parametrize("value,want", [(None, "reference"), ("atom", "atom")])
def test_the_dsv41_log_prob_attention_reaches_the_engine(value, want) -> None:
    worker = object.__new__(AtomActorWorker)
    worker.config = {}
    meg = {} if value is None else {"dsv41_logprob_attention": value}

    engine_config = worker._build_engine_config(
        "megatron_native", {"megatron_cfg": meg}, {}
    )

    assert engine_config["dsv41_logprob_attention"] == want


@pytest.mark.parametrize("value", [None, True])
def test_emptying_the_cache_between_passes_reaches_the_engine(value) -> None:
    worker = object.__new__(AtomActorWorker)
    worker.config = {}
    meg = {} if value is None else {"empty_cache_between_passes": value}

    engine_config = worker._build_engine_config(
        "megatron_native", {"megatron_cfg": meg}, {}
    )

    assert engine_config["empty_cache_between_passes"] is bool(value)


def test_microbatches_per_schedule_reaches_the_engine() -> None:
    worker = object.__new__(AtomActorWorker)
    worker.config = {}

    engine_config = worker._build_engine_config(
        "megatron_native", {"megatron_cfg": {"microbatches_per_schedule": 1}}, {}
    )

    assert engine_config["microbatches_per_schedule"] == 1
