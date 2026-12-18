# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from __future__ import annotations

import ast
import inspect
import logging
import math
import sys
import textwrap
from types import ModuleType, SimpleNamespace

import pytest
import torch

try:
    import resource  # noqa: F401
except ModuleNotFoundError:
    sys.modules["resource"] = SimpleNamespace(
        RUSAGE_SELF=0,
        getrusage=lambda _: SimpleNamespace(ru_maxrss=0),
    )

from atomrl.trainer import rl_trainer
from atomrl.trainer.option_paths import check_setup, refuse_unhonoured
from atomrl.trainer.rl_trainer import RLTrainer


def _cleanup_trainer(**overrides) -> RLTrainer:
    trainer = object.__new__(RLTrainer)
    defaults = {
        "_profiler": None,
        "_rollout_pipeline": None,
        "_ray_rollout_mgr": None,
        "_actor_wg": None,
        "_ref_wg": None,
        "_ray_cluster": None,
        "_critic_worker": None,
        "_atom_engine": None,
        "_ray_vllm_engine": None,
        "_engine": None,
        "_actor_model": None,
        "_ref_model": None,
        "_optimizer": None,
        "_rank": 0,
    }
    defaults.update(overrides)
    for name, value in defaults.items():
        setattr(trainer, name, value)
    return trainer


def test_cleanup_stops_rollout_before_ray_cluster() -> None:
    events = []
    cluster = SimpleNamespace(alive=True)

    class RolloutEngine:
        @staticmethod
        def shutdown():
            if not cluster.alive:
                raise RuntimeError("Ray cluster already stopped")
            events.append("engine")

    def shutdown_cluster():
        events.append("cluster")
        cluster.alive = False

    cluster.shutdown = shutdown_cluster
    trainer = _cleanup_trainer(
        _ray_vllm_engine=RolloutEngine(),
        _ray_cluster=cluster,
    )

    trainer.cleanup()

    assert events == ["engine", "cluster"]


def test_cleanup_is_best_effort_for_third_party_failures() -> None:
    events = []

    class FailingResource:
        def __init__(self, name, method):
            self.name = name
            setattr(self, method, self.fail)

        def fail(self):
            events.append(self.name)
            raise ValueError(f"{self.name} failed")

    trainer = _cleanup_trainer(
        _profiler=FailingResource("profiler", "stop"),
        _ray_vllm_engine=FailingResource("engine", "shutdown"),
        _ray_cluster=FailingResource("cluster", "shutdown"),
    )

    trainer.cleanup()

    assert events == ["profiler", "engine", "cluster"]
    assert trainer._profiler is None
    assert trainer._ray_vllm_engine is None
    assert trainer._ray_cluster is None


@pytest.mark.parametrize(
    "error_type", [AttributeError, pytest.param("ray", id="ray-error")]
)
def test_actor_memory_rpc_failures_remain_best_effort(monkeypatch, error_type) -> None:
    if error_type == "ray":

        class FakeRayError(Exception):
            pass

        ray_module = ModuleType("ray")
        ray_exceptions = ModuleType("ray.exceptions")
        ray_exceptions.RayError = FakeRayError
        ray_module.exceptions = ray_exceptions
        monkeypatch.setitem(sys.modules, "ray", ray_module)
        monkeypatch.setitem(sys.modules, "ray.exceptions", ray_exceptions)
        error = FakeRayError("ray unavailable")
    else:
        error = error_type("worker API unavailable")

    class FailingWorkerGroup:
        @staticmethod
        def execute_all_sync(_method):
            raise error

    trainer = object.__new__(RLTrainer)
    trainer._actor_wg = FailingWorkerGroup()

    trainer._reset_actor_memory_stats()
    assert trainer._collect_actor_memory_metrics() == {}


def test_validation_uses_configured_miles_sampling(monkeypatch) -> None:
    from atomrl.rewards import math_reward

    rollout_calls = []

    class Tokenizer:
        pad_token_id = 0

        @staticmethod
        def decode(token_ids, *, skip_special_tokens):
            assert skip_special_tokens is True
            return r"Answer: \boxed{2}"

    class RolloutEngine:
        @staticmethod
        def sleep():
            return None

    def rollout(prompts, *, num_generations, sampling_params):
        rollout_calls.append((prompts, num_generations, sampling_params))
        batch = len(prompts) * num_generations
        return (
            torch.tensor([[11, 22]] * batch),
            torch.ones(batch, 2, dtype=torch.long),
            [1] * batch,
            None,
            None,
        )

    monkeypatch.setattr(
        math_reward,
        "compute_math_reward",
        lambda responses, ground_truths, **_: (
            torch.ones(len(responses)),
            [{"acc": True}] * len(responses),
        ),
    )

    trainer = object.__new__(RLTrainer)
    trainer._val_dataset = [{"prompt": "1+1", "label": "2"}]
    trainer._rank = 0
    trainer._tokenizer = Tokenizer()
    trainer._ray_vllm_engine = RolloutEngine()
    trainer._actor_wg = SimpleNamespace(num_workers=1)
    trainer._use_vllm = False
    trainer._use_atom = False
    trainer._is_distributed = False
    trainer.global_step = 4
    trainer.config = SimpleNamespace(
        eval=SimpleNamespace(
            num_samples=0,
            num_generations=8,
            temperature=0.8,
            top_p=0.7,
            top_k=-1,
        ),
        val_batch_size=0,
        policy=SimpleNamespace(
            max_response_length=4, max_total_sequence_length=8, max_prompt_length=0
        ),
        logger=SimpleNamespace(num_val_samples_to_print=0),
        reward=SimpleNamespace(scorer="dapo", num_workers=1),
    )
    trainer._extract_prompt_gt = lambda sample, **_: (sample["prompt"], sample["label"])
    trainer._rollout_with_ray_vllm = rollout

    metrics = trainer.run_validation()

    assert rollout_calls == [
        (
            ["1+1"],
            8,
            {
                "max_tokens": 4,
                "temperature": 0.8,
                "top_p": 0.7,
                "top_k": -1,
            },
        )
    ]
    assert metrics["val-core/acc/mean@8"] == 1.0
    assert metrics["val/num_samples"] == 8.0


def test_dsv4_actor_model_parallel_size_uses_megatron_topology() -> None:
    trainer = object.__new__(RLTrainer)
    trainer.config = SimpleNamespace(
        policy=SimpleNamespace(
            training_backend="megatron_lumen_dsv4",
            training=SimpleNamespace(
                megatron_cfg=SimpleNamespace(
                    tensor_model_parallel_size=4,
                    pipeline_model_parallel_size=4,
                    context_parallel_size=1,
                )
            ),
        )
    )

    assert trainer._compute_actor_mp() == 16


def test_response_token_ids_respect_left_padding_and_prompt_length() -> None:
    helper = getattr(rl_trainer, "_response_token_ids", None)
    assert helper is not None

    sequence = torch.tensor([0, 0, 11, 12, 21, 22])
    attention_mask = torch.tensor([0, 0, 1, 1, 1, 1])

    response = helper(sequence, attention_mask, prompt_length=2)

    assert response.tolist() == [21, 22]


def test_response_token_ids_exclude_right_padding() -> None:
    helper = getattr(rl_trainer, "_response_token_ids", None)
    assert helper is not None

    sequence = torch.tensor([11, 12, 21, 22, 0, 0])
    attention_mask = torch.tensor([1, 1, 1, 1, 0, 0])

    response = helper(sequence, attention_mask, prompt_length=2)

    assert response.tolist() == [21, 22]


def test_compute_rewards_full_logs_response_diagnostics(caplog) -> None:
    caplog.set_level(logging.INFO, logger="atomrl.trainer.rl_trainer")
    decoded_ids: list[list[int]] = []

    class Tokenizer:
        @staticmethod
        def decode(token_ids, *, skip_special_tokens):
            assert skip_special_tokens is True
            decoded_ids.append(token_ids.tolist())
            return "Answer: " + r"\boxed{437}"

    trainer = object.__new__(RLTrainer)
    trainer._rank = 0
    trainer._tokenizer = Tokenizer()
    trainer._device = torch.device("cpu")
    trainer._is_distributed = False
    trainer.config = SimpleNamespace(
        policy=SimpleNamespace(max_response_length=2),
        reward=SimpleNamespace(scorer="dapo", num_workers=1),
    )

    _, responses, _ = trainer._compute_rewards_full(
        sequences=torch.tensor([[0, 0, 11, 12, 21, 22]]),
        attention_mask=torch.tensor([[0, 0, 1, 1, 1, 1]]),
        prompt_lengths=[2],
        gts_expanded=["437"],
    )

    assert decoded_ids == [[21, 22]]
    assert responses == ["Answer: " + r"\boxed{437}"]
    assert "cap_hits=1/1" in caplog.text
    assert "invalid_format=0/1" in caplog.text


def test_compute_rewards_full_can_score_quietly(caplog) -> None:
    caplog.set_level(logging.INFO, logger="atomrl.trainer.rl_trainer")

    class Tokenizer:
        @staticmethod
        def decode(token_ids, *, skip_special_tokens):
            return "Answer: " + r"\boxed{437}"

    trainer = object.__new__(RLTrainer)
    trainer._rank = 0
    trainer._tokenizer = Tokenizer()
    trainer._device = torch.device("cpu")
    trainer._is_distributed = False
    trainer.config = SimpleNamespace(
        policy=SimpleNamespace(max_response_length=2),
        reward=SimpleNamespace(scorer="dapo", num_workers=1),
    )

    rewards, _, accs = trainer._compute_rewards_full(
        sequences=torch.tensor([[11, 21, 22]]),
        attention_mask=torch.tensor([[1, 1, 1]]),
        prompt_lengths=[1],
        gts_expanded=["437"],
        verbose=False,
    )

    assert accs == [1.0]
    assert rewards.shape == (1,)
    assert caplog.text == ""


def test_ray_controller_resume_skips_the_prompts_already_generated() -> None:
    trainer = object.__new__(RLTrainer)
    trainer.config = SimpleNamespace(
        policy=SimpleNamespace(train_global_batch_size=2048, gen_batch_size=384),
        algorithm=SimpleNamespace(
            name="dapo",
            dapo=SimpleNamespace(num_generations=16),
            force_on_policy_ratio=False,
        ),
        num_training_steps=60,
        controller=SimpleNamespace(ray=SimpleNamespace(one_step_off_policy=False)),
    )
    trainer._algorithm = object()
    trainer._actor_wg = object()
    trainer._atom_engine = None
    trainer._ray_vllm_engine = SimpleNamespace(enable_sleep=False)
    trainer._resume_step = 60
    trainer._prompt_cursor = 0
    trainer._rollout_pipeline = None
    trainer.callbacks = []

    trainer._train_with_ray_controller()  # resumes at the last step: no step runs

    assert trainer._prompt_cursor == 60 * 384


def test_merge_left_padded_widens_narrow_blocks_in_front() -> None:
    merged = rl_trainer._merge_left_padded(
        [torch.tensor([[1, 2, 3]]), torch.tensor([[4]])],
        value=0,
    )

    assert merged.tolist() == [[1, 2, 3], [0, 0, 4]]


def test_assemble_ray_rollout_left_pads_and_aligns_log_probs() -> None:
    class Tokenizer:
        pad_token_id = 9

    trainer = object.__new__(RLTrainer)
    trainer._tokenizer = Tokenizer()
    trainer._device = torch.device("cpu")
    trainer.config = SimpleNamespace(
        policy=SimpleNamespace(
            generation=SimpleNamespace(
                vllm_cfg=SimpleNamespace(calculate_log_probs=True)
            ),
        ),
        moe=SimpleNamespace(r3=SimpleNamespace(enabled=False, rollout_replay=False)),
    )

    sequences, mask, prompt_lengths, log_probs, ragged = trainer._assemble_ray_rollout(
        [
            {"prompt_token_ids": [1, 2], "token_ids": [3], "logprobs": [-0.1]},
            {
                "prompt_token_ids": [5],
                "token_ids": [6, 7, 8],
                "logprobs": [-0.2, -0.3, -0.4],
            },
        ]
    )

    assert sequences.tolist() == [[9, 1, 2, 3], [5, 6, 7, 8]]
    assert mask.tolist() == [[0, 1, 1, 1], [1, 1, 1, 1]]
    assert prompt_lengths == [2, 1]
    # Column t holds the log-prob of token t + 1.
    torch.testing.assert_close(
        log_probs,
        torch.tensor([[0.0, 0.0, -0.1], [-0.2, -0.3, -0.4]]),
    )
    assert ragged == {}


def test_extract_prompt_gt_uses_dsv4_encoder_and_label(monkeypatch) -> None:
    calls = []

    encoding = ModuleType("vllm.tokenizers.deepseek_v4_encoding")

    def encode_messages(messages, *, thinking_mode):
        calls.append((messages, thinking_mode))
        return (
            "<｜begin▁of▁sentence｜><｜User｜>"
            + messages[0]["content"]
            + "<｜Assistant｜><think>"
        )

    encoding.encode_messages = encode_messages
    tokenizers = ModuleType("vllm.tokenizers")
    tokenizers.deepseek_v4_encoding = encoding
    vllm = ModuleType("vllm")
    vllm.tokenizers = tokenizers
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.tokenizers", tokenizers)
    monkeypatch.setitem(sys.modules, "vllm.tokenizers.deepseek_v4_encoding", encoding)

    class DeepSeekV4Tokenizer:
        chat_template = None

        @staticmethod
        def convert_tokens_to_ids(token):
            return {
                "<｜User｜>": 128803,
                "<｜Assistant｜>": 128804,
            }.get(token)

        @staticmethod
        def apply_chat_template(*args, **kwargs):
            raise ValueError("DeepSeek-V4 does not ship a Jinja chat template")

    trainer = object.__new__(RLTrainer)
    trainer._tokenizer = DeepSeekV4Tokenizer()
    messages = [{"role": "user", "content": "Solve 1+1."}]

    prompt, ground_truth = trainer._extract_prompt_gt(
        {"prompt": messages, "label": "2"}
    )

    assert calls == [(messages, "thinking")]
    assert prompt == (
        "<｜begin▁of▁sentence｜><｜User｜>" "Solve 1+1.<｜Assistant｜><think>"
    )
    assert ground_truth == "2"


def test_extract_prompt_gt_reads_openmathinstruct_fields() -> None:
    # nvidia/OpenMathInstruct-2, the dataset of configs/*.yaml, names its fields
    # problem/expected_answer; reading neither sent empty prompts to the rollout.
    trainer = object.__new__(RLTrainer)
    trainer._tokenizer = None
    row = {
        "problem": "What is 2+3?",
        "generated_solution": "2+3 = \\boxed{5}",
        "expected_answer": "5",
        "problem_source": "augmented_math",
    }

    assert trainer._extract_prompt_gt(row) == ("What is 2+3?", "5")


def test_extract_prompt_gt_adds_validation_answer_format() -> None:
    class Tokenizer:
        chat_template = "configured"

        @staticmethod
        def apply_chat_template(messages, *, tokenize, add_generation_prompt):
            assert tokenize is False
            assert add_generation_prompt is True
            return messages[0]["content"]

    trainer = object.__new__(RLTrainer)
    trainer._tokenizer = Tokenizer()

    prompt, ground_truth = trainer._extract_prompt_gt(
        {"prompt": [{"role": "user", "content": "Solve 1+1."}], "label": "2"},
        ensure_answer_format=True,
    )

    assert prompt == (
        "Solve 1+1.\n\n"
        r"Put the final answer on its own line as: Answer: \boxed{answer}."
    )
    assert ground_truth == "2"


@pytest.mark.parametrize("old_seq_len", [6, 7])
def test_response_position_metrics_isolate_late_token_drift(old_seq_len: int) -> None:
    """Rollout/mask are [B, S-1]; Megatron old_log_probs may be width S (7 here)."""
    old_logp = torch.zeros(2, old_seq_len)
    rollout_logp = torch.tensor(
        [
            [0.0, 0.1, 0.2, 0.3, 0.4, 0.0],
            [0.0, 0.0, 0.5, 0.6, 0.0, 0.0],
        ]
    )
    response_mask = torch.tensor(
        [
            [0, 1, 1, 1, 1, 0],
            [0, 0, 1, 1, 0, 0],
        ]
    )

    got = RLTrainer._mismatch_by_response_position(
        old_logp,
        rollout_logp,
        response_mask,
        bucket_edges=(2, 4),
    )

    assert got["rollout_corr/pos_0_1/tokens"] == 4
    assert got["rollout_corr/pos_0_1/kl"] == pytest.approx(0.35)
    assert got["rollout_corr/pos_2_3/tokens"] == 2
    assert got["rollout_corr/pos_2_3/kl"] == pytest.approx(0.35)


def test_response_position_metrics_take_the_common_width() -> None:
    # A Megatron actor pads old_log_probs out to the full sequence width while
    # the mask and the rollout log-probs are built pre-shifted one narrower, so
    # the two arrive with different widths and the same frame. Reading them
    # without lining them up raised
    #   RuntimeError: The size of tensor a (4254) must match the size of tensor
    #                 b (4255) at non-singleton dimension 1
    # on example 7 after the first step's rollout.
    rollout_logp = torch.tensor([[0.0, 0.1, 0.2, 0.3, 0.4]])
    response_mask = torch.tensor([[0, 1, 1, 1, 1]])
    padded_old_logp = torch.zeros(1, 6)

    got = RLTrainer._mismatch_by_response_position(
        padded_old_logp, rollout_logp, response_mask
    )
    same_width = RLTrainer._mismatch_by_response_position(
        padded_old_logp[:, :5], rollout_logp, response_mask
    )

    assert got == same_width
    assert got["rollout_corr/pos_0_127/tokens"] == 4.0


def test_token_mult_prob_error_matches_nemo_rl_definition() -> None:
    # NeMo-RL: masked mean of exp(|generation_logprobs - train_logprobs|).
    rollout_logp = torch.tensor([[0.0, -0.5, -1.0, -2.0, 0.0]])
    response_mask = torch.tensor([[0, 1, 1, 1, 0]])
    padded_old_logp = torch.tensor([[9.0, -0.4, -1.3, -2.0, 9.0, 9.0]])

    got = RLTrainer._token_mult_prob_error(padded_old_logp, rollout_logp, response_mask)

    want = (math.exp(0.1) + math.exp(0.3) + math.exp(0.0)) / 3
    assert got["rollout_corr/token_mult_prob_error"] == pytest.approx(want)
    assert (
        RLTrainer._token_mult_prob_error(
            padded_old_logp, rollout_logp, torch.zeros_like(response_mask)
        )
        == {}
    )


def test_token_mult_prob_error_reads_an_in_mask_zero_as_reported() -> None:
    """ATOM reports exactly 0.0 for a token it is near-certain of, so a 0.0
    inside the mask against a low training log-prob is a mismatch, as in
    NeMo-RL, not a gap to fill."""
    rollout_logp = torch.tensor([[0.0, -0.5, 0.0, -2.0, 0.0]])
    response_mask = torch.tensor([[0, 1, 1, 1, 0]])
    padded_old_logp = torch.tensor([[9.0, -0.4, -1.3, -2.0, 9.0, 9.0]])

    got = RLTrainer._token_mult_prob_error(padded_old_logp, rollout_logp, response_mask)

    want = (math.exp(0.1) + math.exp(1.3) + 1.0) / 3
    assert got["rollout_corr/token_mult_prob_error"] == pytest.approx(want)


def test_ipc_sync_refuses_fp8_quantize_on_the_safetensors_fallback() -> None:
    """The fallback exports BF16 through disk and cannot honour fp8_quantize.

    Degrading silently here would ship the rollout un-quantized weights while the
    config said otherwise -- a train/rollout mismatch that shows up only as drift.
    """
    from atomrl.core.config import WeightSyncConfig

    stub = SimpleNamespace(
        _ray_rollout_mgr=SimpleNamespace(num_replicas=4, servers=[]),
        _actor_wg=SimpleNamespace(num_workers=8),
        _rollout_wg=SimpleNamespace(),  # separated -> fallback
        config=SimpleNamespace(weight_sync=WeightSyncConfig(fp8_quantize=True)),
    )

    with pytest.raises(RuntimeError, match="safetensors weight-sync fallback"):
        RLTrainer._sync_weights_ipc(stub)


def _force_on_policy_trainer(**changes) -> RLTrainer:
    from atomrl.core.config import AtomRLConfig

    cfg = AtomRLConfig()
    cfg.algorithm.force_on_policy_ratio = True
    cfg.policy.training_backend = "megatron_native"
    for path, value in changes.items():
        section, key = path.rsplit(".", 1)
        obj = cfg
        for part in section.split("."):
            obj = getattr(obj, part)
        setattr(obj, key, value)
    trainer = object.__new__(RLTrainer)
    trainer.config = cfg
    trainer._use_ray_controller = True
    cfg.policy.generation.atom_cfg.transport = "ray_http"
    return trainer


def test_force_on_policy_ratio_is_off_by_default() -> None:
    trainer = _force_on_policy_trainer(**{"algorithm.force_on_policy_ratio": False})
    assert trainer._force_on_policy_ratio() is False


def test_force_on_policy_ratio_accepts_megatron_native_without_correction() -> None:
    trainer = _force_on_policy_trainer()
    refuse_unhonoured(trainer.config, trainer._trainer_path)
    assert trainer._force_on_policy_ratio() is True
    assert trainer._in_loss_rollout_is is None


def test_force_on_policy_ratio_moves_rollout_is_into_the_loss() -> None:
    """NeMo-RL runs force_on_policy_ratio with IS correction: the weights come
    from the training forward's detached log-probs, so the trainer hands the
    settings to the loss instead of refusing them."""
    trainer = _force_on_policy_trainer(
        **{
            "quantization.rollout_correction.rollout_is": "token",
            "quantization.rollout_correction.rollout_is_threshold": "1e9",
            "policy.generation.vllm_cfg.calculate_log_probs": True,
        }
    )
    refuse_unhonoured(trainer.config, trainer._trainer_path)
    assert trainer._force_on_policy_ratio() is True
    assert trainer._in_loss_rollout_is == {
        "rollout_is": "token",
        "rollout_is_threshold": "1e9",
        "rollout_is_seq_reduction": "sum",
        "rollout_log_probs_verified": True,
    }


@pytest.mark.parametrize(
    ("changes", "named"),
    [
        ({"policy.training_backend": "fsdp2"}, "training_backend"),
        (
            {
                "quantization.rollout_correction.rollout_is": "token",
                "quantization.rollout_correction.rollout_is_batch_normalize": True,
            },
            "rollout_is_batch_normalize",
        ),
        ({"quantization.rollout_correction.rollout_rs": "seq_mean_k1"}, "rollout_rs"),
        ({"quantization.rollout_correction.bypass_mode": True}, "bypass_mode"),
        (
            {"quantization.rollout_correction.enabled": True},
            "rollout_correction.enabled",
        ),
    ],
)
def test_force_on_policy_ratio_refuses_what_reads_old_log_probs_first(
    changes, named
) -> None:
    """These read the old log-probs before training, need the whole batch's
    weights at once, or (for FSDP2) would turn their absence into an SFT loss,
    so the flag must fail in setup(), before any model loads; it used to fail
    when training started."""
    trainer = _force_on_policy_trainer(**changes)
    with pytest.raises(ValueError, match=named):
        trainer.setup()


def test_in_loss_rollout_is_without_rollout_log_probs_is_refused() -> None:
    """The weights need the rollout's log-probs; without them the loss used to
    run uncorrected."""
    trainer = _force_on_policy_trainer(
        **{"quantization.rollout_correction.rollout_is": "token"}
    )
    with pytest.raises(ValueError, match="calculate_log_probs"):
        trainer.setup()


def test_in_loss_rollout_is_is_refused_for_a_loss_that_ignores_it() -> None:
    """Only GRPO's and DAPO's losses weight a token by the rollout IS; PPO's
    formed the weights and dropped them."""
    trainer = _force_on_policy_trainer(
        **{
            "algorithm.name": "ppo",
            "quantization.rollout_correction.rollout_is": "token",
            "policy.generation.vllm_cfg.calculate_log_probs": True,
        }
    )
    with pytest.raises(ValueError, match="GRPO or DAPO"):
        trainer.setup()


def test_force_on_policy_ratio_is_refused_off_the_ray_path() -> None:
    """Only the Ray path reads the flag; elsewhere it used to be ignored."""
    trainer = _force_on_policy_trainer()
    trainer._use_ray_controller = False
    with pytest.raises(ValueError, match="Ray controller path"):
        trainer.setup()


def _kl_trainer(kl_penalty: str, kl_coeff: float, backend: str) -> RLTrainer:
    from atomrl.core.config import AtomRLConfig

    cfg = AtomRLConfig()
    cfg.algorithm.kl_penalty = kl_penalty
    cfg.algorithm.grpo.kl_coeff = kl_coeff
    cfg.policy.training_backend = backend
    trainer = object.__new__(RLTrainer)
    trainer.config = cfg
    trainer._use_ray_controller = True
    return trainer


@pytest.mark.parametrize("backend", ["megatron_native", "megatron", "fsdp2"])
@pytest.mark.parametrize("kl_penalty", ["abs", "k3+", "full"])
def test_a_kl_penalty_the_loss_cannot_form_is_refused_at_setup(
    kl_penalty, backend
) -> None:
    """Every backend adds the reference KL to the loss when kl_coeff > 0 and
    forms only k1, k2 and k3 there; the reward's other estimators used to fail
    at the first update instead of before a model loads."""
    trainer = _kl_trainer(kl_penalty, 0.01, backend)
    with pytest.raises(ValueError, match="algorithm.kl_penalty"):
        trainer.setup()


@pytest.mark.parametrize(
    ("backend", "native"),
    [
        ("megatron_native", True),
        ("megatron-native", True),
        ("megatron", False),
        ("fsdp2", False),
    ],
)
def test_megatron_native_is_decided_in_one_place(backend, native) -> None:
    """ref_in_actor and force_on_policy_ratio both need megatron_native's
    update, and both refusals read this one property."""
    assert _kl_trainer("k3", 0.0, backend)._megatron_native is native


def _set_megatron_native_option(trainer: RLTrainer, field: str) -> None:
    if field == "lr_warmup_init":
        trainer.config.policy.lr_warmup_init = 3e-8
    else:
        trainer.config.policy.training.megatron_cfg.freeze_moe_router = True


@pytest.mark.parametrize("backend", ["megatron", "fsdp2"])
@pytest.mark.parametrize("field", ["lr_warmup_init", "freeze_moe_router"])
def test_a_megatron_native_option_is_refused_on_another_backend(field, backend) -> None:
    """Only megatron_native reads them; the other backends trained with the
    routers moving and the first update at lr 0, and said nothing."""
    trainer = _kl_trainer("kl", 0.0, backend)
    _set_megatron_native_option(trainer, field)
    with pytest.raises(ValueError, match=field):
        trainer.setup()


@pytest.mark.parametrize("backend", ["atom", "vllm"])
def test_the_fifo_rollout_refuses_what_only_ray_http_does(backend) -> None:
    """The Ray controller's fifo rollout generates from the prompt string and
    returns no rollout log-probs; both used to fail after the models loaded."""
    trainer = _kl_trainer("kl", 0.0, "megatron_native")
    trainer.config.policy.generation_backend = backend
    trainer.config.policy.max_prompt_length = 512
    with pytest.raises(ValueError, match="transport=ray_http"):
        trainer.setup()
    trainer.config.policy.max_prompt_length = 0
    trainer.config.algorithm.force_on_policy_ratio = True
    trainer.config.quantization.rollout_correction.rollout_is = "token"
    with pytest.raises(ValueError, match="transport=ray_http"):
        trainer.setup()


def test_the_ray_http_rollout_takes_a_prompt_cap_and_rollout_is() -> None:
    trainer = _kl_trainer("kl", 0.0, "megatron_native")
    trainer.config.policy.generation.atom_cfg.transport = "ray_http"
    trainer.config.policy.max_prompt_length = 512
    trainer.config.algorithm.force_on_policy_ratio = True
    trainer.config.quantization.rollout_correction.rollout_is = "token"
    trainer.config.policy.generation.vllm_cfg.calculate_log_probs = True
    refuse_unhonoured(trainer.config, trainer._trainer_path)


@pytest.mark.parametrize("backend", ["atom", "vllm"])
def test_the_non_ray_engine_rollouts_refuse_a_prompt_cap_at_setup(backend) -> None:
    trainer = _kl_trainer("kl", 0.0, "fsdp2")
    trainer._use_ray_controller = False
    trainer.config.policy.generation_backend = backend
    trainer.config.policy.max_prompt_length = 512
    with pytest.raises(ValueError, match="policy.max_prompt_length"):
        trainer.setup()


def test_the_hf_rollout_refuses_a_prompt_cap_that_fills_the_sequence() -> None:
    """HF's generate was handed max_new_tokens=0 once a prompt filled the
    sequence, which only the configurable cap allows."""
    trainer = _kl_trainer("kl", 0.0, "fsdp2")
    trainer._use_ray_controller = False
    policy = trainer.config.policy
    policy.generation_backend = "hf"
    policy.max_prompt_length = policy.max_total_sequence_length
    with pytest.raises(ValueError, match="below policy.max_total_sequence_length"):
        trainer.setup()
    policy.max_prompt_length -= 1
    refuse_unhonoured(trainer.config, trainer._trainer_path)


def test_the_prompt_clip_metric_reads_the_rollouts_cap(monkeypatch) -> None:
    """prompt_length/clip_ratio compares prompt lengths with the cap the
    rollout used, not with max_total_sequence_length - max_response_length."""
    from atomrl.trainer import metric_utils

    seen: dict = {}
    monkeypatch.setattr(
        metric_utils,
        "compute_data_metrics",
        lambda batch, use_critic: seen.update(batch.meta) or {},
    )
    monkeypatch.setattr(metric_utils, "compute_timing_metrics", lambda *a: {})
    monkeypatch.setattr(metric_utils, "compute_throughput_metrics", lambda *a: {})
    trainer = _trainer_with_policy(
        max_prompt_length=512,
        max_total_sequence_length=4096,
        max_response_length=4096,
    )
    trainer._critic_worker = None
    trainer._add_verl_metrics({}, SimpleNamespace(meta={}, ragged={}), {}, [], [])
    assert seen["max_prompt_length"] == 512


def test_opd_trainer_refuses_max_prompt_length() -> None:
    from atomrl.core.config import AtomRLConfig
    from atomrl.trainer.opd_trainer import OPDTrainer

    cfg = AtomRLConfig()
    cfg.policy.max_prompt_length = 512
    with pytest.raises(ValueError, match="policy.max_prompt_length"):
        OPDTrainer(cfg)


@pytest.mark.parametrize("field", ["lr_warmup_init", "freeze_moe_router"])
def test_a_megatron_native_option_passes_on_megatron_native(field) -> None:
    trainer = _kl_trainer("kl", 0.0, "megatron_native")
    _set_megatron_native_option(trainer, field)
    refuse_unhonoured(trainer.config, trainer._trainer_path)


@pytest.mark.parametrize(
    ("ray", "backend", "transports", "kind"),
    [
        (True, "atom", {"atom_cfg": "ray_http"}, "ray_http"),
        (True, "atom", {"vllm_cfg": "ray_http"}, "fifo"),
        (True, "vllm", {"vllm_cfg": "ray_http"}, "ray_http"),
        (True, "vllm", {"atom_cfg": "ray_http"}, "fifo"),
        (False, "atom", {"atom_cfg": "ray_http"}, "engine"),
        (False, "hf", {}, "hf"),
    ],
)
def test_the_rollout_kind_reads_the_engines_own_transport(
    ray, backend, transports, kind
) -> None:
    """The option check used to read atom_cfg for any backend but vllm."""
    trainer = _kl_trainer("kl", 0.0, "megatron_native")
    trainer._use_ray_controller = ray
    trainer.config.policy.generation_backend = backend
    for name, transport in transports.items():
        getattr(trainer.config.policy.generation, name).transport = transport
    assert trainer._rollout_kind == kind


def test_the_ray_setup_picks_its_rollout_from_the_rollout_kind() -> None:
    """The setup and the option check used to decide the transport each."""
    source = inspect.getsource(RLTrainer._setup_ray_controller)
    assert 'self._rollout_kind == "ray_http"' in source
    assert ".transport" not in source


@pytest.mark.parametrize(
    "kl_penalty, kl_coeff",
    [("k3", 0.01), ("low_var_kl", 0.01), ("kl", 0.01), ("mse", 0.01), ("abs", 0.0)],
)
def test_the_reference_kl_check_passes_what_the_loss_forms_or_never_adds(
    kl_penalty, kl_coeff
) -> None:
    trainer = _kl_trainer(kl_penalty, kl_coeff, "fsdp2")
    check_setup(trainer.config, trainer._trainer_path)


def _trainer_with_policy(**policy) -> RLTrainer:
    from atomrl.core.config import AtomRLConfig

    cfg = AtomRLConfig()
    for key, value in policy.items():
        setattr(cfg.policy, key, value)
    trainer = object.__new__(RLTrainer)
    trainer.config = cfg
    return trainer


def test_prompt_cap_defaults_to_1024_and_follows_max_prompt_length() -> None:
    assert _trainer_with_policy()._max_prompt_length() == 1024
    assert _trainer_with_policy(max_prompt_length=4096)._max_prompt_length() == 4096
    capped = _trainer_with_policy(
        max_prompt_length=9000, max_total_sequence_length=4096
    )
    assert capped._max_prompt_length() == 4096


def test_a_prompt_that_fills_the_sequence_is_left_out_of_the_loss() -> None:
    """NeMo-RL keeps prompts up to max_total_sequence_length and drops one that
    reaches it from the loss; a prompt a token shorter still trains."""
    trainer = _trainer_with_policy(max_prompt_length=6, max_total_sequence_length=6)
    am = torch.ones(2, 7, dtype=torch.long)
    mask = trainer._build_response_mask(am, am, [6, 5])
    assert mask[0].sum() == 0
    assert mask[1].tolist() == [0, 0, 0, 0, 1, 1]

    legacy = _trainer_with_policy(max_total_sequence_length=6)
    assert legacy._build_response_mask(am, am, [6, 5])[0].tolist() == [0] * 5 + [1]


@pytest.mark.parametrize("score_centering", [False, True])
def test_a_prompt_that_fills_the_sequence_gets_an_empty_response(
    score_centering,
) -> None:
    """An engine rejects a request with no room left to generate, which aborted
    the whole rollout. As in NeMo-RL, such a prompt gets an empty response
    without the engine, and the response mask leaves it out of the loss; with
    score centering it carries the empty sampler head the assembly requires."""
    trainer = _trainer_with_policy(max_prompt_length=6, max_total_sequence_length=6)
    trainer.config.policy.generation.vllm_cfg.calculate_log_probs = True
    trainer.config.algorithm.score_centering.enabled = score_centering
    trainer.config.algorithm.score_centering.top_k = 2
    sent = []

    class _Engine:
        is_sleeping = False

        def generate_tokens(self, prompt_ids, sampling_params):
            sent.extend(prompt_ids)
            head = (
                {"topk_ids": [[7, 3]], "topk_logprobs": [[-0.5, -2.0]]}
                if sampling_params.get("topk_logprobs")
                else {}
            )
            return [
                {
                    "text": "x",
                    "prompt_token_ids": ids,
                    "token_ids": [7],
                    "logprobs": [-0.5],
                    **head,
                }
                for ids in prompt_ids
            ]

    trainer._ray_vllm_engine = _Engine()
    trainer._ray_rollout_prompt_ids = lambda _prompts: [[1] * 6, [1] * 5]
    trainer._tokenizer = SimpleNamespace(pad_token_id=0)
    trainer._device = torch.device("cpu")

    sequences, seq_mask, prompt_lengths, _, ragged = trainer._rollout_with_ray_vllm(
        ["fills", "fits"], 1
    )

    assert sent == [[1] * 5]
    assert prompt_lengths == [6, 5]
    mask = trainer._build_response_mask(sequences, seq_mask, prompt_lengths)
    assert mask[0].sum() == 0
    assert mask[1].sum() == 1
    if score_centering:
        heads = [tuple(ids.shape) for ids, _ in ragged["rollout_topk"]]
        assert heads == [(0, 2), (1, 2)]


def test_a_group_whose_prompt_fills_the_sequence_never_reaches_a_server() -> None:
    trainer = _trainer_with_policy(max_prompt_length=6, max_total_sequence_length=6)
    trainer._get_prompts_range = lambda _index, _n: (["fills"], ["gt"])
    trainer._ray_rollout_prompt_ids = lambda _prompts: [[1] * 6]
    assembled = []

    def _assemble(results, **_kwargs):
        assembled.extend(results)
        rows = torch.ones(2, 6, dtype=torch.long)
        return rows, rows, [6, 6], None, {}

    trainer._assemble_ray_rollout = _assemble
    trainer._compute_rewards_full = lambda *_a, **_k: (
        torch.zeros(2),
        ["", ""],
        [0.0] * 2,
    )
    trainer.observer = SimpleNamespace(enabled=False)
    groups = object.__new__(rl_trainer._RayRolloutGroups)
    groups._trainer = trainer
    groups._num_generations = 2
    groups._use_filter = False
    groups._servers = [SimpleNamespace(generate_group=None)]
    groups._load = [0]
    groups._groups = {}
    groups._stats = {}
    groups._sampling_params = {}

    handle = groups.submit(0)

    assert groups.wait([handle], timeout=0.0) == [handle]
    assert groups.finish(handle) is not None
    assert [r["token_ids"] for r in assembled] == [[], []]
    assert [r["prompt_token_ids"] for r in assembled] == [[1] * 6] * 2


def test_gae_bootstrap_uses_the_last_shifted_response_column():
    from atomrl.algorithms.advantage_estimators import _gae_returns

    # The final valid token has no successor. A nonzero next value must
    # still bootstrap the preceding token despite two leading prompt slots.
    mask = torch.tensor([[0, 0, 1, 1, 0]], dtype=torch.bool)
    rewards = torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0]])
    values = torch.tensor([[0.0, 0.0, 0.25, 0.5, 10.0]])
    adv, returns = _gae_returns(rewards, values, mask, gamma=1.0, lam=0.0)
    assert returns.tolist() == [[0.0, 0.0, 0.5, 1.0, 0.0]]
    assert adv.tolist() == [[0.0, 0.0, 0.25, 0.5, 0.0]]


@pytest.mark.parametrize("gamma,lam", [(1.0, 1.0), (0.5, 0.75)])
def test_gae_only_bootstraps_from_valid_response_tokens(gamma, lam):
    from atomrl.algorithms.advantage_estimators import _gae_returns

    mask = torch.tensor([[0, 1, 0, 1, 0], [0] * 5], dtype=torch.bool)
    rewards = torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0], [0.0] * 5])
    values = torch.tensor([[1.0, 0.25, 8.0, 0.5, 10.0], [1.0] * 5])
    adv, returns = _gae_returns(rewards, values, mask, gamma=gamma, lam=lam)
    first = gamma * 0.5 + gamma * lam * 0.5
    assert returns.tolist() == [[0.0, first, 0.0, 1.0, 0.0], [0.0] * 5]
    assert adv.tolist() == [[0.0, first - 0.25, 0.0, 0.5, 0.0], [0.0] * 5]


def test_remax_terminal_reward_after_kl_with_shifted_mask():
    from atomrl.algorithms.grpo import GRPOAlgorithm
    from atomrl.algorithms.kl_controller import FixedKLController, apply_kl_penalty
    from atomrl.core.protocol import DataProto

    trainer = _force_on_policy_trainer(**{"algorithm.force_on_policy_ratio": False})
    trainer._use_ray_controller = False
    cfg = trainer.config
    cfg.policy.training_backend = "fsdp2"
    cfg.algorithm.name = "grpo"
    cfg.algorithm.adv_estimator = "remax"
    cfg.algorithm.use_kl_in_reward = True
    cfg.algorithm.grpo.kl_coeff = 0.1
    ids = torch.ones(3, 5, dtype=torch.long)
    mask = trainer._build_response_mask(ids, torch.ones_like(ids), [3, 1, 5])
    mask[1, 2] = 0
    logp = torch.full((3, 4), -1.0)
    batch = DataProto(
        tensors={
            "response_mask": mask,
            "old_log_probs": logp,
            "ref_log_probs": logp.clone(),
            "rewards": torch.tensor([1.0, 2.0, 3.0]),
        }
    )
    batch, _ = apply_kl_penalty(
        batch, kl_ctrl=FixedKLController(0.1), kl_penalty_type=cfg.algorithm.kl_penalty
    )
    assert batch["token_level_scores"].tolist() == [
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 2.0],
        [0.0] * 4,
    ]
    result = GRPOAlgorithm(cfg).compute_advantages(batch)
    assert result["advantages"].tolist() == [
        [0.0, 0.0, 1.0, 1.0],
        [2.0, 2.0, 0.0, 2.0],
        [0.0] * 4,
    ]


@pytest.mark.parametrize("level", ["token", "sequence"])
@pytest.mark.parametrize("last", [-1.5, -3.0])
def test_empty_responses_do_not_change_weight_metrics(level, last) -> None:
    from atomrl.algorithms.rollout_correction import compute_rollout_correction_weights

    # The first row has no valid tokens. The other keeps a non-unit weight or
    # is rejected by IcePop, which still counts as a real response.
    mask = torch.tensor([[0, 0], [0, 1]])
    ratios = torch.tensor([[0.0, -1.0], [0.0, -1.0 - last]])

    def compute(ratio, valid):
        return compute_rollout_correction_weights(
            ratio, valid, rollout_is=level, rollout_is_threshold="0.5_2.0"
        )

    weights, metrics = compute(ratios, mask)
    reference, expected = compute(ratios[1:], mask[1:])
    assert torch.equal(weights[1:], reference)
    assert torch.count_nonzero(weights[0]) == 0
    assert metrics == pytest.approx(expected)


def test_generation_metrics_survive_rejection():
    from atomrl.algorithms.rollout_correction import (
        RolloutCorrectionConfig,
        compute_rollout_correction_and_add_to_batch,
    )
    from atomrl.core.protocol import DataProto

    trainer = _force_on_policy_trainer()
    trainer.config.algorithm.force_on_policy_ratio = False
    trainer._critic_worker = None
    trainer._actor_dp_size = 1
    batch = DataProto(
        tensors={
            "attention_mask": torch.ones(1, 3),
            "response_mask": torch.ones(1, 2),
            "old_log_probs": torch.tensor([[-1.0, -1.0]]),
            "rollout_log_probs": torch.tensor([[-3.0, -3.0]]),
            "rewards": torch.ones(1),
        },
        meta={"response_lengths": [2]},
    )
    batch, _ = compute_rollout_correction_and_add_to_batch(
        batch, RolloutCorrectionConfig(rollout_rs="token_k1", rollout_rs_threshold="2")
    )
    assert not batch["response_mask"].any()
    metrics = {}
    trainer._add_verl_metrics(metrics, batch, {"gen": 1.0}, [1], [2])
    assert metrics["response_length/mean"] == 2
    assert metrics["prompt_length/mean"] == 1
    assert metrics["response/aborted_ratio"] == 0
    assert metrics["timing_per_token_ms/gen"] == 500
    assert not batch["response_mask"].any()


def test_generation_metrics_follow_balanced_rows() -> None:
    from atomrl.core.protocol import DataProto

    trainer = _force_on_policy_trainer()
    trainer._critic_worker = None
    trainer._actor_dp_size = 2
    prompt_lengths = [6, 6, 2, 2]
    response_lengths = [0, 0, 2, 2]
    batch = DataProto(
        tensors={
            "attention_mask": torch.tensor([[1] * 6] * 2 + [[1, 1, 1, 1, 0, 0]] * 2),
            # One generated response has no tokens left for the loss.
            "response_mask": torch.tensor([[0] * 5] * 3 + [[0, 1, 1, 0, 0]]),
            "rewards": torch.tensor([0.0, 0.0, 1.0, 1.0]),
        },
        meta={"response_lengths": response_lengths},
        ragged={
            "rollout_latency": [0.1, 0.2, 0.9, 0.3],
            "rollout_num_preempted": [0, 0, 3, 1],
        },
    )
    trainer._balance_rows_across_workers(batch, 2)
    assert batch.meta["response_lengths"] == [0, 2, 0, 2]
    metrics = {}
    trainer._add_verl_metrics(
        metrics, batch, {"gen": 1.0}, prompt_lengths, response_lengths
    )

    assert metrics["critic/rewards/mean"] == 1.0
    assert metrics["critic/score/mean"] == 1.0
    assert metrics["response/aborted_ratio"] == 0.5
    assert metrics["prompt_length/mean"] == 4.0
    assert metrics["timing_per_token_ms/gen"] == 250.0
    assert metrics["global_seqlen/max"] == 6.0
    assert metrics["timing_s/agent_loop/slowest/generate_sequences"] == 0.9
    assert metrics["timing_s/agent_loop/slowest/num_preempted"] == 3
    assert metrics["timing_s/agent_loop/slowest/prompt_length"] == 2
    assert batch["response_mask"].sum().item() == 2


@pytest.mark.parametrize("level", ["token", "sequence"])
def test_ess_for_uniform_small_weights(level):
    from atomrl.algorithms.rollout_correction import compute_rollout_correction_weights

    ratios = torch.full((3, 2), -20.0)
    _, metrics = compute_rollout_correction_weights(
        ratios, torch.ones_like(ratios), rollout_is=level
    )
    assert metrics["rollout_is_eff_sample_size"] == pytest.approx(1.0)


def _fsdp_mismatch(mask, log_ratios):
    from atomrl.workers.actor_worker import AtomActorWorker

    worker = object.__new__(AtomActorWorker)
    worker._pol_meta = {"batch_num_tokens": max(1, int(mask.sum()))}
    log_probs = torch.full_like(mask, -2.0)
    _, metrics = worker._policy_loss_fn(
        {"log_probs": log_probs},
        {
            "old_log_probs": log_probs,
            "rollout_log_probs": log_probs + log_ratios,
            "advantages": torch.ones(mask.shape[0]),
            "response_mask": mask,
        },
    )
    return {k: v for k, v in metrics.items() if k.startswith("mismatch_")}


def test_fsdp_mismatch_excludes_empty_rows_but_counts_unit_ratios() -> None:
    # One empty row and two valid ratios (2 and 1) give (1 + 0) / 2.
    mask = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    log_ratios = torch.tensor([[1.0, 1.0], [1.0, math.log(2)], [0.0, 0.0]])
    metrics = _fsdp_mismatch(mask, log_ratios)
    RLTrainer._finalize_mismatch_metrics(metrics)
    assert metrics["mismatch/chi2_seq"] == pytest.approx(0.5)
    assert metrics["mismatch/chi2_token"] == pytest.approx(1 / 3)


def test_fsdp_mismatch_ignores_a_padding_microbatch() -> None:
    real = _fsdp_mismatch(torch.ones(1, 1), math.log(2))
    pad = _fsdp_mismatch(torch.zeros(1, 1), math.log(2))
    # The worker averages each metric across micros before finalization.
    metrics = {k: (real[k] + pad[k]) / 2 for k in real}
    RLTrainer._finalize_mismatch_metrics(metrics)
    assert metrics["mismatch/chi2_seq"] == pytest.approx(1.0)
    assert metrics["mismatch/chi2_token"] == pytest.approx(1.0)


def test_fsdp_mismatch_omits_empty_batch() -> None:
    metrics = _fsdp_mismatch(torch.zeros(2, 3), math.log(2))
    assert metrics["mismatch_chi2_seq_sum"] == 0
    assert metrics["mismatch_seq_n"] == 0
    RLTrainer._finalize_mismatch_metrics(metrics)
    assert metrics == {}


def _rejection_trainer(ray, estimator, rollout):
    from atomrl.core.config import AtomRLConfig

    cfg = AtomRLConfig()
    cfg.num_training_steps = 1
    cfg.controller.ray.enabled = ray
    cfg.policy.training_backend = "megatron_native" if ray else "fsdp2"
    cfg.algorithm.name = "grpo"
    cfg.algorithm.adv_estimator = estimator
    cfg.algorithm.ppo.discount = 0.5
    cfg.algorithm.force_on_policy_ratio = False
    cfg.weight_sync.enabled = False
    rc = cfg.quantization.rollout_correction
    rc.rollout_rs = "token_k1"
    rc.rollout_rs_threshold = "2"
    trainer = RLTrainer(cfg)
    trainer._use_ray_controller = ray
    trainer._device = torch.device("cpu")
    trainer._log_gpu_mem = lambda *args: None
    trainer._actor_wg = SimpleNamespace(num_workers=1, execute_all_sync=lambda op: [])
    trainer._ray_use_atom = ray
    trainer._ray_vllm_engine = SimpleNamespace(sleep=lambda: None)
    trainer._actor_model = torch.nn.Identity()
    trainer._actor_dp_size = 1
    trainer._resume_step = 0
    trainer._rank = 0
    trainer._use_atom = False
    seq = torch.ones(1, 4, dtype=torch.long)
    old = torch.full((1, 3), -1.0)
    trainer._collect_rollout_batch = lambda *_: (
        seq,
        seq.clone(),
        [1],
        torch.ones(1),
        ["answer"],
        ["target"],
        rollout,
        {},
    )
    trainer._compute_log_probs_for_model = lambda *a, **kw: old
    trainer._compute_log_probs_with_worker_group = lambda *a, **kw: (old, None)
    return trainer


@pytest.mark.parametrize("ray", [True, False])
def test_finite_rejection_precedes_discounting_and_whitening(ray):
    from atomrl.algorithms.grpo import GRPOAlgorithm
    from atomrl.core.protocol import DataProto

    trainer = _rejection_trainer(
        ray, "reinforce_plus_plus", torch.tensor([[-1.0, -3.0, -1.0]])
    )
    cfg = trainer.config
    algo = GRPOAlgorithm(cfg)
    compact = DataProto(
        tensors={"response_mask": torch.ones(1, 2), "rewards": torch.ones(1)}
    )
    expected = algo.compute_advantages(compact)["advantages"]

    class Checked(Exception):
        pass

    def check(batch):
        out = algo.compute_advantages(batch)
        torch.testing.assert_close(out["advantages"][:, [0, 2]], expected)
        assert out["advantages"][0, 1] == 0
        assert out["response_mask"].tolist() == [[1, 0, 1]]
        assert out.meta["response_lengths"] == [3]
        raise Checked

    trainer._algorithm = SimpleNamespace(compute_advantages=check)
    with pytest.raises(Checked):
        trainer.train()


@pytest.mark.parametrize(
    "rollout, scores, returns",
    [
        ([-1.0, -1.0, -3.0], [0, 1, 0], [0.90, 0.95, 0]),
        ([-1.0, -3.0, -1.0], [0, 0, 1], [0.90, 0, 0.95]),
        ([-3.0, -3.0, -3.0], [0, 0, 0], [0, 0, 0]),
        ([-1.0, -1.0, -1.0], [0, 0, 1], [0.85, 0.90, 0.95]),
    ],
)
@pytest.mark.parametrize("estimator", ["remax", "reinforce_plus_plus"])
def test_scatter_uses_accepted_tokens_before_kl(rollout, scores, returns, estimator):
    from atomrl.algorithms.grpo import GRPOAlgorithm
    from atomrl.algorithms.kl_controller import FixedKLController

    trainer = _rejection_trainer(False, estimator, torch.tensor([rollout]))
    cfg = trainer.config
    cfg.algorithm.use_kl_in_reward = True
    cfg.algorithm.grpo.kl_coeff = 0.1
    cfg.algorithm.kl_penalty = "kl"
    trainer._kl_ctrl = FixedKLController(0.1)
    trainer._ref_model = torch.nn.Identity()
    trainer._compute_log_probs_for_model = lambda model, *a, **kw: torch.full(
        (1, 3), -1.5 if model is trainer._ref_model else -1.0
    )

    class Checked(Exception):
        pass

    def check(batch):
        out = GRPOAlgorithm(cfg).compute_advantages(batch)
        if estimator == "remax":
            torch.testing.assert_close(
                out["returns"], torch.tensor([returns], dtype=torch.float)
            )
        else:
            # Compact discounted rewards include a 0.05 KL penalty per token.
            mask = out["response_mask"].bool()
            n = int(mask.sum())
            expected = torch.zeros_like(out["advantages"])
            if n:
                compact = torch.tensor([0.1625, 0.425, 0.95][-n:])
                if n > 1:
                    compact = (compact - compact.mean()) / compact.std()
                expected[mask] = compact
            torch.testing.assert_close(out["advantages"], expected)
        assert out["token_level_scores"].tolist() == [scores]
        assert out.meta["response_lengths"] == [3]
        raise Checked

    trainer._algorithm = SimpleNamespace(compute_advantages=check)
    with pytest.raises(Checked):
        trainer.train()


def test_local_data_metrics_see_the_generation_before_training(monkeypatch):
    from atomrl.algorithms.grpo import GRPOAlgorithm
    from atomrl.trainer import metric_utils

    # The middle token is rejected; the metrics must still see all 3 tokens.
    trainer = _rejection_trainer(False, "grpo", torch.tensor([[-1.0, -3.0, -1.0]]))
    trainer.config.algorithm.grpo.num_generations = 1
    algo = GRPOAlgorithm(trainer.config)
    seen = []

    def advantages(batch):
        seen.append("advantages")
        return algo.compute_advantages(batch)

    class Checked(Exception):
        pass

    def data_metrics(batch, use_critic):
        assert seen == ["advantages"]
        assert batch["response_mask"].tolist() == [[1, 0, 1]]
        assert batch["response_length"].tolist() == [3.0]
        raise Checked

    trainer._algorithm = SimpleNamespace(compute_advantages=advantages)
    monkeypatch.setattr(metric_utils, "compute_data_metrics", data_metrics)
    with pytest.raises(Checked):
        trainer.train()


def test_the_local_step_reduces_its_metrics_over_the_ranks_keys() -> None:
    """The helper has a two-process test; this pins that the step calls it."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(RLTrainer.train)))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", None) == "_all_reduce_rank_metrics"
    ]
    assert len(calls) == 1
    (skip,) = calls[0].keywords
    assert skip.arg == "skip" and ast.literal_eval(skip.value) == ("entropy",)


@pytest.mark.parametrize("estimator", ["grpo", "dapo"])
def test_group_scores_after_kl_and_terminal_rejection(estimator):
    from atomrl.algorithms.grpo import GRPOAlgorithm
    from atomrl.algorithms.kl_controller import FixedKLController, apply_kl_penalty
    from atomrl.core.config import AtomRLConfig
    from atomrl.core.protocol import DataProto

    cfg = AtomRLConfig()
    cfg.algorithm.adv_estimator = estimator
    cfg.algorithm.grpo.num_generations = 2
    cfg.algorithm.dapo.num_generations = 2
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    batch = DataProto(
        tensors={
            "rewards": torch.tensor([1.0, -1.0]),
            "response_mask": mask,
            "old_log_probs": torch.full((2, 3), -1.0),
            "ref_log_probs": torch.full((2, 3), -1.5),
        },
        meta={"response_lengths": [3, 3]},
    )
    batch, _ = apply_kl_penalty(batch, FixedKLController(0.1))
    shaped = batch["rewards"].clone()
    algo = GRPOAlgorithm(cfg)
    actual = algo.compute_advantages(batch)
    expected = algo.compute_advantages(
        DataProto(
            tensors={"rewards": torch.tensor([0.9, -1.15]), "response_mask": mask},
            meta={"response_lengths": [3, 3]},
        )
    )
    torch.testing.assert_close(actual["advantages"], expected["advantages"])
    torch.testing.assert_close(actual["rewards"], shaped)


@pytest.mark.parametrize("estimator", ["grpo", "dapo"])
def test_a_fully_rejected_response_keeps_its_group_score_under_kl(estimator):
    from atomrl.algorithms.grpo import GRPOAlgorithm
    from atomrl.algorithms.kl_controller import FixedKLController, apply_kl_penalty
    from atomrl.core.config import AtomRLConfig
    from atomrl.core.protocol import DataProto

    cfg = AtomRLConfig()
    cfg.algorithm.adv_estimator = estimator
    cfg.algorithm.grpo.num_generations = 2
    cfg.algorithm.dapo.num_generations = 2
    # Response 0 lost every token to rejection; equal log-probs cost no KL.
    mask = torch.tensor([[0, 0, 0], [1, 1, 1]])
    batch = DataProto(
        tensors={
            "rewards": torch.tensor([1.0, 1.0]),
            "response_mask": mask,
            "old_log_probs": torch.full((2, 3), -1.0),
            "ref_log_probs": torch.full((2, 3), -1.0),
        },
        meta={"response_lengths": [3, 3]},
    )
    batch, _ = apply_kl_penalty(batch, FixedKLController(0.1))
    algo = GRPOAlgorithm(cfg)
    actual = algo.compute_advantages(batch)
    expected = algo.compute_advantages(
        DataProto(
            tensors={"rewards": torch.tensor([1.0, 1.0]), "response_mask": mask},
            meta={"response_lengths": [3, 3]},
        )
    )
    torch.testing.assert_close(actual["advantages"], expected["advantages"])


@pytest.mark.parametrize("kl", [False, True])
def test_gdpo_keeps_the_score_of_a_fully_rejected_response(kl):
    from atomrl.algorithms.grpo import GRPOAlgorithm
    from atomrl.algorithms.kl_controller import FixedKLController, apply_kl_penalty
    from atomrl.core.config import AtomRLConfig
    from atomrl.core.protocol import DataProto

    cfg = AtomRLConfig()
    cfg.algorithm.adv_estimator = "gdpo"
    cfg.algorithm.grpo.num_generations = 2
    # Groups scored [1, 1] and [1, 0]. Response 0 lost every token to
    # rejection; equal log-probs cost no KL.
    batch = DataProto(
        tensors={
            "rewards": torch.tensor([1.0, 1.0, 1.0, 0.0]),
            "response_mask": torch.tensor([[0, 0], [1, 1], [1, 1], [1, 1]]),
            "old_log_probs": torch.full((4, 2), -1.0),
            "ref_log_probs": torch.full((4, 2), -1.0),
        },
        meta={"response_lengths": [2] * 4},
    )
    if kl:
        batch, _ = apply_kl_penalty(batch, FixedKLController(0.1))
    advantages = GRPOAlgorithm(cfg).compute_advantages(batch)["advantages"]
    # Group one normalizes to [0, 0] and group two to [1, -1]. Whitening the
    # kept tokens [0, 0, 1, 1, -1, -1] (mean 0, sample std sqrt(0.8)) gives
    # 0 and +-sqrt(1.25). Scoring response 0 as 0 would make group one
    # [-1, 1] and give response 1 a positive advantage.
    a = math.sqrt(1.25)
    torch.testing.assert_close(
        advantages, torch.tensor([[0.0, 0.0], [0.0, 0.0], [a, a], [-a, -a]])
    )


def test_reward_kl_penalty_leaves_out_fully_rejected_responses():
    from atomrl.algorithms.kl_controller import AdaptiveKLController, apply_kl_penalty
    from atomrl.core.protocol import DataProto

    seen = []

    class Recording(AdaptiveKLController):
        def update(self, current_kl, n_steps):
            seen.append(current_kl)
            super().update(current_kl, n_steps)

    # Rejection emptied response 0; response 1 kept two tokens of KL 0.25.
    batch = DataProto(
        tensors={
            "rewards": torch.tensor([1.0, 0.0]),
            "response_mask": torch.tensor([[0, 0], [1, 1]]),
            "old_log_probs": torch.full((2, 2), -1.0),
            "ref_log_probs": torch.full((2, 2), -1.25),
        }
    )
    ctrl = Recording(0.1, target_kl=0.25, horizon=10)
    _, metrics = apply_kl_penalty(batch, ctrl)
    assert metrics["actor/reward_kl_penalty"] == pytest.approx(0.25)
    assert seen == [pytest.approx(0.25)]
    # At its target KL the adaptive coefficient stays where it was.
    assert ctrl.value == pytest.approx(0.1)

    # With every response rejected there is no KL: no update, no metric.
    seen.clear()
    batch.tensors["response_mask"] = torch.zeros(2, 2, dtype=torch.long)
    _, metrics = apply_kl_penalty(batch, ctrl)
    assert seen == []
    assert "actor/reward_kl_penalty" not in metrics
    assert ctrl.value == pytest.approx(0.1)


def test_data_metrics_keep_a_fully_rejected_responses_score_under_kl():
    from atomrl.algorithms.kl_controller import FixedKLController, apply_kl_penalty
    from atomrl.core.protocol import DataProto
    from atomrl.trainer.metric_utils import compute_data_metrics

    # Response 0, scored 1, lost every token to rejection. Response 1, scored
    # 0.5, pays a KL penalty of 0.1 * 0.5 at each of its two tokens.
    batch = DataProto(
        tensors={
            "attention_mask": torch.ones(2, 3),
            "rewards": torch.tensor([1.0, 0.5]),
            "response_mask": torch.tensor([[0, 0], [1, 1]]),
            "old_log_probs": torch.full((2, 2), -1.0),
            "ref_log_probs": torch.full((2, 2), -1.5),
        },
        meta={"response_lengths": [2, 2]},
    )
    batch, _ = apply_kl_penalty(batch, FixedKLController(0.1))
    view = rl_trainer._generation_metrics_batch(batch, [2, 2])
    metrics = compute_data_metrics(view, use_critic=False)
    assert metrics["critic/score/mean"] == pytest.approx((1.0 + 0.5) / 2)
    assert metrics["critic/score/max"] == pytest.approx(1.0)
    assert metrics["critic/rewards/mean"] == pytest.approx((1.0 + 0.4) / 2)
    assert metrics["critic/rewards/max"] == pytest.approx(1.0)
    assert batch["token_level_scores"].tolist() == [[0.0, 0.0], [0.0, 0.5]]


@pytest.mark.parametrize(
    "baselines, advantages",
    [
        (None, [[1.0, 0.0, 1.0], [0.0] * 3, [3.0, 3.0, 0.0]]),
        ([0.5, 1.0, 4.0], [[0.5, 0.0, 0.5], [0.0] * 3, [-1.0, -1.0, 0.0]]),
    ],
)
def test_remax_spreads_a_scalar_reward_over_the_accepted_tokens(baselines, advantages):
    from atomrl.algorithms.advantage_estimators import compute_remax_advantage
    from atomrl.core.config import AtomRLConfig
    from atomrl.core.protocol import DataProto

    # No KL in the reward. Row 0 lost its middle token, row 1 every token.
    tensors = {
        "rewards": torch.tensor([1.0, 2.0, 3.0]),
        "response_mask": torch.tensor([[1, 0, 1], [0, 0, 0], [1, 1, 0]]),
    }
    if baselines is not None:
        tensors["reward_baselines"] = torch.tensor(baselines)
    out = compute_remax_advantage(DataProto(tensors=tensors), AtomRLConfig())
    # Each accepted token returns its response's reward, less its baseline.
    assert out["returns"].tolist() == [[1.0, 0.0, 1.0], [0.0] * 3, [3.0, 3.0, 0.0]]
    assert out["advantages"].tolist() == advantages


def test_scalar_rewards_on_a_zero_width_mask_have_no_token_to_land_on():
    from atomrl.algorithms.advantage_estimators import (
        _scalar_rewards_to_token_rewards,
    )

    mask = torch.zeros(2, 0, dtype=torch.bool)
    out = _scalar_rewards_to_token_rewards(torch.tensor([1.0, 2.0]), mask)
    assert out.shape == (2, 0)


def test_group_scores_after_kl_on_token_level_rewards():
    from atomrl.algorithms.grpo import GRPOAlgorithm
    from atomrl.algorithms.kl_controller import FixedKLController, apply_kl_penalty
    from atomrl.core.config import AtomRLConfig
    from atomrl.core.protocol import DataProto

    cfg = AtomRLConfig()
    cfg.algorithm.adv_estimator = "rloo_vectorized"
    cfg.algorithm.grpo.num_generations = 2
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    batch = DataProto(
        tensors={
            # Token rewards carry no separate score; a rejected token's is dropped.
            "rewards": torch.tensor([[0.0, 1.0, 5.0], [0.0, 0.0, -1.0]]),
            "response_mask": mask,
            "old_log_probs": torch.full((2, 3), -1.0),
            "ref_log_probs": torch.full((2, 3), -1.5),
        },
        meta={"response_lengths": [3, 3]},
    )
    batch, _ = apply_kl_penalty(batch, FixedKLController(0.1))
    assert "sequence_scores" not in batch.tensors
    advantages = GRPOAlgorithm(cfg).compute_advantages(batch)["advantages"]
    # Each pays 0.05 of KL per accepted token: 1 - 0.1 = 0.9 and
    # -1 - 0.15 = -1.15. Leave-one-out with two responses gives +-2.05.
    torch.testing.assert_close(
        advantages, torch.tensor([[2.05, 2.05, 0.0], [-2.05, -2.05, -2.05]])
    )


def _reduce_rank_metrics(rank, init_method):
    from datetime import timedelta

    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=init_method,
        timeout=timedelta(seconds=20),
    )
    try:
        if rank == 0:
            metrics = {"a": 1.0, "x/max": 3.0, "x/min": 1.0, "only0": 5.0}
        else:
            # This rank's rows define fewer metrics, and in another order.
            metrics = {"x/min": 0.0, "entropy": 9.0, "a": 3.0, "x/max": 2.0}
        rl_trainer._all_reduce_rank_metrics(
            metrics, torch.device("cpu"), skip=("entropy",)
        )
        expected = {"a": 2.0, "x/max": 3.0, "x/min": 0.0, "only0": 5.0}
        if rank == 1:
            expected["entropy"] = 9.0
        assert metrics == expected

        from atomrl.core.protocol import DataProto
        from atomrl.trainer.metric_utils import compute_data_metrics

        # Rejection emptied every response on rank 1, which so defines no
        # advantage or return: the step takes rank 0's rather than a NaN.
        mask = torch.ones(1, 2) if rank == 0 else torch.zeros(1, 2)
        batch = DataProto(
            tensors={
                "response_mask": mask,
                "rewards": torch.ones(1),
                "advantages": torch.tensor([2.0]),
            }
        )
        data = compute_data_metrics(batch, use_critic=False)
        rl_trainer._all_reduce_rank_metrics(data, torch.device("cpu"))
        for stat in ("mean", "max", "min"):
            assert data[f"critic/advantages/{stat}"] == 2.0
            assert data[f"critic/returns/{stat}"] == 2.0
        # The next collective still pairs with its counterpart on every rank.
        t = torch.tensor([float(rank)])
        dist.all_reduce(t)
        assert t.item() == 1.0
    finally:
        dist.destroy_process_group()


def test_ranks_reduce_metrics_that_only_some_of_them_report(tmp_path):
    torch.multiprocessing.spawn(
        _reduce_rank_metrics,
        args=(f"file://{tmp_path / 'rendezvous'}",),
        nprocs=2,
        join=True,
    )
