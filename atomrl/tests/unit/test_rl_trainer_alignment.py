# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from __future__ import annotations

import inspect
import logging
import math
import sys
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


@pytest.mark.parametrize(
    ("backend", "rollout", "expected_mask"),
    [
        ("atom", "ray_http", 248077),
        # The non-Ray and fifo ATOM rollouts do not blank the padded tail.
        ("atom", "engine", 0),
        ("atom", "fifo", 0),
        ("vllm", "ray_http", 0),
        ("hf", "hf", 0),
    ],
)
def test_configure_tokenizer_propagates_sampled_logprob_vocab(
    monkeypatch: pytest.MonkeyPatch, backend: str, rollout: str, expected_mask: int
) -> None:
    from atomrl.engine.training import packing

    class Tokenizer:
        pad_token = None
        pad_token_id = None
        eos_token = "<eos>"
        eos_token_id = 1
        padding_side = "right"

        def __len__(self):
            return 248077

    trainer = object.__new__(RLTrainer)
    trainer._gen_backend = backend
    trainer.__dict__["_rollout_kind"] = rollout
    trainer.config = SimpleNamespace(
        policy=SimpleNamespace(training=SimpleNamespace(sampled_logprob_vocab_size=0))
    )
    monkeypatch.delenv("ATOMRL_TRAIN_VOCAB_MASK", raising=False)
    packing.reset_env_cache()
    try:
        trainer._configure_tokenizer(Tokenizer())

        assert trainer._tokenizer.pad_token == "<eos>"
        assert trainer._tokenizer.padding_side == "left"
        # The config field is what every Ray worker arms its mask from, so it
        # must carry the mask only for the backend whose rollout blanks the tail.
        assert (
            trainer.config.policy.training.sampled_logprob_vocab_size == expected_mask
        )
        assert packing._consistency_env() == (False, expected_mask)
        # Worker side: a ``BaseWorker`` built from the serialized config.
        packing.reset_env_cache()
        monkeypatch.delenv("ATOMRL_TRAIN_VOCAB_MASK", raising=False)
        from atomrl.workers.base_worker import BaseWorker

        class _Worker(BaseWorker):
            def init_model(self):
                pass

        _Worker(
            0,
            1,
            {
                "policy": {
                    "training": {
                        "sampled_logprob_vocab_size": (
                            trainer.config.policy.training.sampled_logprob_vocab_size
                        )
                    }
                }
            },
        )
        assert packing._consistency_env() == (False, expected_mask)
    finally:
        packing.reset_env_cache()


@pytest.mark.parametrize(
    ("backend", "rollout"),
    [("vllm", "ray_http"), ("hf", "hf"), ("atom", "engine"), ("atom", "fifo")],
)
def test_explicit_vocab_mask_is_refused_without_the_atom_ray_rollout(
    backend, rollout
) -> None:
    class Tokenizer:
        pad_token = "<pad>"
        padding_side = "right"

        def __len__(self):
            return 248077

    trainer = object.__new__(RLTrainer)
    trainer._gen_backend = backend
    trainer.__dict__["_rollout_kind"] = rollout
    trainer.config = SimpleNamespace(
        policy=SimpleNamespace(
            training=SimpleNamespace(sampled_logprob_vocab_size=248077)
        )
    )

    with pytest.raises(ValueError, match="ATOM Ray rollout"):
        trainer._configure_tokenizer(Tokenizer())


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


class _Ref:
    def __init__(self, value):
        self.value = value


@pytest.mark.parametrize("atom", [True, False])
def test_ipc_sync_frees_the_export_before_waking_the_kv_cache(
    monkeypatch, atom
) -> None:
    # The export's buckets and conversions land in the actors' allocator caches
    # after the first release. Held through ATOM's KV wake, they overcommitted
    # Qwen3-32B's devices: KFD evicted the actors' memory and RCCL deadlocked.
    from atomrl.core.config import WeightSyncConfig

    fake_ray = ModuleType("ray")
    fake_ray.wait = lambda pending, num_returns=1, timeout=None: (
        [pending[0]],
        pending[1:],
    )
    fake_ray.get = lambda ref: ref.value
    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    calls: list = []

    def recv(*a, **k):
        calls.append("recv")
        return _Ref([])

    def send(*a, **k):
        calls.append("send")
        # The sender gets the manager's TP and backend, not its own config's.
        assert (k["rollout_tp"], k["is_atom"]) == (2, atom)
        return [_Ref({"gather_s": 0.0})]

    server = SimpleNamespace(update_weights_from_ipc=SimpleNamespace(remote=recv))

    class _Trainer(RLTrainer):
        _releases_memory_for_rollout = False

    stub = object.__new__(_Trainer)
    stub.__dict__.update(
        _ray_rollout_mgr=SimpleNamespace(
            num_replicas=1, servers=[server], tensor_parallel_size=2
        ),
        _actor_wg=SimpleNamespace(num_workers=1, execute_all_async=send),
        _rollout_wg=None,
        _ray_use_atom=atom,
        _ray_use_vllm=not atom,
        _rollout_weight_version=0,
        _pending_rollout_weight_version=None,
        _joint_weight_sync_fail_stop=False,
        _ray_vllm_engine=SimpleNamespace(
            enable_sleep=True,
            wake=lambda tags=None: calls.append(("wake", tuple(tags or ()))),
        ),
        _ipc_endpoints_match_actors=lambda mgr: True,
        _release_actor_cached_memory=lambda before=None, release_runtime_caches=False: (
            calls.append(f"free:{before}")
        ),
        global_step=0,
        config=SimpleNamespace(
            weight_sync=WeightSyncConfig(),
            policy=SimpleNamespace(
                draft=SimpleNamespace(enabled=False),
                generation=SimpleNamespace(
                    vllm_cfg=SimpleNamespace(
                        update_weights_bucket_megabytes=512, use_shm=False
                    )
                ),
            ),
        ),
    )

    stub._sync_weights_ipc()

    assert calls == [
        "free:weights",
        ("wake", ("weights",)),
        "recv",
        "send",
        *(["free:kv_cache"] if atom else []),
        ("wake", ("kv_cache",)),
    ]


@pytest.mark.parametrize("use_vllm", [False, True], ids=["atom", "vllm"])
def test_ipc_pairs_a_tp2_rollout_with_twice_as_many_actors(use_vllm) -> None:
    # A colocated Qwen3-32B with ATOM TP2 (8 replicas, 16 TP1 actors) went down
    # the safetensors fallback: the gate treated ATOM as TP=1-only, though the
    # ATOM server fans each bucket out to its replica's GPUs itself.
    def gate(replicas, tp, workers):
        stub = SimpleNamespace(
            _actor_wg=SimpleNamespace(num_workers=workers), _ray_use_vllm=use_vllm
        )
        mgr = SimpleNamespace(num_replicas=replicas, tensor_parallel_size=tp)
        return RLTrainer._ipc_endpoints_match_actors(stub, mgr)

    assert gate(8, 2, 16)
    assert gate(16, 1, 16)
    assert not gate(4, 2, 16)
    assert not gate(8, 4, 16)


def test_ipc_sync_refuses_fp8_quantize_on_the_safetensors_fallback() -> None:
    """The fallback exports BF16 through disk and cannot honour fp8_quantize.

    Degrading silently here would ship the rollout un-quantized weights while the
    config said otherwise -- a train/rollout mismatch that shows up only as drift.
    """
    from atomrl.core.config import WeightSyncConfig

    stub = SimpleNamespace(
        _ray_rollout_mgr=SimpleNamespace(num_replicas=4, servers=[]),
        _actor_wg=SimpleNamespace(num_workers=8),
        _ray_use_atom=False,
        _rollout_wg=SimpleNamespace(),  # separated -> fallback
        _ray_vllm_engine=SimpleNamespace(enable_sleep=False),
        config=SimpleNamespace(
            weight_sync=WeightSyncConfig(fp8_quantize=True),
            policy=SimpleNamespace(draft=SimpleNamespace(enabled=False)),
        ),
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


def _sync_tis_trainer(*, calculate_log_probs: bool = True) -> RLTrainer:
    from atomrl.core.config import AtomRLConfig

    cfg = AtomRLConfig()
    cfg.controller.ray.enabled = True
    cfg.policy.training_backend = "fsdp2"
    cfg.policy.generation_backend = "atom"
    cfg.policy.generation.atom_cfg.transport = "ray_http"
    cfg.policy.generation.vllm_cfg.calculate_log_probs = calculate_log_probs
    cfg.quantization.rollout_correction.rollout_is = "token"
    trainer = object.__new__(RLTrainer)
    trainer.config = cfg
    trainer._use_ray_controller = True
    return trainer


def test_sync_tis_accepts_ray_rollout_log_probs() -> None:
    trainer = _sync_tis_trainer()
    refuse_unhonoured(trainer.config, trainer._trainer_path)


def test_sync_tis_refuses_missing_rollout_log_probs() -> None:
    trainer = _sync_tis_trainer(calculate_log_probs=False)
    with pytest.raises(ValueError, match="calculate_log_probs"):
        refuse_unhonoured(trainer.config, trainer._trainer_path)


def test_mismatch_guard_allows_missing_metric_and_boundary() -> None:
    config = SimpleNamespace(mismatch_abs_diff_abort=0.02)
    RLTrainer._enforce_mismatch_guard({}, config)
    RLTrainer._enforce_mismatch_guard({"mismatch/abs_diff": 0.02}, config)


@pytest.mark.parametrize("value", [0.020001, float("nan"), float("inf")])
def test_mismatch_guard_rejects_threshold_and_nonfinite(value) -> None:
    config = SimpleNamespace(mismatch_abs_diff_abort=0.02)
    with pytest.raises(RuntimeError, match="mismatch/abs_diff"):
        RLTrainer._enforce_mismatch_guard({"mismatch/abs_diff": value}, config)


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
    trainer._add_verl_metrics({}, SimpleNamespace(meta={}), {}, [], [])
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
    ("mode", "backend"),
    [
        ("sequence", "megatron_native"),
        ("token", "megatron_native"),
        ("bypass", "megatron_native"),
        ("force", "megatron_native"),
        ("sequence", "Megatron_Native"),
        ("bypass", "Megatron-Native"),
    ],
)
def test_native_masks_bad_rollout_before_is_and_token_count(mode, backend) -> None:
    from atomrl.algorithms.rollout_correction import rollout_is_weights

    trainer = _force_on_policy_trainer()
    trainer.config.policy.training_backend = backend
    trainer.config.policy.training.megatron_cfg.mask_nonfinite_rollout_logprobs = True
    mask = torch.tensor([[0, 1, 1, 1]])
    rollout = torch.tensor([[float("inf"), -2.0, float("nan"), -3.0]])
    old = torch.tensor([[0.0, -2.0, -1.0, -3.0]])
    if mode == "bypass":
        old = rollout
    elif mode == "force":
        old = None
    kept, old_lp, rollout_lp, metrics = trainer._mask_nonfinite_rollout_logprobs(
        mask, old, rollout
    )
    assert mask.tolist() == [[0, 1, 1, 1]]  # the caller's mask is not changed
    assert kept.tolist() == [[0, 1, 0, 1]]
    assert torch.isfinite(rollout_lp).all()
    assert metrics == {
        "rollout_corr/nonfinite_rollout_logprob_frac": pytest.approx(1 / 3)
    }
    if mode == "bypass":
        assert old_lp is rollout_lp
    else:
        assert old_lp is old
    batch = trainer._rollout_batch_tensors(
        sequences=torch.ones(1, 5, dtype=torch.long),
        seq_mask=torch.ones(1, 5),
        prompt_lengths=[2],
        response_mask=kept,
        old_log_probs=old_lp,
        ref_log_probs=None,
        rewards=torch.ones(1),
        rollout_lp=rollout_lp,
        rollout_ragged={},
    )
    updated = batch["response_mask"]
    assert updated is kept
    assert torch.isfinite(batch["rollout_log_probs"]).all()
    if old is not None:
        ratio = batch["old_log_probs"] - batch["rollout_log_probs"]
        weights, _ = rollout_is_weights(
            ratio, updated, "sequence" if mode == "sequence" else "token"
        )
        assert weights.tolist() == [[0, 1, 0, 1]]


@pytest.mark.parametrize(
    ("backend", "on"), [("fsdp2", True), ("megatron_native", False)]
)
def test_rollout_log_probs_are_left_alone_without_native_masking(backend, on):
    trainer = _force_on_policy_trainer()
    trainer.config.policy.training_backend = backend
    trainer.config.policy.training.megatron_cfg.mask_nonfinite_rollout_logprobs = on
    mask = torch.tensor([[1, 1]])
    rollout = torch.tensor([[float("nan"), -1.0]])
    kept, old_lp, rollout_lp, metrics = trainer._mask_nonfinite_rollout_logprobs(
        mask, rollout, rollout
    )
    assert (kept, old_lp, rollout_lp, metrics) == (mask, rollout, rollout, {})
    assert kept is mask and old_lp is rollout and rollout_lp is rollout


@pytest.mark.parametrize(
    "separate, release, backend, expected",
    [
        (False, True, "megatron_native", ["free_cached_memory", "create"]),
        (True, True, "megatron_native", ["create"]),
        (False, False, "megatron_native", ["create"]),
        (False, True, "fsdp2", ["create"]),
    ],
)
def test_vllm_reclaims_released_colocated_gradients_before_create(
    monkeypatch, separate, release, backend, expected
):
    from atomrl.engine.inference import vllm_ray_server

    events = []
    trainer = _force_on_policy_trainer()
    trainer.config.policy.training_backend = backend
    trainer.config.policy.training.megatron_cfg.release_grads_between_updates = release
    trainer._actor_wg = SimpleNamespace(
        execute_all_sync=lambda op, **k: events.append(op) or [{}]
    )
    trainer._rollout_wg = object() if separate else None
    trainer._ray_use_atom = False

    class Created(Exception):
        pass

    class Manager:
        def __init__(self, group, *args, **kwargs):
            assert group is (trainer._rollout_wg if separate else trainer._actor_wg)

        def create(self):
            events.append("create")
            raise Created

    monkeypatch.setattr(vllm_ray_server, "VLLMReplicaManager", Manager)
    with pytest.raises(Created):
        trainer._setup_ray_vllm_rollout(
            "model", trainer.config.policy.generation.vllm_cfg
        )
    assert events == expected


@pytest.mark.parametrize("trainer", ["async", "opd", "spec_distill"])
@pytest.mark.parametrize(
    "field",
    [
        "reference_weights_on_cpu",
        "release_grads_between_updates",
        "skip_nonfinite_grad",
        "mask_nonfinite_rollout_logprobs",
        "ddp_bucket_size",
        "overlap_grad_reduce",
        "apply_rope_fusion",
        "bias_activation_fusion",
    ],
)
def test_native_override_is_not_ignored_by_other_trainers(trainer, field):
    from atomrl.core.config import AtomRLConfig
    from atomrl.trainer.option_paths import TrainerPath, check_setup

    cfg = AtomRLConfig()
    cfg.policy.training_backend = "megatron_native"
    setattr(
        cfg.policy.training.megatron_cfg,
        field,
        1024 if field == "ddp_bucket_size" else True,
    )
    if field == "ddp_bucket_size":
        cfg.policy.training.megatron_cfg.overlap_grad_reduce = True
    if field == "mask_nonfinite_rollout_logprobs":
        cfg.policy.generation.vllm_cfg.calculate_log_probs = True
    with pytest.raises(ValueError, match=field):
        check_setup(cfg, TrainerPath(trainer))
    check_setup(cfg, TrainerPath("rl", megatron_native=True, rollout="ray_http"))


def test_ddp_bucket_size_is_refused_without_overlap_grad_reduce():
    """megatron-core's DistributedDataParallel sets bucket_size to None when
    overlap_grad_reduce is off, so the option alone would do nothing."""
    from atomrl.core.config import AtomRLConfig
    from atomrl.trainer.option_paths import TrainerPath, check_setup

    cfg = AtomRLConfig()
    cfg.policy.training_backend = "megatron_native"
    cfg.policy.training.megatron_cfg.ddp_bucket_size = 1024
    path = TrainerPath("rl", megatron_native=True, rollout="ray_http")
    with pytest.raises(ValueError, match="overlap_grad_reduce"):
        check_setup(cfg, path)
    cfg.policy.training.megatron_cfg.overlap_grad_reduce = True
    check_setup(cfg, path)


@pytest.mark.parametrize(
    ("given", "spelled", "generation"),
    [
        ("Megatron_Native", "megatron_native", "vllm"),
        ("megatron-native", "megatron_native", "vllm"),
        ("FSDP2", "fsdp2", "vllm"),
        ("fsdp", "fsdp2", "vllm"),
        ("FSDP", "fsdp2", "vllm"),
        ("megatron_native", "megatron_native", "VLLM"),
    ],
)
def test_the_training_backend_is_spelled_one_way(given, spelled, generation):
    from dataclasses import replace

    from atomrl.algorithms.score_centering import validate_score_centering
    from atomrl.core.config import AtomRLConfig, PolicyConfig, ScoreCenteringConfig
    from atomrl.core.types import TrainingBackend

    assert PolicyConfig(training_backend=given).training_backend == spelled
    assert PolicyConfig(generation_backend=generation).generation_backend == "vllm"
    assert (
        PolicyConfig(training_backend=TrainingBackend.MEGATRON_NATIVE).training_backend
        == "megatron_native"
    )
    cfg = AtomRLConfig()
    cfg.algorithm.name = "dapo"
    cfg.policy.generation_backend = "vllm"
    cfg.policy.generation.vllm_cfg.calculate_log_probs = True
    cfg.policy.generation.vllm_cfg.transport = "ray_http"
    cfg.controller.ray.enabled = True
    cfg.algorithm.score_centering = ScoreCenteringConfig(enabled=True)
    cfg.policy = replace(
        cfg.policy, training_backend=given, generation_backend=generation
    )
    validate_score_centering(cfg)


def test_rollout_log_prob_masking_is_refused_with_score_centering():
    from atomrl.core.config import AtomRLConfig, ScoreCenteringConfig
    from atomrl.trainer.option_paths import TrainerPath, check_setup

    cfg = AtomRLConfig()
    cfg.policy.training_backend = "megatron_native"
    cfg.controller.ray.enabled = True
    cfg.policy.training.megatron_cfg.mask_nonfinite_rollout_logprobs = True
    cfg.policy.generation.vllm_cfg.calculate_log_probs = True
    path = TrainerPath("rl", megatron_native=True, rollout="ray_http")
    check_setup(cfg, path)
    cfg.algorithm.score_centering = ScoreCenteringConfig(enabled=True)
    with pytest.raises(ValueError, match="score_centering.enabled=false"):
        check_setup(cfg, path)


def test_rollout_log_prob_masking_is_refused_without_rollout_log_probs():
    """Only the ray_http rollout with calculate_log_probs returns rollout
    log-probs; without them the option alone would mask nothing."""
    from atomrl.core.config import AtomRLConfig
    from atomrl.trainer.option_paths import TrainerPath, check_setup

    cfg = AtomRLConfig()
    cfg.policy.training_backend = "megatron_native"
    cfg.controller.ray.enabled = True
    cfg.policy.training.megatron_cfg.mask_nonfinite_rollout_logprobs = True
    path = TrainerPath("rl", megatron_native=True, rollout="ray_http")
    with pytest.raises(ValueError, match="calculate_log_probs=true"):
        check_setup(cfg, path)
    cfg.policy.generation.vllm_cfg.calculate_log_probs = True
    check_setup(cfg, path)
    fifo = TrainerPath("rl", megatron_native=True, rollout="fifo")
    with pytest.raises(ValueError, match="transport=ray_http"):
        check_setup(cfg, fifo)


def test_cpu_reference_requires_in_actor_placement():
    from atomrl.core.config import AtomRLConfig
    from atomrl.trainer.option_paths import TrainerPath, check_setup

    cfg = AtomRLConfig()
    cfg.policy.training_backend = "megatron_native"
    cfg.controller.ray.enabled = True
    cfg.algorithm.grpo.kl_coeff = 0.1
    cfg.policy.training.megatron_cfg.reference_weights_on_cpu = True
    path = TrainerPath("rl", megatron_native=True, rollout="ray_http")
    with pytest.raises(ValueError, match="ref_in_actor"):
        check_setup(cfg, path)
    cfg.controller.ray.ref_in_actor = True
    check_setup(cfg, path)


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
    ("rollout_lp", "has_complete"),
    # A step without rollout log-probs is not marked complete.
    [(torch.zeros(1), True), (None, False)],
)
@pytest.mark.parametrize("in_loss_rollout_is", [{"rollout_is": "token"}, None])
def test_the_ray_step_marks_complete_rollout_log_probs_for_the_loss(
    rollout_lp, has_complete, in_loss_rollout_is
) -> None:
    """The marker says whether the step has rollout log-probs, and in-loss
    settings, when there are any, carry the same marker without being changed."""
    trainer = object.__new__(RLTrainer)
    trainer._in_loss_rollout_is = in_loss_rollout_is
    before = None if in_loss_rollout_is is None else dict(in_loss_rollout_is)
    expected = {"has_complete_rollout_log_probs": has_complete}
    if in_loss_rollout_is is not None:
        expected["in_loss_rollout_is"] = {
            "rollout_is": "token",
            "has_complete_rollout_log_probs": has_complete,
        }
    assert trainer._rollout_log_prob_meta(rollout_lp) == expected
    # The trainer's own settings are not changed.
    assert trainer._in_loss_rollout_is == before


def test_the_ray_step_masks_rollout_log_probs_and_reports_the_fraction() -> None:
    """The helper's tests call it directly; this pins where the step uses it."""
    source = inspect.getsource(RLTrainer._train_with_ray_controller)
    mask = source.index("self._mask_nonfinite_rollout_logprobs(")
    assert mask < source.index("self._rollout_batch_tensors(")
    assert "metrics.update(nonfinite_metrics)" in source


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


def _ray_log_prob_trainer(results, use_atom=True) -> RLTrainer:
    """A Ray rollout with calculate_log_probs on whose engine returns *results*."""
    trainer = _trainer_with_policy(max_prompt_length=6, max_total_sequence_length=16)
    trainer.config.policy.generation.vllm_cfg.calculate_log_probs = True
    trainer._ray_use_atom = use_atom
    trainer._ray_vllm_engine = SimpleNamespace(
        is_sleeping=False, generate_tokens=lambda ids, sampling_params: results
    )
    trainer._ray_rollout_prompt_ids = lambda _prompts: [[1, 2, 3]]
    trainer._tokenizer = SimpleNamespace(pad_token_id=0)
    trainer._device = torch.device("cpu")
    return trainer


@pytest.mark.parametrize("sampling_params", [None, {"logprobs": 0}])
def test_rollout_log_probs_land_after_the_prompt(sampling_params) -> None:
    """Params that ask for log-probs: the training rollout's own (None), or a
    request with ``logprobs``."""
    results = [
        {"prompt_token_ids": [1, 2, 3], "token_ids": [7, 8], "logprobs": [-0.5, -1.5]}
    ]
    _, _, _, log_probs, _ = _ray_log_prob_trainer(results)._rollout_with_ray_vllm(
        ["q"], 1, sampling_params=sampling_params
    )
    assert log_probs.tolist() == [[0.0, 0.0, -0.5, -1.5]]


def test_an_empty_response_needs_no_log_probs() -> None:
    results = [{"prompt_token_ids": [1, 2, 3], "token_ids": [], "logprobs": None}]
    _, _, _, log_probs, _ = _ray_log_prob_trainer(results)._rollout_with_ray_vllm(
        ["q"], 1
    )
    assert log_probs.tolist() == [[0.0, 0.0]]


@pytest.mark.parametrize(
    ("use_atom", "logprobs", "match"),
    [
        (True, None, "ATOM rollout returned no log-probs"),
        (True, [-0.5], "ATOM rollout returned 1 log-probs"),
        (False, None, "vLLM rollout returned no log-probs"),
    ],
)
def test_missing_rollout_log_probs_are_refused_not_zeroed(
    use_atom, logprobs, match
) -> None:
    """Zeros would read as probability 1 in TIS and in the rollout/trainer
    comparison, on either rollout engine."""
    results = [
        {"prompt_token_ids": [1, 2, 3], "token_ids": [7, 8], "logprobs": logprobs}
    ]
    trainer = _ray_log_prob_trainer(results, use_atom=use_atom)
    with pytest.raises(RuntimeError, match=f"{match} for 2 response tokens"):
        trainer._rollout_with_ray_vllm(["q"], 1, sampling_params={"logprobs": 0})


def test_requests_without_logprobs_do_not_expect_them() -> None:
    """Validation passes its own sampling params without "logprobs"; the
    rollout returns none."""
    results = [{"prompt_token_ids": [1, 2, 3], "token_ids": [7, 8]}]
    _, _, _, log_probs, _ = _ray_log_prob_trainer(results)._rollout_with_ray_vllm(
        ["q"], 1, sampling_params={"temperature": 1.0, "top_p": 0.7}
    )
    assert log_probs is None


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


@pytest.mark.parametrize("backend", ["rdma", "shared_folder"])
@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("generation_backend", ["atom", "ATOM"])
def test_ray_setup_rejects_atom_trainer_fp8_off_cuda_ipc_before_any_sync(
    backend, legacy, generation_backend
) -> None:
    # check_setup is the one check: setup() runs it before the Ray rollout
    # exists, so no weight sync repeats it. On the Ray HTTP rollout ATOM takes
    # trainer-quantized FP8 only as a checkpoint-format sync over CUDA IPC.
    from atomrl.core.config import WeightSyncConfig

    trainer = _force_on_policy_trainer(**{"algorithm.force_on_policy_ratio": False})
    trainer.config.policy.generation_backend = generation_backend
    options = (
        {"fp8_quantize": True} if legacy else {"fp8_quantization_location": "trainer"}
    )
    trainer.config.weight_sync = WeightSyncConfig(backend=backend, **options)
    trainer._setup_ray_controller = lambda: pytest.fail("Ray setup started")
    with pytest.raises(ValueError, match="checkpoint's format only: it goes over"):
        trainer.setup()


@pytest.mark.parametrize(
    ("dp", "override", "separated", "reject"),
    [
        (2, None, False, True),
        (1, 2, False, True),
        (2, 1, False, False),
        (2, None, True, False),
    ],
)
def test_atom_colocated_dp_after_engine_overrides(
    monkeypatch, dp, override, separated, reject
):
    from atomrl.engine.inference.atom_ray_server import ATOMReplicaManager

    trainer = _force_on_policy_trainer()
    trainer._actor_wg = SimpleNamespace(num_workers=4)
    trainer._rollout_wg = SimpleNamespace(num_workers=4) if separated else None
    gen = trainer.config.policy.generation
    gen.atom_cfg.data_parallel_size = dp
    if override is not None:
        gen.atom_cfg.engine_kwargs = {"data_parallel_size": override}

    class CreatingReplicas(Exception):
        pass

    def create(manager):
        assert manager.data_parallel_size == (override or dp)
        raise CreatingReplicas

    monkeypatch.setattr(ATOMReplicaManager, "create", create)
    expected = (
        pytest.raises(ValueError, match="data_parallel_size")
        if reject
        else pytest.raises(CreatingReplicas)
    )
    with expected:
        trainer._setup_ray_atom_rollout("model", gen.vllm_cfg, gen.atom_cfg)


@pytest.mark.parametrize("enabled", [True, False])
def test_atom_rdma_weight_group_only_when_weight_sync_is_enabled(
    monkeypatch, enabled
) -> None:
    """With weight sync disabled the replicas keep their original weights, so
    setup builds no RDMA weight group (and runs no RDMA preflight)."""
    from atomrl.engine.inference import atom_ray_server, vllm_http_engine

    trainer = _force_on_policy_trainer()
    trainer._actor_wg = SimpleNamespace(num_workers=2)
    trainer._rollout_wg = None
    cfg = trainer.config
    cfg.weight_sync.enabled = enabled
    cfg.weight_sync.backend = "rdma"
    cfg.weight_sync.rdma.hca = "=ionic_1:1"
    cfg.weight_sync.rdma.interface = "ens3"
    groups: list[str] = []

    class _Manager:
        num_replicas = 1

        def __init__(self, *args, **kwargs) -> None:
            pass

        def create(self) -> None:
            pass

        def init_rdma_weight_group(self, actor_wg, **kwargs) -> None:
            groups.append(kwargs["group_name"])

        def assert_workers_can_sleep(self, level) -> None:
            pass

    monkeypatch.setattr(atom_ray_server, "ATOMReplicaManager", _Manager)
    monkeypatch.setattr(vllm_http_engine, "VLLMHttpEngine", lambda *a, **k: object())
    gen = cfg.policy.generation
    trainer._setup_ray_atom_rollout("model", gen.vllm_cfg, gen.atom_cfg)
    assert len(groups) == int(enabled)


@pytest.mark.parametrize("path", ["fifo", "engine", "ray_http"])
@pytest.mark.parametrize("legacy", [True, False])
def test_atom_sync_refuses_trainer_fp8_at_setup(path, legacy):
    from atomrl.core.config import WeightSyncConfig

    trainer = _force_on_policy_trainer(**{"algorithm.force_on_policy_ratio": False})
    trainer.config.policy.generation_backend = "atom"
    trainer.config.policy.generation.atom_cfg.transport = path
    trainer._use_ray_controller = path != "engine"
    cfg = trainer.config
    cfg.weight_sync = WeightSyncConfig(
        fp8_quantize=legacy, fp8_quantization_location=None if legacy else "trainer"
    )
    if path == "ray_http":
        # There ATOM takes it in its checkpoint's format, over CUDA IPC only.
        check_setup(cfg, trainer._trainer_path)
        cfg.weight_sync.backend = "rdma"
        refusal = "checkpoint's format only: it goes over colocated CUDA IPC"
    else:
        refusal = "trainer-side FP8 quantization only on RLTrainer's Ray HTTP"
    with pytest.raises(ValueError, match=refusal):
        check_setup(cfg, trainer._trainer_path)
    cfg.weight_sync.backend = "auto"
    cfg.weight_sync.enabled = False
    cfg.policy.generation.vllm_cfg.sleep_level = 1
    check_setup(cfg, trainer._trainer_path)
    cfg.weight_sync = WeightSyncConfig(fp8_quantization_location="inference")
    check_setup(cfg, trainer._trainer_path)
    cfg.policy.generation_backend = "vllm"
    cfg.weight_sync.fp8_quantization_location = "trainer"
    check_setup(cfg, trainer._trainer_path)


@pytest.mark.parametrize("role", ["actor", "actor+ref", "atom"])
def test_explicit_rdma_launch_overrides_inherited_network(role):
    from atomrl.insight.api.launch import LaunchPatch, WorkerSpec, apply_patch

    trainer = _force_on_policy_trainer()
    cfg = trainer.config.weight_sync
    cfg.rdma.interface = "ens3"
    cfg.rdma.hca = "=ionic_1:1"
    cfg.rdma.gid_index = 4
    cfg.rdma.gdr_mode = "required"
    hook = SimpleNamespace(
        prepare_worker=lambda spec: LaunchPatch(env={"KEEP": "ok"}, graceful_exit_s=3)
    )
    trainer.launch_hook = hook
    inherited = {"NCCL_IB_HCA": "mlx5_0", "NCCL_IB_DISABLE": "1"}
    spec = WorkerSpec(role=role, rank=0, env=inherited)
    assert trainer._weight_sync_launch_hook() is hook
    cfg.backend = "rdma"
    patch = trainer._weight_sync_launch_hook().prepare_worker(spec)
    assert patch.graceful_exit_s == 3
    assert apply_patch({"env_vars": inherited}, patch)["env_vars"] == {
        "NCCL_IB_DISABLE": "0",
        "NCCL_IB_HCA": "=ionic_1:1",
        "NCCL_SOCKET_IFNAME": "ens3",
        "NCCL_IB_GID_INDEX": "4",
        "NCCL_NET_GDR_LEVEL": "PHB",
        "KEEP": "ok",
    }


@pytest.mark.parametrize("role", ["actor", "actor+ref", "atom"])
def test_explicit_rdma_reaches_worker_launch(monkeypatch, role):
    from atomrl.engine.inference import atom_ray_server
    from atomrl.insight.api.launch import WorkerSpec, apply_patch

    trainer = _force_on_policy_trainer()
    trainer._use_atom = True
    cfg = trainer.config
    cfg.policy.generation_backend = "atom"
    cfg.algorithm.name = "grpo"
    cfg.algorithm.grpo.kl_coeff = 0.1
    cfg.controller.ray.fuse_actor_ref = role == "actor+ref"
    cfg.controller.ray.ref_in_actor = False
    cfg.weight_sync.backend = "rdma"
    cfg.weight_sync.rdma.hca = "=ionic_1:1"
    cfg.weight_sync.rdma.interface = "ens3"
    cfg.weight_sync.rdma.gid_index = 4
    cfg.weight_sync.rdma.gdr_mode = "required"
    inherited = {"NCCL_IB_HCA": "mlx5_0", "NCCL_IB_DISABLE": "1"}
    for key, value in trainer._rdma_env().items():
        monkeypatch.setenv(key, inherited.get(key, value))

    class ReachedWorker(Exception):
        pass

    def launch(*args, **kwargs):
        assert kwargs.get("role", "atom") == role
        patch = kwargs["launch_hook"].prepare_worker(
            WorkerSpec(role=role, rank=0, env=inherited)
        )
        actual = apply_patch({"env_vars": inherited}, patch)["env_vars"]
        assert actual["NCCL_IB_HCA"] == "=ionic_1:1"
        assert actual["NCCL_IB_DISABLE"] == "0"
        assert actual["NCCL_IB_GID_INDEX"] == "4"
        assert actual["NCCL_SOCKET_IFNAME"] == "ens3"
        assert actual["NCCL_NET_GDR_LEVEL"] == "PHB"
        raise ReachedWorker

    cluster = SimpleNamespace(init=lambda: None, create_pool=lambda *a, **kw: object())
    monkeypatch.setattr(rl_trainer, "RayCluster", lambda _: cluster)
    monkeypatch.setattr(rl_trainer, "RayWorkerGroup", launch)
    monkeypatch.setattr(rl_trainer, "create_fused_worker_cls", lambda *a, **kw: object)
    monkeypatch.setattr(atom_ray_server, "ATOMReplicaManager", launch)

    class _Tokenizer:
        pad_token = "<pad>"
        eos_token = "<eos>"
        padding_side = "left"

        def __len__(self):
            return 8

    # The controller reads the tokenizer's vocabulary before it launches the
    # workers (they inherit the scoring mask through the environment).
    import transformers

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda *a, **kw: _Tokenizer(),
    )
    with pytest.raises(ReachedWorker):
        if role == "atom":
            trainer._actor_wg = object()
            gen = cfg.policy.generation
            trainer._setup_ray_atom_rollout("model", gen.vllm_cfg, gen.atom_cfg)
        else:
            trainer._setup_ray_controller()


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


def test_disabled_atom_sync_only_wakes_kv_and_skips_resume_export():
    trainer = _force_on_policy_trainer(**{"algorithm.force_on_policy_ratio": False})
    cfg = trainer.config
    cfg.policy.generation_backend = "atom"
    cfg.weight_sync.enabled = False
    cfg.weight_sync.backend = "shared_folder"
    cfg.weight_sync.fp8_quantization_location = "trainer"
    vcfg = cfg.policy.generation.vllm_cfg
    vcfg.enable_sleep_mode = True
    vcfg.sleep_level = 1
    check_setup(cfg, trainer._trainer_path)
    events = []
    trainer._actor_wg = SimpleNamespace(num_workers=2)
    trainer._ray_rollout_mgr = SimpleNamespace(num_replicas=1, tensor_parallel_size=2)
    trainer._ray_use_atom = True
    trainer._ray_vllm_engine = SimpleNamespace(
        is_sleeping=False, wake=lambda tags: events.append(tags)
    )
    trainer._sync_weights_safetensors = lambda *args: pytest.fail("unexpected export")
    trainer._release_actor_cached_memory = (
        lambda before=None, release_runtime_caches=False: events.append(before)
    )
    trainer._sync_weights_ipc()
    assert events == []
    trainer._ray_vllm_engine.is_sleeping = True
    trainer._sync_weights_ipc()
    assert events == ["kv_cache", ["kv_cache"]]


@pytest.mark.parametrize(
    "separated, release, expected",
    [
        (False, True, ["free_cached_memory+caches", "wake:kv_cache"]),
        (False, False, ["free_cached_memory", "wake:kv_cache"]),
        (True, True, ["wake:kv_cache"]),
    ],
)
def test_disabled_atom_sync_releases_like_main_before_the_kv_wake(
    separated, release, expected
) -> None:
    """With weight sync disabled, a sleeping ATOM rollout wakes only its KV
    cache. A colocated one first gets the actors' cached memory, and with
    release_grads_between_updates also their runtime caches. A rollout on its
    own workers wakes into its own memory, so the actors release nothing."""
    from atomrl.core.config import AtomRLConfig

    events: list[str] = []

    class _ActorWG:
        num_workers = 2

        def execute_all_sync(self, name, *args, **kwargs):
            caches = "+caches" if kwargs.get("release_runtime_caches") else ""
            events.append(name + caches)
            return [{}, {}]

    cfg = AtomRLConfig()
    cfg.policy.training_backend = "megatron_native"
    cfg.policy.training.megatron_cfg.release_grads_between_updates = release
    cfg.weight_sync.enabled = False
    trainer = object.__new__(RLTrainer)
    trainer.config = cfg
    trainer._actor_wg = _ActorWG()
    trainer._rollout_wg = object() if separated else None
    trainer._ray_rollout_mgr = object()
    trainer._ray_use_atom = True
    trainer._ray_vllm_engine = SimpleNamespace(
        is_sleeping=True, wake=lambda tags: events.append("wake:" + ",".join(tags))
    )
    trainer._sync_weights_ipc()
    assert events == expected


def test_disabled_atom_sync_refuses_weight_release_before_loading():
    trainer = _force_on_policy_trainer(**{"algorithm.force_on_policy_ratio": False})
    cfg = trainer.config
    cfg.policy.generation_backend = "atom"
    cfg.weight_sync.enabled = False
    vcfg = cfg.policy.generation.vllm_cfg
    vcfg.enable_sleep_mode = True
    vcfg.sleep_level = 2
    with pytest.raises(ValueError, match="sleep_level"):
        check_setup(cfg, trainer._trainer_path)
    vcfg.enable_sleep_mode = False
    check_setup(cfg, trainer._trainer_path)


def test_atom_wake_budget_uses_the_managers_tp(tmp_path) -> None:
    # The manager's TP (engine_kwargs applied) is the one source; the config's
    # own atom_cfg.tensor_parallel_size is not read again.
    trainer = _force_on_policy_trainer()
    trainer._ray_use_atom = True
    trainer._ray_rollout_mgr = SimpleNamespace(num_replicas=1, tensor_parallel_size=2)
    trainer.config.policy.model_name = str(tmp_path)
    (tmp_path / "model.safetensors").write_bytes(bytes(800))
    gen = trainer.config.policy.generation
    gen.atom_cfg.tensor_parallel_size = 1
    bucket = gen.vllm_cfg.update_weights_bucket_megabytes << 20
    trainer._actor_wg = SimpleNamespace(execute_all_sync=lambda method: [256])
    assert trainer._atom_weight_wake_bytes() == 500 + 3 * bucket + (8 << 30)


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


@pytest.mark.parametrize("rank", [0, 1])
def test_native_metrics_keep_generated_length_after_rejection_and_balance(rank) -> None:
    from atomrl.core.protocol import DataProto
    from atomrl.trainer.metric_utils import compute_data_metrics

    trainer = object.__new__(RLTrainer)
    trainer._device = torch.device("cpu")
    trainer._rank = rank
    trainer._world_size = 2
    lengths = [1, 4, 2, 3]
    batch = DataProto(
        tensors={
            "attention_mask": torch.arange(6) < torch.tensor(lengths)[:, None] + 2,
            "response_mask": torch.arange(5) < torch.tensor([0, 4, 2, 3])[:, None],
            "rewards": torch.tensor(lengths, dtype=torch.float),
        },
        meta={"response_lengths": lengths},
    )
    trainer.config = SimpleNamespace(policy=SimpleNamespace(balance_batch=True))
    indices, _ = trainer._rollout_shard(batch["attention_mask"], 1)
    batch.reorder(torch.tensor(indices))
    lengths = [lengths[i] for i in indices]
    batch.meta["response_lengths"] = lengths
    expected = batch["rewards"].tolist()
    assert batch.meta["response_lengths"] == expected
    mask = batch["response_mask"].clone()
    data = compute_data_metrics(
        rl_trainer._generation_metrics_batch(batch, lengths), use_critic=False
    )
    assert data["response_length/mean"] == pytest.approx(sum(expected) / len(expected))
    assert data["prompt_length/mean"] == 2
    assert data["response/aborted_ratio"] == 0
    assert torch.equal(batch["response_mask"], mask)
    assert "response_length" not in batch.tensors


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
    assert batch["response_mask"].sum().item() == 2


@pytest.mark.parametrize("level", ["token", "sequence"])
def test_ess_for_uniform_small_weights(level):
    from atomrl.algorithms.rollout_correction import compute_rollout_correction_weights

    ratios = torch.full((3, 2), -20.0)
    _, metrics = compute_rollout_correction_weights(
        ratios, torch.ones_like(ratios), rollout_is=level
    )
    assert metrics["rollout_is_eff_sample_size"] == pytest.approx(1.0)


def _distributed_rollout_metrics_worker(rank, init_method):
    from datetime import timedelta

    import torch.distributed as dist
    from atomrl.algorithms.rollout_correction import (
        RolloutCorrectionConfig,
        compute_rollout_correction_and_add_to_batch,
        compute_rollout_correction_weights,
    )
    from atomrl.core.protocol import DataProto

    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=init_method,
        timeout=timedelta(seconds=15),
    )
    try:
        reducer = rl_trainer._StepMetrics(True, torch.device("cpu"))
        prefix = "rollout_corr/"

        def inputs(old, mask, index):
            return DataProto(
                tensors={
                    "old_log_probs": old[index],
                    "rollout_log_probs": torch.full_like(old[index], -3.0),
                    "response_mask": mask[index].clone(),
                }
            )

        for level in ("token", "sequence"):
            for lengths, ratios in (
                ([0, 1], [0.0, 2.0]),
                ([1, 1, 1], [-1.0, 0.0, 2.0]),
                ([1, 3, 2], [-1.0, 0.0, 2.0]),
                ([1, 1], [-20.0, -20.0]),
                ([0, 0], [0.0, 0.0]),
            ):
                mask = (torch.arange(3) < torch.tensor(lengths)[:, None]).float()
                old = (torch.tensor(ratios)[:, None] - 3).expand_as(mask)
                config = RolloutCorrectionConfig(
                    rollout_is=level,
                    rollout_is_threshold="2",
                    rollout_rs="token_k1,seq_sum_k1",
                    rollout_rs_threshold="2",
                )
                _, expected = compute_rollout_correction_and_add_to_batch(
                    inputs(old, mask, slice(None)), config
                )
                _, observed = reducer.correct(
                    inputs(old, mask, slice(rank, None, 2)), config
                )
                reducer.reduce(observed, 0.0, 0.0)
                assert observed.keys() == expected.keys(), (
                    observed.keys() ^ expected.keys()
                )
                for key, value in expected.items():
                    assert observed[key] == pytest.approx(value, rel=1e-6, abs=1e-7), (
                        key,
                        observed[key],
                        value,
                    )
                if ratios[0] == -20.0:
                    assert observed[
                        prefix + "rollout_is_eff_sample_size"
                    ] == pytest.approx(1.0)

        # No new key on either rank means no schema exchange. A key
        # appearing on a single rank must trigger discovery on both.
        from unittest.mock import patch

        with patch.object(
            dist, "all_gather_object", wraps=dist.all_gather_object
        ) as gather:
            for step in range(3):
                current = {"one_rank": 3.0} if rank and step < 2 else {}
                reducer.reduce(current, 0.0, 0.0)
                assert current == ({"one_rank": 3.0} if step < 2 else {})
            assert gather.call_count == 1

        for empty, reject_all in ((False, False), (True, False), (False, True)):
            mask = torch.ones(1, 2)
            if empty and rank == 0:
                mask.zero_()
            ratio = torch.full_like(mask, 2.0 if rank == 0 or reject_all else 0.0)
            _, stats = reducer.correct(
                DataProto(
                    tensors={
                        "old_log_probs": ratio - 3,
                        "rollout_log_probs": torch.full_like(ratio, -3),
                        "response_mask": mask,
                    }
                ),
                RolloutCorrectionConfig(
                    rollout_is="token", rollout_is_threshold="0.5_2.0"
                ),
            )
            metrics = {
                "loss": float(rank),
                "len/max": 2.0 + rank,
                "len/min": 2.0 + rank,
            }
            metrics.update(stats)
            metrics["entropy"] = 0.75
            if rank:
                metrics = dict(reversed(metrics.items()))
                metrics["only/min"] = 7.0
            else:
                metrics["only/max"] = -7.0
            reducer.reduce(metrics, 1.5 * rank, 2.0 * rank)
            assert metrics["loss"] == 0.5
            assert metrics["entropy"] == 0.75
            assert metrics["len/max"] == 3.0
            assert metrics["len/min"] == 2.0
            assert metrics["only/min"] == 7.0
            assert metrics["only/max"] == -7.0
            assert not any(key.startswith("rollout_corr/_") for key in metrics)
            ess = "rollout_corr/rollout_is_eff_sample_size"
            if reject_all:
                assert ess not in metrics
            else:
                all_masks = torch.ones(2, 2)
                if empty:
                    all_masks[0].zero_()
                _, reference = compute_rollout_correction_weights(
                    torch.tensor([[2.0, 2.0], [0.0, 0.0]]),
                    all_masks,
                    rollout_is_threshold="0.5_2.0",
                )
                assert metrics[ess] == pytest.approx(
                    reference["rollout_is_eff_sample_size"]
                )
            assert metrics["rollout_corr/rollout_is_mean"] == (
                0.0 if reject_all else 1.0 if empty else 0.5
            )
    finally:
        dist.destroy_process_group()


def test_distributed_rollout_metrics_allow_missing_ess(tmp_path) -> None:
    torch.multiprocessing.spawn(
        _distributed_rollout_metrics_worker,
        args=((tmp_path / "init").as_uri(),),
        nprocs=2,
    )


def _shared_is_normalization_worker(rank, init_method, level, case):
    from datetime import timedelta

    import torch.distributed as dist
    from atomrl.algorithms.rollout_correction import (
        RolloutCorrectionConfig,
        compute_rollout_correction_and_add_to_batch,
    )
    from atomrl.core.protocol import DataProto

    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=init_method,
        timeout=timedelta(seconds=20),
    )
    try:
        # Every response empty, or every log-ratio at the -20 safety bound,
        # where the mean weight (~2e-9) is too small to divide by.
        lengths, ratio = {
            "empty": ([0, 0, 0, 0], 0.0),
            "vanishing": ([1, 3, 2, 2], -20.0),
        }[case]
        mask = (torch.arange(3) < torch.tensor(lengths)[:, None]).float()
        old = torch.full_like(mask, ratio - 3.0)
        config = RolloutCorrectionConfig(
            rollout_is=level,
            rollout_is_threshold="2",
            rollout_is_batch_normalize=True,
        )

        def inputs(rows, meta):
            return DataProto(
                tensors={
                    "old_log_probs": old[rows],
                    "rollout_log_probs": torch.full_like(old[rows], -3.0),
                    "response_mask": mask[rows].clone(),
                },
                meta=meta,
            )

        full, expected = compute_rollout_correction_and_add_to_batch(
            inputs(slice(None), {}), config
        )
        shard = slice(2 * rank, 2 * rank + 2)
        reducer = rl_trainer._StepMetrics(True, torch.device("cpu"))
        batch, observed = reducer.correct(
            inputs(shard, {"balanced_data_parallel": True, "global_batch_size": 4}),
            config,
        )
        reducer.reduce(observed, 0.0, 0.0, generation_lengths=lengths[shard])
        torch.testing.assert_close(
            batch["rollout_is_weights"], full["rollout_is_weights"][shard]
        )
        assert observed.keys() == expected.keys(), observed.keys() ^ expected.keys()
        for key, value in expected.items():
            assert observed[key] == pytest.approx(value, rel=1e-6, abs=1e-7), key
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("case", ["empty", "vanishing"])
@pytest.mark.parametrize("level", ["token", "sequence"])
def test_shared_is_normalization_matches_unsharded_at_its_limits(tmp_path, level, case):
    torch.multiprocessing.spawn(
        _shared_is_normalization_worker,
        args=((tmp_path / "norm").as_uri(), level, case),
        nprocs=2,
        join=True,
    )


@pytest.mark.parametrize("force_on_policy", [False, True])
def test_ray_step_keeps_original_positions_and_cleans_bypass_log_probs(
    force_on_policy,
) -> None:
    """With force_on_policy_ratio, the in-loss rollout IS settings reach the
    update with the batch's marker."""
    from atomrl.core.config import AtomRLConfig

    cfg = AtomRLConfig()
    cfg.num_training_steps = 1
    cfg.controller.ray.enabled = True
    cfg.algorithm.force_on_policy_ratio = force_on_policy
    if force_on_policy:
        cfg.quantization.rollout_correction.rollout_is = "token"
    cfg.policy.training_backend = "megatron_native"
    cfg.policy.training.megatron_cfg.mask_nonfinite_rollout_logprobs = True
    cfg.quantization.rollout_correction.bypass_mode = True
    cfg.weight_sync.enabled = False
    cfg.val_steps = 0

    trainer = RLTrainer(cfg)
    trainer._resume_step = 0
    trainer._rank = 0
    trainer._algorithm = SimpleNamespace(compute_advantages=lambda batch: batch)
    trainer._actor_wg = SimpleNamespace(num_workers=1, execute_all_sync=lambda op: [])
    trainer._ray_use_atom = True
    trainer._ray_vllm_engine = SimpleNamespace(sleep=lambda: None)
    trainer._actor_dp_size = 1
    sequence = torch.ones(1, 130, dtype=torch.long)
    rollout = torch.full((1, 129), -1.0)
    rollout[0, 0] = float("nan")
    trainer._collect_rollout_batch = lambda step, n: (
        sequence,
        sequence.clone(),
        [1],
        torch.ones(1),
        ["answer"],
        ["target"],
        rollout,
        {},
    )
    updates = []

    def update(batch):
        updates.append(batch.meta["batch_num_tokens"])
        # The Ray rollout returned log-probs for every response token.
        assert batch.meta["has_complete_rollout_log_probs"] is True
        if force_on_policy:
            assert batch.meta["in_loss_rollout_is"]["rollout_is"] == "token"
            assert batch.meta["in_loss_rollout_is"]["has_complete_rollout_log_probs"]
        else:
            assert "in_loss_rollout_is" not in batch.meta
            assert torch.isfinite(batch["old_log_probs"]).all()
            assert torch.equal(batch["old_log_probs"], batch["rollout_log_probs"])
        assert batch["response_mask"][0, 0] == 0
        return {}

    trainer._update_actor_with_ray = update
    trainer._train_with_ray_controller()
    assert updates == [128]
    metrics = trainer.last_metrics
    assert metrics["rollout_corr/nonfinite_rollout_logprob_frac"] == pytest.approx(
        1 / 129
    )
    assert metrics["rollout_corr/pos_0_127/tokens"] == 127
    assert metrics["rollout_corr/pos_128_511/tokens"] == 1
    assert metrics["response_length/mean"] == 129


def test_position_buckets_keep_original_token_indices_after_filtering() -> None:
    generated = torch.ones(1, 129, dtype=torch.long)
    valid = generated.clone()
    valid[0, 0] = 0
    rollout = torch.zeros(1, 129)
    rollout[0, 0] = float("nan")
    rollout[0, -1] = 0.5
    got = RLTrainer._mismatch_by_response_position(
        torch.zeros(1, 130), rollout, valid, generation_mask=generated
    )
    assert got["rollout_corr/pos_0_127/tokens"] == 127
    assert got["rollout_corr/pos_0_127/abs_diff"] == 0.0
    assert got["rollout_corr/pos_128_511/tokens"] == 1
    assert got["rollout_corr/pos_128_511/abs_diff"] == 0.5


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


def _non_ray_publication_worker(rank, init_method, reject, lengths, group_size):
    from datetime import timedelta

    import torch.distributed as dist
    from atomrl.algorithms.grpo import GRPOAlgorithm

    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=init_method,
        timeout=timedelta(seconds=30),
    )
    try:
        trainer = _rejection_trainer(False, "grpo", None)
        trainer._rank, trainer._world_size, trainer._is_distributed = rank, 2, True
        cfg = trainer.config
        cfg.policy.balance_batch = group_size is not None
        cfg.policy.train_global_batch_size = len(lengths)
        width = max(4, max(lengths) + 1)
        cfg.policy.max_response_length = width - 1
        cfg.algorithm.grpo.num_generations = group_size or 1
        cfg.algorithm.grpo.num_ppo_epochs = 1
        cfg.algorithm.grpo.kl_coeff = 0.0
        cfg.algorithm.loss_agg_mode = "seq-mean-token-mean"
        cfg.val_steps = 0
        rc = cfg.quantization.rollout_correction
        rc.rollout_rs = "token_k1" if reject else None
        rc.rollout_is = "token" if len(lengths) == 2 else None
        rc.rollout_is_threshold = "2"
        rc.rollout_is_batch_normalize = False
        rows = len(lengths)
        rewards = torch.tensor([-1.0] + [1.0] * (rows - 1))
        seq = torch.ones(rows, width, dtype=torch.long)
        seq[:, 0] = torch.arange(rows) + 1
        prompts = [1] * rows if group_size else [width - n for n in lengths]
        attention = (
            torch.arange(width)
            < (torch.tensor(prompts) + torch.tensor(lengths))[:, None]
        )
        rollout = torch.tensor([[-3.0] * 3, [-1.0] * 3]) if rc.rollout_is else None
        trainer._collect_rollout_batch = lambda *_: (
            seq,
            attention.long(),
            prompts,
            rewards,
            [f"r{i}" for i in range(rows)] if rank == 0 else [],
            [f"g{i}" for i in range(rows)],
            rollout,
            {"row_id": list(range(rows))},
        )
        trainer._compute_log_probs_for_model = lambda model, ids, *a, **kw: torch.full(
            (len(ids), width - 1), -1.0
        )

        def with_advantages(batch):
            ids = (batch["input_ids"][:, 0] - 1).tolist()
            if group_size:
                assert len(ids) % group_size == 0
                for offset in range(0, len(ids), group_size):
                    start = ids[offset]
                    assert start % group_size == 0
                    assert ids[offset : offset + group_size] == list(
                        range(start, start + group_size)
                    )
            assert batch.ragged["row_id"] == ids
            # Only rank 0 decodes; the other ranks have no response texts.
            assert batch.meta["responses"] == (
                [f"r{i}" for i in ids] if rank == 0 else []
            )
            assert batch.meta["ground_truths"] == [f"g{i}" for i in ids]
            assert batch.meta["response_lengths"] == [lengths[i] for i in ids]
            torch.testing.assert_close(batch["rewards"], rewards[ids])
            batch.tensors["advantages"] = batch["rewards"]
            return batch

        trainer._algorithm = SimpleNamespace(compute_advantages=with_advantages)
        trainer._optimizer = SimpleNamespace(
            param_groups=[{"lr": 0.0}], zero_grad=lambda **kw: None, step=lambda: None
        )
        trainer._update_lr = lambda step: None
        trainer._sync_rollout_weights = lambda: None
        trainer._dynamic_mini_batches = lambda batch, *a: [batch]

        seen = []

        def train_step(batch, **kwargs):
            tokens = int(batch["response_mask"].sum())
            ids = (batch["input_ids"][:, 0] - 1).tolist()
            seen.extend(ids)
            assert tokens == sum(lengths[i] for i in ids if not (reject and i == 0))
            batch.meta["dp_size"] = kwargs["dp_size"]
            logp = batch["old_log_probs"].clone().requires_grad_()
            batch.tensors["log_probs"] = logp
            loss, _ = GRPOAlgorithm(cfg).compute_loss(batch)
            if group_size:
                # After DP averaging each response contributes exactly 1 / rows.
                grad = torch.autograd.grad(loss, logp)[0] / kwargs["dp_size"]
                mask = batch["response_mask"].float()
                expected = (
                    -rewards[ids, None] * mask / mask.sum(-1, keepdim=True).clamp_min(1)
                )
                torch.testing.assert_close(grad, expected / rows)
            return {
                "loss": loss.item(),
                "entropy_sum": tokens * (2.0 if rank else 1.0),
                "entropy_tok": tokens,
            }

        trainer._train_step = train_step
        trainer.train()
        shards = [None, None]
        dist.all_gather_object(shards, seen)
        assert sorted(shards[0] + shards[1]) == list(range(rows)), shards
        metrics = trainer.last_metrics
        # Ratio one makes the sequence-mean loss the negative mean advantage.
        # A rank-local denominator overweights rows on the smaller shard.
        if group_size:
            valid = torch.tensor(lengths) > 0
            assert metrics["loss"] == pytest.approx(-rewards[valid].sum().item() / rows)
        # Compare the reported step to the unsplit generation, before rejection.
        active = [n for n in lengths if n] or lengths
        assert metrics["response_length/mean"] == pytest.approx(sum(lengths) / rows)
        assert metrics["seq/mean_response_len"] == pytest.approx(sum(lengths) / rows)
        assert metrics["prompt_length/mean"] == pytest.approx(sum(prompts) / rows)
        assert metrics["response/aborted_ratio"] == pytest.approx(
            lengths.count(0) / rows
        )
        assert metrics["response_length/clip_ratio"] == pytest.approx(
            lengths.count(width - 1) / rows
        )
        prefix = "response_length_non_aborted/"
        assert metrics[prefix + "mean"] == pytest.approx(sum(active) / len(active))
        assert metrics[prefix + "clip_ratio"] == pytest.approx(
            active.count(width - 1) / len(active)
        )
        assert metrics[prefix + "min"] == min(active)
        assert metrics[prefix + "max"] == max(active)
        # Raw rewards count every rollout. Score summaries exclude aborted
        # responses, while advantage and return summaries count loss tokens.
        from atomrl.core.protocol import DataProto
        from atomrl.trainer.metric_utils import compute_data_metrics

        loss_mask = torch.arange(width - 1) < torch.tensor(lengths)[:, None]
        if reject:
            loss_mask[0] = False
        reference = DataProto(
            tensors={
                "response_mask": loss_mask,
                "response_length": torch.tensor(lengths, dtype=torch.float),
                "prompt_length": torch.tensor(prompts, dtype=torch.float),
                "rewards": rewards,
                "advantages": rewards,
            }
        )
        for key, value in compute_data_metrics(reference, use_critic=False).items():
            if key.startswith("critic/"):
                assert metrics[key] == pytest.approx(value, nan_ok=True), key
        assert metrics["reward/mean"] == pytest.approx(rewards.mean().item())
        assert metrics["reward/accuracy"] == pytest.approx((rows - 1) / rows)
        if not rc.rollout_is:
            return
        # The four generated tokens have weights [2, 1, 1, 1] before rejection.
        assert metrics["rollout_corr/rollout_is_eff_sample_size"] == pytest.approx(
            25 / 28
        )
        assert metrics["entropy"] == pytest.approx(2.0 if reject else 7 / 4)
        assert not any(k.startswith("rollout_corr/_") for k in metrics)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "lengths, reject, group_size",
    [
        ([1, 3], False, None),
        ([1, 3], True, None),
        ([1, 3, 3], False, None),
        ([0, 1, 3], False, None),
        ([1, 0, 3], False, None),
        ([0, 0, 0], False, None),
        ([1, 3, 4, 2, 0], False, 1),
        ([1, 2, 3, 1, 0, 3], False, 2),
        ([9, 1, 1, 1], False, 1),
    ],
)
def test_non_ray_train_publishes_pooled_metrics(tmp_path, lengths, reject, group_size):
    torch.multiprocessing.spawn(
        _non_ray_publication_worker,
        args=((tmp_path / "gloo").as_uri(), reject, lengths, group_size),
        nprocs=2,
        join=True,
    )


@pytest.mark.parametrize("epochs, microbatches", [(1, 2), (2, 3)])
def test_non_ray_train_logs_the_critic_loss_it_returns(epochs, microbatches):
    trainer = _rejection_trainer(False, "grpo", None)
    cfg = trainer.config
    cfg.algorithm.grpo.num_generations = 1
    cfg.algorithm.grpo.num_ppo_epochs = epochs
    cfg.quantization.rollout_correction.rollout_rs = None
    cfg.val_steps = 0
    values = torch.zeros(1, 3)

    def with_advantages(batch):
        batch.tensors["advantages"] = torch.zeros_like(values)
        batch.tensors["returns"] = torch.ones_like(values)
        return batch

    critic_steps = []

    def critic_step(batch):
        critic_steps.append(batch.batch_size)
        return {"critic_loss": 0.75}

    trainer._algorithm = SimpleNamespace(compute_advantages=with_advantages)
    trainer._critic_worker = SimpleNamespace(
        compute_values=lambda batch: SimpleNamespace(tensors={"values": values}),
        train_step=critic_step,
        cleanup=lambda: None,
    )
    trainer._optimizer = SimpleNamespace(
        param_groups=[{"lr": 0.0}], zero_grad=lambda **kw: None, step=lambda: None
    )
    trainer._update_lr = lambda step: None
    trainer._sync_rollout_weights = lambda: None
    actor_steps = []
    trainer._dynamic_mini_batches = lambda batch, *a: [batch] * microbatches

    def actor_step(batch, **kwargs):
        actor_steps.append(batch.batch_size)
        return {"loss": 0.5}

    trainer._train_step = actor_step
    trainer.train()
    assert len(actor_steps) == epochs * microbatches
    assert critic_steps == [1]
    # The critic trains once per step on the whole batch; the actor's
    # microbatch count must not divide what it reports.
    assert trainer.last_metrics["critic_loss"] == pytest.approx(0.75)


@pytest.mark.parametrize("balance", [False, True])
@pytest.mark.parametrize("rows", [2, 5])
def test_balance_requires_complete_groups_on_each_rank(rows, balance):
    trainer = _rejection_trainer(False, "grpo", None)
    trainer._world_size = 2
    trainer.config.policy.balance_batch = balance
    with pytest.raises(ValueError, match="complete prompt groups"):
        trainer._rollout_shard(torch.ones(rows, 5), 2)


@pytest.mark.parametrize("rows, group_size", [(5, 1), (6, 2)])
def test_balance_reports_actual_contiguous_loads(rows, group_size):
    from atomrl.utils.seqlen_balancing import calculate_workload

    trainer = _rejection_trainer(False, "grpo", None)
    trainer._world_size = 2
    trainer.config.policy.balance_batch = True
    mask = torch.ones(rows, 4, dtype=torch.long)
    unit = calculate_workload(mask.sum(-1)).tolist()[0]
    _, metrics = trainer._rollout_shard(mask, group_size)
    split = rows // (2 * group_size) * group_size
    assert metrics["balance/min"] == split * unit
    assert metrics["balance/max"] == (rows - split) * unit
    assert metrics["balance/mean"] == rows * unit / 2
    bigger = ((rows // group_size + 1) // 2) * group_size
    assert metrics["balance/balanced_max"] == bigger * unit
    assert metrics["balance/balanced_min"] == (rows - bigger) * unit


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
        rl_trainer._StepMetrics(True, torch.device("cpu")).reduce(metrics, 0.0, 0.0)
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
        rl_trainer._StepMetrics(True, torch.device("cpu")).reduce(
            data, 0.0, 0.0, loss_tokens=int(mask.sum())
        )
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


def _explained_variance_worker(rank, init_method):
    from datetime import timedelta

    import torch.distributed as dist
    from atomrl.core.protocol import DataProto
    from atomrl.trainer.metric_utils import compute_data_metrics

    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=init_method,
        timeout=timedelta(seconds=20),
    )
    try:
        g = torch.Generator().manual_seed(0)
        returns = torch.randn(4, 3, generator=g)
        # The critic fits rank 0's rows well and rank 1's badly, so the mean of
        # the two ranks' ratios is far from the ratio of the whole rollout.
        noise = torch.tensor([0.1, 0.1, 2.0, 2.0])[:, None]
        values = returns + noise * torch.randn(4, 3, generator=g)
        mask = torch.tensor([[1, 1, 1], [1, 0, 0], [1, 1, 0], [1, 1, 1]])

        def data(rows, meta):
            return DataProto(
                tensors={
                    "response_mask": mask[rows].float(),
                    "rewards": torch.ones(len(mask[rows])),
                    "advantages": returns[rows],
                    "returns": returns[rows],
                    "values": values[rows],
                },
                meta=meta,
            )

        expected = compute_data_metrics(data(slice(None), {}))
        shard = slice(2 * rank, 2 * rank + 2)
        metrics = compute_data_metrics(data(shard, {"balanced_data_parallel": True}))
        assert metrics["critic/vf_explained_var"] != pytest.approx(
            expected["critic/vf_explained_var"], rel=1e-2
        )
        rl_trainer._StepMetrics(True, torch.device("cpu")).reduce(
            metrics, 0.0, 0.0, loss_tokens=int(mask[shard].sum())
        )
        assert metrics["critic/vf_explained_var"] == pytest.approx(
            expected["critic/vf_explained_var"], rel=1e-5
        )
        assert not [key for key in metrics if key.startswith("critic/_")]
    finally:
        dist.destroy_process_group()


def test_sharded_explained_variance_matches_the_rollout(tmp_path):
    torch.multiprocessing.spawn(
        _explained_variance_worker,
        args=((tmp_path / "vf").as_uri(),),
        nprocs=2,
        join=True,
    )


def _sharded_reward_kl_worker(rank, init_method):
    from datetime import timedelta

    import torch.distributed as dist
    from atomrl.algorithms.kl_controller import FixedKLController, apply_kl_penalty
    from atomrl.core.protocol import DataProto

    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=init_method,
        timeout=timedelta(seconds=20),
    )
    try:
        # Rank 0 keeps one of two responses, with KL 1; rank 1 keeps four with KL 0.
        mask = torch.tensor([[1.0], [0.0]]) if rank == 0 else torch.ones(4, 1)
        batch = DataProto(
            tensors={
                "response_mask": mask,
                "old_log_probs": torch.full_like(mask, float(rank == 0)),
                "ref_log_probs": torch.zeros_like(mask),
                "rewards": torch.zeros(len(mask)),
            },
            meta={"balanced_data_parallel": True, "global_batch_size": 6},
        )
        _, metrics = apply_kl_penalty(batch, FixedKLController(0.1), "kl")
        assert metrics["actor/reward_kl_penalty"] == 0.2
        # Pooling by rows (2 and 4) would give 0.20000000000000004.
        rl_trainer._StepMetrics(True, torch.device("cpu")).reduce(
            metrics, 0.0, 0.0, generation_lengths=mask[:, 0].int().tolist()
        )
        assert metrics["actor/reward_kl_penalty"] == 0.2
    finally:
        dist.destroy_process_group()


def test_fixed_kl_controller_reports_the_rollout_reward_kl(tmp_path):
    torch.multiprocessing.spawn(
        _sharded_reward_kl_worker,
        args=((tmp_path / "kl").as_uri(),),
        nprocs=2,
        join=True,
    )


def _adaptive_kl_worker(rank, init_method):
    from datetime import timedelta

    import torch.distributed as dist
    from atomrl.algorithms.kl_controller import AdaptiveKLController, apply_kl_penalty
    from atomrl.core.protocol import DataProto

    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=init_method,
        timeout=timedelta(seconds=20),
    )
    try:

        def rollout(step, rows, meta):
            g = torch.Generator().manual_seed(step)
            old = -torch.rand(8, 6, generator=g)
            # Row KLs rise from 0 to 0.5: the shards' means (0.07 and 0.36)
            # differ from the rollout's 0.25, which is within the 20% clip of
            # the 0.3 target.
            ref = old - torch.linspace(0.0, 0.5, 8)[:, None]
            mask = torch.ones(8, 6)
            mask[:, :2] = 0
            rewards = torch.rand(8, 6, generator=g)
            return DataProto(
                tensors={
                    "old_log_probs": old[rows],
                    "ref_log_probs": ref[rows],
                    "response_mask": mask[rows],
                    "rewards": rewards[rows],
                },
                meta=meta,
            )

        # Unequal shards, as balancing can leave them.
        shard = slice(0, 3) if rank == 0 else slice(3, 8)
        sharded = {"balanced_data_parallel": True, "global_batch_size": 8}
        local = AdaptiveKLController(0.1, target_kl=0.3, horizon=40)
        whole = AdaptiveKLController(0.1, target_kl=0.3, horizon=40)
        for step in range(2):
            batch, metrics = apply_kl_penalty(rollout(step, shard, sharded), local)
            full, expected = apply_kl_penalty(rollout(step, slice(None), {}), whole)
            assert metrics["actor/reward_kl_penalty"] == pytest.approx(
                expected["actor/reward_kl_penalty"], abs=1e-6
            )
            assert local.value == pytest.approx(whole.value, abs=1e-7)
            # From the second step on, the penalty uses the updated coefficient.
            torch.testing.assert_close(batch["rewards"], full["rewards"][shard])
            values = [None, None]
            dist.all_gather_object(values, local.value)
            assert values[0] == values[1]
        assert whole.value != 0.1
    finally:
        dist.destroy_process_group()


def test_adaptive_kl_controller_follows_the_rollout_on_every_rank(tmp_path):
    torch.multiprocessing.spawn(
        _adaptive_kl_worker,
        args=((tmp_path / "adaptive").as_uri(),),
        nprocs=2,
        join=True,
    )


def _sparse_whitening_worker(rank, init_method, lengths):
    from datetime import timedelta

    import torch.distributed as dist
    from atomrl.algorithms.advantage_estimators import (
        compute_reinforce_plus_plus_advantage,
    )
    from atomrl.core.config import AtomRLConfig
    from atomrl.core.protocol import DataProto

    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=init_method,
        timeout=timedelta(seconds=20),
    )
    try:
        mask = torch.arange(2) < torch.tensor(lengths[2 * rank : 2 * rank + 2])[:, None]
        batch = DataProto(
            tensors={"response_mask": mask, "rewards": torch.full((2,), 3.0)},
            meta={"balanced_data_parallel": True, "global_batch_size": 4},
        )
        advantages = compute_reinforce_plus_plus_advantage(batch, AtomRLConfig())[
            "advantages"
        ]
        # Under two valid tokens in the whole rollout there is no variance:
        # the returns pass through instead of becoming NaN.
        torch.testing.assert_close(advantages, mask.float() * 3.0)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("lengths", [[1, 0, 0, 0], [0, 0, 0, 0]])
def test_sharded_whitening_leaves_a_single_token_unscaled(tmp_path, lengths):
    torch.multiprocessing.spawn(
        _sparse_whitening_worker,
        args=((tmp_path / "whiten").as_uri(), lengths),
        nprocs=2,
        join=True,
    )


def _check_balanced_statistics(rank, init_method, level, balance):
    from datetime import timedelta

    import torch.distributed as dist
    from atomrl.algorithms.grpo import GRPOAlgorithm
    from atomrl.algorithms.kl_controller import AdaptiveKLController

    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=init_method,
        timeout=timedelta(seconds=30),
    )
    try:
        trainer = _rejection_trainer(False, "reinforce_plus_plus", None)
        trainer._rank, trainer._world_size, trainer._is_distributed = rank, 2, True
        cfg = trainer.config
        cfg.policy.balance_batch = balance
        cfg.policy.train_global_batch_size = 4
        cfg.policy.max_response_length = 9
        cfg.algorithm.grpo.num_generations = 1
        cfg.algorithm.grpo.num_ppo_epochs = 1
        cfg.algorithm.ppo.discount = 1.0
        cfg.algorithm.use_kl_in_reward = True
        cfg.algorithm.grpo.kl_coeff = 0.1
        cfg.algorithm.kl_ctrl_type = "adaptive"
        cfg.algorithm.kl_penalty = "kl"
        cfg.val_steps = 0
        rc = cfg.quantization.rollout_correction
        rc.rollout_rs = None
        rc.rollout_is = level
        rc.rollout_is_threshold = "2"
        rc.rollout_is_batch_normalize = True
        trainer._algorithm = GRPOAlgorithm(cfg)
        trainer._kl_ctrl = AdaptiveKLController(0.1, 0.01, 100)
        trainer._ref_model = torch.nn.Identity()
        trainer._compute_log_probs_for_model = lambda model, ids, *a, **kw: torch.full(
            (len(ids), 9), -1.0
        )
        trainer._optimizer = SimpleNamespace(
            param_groups=[{"lr": 0.0}], zero_grad=lambda **kw: None, step=lambda: None
        )
        trainer._update_lr = lambda step: None
        trainer._sync_rollout_weights = lambda: None
        trainer._dynamic_mini_batches = lambda batch, *a: [batch]
        seq = torch.ones(4, 10, dtype=torch.long)
        seq[:, 0] = torch.arange(4) + 1
        scores = torch.tensor([1.0, -1.0, -1.0, -1.0])
        rollout = torch.full((4, 9), -1.0)
        rollout[0] -= math.log(2)
        captured = []

        def capture(batch, **kwargs):
            ids = batch["input_ids"][:, 0] - 1
            valid = batch["response_mask"].bool()
            captured.append(
                (ids, valid, batch["advantages"], batch["rollout_is_weights"])
            )
            return {"loss": 0.0}

        trainer._train_step = capture
        for step, lengths in enumerate(([9, 1, 1, 1], [9, 0, 0, 0]), 1):
            # Balancing gives the long response a shard of its own; contiguous
            # shards take rows 0-1 and 2-3. Either way one shard has no valid
            # tokens in the second step but must join every reduction.
            attention = (torch.arange(10) < torch.tensor(lengths)[:, None] + 1).long()
            trainer._collect_rollout_batch = lambda *_, att=attention: (
                seq,
                att,
                [1] * 4,
                scores,
                ["a"] * 4,
                ["b"] * 4,
                rollout,
                {},
            )
            trainer.train()
            assert trainer._kl_ctrl.value == pytest.approx(
                0.1 * (1 - 0.2 * 4 / 100) ** step
            )
            ids, valid, advantages, weights = captured[-1]
            full = scores.repeat_interleave(torch.tensor(lengths))
            expected = (scores - full.mean()) / full.std().clamp_min(1e-8)
            torch.testing.assert_close(
                advantages[valid], expected[ids, None].expand_as(valid)[valid]
            )
            factor = (21 / 12 if level == "token" else 5 / 4) if step == 1 else 2.0
            expected_is = torch.where(ids == 0, 2.0, 1.0) / factor
            torch.testing.assert_close(
                weights[valid], expected_is[:, None].expand_as(valid)[valid]
            )
            assert trainer.last_metrics[
                "rollout_corr/rollout_is_batch_norm_factor"
            ] == pytest.approx(factor)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("balance", [True, False])
@pytest.mark.parametrize("level", ["token", "sequence"])
def test_balanced_shards_match_unsharded_training_statistics(tmp_path, level, balance):
    torch.multiprocessing.spawn(
        _check_balanced_statistics,
        args=((tmp_path / "stats").as_uri(), level, balance),
        nprocs=2,
        join=True,
    )


@pytest.mark.parametrize("mode", ["gmpo", "sequence"])
def test_dapo_row_loss_matches_unsharded_gradients(mode):
    from atomrl.algorithms.dapo import DAPOAlgorithm
    from atomrl.core.config import AtomRLConfig
    from atomrl.core.protocol import DataProto

    cfg = AtomRLConfig()
    cfg.algorithm.name = "dapo"
    cfg.algorithm.dapo.loss_mode = "gmpo" if mode == "gmpo" else "token_level"
    cfg.algorithm.dapo.token_level_pg = mode == "gmpo"
    cfg.algorithm.dapo.kl_coeff = 0.1
    cfg.algorithm.kl_penalty = "kl"
    algorithm = DAPOAlgorithm(cfg)
    current = torch.tensor([[-0.9], [-1.1], [-1.05], [-1.0], [-0.8], [-0.9]])
    advantage = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])

    def compute(section, dp, *, dummy=False):
        logp = current[section].clone().requires_grad_()
        mask = torch.zeros_like(logp) if dummy else torch.ones_like(logp)
        batch = DataProto(
            tensors={
                "log_probs": logp,
                "old_log_probs": torch.full_like(logp, -1.0),
                "ref_log_probs": torch.full_like(logp, -1.5),
                "advantages": advantage[section] * mask[:, 0],
                "response_mask": mask,
            },
            meta=(
                {"dp_size": dp, "global_batch_size": 6, "full_batch_num_tokens": 6}
                if dp > 1
                else {}
            ),
        )
        loss, metrics = algorithm.compute_loss(batch)
        return loss.detach(), torch.autograd.grad(loss, logp)[0], metrics

    full, grad, metrics = compute(slice(None), 1)
    left = compute(slice(2), 2)
    right = compute(slice(2, None), 2)
    torch.testing.assert_close(torch.cat([left[1], right[1]]) / 2, grad)
    torch.testing.assert_close((left[0] + right[0]) / 2, full)
    for key in ("loss_pg", "kl", "loss_total"):
        assert (left[2][key] + right[2][key]) / 2 == pytest.approx(
            metrics[key], abs=1e-6
        )
    dummy, dummy_grad, _ = compute(slice(2), 2, dummy=True)
    assert dummy == 0 and not dummy_grad.any()


def _balanced_group_worker(rank, init_method, estimator, balance, rows):
    from datetime import timedelta

    import torch.distributed as dist
    from atomrl.algorithms.dapo import DAPOAlgorithm
    from atomrl.algorithms.grpo import GRPOAlgorithm
    from atomrl.core.protocol import DataProto

    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=init_method,
        timeout=timedelta(seconds=30),
    )
    try:
        trainer = _rejection_trainer(False, estimator, None)
        trainer._rank, trainer._world_size, trainer._is_distributed = rank, 2, True
        cfg = trainer.config
        cfg.policy.balance_batch = balance
        n = rows
        cfg.policy.train_global_batch_size = n
        cfg.policy.max_response_length = 3
        cfg.algorithm.grpo.num_generations = 2
        cfg.algorithm.grpo.num_ppo_epochs = 1
        cfg.algorithm.grpo.kl_coeff = 0.0
        cfg.algorithm.dapo.num_generations = 2
        cfg.algorithm.dapo.dynamic_sampling = True
        cfg.algorithm.dapo.kl_coeff = 0.1
        cfg.algorithm.kl_penalty = "kl"
        cfg.quantization.rollout_correction.rollout_rs = None
        cfg.val_steps = 0
        if estimator == "dapo":
            cfg.algorithm.name = "dapo"
            trainer._algorithm = DAPOAlgorithm(cfg)
        else:
            trainer._algorithm = GRPOAlgorithm(cfg)
        lens = [1, 3, 2, 2, 1, 2][:n]
        valid = (torch.arange(3) < torch.tensor(lens)[:, None]).long().flip(1)
        att = (torch.arange(4) < torch.tensor(lens)[:, None] + 1).long().flip(1)
        ids = torch.arange(1, n * 4 + 1).view(n, 4)
        scores = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 1.0][:n])
        trainer._collect_rollout_batch = lambda *_: (
            ids,
            att,
            [1] * n,
            scores,
            ["a"] * n,
            ["b"] * n,
            None,
            {},
        )
        trainer._ref_model = torch.nn.Identity()
        trainer._compute_log_probs_for_model = lambda model, x, *a, **kw: torch.full(
            (len(x), 3), -1.5 if model is trainer._ref_model else -1.0
        )
        trainer._optimizer = SimpleNamespace(
            param_groups=[{"lr": 0.0}], zero_grad=lambda **kw: None, step=lambda: None
        )
        trainer._update_lr = lambda step: None
        trainer._sync_rollout_weights = lambda: None
        trainer._dynamic_mini_batches = lambda batch, *a: [batch]
        captured = []

        def update(batch, **kwargs):
            # _train_step normalizes by the trainer's global token count.
            batch.meta.update(
                dp_size=2, batch_num_tokens=batch.meta["full_batch_num_tokens"]
            )
            captured.append(batch)
            return {"loss": 0.0}

        trainer._train_step = update
        trainer.train()
        actual = captured[0]
        selected = (actual["input_ids"][:, 0] - 1) // 4
        if not balance:
            expected = {4: ([0, 1], [2, 3]), 6: ([0, 1], [2, 3, 4, 5])}[n][rank]
            assert selected.tolist() == expected
        ref = DataProto(
            tensors={
                "response_mask": valid,
                "rewards": scores,
                "old_log_probs": torch.full((n, 3), -1.0),
                "ref_log_probs": torch.full((n, 3), -1.5),
            },
            meta={
                "response_lengths": lens,
                "batch_num_tokens": int(valid.sum()),
                "global_batch_size": n,
            },
        )
        trainer._algorithm.compute_advantages(ref)
        if estimator == "dapo":
            # The unsharded reference trains only on the rows DAPO keeps.
            keep = ref["dapo_sample_mask"].bool()
            ref.tensors["response_mask"] = valid * keep[:, None]
        ref.meta["batch_num_tokens"] = int(ref["response_mask"].sum())
        assert torch.equal(
            actual["response_mask"].bool(), ref["response_mask"][selected].bool()
        )
        torch.testing.assert_close(actual["advantages"], ref["advantages"][selected])
        if estimator == "dapo":
            torch.testing.assert_close(
                actual["dapo_sample_mask"], ref["dapo_sample_mask"][selected]
            )

        def grad(batch):
            lp = batch["old_log_probs"].clone().requires_grad_()
            batch.tensors["log_probs"] = lp
            loss, _ = trainer._algorithm.compute_loss(batch)
            return torch.autograd.grad(loss, lp)[0]

        torch.testing.assert_close(grad(actual) / 2, grad(ref)[selected])
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "estimator,balance,rows",
    [
        ("gpg", True, 4),
        ("dapo", True, 4),
        ("rloo", True, 4),
        ("gdpo", True, 4),
        ("reinforce_plus_plus_baseline", True, 4),
        ("grpo", False, 6),
        ("dapo", False, 6),
        ("gpg", False, 6),
        ("dapo", False, 4),
        ("gpg", False, 4),
    ],
)
def test_group_shards_match_unsplit_advantages_and_gradients(
    tmp_path, estimator, balance, rows
):
    torch.multiprocessing.spawn(
        _balanced_group_worker,
        args=((tmp_path / "groups").as_uri(), estimator, balance, rows),
        nprocs=2,
        join=True,
    )


def _group_shortfall_worker(rank, init_method):
    from datetime import timedelta

    import torch.distributed as dist
    from atomrl.algorithms.grpo import GRPOAlgorithm

    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=init_method,
        timeout=timedelta(seconds=30),
    )
    try:
        trainer = _rejection_trainer(False, "grpo", None)
        trainer._rank, trainer._world_size, trainer._is_distributed = rank, 2, True
        cfg = trainer.config
        cfg.num_training_steps = 2
        cfg.policy.train_global_batch_size = 4
        cfg.policy.max_response_length = 3
        cfg.algorithm.grpo.num_generations = 2
        cfg.algorithm.grpo.num_ppo_epochs = 1
        cfg.algorithm.grpo.kl_coeff = 0.0
        cfg.quantization.rollout_correction.rollout_rs = None
        cfg.val_steps = 0
        trainer._algorithm = GRPOAlgorithm(cfg)

        def rollout(step, *_):
            # As filter_groups can after max_num_gen_batches: one group kept
            # in the first step, then one group per rank.
            n = 2 if step == 0 else 4
            ids = torch.arange(1, n * 4 + 1).view(n, 4)
            scores = torch.tensor([1.0, 0.0, 0.0, 1.0][:n])
            return (
                ids,
                torch.ones_like(ids),
                [1] * n,
                scores,
                ["a"] * n,
                ["b"] * n,
                None,
                {},
            )

        trainer._collect_rollout_batch = rollout
        trainer._ref_model = torch.nn.Identity()
        trainer._compute_log_probs_for_model = lambda model, x, *a, **kw: torch.full(
            (len(x), 3), -1.0
        )
        trainer._optimizer = SimpleNamespace(
            param_groups=[{"lr": 0.0}], zero_grad=lambda **kw: None, step=lambda: None
        )
        trainer._update_lr = lambda step: None
        trainer._sync_rollout_weights = lambda: None
        trainer._dynamic_mini_batches = lambda batch, *a: [batch]
        updates, steps = [], []
        trainer._train_step = lambda batch, **kw: updates.append(batch) or {"loss": 0.0}
        trainer.callbacks = [
            SimpleNamespace(
                on_train_begin=lambda t: None,
                on_step_begin=lambda t, s: None,
                on_step_end=lambda t, s, m: steps.append((s, dict(m))),
                on_train_end=lambda t: None,
            )
        ]
        trainer.train()
        assert [s for s, _ in steps] == [0, 1]
        assert steps[0][1]["train/skipped_group_shortfall"] == 1.0
        assert "train/skipped_group_shortfall" not in steps[1][1]
        # Only the second step updates, on this rank's group of two rows.
        assert len(updates) == 1 and updates[0].batch_size == 2
    finally:
        dist.destroy_process_group()


def test_a_group_shortfall_skips_the_update_on_every_rank(tmp_path):
    torch.multiprocessing.spawn(
        _group_shortfall_worker,
        args=((tmp_path / "shortfall").as_uri(),),
        nprocs=2,
        join=True,
    )


def test_setup_refuses_fewer_groups_than_ranks():
    trainer = _rejection_trainer(False, "grpo", None)
    trainer._is_distributed, trainer._world_size = True, 4
    cfg = trainer.config
    cfg.policy.model_name = "unused"
    cfg.policy.train_global_batch_size = 6
    cfg.algorithm.grpo.num_generations = 2
    with pytest.raises(ValueError, match="3 prompt group.*4 training ranks"):
        trainer.setup()


@pytest.mark.parametrize("mode", ["seq-mean-token-mean", "token-mean"])
@pytest.mark.parametrize(("algo", "epochs"), [("grpo", 1), ("grpo", 2), ("dapo", 1)])
def test_non_ray_loss_reporting_is_independent_of_microbatch_size(algo, mode, epochs):
    from atomrl.algorithms.dapo import DAPOAlgorithm
    from atomrl.algorithms.grpo import GRPOAlgorithm

    def run(micro):
        trainer = _rejection_trainer(False, "remax", None)
        cfg = trainer.config
        cfg.algorithm.name = algo
        cfg.algorithm.grpo.num_generations = 2
        cfg.algorithm.grpo.num_ppo_epochs = epochs
        cfg.algorithm.grpo.kl_coeff = 0.1
        cfg.algorithm.dapo.num_generations = 2
        cfg.algorithm.dapo.kl_coeff = 0.1
        cfg.algorithm.dapo.dynamic_sampling = False
        cfg.algorithm.dapo.filter_groups.enable = False
        cfg.algorithm.dapo.overlong_reward_shaping = False
        cfg.algorithm.loss_agg_mode = mode
        cfg.algorithm.kl_penalty = "kl"
        cfg.val_steps = 0
        cfg.policy.train_global_batch_size = 2
        cfg.policy.train_micro_batch_size = micro
        cfg.policy.max_token_len_per_gpu = 0
        cfg.quantization.rollout_correction.rollout_rs = None
        seq = torch.ones(2, 2, dtype=torch.long)
        trainer._collect_rollout_batch = lambda *_: (
            seq,
            seq.clone(),
            [1, 1],
            torch.ones(2),
            ["a", "b"],
            ["c", "d"],
            None,
            {},
        )
        trainer._ref_model = torch.nn.Identity()
        trainer._compute_log_probs_for_model = lambda model, *a, **kw: torch.full(
            (2, 1), -1.5 if model is trainer._ref_model else -1.0
        )
        trainer._algorithm = (DAPOAlgorithm if algo == "dapo" else GRPOAlgorithm)(cfg)
        trainer._optimizer = SimpleNamespace(
            param_groups=[{"lr": 0.0}], zero_grad=lambda **kw: None, step=lambda: None
        )
        trainer._update_lr = lambda step: None
        trainer._sync_rollout_weights = lambda: None

        def update(batch, **kwargs):
            batch.meta["batch_num_tokens"] = batch.meta["full_batch_num_tokens"]
            batch.tensors["log_probs"] = batch["old_log_probs"]
            loss, metrics = trainer._algorithm.compute_loss(batch)
            return dict(
                metrics,
                loss=loss.item(),
                entropy_sum=float(batch.batch_size),
                entropy_tok=float(batch.batch_size),
            )

        trainer._train_step = update
        trainer.train()
        return trainer.last_metrics

    unsplit, split = run(2), run(1)
    # DAPO normalises advantages within the group, so at a ratio of 1 its
    # policy term is 0 and the KL term (0.1 * 0.5) carries the check.
    pg = -1.0 if algo == "grpo" else 0.0
    for key, value in {
        "loss": pg + 0.05,
        "loss_pg": pg,
        "loss_total": pg + 0.05,
        "kl": 0.5,
        "entropy": 1.0,
    }.items():
        assert unsplit[key] == pytest.approx(value)
        assert split[key] == pytest.approx(value)


def test_filtered_dapo_group_does_not_add_to_sequence_loss():
    from atomrl.algorithms.dapo import DAPOAlgorithm
    from atomrl.core.config import AtomRLConfig
    from atomrl.core.protocol import DataProto

    cfg = AtomRLConfig()
    cfg.algorithm.name = "dapo"
    cfg.algorithm.dapo.num_generations = 2
    cfg.algorithm.dapo.token_level_pg = False
    cfg.algorithm.dapo.kl_coeff = 0.1
    cfg.algorithm.kl_penalty = "kl"
    cfg.policy.max_response_length = 2
    ob = cfg.algorithm.dapo.overlong_buffer
    ob.enable = True
    ob.len = 1
    ob.penalty_factor = 2**-20
    algo = DAPOAlgorithm(cfg)
    batch = DataProto(
        tensors={
            "response_mask": torch.tensor([[0, 1], [1, 1], [1, 1], [1, 1]]),
            "rewards": torch.tensor([1.0, 1.0, 1.0, -1.0]),
            "log_probs": torch.full((4, 2), -1.0),
            "old_log_probs": torch.full((4, 2), -1.0),
            "ref_log_probs": torch.full((4, 2), -1.5),
        },
        meta={
            "response_lengths": [1, 2, 2, 2],
            "full_batch_num_tokens": 7,
            "global_batch_size": 4,
        },
    )
    algo.compute_advantages(batch)
    assert batch["dapo_sample_mask"].tolist() == [0.0, 0.0, 1.0, 1.0]
    actual, _ = algo.compute_loss(batch)
    batch["advantages"][:2] = 0
    expected, _ = algo.compute_loss(batch)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    "ray, backend", [(True, "fsdp2"), (True, "megatron_native"), (False, "fsdp2")]
)
@pytest.mark.parametrize(
    "dynamic, signal", [(True, True), (False, True), (True, False)]
)
def test_dynamic_groups_reach_the_update(ray, backend, dynamic, signal):
    from atomrl.algorithms.dapo import DAPOAlgorithm

    trainer = _rejection_trainer(ray, "dapo", None)
    cfg = trainer.config
    cfg.policy.training_backend = backend
    cfg.algorithm.name = "dapo"
    cfg.algorithm.dapo.dynamic_sampling = dynamic
    rc = cfg.quantization.rollout_correction
    rc.rollout_rs = None
    rc.rollout_is = "token"
    rc.rollout_is_threshold = "2"
    rc.rollout_is_batch_normalize = True
    cfg.val_steps = 0
    trainer._algorithm = DAPOAlgorithm(cfg)
    g = cfg.algorithm.dapo.num_generations
    n = 2 * g
    seq = torch.ones(n, 3, dtype=torch.long)
    scores = torch.ones(n)
    if signal:
        scores[-1] = -1.0
    # The first group is the one filtered out. Both paths correct the rollout
    # before the estimators, so its tokens count in the IS batch normalization.
    rollout = torch.full((n, 2), -1.0)
    rollout[:g] -= math.log(2)
    trainer._collect_rollout_batch = lambda *_: (
        seq,
        seq.clone(),
        [1] * n,
        scores,
        ["a"] * n,
        ["b"] * n,
        rollout,
        {},
    )
    old = torch.full((n, 2), -1.0)
    trainer._compute_log_probs_with_worker_group = lambda *a, **kw: (old, None)
    trainer._compute_log_probs_for_model = lambda *a, **kw: old
    expected = torch.ones(n, 2)
    if dynamic and signal:
        expected[:g] = 0
    kept = expected.bool()
    raw = (old - rollout).exp()
    weights = raw / raw.mean()

    class ReachedUpdate(Exception):
        pass

    def check(batch, **kwargs):
        torch.testing.assert_close(batch["response_mask"].float(), expected)
        tokens = batch.meta["batch_num_tokens" if ray else "full_batch_num_tokens"]
        assert tokens == int(expected.sum())
        assert batch.meta["response_lengths"] == [2] * n
        assert batch["attention_mask"].all()
        torch.testing.assert_close(batch["rollout_is_weights"][kept], weights[kept])
        raise ReachedUpdate

    if ray:
        trainer._update_actor_with_ray = check
    else:
        trainer._ref_model = torch.nn.Identity()
        trainer._optimizer = SimpleNamespace(
            param_groups=[{"lr": 0.0}], zero_grad=lambda **kw: None, step=lambda: None
        )
        trainer._update_lr = lambda step: None
        trainer._sync_rollout_weights = lambda: None
        trainer._dynamic_mini_batches = lambda batch, *a: [batch]
        trainer._train_step = check
    with pytest.raises(ReachedUpdate):
        trainer.train()


def test_balanced_shards_split_whole_groups_by_load():
    # Groups 0 and 1 are long, 2 and 3 short: contiguous halves would give the
    # ranks 45 and 10 of the 55 tokens.
    lengths = torch.tensor([12, 11, 10, 12, 3, 2, 2, 3])
    mask = (torch.arange(12) >= 12 - lengths[:, None]).long()
    trainer = _rejection_trainer(False, "grpo", None)
    trainer._world_size = 2
    trainer.config.policy.balance_batch = True
    shards = []
    for rank in range(2):
        trainer._rank = rank
        shard, _ = trainer._rollout_shard(mask, 2)
        shards.append(list(shard))
        # Whole prompt groups, each in rollout order.
        for k in range(0, len(shard), 2):
            assert shard[k] % 2 == 0 and shard[k + 1] == shard[k] + 1
    assert sorted(shards[0] + shards[1]) == list(range(8))
    assert sorted(int(lengths[s].sum()) for s in shards) == [27, 28]


@pytest.mark.parametrize("rows, group_size, split", [(6, 2, 2), (8, 2, 4), (5, 1, 2)])
def test_default_shards_keep_prompt_groups(rows, group_size, split):
    trainer = _rejection_trainer(False, "grpo", None)
    trainer._world_size = 2
    trainer.config.policy.balance_batch = False
    for rank, expected in enumerate([slice(0, split), slice(split, rows)]):
        trainer._rank = rank
        shard, metrics = trainer._rollout_shard(torch.ones(rows, 4), group_size)
        assert shard == expected
        assert not metrics


def test_megatron_native_only_options_are_listed_once() -> None:
    """Both MegatronConfig classes declare each megatron_native-only option
    alike, the trainer gates each one, and the actor worker passes each on
    with the dataclass default."""
    from dataclasses import fields

    from atomrl.core.config import MEGATRON_NATIVE_ONLY_OPTIONS, MegatronConfig
    from atomrl.engine.training.config import MegatronConfig as EngineMegatronConfig
    from atomrl.trainer.option_paths import OPTIONS
    from atomrl.workers import actor_worker

    def declared(cls) -> dict:
        return {
            f.name: (f.type, f.default)
            for f in fields(cls)
            if f.name in MEGATRON_NATIVE_ONLY_OPTIONS
        }

    assert set(declared(MegatronConfig)) == set(MEGATRON_NATIVE_ONLY_OPTIONS)
    assert declared(EngineMegatronConfig) == declared(MegatronConfig)
    for name in MEGATRON_NATIVE_ONLY_OPTIONS:
        assert f"policy.training.megatron_cfg.{name}" in OPTIONS
    assert actor_worker._NATIVE_ONLY_DEFAULTS == {
        name: default for name, (_, default) in declared(MegatronConfig).items()
    }


def test_ray_clip_fractions_are_weighted_by_response_tokens_across_dp(
    monkeypatch,
) -> None:
    """Both clip fractions are token-weighted with ppo_kl_tok; other metrics
    stay averaged over ranks."""
    from atomrl.core.protocol import DataProto

    monkeypatch.setitem(
        sys.modules,
        "ray",
        SimpleNamespace(put=lambda value: value, get=lambda refs: refs),
    )
    outputs = [
        {
            "actor/pg_clipfrac": 1.0,
            "actor/pg_clipfrac_lower": 0.0,
            "ppo_kl_tok": 1.0,
            "loss": 1.0,
        },
        {
            "actor/pg_clipfrac": 0.0,
            "actor/pg_clipfrac_lower": 0.5,
            "ppo_kl_tok": 9.0,
            "loss": 3.0,
        },
    ]
    trainer = object.__new__(RLTrainer)
    trainer._actor_wg = SimpleNamespace(
        num_workers=2,
        dp_rank_mapping=[0, 1],
        call_single_async=lambda rank, method, batch: outputs[rank],
        _collect_mask=None,
    )
    trainer.config = SimpleNamespace(
        controller=SimpleNamespace(ray=SimpleNamespace(actor=SimpleNamespace()))
    )
    batch = DataProto(tensors={"input_ids": torch.ones(2, 3, dtype=torch.long)})

    metrics = trainer._update_actor_with_ray(batch)

    assert metrics["actor/pg_clipfrac"] == pytest.approx(0.1)
    assert metrics["actor/pg_clipfrac_lower"] == pytest.approx(0.45)
    assert metrics["loss"] == pytest.approx(2.0)
