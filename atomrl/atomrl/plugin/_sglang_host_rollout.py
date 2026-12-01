# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ZhangDanyang-AMD
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Shared ATOM rollout adapter for miles- and slime-style hosts."""

from __future__ import annotations

import importlib
import logging
from typing import Any

logger = logging.getLogger(__name__)


async def _score_samples(
    framework: str,
    args: Any,
    sample_groups: list[list[Any]],
) -> None:
    reward_module = importlib.import_module(f"{framework}.rollout.rm_hub")
    batched_async_rm = reward_module.batched_async_rm

    async def score(samples: list[Any]) -> None:
        rewards = await batched_async_rm(args, samples)
        if rewards is None or isinstance(rewards, (str, bytes, bytearray, dict)):
            raise TypeError(
                f"{framework} batched reward function returned "
                f"{type(rewards).__name__}, expected one reward per sample"
            )
        rewards = list(rewards)
        if len(rewards) != len(samples):
            raise ValueError(
                f"{framework} batched reward function returned {len(rewards)} "
                f"rewards for {len(samples)} samples"
            )
        for sample, reward in zip(samples, rewards, strict=True):
            if getattr(sample, "reward", None) is not None:
                raise ValueError("host reward pipeline attempted to overwrite a reward")
            sample.reward = reward

    if getattr(args, "group_rm", False):
        for group in sample_groups:
            await score(group)
        return

    pending = [
        sample
        for group in sample_groups
        for sample in group
        if getattr(sample, "reward", None) is None
    ]
    if pending:
        await score(pending)


def _prompt_token_ids(sample: Any, tokenizer: Any) -> list[int]:
    if sample.tokens:
        return list(sample.tokens)
    prompt = sample.prompt
    if isinstance(prompt, str):
        return list(tokenizer.encode(prompt))
    if isinstance(prompt, list):
        encoded = tokenizer.apply_chat_template(
            prompt,
            tokenize=True,
            add_generation_prompt=True,
            **getattr(sample, "apply_chat_template_kwargs", {}),
        )
        if hasattr(encoded, "keys"):
            encoded = encoded["input_ids"]
        if encoded and isinstance(encoded[0], list):
            encoded = encoded[0]
        return list(encoded)
    raise TypeError(f"unsupported prompt type: {type(prompt).__name__}")


def _apply_output(
    sample: Any,
    output: dict[str, Any],
    *,
    prompt_ids: list[int],
    tokenizer: Any,
    max_tokens: int,
    rollout_id: int,
) -> Any:
    token_ids = list(output.get("token_ids", []))
    logprobs = output.get("logprobs")
    text = output.get("text", "")
    sample.tokens = [*prompt_ids, *token_ids]
    sample.response = text or tokenizer.decode(token_ids, skip_special_tokens=True)
    sample.response_length = len(token_ids)
    sample.rollout_log_probs = (
        [float(value) for value in logprobs] if logprobs else None
    )
    sample.status = (
        sample.Status.TRUNCATED
        if len(token_ids) >= max_tokens
        else sample.Status.COMPLETED
    )
    sample.rollout_id = rollout_id
    return sample


def generate_rollout(
    framework: str,
    args: Any,
    rollout_id: int,
    data_source: Any,
    *,
    evaluation: bool = False,
):
    """Generate framework-native samples with public ATOM manager APIs."""
    manager = getattr(args, "_atomrl_atom_manager", None)
    if manager is None:
        raise RuntimeError(
            "args._atomrl_atom_manager is not set; call setup_atom_manager first"
        )

    base_types = importlib.import_module(f"{framework}.rollout.base_types")
    if evaluation:
        return base_types.RolloutFnEvalOutput(data={})

    import ray

    processing = importlib.import_module(f"{framework}.utils.processing_utils")
    model_path = getattr(args, "hf_checkpoint", None) or getattr(
        args, "model_name", None
    )
    if not model_path:
        raise ValueError("args must define 'hf_checkpoint' or 'model_name'")
    tokenizer = processing.load_tokenizer(
        model_path,
        trust_remote_code=True,
    )
    max_tokens = int(getattr(args, "rollout_max_response_len", 2048))
    batch_size = int(getattr(args, "rollout_batch_size", 1))
    servers = manager.servers
    if not servers:
        raise RuntimeError("ATOM manager has no rollout servers")

    manager.wake_all(tags=["weights", "kv_cache"])
    try:
        selector = rollout_id if framework == "vime" else batch_size
        sample_groups = data_source.get_samples(selector)
        results = [[] for _ in sample_groups]
        plans = []
        sample_index = 0
        for group_index, group in enumerate(sample_groups):
            for sample in group:
                prompt_ids = _prompt_token_ids(sample, tokenizer)
                sample_rollout_id = (
                    sample.index if framework in {"miles", "slime"} else rollout_id
                )
                server = servers[sample_index % len(servers)]
                sample_index += 1
                plans.append(
                    (
                        group_index,
                        sample,
                        prompt_ids,
                        sample_rollout_id,
                        server,
                    )
                )

        sampling_params = {
            "max_tokens": max_tokens,
            "temperature": getattr(args, "rollout_temperature", 1.0),
            "top_p": getattr(args, "rollout_top_p", 1.0),
            "top_k": getattr(args, "rollout_top_k", -1),
            "logprobs": 0,
        }
        max_in_flight = max(
            1,
            len(servers) * int(getattr(manager, "max_concurrency", 1)),
        )
        for offset in range(0, len(plans), max_in_flight):
            batch = plans[offset : offset + max_in_flight]
            refs = [
                server.generate_group.remote(
                    prompt=prompt_ids,
                    num_generations=1,
                    sampling_params=sampling_params.copy(),
                )
                for _, _, prompt_ids, _, server in batch
            ]
            grouped_outputs = ray.get(refs)
            for (
                group_index,
                sample,
                prompt_ids,
                sample_rollout_id,
                _,
            ), outputs in zip(batch, grouped_outputs, strict=True):
                if len(outputs) != 1:
                    raise RuntimeError(
                        "ATOM generate_group(num_generations=1) returned "
                        f"{len(outputs)} outputs"
                    )
                results[group_index].append(
                    _apply_output(
                        sample,
                        outputs[0],
                        prompt_ids=prompt_ids,
                        tokenizer=tokenizer,
                        max_tokens=max_tokens,
                        rollout_id=sample_rollout_id,
                    )
                )

        async_utils = importlib.import_module(f"{framework}.utils.async_utils")
        async_utils.run(_score_samples(framework, args, results))
        return base_types.RolloutFnTrainOutput(samples=results)
    finally:
        manager.sleep_all()
