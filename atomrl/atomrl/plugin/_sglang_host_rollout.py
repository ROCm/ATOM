# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ZhangDanyang-AMD
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Shared ATOM rollout adapter for miles- and slime-style hosts."""

from __future__ import annotations

import copy
import importlib
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)


def _get_tokenizer(
    manager: Any,
    framework: str,
    processing: Any,
    model_path: str,
) -> Any:
    """Reuse the host tokenizer for this manager and model."""
    cache = getattr(manager, "_atomrl_plugin_tokenizers", None)
    if cache is None:
        cache = {}
        manager._atomrl_plugin_tokenizers = cache
    key = (framework, model_path)
    if key not in cache:
        cache[key] = processing.load_tokenizer(
            model_path,
            trust_remote_code=True,
        )
    return cache[key]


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
        try:
            rewards = list(rewards)
        except TypeError as error:
            raise TypeError(
                f"{framework} batched reward function returned "
                f"{type(rewards).__name__}, expected one reward per sample"
            ) from error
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
            pending = [
                sample for sample in group if getattr(sample, "reward", None) is None
            ]
            if pending:
                await score(pending)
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


def _generate_eval(
    framework: str,
    args: Any,
    rollout_id: int,
    manager: Any,
    base_types: Any,
    tokenizer: Any,
) -> Any:
    if getattr(args, "group_rm", False):
        raise ValueError("group reward is not supported for evaluation")

    import ray

    processing = importlib.import_module(f"{framework}.utils.processing_utils")
    processor_loader = getattr(processing, "load_processor", None)
    processor = (
        processor_loader(
            getattr(args, "hf_checkpoint", None) or getattr(args, "model_name", None),
            trust_remote_code=True,
        )
        if processor_loader is not None
        else None
    )
    dataset_type = importlib.import_module(f"{framework}.utils.data").Dataset
    results: dict[str, dict[str, Any]] = {}
    sample_index = 0

    manager.wake_all(tags=["weights", "kv_cache"])
    try:
        for dataset_cfg in getattr(args, "eval_datasets", None) or []:
            dataset = dataset_type(
                path=dataset_cfg.path,
                tokenizer=tokenizer,
                processor=processor,
                max_length=getattr(args, "eval_max_prompt_len", None),
                prompt_key=getattr(dataset_cfg, "input_key", None),
                label_key=getattr(dataset_cfg, "label_key", None),
                multimodal_keys=getattr(dataset_cfg, "multimodal_keys", None),
                metadata_key=getattr(dataset_cfg, "metadata_key", None),
                tool_key=getattr(dataset_cfg, "tool_key", None),
                apply_chat_template=getattr(dataset_cfg, "apply_chat_template", None),
                apply_chat_template_kwargs=getattr(
                    dataset_cfg, "apply_chat_template_kwargs", None
                ),
            )
            samples = []
            prompt_ids = []
            repeat = int(getattr(dataset_cfg, "n_samples_per_eval_prompt", 1))
            for prompt_sample in dataset.samples:
                for _ in range(repeat):
                    sample = copy.deepcopy(prompt_sample)
                    sample.index = sample_index
                    sample_index += 1
                    inject_metadata = getattr(dataset_cfg, "inject_metadata", None)
                    if inject_metadata is not None:
                        sample.metadata = inject_metadata(
                            getattr(sample, "metadata", None)
                        )
                    sample.custom_rm_path = getattr(dataset_cfg, "custom_rm_path", None)
                    samples.append(sample)
                    prompt_ids.append(_prompt_token_ids(sample, tokenizer))

            max_tokens = int(dataset_cfg.max_response_len)
            sampling_params = {
                "max_tokens": max_tokens,
                "temperature": dataset_cfg.temperature,
                "top_p": dataset_cfg.top_p,
                "top_k": dataset_cfg.top_k,
                "logprobs": 0,
            }
            outputs = []
            max_in_flight = max(
                1,
                len(manager.servers) * int(getattr(manager, "max_concurrency", 1)),
            )
            for offset in range(0, len(prompt_ids), max_in_flight):
                batch_ids = prompt_ids[offset : offset + max_in_flight]
                refs = [
                    manager.servers[
                        (offset + index) % len(manager.servers)
                    ].generate_group.remote(
                        prompt=ids,
                        num_generations=1,
                        sampling_params=sampling_params.copy(),
                    )
                    for index, ids in enumerate(batch_ids)
                ]
                outputs.extend(ray.get(refs))
            for sample, ids, grouped_output in zip(
                samples, prompt_ids, outputs, strict=True
            ):
                if len(grouped_output) != 1:
                    raise RuntimeError(
                        "ATOM generate_group(num_generations=1) returned "
                        f"{len(grouped_output)} outputs"
                    )
                _apply_output(
                    sample,
                    grouped_output[0],
                    prompt_ids=ids,
                    tokenizer=tokenizer,
                    max_tokens=max_tokens,
                    rollout_id=rollout_id,
                )

            async_utils = importlib.import_module(f"{framework}.utils.async_utils")
            async_utils.run(_score_samples(framework, args, [samples]))
            reward_key = getattr(args, "eval_reward_key", None) or getattr(
                args, "reward_key", None
            )
            results[dataset_cfg.name] = {
                "rewards": [
                    sample.reward if not reward_key else sample.reward[reward_key]
                    for sample in samples
                ],
                "truncated": [
                    sample.status == sample.Status.TRUNCATED for sample in samples
                ],
                "samples": samples,
            }
    finally:
        manager.sleep_all()

    return base_types.RolloutFnEvalOutput(data=results)


def _resolve_manager(args: Any) -> Any:
    manager = getattr(args, "_atomrl_atom_manager", None)
    if manager is not None:
        return manager
    from atomrl.plugin import _atom_service

    if _atom_service.atom_rollout_enabled():
        return _atom_service.service_manager()
    raise RuntimeError(
        "no ATOM rollout manager: set ATOMRL_PLUGIN_ROLLOUT=atom with the AtomRL "
        "Megatron init hook, or attach args._atomrl_atom_manager"
    )


def _sample_groups(data_source: Any, count: int) -> list[list[Any]]:
    getter = getattr(data_source, "get_samples", data_source)
    return list(getter(count))


def _keep_group(filter_fn: Any, args: Any, group: list[Any]) -> bool:
    if filter_fn is None:
        return True
    output = filter_fn(args, group)
    return bool(getattr(output, "keep", output))


def generate_rollout(
    framework: str,
    args: Any,
    rollout_id: int,
    data_source: Any,
    *,
    evaluation: bool = False,
):
    """Generate framework-native samples with public ATOM manager APIs."""
    manager = _resolve_manager(args)

    base_types = importlib.import_module(f"{framework}.rollout.base_types")
    processing = importlib.import_module(f"{framework}.utils.processing_utils")
    model_path = getattr(args, "hf_checkpoint", None) or getattr(
        args, "model_name", None
    )
    if not model_path:
        raise ValueError("args must define 'hf_checkpoint' or 'model_name'")
    tokenizer = _get_tokenizer(manager, framework, processing, model_path)
    if evaluation:
        return _generate_eval(
            framework,
            args,
            rollout_id,
            manager,
            base_types,
            tokenizer,
        )

    import ray

    max_tokens = int(getattr(args, "rollout_max_response_len", 2048))
    batch_size = int(getattr(args, "rollout_batch_size", 1))
    servers = manager.servers
    if not servers:
        raise RuntimeError("ATOM manager has no rollout servers")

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
    filter_path = getattr(args, "dynamic_sampling_filter_path", None)
    filter_fn = _load_function(framework, filter_path) if filter_path else None
    request_size = int(getattr(args, "over_sampling_batch_size", None) or batch_size)
    max_rounds = int(os.environ.get("ATOMRL_PLUGIN_MAX_SAMPLING_ROUNDS", 10))

    def generate_groups(sample_groups: list[list[Any]]) -> list[list[Any]]:
        plans = []
        for group_index, group in enumerate(sample_groups):
            if not group:
                continue
            prompt_ids = _prompt_token_ids(group[0], tokenizer)
            plans.append((group_index, prompt_ids, servers[group_index % len(servers)]))
        results: list[list[Any]] = [[] for _ in sample_groups]
        for offset in range(0, len(plans), max_in_flight):
            batch = plans[offset : offset + max_in_flight]
            refs = [
                server.generate_group.remote(
                    prompt=prompt_ids,
                    num_generations=len(sample_groups[group_index]),
                    sampling_params=sampling_params.copy(),
                )
                for group_index, prompt_ids, server in batch
            ]
            for (group_index, prompt_ids, _), outputs in zip(
                batch, ray.get(refs), strict=True
            ):
                group = sample_groups[group_index]
                if len(outputs) != len(group):
                    raise RuntimeError(
                        f"ATOM generate_group(num_generations={len(group)}) "
                        f"returned {len(outputs)} outputs"
                    )
                results[group_index] = [
                    _apply_output(
                        sample,
                        output,
                        prompt_ids=prompt_ids,
                        tokenizer=tokenizer,
                        max_tokens=max_tokens,
                        rollout_id=(
                            sample.index
                            if framework in {"miles", "slime"}
                            else rollout_id
                        ),
                    )
                    for sample, output in zip(group, outputs, strict=True)
                ]
        async_utils = importlib.import_module(f"{framework}.utils.async_utils")
        async_utils.run(_score_samples(framework, args, results))
        return results

    manager.wake_all(tags=["weights", "kv_cache"])
    try:
        kept: list[list[Any]] = []
        for _ in range(max_rounds if filter_fn is not None else 1):
            wanted = request_size if filter_fn is not None else batch_size - len(kept)
            for group in generate_groups(_sample_groups(data_source, wanted)):
                if len(kept) < batch_size and _keep_group(filter_fn, args, group):
                    kept.append(group)
            if len(kept) >= batch_size:
                break
        if filter_fn is not None and len(kept) < batch_size:
            raise RuntimeError(
                f"dynamic sampling kept {len(kept)} of {batch_size} groups after "
                f"{max_rounds} rounds; raise ATOMRL_PLUGIN_MAX_SAMPLING_ROUNDS"
            )
        return base_types.RolloutFnTrainOutput(samples=kept)
    finally:
        manager.sleep_all()


def _load_function(framework: str, path: Any) -> Any:
    # miles wraps function paths in a ``CustomFunctionConfig``.
    path = getattr(path, "path", path)
    module_name, _, attr = path.rpartition(".")
    if not module_name:
        raise ValueError(f"{framework} function path {path!r} has no module")
    return getattr(importlib.import_module(module_name), attr)
