# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Online Qwen3 DSpark draft ownership for an actor worker."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import nn


def _resolve_policy_lm_head(module: nn.Module) -> torch.Tensor:
    named = dict(module.named_parameters())
    matches = [
        parameter
        for name, parameter in named.items()
        if name == "lm_head.weight" or name.endswith(".lm_head.weight")
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected exactly one policy lm_head.weight, found {len(matches)}"
        )
    return matches[0]


class PolicyWeightProvider:
    """Gather and cache only the detached, draft-dtype policy LM head."""

    def __init__(
        self,
        policy_module: nn.Module,
        *,
        target_dtype: torch.dtype,
        parameter_resolver: Callable[
            [nn.Module], torch.Tensor
        ] = _resolve_policy_lm_head,
        dtensor_type: type | tuple[type, ...] | None = None,
    ) -> None:
        self.policy_module = policy_module
        self.target_dtype = target_dtype
        self.parameter_resolver = parameter_resolver
        if dtensor_type is None:
            from torch.distributed.tensor import DTensor

            dtensor_type = DTensor
        self.dtensor_type = dtensor_type
        self._snapshot: torch.Tensor | None = None
        self.snapshot_count = 0

    def begin_train_batch(self) -> None:
        self.invalidate()

    def snapshot(self) -> torch.Tensor:
        if self._snapshot is None:
            head = self.parameter_resolver(self.policy_module)
            if isinstance(head, self.dtensor_type):
                head = head.to(dtype=self.target_dtype).full_tensor()
                self._snapshot = head.detach()
            else:
                self._snapshot = head.detach().to(dtype=self.target_dtype)
            self.snapshot_count += 1
        return self._snapshot

    def invalidate(self) -> None:
        self._snapshot = None


class DraftTrainer:
    """Own a draft model and its optimizer independently of the policy."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        config: Any,
        weight_provider: PolicyWeightProvider,
        *,
        max_grad_norm: float,
        target_layer_ids: tuple[int, ...] = (),
        mask_token_id: int = 0,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.weight_provider = weight_provider
        self.max_grad_norm = float(max_grad_norm)
        self.loss_weight = float(config.loss_weight)
        self.target_layer_ids = target_layer_ids
        self.mask_token_id = int(mask_token_id)

    def begin_train_batch(self) -> None:
        self.weight_provider.begin_train_batch()
        self.optimizer.zero_grad(set_to_none=True)
        self.model.train()

    def finish_train_batch(self, *, step_applied: bool) -> None:
        del step_applied
        self.weight_provider.invalidate()

    def zero_grad(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)

    def compute_loss(self, teacher_batch: Any) -> tuple[torch.Tensor, dict[str, float]]:
        lm_head_weight = self.weight_provider.snapshot()
        result = self.model(
            teacher_batch,
            lm_head_weight=lm_head_weight,
            ce_alpha=float(self.config.ce_loss_alpha),
            l1_alpha=float(self.config.l1_loss_alpha),
            conf_alpha=float(self.config.confidence_loss_alpha),
            decay_gamma=float(self.config.loss_decay_gamma),
        )
        loss = result["total_loss"]
        metrics: dict[str, float] = {}
        for source, target in (
            ("total_loss", "loss"),
            ("ce_loss", "ce_loss"),
            ("tv_loss", "tv_loss"),
            ("conf_loss", "conf_loss"),
        ):
            value = result.get(source)
            if value is not None:
                metrics[target] = float(torch.as_tensor(value).detach())
        return loss, metrics

    def compute_grad_norm(self) -> torch.Tensor:
        clip = getattr(self.optimizer, "clip_grad_norm", None)
        if callable(clip):
            norm = clip(self.max_grad_norm)
        else:
            try:
                from atomrl.utils.fsdp_utils import fsdp2_clip_grad_norm_

                norm = fsdp2_clip_grad_norm_(
                    self.model.parameters(), max_norm=self.max_grad_norm
                )
            except RuntimeError:
                norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.max_grad_norm
                )
        if hasattr(norm, "full_tensor"):
            norm = norm.full_tensor()
        return torch.as_tensor(norm)

    def apply_optimizer_step(self) -> None:
        prepared_step = getattr(self.optimizer, "step_after_grad_norm", None)
        if callable(prepared_step):
            prepared_step()
        else:
            self.optimizer.step()

    def step_scheduler(self) -> None:
        if self.scheduler is not None:
            self.scheduler.step()


def _config_value(config: Any, name: str, default: Any = None) -> Any:
    return getattr(config, name, default)


def _validate_geometry(
    draft_config: Any, policy_config: Any, target_layer_ids: tuple[int, ...]
) -> None:
    for name in (
        "hidden_size",
        "vocab_size",
        "num_attention_heads",
        "num_key_value_heads",
    ):
        draft_value = _config_value(draft_config, name)
        policy_value = _config_value(policy_config, name)
        if draft_value != policy_value:
            raise ValueError(
                f"draft {name}={draft_value} does not match policy {name}={policy_value}"
            )
    draft_head_dim = _config_value(
        draft_config,
        "head_dim",
        draft_config.hidden_size // draft_config.num_attention_heads,
    )
    policy_head_dim = _config_value(
        policy_config,
        "head_dim",
        policy_config.hidden_size // policy_config.num_attention_heads,
    )
    if draft_head_dim != policy_head_dim:
        raise ValueError(
            f"draft head_dim={draft_head_dim} does not match "
            f"policy head_dim={policy_head_dim}"
        )
    architecture = tuple(_config_value(draft_config, "architectures", ()) or ())
    if architecture != ("Qwen3DSparkModel",):
        raise ValueError(
            "draft checkpoint architectures must be exactly ['Qwen3DSparkModel']"
        )
    configured_taps = tuple(
        int(value)
        for value in (_config_value(draft_config, "target_layer_ids", ()) or ())
    )
    if configured_taps and configured_taps != target_layer_ids:
        raise ValueError(
            f"draft target_layer_ids={configured_taps} do not match "
            f"policy.draft.target_layer_ids={target_layer_ids}"
        )
    policy_layers = int(policy_config.num_hidden_layers)
    if any(layer < 0 or layer >= policy_layers for layer in target_layer_ids):
        raise ValueError(
            f"draft target_layer_ids must be within policy's {policy_layers} layers"
        )


def build_qwen3_dspark_trainer(
    policy_module: nn.Module,
    policy_config: Any,
    draft_config: Any,
    *,
    total_steps: int,
    device: torch.device,
    dtype: torch.dtype,
    max_grad_norm: float = 1.0,
    config_loader: Callable[[str], Any] | None = None,
    model_factory: Callable[..., nn.Module] | None = None,
    checkpoint_loader: Callable[[nn.Module, str], Any] | None = None,
    optimizer_builder: Callable[..., tuple[torch.optim.Optimizer, Any]] | None = None,
    optimizer_policy: Any | None = None,
    checkpoint_path_resolver: Callable[[str], str] | None = None,
    fsdp_config: dict[str, Any] | None = None,
    distributed_wrapper: Callable[[nn.Module, dict[str, Any]], nn.Module] | None = None,
    world_size: int | None = None,
) -> DraftTrainer:
    """Strictly construct the official online Qwen3 DSpark trainer."""
    if config_loader is None:
        from transformers import AutoConfig

        def config_loader(path: str) -> Any:
            return AutoConfig.from_pretrained(path, trust_remote_code=True)

    if model_factory is None:
        from atomrl.models import Qwen3DSparkModel

        model_factory = Qwen3DSparkModel
    if checkpoint_loader is None:
        from atomrl.models.dspark_hf_import import load_dspark_from_hf

        checkpoint_loader = load_dspark_from_hf
    if optimizer_builder is None:
        from atomrl.trainer.dspark_optimizer import build_dspark_optimizer

        optimizer_builder = build_dspark_optimizer
    if checkpoint_path_resolver is None:
        from huggingface_hub import snapshot_download

        def checkpoint_path_resolver(model_id: str) -> str:
            return snapshot_download(
                repo_id=model_id,
                allow_patterns=[
                    "config.json",
                    "*.safetensors",
                    "*.safetensors.index.json",
                ],
            )

    model_name = str(draft_config.model_name)
    checkpoint_path = (
        model_name
        if Path(model_name).is_dir()
        else checkpoint_path_resolver(model_name)
    )
    hf_config = config_loader(checkpoint_path)
    target_layer_ids = tuple(int(value) for value in draft_config.target_layer_ids)
    _validate_geometry(hf_config, policy_config, target_layer_ids)

    head_dim = _config_value(
        hf_config,
        "head_dim",
        hf_config.hidden_size // hf_config.num_attention_heads,
    )
    mask_token_id = int(_config_value(hf_config, "mask_token_id", 151669))
    if mask_token_id < 0 or mask_token_id >= int(hf_config.vocab_size):
        raise ValueError(
            f"draft mask_token_id={mask_token_id} is outside vocab_size="
            f"{hf_config.vocab_size}"
        )
    model = model_factory(
        hidden_dim=int(hf_config.hidden_size),
        vocab_size=int(hf_config.vocab_size),
        num_heads=int(hf_config.num_attention_heads),
        num_kv_heads=int(hf_config.num_key_value_heads),
        num_layers=int(hf_config.num_hidden_layers),
        target_layer_ids=target_layer_ids,
        block_size=int(_config_value(hf_config, "block_size", 7)),
        ffn_dim=int(hf_config.intermediate_size),
        head_dim=int(head_dim),
        rms_norm_eps=float(_config_value(hf_config, "rms_norm_eps", 1e-6)),
        rope_theta=float(_config_value(hf_config, "rope_theta", 1_000_000.0)),
        max_position_embeddings=int(
            _config_value(hf_config, "max_position_embeddings", 40960)
        ),
        anchor_num=int(draft_config.num_anchors),
        markov_rank=int(_config_value(hf_config, "markov_rank", 256)),
        enable_confidence_head=float(draft_config.confidence_loss_alpha) > 0,
        mask_token_id=mask_token_id,
    )
    checkpoint_loader(model, checkpoint_path)
    model = model.to(device=device, dtype=dtype)

    if world_size is None:
        world_size = (
            torch.distributed.get_world_size()
            if torch.distributed.is_initialized()
            else 1
        )
    if world_size > 1:
        wrapping_config = dict(fsdp_config or {})
        wrapping_config["enabled"] = True
        wrapping_config["strategy"] = "full_shard"
        if distributed_wrapper is None:
            from atomrl.engine.training.fsdp_backend import FSDP2Backend

            def distributed_wrapper(
                value: nn.Module, config: dict[str, Any]
            ) -> nn.Module:
                return FSDP2Backend.apply_fsdp2(value, config)

        model = distributed_wrapper(model, wrapping_config)

    try:
        optimizer, scheduler = optimizer_builder(
            model,
            optimizer_policy or draft_config,
            total_steps=total_steps,
            learning_rate=float(draft_config.learning_rate),
        )
    except TypeError as exc:
        if "learning_rate" not in str(exc):
            raise
        optimizer, scheduler = optimizer_builder(
            model, optimizer_policy or draft_config, total_steps=total_steps
        )
    return DraftTrainer(
        model,
        optimizer,
        scheduler,
        draft_config,
        PolicyWeightProvider(policy_module, target_dtype=dtype),
        max_grad_norm=max_grad_norm,
        target_layer_ids=target_layer_ids,
        mask_token_id=mask_token_id,
    )


__all__ = [
    "DraftTrainer",
    "PolicyWeightProvider",
    "build_qwen3_dspark_trainer",
]
