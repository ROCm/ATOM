# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Disk-only, immutable ModelRunner subclass selected by AITER_DSV41_PROFILE."""

from __future__ import annotations

import logging
import time

import torch

from atom.distributed.group_agreement import group_agree
from atom.model_engine.model_runner import ModelRunner
from atom.model_loader.weight_cache.export import run_post_load_hooks
from atom.model_ops.attentions.deepseek_v41 import backend
from atom.model_ops.blockscale import native_quant_linear
from atom.spec_decode.dspark_proposer import DSparkProposer
from atom.utils.backends import set_model_tag

from .dspark import DeepseekV41DSpark
from .flash_common import FlashRuntimeModel
from .flash_profile import FlashProfile, admit
from .runtime import DeepseekV41RuntimeModel

logger = logging.getLogger("atom")

# Representative smaller FlyDSL mxfp8_32 tuned dispatch bucket boundaries
# (58, 32, and 16 speculative sequences at 6 tokens/seq) warmed alongside the
# configured max speculative decode token count before memory profiling.
_CONTEXT_KV_TUNED_TOKEN_BUCKETS = (348, 192, 96)


class _FlashDSparkProposer(DSparkProposer):
    def __init__(
        self,
        atom_config,
        device,
        runner,
        *,
        draft_model_cls: type[DeepseekV41DSpark],
    ):
        self._draft_model_cls = draft_model_cls
        super().__init__(atom_config, device, runner)

    def _build_draft_model(self, model_class):
        del model_class
        return super()._build_draft_model(self._draft_model_cls)


class CompactMetadataBuilder(backend.DeepseekV41MetadataBuilder):
    def __init__(self, model_runner):
        from .flash_tp4 import FlashTp4RuntimeModel

        if not isinstance(model_runner.model, FlashTp4RuntimeModel):
            raise TypeError("Compact attention requires a loaded FlashTp4RuntimeModel")
        super().__init__(model_runner, side_stream_collective=False)


class CompactBackend(backend.DeepseekV41Backend):
    @staticmethod
    def get_builder_cls():
        return CompactMetadataBuilder


class FlashModelRunner(ModelRunner):
    _flash_profile: FlashProfile | None = None

    def _build_and_load_model(self, config, model_class, device):
        if model_class is not DeepseekV41RuntimeModel or config.load_dummy:
            raise ValueError("FlashModelRunner requires a native V4.1 checkpoint")
        profile = admit(config, device=device, check_groups=True)
        if profile is None:
            raise ValueError("FlashModelRunner requires AITER_DSV41_PROFILE")
        self._flash_profile = profile
        logger.info("Flash serving profile admitted: %s", profile.mode)
        if profile.mode == "tp4_c16":
            from .flash_tp4 import FlashTp4RuntimeModel

            flash_model_cls: type[FlashRuntimeModel] = FlashTp4RuntimeModel
        else:
            from .flash_dep4 import FlashDep4RuntimeModel

            flash_model_cls = FlashDep4RuntimeModel
        model = super()._build_and_load_model(config, flash_model_cls, device)
        if profile.mode == "tp4_c16":
            if self.attn_backend is not backend.DeepseekV41Backend:
                raise RuntimeError("Compact TP4 requires the native DeepseekV41Backend")
            self.attn_backend = CompactBackend
        return model

    def _build_and_load_drafter(self):
        if self._flash_profile is None:
            raise RuntimeError("FlashModelRunner must load target model before drafter")
        if self._flash_profile.mode == "tp4_c16":
            from .flash_tp4 import FlashTp4DSpark

            draft_model_cls: type[DeepseekV41DSpark] = FlashTp4DSpark
        else:
            from .flash_dep4 import FlashDep4DSpark

            draft_model_cls = FlashDep4DSpark
        torch.set_default_device(self.device)
        try:
            with set_model_tag("drafter"):
                drafter = _FlashDSparkProposer(
                    self.config,
                    self.device,
                    self,
                    draft_model_cls=draft_model_cls,
                )
        finally:
            torch.set_default_device(None)
        logger.info("Loading drafter model...")
        load_start = time.perf_counter()
        drafter.load_model(self.model)
        run_post_load_hooks(drafter.model)
        load_elapsed = time.perf_counter() - load_start
        logger.info(
            f"[{self.rank_name}] Drafter load done: "
            f"{self.config.speculative_config.method} "
            f"(weights loaded in {load_elapsed:.2f}s)"
        )
        return drafter

    def warmup_model(self):
        if self._flash_profile is not None and self._flash_profile.mode == "dep4":
            self._warmup_context_kv_gemm()
        return super().warmup_model()

    @torch.inference_mode()
    def _warmup_context_kv_gemm(self) -> None:
        if self.drafter is None:
            raise RuntimeError(
                "DEP4 Flash profile requires an initialized DSpark drafter"
            )
        fused = self.drafter.model._context_kv_fusion()
        if fused is None:
            raise RuntimeError(
                "DEP4 Flash profile requires native preshuffled context KV"
            )
        weight, scale, group_rows, width = fused
        hf_cfg = self.config.hf_config
        expected_width = hf_cfg.head_dim
        expected_shape = (
            hf_cfg.num_nextn_predict_layers * expected_width,
            hf_cfg.hidden_size,
        )
        if (
            weight.shape != expected_shape
            or width != expected_width
            or group_rows != 32
            or not weight.is_shuffled
        ):
            raise RuntimeError(
                f"Unexpected DSpark context-KV weight ABI: shape={tuple(weight.shape)} "
                f"(expected {expected_shape}), width={width}, group_rows={group_rows}, "
                f"shuffled={weight.is_shuffled}"
            )
        tokens_per_seq = self.config.speculative_config.num_speculative_tokens + 1
        max_tokens = self.config.max_num_seqs * tokens_per_seq
        bucket_tokens = (
            max_tokens,
            *(n for n in _CONTEXT_KV_TUNED_TOKEN_BUCKETS if n < max_tokens),
        )
        for num_tokens in bucket_tokens:
            hidden = torch.zeros(
                (num_tokens, weight.shape[1]),
                device=weight.device,
                dtype=torch.bfloat16,
            )
            native_quant_linear(
                hidden,
                weight,
                scale,
                weight_group_rows=group_rows,
                weight_preshuffled=weight.is_shuffled,
            )

    def _kv_budget_extra_reserve(self, total_bytes: int) -> int:
        del total_bytes
        reserve = self.model.placement_reserve_bytes(self.config)
        if reserve and self.rank == 0:
            logger.info(
                "Reserving %.2fGB for Flash %s placement",
                reserve / (1 << 30),
                self._flash_profile.mode if self._flash_profile else "unknown",
            )
        return reserve

    def other_weights_refusal(self) -> str:
        return "Flash serving weights are immutable; restart the worker."

    @torch.inference_mode()
    def capture_cudagraph(self, profile: bool = True):
        if self._flash_profile is None or self._flash_profile.mode != "dep4":
            return super().capture_cudagraph(profile=profile)
        from aiter.ops.dsv41_attn_mono import finish_capture as finish_attn_mono_capture
        from aiter.ops.dsv41_attn_mono import prepare_attn_mono
        from aiter.ops.dsv41_moe_pre_mono import (
            finish_capture as finish_moe_pre_mono_capture,
        )
        from aiter.ops.dsv41_moe_pre_mono import prepare_moe_pre_mono
        from aiter.ops.flydsl.dep4 import finish_capture as finish_dep4_capture

        group = None
        if torch.distributed.is_initialized():
            from aiter.dist.parallel_state import get_world_group

            world = get_world_group()
            if world.world_size > 1:
                group = world.cpu_group

        spec = self.config.speculative_config
        max_tokens = self.config.max_num_seqs * (spec.num_speculative_tokens + 1)
        prep_ok = False
        try:
            if not prepare_moe_pre_mono(self.device, max_rows=max_tokens):
                raise RuntimeError("Failed to prepare Flash DEP4 pre-MoE monokernels")
            if not self._tr_hybrid_active() and not prepare_attn_mono(
                self.device, max_rows=max_tokens
            ):
                raise RuntimeError("Failed to prepare Flash DEP4 attention monokernels")
            prep_ok = True
        finally:
            if group is not None and not group_agree(prep_ok, group) and prep_ok:
                raise RuntimeError("Peer failed to prepare Flash DEP4 monokernels")

        ok = False
        try:
            result = super().capture_cudagraph(profile=profile)
            finish_dep4_capture(self.device.index, self.rank)
            moe_stats = finish_moe_pre_mono_capture(self.device.index, self.rank)
            if (
                self.rank == 0
                and isinstance(moe_stats, dict)
                and moe_stats.get("prepared_devices")
            ):
                logger.info("dsv41 moe_pre_mono capture stats: %s", moe_stats)
            attn_stats = finish_attn_mono_capture(self.device.index, self.rank)
            if (
                self.rank == 0
                and isinstance(attn_stats, dict)
                and attn_stats.get("prepared_devices")
            ):
                logger.info("dsv41 attn_mono capture stats: %s", attn_stats)
            ok = True
        finally:
            if group is not None and not group_agree(ok, group) and ok:
                raise RuntimeError("Peer failed to finish DEP4 capture")
        return result
