# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

###############################################################################
#
# See LICENSE for license information.
###############################################################################

"""Unified Lumen configuration — single dataclass covering quantization,
attention, norm replacement, and execution/fusion features.

Usage::

    from atomrl.lumen.config import LumenConfig

    # Programmatic — flat kwargs, one call
    cfg = LumenConfig(format="fp8_e4m3", scaling="delayed",
                      fp8_attn="dpa", lumen_norm=True, fused_mlp=True)
    cfg.enable(model)

    # From CLI argparse namespace
    cfg = LumenConfig.from_args(args)
    cfg.enable(model, dp_group=dp_group)
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field, fields

from atomrl.lumen import sdpa_switches

logger = logging.getLogger(__name__)


def _rank0_print(msg: str) -> None:
    try:
        import torch.distributed as dist

        if dist.is_initialized() and dist.get_rank() != 0:
            return
    except (AssertionError, RuntimeError):
        pass
    logger.info(msg)


def _is_megatron_model(model) -> bool:
    """True when *model* is (or wraps) a Megatron-Core module.

    Looks at the outermost wrapper and the module it wraps, so it works for a
    bare ``GPTModel`` and for ``DistributedDataParallel(GPTModel)`` without
    importing Megatron.
    """
    for module in (model, getattr(model, "module", None)):
        if module is not None and type(module).__module__.startswith("megatron."):
            return True
    return False


# ---------------------------------------------------------------------------
# Arg-name mapping: LumenConfig field → argparse attribute name(s)
# ---------------------------------------------------------------------------

_ARG_MAP: dict[str, tuple[str, ...]] = {
    "format": ("linear_fp8_format", "lumen_fp8_format"),
    "scaling": ("linear_fp8_scaling",),
    "block_size": ("linear_fp8_block_size",),
    "amax_algo": ("linear_fp8_amax_algo",),
    "margin": ("linear_fp8_margin",),
    "reduce_amax": ("linear_fp8_reduce_amax",),
    "history_len": ("linear_fp8_amax_history",),
    "quantize_activation": ("linear_fp8_activation",),
    "fp8_wgrad": ("linear_fp8_wgrad",),
    "cache_frozen_weight": ("linear_fp8_cache_frozen_weight",),
    "bpreshuffle_gemm": ("linear_fp8_bpreshuffle",),
    "quantize_grad": ("grad_quant_type",),
    "quantize_output_layer": (
        "linear_fp8_quantize_output_layer",
        "quantize_output_layer",
    ),
    "first_last_layers_bf16": ("first_last_layers_bf16",),
    "num_layers_at_start_in_bf16": ("num_layers_at_start_in_bf16",),
    "num_layers_at_end_in_bf16": ("num_layers_at_end_in_bf16",),
    "num_layers": ("num_layers",),
    "use_sdma": ("use_sdma",),
    "fp8_attn": ("lumen_fp8_attn",),
    "attn_backend": ("lumen_attn_backend",),
    "attn_quant_type": ("lumen_fp8_quant_type",),
    "lumen_norm": ("lumen_norm",),
    "sdpa_route": ("lumen_sdpa_route",),
    "sdpa_backward": ("lumen_sdpa_backward",),
    "sdpa_triton_forward_min_seq": ("lumen_sdpa_triton_forward_min_seq",),
    "hf_attn_patch": ("hf_attn_patch",),
    "lumen_linear": ("lumen_linear",),
    "aiter_conv": ("lumen_aiter_conv", "aiter_conv"),
    "dit_sdpa_efficient": ("lumen_dit_sdpa_efficient",),
    "dit_sdpa_triton_forward": ("lumen_dit_sdpa_triton_forward",),
    "diffusers_rmsnorm_fuse": ("lumen_diffusers_rmsnorm_fuse",),
    "local_shard_adamw": ("lumen_local_shard_adamw",),
    "sonic_moe": ("lumen_sonic_moe",),
    "fused_router": ("lumen_fused_router",),
    "moe_dispatch_overlap": (
        "lumen_moe_dispatch_overlap",
        "moe_dispatch_overlap",
    ),
    "moe_global_expert_layout": (
        "lumen_moe_global_expert_layout",
        "moe_global_expert_layout",
    ),
    "fused_mlp": ("lumen_fused_mlp",),
    "fp8_activation_store": ("lumen_fp8_activation_store",),
    "cpu_offload": ("lumen_cpu_offload",),
    "delay_wgrad": ("lumen_delay_wgrad",),
    "gradient_accumulation_fusion": ("lumen_gradient_accumulation_fusion",),
    "fp8_param_gather": ("lumen_fp8_param_gather",),
    "fp8_weight_cache": ("lumen_fp8_weight_cache",),
    "fused_rope": ("lumen_fused_rope",),
    "hip_graphs": ("lumen_hip_graphs",),
    "fp8_checkpoint": ("lumen_fp8_checkpoint",),
    "fp8_param_manager": ("fp8_param_manager",),
    "lora_rank": ("lora_rank",),
    "lora_alpha": ("lora_alpha",),
    "lora_dropout": ("lora_dropout",),
    "use_8bit_adam": ("use_8bit_adam",),
}


def check_linear_quant_exclusive(linear_fp8, linear_fp4) -> None:
    """Refuse a config that asks for FP8 and FP4 linears at once.

    Lives here rather than only inside ``from_args`` because not every consumer
    goes through it: the RL dataclasses are constructed directly and several
    call sites read ``args.linear_fp4`` off the namespace. With the check in one
    place they all reach it, and the two flags are also mutually exclusive at
    the Megatron parser so the common case fails before any model is built.
    """
    if linear_fp8 and linear_fp4:
        raise ValueError(
            "--linear-fp8 and --linear-fp4 are mutually exclusive: FP4 selects the "
            "fixed MXFP4 recipe and cannot share the FP8 format selector. Pick one."
        )


@dataclass
class LumenConfig:
    """Unified configuration for all Lumen training features.

    Groups functionality behind a single flat interface:

    * **Tier 0 — Weight storage & adapters:** ``fp8_param_manager``,
      ``lora_rank`` / ``lora_alpha`` / ``lora_dropout``.  Applied first
      (FP8ParamManager before LoRA) so adapter weights stay BF16.
    * **Tier 1 — Linear quantization:** ``format``, ``scaling``, ``block_size``, etc.
      These are forwarded to :class:`~atomrl.lumen.quantize.QuantConfig`.
    * **Tier 2 — Attention FP8 & norms:** ``fp8_attn``, ``attn_backend``,
      ``attn_quant_type``, ``lumen_norm``.
    * **Tier 3 — Execution / fusion:** ``fused_mlp``, ``cpu_offload``,
      ``delay_wgrad``, ``hip_graphs``, etc.
    * **Optimizer hint:** ``use_8bit_adam`` — not applied to the model,
      read by the trainer to select 8-bit Adam from bitsandbytes.
    """

    # -- Tier 1: Linear quantization (forwarded to QuantConfig) --
    format: str = "fp8_e4m3"
    scaling: str = "delayed"
    # ``None`` means the format default: 128 for FP8 block recipes and the
    # spec-mandated 32 for MXFP4. Keeping the sentinel is what lets an explicit
    # invalid MXFP4 value reach QuantConfig and fail instead of being silently
    # rewritten to 32.
    block_size: int | None = None
    amax_algo: str = "max"
    margin: int = 0
    reduce_amax: bool = False
    history_len: int = 16
    quantize_activation: bool = True
    fp8_wgrad: bool = True
    cache_frozen_weight: bool = False
    bpreshuffle_gemm: bool = False
    quantize_grad: str | None = None
    quantize_output_layer: bool = False
    first_last_layers_bf16: bool = False
    num_layers_at_start_in_bf16: int = 1
    num_layers_at_end_in_bf16: int = 1
    num_layers: int = 0
    use_sdma: bool = False

    # -- Tier 2: Attention FP8 --
    fp8_attn: str = "none"
    # auto | triton | csrc | asm | opus, or a concrete aiter_* kernel
    # (sdpa_switches.ATTN_BACKEND_NAMES). None: LUMEN_ATTN_BACKEND, else "auto".
    attn_backend: str | None = None
    attn_quant_type: str = "blockwise"

    # -- Tier 2: Norm replacement --
    lumen_norm: bool = False

    # -- Tier 2: SDPA kernel dispatch (sdpa_switches) --
    # none | lumen; None: LUMEN_SDPA_ROUTE, else "none".
    sdpa_route: str | None = None
    # Qualifying calls of at least this many tokens run AITER's Triton forward;
    # 0 is off. None: LUMEN_SDPA_TRITON_FORWARD_MIN_SEQ, else 0.
    sdpa_triton_forward_min_seq: int | None = None
    # default | efficient; None: LUMEN_SDPA_BACKWARD, else "default".
    sdpa_backward: str | None = None
    # Deprecated: hf_attn_patch=True is sdpa_route="lumen". After __post_init__ the
    # deprecated fields read as the equivalent booleans.
    hf_attn_patch: bool | None = None

    # -- Tier 2: Linear GEMM patching (BF16) --
    lumen_linear: bool = False

    # -- Tier 2: Conv2d/Conv3d (AITER forward, PyTorch backward) --
    aiter_conv: bool = False

    # -- Tier 2: Diffusion-model attention and norm routing --
    # Deprecated: dit_sdpa_efficient=True is sdpa_backward="efficient",
    # dit_sdpa_triton_forward=True is sdpa_triton_forward_min_seq=1024.
    dit_sdpa_efficient: bool | None = None
    dit_sdpa_triton_forward: bool | None = None
    diffusers_rmsnorm_fuse: bool = False

    # -- Tier 3: FSDP2 local-shard optimizer fast path --
    local_shard_adamw: bool = False

    # -- Tier 2: Megatron MoE expert replacement --
    sonic_moe: bool = False

    # -- Tier 2: Megatron fused router function patch --
    fused_router: bool = False

    # -- Tier 3: MoE dispatch metadata overlap --
    moe_dispatch_overlap: bool = False
    moe_global_expert_layout: bool = False

    # -- Tier 3: Execution / fusion --
    fused_mlp: bool = False
    fp8_activation_store: bool = False
    cpu_offload: bool = False
    delay_wgrad: bool = False
    gradient_accumulation_fusion: bool = False
    fp8_param_gather: bool = False
    fp8_weight_cache: bool = False
    fused_rope: bool = False
    hip_graphs: bool = False
    fp8_checkpoint: bool = False

    # -- Tier 0: FP8 weight storage (applied before everything else) --
    fp8_param_manager: bool = False

    # -- Tier 0: LoRA via HuggingFace PEFT (after FP8ParamManager) --
    lora_rank: int = 0
    lora_alpha: float = 32.0
    lora_dropout: float = 0.1
    lora_target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )

    # -- Optimizer hint (not applied to model, read by trainer) --
    use_8bit_adam: bool = False

    def __post_init__(self):
        sw = sdpa_switches
        if self.sdpa_route is not None:
            sw.check_legacy(
                "hf_attn_patch",
                self.hf_attn_patch,
                self.sdpa_route == "lumen",
                f"sdpa_route={self.sdpa_route!r}",
            )
        route = sw.resolve(
            "sdpa_route",
            self.sdpa_route,
            sw.legacy_route(self.hf_attn_patch),
            "hf_attn_patch",
            sw.ENV_SDPA_ROUTE,
            sw.SDPA_ROUTES,
            "none",
        )
        triton_min_seq = sw.resolve_triton_forward_min_seq(
            self.sdpa_triton_forward_min_seq, self.dit_sdpa_triton_forward
        )
        if self.sdpa_backward is not None:
            sw.check_legacy(
                "dit_sdpa_efficient",
                self.dit_sdpa_efficient,
                self.sdpa_backward == "efficient",
                f"sdpa_backward={self.sdpa_backward!r}",
            )
        legacy_backward = (
            None
            if self.dit_sdpa_efficient is None
            else ("efficient" if self.dit_sdpa_efficient else "default")
        )
        backward = sw.resolve(
            "sdpa_backward",
            self.sdpa_backward,
            legacy_backward,
            "dit_sdpa_efficient",
            sw.ENV_SDPA_BACKWARD,
            sw.SDPA_BACKWARDS,
            "default",
        )
        backend = sw.resolve_attn_backend_name(self.attn_backend)
        self.sdpa_route = route[0]
        self.sdpa_triton_forward_min_seq = triton_min_seq[0]
        self.sdpa_backward = backward[0]
        self.attn_backend = backend[0]
        self.hf_attn_patch = self.sdpa_route == "lumen"
        self.dit_sdpa_triton_forward = self.sdpa_triton_forward_min_seq > 0
        self.dit_sdpa_efficient = self.sdpa_backward == "efficient"
        self._sdpa_sources = (route, backward, triton_min_seq, backend)

    # -----------------------------------------------------------------------
    # Derived properties
    # -----------------------------------------------------------------------

    @property
    def quant_config(self):
        """Build the inner :class:`~atomrl.lumen.quantize.QuantConfig`."""
        from atomrl.lumen.quantize import QuantConfig
        from atomrl.lumen.quantize.config import MXFP4_BLOCK_SIZE

        # Hand-built configs use the format default, while an explicit value is
        # preserved so QuantConfig can enforce MXFP4's fixed 32-element blocks.
        if self.block_size is None:
            block_size = MXFP4_BLOCK_SIZE if self.format == "mxfp4" else 128
        else:
            block_size = self.block_size

        return QuantConfig.from_str(
            format=self.format,
            scaling=self.scaling,
            block_size=block_size,
            amax_algo=self.amax_algo,
            margin=self.margin,
            reduce_amax=self.reduce_amax,
            history_len=self.history_len,
            quantize_activation=self.quantize_activation,
            fp8_wgrad=self.fp8_wgrad,
            cache_frozen_weight=self.cache_frozen_weight,
            bpreshuffle_gemm=self.bpreshuffle_gemm,
            quantize_grad=self.quantize_grad,
            quantize_output_layer=self.quantize_output_layer,
            first_last_layers_bf16=self.first_last_layers_bf16,
            num_layers_at_start_in_bf16=self.num_layers_at_start_in_bf16,
            num_layers_at_end_in_bf16=self.num_layers_at_end_in_bf16,
            num_layers=self.num_layers,
            use_sdma=self.use_sdma,
            fp8_dpa=self.fp8_attn in ("dpa", "mha"),
            fp8_mha=self.fp8_attn == "mha",
        )

    # -----------------------------------------------------------------------
    # Orchestrated enablement
    # -----------------------------------------------------------------------

    @property
    def has_any_features(self) -> bool:
        """Return True if any Lumen feature is enabled."""
        return (
            self.quant_config.is_quantized
            or self.lumen_norm
            or self.sdpa_route != "none"
            or self.lumen_linear
            or self.aiter_conv
            or self.sdpa_backward != "default"
            or self.sdpa_triton_forward_min_seq > 0
            or self.diffusers_rmsnorm_fuse
            or self.local_shard_adamw
            or self.sonic_moe
            or self.fused_router
            or self.moe_dispatch_overlap
            or self.moe_global_expert_layout
            or self.fp8_param_manager
            or self.lora_rank > 0
            or self.fused_mlp
            or self.fp8_activation_store
            or self.cpu_offload
            or self.fp8_param_gather
            or self.fp8_weight_cache
            or self.fp8_checkpoint
            or self.fused_rope
            or self.hip_graphs
            or self.delay_wgrad
            or self.gradient_accumulation_fusion
        )

    def enable(self, model, *, dp_group=None, backend: str = "auto"):
        """Apply all Lumen features to *model* in the correct order.

        Orchestration:
          0a. FP8ParamManager — quantize linear weights to FP8 storage
          0b. LoRA (PEFT) — wrap linears with trainable adapters
          1.  Norm patching (before quant so new norm modules get patched)
          2.  Pre-quant module flags (delay_wgrad, grad-accum fusion, etc.)
          3.  ``quant.enable()`` — low-precision linear patching
          4.  Post-quant features (fp8_checkpoint, fp8_param_gather)
          5.  Attach config to model for downstream reads

        FP8ParamManager runs **before** LoRA so that only base ``nn.Linear``
        weights are quantized; the LoRA adapter weights (``lora_A``, ``lora_B``)
        created afterwards stay in BF16 and remain trainable.

        Returns:
            ``(manager, model)`` — the :class:`~atomrl.lumen.quantize.ScalingManager`
            (or ``None``) and the model (may be a new PEFT wrapper).
        """

        if self.fp8_param_manager and self.format == "mxfp4":
            raise ValueError(
                "fp8_param_manager cannot be combined with MXFP4: it replaces "
                "nn.Linear weights with FP8 storage before MXFP4 quantization, "
                "which requires BF16/FP32 masters. Disable fp8_param_manager; "
                "MXFP4 already caches packed FP4 weights per master-weight version."
            )
        if self.sdpa_triton_forward_min_seq > 0 and self.sdpa_backward != "efficient":
            raise ValueError(
                "sdpa_triton_forward_min_seq (dit_sdpa_triton_forward) requires "
                "sdpa_backward='efficient' (dit_sdpa_efficient) so its forward uses "
                "the matching efficient backward"
            )

        if self.moe_dispatch_overlap and self.moe_global_expert_layout:
            raise ValueError(
                "moe_dispatch_overlap and moe_global_expert_layout are alternate "
                "dispatcher modes and cannot be enabled together"
            )

        _rank0_print("> " + sdpa_switches.describe(*self._sdpa_sources))

        # 0a. FP8 param storage (replaces weight.data with FP8, freezes)
        fp8pm_mgr = None
        if self.fp8_param_manager:
            fp8pm_mgr = self._apply_fp8_param_manager(model)

        # 0b. LoRA adapters (PEFT)
        if self.lora_rank > 0:
            model = self._apply_lora(model)

        # 1. Norm patching
        if self.lumen_norm:
            self._patch_norms(model)

        # 1b. Attention patching (monkey-patch F.scaled_dot_product_attention)
        if self.sdpa_route == "lumen":
            self._patch_sdpa()

        # 1c. HuggingFace RoPE patching. Megatron models rotate through the
        # fused-RoPE import patch instead, and patching HF LLaMA here would pull
        # all of transformers into the training process. On Qwen3-30B-A3B that
        # import alone costs about 5% of the step (MoE all-to-all stops
        # overlapping with expert compute).
        if self.fused_rope and not _is_megatron_model(model):
            self._patch_hf_rope()

        # 1d. HuggingFace MLP activation patching
        if self.fused_mlp:
            self._patch_hf_mlp(model)

        # 1e. Linear GEMM patching (BF16 AITER Triton)
        if self.lumen_linear:
            self._patch_linear(model)

        if self.aiter_conv:
            self._patch_conv(model)

        if self.sdpa_backward == "efficient":
            from atomrl.lumen.ops.attention.hf_patch import prefer_efficient_backend

            prefer_efficient_backend()
        if self.sdpa_triton_forward_min_seq > 0:
            from atomrl.lumen.ops.attention.hf_patch import install_triton_forward

            install_triton_forward(self.sdpa_triton_forward_min_seq)
        if self.diffusers_rmsnorm_fuse:
            from atomrl.lumen.ops.normalization.rmsnorm import patch_diffusers_rmsnorm

            patch_diffusers_rmsnorm()
        if self.local_shard_adamw:
            from atomrl.lumen.quantize.local_adamw import install_local_shard_adamw

            install_local_shard_adamw()

        # 1d. Megatron MoE expert replacement
        if self.sonic_moe:
            self._patch_sonic_moe(model)

        # 1e. Megatron fused router function patch
        if self.fused_router:
            self._patch_fused_router(model)

        # 1f. Model-local MoE dispatcher overlap
        if self.moe_dispatch_overlap:
            self._patch_moe_dispatch_overlap(model)

        # 1g. Model-local expert-major MoE dispatch
        if self.moe_global_expert_layout:
            self._patch_moe_global_expert_layout(model)

        # 2. Pre-quant module attributes
        self._apply_pre_quant(model)

        # 3. Linear quantization
        qcfg = self.quant_config
        manager = None
        if qcfg.is_quantized:
            import torch.distributed as dist

            import atomrl.lumen.quantize as quant

            if dp_group is None and qcfg.reduce_amax and dist.is_initialized():
                dp_group = dist.group.WORLD
            manager = quant.enable(
                model,
                config=qcfg,
                backend=backend,
                dp_group=dp_group if qcfg.reduce_amax else None,
            )

        # 3b. SonicMoE expert FP8 (experts are not nn.Linear / parallel linear)
        if self.sonic_moe and qcfg.is_quantized:
            self._enable_sonic_moe_fp8(model, manager)

        # 4. Post-quant features
        self._apply_post_quant(model, manager)

        # 5. Attach config + FP8ParamManager reference
        model._lumen_config = self
        if fp8pm_mgr is not None:
            model._fp8_param_manager = fp8pm_mgr

        self._log_summary(manager)
        return manager, model

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------

    def _apply_fp8_param_manager(self, model):
        """Replace linear weights with FP8 storage via FP8ParamManager.

        Targets ``nn.Linear`` and Megatron ``ColumnParallelLinear`` /
        ``RowParallelLinear``.  Must run before LoRA wrapping so that
        adapter weights stay BF16/trainable.
        """
        import torch

        from atomrl.lumen.quantize.fp8_params import FP8ParamManager

        mgr = FP8ParamManager(fp8_dtype=torch.float8_e4m3fn)
        count = mgr.quantize_params(model)
        hooks = mgr.register_dequant_hooks(model)
        _rank0_print(
            f"> FP8ParamManager: quantized {count} params, registered {hooks} hooks"
        )
        return mgr

    def _apply_lora(self, model):
        """Apply LoRA adapters via HuggingFace PEFT and freeze the base model.

        When FP8ParamManager is active, PEFT's ``_move_adapter_to_device_of_base_layer``
        casts LoRA adapter weights to FP8 (matching the quantized base weight dtype).
        We fix this by re-casting all LoRA adapter parameters back to BF16 so they
        remain trainable with standard arithmetic.
        """
        import torch
        from peft import LoraConfig, TaskType, get_peft_model

        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.lora_rank,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            target_modules=list(self.lora_target_modules),
        )
        model = get_peft_model(model, peft_config)

        if self.fp8_param_manager:
            fixed = 0
            for name, param in model.named_parameters():
                if "lora_" in name and param.dtype in (
                    torch.float8_e4m3fn,
                    torch.float8_e4m3fnuz,
                    torch.float8_e5m2,
                    torch.float8_e5m2fnuz,
                ):
                    param.data = param.data.to(torch.bfloat16)
                    param.requires_grad_(True)
                    fixed += 1
            if fixed:
                _rank0_print(f"> Fixed {fixed} LoRA params cast to FP8 by PEFT -> BF16")

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        _rank0_print(
            f"> LoRA applied (rank={self.lora_rank}, alpha={self.lora_alpha}) — "
            f"trainable: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)"
        )
        return model

    def _patch_norms(self, model) -> None:
        import types

        import torch

        from atomrl.lumen.ops.normalization import LumenLayerNorm, LumenRMSNorm

        count = 0
        for _name, module in model.named_modules():
            for attr_name, child in list(module.named_children()):
                cls_name = type(child).__name__
                if cls_name in (
                    "RMSNorm",
                    "LlamaRMSNorm",
                    "MistralRMSNorm",
                    "Qwen2RMSNorm",
                    "Qwen3RMSNorm",
                    "Qwen3MoeRMSNorm",
                ):
                    if getattr(self, "_preserve_parameter_identity", False):
                        from atomrl.lumen.ops.normalization.rmsnorm import rmsnorm

                        def _rms_forward(module, hidden_states):
                            module._lumen_norm_calls += 1
                            eps = getattr(
                                module,
                                "eps",
                                getattr(module, "variance_epsilon", 1e-6),
                            )
                            return rmsnorm(hidden_states, module.weight, eps)

                        child._lumen_norm_original_forward = child.forward
                        child._lumen_norm_calls = 0
                        child.forward = types.MethodType(_rms_forward, child)
                        count += 1
                        continue
                    hidden = child.weight.shape[0]
                    eps = getattr(
                        child, "eps", getattr(child, "variance_epsilon", 1e-6)
                    )
                    # Meta weights carry the same dtype metadata as rank zero.
                    target_dtype = child.weight.dtype
                    repl = LumenRMSNorm(
                        hidden, eps=eps, grad_quant_type=self.quantize_grad
                    )
                    if not child.weight.is_meta:
                        repl.weight.data.copy_(child.weight.data)
                    repl.to(target_dtype)
                    if child.weight.is_meta:
                        repl.to(device="meta")
                    setattr(module, attr_name, repl)
                    count += 1
                elif cls_name in ("LayerNorm",):
                    if getattr(self, "_preserve_parameter_identity", False):
                        from atomrl.lumen.ops.normalization.layernorm import layernorm

                        def _layer_forward(module, hidden_states):
                            module._lumen_norm_calls += 1
                            return layernorm(
                                hidden_states,
                                module.weight,
                                module.bias,
                                module.eps,
                            )

                        child._lumen_norm_original_forward = child.forward
                        child._lumen_norm_calls = 0
                        child.forward = types.MethodType(_layer_forward, child)
                        count += 1
                        continue
                    hidden = (
                        child.weight.shape[0]
                        if child.weight is not None
                        else child.normalized_shape[0]
                    )
                    eps = getattr(child, "eps", 1e-5)
                    repl = LumenLayerNorm(
                        hidden, eps=eps, grad_quant_type=self.quantize_grad
                    )
                    is_meta = child.weight is not None and child.weight.is_meta
                    target_dtype = (
                        child.weight.dtype
                        if child.weight is not None
                        else torch.bfloat16
                    )
                    if child.weight is not None and not is_meta:
                        repl.weight.data.copy_(child.weight.data)
                    if (
                        hasattr(child, "bias")
                        and child.bias is not None
                        and repl.bias is not None
                        and not is_meta
                    ):
                        repl.bias.data.copy_(child.bias.data)
                    repl.to(target_dtype)
                    if is_meta:
                        repl.to(device="meta")
                    setattr(module, attr_name, repl)
                    count += 1

        if count:
            _rank0_print(f"> Replaced {count} norm modules with Lumen implementations")

    def _patch_sdpa(self) -> None:
        """Monkey-patch ``F.scaled_dot_product_attention`` with AITER attention."""
        from atomrl.lumen.ops.attention.hf_patch import patch_sdpa

        patch_sdpa()

    @staticmethod
    def _patch_hf_rope() -> None:
        """Patch HuggingFace LLaMA RoPE with Lumen's autograd-safe wrapper."""
        try:
            from transformers.models.llama import modeling_llama
        except ImportError as exc:
            raise RuntimeError(
                "fused_rope currently supports HuggingFace LLaMA models only"
            ) from exc

        if hasattr(modeling_llama, "_lumen_rope_original"):
            return

        from atomrl.lumen.ops.rope import apply_rotary_qk_autograd

        original = modeling_llama.apply_rotary_pos_emb

        def _lumen_rope(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
            if unsqueeze_dim != 1 or q.dim() != 4 or k.dim() != 4:
                return original(q, k, cos, sin, position_ids, unsqueeze_dim)
            modeling_llama._lumen_rope_calls += 1
            return apply_rotary_qk_autograd(q, k, cos, sin)

        modeling_llama._lumen_rope_original = original
        modeling_llama._lumen_rope_calls = 0
        modeling_llama.apply_rotary_pos_emb = _lumen_rope

    @staticmethod
    def _patch_hf_mlp(model) -> None:
        """Patch HuggingFace LLaMA MLP activation without replacing parameters."""
        from atomrl.lumen.ops.fused_swiglu import fused_swiglu_pair

        for module in model.modules():
            if type(module).__name__ != "LlamaMLP":
                continue
            if getattr(module, "_lumen_fused_mlp_patched", False):
                continue
            if not all(
                hasattr(module, name) for name in ("gate_proj", "up_proj", "down_proj")
            ):
                continue
            activation_name = (
                getattr(module.act_fn, "__name__", "") or type(module.act_fn).__name__
            ).lower()
            if "silu" not in activation_name:
                continue

            def _make_fused_forward(mlp):
                fused_quant_requested = (
                    os.environ.get("LUMEN_FUSED_SWIGLU_QUANT", "0") == "1"
                )

                def _fused_forward(hidden_states):
                    mlp._lumen_fused_mlp_calls += 1
                    gate = mlp.gate_proj(hidden_states)
                    up = mlp.up_proj(hidden_states)
                    activated = fused_swiglu_pair(gate, up)
                    cache_enabled = (
                        fused_quant_requested
                        and getattr(mlp.down_proj, "_quant_enabled", False)
                        and getattr(
                            mlp.down_proj,
                            "_quant_scaling_type",
                            None,
                        )
                        != "delayed"
                    )
                    if cache_enabled:
                        from atomrl.lumen.models._swiglu_fp8_fuse import (
                            try_fused_swiglu_fp8,
                        )

                        try_fused_swiglu_fp8(activated)
                    try:
                        return mlp.down_proj(activated)
                    finally:
                        if cache_enabled:
                            from atomrl.lumen.models._swiglu_fp8_fuse import (
                                discard_swiglu_fp8_cache,
                            )

                            discard_swiglu_fp8_cache()

                return _fused_forward

            module._lumen_fused_mlp_original_forward = module.forward
            module._lumen_fused_mlp_calls = 0
            module.forward = _make_fused_forward(module)
            module._lumen_fused_mlp_patched = True

    @staticmethod
    def _auto_tune_bf16_gemm(model) -> None:
        """Placeholder — BF16 GEMM uses torch.mm fallback (safe on MI350).

        hipBLASLt and ASM JIT both SIGABRT on MI350 gfx950, so we skip
        tuned GEMM injection and let ``tuned_gemm.gemm_a16w16`` fall back
        to ``torch.mm`` (which internally uses hipBLASLt via PyTorch).
        """

    def _patch_linear(self, model) -> None:
        """Replace ``nn.Linear`` forward with AITER GEMM (BF16, autograd-safe).

        Runs ``_auto_tune_bf16_gemm`` first to ensure hipBLASLt tuning
        configs exist, then patches forward with ``dispatch_gemm``.
        """
        import torch
        from torch import nn

        self._auto_tune_bf16_gemm(model)

        from atomrl.lumen.ops.quantize.linear import dispatch_gemm

        class _GemmA16W16Fn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, input, weight, bias):
                ctx.save_for_backward(input, weight)
                ctx.has_bias = bias is not None
                output = dispatch_gemm(input, weight, scaling_type="none", bias=bias)
                return output

            @staticmethod
            def backward(ctx, grad_output):
                input, weight = ctx.saved_tensors
                grad_flat = grad_output.reshape(-1, grad_output.shape[-1])
                input_flat = input.reshape(-1, input.shape[-1])
                grad_input = grad_flat @ weight
                grad_input = grad_input.reshape(input.shape)
                grad_weight = grad_flat.t() @ input_flat
                grad_bias = grad_flat.sum(0) if ctx.has_bias else None
                return grad_input, grad_weight, grad_bias

        count = 0
        for _name, module in model.named_modules():
            if isinstance(module, nn.Linear):

                def _make_aiter_forward(mod):
                    def _aiter_forward(input):
                        mod._lumen_linear_calls += 1
                        return _GemmA16W16Fn.apply(input, mod.weight, mod.bias)

                    return _aiter_forward

                module._lumen_linear_patched = True
                module._lumen_linear_calls = 0
                module.forward = _make_aiter_forward(module)
                count += 1

        if count:
            _rank0_print(
                f"> Replaced {count} nn.Linear forward with AITER GEMM (ASM→HIP→Triton)"
            )

    def _patch_conv(self, model) -> None:
        """Route supported Conv2d and Conv3d modules through Lumen."""
        from atomrl.lumen.ops.conv import patch_conv

        count_2d, count_3d = patch_conv(model)
        if count_2d or count_3d:
            _rank0_print(
                f"> Replaced {count_2d} Conv2d and {count_3d} Conv3d forwards "
                "with Lumen AITER convolution"
            )

    def _patch_sonic_moe(self, model) -> None:
        """Replace Megatron MoE expert MLPs with AITER SonicMoE."""
        from atomrl.lumen.modules.sonic_moe import replace_megatron_moe_experts

        count = replace_megatron_moe_experts(model)
        if count == 0:
            raise ValueError(
                "sonic_moe=True but no Megatron MoELayer modules were found"
            )
        _rank0_print(f"> Replaced {count} Megatron MoE expert modules with SonicMoE")

    def _enable_sonic_moe_fp8(self, model, manager) -> None:
        """Quantize SonicMoE expert GEMMs after ``quant.enable()``."""
        from atomrl.lumen.modules.sonic_moe import SonicMoEExperts

        qcfg = self.quant_config
        scaling_type = (
            qcfg.scaling.value if hasattr(qcfg.scaling, "value") else str(qcfg.scaling)
        )
        count = 0
        for module in model.modules():
            if not isinstance(module, SonicMoEExperts):
                continue
            module.enable_fp8(
                scaling_manager=manager,
                scaling_type=scaling_type,
                fp8_dtype=qcfg.torch_dtype,
                block_size=qcfg.block_size,
            )
            count += 1
        if count:
            _rank0_print(
                f"> Enabled FP8 (scaling={scaling_type}) on {count} SonicMoE expert modules"
            )

    def _patch_fused_router(self, model) -> None:
        """Enable model-local router hooks and Megatron patch points."""
        local_patches = 0
        for module in model.modules():
            enable = getattr(module, "enable_lumen_fused_router", None)
            if enable is not None:
                enable()
                local_patches += 1

        try:
            from megatron.core.transformer.moe import moe_utils
        except ImportError:
            _rank0_print(
                f"> Lumen fused router enabled on {local_patches} model modules"
            )
            return

        from atomrl.lumen.ops.moe.fused_router import (
            fused_compute_score_for_moe_aux_loss,
            fused_moe_aux_loss,
            fused_topk_with_score_function,
        )

        moe_utils.fused_topk_with_score_function = fused_topk_with_score_function
        moe_utils.fused_compute_score_for_moe_aux_loss = (
            fused_compute_score_for_moe_aux_loss
        )
        moe_utils.fused_moe_aux_loss = fused_moe_aux_loss
        try:
            import megatron.core.extensions.transformer_engine as te_ext
        except ImportError:
            te_ext = None
        if te_ext is not None:
            te_ext.fused_topk_with_score_function = fused_topk_with_score_function
            te_ext.fused_compute_score_for_moe_aux_loss = (
                fused_compute_score_for_moe_aux_loss
            )
            te_ext.fused_moe_aux_loss = fused_moe_aux_loss
        _rank0_print(
            f"> Lumen fused router installed ({local_patches} model modules + Megatron)"
        )

    def _patch_moe_dispatch_overlap(self, model) -> None:
        """Enable asynchronous dispatcher metadata exchange on supported modules."""
        patched = 0
        for module in model.modules():
            enable = getattr(module, "enable_lumen_moe_dispatch_overlap", None)
            if enable is not None:
                enable()
                patched += 1
        if patched == 0:
            raise ValueError(
                "moe_dispatch_overlap=True but no compatible MoE dispatcher modules "
                "were found"
            )
        _rank0_print(
            f"> Enabled MoE dispatch metadata overlap on {patched} model modules"
        )

    def _patch_moe_global_expert_layout(self, model) -> None:
        """Enable expert-major token layout on compatible MoE dispatchers."""
        patched = 0
        for module in model.modules():
            enable = getattr(module, "enable_lumen_moe_global_expert_layout", None)
            if enable is not None:
                enable()
                patched += 1
        if patched == 0:
            raise ValueError(
                "moe_global_expert_layout=True but no compatible MoE dispatcher "
                "modules were found"
            )
        _rank0_print(f"> Enabled global-expert MoE layout on {patched} model modules")

    def _apply_pre_quant(self, model) -> None:
        """Set module attributes that must exist before ``quant.enable()``.

        ``delay_wgrad`` and ``gradient_accumulation_fusion`` are only
        meaningful on Lumen-native parallel linear types.

        ``fp8_activation_store`` is set on both Lumen-native types **and**
        standard ``nn.Linear`` so that ``_replace_forward`` captures the
        flag and passes it into ``QuantizedLinearFunction``.
        """
        from torch import nn

        has_lumen_only = self.delay_wgrad or self.gradient_accumulation_fusion
        has_act_store = self.fp8_activation_store

        if not (has_lumen_only or has_act_store):
            return

        lumen_count = 0
        if has_lumen_only:
            try:
                from atomrl.lumen.modules.grouped_linear import LumenGroupedLinear
                from atomrl.lumen.modules.layernorm_linear import LumenLayerNormLinear
                from atomrl.lumen.modules.parallel_linear import (
                    LumenColumnParallelLinear,
                    LumenRowParallelLinear,
                )

                lumen_types = (
                    LumenColumnParallelLinear,
                    LumenRowParallelLinear,
                    LumenLayerNormLinear,
                    LumenGroupedLinear,
                )
            except ImportError:
                lumen_types = ()

            for module in model.modules():
                if lumen_types and isinstance(module, lumen_types):
                    if self.delay_wgrad and hasattr(module, "delay_wgrad"):
                        module.delay_wgrad = True
                    if self.gradient_accumulation_fusion and hasattr(
                        module, "gradient_accumulation_fusion"
                    ):
                        module.gradient_accumulation_fusion = True
                    if has_act_store:
                        module.fp8_activation_store = True
                    lumen_count += 1

        linear_count = 0
        if has_act_store:
            for module in model.modules():
                if isinstance(module, nn.Linear):
                    module.fp8_activation_store = True
                    linear_count += 1

        opts = []
        if self.delay_wgrad:
            opts.append("delay_wgrad")
        if self.gradient_accumulation_fusion:
            opts.append("gradient_accumulation_fusion")
        if has_act_store:
            opts.append("fp8_activation_store")
        total = lumen_count + linear_count
        if total:
            _rank0_print(
                f"> Pre-quant optimizations ({', '.join(opts)}) applied to "
                f"{total} modules ({lumen_count} Lumen, {linear_count} nn.Linear)"
            )

    def _apply_post_quant(self, model, manager) -> None:
        """Apply features that require the ScalingManager from ``quant.enable()``."""
        if self.fp8_checkpoint:
            if manager is not None:
                self._enable_fp8_checkpoint(manager)
            else:
                _rank0_print("> WARNING: fp8_checkpoint requires FP8 quantization")

        # LUMEN_WEIGHT_QUANT_ONCE registers weights for the FP8 param cache so the
        # weight is quantized (cast+transpose+amax) once per optimizer step and
        # reused across micro-batches, rather than re-quantized every forward.
        # Invalidation is driven by the optimizer post-step hook
        # (mark_fp8_params_stale), NOT tensor._version — see
        # register_fp8_param_optimizer_hook. This does NOT enable FP8 DP gather
        # (that is a separate forward-comm decision gated on fp8_param_gather).
        _weight_quant_once = os.environ.get("LUMEN_WEIGHT_QUANT_ONCE", "0") == "1"
        if self.fp8_param_gather or _weight_quant_once:
            if manager is not None:
                manager.enable_fp8_params(model)
                _tag = (
                    "FP8 param gather"
                    if self.fp8_param_gather
                    else "per-step weight quant"
                )
                _rank0_print(f"> {_tag} enabled ({manager.num_fp8_params} params)")
            else:
                _rank0_print("> WARNING: fp8 param cache requires FP8 quantization")

        if self.fp8_weight_cache:
            if manager is not None:
                import atomrl.lumen.quantize as quant

                count = quant.store_weights_fp8(model)
                _rank0_print(f"> FP8 weight cache enabled ({count} layers cached)")
            else:
                _rank0_print("> WARNING: fp8_weight_cache requires FP8 quantization")

    @staticmethod
    def _enable_fp8_checkpoint(manager) -> None:
        """Monkey-patch Megatron checkpoint to preserve FP8 scaling state.

        No-op if Megatron is not installed.
        """
        try:
            import megatron.core.tensor_parallel as tp_module
            import megatron.core.tensor_parallel.random as tp_random
        except ImportError:
            return

        from atomrl.lumen.utils.checkpoint import _FP8ScalingContext

        if hasattr(tp_module, "_lumen_fp8_checkpoint_patched"):
            return

        _original = tp_random.checkpoint

        def _patched(function, distribute_saved_activations, *args):
            ctx = _FP8ScalingContext()
            ctx.save(manager)
            orig_fn = function

            def wrapped(*a, **kw):
                ctx.restore(manager)
                return orig_fn(*a, **kw)

            return _original(wrapped, distribute_saved_activations, *args)

        tp_random.checkpoint = _patched
        tp_module.checkpoint = _patched
        tp_module._lumen_fp8_checkpoint_patched = True
        tp_module._lumen_fp8_checkpoint_original = _original
        _rank0_print("> FP8-aware activation checkpointing enabled")

    def _log_summary(self, manager) -> None:
        parts = [f"format={self.format}", f"scaling={self.scaling}"]
        if self.fp8_param_manager:
            parts.append("fp8_param_manager")
        if self.lora_rank > 0:
            parts.append(f"lora_rank={self.lora_rank}")
        if self.fp8_attn != "none":
            parts.append(f"fp8_attn={self.fp8_attn}")
        if self.lumen_norm:
            parts.append("lumen_norm")
        if self.hf_attn_patch:
            parts.append("hf_attn_patch")
        if self.lumen_linear:
            parts.append("lumen_linear")
        if self.aiter_conv:
            parts.append("aiter_conv")
        if self.dit_sdpa_efficient:
            parts.append("dit_sdpa_efficient")
        if self.dit_sdpa_triton_forward:
            parts.append("dit_sdpa_triton_forward")
        if self.diffusers_rmsnorm_fuse:
            parts.append("diffusers_rmsnorm_fuse")
        if self.sonic_moe:
            parts.append("sonic_moe")
        if self.fused_router:
            parts.append("fused_router")
        if self.moe_dispatch_overlap:
            parts.append("moe_dispatch_overlap")
        if self.moe_global_expert_layout:
            parts.append("moe_global_expert_layout")
        if self.use_8bit_adam:
            parts.append("use_8bit_adam")
        tier3 = [
            name
            for name in (
                "fused_mlp",
                "cpu_offload",
                "delay_wgrad",
                "gradient_accumulation_fusion",
                "fp8_param_gather",
                "fp8_weight_cache",
                "fused_rope",
                "hip_graphs",
                "fp8_checkpoint",
                "fp8_activation_store",
                "local_shard_adamw",
            )
            if getattr(self, name, False)
        ]
        if tier3:
            parts.append(f"features=[{', '.join(tier3)}]")
        _rank0_print(f"> LumenConfig enabled ({', '.join(parts)})")

    # -----------------------------------------------------------------------
    # Constructors
    # -----------------------------------------------------------------------

    @classmethod
    def from_args(cls, args) -> LumenConfig:
        """Build from an argparse ``Namespace`` (replaces manual ``getattr`` blocks).

        Iterates :data:`_ARG_MAP` to find matching attributes on *args*.
        Unknown / missing attributes are silently skipped (defaults apply).

        ``linear_fp8`` and ``linear_fp4`` are independent, mutually exclusive
        public gates. ``linear_fp4`` selects the fixed MXFP4 recipe; MXFP4 is
        deliberately not accepted through the FP8 format selector.
        """
        linear_fp8_enabled = getattr(args, "linear_fp8", None)
        linear_fp4_enabled = getattr(args, "linear_fp4", False)

        check_linear_quant_exclusive(linear_fp8_enabled, linear_fp4_enabled)

        kwargs: dict = {}
        for field_name, arg_names in _ARG_MAP.items():
            for arg_name in arg_names:
                val = getattr(args, arg_name, None)
                if val is not None:
                    kwargs[field_name] = val
                    break

        if linear_fp4_enabled:
            kwargs["format"] = "mxfp4"
            kwargs["scaling"] = "blockwise"
            kwargs["block_size"] = 32
        elif linear_fp8_enabled:
            if kwargs.get("format") == "mxfp4":
                raise ValueError(
                    "MXFP4 must be enabled with --linear-fp4, not --linear-fp8-format"
                )
        elif linear_fp8_enabled is False:
            kwargs["scaling"] = "none"

        return cls(**kwargs)

    @classmethod
    def from_dict(cls, d: dict) -> LumenConfig:
        """Build from a plain dict (e.g. YAML / JSON config)."""
        known = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in d.items() if k in known}
        return cls(**filtered)
