# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Whether a model's weights can be reloaded in place, decided before any
sync writes, and how a full-precision weight is requantised into the FP8
formats a reload can rewrite."""

import torch

from atom.model_ops.fused_moe.expert_layout import is_expert_parallel
from atom.rollout.checkpoint_sync import layout_refusal
from atom.rollout.weight_sync_record import is_calibrated


def _requantise_per_1x128(module, weight: torch.Tensor, fp8_dtype):
    """A true 128x128 block scale of shape (N//128, K//128), the layout the
    load-time online_quantize_weight builds and the blockscale GEMM reads.
    ``scale_dtype`` is decided here: casting an FP32 scale to E8M0 afterwards
    does not round it up to a power of two, and the weight would have been
    quantised against the unrounded scale."""
    from atom.quantization.quark.utils import (
        quantize_weight_to_fp8_128x128_blockscale,
    )

    return quantize_weight_to_fp8_128x128_blockscale(
        weight,
        fp8_dtype,
        # Online quant rebuilds its own (maybe E8M0) scale; a checkpoint's
        # scale stays FP32.
        scale_dtype=(
            module.weight_scale.dtype
            if getattr(module.quant_config, "online_quant", False)
            else torch.float32
        ),
    )


def _requantise_per_tensor(module, weight: torch.Tensor, fp8_dtype):
    scale = (weight.abs().max() / torch.finfo(fp8_dtype).max).clamp(min=1e-12)
    return (weight / scale).to(fp8_dtype), scale


def _requantise_per_token(module, weight: torch.Tensor, fp8_dtype):
    row_amax = weight.abs().amax(dim=-1, keepdim=True)
    scale = (row_amax / torch.finfo(fp8_dtype).max).clamp(min=1e-12)
    return (weight / scale).to(fp8_dtype), scale


def _requantise_per_1x32(module, weight: torch.Tensor, fp8_dtype):
    """MXFP8: an E8M0 scale per 1x32 block, (N, K // 32), quantised as the
    load-time online quantization does. A preshuffled weight's scale is
    returned in the layout the load gives it; the weight's own shuffle is the
    updater's post-processing (``_post_process_fp8_weight``)."""
    from aiter import QuantType

    from atom.model_ops.linear import native_1x32_scale_layout
    from atom.quantization.quark.utils import quant_weight_online

    # The load quantises the checkpoint's BF16 weight; a sync sends BF16 too,
    # widened to FP32 on the way, so narrowing it back is exact.
    q_weight, scale = quant_weight_online(
        weight.to(torch.bfloat16), QuantType.per_1x32, fp8_dtype
    )
    return q_weight, native_1x32_scale_layout(module, scale)


# How a full-precision weight is requantised into an FP8 quant type, by the
# type's name, so that asking which parameters a reload can rewrite needs no
# aiter. A type missing here is one a reload refuses.
FP8_REQUANTISERS = {
    "per_1x128": _requantise_per_1x128,
    "per_Tensor": _requantise_per_tensor,
    "per_Token": _requantise_per_token,
    "per_1x32": _requantise_per_1x32,
}


def requantises_in_place(module: torch.nn.Module, quant_type: str | None) -> bool:
    """Whether a full-precision write into this module's FP8 weight goes
    through ``FP8_REQUANTISERS``. ``per_1x32`` there is MXFP8 on a linear held
    as native 1x32 FP8 (``native_a8_group_rows == 1``). An MoE with that quant
    type keeps its experts gate/up-interleaved with shuffled scales, which its
    own path rewrites (``requantizes_synced_experts``); MXFP4's ``per_1x32``
    packs two values a byte, which no whole-tensor requantisation produces."""
    if quant_type not in FP8_REQUANTISERS:
        return False
    return (
        quant_type != "per_1x32" or getattr(module, "native_a8_group_rows", None) == 1
    )


# The fused buffers a sync requantizes when their MoE can (`requantizes_synced_experts`),
# and their scales: no sender sends those, and MXFP8's are one-byte E8M0.
REQUANTIZED_EXPERT_BUFFERS = frozenset(
    {"w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"}
)


def requantizes_synced_experts(module: torch.nn.Module) -> bool:
    """Whether a sync writes this MoE's FP8 experts by requantizing what it is
    sent (``FusedMoE.requantize_expert_shard``)."""
    ask = getattr(module, "requantizes_synced_experts", None)
    return callable(ask) and bool(ask())


def synced_experts_refusal(module: torch.nn.Module) -> str | None:
    """Why a sync cannot requantize this MoE's FP8 experts although their
    scheme allows it (``FusedMoE.synced_experts_refusal``), or None."""
    ask = getattr(module, "synced_experts_refusal", None)
    return ask() if callable(ask) else None


class ReloadPolicyMixin:
    """What a weight updater asks before a sync's first write. Its host, a
    ModelRunner, gives it the model (``_sync_target_model``), ``config`` and
    ``attn_family``; ``WeightUpdaterMixin`` gives it ``_requantized_on_sync``."""

    def _unreloadable_params(
        self, allowed_param_ids: set[int] | None = None
    ) -> list[str]:
        """Parameters a full-precision write cannot rewrite in place.

        A floating-point parameter of two bytes or more is written as sent,
        and an FP8 one is requantised if ``requantises_in_place`` says so (its
        quant type has an ``FP8_REQUANTISERS`` entry, and per_1x32 only on a
        native 1x32 linear), or if it is the expert buffer or scale of an MoE
        that requantizes them.
        Anything else -- FP4 or MXFP4 packed bytes, integer quantisation, FP8
        of another scheme -- is cast into garbage where the shapes agree.
        A module that writes its weights itself (``sync_weight``) knows their
        format, an int64 parameter is a constant, an index or a hash: no
        quantisation stores weights in it, and no sync sends a calibrated one
        (``is_calibrated``).

        ``allowed_param_ids`` limits the scan to one ownership manifest. Policy
        reloads omit it; draft reloads use it to exclude target-shared aliases.
        """
        unreloadable = []
        for prefix, module in self._sync_target_model().named_modules():
            if callable(getattr(module, "sync_weight", None)):
                continue
            for name, param in module.named_parameters(recurse=False):
                if allowed_param_ids is not None and id(param) not in allowed_param_ids:
                    continue
                if (
                    is_calibrated(name)
                    or param.dtype == torch.int64
                    or (param.dtype.is_floating_point and param.element_size() >= 2)
                    or self._requantized_on_sync(module, name, param)
                ):
                    continue
                unreloadable.append(f"{prefix}.{name}" if prefix else name)
        return unreloadable

    def _partial_sync(self):
        """What a sync of this model writes, where that is only a part of it
        and the rest stays as loaded, in whatever format it has (``partial_sync``
        of the model, such as `atom.model_ops.lora.AdapterSync`); else None."""
        return getattr(self._sync_target_model(), "partial_sync", None)

    def _reload_refusal(self) -> str | None:
        """Why this model's weights cannot be reloaded in place, if they cannot.

        Asked before any sync writes, whatever carries it. Of a model a sync
        writes in part, that part writes itself; what the rest holds, or how
        its experts are placed, is no sync's to change. Every pipeline stage
        gets the whole of an update, though, and such a sync refuses a name the
        stage does not hold, where one of the base skips it.
        """
        pcp = self.config.prefill_context_parallel_size
        if pcp > 1:
            return (
                f"prefill_context_parallel_size={pcp}: a worker's rank counts "
                f"every prefill-context rank, but the updater slices a full "
                f"tensor by it as by a TP rank, so some workers would load "
                f"another rank's shard"
            )
        partial = self._partial_sync()
        if partial is not None:
            pp = self.config.pipeline_parallel_size
            if pp > 1:
                return (
                    f"pipeline_parallel_size={pp}: a sync of this model's "
                    f"{partial.writes} reaches every stage whole, and a stage "
                    f"refuses those of another stage's layers"
                )
            return None
        model = self._sync_target_model()
        if self.attn_family.is_mla:
            return (
                "the model attends through MLA, whose decode reads W_K and W_V "
                "derived from kv_b_proj once, at load; a reload rewrites "
                "kv_b_proj and leaves them as they were"
            )
        expert_parallel = [
            prefix
            for prefix, module in model.named_modules()
            if is_expert_parallel(module)
        ]
        if expert_parallel:
            return (
                f"{len(expert_parallel)} MoE layer(s), {expert_parallel[0]!r} "
                f"among them, are expert-parallel or carry redundant expert "
                f"replicas: incoming expert ids then address a rank's local "
                f"slots through expert_map, and the replicas are filled after "
                f"loading, neither of which the updater tracks"
            )
        refused_experts = [
            (prefix, why)
            for prefix, module in model.named_modules()
            if (why := synced_experts_refusal(module))
        ]
        if refused_experts:
            prefix, why = refused_experts[0]
            return f"{len(refused_experts)} MoE layer(s), {prefix!r} among them: {why}"
        held = self._unreloadable_params()
        if held:
            return (
                f"{len(held)} parameter(s), {held[:3]} among them, are held in "
                f"a format a full-precision write cannot produce: FP4 or MXFP4 "
                f"packed bytes, integer quantisation, or FP8 of a scheme the "
                f"updater does not requantise"
            )
        return None

    def _checkpoint_format_refusal(self) -> str | None:
        """Why this model cannot take a sync in its checkpoint's own format
        (`atom.rollout.checkpoint_sync`), if it cannot.

        Asked for the capability report and before such a sync's first write.
        `CheckpointFormatSync` refuses the layouts again itself, and a
        checkpoint with a tensor routed to a missing parameter.
        """
        from atom.model_loader.weight_iterator import has_safetensors
        from atom.model_loader.weight_utils import local_model_dir

        pcp = self.config.prefill_context_parallel_size
        if pcp > 1:
            return (
                f"prefill_context_parallel_size={pcp}: the per-GPU IPC buffers "
                f"are indexed by DP replica and TP rank, but a worker's rank "
                f"also counts the prefill-context ranks, so some workers' index "
                f"would not name their own GPU's buffer"
            )
        pp = self.config.pipeline_parallel_size
        if pp > 1:
            return (
                f"pipeline_parallel_size={pp}: each stage holds only its own "
                f"layers, so the checkpoint tensors of the other stages route "
                f"to parameters this stage does not have"
            )
        partial = self._partial_sync()
        if partial is not None:
            return (
                f"a sync writes this model's {partial.writes} alone: a "
                f"checkpoint-format sync rewrites the rest, which stays as loaded"
            )
        refusal = layout_refusal(self._sync_target_model())
        if refusal is not None:
            return refusal
        model_dir = local_model_dir(self.config.model)
        if not has_safetensors(model_dir):
            return (
                f"no safetensors checkpoint in {model_dir}: the sync checks "
                f"every tensor it is sent against one"
            )
        return None
