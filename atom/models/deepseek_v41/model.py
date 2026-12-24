# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Full-layer eager text backbone. Checkpoint I/O and request preparation live outside."""

import os
from dataclasses import replace
from types import SimpleNamespace
from typing import ClassVar

import torch
from aiter.dist.parallel_state import get_tp_group
from torch import nn

from atom.config import get_current_atom_config
from atom.model_loader.weight_names import WeightsMapper
from atom.model_ops.deepseek_v41.mhc import (
    SinglePassHCState,
    mhc_post_supported,
    post_reduce_supported,
)
from atom.model_ops.deepseek_v41.mhc_pre_delayed import (
    fuse_quant_supported,
    pack_mhc_fn,
    pre_delayed,
)
from atom.model_ops.deepseek_v41.rotary import RotaryEmbedding
from atom.model_ops.embed_head import VocabParallelEmbedding
from atom.model_ops.engram.device.layer import EngramOp
from atom.model_ops.engram.device.staging import EngramStagedRows
from atom.model_ops.indexer.layout import NATURAL
from atom.model_ops.layernorm import RMSNorm
from atom.model_ops.moe import FusedMoE
from atom.model_ops.utils import atom_parameter
from atom.models.deepseek_v4 import (
    DeepseekV4ForCausalLM,
    ParallelHead,
    make_v4_quant_config,
)
from atom.plugin.prepare import is_plugin_mode
from atom.utils import envs
from atom.utils.forward_context import get_forward_context, pass_scheduled_tokens_gpu

try:
    from aiter.ops.dsv41_moe_pre_mono import try_moe_pre_mono
except ImportError:
    try_moe_pre_mono = None

try:
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.stages.combine_fused import (
        arm_combine_mhc_epilogue,
        clear_combine_mhc_epilogue,
    )
except ImportError:
    arm_combine_mhc_epilogue = None
    clear_combine_mhc_epilogue = None

from .attention import (
    Attention,
    dsv41_gfx1250_opt_active,
    dsv41_opt_master_enabled,
)
from .config import build_attention_topology
from .layers import converted_linear_config, converted_linear_spec
from .moe import MoE


class Block(nn.Module):
    attention_cls = Attention

    def __init__(
        self,
        config,
        spec,
        prefix: str = "",
        *,
        moe_quant_config,
        alt_stream: torch.cuda.Stream | None = None,
        compress_stream: torch.cuda.Stream | None = None,
        index_stream: torch.cuda.Stream | None = None,
        enable_eplb: bool = True,
    ):
        super().__init__()
        self.layer_name = f"v41.layers.{spec.layer_id}"
        self.attn = self.attention_cls(
            config, spec, compress_stream=compress_stream, index_stream=index_stream
        )
        # FusedMoE names its parameters from this prefix, so it has to match the
        # module layout used by the shared loader: `layers.N` / `mtp.N`.
        self.ffn = MoE(
            config,
            spec.layer_id,
            prefix=f"{prefix}.ffn",
            quant_config=moe_quant_config,
            alt_stream=alt_stream,
            enable_eplb=enable_eplb,
        )
        # Weights only: each norm runs inside its seam (`pre_delayed`).
        self.attn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.ffn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        # `post_mult` is the 2.0 in the post gate's `2 * sigmoid(...)`, which
        # the AITER stages take as a parameter where the torch body has it
        # written in.
        self.hc_options = {
            "rms_eps": config.rms_norm_eps,
            "hc_eps": config.hc_eps,
            "sinkhorn_iters": config.hc_sinkhorn_iters,
            "post_mult": 2.0,
        }
        hc = config.hc_mult
        for sublayer in ("attn", "ffn"):
            for suffix, shape in (
                ("fn", (hc * (hc + 2), hc * config.hidden_size)),
                ("base", (hc * (hc + 2),)),
                ("scale", (3,)),
            ):
                self.register_parameter(
                    f"hc_{sublayer}_{suffix}",
                    atom_parameter(torch.empty(shape, dtype=torch.float32)),
                )
            self.register_buffer(f"hc_{sublayer}_fn_packed", None, persistent=False)
        # Set with the packs: attention's fused MXFP8 norm output, where the
        # HIP kernel can write row-major scales (`fuse_quant_supported`).
        self.hc_fuse_quant = False
        # Set with the packs: the FFN seam's MXFP8 norm output too, for a
        # shared expert that reads it (`MoE.takes_mxfp8_input`).
        self.hc_ffn_fuse_quant = False
        self.engram = None
        if spec.layer_id in config.engram_layer_ids:
            width = (
                (config.engram_max_ngram_size - 1)
                * config.engram_n_heads
                * config.engram_head_dim
            )
            self.engram = EngramOp(
                spec.layer_id,
                config.hidden_size,
                width,
                hc,
                config.rms_norm_eps,
                quant_config=converted_linear_config(config),
            )

    def process_weights_after_loading(self):
        for sublayer in ("attn", "ffn"):
            # Mono kernels still consume FP32 fn. Keep one read-only HIP pack
            # per weight, shared by all token counts and execution streams.
            setattr(
                self,
                f"hc_{sublayer}_fn_packed",
                pack_mhc_fn(getattr(self, f"hc_{sublayer}_fn")),
            )
        # Only a native group32 `wqkv_a` reads MXFP8; a per-channel one
        # quantizes its input per token.
        self.hc_fuse_quant = (
            self.hc_attn_fn_packed is not None
            and fuse_quant_supported()
            and self.attn.wqkv_a.native_a8_group_rows is not None
            and not self.attn.wqkv_a.runs_bf16
        )
        # The shared expert's gate_up reads the same pair of the FFN input
        # (bit for bit what it would quantize x to) on target and draft layers,
        # through the routed MegaMoE call where that computes it.
        self.hc_ffn_fuse_quant = (
            self.hc_ffn_fn_packed is not None
            and fuse_quant_supported()
            and self.ffn.takes_mxfp8_input()
        )

    def attention_forward(self, normed, cache, step, rope):
        """Keep BF16 for auxiliary readers and reuse the optional QKV quant."""
        if isinstance(normed, tuple):
            hidden, hidden_fp8, hidden_scale = normed
            return self.attn(
                hidden, hidden_scale, cache, step, rope, hidden_fp8=hidden_fp8
            )
        return self.attn(normed, None, cache, step, rope)

    def engram_forward(self, residual, embeddings, image_mask):
        if embeddings is None:
            raise ValueError("Engram rows must be prepared before model execution")
        return self.engram(
            residual, embeddings, None if image_mask is None else ~image_mask
        )

    def prepare_attention(self, state, embeddings, image_mask):
        if self.engram is not None:
            # Engram reads the residual between the post and the pre, so this
            # is the one seam that cannot fold: settling leaves nothing owed
            # and the projection below runs plain.
            state = state.settle()
            state = replace(
                state,
                residual=self.engram_forward(state.residual, embeddings, image_mask),
            )
        hc_fn = self.hc_attn_fn_packed
        residual, normed, pre, post, comb = pre_delayed(
            state.residual,
            state.pre_mix,
            hc_fn if hc_fn is not None else self.hc_attn_fn,
            self.hc_attn_scale,
            self.hc_attn_base,
            self.attn_norm.weight,
            **self.hc_options,
            norm_eps=self.attn_norm.eps,
            w_preshuffle_bf16=hc_fn is not None,
            fuse_quant=self.hc_fuse_quant,
            sublayer_output=state.pending,
            post_mix=state.post_mix,
            combination=state.combination,
        )
        return normed, residual, pre, post, comb

    def prepare_ffn(self, output, residual, pre, post, comb):
        # The attention post folds into this seam: the delayed kernel computes the
        # new residual, the gates and the normed FFN input.
        hc_fn = self.hc_ffn_fn_packed
        residual, normed, pre, post, comb = pre_delayed(
            residual,
            pre,
            hc_fn if hc_fn is not None else self.hc_ffn_fn,
            self.hc_ffn_scale,
            self.hc_ffn_base,
            self.ffn_norm.weight,
            **self.hc_options,
            norm_eps=self.ffn_norm.eps,
            w_preshuffle_bf16=hc_fn is not None,
            fuse_quant=self.hc_ffn_fuse_quant,
            sublayer_output=output,
            post_mix=post,
            combination=comb,
        )
        return normed, residual, pre, post, comb

    def finish_ffn(self, output, residual, pre, post, comb):
        # Owed, not applied: the next block's pre folds this post into its own
        # projection.
        return SinglePassHCState(residual, pre, output, post, comb)

    def forward(
        self, state, cache, step, rope, embeddings=None, image_mask=None, queries=None
    ):
        """``queries``: bounded replay's `QueryRows`, the rows the rest of the
        layer runs on, those the attention outputs (the runtime's reads them
        off the forward context, `runtime.v41_attention`)."""
        normed, residual, pre, post, comb = self.prepare_attention(
            state, embeddings, image_mask
        )
        output = self.attention_forward(normed, cache, step, rope)
        if queries is not None:
            residual, pre, post, comb = queries.take(residual, pre, post, comb)
        return self.ffn_forward(output, residual, pre, post, comb)

    def _ffn_forward_tensors(self, output, residual, pre, post, comb):
        hc_packed = getattr(self, "hc_ffn_fn_packed", None)
        elig_fn = getattr(self.ffn, "_decode_mono_eligible", None)
        if (
            try_moe_pre_mono is not None
            and hc_packed is not None
            and elig_fn is not None
            and elig_fn()
        ):
            *_, hc_mult, hidden = residual.shape
            rows = residual.numel() // (hc_mult * hidden)
            r2_out = try_moe_pre_mono(
                residual=residual,
                pre_mix=pre,
                sublayer_output=output,
                post_mix=post,
                combination=comb,
                hc_fn_packed=hc_packed,
                hc_scale=self.hc_ffn_scale,
                hc_base=self.hc_ffn_base,
                norm_weight=self.ffn_norm.weight,
                **self.hc_options,
                norm_eps=self.ffn_norm.eps,
                gate_weight=self.ffn.gate.weight,
                correction_bias=self.ffn.gate.e_score_correction_bias,
                routed_scaling_factor=self.ffn.routed_scaling_factor,
                topk=self.ffn.experts.top_k,
                renormalize=bool(self.ffn.experts.renormalize),
                scoring_func=self.ffn.experts.scoring_func,
                num_fused_shared_experts=self.ffn.experts.num_fused_shared_experts,
                num_valid_rows=pass_scheduled_tokens_gpu(rows),
                layer_id=self.ffn.layer_id,
            )
            if r2_out is not None:
                (
                    new_residual,
                    normed,
                    quant_out,
                    quant_scale,
                    next_pre,
                    post_out,
                    comb_out,
                    tw,
                    ti,
                ) = r2_out
                sh = self.ffn.shared_experts
                pass_mxfp8 = sh is not None and sh.reads_mxfp8_input()
                ffn_out = self.ffn.forward_pre_routed(
                    normed.reshape(-1, hidden),
                    tw,
                    ti,
                    x_fp8=quant_out.reshape(-1, hidden) if pass_mxfp8 else None,
                    x_scale=(
                        quant_scale.reshape(-1, hidden // 32) if pass_mxfp8 else None
                    ),
                ).view_as(normed)
                return new_residual, next_pre, ffn_out, post_out, comb_out
        normed, new_residual, next_pre, post_out, comb_out = self.prepare_ffn(
            output, residual, pre, post, comb
        )
        ffn_out = self.ffn(*normed) if isinstance(normed, tuple) else self.ffn(normed)
        return new_residual, next_pre, ffn_out, post_out, comb_out

    def _can_arm_combine_epilogue(
        self, x_bf16: torch.Tensor, residual: torch.Tensor, ep_mode: int
    ) -> bool:
        if arm_combine_mhc_epilogue is None:
            return False
        if not dsv41_gfx1250_opt_active(residual.device):
            return False
        if os.environ.get("ATOM_COMBINE_MHC_EPILOGUE", "1") != "1":
            return False
        if getattr(self.ffn, "tp_size", 1) != 1:
            return False
        if ep_mode == 1 and os.environ.get("ATOM_DSV41_MONO", "0") == "1":
            return False
        supp = (
            (
                residual.is_cuda
                and residual.is_contiguous()
                and x_bf16.is_contiguous()
                and mhc_post_supported(
                    residual.shape[-1], residual.shape[-2], residual.dtype
                )
            )
            if ep_mode == 1
            else post_reduce_supported(x_bf16, residual)
        )
        return bool(supp)

    def _ffn_forward_fused_epilogue(self, output, residual, pre, post, comb):
        ep_mode = int(getattr(self, "_fuse_combine_ep_mode", 0))
        expects_shared = getattr(self.ffn, "shared_experts", None) is not None
        use_tensors_path = (
            not is_plugin_mode()
            and dsv41_opt_master_enabled()
            and os.environ.get("ATOM_DSV41_MOE_PRE_MONO", "1") == "1"
            and getattr(self, "hc_ffn_fn_packed", None) is not None
        )
        hc_packed = getattr(self, "hc_ffn_fn_packed", None)
        elig_fn = getattr(self.ffn, "_decode_mono_eligible", None)
        if (
            use_tensors_path
            and try_moe_pre_mono is not None
            and hc_packed is not None
            and elig_fn is not None
            and elig_fn()
        ):
            *_, hc_mult, hidden = residual.shape
            rows = residual.numel() // (hc_mult * hidden)
            r2_out = try_moe_pre_mono(
                residual=residual,
                pre_mix=pre,
                sublayer_output=output,
                post_mix=post,
                combination=comb,
                hc_fn_packed=hc_packed,
                hc_scale=self.hc_ffn_scale,
                hc_base=self.hc_ffn_base,
                norm_weight=self.ffn_norm.weight,
                **self.hc_options,
                norm_eps=self.ffn_norm.eps,
                gate_weight=self.ffn.gate.weight,
                correction_bias=self.ffn.gate.e_score_correction_bias,
                routed_scaling_factor=self.ffn.routed_scaling_factor,
                topk=self.ffn.experts.top_k,
                renormalize=bool(self.ffn.experts.renormalize),
                scoring_func=self.ffn.experts.scoring_func,
                num_fused_shared_experts=self.ffn.experts.num_fused_shared_experts,
                num_valid_rows=pass_scheduled_tokens_gpu(rows),
                layer_id=self.ffn.layer_id,
            )
            if r2_out is not None:
                (
                    new_residual,
                    normed,
                    quant_out,
                    quant_scale,
                    next_pre,
                    post_out,
                    comb_out,
                    tw,
                    ti,
                ) = r2_out
                sh = self.ffn.shared_experts
                pass_mxfp8 = sh is not None and sh.reads_mxfp8_input()
                ep_out = None
                slot = None
                if self._can_arm_combine_epilogue(normed, new_residual, ep_mode):
                    ep_out = (
                        torch.empty_like(new_residual)
                        if ep_mode == 1
                        else torch.empty_like(normed)
                    )
                    slot = arm_combine_mhc_epilogue(
                        ep_mode,
                        ep_out,
                        new_residual,
                        post_out,
                        comb_out,
                        next_pre,
                        expects_shared=expects_shared,
                    )
                try:
                    ffn_out = self.ffn.forward_pre_routed(
                        normed.reshape(-1, hidden),
                        tw,
                        ti,
                        x_fp8=quant_out.reshape(-1, hidden) if pass_mxfp8 else None,
                        x_scale=(
                            quant_scale.reshape(-1, hidden // 32)
                            if pass_mxfp8
                            else None
                        ),
                    ).view_as(normed)
                finally:
                    if clear_combine_mhc_epilogue is not None:
                        clear_combine_mhc_epilogue(slot)
                if slot is not None and slot.consumed:
                    if ep_mode == 1:
                        return SinglePassHCState(ep_out, next_pre)
                    return SinglePassHCState(
                        new_residual, next_pre, None, None, None, collapsed=ep_out
                    )
                return self.finish_ffn(
                    ffn_out, new_residual, next_pre, post_out, comb_out
                )

        normed, new_residual, next_pre, post_out, comb_out = self.prepare_ffn(
            output, residual, pre, post, comb
        )
        normed_bf16 = normed[0] if isinstance(normed, tuple) else normed
        ep_out = None
        slot = None
        if self._can_arm_combine_epilogue(normed_bf16, new_residual, ep_mode):
            ep_out = (
                torch.empty_like(new_residual)
                if ep_mode == 1
                else torch.empty_like(normed_bf16)
            )
            slot = arm_combine_mhc_epilogue(
                ep_mode,
                ep_out,
                new_residual,
                post_out,
                comb_out,
                next_pre,
                expects_shared=expects_shared,
            )
        try:
            ffn_out = (
                self.ffn(*normed) if isinstance(normed, tuple) else self.ffn(normed)
            )
        finally:
            if clear_combine_mhc_epilogue is not None:
                clear_combine_mhc_epilogue(slot)
        if slot is not None and slot.consumed:
            if ep_mode == 1:
                return SinglePassHCState(ep_out, next_pre)
            return SinglePassHCState(
                new_residual, next_pre, None, None, None, collapsed=ep_out
            )
        return self.finish_ffn(ffn_out, new_residual, next_pre, post_out, comb_out)

    def ffn_forward(self, output, residual, pre, post, comb):
        """The layer after its attention: ``output`` and the seam's state."""
        if (
            not torch.compiler.is_compiling()
            and getattr(self, "_fuse_combine_ep_mode", 0) in (1, 2)
            and os.environ.get("ATOM_COMBINE_MHC_EPILOGUE", "1") == "1"
            and dsv41_gfx1250_opt_active(residual.device)
        ):
            return self._ffn_forward_fused_epilogue(output, residual, pre, post, comb)
        if (
            not torch.compiler.is_compiling()
            and getattr(self, "hc_ffn_fn_packed", None) is not None
            and hasattr(self, "_ffn_forward_tensors")
        ):
            new_residual, next_pre, ffn_out, post_out, comb_out = (
                self._ffn_forward_tensors(output, residual, pre, post, comb)
            )
            return self.finish_ffn(ffn_out, new_residual, next_pre, post_out, comb_out)
        normed, residual, pre, post, comb = self.prepare_ffn(
            output, residual, pre, post, comb
        )
        if isinstance(normed, tuple):
            # (bf16, fp8, e8m0): the shared expert reads the MXFP8 pair.
            return self.finish_ffn(self.ffn(*normed), residual, pre, post, comb)
        return self.finish_ffn(self.ffn(normed), residual, pre, post, comb)


class DeepseekV41ForCausalLM(nn.Module):
    """Text backbone and offline interface; TP and EP share the same rank group.

    RuntimeModel adapts this math to ModelRunner using prepared Engram values
    and a paged cache. The offline caller supplies its own private cache.
    """

    block_cls = Block

    # Disk-name -> param-name rules for `atom.model_loader.loader.load_model`.
    # V4's two tables carry over as they are; V4.1 needs one rename V4's
    # substring dict cannot express safely, and one tensor class that is not a
    # parameter at all:
    # - `.gate.bias` must be suffix-anchored. V4.1 ships a second routing bias
    #   `.gate.bias_vl` for image sentinel tokens, and a substring rule renames
    #   it to a parameter that does not exist.
    # - Engram embedding tables are host-owned mmap resources loaded by
    #   `model_loader.deepseek_v41.engram_tables`; mapping them to None drops
    #   them here instead of reporting them as unroutable.
    weights_mapper = WeightsMapper(
        orig_to_new_substr={".engram.embed.": None},
        orig_to_new_suffix={".gate.bias": ".gate.e_score_correction_bias"},
    )
    weights_mapping: ClassVar[dict[str, str]] = {".scale": ".weight_scale_inv"}
    # Substring keys, so the dots carry the meaning: `attn.wkv` must not
    # reach `attn.compressor.wkv`, nor `attn.wq_a` reach `attn.wq_b`.
    packed_modules_mapping: ClassVar[dict[str, tuple[str, int]]] = {
        "attn.wq_a": ("attn.wqkv_a", 0),
        "attn.wkv": ("attn.wqkv_a", 1),
        "compressor.wkv": ("compressor.wkv_gate", 0),
        "compressor.wgate": ("compressor.wkv_gate", 1),
        "shared_experts.w1": ("shared_experts.gate_up_proj", 0),
        "shared_experts.w3": ("shared_experts.gate_up_proj", 1),
    }

    def __init__(
        self, config, *, max_length, online_quant_config=None, eplb_layer_end=None
    ):
        super().__init__()
        group = get_tp_group()
        config.validate_parallelism(group.world_size, group.world_size)
        if not 1 <= max_length <= config.max_position_embeddings:
            raise ValueError("Invalid offline context capacity")
        self.config, self.max_length = config, max_length
        self.topology = build_attention_topology(config)[: config.num_hidden_layers]
        self.embed = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        # One shared configuration owns all expert source/online quantization
        # rules. Native attention and Engram projections own their A8 layouts.
        # Shared experts keep the converted spec; online patterns may convert
        # the routed experts.
        self.moe_quant_config = make_v4_quant_config(
            config,
            online_quant_config=online_quant_config,
            shared_expert_spec=converted_linear_spec(config),
            online_routed_experts=True,
        )
        # Read by the loader's shared-expert rename (`_fuse_shared_expert`).
        self.quant_config = self.moe_quant_config
        # A stream earns a hardware queue only where two branches are live at
        # once -- overlapping lifetimes, not independent data. One per model
        # rather than per layer, because layers do not overlap.
        # `ATOM_DSV41_SIDE_STREAMS` picks the level and the environment doc
        # carries what each one measured.
        #
        # The compressor borrows the MoE's wherever it forks: its lifetime ends
        # at the scorer, a sublayer before the shared expert is issued, and the
        # MoE joins this stream inside its own forward. Only the indexer is
        # ever live beside both, so only it costs a queue.
        on_device = torch.cuda.is_available()
        level = envs.ATOM_DSV41_SIDE_STREAMS
        if level not in (0, 1, 2):
            raise ValueError(f"ATOM_DSV41_SIDE_STREAMS must be 0, 1 or 2, not {level}")
        if not on_device:
            level = 0
        self.alt_stream = torch.cuda.Stream() if on_device else None
        self.compress_stream = self.alt_stream if level >= 1 else None
        self.index_stream = torch.cuda.Stream() if level == 2 else None
        self.layers = nn.ModuleList(
            self.block_cls(
                config,
                spec,
                prefix=f"layers.{spec.layer_id}",
                moe_quant_config=self.moe_quant_config,
                alt_stream=self.alt_stream,
                compress_stream=self.compress_stream,
                index_stream=self.index_stream,
                # Unplaced decoder layers keep the non-EPLB expert layout;
                # weight allocation must not include their unused replicas.
                enable_eplb=eplb_layer_end is None or spec.layer_id < eplb_layer_end,
            )
            for spec in self.topology
        )
        if not is_plugin_mode() and dsv41_opt_master_enabled():
            for idx in range(len(self.layers)):
                if (
                    idx + 1 < len(self.layers)
                    and self.layers[idx + 1].engram is not None
                ):
                    self.layers[idx]._fuse_combine_ep_mode = 1
            if len(self.layers) > 0:
                self.layers[-1]._fuse_combine_ep_mode = 2
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.head = ParallelHead(config.vocab_size, config.hidden_size)
        self.window_rope = RotaryEmbedding(
            config.qk_rope_head_dim, max_length, base=config.rope_theta
        )
        scaling = config.rope_scaling
        self.global_rope = RotaryEmbedding(
            config.qk_rope_head_dim,
            max_length,
            base=config.compress_rope_theta,
            original_length=scaling["original_max_position_embeddings"],
            factor=scaling["factor"],
            beta_fast=scaling["beta_fast"],
            beta_slow=scaling["beta_slow"],
        )
        # gfx1250 FP4 indexer: the folded weights_proj quant kernel reads one
        # [max_pos, rope_dim] cos|sin table. Build it here, once, so it is sized
        # into the memory profile rather than allocated lazily mid-decode (after
        # KV sizing). An Indexer exists only on FULL/REINDEX layers, which are
        # never ratio 0, and those layers take global_rope. Window layers do
        # not. Only when the fold can run (NATURAL => gfx1250).
        if (
            envs.ATOM_DSV41_FUSE_WEIGHTS_PROJ
            and get_current_atom_config().index_cache_layout == NATURAL
        ):
            self.global_rope.register_buffer(
                "cos_sin_cache",
                torch.cat(
                    (self.global_rope.cos_cache, self.global_rope.sin_cache), dim=-1
                ).contiguous(),
                persistent=False,
            )

    @property
    def model(self):
        """V4 keeps its backbone under `self.model`; here the class is it.

        The only indirection the borrowed V4 attributes reach through, which
        is what lets them be used verbatim rather than copied. A property, not
        a submodule, so parameter traversal does not recurse.
        """
        return self

    load_weights = DeepseekV4ForCausalLM.load_weights

    # Whether the shared expert went into the routed buffer is a per-layer
    # fact, so V4 reads it off a built layer rather than off a global flag.
    # That reaches the layers through `self.model`, so it applies here as is.
    disable_fused_shared_loading = DeepseekV4ForCausalLM.disable_fused_shared_loading

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        """(param_name, weight_name, expert_id, shard_id) for FusedMoE.

        V4.1 names its routed experts as V4 does, `ffn.experts.{e}.w{1,2,3}`.
        The count is the one thing to get right: a fused shared expert takes a
        slot of its own at `n_routed_experts`, and a mapping that is one short
        leaves it uninitialized while one that is too long mis-loads every
        expert. Both this and the rename above answer that from the same
        property, so the mapping cannot disagree with the names it is given.
        """
        shared = (
            0 if self.disable_fused_shared_loading else self.config.n_shared_experts
        )
        return FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="w1",
            ckpt_down_proj_name="w2",
            ckpt_up_proj_name="w3",
            num_experts=self.config.n_routed_experts + shared,
        )

    def begin_forward(self, hidden, engram_embeddings):
        from atom.utils.region_graph import reset_unjoined_side_streams

        reset_unjoined_side_streams()
        if isinstance(engram_embeddings, EngramStagedRows):
            engram_embeddings.stage()

    def end_forward(self, hidden, engram_embeddings):
        from atom.utils.region_graph import drain_unjoined_side_streams

        if isinstance(engram_embeddings, EngramStagedRows):
            engram_embeddings.join()
        if self.alt_stream is not None:
            drain_unjoined_side_streams(torch.cuda.current_stream(hidden.device))

    def forward_hidden(
        self,
        token_ids,
        cache,
        step,
        engram_embeddings=None,
        *,
        inputs_embeds=None,
        image_mask=None,
    ):
        # ATOM's sharded embedding consumes flat tokens; restore this offline
        # interface's batch/sequence dimensions before entering model math.
        hidden = (
            self.embed(token_ids.flatten()).view(
                *token_ids.shape, self.config.hidden_size
            )
            if inputs_embeds is None
            else inputs_embeds
        )
        engram_embeddings = {} if engram_embeddings is None else engram_embeddings
        # Fork immediately before layer 0, after embedding and its TP reduce.
        # This also makes offline forwards obey the lazy staging contract.
        self.begin_forward(hidden, engram_embeddings)
        state = SinglePassHCState.from_embeddings(hidden, self.config.hc_mult)
        for spec, layer in zip(self.topology, self.layers):
            rope = self.global_rope if spec.ratio else self.window_rope
            state = layer(
                state,
                cache,
                step,
                rope,
                engram_embeddings.get(spec.layer_id),
                image_mask=image_mask,
            )
        hidden = state.collapse()
        self.end_forward(hidden, engram_embeddings)
        return hidden

    @torch.inference_mode()
    def forward(
        self,
        token_ids,
        cache,
        engram_embeddings=None,
        *,
        full_logits=False,
        logits_start=0,
        inputs_embeds=None,
        image_mask=None,
    ):
        """Execute every input token; optionally project only a logit suffix."""
        if token_ids.ndim != 2:
            raise ValueError("Offline token IDs must have shape [batch, tokens]")
        if not 0 <= logits_start < token_ids.shape[1] or (
            logits_start and not full_logits
        ):
            raise ValueError("logits_start requires a valid full-logits suffix")
        step = cache.begin_step(cache.position, token_ids.shape[1], token_ids.shape[0])
        # Serving publishes this metadata in the attention backend. The offline
        # entry owns it for one call too, so every MoE uses the same fixed hook.
        context = get_forward_context()
        previous = context.attn_metadata
        context.attn_metadata = SimpleNamespace(image_mask=image_mask)
        try:
            hidden = self.forward_hidden(
                token_ids,
                cache,
                step,
                engram_embeddings,
                inputs_embeds=inputs_embeds,
                image_mask=image_mask,
            )
        finally:
            context.attn_metadata = previous
        hidden = hidden[:, logits_start:] if full_logits else hidden[:, -1]
        logits = self.head.get_logits(self.norm(hidden).flatten(0, -2))
        logits = logits.reshape(logits.shape[0], -1).unflatten(0, hidden.shape[:-1])
        cache.finish_step(step)
        return logits
