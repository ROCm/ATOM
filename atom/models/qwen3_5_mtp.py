# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Qwen3.5 MTP model."""

import logging
import re

import torch
from aiter import QuantType
from aiter.dist.parallel_state import get_tp_group
from aiter.tuned_gemm import tgemm
from torch import nn

from atom.config import Config
from atom.model_ops.embed_head import (
    ParallelLMHead,
    ReplicatedEmbedding,
    VocabParallelEmbedding,
)
from atom.model_ops.linear import ColumnParallelLinear, ReplicatedLinear
from atom.model_ops.moe import FusedMoE
from atom.model_ops.moe_tail_norm import MoEGatedSum
from atom.model_ops.mtp_pre_fc_norm import (
    mtp_embed_pre_fc_norms,
    mtp_embed_pre_fc_norms_supported,
)
from atom.model_ops.utils import atom_parameter
from atom.models.qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5RMSNorm,
    allreduce_norm_fusion_enabled,
    get_qwen3_5_text_config,
)
from atom.models.qwen3_next import defer_moe_gated_sums
from atom.models.utils import IntermediateTensors
from atom.utils import envs

from .utils import maybe_prefix

logger = logging.getLogger("atom")


# Up to here (decode and draft steps) the replicated fc runs whole on each rank.
_REPLICATED_FC_MAX_TOKENS = 1024
# ATOM_MTP_FUSED_FC_NORM: the fused norm + fc kernel up to this many rows; it
# is slower than the norm kernel + fc GEMM on wider passes.
_FUSED_FC_NORM_MAX_ROWS = 32
# Rows of the embedding normed per launch when the normed table is built.
_NORMED_EMBED_CHUNK = 8192


def _dual_norm_inputs_ok(a: torch.Tensor, b: torch.Tensor) -> bool:
    # What the two-input norm takes: 2-D rows of one dtype, last dim contiguous.
    return (
        a.dim() == b.dim() == 2
        and a.shape == b.shape
        and a.dtype == b.dtype
        and a.stride(-1) == b.stride(-1) == 1
    )


# @support_torch_compile
class Qwen3_5MultiTokenPredictor(nn.Module):
    def __init__(self, atom_config: Config, prefix: str = ""):
        super().__init__()

        quant_config = atom_config.quant_config

        config = get_qwen3_5_text_config(atom_config)

        self.config = config

        self.vocab_size = config.vocab_size

        self.mtp_start_layer_idx = config.num_hidden_layers
        self.num_mtp_layers = getattr(config, "mtp_num_hidden_layers", 1)

        self.embed_tokens = VocabParallelEmbedding(
            self.vocab_size,
            config.hidden_size,
        )

        # Replicated fc (ATOM_MTP_REPLICATED_FC): every rank has the whole fc
        # output without the all-gather. Its input is the same on every rank (the
        # post-collective target hidden and the draft token's embedding), so is
        # its output.
        self.replicated_fc = (
            envs.ATOM_MTP_REPLICATED_FC and get_tp_group().world_size > 1
        )
        fc_cls = ReplicatedLinear if self.replicated_fc else ColumnParallelLinear
        self.fc = fc_cls(
            self.config.hidden_size * 2,
            self.config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.fc",
        )
        self.dual_pre_fc_norm = envs.ATOM_MTP_DUAL_PRE_FC_NORM
        self.fused_embed_pre_fc_norm = envs.ATOM_MTP_FUSED_EMBED_PRE_FC_NORM
        # ATOM_MTP_FUSED_FC_NORM: pre_fc_norm_embedding of the whole embedding
        # table, built by build_normed_embedding once the table is final.
        self.normed_embedding: torch.Tensor | None = None

        # ATOM_MTP_FUSE_ALLREDUCE_NORM: the target's all-reduce fusions. o_proj,
        # its all-reduce and post_attention_layernorm in one kernel, and the MoE
        # output's all-reduce in the final norm. The layer's input (the fc
        # output) is complete on every rank, so its input norm does not reduce.
        fuse_allreduce_norm = (
            envs.ATOM_MTP_FUSE_ALLREDUCE_NORM and allreduce_norm_fusion_enabled()
        )
        self.layers = torch.nn.ModuleList(
            Qwen3_5DecoderLayer(
                atom_config,
                layer_type="full_attention",
                prefix=f"{prefix}.layers.{idx}",
                layer_num=idx,
                fuse_allreduce_norm=fuse_allreduce_norm,
                input_is_reduced=True,
            )
            for idx in range(
                self.mtp_start_layer_idx,
                self.mtp_start_layer_idx + self.num_mtp_layers,
            )
        )
        # ATOM_MTP_DRAFT_ATTN_WINDOW: the draft layer attends to its last W
        # positions only (a sliding-window mask on the full KV cache, nothing
        # freed). The verify keeps full attention, so only how often drafts are
        # accepted can change, not the output distribution.
        draft_window = envs.ATOM_MTP_DRAFT_ATTN_WINDOW
        if draft_window > 0:
            for layer in self.layers:
                layer.self_attn.attn.impl.sliding_window = draft_window
        # ATOM_MTP_MONO: one kernel for the pass after the attention (TP1 / DP
        # ranks only; off by default)
        if envs.ATOM_MTP_MONO and get_tp_group().world_size == 1:
            from atom.models.qwen3_5_draft_mono import make_hook

            hook = make_hook(atom_config.model)
            for layer in self.layers:
                layer.draft_mono = hook

        self.norm = Qwen3_5RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            fused_allreduce=fuse_allreduce_norm,
        )
        self.pre_fc_norm_hidden = Qwen3_5RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.pre_fc_norm_embedding = Qwen3_5RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        # One MTP layer a step, each read by the final norm (mtp_num_hidden_layers
        # is 1 for every Qwen3.5 checkpoint; with more, each still feeds `norm`).
        # The final norm covers only the rows the head reads (select_rows),
        # which the combine's tail does not: it stays the tail kernel's.
        # ATOM_MTP_MONO_MOE: the drafter's MoE block and the final norm after it
        # in the target's fused TP4 kernel (ATOM_QWEN_MONO_MOE: router, top-k,
        # experts, shared expert, gated add, all-reduce, residual add, norm).
        # It needs the final norm to all-reduce (ATOM_MTP_FUSE_ALLREDUCE_NORM).
        # Before defer_moe_gated_sums, which it otherwise refuses: a step the
        # fused kernel declines (prefill, > 128 rows) runs the deferred path.
        # The one MTP layer is index 0 here, so it writes the kernel's parity-0
        # output and leaves the target's last layer's (parity 1) alone.
        if envs.ATOM_MTP_MONO_MOE and fuse_allreduce_norm:
            from atom.model_ops.qwen_mono_moe.integration import enable_mono_moe

            enable_mono_moe(self.layers, self.norm)
        for layer in self.layers:
            defer_moe_gated_sums(
                [layer],
                self.norm,
                combine_tail=False,
                tp_partial=envs.ATOM_FUSED_MOE_TAIL_AR_NORM,
            )
            # Step 0 keeps its rows before o_proj (ATOM_MTP_SELECT_ROWS_BEFORE_O_PROJ),
            # and the output gate (with that selection) goes to the attention's
            # epilogue (ATOM_MTP_ATTN_GATE_IN_REDUCE).
            layer.select_rows_before_o_proj = envs.ATOM_MTP_SELECT_ROWS_BEFORE_O_PROJ
            layer.self_attn.gate_in_attention = envs.ATOM_MTP_ATTN_GATE_IN_REDUCE

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def build_normed_embedding(self) -> None:
        """pre_fc_norm_embedding of every row of the local embedding table
        (ATOM_MTP_FUSED_FC_NORM), by the norm kernel the default path runs, so
        a gathered row is that path's normed row bit for bit."""
        from aiter.ops.fused_qk_rmsnorm_group_quant import fused_qk_rmsnorm_group_quant

        weight = self._local_embedding_weight()
        fc_weight = getattr(self.fc, "weight", None)
        if (
            weight is None
            or not (self.replicated_fc or get_tp_group().world_size == 1)
            or self.fc.quant_type.value != QuantType.No.value
            or getattr(fc_weight, "is_shuffled", False)
            or weight.dtype != torch.bfloat16
        ):
            logger.warning(
                "ATOM_MTP_FUSED_FC_NORM: needs a local bf16 embedding table and "
                "the replicated bf16 fc; keeping the unfused fc"
            )
            return
        table = torch.empty_like(weight)
        norm = self.pre_fc_norm_embedding
        for start in range(0, weight.shape[0], _NORMED_EMBED_CHUNK):
            rows = slice(start, start + _NORMED_EMBED_CHUNK)
            fused_qk_rmsnorm_group_quant(
                q=weight[rows],
                q_weight=norm.weight.data,
                q_epsilon=norm.variance_epsilon,
                q_out_unquantized=table[rows],
                gemma_norm=True,
            )
        self.normed_embedding = table
        logger.info(
            "Qwen3.5 MTP: normed embedding table for the fused fc (%d x %d)",
            table.shape[0],
            table.shape[1],
        )

    def _fused_fc_norm(
        self, input_ids: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor | None:
        """fc(cat(norm_e(embed[ids]), norm_h(hidden))) in one launch
        (ATOM_MTP_FUSED_FC_NORM), or None where it does not apply."""
        from aiter.ops.triton.gemm.fused.fused_rmsnorm_gemm_a16w16 import (
            fused_rmsnorm_gemm_a16w16,
            fused_rmsnorm_gemm_a16w16_supported,
        )

        rows = hidden_states.shape[0]
        weight = self.fc.weight
        if not (
            0 < rows <= _FUSED_FC_NORM_MAX_ROWS
            and input_ids.dim() == 1
            and input_ids.shape[0] == rows
            and input_ids.dtype == torch.int32
            and input_ids.is_contiguous()
            and hidden_states.dim() == 2
            and hidden_states.dtype == weight.dtype
            and hidden_states.stride(-1) == 1
            and fused_rmsnorm_gemm_a16w16_supported(
                rows, weight.shape[0], hidden_states.shape[1], 2, weight.dtype
            )
        ):
            return None
        hnorm = self.pre_fc_norm_hidden
        return fused_rmsnorm_gemm_a16w16(
            self.normed_embedding,
            weight,
            None,
            None,
            hidden_states,
            hnorm.weight.data,
            hnorm.variance_epsilon,
            row_index=input_ids,
        )

    def _fc(self, x: torch.Tensor) -> torch.Tensor:
        if not self.replicated_fc:
            return get_tp_group().all_gather(self.fc(x))
        tp = get_tp_group()
        if (
            x.shape[0] <= _REPLICATED_FC_MAX_TOKENS
            or tp.world_size == 1
            or self.fc.quant_type.value != QuantType.No.value
            or getattr(self.fc.weight, "is_shuffled", False)
        ):
            return self.fc(x)
        # A prefill chunk: the full GEMM would be TP times the FLOPs, so this
        # rank's rows of the weight (what ColumnParallelLinear holds) and the
        # all-gather, as without the flag.
        rows = self.fc.weight.shape[0] // tp.world_size
        shard = self.fc.weight[tp.rank_in_group * rows :][:rows]
        return tp.all_gather(tgemm.mm(x, shard, None, otype=x.dtype))

    def _pre_fc_norms(
        self, inputs_embeds: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        """cat([pre_fc_norm_embedding(e), pre_fc_norm_hidden(h)], -1) in one
        launch: the two-input mode of the kernel GemmaRMSNorm runs, each norm
        storing into its half of the fc input."""
        from aiter.ops.fused_qk_rmsnorm_group_quant import fused_qk_rmsnorm_group_quant

        hidden = hidden_states.shape[-1]
        out = torch.empty(
            (hidden_states.shape[0], 2 * hidden),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        fused_qk_rmsnorm_group_quant(
            q=inputs_embeds,
            q_weight=self.pre_fc_norm_embedding.weight.data,
            q_epsilon=self.pre_fc_norm_embedding.variance_epsilon,
            q_out_unquantized=out[:, :hidden],
            k=hidden_states,
            k_weight=self.pre_fc_norm_hidden.weight.data,
            k_epsilon=self.pre_fc_norm_hidden.variance_epsilon,
            k_out=out[:, hidden:],
            gemma_norm=True,
        )
        return out

    def _local_embedding_weight(self) -> torch.Tensor | None:
        """The embedding table when the lookup is a plain local gather (a
        replicated table, or the whole vocab on one rank), else None: a
        sharded lookup all-reduces partial rows, which a fused gather cannot."""
        embed = self.embed_tokens
        if isinstance(embed, ReplicatedEmbedding) or (
            isinstance(embed, VocabParallelEmbedding) and embed.tp_size == 1
        ):
            return embed.weight
        return None

    def _embed_pre_fc_norms(
        self, input_ids: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor | None:
        """The fc input from the ids in one launch
        (ATOM_MTP_FUSED_EMBED_PRE_FC_NORM), or None where it does not apply."""
        weight = self._local_embedding_weight()
        if weight is None or not mtp_embed_pre_fc_norms_supported(
            input_ids, weight, hidden_states
        ):
            return None
        return mtp_embed_pre_fc_norms(
            input_ids,
            weight,
            hidden_states,
            self.pre_fc_norm_embedding.weight.data,
            self.pre_fc_norm_embedding.variance_epsilon,
            self.pre_fc_norm_hidden.weight.data,
            self.pre_fc_norm_hidden.variance_epsilon,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
        select_rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The final-normed hidden states, of rows `select_rows` only when
        given (`out[i]` is row `select_rows[i]`, as `index_select` picks them)."""
        fc_input = fc_out = None
        # Precedence (fc_out producers, first that applies wins):
        # 1. ATOM_MTP_MONO_PRE (TP1, <= 16 rows): one kernel up to the q/k/v
        #    projection; it also hands the layer the qkv, so it goes first.
        # 2. ATOM_MTP_FUSED_FC_NORM: the norms and the fc in one launch (the same
        #    fc output, no qkv); passes MONO_PRE declines (prefill, > 16 rows).
        # 3. ATOM_MTP_FUSED_EMBED_PRE_FC_NORM / the unfused norms, then fc.
        # With ATOM_MTP_MONO_PRE off `_mono_pre` is never set: the tip's order.
        pre = self.__dict__.get("_mono_pre")
        if (
            pre is not None
            and inputs_embeds is None
            and pre.applies(input_ids, hidden_states)
        ):
            # ATOM_MTP_MONO_PRE: one kernel up to the q/k/v projection; the layer
            # takes its residual (the fc output) and the attention its q/k/v from it
            fc_out, qkv = pre.run(input_ids, hidden_states)
            layer = self.layers[spec_step_idx % self.num_mtp_layers]
            layer._mono_pre_out = (fc_out, qkv)
        if (
            fc_out is None
            and inputs_embeds is None
            and self.normed_embedding is not None
        ):
            # ATOM_MTP_FUSED_FC_NORM: the norms and the fc in one launch.
            fc_out = self._fused_fc_norm(input_ids, hidden_states)
        if fc_out is None and inputs_embeds is None and self.fused_embed_pre_fc_norm:
            fc_input = self._embed_pre_fc_norms(input_ids, hidden_states)
        if fc_out is not None:
            pass
        elif fc_input is not None:
            hidden_states = fc_input
        else:
            if inputs_embeds is None:
                inputs_embeds = self.embed_input_ids(input_ids)
            assert hidden_states.shape[-1] == inputs_embeds.shape[-1]
            if self.dual_pre_fc_norm and _dual_norm_inputs_ok(
                inputs_embeds, hidden_states
            ):
                hidden_states = self._pre_fc_norms(inputs_embeds, hidden_states)
            else:
                inputs_embeds = self.pre_fc_norm_embedding(inputs_embeds)
                hidden_states = self.pre_fc_norm_hidden(hidden_states)
                hidden_states = torch.cat([inputs_embeds, hidden_states], dim=-1)
        hidden_states = fc_out if fc_out is not None else self._fc(hidden_states)
        residual = None

        current_step_idx = spec_step_idx % self.num_mtp_layers
        # ATOM_MTP_SELECT_ROWS_BEFORE_MOE: the layer keeps the selected rows
        # right after its attention, so its MoE (router, EP dispatch, experts,
        # combine, shared expert) and the final norm run on one row a sequence.
        # Not for an empty selection: the MoE would then run on zero rows (a
        # zero-sized GEMM grid); every rank still runs it on its full rows.
        layer_rows = (
            select_rows
            if envs.ATOM_MTP_SELECT_ROWS_BEFORE_MOE
            and select_rows is not None
            and select_rows.shape[0] > 0
            else None
        )
        hidden_states, residual = self.layers[current_step_idx](
            positions=positions,
            hidden_states=hidden_states,
            residual=residual,
            **({"select_rows": layer_rows} if layer_rows is not None else {}),
        )
        if layer_rows is not None:
            select_rows = None  # already selected
        mono = getattr(self.layers[current_step_idx], "draft_mono", None)
        if mono is not None and residual is None and mono.last is hidden_states:
            # ATOM_MTP_MONO: the kernel ran the MoE, the final norm and the head;
            # these are the final-normed rows. It takes precedence over the tip's
            # MoE tails below (ATOM_FUSED_MOE_TAIL_NORM, ATOM_MTP_TAIL_LMHEAD_QUANT:
            # nothing is prepared for the FP8 draft head, which then quantizes
            # its input itself). With ATOM_MTP_SELECT_ROWS_BEFORE_MOE the layer
            # already kept the rows (select_rows is None here).
            if select_rows is not None:
                hidden_states = torch.index_select(hidden_states, 0, select_rows)
            return hidden_states

        if isinstance(hidden_states, MoEGatedSum):
            # ATOM_MTP_TAIL_LMHEAD_QUANT: the same launch also writes the draft
            # FP8 LM head's activation quant (draft_tail_quant).
            from atom.model_ops import draft_tail_quant

            if (
                draft_tail_quant.ENABLED
                and not self.norm.fused_allreduce
                and draft_tail_quant.applies(
                    hidden_states, residual, self.norm.weight, select_rows, False
                )
                and (
                    select_rows.shape[0]
                    if select_rows is not None
                    else hidden_states.shared.shape[0]
                )
                <= draft_tail_quant.MAX_ROWS
            ):
                out = draft_tail_quant.moe_gather_tail_rmsnorm_fp8g128(
                    hidden_states,
                    residual,
                    self.norm.weight,
                    self.norm.variance_epsilon,
                    select_rows,
                )
                if mono is not None:  # ATOM_MTP_MONO_CHECK (a no-op otherwise)
                    mono.check_hidden(out)
                return out
            # ATOM_FUSED_MOE_TAIL_NORM: the layer's gated shared-expert add, its
            # residual add and this norm in one launch, over the selected rows
            # only, and no residual store (nothing reads it).
            out = self.norm.forward_moe_tail(
                hidden_states, residual, rows=select_rows, write_residual=False
            )
            if mono is not None:  # ATOM_MTP_MONO_CHECK (a no-op otherwise)
                mono.check_hidden(out)
            return out
        hidden_states, _ = self.norm(hidden_states, residual)
        if select_rows is not None:
            hidden_states = torch.index_select(hidden_states, 0, select_rows)
        if mono is not None:
            mono.check_hidden(hidden_states)
        return hidden_states


# @support_torch_compile
class Qwen3_5MTP(nn.Module):
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
        ".gate.": (".gate.", 0),
        "shared_expert_gate": ("gate", 1),
    }
    weights_mapping = {"mtp.": "model."}
    # On a decode step, step 0 runs the target's verify stream at the target's
    # own recorded shape, so it can replay a graph too
    # (EagleProposer._step0_graphed).
    draft_step0_graph = True

    def remap_mtp_weight_name(self, name: str) -> str | None:
        """Filter MTP weights; remap (mtp.* → model.*) is via weights_mapping."""
        shared_weight_names = ["embed_tokens", "lm_head"]

        # MTP-specific weights
        if name.startswith("mtp."):
            return name

        # Shared weights loaded into both target and draft
        if any(key in name for key in shared_weight_names):
            return name

        # Skip target model weights
        return None

    def __init__(self, atom_config: Config, prefix: str = ""):
        super().__init__()
        config = get_qwen3_5_text_config(atom_config)
        self.config = config

        # Reindex MTP exclude entries on a copy: checkpoint uses 0-based
        # indices (mtp.layers.0.*) but the model uses absolute indices
        # starting at num_hidden_layers (mtp.layers.60.*).
        mtp_start = config.num_hidden_layers
        mtp_atom_config = atom_config
        if atom_config.quant_config is not None and mtp_start > 0:
            import copy

            pat = re.compile(r"^mtp\.layers\.(\d+)\.")
            new_excludes = []
            changed = False
            for entry in atom_config.quant_config.exclude_layers:
                m = pat.match(entry)
                if m:
                    changed = True
                    old_idx = int(m.group(1))
                    entry = pat.sub(f"mtp.layers.{mtp_start + old_idx}.", entry)
                new_excludes.append(entry)
            if changed:
                mtp_atom_config = copy.copy(atom_config)
                mtp_qc = copy.copy(atom_config.quant_config)
                mtp_qc.exclude_layers = list(dict.fromkeys(new_excludes))
                mtp_atom_config.quant_config = mtp_qc

        self.model = Qwen3_5MultiTokenPredictor(
            atom_config=mtp_atom_config, prefix=maybe_prefix(prefix, "mtp")
        )
        # ATOM_FUSED_MOE_TAIL_NORM: the proposer hands `forward` the rows its
        # head reads (`select_rows`), and the final norm covers only those.
        self.forward_selects_rows = envs.ATOM_FUSED_MOE_TAIL_NORM

        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )

    def _draft_mono(self):
        """The ATOM_MTP_MONO hook of the drafter layer, or None (flag off, or a
        predictor without layers)."""
        layers = getattr(self.model, "layers", None)
        return getattr(layers[0], "draft_mono", None) if layers else None

    def post_share_with_target(self, target_base: nn.Module) -> None:
        """Replicate the draft's embedding once it is final
        (ATOM_QWEN35_MTP_REPLICATED_EMBED).

        Runs after the drafter shared the target's embed, so it is whatever the
        draft really reads. The table is all-gathered from the sharded copy
        rather than re-read from the checkpoint, so the replicated rows are
        those very bits. Then, with ATOM_MTP_FUSED_FC_NORM, the normed copy of
        the final table for the fused fc. A no-op with both flags off.
        """
        mono = self._draft_mono()
        if mono is not None:
            mono._init()  # compile and bind before any graph capture
        if envs.ATOM_MTP_MONO_PRE and get_tp_group().world_size == 1:
            from atom.models.qwen3_5_draft_mono import make_pre_hook

            self.model._mono_pre = make_pre_hook(self.model)
        tp = get_tp_group()
        if envs.ATOM_QWEN35_MTP_REPLICATED_EMBED and tp.world_size > 1:
            self._replicate_embedding(tp)
        if envs.ATOM_MTP_FUSED_FC_NORM:
            self.model.build_normed_embedding()

    def _replicate_embedding(self, tp) -> None:
        sharded = self.model.embed_tokens
        assert isinstance(sharded, VocabParallelEmbedding), type(sharded)
        full = tp.all_gather(sharded.weight.data, dim=0)
        assert full.shape[0] == sharded.num_embeddings, tuple(full.shape)
        # Built on meta, then handed the gathered table: no second full-size
        # allocation for a weight that is overwritten anyway.
        with torch.device("meta"):
            replicated = ReplicatedEmbedding(full.shape[0], full.shape[1])
        replicated.weight = atom_parameter(full)
        # Only the draft's attribute is rebound; the target keeps its shard.
        self.model.embed_tokens = replicated
        logger.info(
            "Qwen3.5 MTP embedding: REPLICATED (%d x %d per rank, no "
            "post-embed all-reduce)",
            full.shape[0],
            full.shape[1],
        )
        torch.cuda.empty_cache()

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ):
        hidden_states = self.model(
            input_ids,
            positions,
            hidden_states,
            intermediate_tensors,
            inputs_embeds,
            select_rows=kwargs.get("select_rows"),
        )
        return hidden_states

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor | None:
        return self.lm_head(hidden_states)

    def compute_draft_ids(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
        *,
        out: torch.Tensor,
    ) -> torch.Tensor:
        """Greedy draft token ids via distributed argmax — each rank reduces its
        own vocab shard and only [N, 2] is all-gathered, instead of the full
        [N, vocab] that compute_logits() would gather. Token-identical to
        compute_logits(...).argmax(-1): the draft path never hits the LM head's
        prefill last-token slice (is_draft is set for the whole propose loop),
        so both see the same rows.
        """
        mono = self._draft_mono()
        if (
            mono is not None
            and mono.last is hidden_states
            and mono.ids is not None
            and not any(
                getattr(self.lm_head, name, None) is not None
                for name in ("spec_rs", "draft_presence", "draft_vocab")
            )
        ):
            # ATOM_MTP_MONO: the kernel's own argmax (of its MXFP8 head). It stands
            # in for the plain argmax and for ATOM_MTP_DRAFT_LM_HEAD_FP8's (both an
            # argmax of a head copy: only acceptance can differ). Not for what
            # compute_argmax_token does beyond an argmax: ATOM_MTP_REJECTION_SAMPLING
            # (draws the draft from q and records q for the verify; skipping it
            # would leave the verify a stale q), ATOM_MTP_DRAFT_PRESENCE_PENALTY and
            # ATOM_MTP_DRAFT_VOCAB. With any of those the head below runs on the
            # kernel's final-normed rows.
            out.reshape(-1)[: mono.ids.shape[0]].copy_(mono.ids)
            return out
        ids = self.lm_head.compute_argmax_token(hidden_states, out=out)
        if mono is not None:
            mono.check_ids(ids)
        return ids

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        # Params for weights, fp8 weight scales, fp8 activation scales
        # (param_name, weight_name, expert_id, shard_id)
        return FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.n_routed_experts
            + (self.config.n_shared_experts or 0),
        )
