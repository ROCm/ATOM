# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3.8-Flash-Next's shared-projection, multi-stream MTP drafter."""

import copy
import functools
import logging

import torch
from aiter.dist.parallel_state import get_tensor_model_parallel_world_size
from aiter.jit.utils.chip_info import get_gfx_runtime
from torch import nn

from atom.config import Config
from atom.model_loader.weight_utils import safetensors_weight_map
from atom.model_ops.embed_head import ParallelLMHead, VocabParallelEmbedding
from atom.model_ops.linear import ReplicatedLinear
from atom.model_ops.qwen4_exp.hyperconnection import (
    Qwen4ExpGroupedRMSNorm,
    Qwen4ExpHyperConnection,
)
from atom.models.qwen4_exp import (
    Qwen4ExpDecoderLayer,
    Qwen4ExpForConditionalGeneration,
    _Qwen4ExpQuantizationConfig,
    _SequenceParallel,
    moe_pad_align,
)
from atom.quant_spec import LayerQuantConfig
from atom.utils import envs
from atom.utils.forward_context import get_forward_context


def _mtp_weights_quantized(model: str) -> bool:
    """Whether any MTP weight in the checkpoint carries a quantization scale.

    Quark exports list excluded modules one by one and can miss some: the
    Qwen3.8-Flash-Next Quark MXFP4 checkpoint stores the whole MTP head in BF16
    but leaves ``mtp.fc_embedding`` and ``mtp.layers.0.mlp.experts`` off its
    exclude list. The names are the shard index's, else the shard headers'
    (`safetensors_weight_map`); when neither is readable the configured policy
    is kept.
    """
    try:
        names = safetensors_weight_map(model)
    # No checkpoint or an unreadable file (`OSError`); a corrupt index or shard
    # header (`ValueError`); an index without ``weight_map`` or not an object.
    except (OSError, ValueError, KeyError, TypeError):
        return True
    mtp = [n for n in names if n.startswith("mtp.")]
    return not mtp or any("_scale" in n.rsplit(".", 1)[-1] for n in mtp)


logger = logging.getLogger("atom")


def _moe_needs_quantized_weights() -> bool:
    """Whether this GPU has no unquantized (BF16) fused MoE kernel.

    aiter's gfx1250 MoE kernels are MXFP4 only (grouped a4w4/a8w4 and mega
    MoE). A BF16 expert falls back to the CK 2-stage kernel, which does not
    build for gfx1250, so a BF16 MTP head is quantized online to MXFP4 there.
    """
    return get_gfx_runtime() == "gfx1250"


def _mtp_experts_mxfp4(online_quant: bool) -> bool:
    """``ATOM_QWEN38_MTP_EXPERTS_MXFP4=1`` on gfx950, whose MXFP4 MoE kernels the
    online-quantized experts run on, with ``--online_quant_config`` given (the
    MoE layer quantizes at load only then). Otherwise the experts stay BF16,
    with a warning when the switch is set."""
    if not envs.ATOM_QWEN38_MTP_EXPERTS_MXFP4:
        return False
    gfx = get_gfx_runtime()
    if gfx != "gfx950":
        logger.warning(
            "ATOM_QWEN38_MTP_EXPERTS_MXFP4 ignored on %s: MTP experts stay BF16", gfx
        )
        return False
    if not online_quant:
        logger.warning(
            "ATOM_QWEN38_MTP_EXPERTS_MXFP4 ignored without --online_quant_config: "
            "MTP experts stay BF16"
        )
        return False
    return True


def _check_mxfp4_expert_shard(experts) -> None:
    """Refuse MXFP4 drafter experts whose tensor-parallel shard splits a block.

    MXFP4 scales 32-column blocks of the down projection's input dim. A shard
    that is not a multiple of 32 columns (640 / 8 = 80 at TP8) cuts a block
    between ranks, and the gathered online quantization hands each rank an even
    slice of the scale columns, which does not line up with its weight columns.
    Expert parallelism and TP1 keep whole experts on a rank."""
    if experts is None or experts.use_ep or experts.tp_size == 1:
        return
    shard = experts.intermediate_size_per_partition
    if shard % 32:
        raise ValueError(
            "ATOM_QWEN38_MTP_EXPERTS_MXFP4=1 needs the drafter's expert shard "
            f"to be a multiple of 32 columns; it is {shard} at TP{experts.tp_size}. "
            "Unset ATOM_QWEN38_MTP_EXPERTS_MXFP4, or use expert parallelism."
        )


@functools.cache
def _mxfp4_online_spec() -> LayerQuantConfig:
    from atom.quant_spec import get_quant_parser

    return (
        get_quant_parser("online_quant")
        .parse({"global_quant_config": "mxfp4"})
        .global_spec
    )


class _UnquantizedMTPQuantizationConfig(_Qwen4ExpQuantizationConfig):
    """Resolves every MTP layer as excluded from quantization.

    With ``ATOM_QWEN38_MTP_EXPERTS_MXFP4=1`` the drafter's routed experts are
    the exception: they quantize online to MXFP4 at load and run the target's
    MXFP4 MoE kernels. The draft only proposes tokens, so the output is
    unchanged; the acceptance rate is what it can move."""

    def __init__(self, config, experts_mxfp4=False):
        super().__init__(config)
        self.experts_mxfp4 = experts_mxfp4

    def get_layer_quant_config(
        self, layer_name, use_online_quant=False, *, check_children=False
    ):
        if (
            use_online_quant
            and self.experts_mxfp4
            and layer_name.startswith("mtp.")
            and layer_name.endswith(".mlp.experts")
        ):
            return _mxfp4_online_spec()
        if layer_name.startswith("mtp."):
            return LayerQuantConfig(quant_dtype=self.torch_dtype)
        return super().get_layer_quant_config(
            layer_name, use_online_quant, check_children=check_children
        )


def _mtp_quant_config(quant_config, quantized_mtp: bool):
    """The drafter's quantization policy view. A quantized MTP head (the
    checkpoint's scales, an unreadable index, or gfx1250) follows the
    checkpoint's policy, and ``ATOM_QWEN38_MTP_EXPERTS_MXFP4`` is ignored with a
    warning; otherwise every MTP layer stays BF16, the routed experts MXFP4 when
    ``_mtp_experts_mxfp4`` allows."""
    if quantized_mtp:
        if envs.ATOM_QWEN38_MTP_EXPERTS_MXFP4:
            logger.warning(
                "ATOM_QWEN38_MTP_EXPERTS_MXFP4 ignored: the MTP head follows the "
                "checkpoint's quantization (MTP scales present, index unreadable, "
                "or gfx1250)"
            )
        return _Qwen4ExpQuantizationConfig(quant_config)
    return _UnquantizedMTPQuantizationConfig(
        quant_config,
        _mtp_experts_mxfp4(getattr(quant_config, "online_quant", False)),
    )


class Qwen4ExpMultiTokenPredictor(nn.Module):
    def __init__(self, atom_config: Config):
        super().__init__()
        config = copy.deepcopy(atom_config.hf_config)
        mtp = getattr(config, "mtp", {}) or {}
        layer_types = mtp.get("layer_types", ["full_attention"])
        if getattr(config, "mtp_num_hidden_layers", 1) != 1 or len(layer_types) != 1:
            raise ValueError("Qwen3.8-Flash-Next MTP requires one reusable draft layer")
        if layer_types[0] not in ("full_attention", "qwen_sparse_attention"):
            raise ValueError("Qwen3.8-Flash-Next MTP requires a QSA draft layer")
        if getattr(config, "mtp_use_dedicated_embeddings", False):
            raise ValueError("Dedicated Qwen MTP embeddings are not supported")
        if mtp.get("mtp_use_hidden_state_from_layer") is not None:
            raise ValueError("Qwen MTP currently consumes the final target HC state")
        config.ple_layer_ids = []
        if "rope_theta" in mtp:
            config.rope_parameters = {
                **config.rope_parameters,
                "rope_theta": mtp["rope_theta"],
            }
        draft_config = copy.copy(atom_config)
        draft_config.hf_config = config
        self.config = config
        self.mtp_start_layer_idx = config.num_hidden_layers
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        quantized_mtp = _moe_needs_quantized_weights() or _mtp_weights_quantized(
            atom_config.model
        )
        quant_config = _mtp_quant_config(atom_config.quant_config, quantized_mtp)
        # Whether the routed experts load MXFP4 (the mono fallback draft's guard).
        self.experts_mxfp4 = getattr(quant_config, "experts_mxfp4", False)
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size
        )
        for name in ("fc_embedding", "fc_hidden"):
            setattr(
                self,
                name,
                ReplicatedLinear(
                    config.hidden_size,
                    config.hidden_size,
                    bias=False,
                    quant_config=quant_config,
                    prefix=f"mtp.{name}",
                ),
            )
        self.pre_fc_norm_embedding = Qwen4ExpGroupedRMSNorm(
            config.hidden_size, config.hidden_size, config.rms_norm_eps
        )
        # Unlike the per-branch HC norms, this norm spans the whole HC bundle.
        hc_dim = config.hidden_size * config.hc_count
        self.pre_fc_norm_hidden = Qwen4ExpGroupedRMSNorm(
            hc_dim, hc_dim, config.rms_norm_eps
        )
        self.layers = nn.ModuleList(
            [
                Qwen4ExpDecoderLayer(
                    draft_config,
                    layer_types[0],
                    prefix="mtp.layers.0",
                    layer_num=self.mtp_start_layer_idx,
                    drafter=True,
                    quant_config=quant_config,
                    fuse_shared_expert=(
                        isinstance(quant_config, _UnquantizedMTPQuantizationConfig)
                        and moe_pad_align(
                            config.moe_intermediate_size,
                            get_tensor_model_parallel_world_size(),
                            quant_config.get_layer_quant_config(
                                "mtp.layers.0.mlp.experts", check_children=True
                            ),
                            config=config,
                            fuse_shared_expert=True,
                        )
                        == 64
                    ),
                )
            ]
        )
        if self.experts_mxfp4:
            mlp = getattr(self.layers[0], "mlp", None)
            _check_mxfp4_expert_shard(getattr(mlp, "experts", None))
        self.hyper_connection_mixer = Qwen4ExpHyperConnection(
            config.hidden_size,
            config.hc_count,
            config.hc_lowrank,
            has_block_inject=False,
            eps=config.rms_norm_eps,
            prefix="mtp.hyper_connection_mixer",
            drafter=True,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        selected_rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Large (prefill) extends shard the per-token norms, fc projections
        and hyper-connections across TP ranks like the target model does.
        `selected_rows`: see `Qwen4ExpDecoderLayer._forward_unfused`; the
        streams returned are the selected rows'."""
        n = hidden_states.shape[0]
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        hidden_states = hidden_states.reshape(n, -1)
        sp = None if selected_rows is not None else _SequenceParallel.maybe(n)
        if sp is not None:
            inputs_embeds = sp.shard(inputs_embeds)
            hidden_states = sp.shard(hidden_states)
        rows = hidden_states.shape[0]
        embedding = self.fc_embedding(self.pre_fc_norm_embedding(inputs_embeds))
        hidden = self.pre_fc_norm_hidden(hidden_states)
        hidden = self.fc_hidden(hidden.reshape(-1, self.hidden_size))
        hidden = hidden.view(rows, self.hc_count, self.hidden_size)
        hidden = (hidden + embedding[:, None, :]).flatten(1)
        if sp is None:
            hidden = self.layers[0](
                positions, hidden, None, selected_rows=selected_rows
            )
        else:
            hidden = sp.gather(self.layers[0](positions, hidden, None, sp=sp))
        out_rows = n if selected_rows is None else selected_rows.numel()
        return hidden.view(out_rows, self.hc_count, self.hidden_size)


class Qwen4ExpMTP(nn.Module):
    weights_mapping = Qwen4ExpForConditionalGeneration.weights_mapping
    packed_modules_mapping = Qwen4ExpForConditionalGeneration.packed_modules_mapping
    get_expert_mapping = Qwen4ExpForConditionalGeneration.get_expert_mapping
    draft_graph_supports_mrope = True
    reuse_draft_graph_step_buffers = True
    # `forward_with_head`, `compute_draft_ids_from_head`, `forward_draft_kv`
    draft_returns_head_input = True

    @staticmethod
    def draft_graph_hidden_state_shape(draft_hf) -> tuple[int, ...]:
        """The draft carries the whole hyper-connection bundle between steps."""
        return (draft_hf.hc_count, draft_hf.hidden_size)

    def __init__(self, atom_config: Config):
        super().__init__()
        self.config = atom_config.hf_config
        self.model = Qwen4ExpMultiTokenPredictor(atom_config)
        self.fused_shared_experts = int(self.model.layers[0].mlp.fuse_shared)
        self.disable_fused_shared_loading = not self.fused_shared_experts
        self.lm_head = ParallelLMHead(
            self.config.vocab_size, self.config.hidden_size, prefix="lm_head"
        )
        # Whether a prefill's first draft step (and the draft-KV pass), given
        # `selected_rows`, runs the attention onward on those rows only (see
        # `forward_with_head`, `forward_draft_kv`). TP1 only: that path runs
        # unsharded, so under TP it would give up the sequence parallelism of
        # the fc projections and hyper-connections.
        self.draft_prefill_attends_selected_rows_only = (
            envs.ATOM_QWEN4_EXP_MTP_PREFILL_LAST_ROWS
            and get_tensor_model_parallel_world_size() == 1
        )

    def remap_mtp_weight_name(self, name: str) -> str | None:
        if not name.startswith("mtp."):
            return None
        name = "model." + name[len("mtp.") :]
        if self.fused_shared_experts:
            # The constructed draft owns this decision. After mtp -> model,
            # the generic rewriter would consult the target's quant policy,
            # which can keep its shared expert separate from FP8 routed ones.
            name = name.replace(
                ".mlp.shared_expert.",
                f".mlp.experts.{self.config.num_experts}.",
                1,
            )
        return name

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, hidden_states, inputs_embeds)

    def _attends_selected_rows_only(self) -> bool:
        """Whether this forward runs the layer from the attention on over
        `selected_rows` only: a prefill, with the construction-time claim."""
        return (
            self.draft_prefill_attends_selected_rows_only
            and get_forward_context().context.is_prefill
        )

    def forward_with_head(
        self, input_ids, positions, hidden_states, selected_rows=None, *, out=None
    ):
        """(state, head input) of a draft step (`EagleProposer`'s
        `draft_returns_head_input`); with `selected_rows` (step 0) only those
        rows'. On a prefill with `draft_prefill_attends_selected_rows_only`
        every row writes its K/V and index keys and the rest of the layer runs
        on the selected rows only; otherwise the step runs every row and the
        selected rows are picked from its output. With `out`, the state is
        written into it on every path and the state returned is `out`."""
        if self._attends_selected_rows_only():
            # Without `selected_rows` the layer runs every row, as below.
            state = self.model(
                input_ids, positions, hidden_states, selected_rows=selected_rows
            )
            if out is not None:
                state = out.copy_(state)
        else:
            state = self.model(input_ids, positions, hidden_states)
            if selected_rows is not None:
                state = torch.index_select(state, 0, selected_rows, out=out)
            elif out is not None:
                state = out.copy_(state)
        return state, self._head_input(state)

    def forward_draft_kv(
        self, input_ids, positions, hidden_states, selected_rows
    ) -> None:
        """The draft-KV pass (`EagleProposer.compute_draft_kv`): writes every
        row's draft K/V and index keys and returns nothing, so no row is
        picked and no head input is built. On a prefill with
        `draft_prefill_attends_selected_rows_only` the rest of the layer runs
        on `selected_rows` only; otherwise on every row."""
        if self._attends_selected_rows_only():
            self.model(input_ids, positions, hidden_states, selected_rows=selected_rows)
        else:
            self.model(input_ids, positions, hidden_states)

    def compute_draft_ids_from_head(self, head_input, *, out):
        """The draft ids of `forward_with_head`'s head input."""
        return self.lm_head.compute_argmax_token(head_input, out=out)

    def _head_input(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.model.hyper_connection_mixer.mix(hidden_states.flatten(1))[0]

    def compute_logits(
        self, hidden_states: torch.Tensor, spec_step_idx: int = 0
    ) -> torch.Tensor:
        return self.lm_head(self._head_input(hidden_states))

    def compute_draft_ids(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
        *,
        out: torch.Tensor,
    ) -> torch.Tensor:
        return self.lm_head.compute_argmax_token(
            self._head_input(hidden_states), out=out
        )
