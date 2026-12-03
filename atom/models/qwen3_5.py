import itertools
import logging
from typing import ClassVar

import numpy as np
import torch
from aiter.dist.parallel_state import (
    get_pp_group,
    get_tensor_model_parallel_world_size,
)
from torch import nn

from atom.config import Config, QuantizationConfig
from atom.model_config.qwen3_5 import (
    Qwen3_5Config,  # noqa: F401
    Qwen3_5TextConfig,
)
from atom.model_config.qwen3_5_moe import (
    Qwen3_5MoeConfig,  # noqa: F401
    Qwen3_5MoeTextConfig,
)
from atom.model_ops.embed_head import ParallelLMHead, VocabParallelEmbedding
from atom.model_ops.layernorm import GemmaRMSNorm as Qwen3_5RMSNorm
from atom.model_ops.layernorm import fused_ar_gemma_per_group_supported
from atom.model_ops.linear import (
    MergedColumnParallelLinear,
)
from atom.model_ops.moe import FusedMoE
from atom.model_ops.utils import atom_parameter
from atom.models.qwen3_next import (
    ENABLE_ALLREDUCE_RMSNORM_FUSION,
    Qwen3NextAttention,
    Qwen3NextDecoderLayer,
    Qwen3NextGatedDeltaNet,
    Qwen3NextMLP,
    Qwen3NextModel,
    Qwen3NextSparseMoeBlock,
)
from atom.models.qwen38.dflash2_taps import qwen38_target_post_layer_hidden
from atom.models.utils import (
    IntermediateTensors,
    PPMissingLayer,
    extract_layer_index,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)
from atom.plugin.prepare import is_plugin_mode
from atom.utils.decorators import support_torch_compile
from atom.utils.region_graph import token_graph

logger = logging.getLogger("atom")

# ---------------------------------------------------------------------------
# GDN in_proj merge decision
# ---------------------------------------------------------------------------

from atom.quant_spec import QuantType
from atom.utils import envs

_QWEN3_5_PACKED_MODULES_MAPPING = {
    "q_proj": ("qkv_proj", "q"),
    "k_proj": ("qkv_proj", "k"),
    "v_proj": ("qkv_proj", "v"),
    "gate_proj": ("gate_up_proj", 0),
    "up_proj": ("gate_up_proj", 1),
    "gate_up_proj": ["gate_proj", "up_proj"],
    "in_proj_qkv": ("in_proj_qkvz", (0, 1, 2)),
    "in_proj_z": ("in_proj_qkvz", 3),
    "in_proj_b": ("in_proj_ba", 0),
    "in_proj_a": ("in_proj_ba", 1),
    ".gate.": (".gate.", 0),
    "shared_expert_gate": ("gate", 1),
}

_MERGED_IN_PROJ_MAPPING = {
    "in_proj_qkv": ("in_proj_qkvzba", (0, 1, 2)),
    "in_proj_z": ("in_proj_qkvzba", 3),
    "in_proj_b": ("in_proj_qkvzba", 4),
    "in_proj_a": ("in_proj_qkvzba", 5),
}


def _linear_attention_prefixes(atom_config, layers_prefix: str) -> list[str]:
    """`<layers_prefix>.<i>.linear_attn` for every GDN layer."""
    hf_config = atom_config.hf_config
    config = getattr(hf_config, "text_config", None) or hf_config
    layer_types = getattr(config, "layer_types", None) or []
    return [
        f"{layers_prefix}.{i}.linear_attn"
        for i, layer_type in enumerate(layer_types)
        if layer_type == "linear_attention"
    ]


def gdn_in_proj_is_merged(atom_config, layers_prefix: str = "model.layers") -> bool:
    """True when the GDN input projection is one ``in_proj_qkvzba`` layer.

    BF16 checkpoints merge unconditionally, as they always have. A quantized
    checkpoint merges only when, in every GDN layer, ``in_proj_qkvz``,
    ``in_proj_ba`` and the merged ``in_proj_qkvzba`` name all carry the same
    per-token spec: per-token activation scales are one value per row and
    per-channel weight scales one per column, so concatenating along the output
    dimension just concatenates the scales. A block-scale checkpoint must not
    merge -- ``in_proj_ba`` contributes 32 columns per rank, which is not a whole
    number of 128-column scale blocks.

    ``layers_prefix`` is the decoder stack's module prefix as the layers are
    built (``model.layers``, or ``language_model.model.layers`` under a multimodal
    wrapper): exact-name quantization excludes only match the full name.
    """
    quant_config = atom_config.quant_config
    if quant_config is None:
        return False
    if quant_config.global_quant_config.quant_dtype == torch.bfloat16:
        return True
    if not envs.ATOM_QWEN35_GDN_MERGE_QKVZBA:
        return False
    prefixes = _linear_attention_prefixes(atom_config, layers_prefix)
    if not prefixes:
        return False
    for prefix in prefixes:
        qkvz = quant_config.get_layer_quant_config(f"{prefix}.in_proj_qkvz")
        ba = quant_config.get_layer_quant_config(f"{prefix}.in_proj_ba")
        merged = quant_config.get_layer_quant_config(f"{prefix}.in_proj_qkvzba")
        if not (qkvz == ba == merged):
            return False
        if qkvz.quant_type != QuantType.per_Token or qkvz.weight_block_size:
            return False
    return True


def _apply_merged_in_proj_mapping(
    mapping: dict, atom_config, layers_prefix: str = "model.layers"
) -> dict:
    if not gdn_in_proj_is_merged(atom_config, layers_prefix):
        return mapping
    mapping.pop("in_proj_qkvz", None)
    mapping.pop("in_proj_ba", None)
    mapping["in_proj_qkvzba"] = ("in_proj_qkvzba", None)
    mapping.update(_MERGED_IN_PROJ_MAPPING)
    return mapping


def allreduce_norm_fusion_enabled() -> bool:
    """Whether row-parallel outputs skip their all-reduce and the following
    Gemma RMSNorm folds it in. Off under PP (stage-boundary activations must
    be reduced), in plugin mode (not validated there), and on an aiter whose
    per-group fused kernel cannot do the Gemma norm."""
    enabled = (
        ENABLE_ALLREDUCE_RMSNORM_FUSION
        and get_tensor_model_parallel_world_size() > 1
        and get_pp_group().world_size == 1
        and not is_plugin_mode()
    )
    if enabled and not fused_ar_gemma_per_group_supported():
        logger.warning(
            "Qwen3.5 all-reduce + RMSNorm fusion is off: this aiter's fused "
            "AR + RMSNorm + per-group quant does not take gemma_norm"
        )
        return False
    return enabled


def get_qwen3_5_text_config(atom_config: Config):
    hf_config = atom_config.hf_config
    return hf_config.text_config if hasattr(hf_config, "text_config") else hf_config


def build_qwen3_5_mrope_input_positions(
    input_tokens: list[int],
    image_grid_thw,
    video_grid_thw,
    image_token_id: int,
    video_token_id: int,
    vision_start_token_id: int,
    vision_end_token_id: int,
    spatial_merge_size: int,
) -> tuple[np.ndarray, int]:
    """Build request-level Qwen3.5-VL MRoPE positions for prompt tokens."""
    from aiter.rotary_embedding import MRotaryEmbedding

    positions, delta = MRotaryEmbedding.get_input_positions(
        input_tokens,
        image_grid_thw,
        video_grid_thw if video_grid_thw is not None else [],
        image_token_id,
        video_token_id,
        vision_start_token_id,
        vision_end_token_id,
        spatial_merge_size,
    )
    return np.asarray(positions, dtype=np.int64), int(delta)


def _get_qwen3_5_mrope_input_positions(
    atom_config: Config,
    input_tokens: list[int],
    multimodal_data: dict,
) -> tuple[np.ndarray | None, int]:
    """Return Qwen3.5 request-level MRoPE positions when applicable."""

    multimodal_config = atom_config.multimodal_config
    if multimodal_config is None:
        return None, 0

    model_type = getattr(multimodal_config, "model_type", None)
    if model_type not in {"qwen3_5", "qwen3_5_moe"}:
        return None, 0

    vision_config = getattr(multimodal_config, "vision_config", None)
    if vision_config is None or "image_grid_thw" not in multimodal_data:
        return None, 0

    return build_qwen3_5_mrope_input_positions(
        input_tokens,
        multimodal_data.get("image_grid_thw"),
        multimodal_data.get("video_grid_thw"),
        image_token_id=getattr(multimodal_config, "image_token_id", 248056),
        video_token_id=getattr(multimodal_config, "video_token_id", 248057),
        vision_start_token_id=getattr(
            multimodal_config, "vision_start_token_id", 248053
        ),
        vision_end_token_id=getattr(multimodal_config, "vision_end_token_id", 248054),
        spatial_merge_size=getattr(vision_config, "spatial_merge_size", 2),
    )


# Qwen3.5 MoE models have some checkpoints where expert weights are fused together in BF16 format, so we need special handling to load those weights into our per-expert parameters.
def detect_fused_expert_format(weight_name: str) -> bool:
    """Detect if weight is from fused expert checkpoint (BF16 format)."""
    # Qwen3.5 BF16 has: experts.gate_up_proj, experts.down_proj
    # Qwen3.5 FP8 has: experts.0.gate_proj, experts.0.up_proj, experts.0.down_proj
    return "experts.gate_up_proj" in weight_name or (
        "experts.down_proj" in weight_name
        and ".experts." in weight_name
        and weight_name.count(".experts.") == 1
    )


def get_fused_expert_mapping() -> list[tuple[str, str, str]]:
    """Return mapping for fused expert weights (BF16 format)."""
    # (param_name, weight_name, shard_id)
    return [
        ("experts.w13_weight", "experts.gate_up_proj", "w1"),  # Will be chunked
        ("experts.w2_weight", "experts.down_proj", "w2"),
    ]


def load_fused_expert_weights(
    original_name: str,
    name: str,
    params_dict: dict,
    loaded_weight: torch.Tensor,
    shard_id: str,
    num_experts: int,
) -> bool:
    """Load fused expert weights (BF16 format) into per-expert parameters.

    Args:
        original_name: Original weight name from checkpoint (e.g., "experts.gate_up_proj")
        name: Mapped parameter name (e.g., "experts.w13_weight")
        params_dict: Model parameters dict
        loaded_weight: The weight tensor to load
        shard_id: Shard identifier ("w1", "w2", "w3")
        num_experts: Number of experts

    Returns:
        True if weights were loaded successfully
    """
    param = params_dict[name]
    weight_loader = param.weight_loader
    loaded_local_expert = False

    # Special handling for gate_up_proj: chunk into gate and up
    if "gate_up_proj" in original_name:
        gate_weight, up_weight = loaded_weight.chunk(2, dim=-2)
        # Load gate part (w1)
        for expert_id in range(num_experts):
            try:
                success = weight_loader(
                    param,
                    gate_weight[expert_id],
                    name,
                    "w1",
                    expert_id,
                    return_success=True,
                )
                if success:
                    loaded_local_expert = True
            except TypeError:
                weight_loader(param, gate_weight[expert_id], name, "w1", expert_id)
                loaded_local_expert = True
        # Load up part (w3)
        for expert_id in range(num_experts):
            try:
                success = weight_loader(
                    param,
                    up_weight[expert_id],
                    name,
                    "w3",
                    expert_id,
                    return_success=True,
                )
                if success:
                    loaded_local_expert = True
            except TypeError:
                weight_loader(param, up_weight[expert_id], name, "w3", expert_id)
                loaded_local_expert = True
    else:
        # down_proj or other weights - no chunking
        for expert_id in range(num_experts):
            try:
                success = weight_loader(
                    param,
                    loaded_weight[expert_id],
                    name,
                    shard_id,
                    expert_id,
                    return_success=True,
                )
                if success:
                    loaded_local_expert = True
            except TypeError:
                weight_loader(
                    param, loaded_weight[expert_id], name, shard_id, expert_id
                )
                loaded_local_expert = True

    return loaded_local_expert


class Qwen3_5GatedDeltaNet(Qwen3NextGatedDeltaNet):
    def create_qkvz_proj(
        self,
        hidden_size: int,
        key_dim: int,
        value_dim: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> MergedColumnParallelLinear:

        return MergedColumnParallelLinear(
            input_size=hidden_size,
            output_sizes=[key_dim, key_dim, value_dim, value_dim],
            bias=False,
            quant_config=quant_config,
            prefix=prefix,
        )

    def create_ba_proj(
        self,
        hidden_size: int,
        num_v_heads: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> MergedColumnParallelLinear:
        # Qwen3.5 has separate in_proj_b and in_proj_a weights in the
        # checkpoint, which are loaded into the fused in_proj_ba parameter
        # via stacked_params_mapping with shard_id 0 and 1 respectively.
        return MergedColumnParallelLinear(
            input_size=hidden_size,
            output_sizes=[num_v_heads] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=prefix,
        )

    def create_qkvzba_proj(self, quant_config, prefix):
        # One GEMM over [q|k|v|z|b|a] instead of in_proj_qkvz + in_proj_ba. The
        # b/a half is 32 columns per rank at TP4, which the a8w8 preshuffle path
        # pads to a full 128-column tile anyway, so on its own it costs about as
        # much as the 5120-column qkvz GEMM beside it (7.92 vs 10.16 us per layer
        # in the 2026-10-20 FP4 TP4 bs1 trace) while adding nothing. Merging also
        # drops the second activation quant of the same normed hidden state
        # (4.12 us). The merged N is 5152, padded to 5248, against qkvz's 5120.
        # `gdn_in_proj_is_merged` decides, so the checkpoint mapping agrees.
        # prefix is `<stack>.layers.<i>.linear_attn`.
        if gdn_in_proj_is_merged(self.atom_config, prefix.rsplit(".", 2)[0]):
            self.in_proj_qkvzba = MergedColumnParallelLinear(
                input_size=self.hidden_size,
                output_sizes=[
                    self.key_dim,
                    self.key_dim,
                    self.value_dim,
                    self.value_dim,
                    self.num_v_heads,
                    self.num_v_heads,
                ],
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.in_proj_qkvzba",
            )
        else:
            self.in_proj_qkvz = self.create_qkvz_proj(
                hidden_size=self.hidden_size,
                key_dim=self.key_dim,
                value_dim=self.value_dim,
                quant_config=quant_config,
                prefix=f"{prefix}.in_proj_qkvz",
            )

            self.in_proj_ba = self.create_ba_proj(
                hidden_size=self.hidden_size,
                num_v_heads=self.num_v_heads,
                quant_config=quant_config,
                prefix=f"{prefix}.in_proj_ba",
            )

    def fix_query_key_value_ordering(
        self,
        mixed_qkvz: torch.Tensor,
        mixed_ba: torch.Tensor,
    ):
        raise NotImplementedError(
            "Qwen3.5 Series dont need to fix query key value ordering"
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        x_fp8=None,
        x_scale=None,
    ):
        """
        Forward pass with three parts:
        1. Input projection
        2. Core attention (custom op)
        """
        num_tokens = hidden_states.size(0)

        # ============================================================
        # Part 1: Input Projection
        # ============================================================
        v_heads_tp = self.num_v_heads // self.tp_size
        qkv_size = self.conv_dim // self.tp_size
        z_size = v_heads_tp * self.head_v_dim
        b_size = v_heads_tp
        a_size = v_heads_tp

        if hasattr(self, "in_proj_qkvzba"):
            # Take the pre-quantized activation when the input norm produced one,
            # exactly as the unmerged in_proj_qkvz branch does; otherwise the
            # merged layer would quantize the normed hidden state a second time
            # and undo what folding the quant into the norm bought.
            if x_fp8 is not None:
                qkvzba = self.in_proj_qkvzba(x_fp8, x_scale=x_scale)
            else:
                qkvzba = self.in_proj_qkvzba(hidden_states)
            # Qwen3.5 layout is already contiguous [q|k|v|z|b|a]
            mixed_qkv, z_flat, b, a = torch.split(
                qkvzba, [qkv_size, z_size, b_size, a_size], dim=-1
            )
        else:
            if x_fp8 is not None:
                mixed_qkvz = self.in_proj_qkvz(x_fp8, x_scale=x_scale)
            else:
                mixed_qkvz = self.in_proj_qkvz(hidden_states)
            projected_ba = self.in_proj_ba(hidden_states)
            # Qwen3.5 layout is already contiguous [q|k|v|z] and [b|a]
            mixed_qkv, z_flat = torch.split(mixed_qkvz, [qkv_size, z_size], dim=-1)
            b, a = torch.split(projected_ba, [b_size, a_size], dim=-1)

        z = z_flat.view(num_tokens, v_heads_tp, self.head_v_dim)
        core_attn_out = torch.empty_like(z)

        # ============================================================
        # Part 2: Core Attention (Custom Op)
        # ============================================================
        core_attn_out = self.attn(mixed_qkv, b, a, core_attn_out)

        # ============================================================
        # Part 3: Output Projection
        # ============================================================
        core_attn_out, maybe_scale = self.norm(core_attn_out, z)
        output = self.out_proj(core_attn_out, x_scale=maybe_scale)
        return output


class Qwen3_5DecoderLayer(Qwen3NextDecoderLayer):
    def __init__(
        self,
        atom_config,
        layer_type: str,
        prefix: str = "",
        layer_num: int = 0,
        fuse_allreduce_norm: bool = False,
    ) -> None:
        super(Qwen3NextDecoderLayer, self).__init__()

        config = get_qwen3_5_text_config(atom_config)
        quant_config = atom_config.quant_config
        speculative_config = atom_config.speculative_config

        self.layer_type = layer_type
        self.layer_idx = layer_num
        # When set, o_proj / out_proj / MoE return TP-partial sums and the next
        # norm (this layer's post_attention_layernorm, the next layer's
        # input_layernorm, or the model's final norm) does AR + RMSNorm.
        self.fuse_allreduce_norm = fuse_allreduce_norm
        reduce_results = not fuse_allreduce_norm

        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen3_5GatedDeltaNet(
                atom_config,
                quant_config=quant_config,
                speculative_config=speculative_config,
                prefix=f"{prefix}.linear_attn",
                reduce_results=reduce_results,
            )
        elif self.layer_type == "full_attention":
            self.self_attn = Qwen3NextAttention(
                atom_config,
                quant_config=quant_config,
                prefix=f"{prefix}.self_attn",
                reduce_results=reduce_results,
            )
        else:
            raise ValueError(f"Invalid layer_type {self.layer_type}")

        # NOTE: Determine the MLP type based on the model type
        # Qwen3.5 use all layers for MLP / Qwen3.5-MoE use sparse MoE blocks
        if config.model_type == "qwen3_5_moe_text":
            self.mlp = Qwen3NextSparseMoeBlock(
                config,
                atom_config.quant_config,
                prefix=f"{prefix}.mlp",
                reduce_results=reduce_results,
            )
        elif config.model_type == "qwen3_5_text":
            self.mlp = Qwen3NextMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                reduce_results=reduce_results,
                prefix=f"{prefix}.mlp",
            )
        else:
            raise ValueError(f"Invalid model_type {config.model_type}")

        # Fold the FP8 per-group activation quant of the first projection into
        # the input norm (as Qwen3NextDecoderLayer does). A GDN layer whose
        # input projection is not merged feeds the same normed activation to
        # in_proj_qkvz and in_proj_ba, so the norm writes BF16 and each
        # projection quantizes it; see `gdn_in_proj_is_merged`.
        gdn_merged = gdn_in_proj_is_merged(atom_config, prefix.rsplit(".", 1)[0])
        if self.layer_type == "full_attention":
            input_norm_proj = f"{prefix}.self_attn.qkv_proj"
        elif gdn_merged:
            input_norm_proj = f"{prefix}.linear_attn.in_proj_qkvzba"
        else:
            input_norm_proj = f"{prefix}.linear_attn.in_proj_qkvz"
        input_norm_quant = (
            quant_config.get_layer_quant_config(input_norm_proj)
            if quant_config is not None
            else None
        )
        self.input_layernorm = Qwen3_5RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            quant_config=input_norm_quant,
            # A merged in_proj_qkvzba consumes the quantized activation
            # directly, so the norm no longer has to emit the BF16 copy that
            # the separate in_proj_ba needed.
            write_bf16=self.layer_type == "linear_attention" and not gdn_merged,
            # Layer 0's input is the embedding, already complete on every rank.
            fused_allreduce=fuse_allreduce_norm and layer_num > 0,
        )
        self.post_attention_layernorm = Qwen3_5RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            fused_allreduce=fuse_allreduce_norm,
        )

        self.layer_scale = getattr(config, "layer_scale", False)
        if self.layer_scale:
            self.attn_layer_scale = atom_parameter(
                torch.zeros(
                    1,
                    1,
                    config.hidden_size,
                )
            )
            self.ffn_layer_scale = atom_parameter(
                torch.zeros(
                    1,
                    1,
                    config.hidden_size,
                )
            )


@token_graph
@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        # positions is of shape (3, seq_len) if mrope is enabled for qwen2-vl,
        # otherwise (seq_len, ).
        "positions": [0, -1],
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class Qwen3_5Model(Qwen3NextModel):
    def __init__(self, *, atom_config, prefix: str = ""):
        super(Qwen3NextModel, self).__init__()
        config: Qwen3_5TextConfig | Qwen3_5MoeTextConfig = get_qwen3_5_text_config(
            atom_config
        )

        self.config = config

        self.vocab_size = config.vocab_size

        self.embed_tokens = VocabParallelEmbedding(
            self.vocab_size,
            config.hidden_size,
        )

        fuse_allreduce_norm = allreduce_norm_fusion_enabled()

        def get_layer(prefix: str, layer_num: int):
            return Qwen3_5DecoderLayer(
                atom_config=atom_config,
                layer_type=config.layer_types[extract_layer_index(prefix)],
                prefix=prefix,
                layer_num=layer_num,
                fuse_allreduce_norm=fuse_allreduce_norm,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers, get_layer, prefix=f"{prefix}.layers"
        )
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )

        # The last layer's MoE output is still TP-partial when fused.
        self.norm = Qwen3_5RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            fused_allreduce=fuse_allreduce_norm,
        )
        self.aux_hidden_state_layers: tuple[int, ...] = ()

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        layers = tuple(int(layer) for layer in layers)
        num_layers = len(self.layers)
        if any(layer <= 0 or layer > num_layers for layer in layers):
            raise ValueError(
                f"Qwen3.5 auxiliary layers must be in [1, {num_layers}], got {layers}"
            )
        if any(left >= right for left, right in itertools.pairwise(layers)):
            raise ValueError(
                f"Qwen3.5 auxiliary layers must be strictly increasing, got {layers}"
            )
        self.aux_hidden_state_layers = layers

    def get_eagle3_aux_hidden_state_layers(self) -> tuple[int, ...]:
        if self.aux_hidden_state_layers:
            return self.aux_hidden_state_layers
        num_layers = len(self.layers)
        return (2, num_layers // 2, num_layers - 3)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        if get_pp_group().is_first_rank:
            hidden_states = (
                inputs_embeds
                if inputs_embeds is not None
                else self.embed_tokens(input_ids)
            )
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        aux_hidden_states: list[torch.Tensor] = []
        aux_layers = self.aux_hidden_state_layers
        for idx in range(self.start_layer, self.end_layer):
            layer = self.layers[idx]
            output = layer(positions, hidden_states, residual)
            hidden_states, residual = output
            if idx + 1 in aux_layers:
                aux_hidden_states.append(qwen38_target_post_layer_hidden(output, layer))

        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": residual}
            )
        hidden_states, _ = self.norm(hidden_states, residual)
        if aux_layers:
            if len(aux_hidden_states) != len(aux_layers):
                raise RuntimeError(
                    "Qwen3.8 DFlash2 captured "
                    f"{len(aux_hidden_states)} auxiliary states for "
                    f"{len(aux_layers)} configured layers"
                )
            return hidden_states, aux_hidden_states
        return hidden_states


class Qwen3_5ForCausalLMBase(nn.Module):
    packed_modules_mapping = _QWEN3_5_PACKED_MODULES_MAPPING

    def __init__(self, atom_config: Config, prefix: str = ""):
        config: Qwen3_5MoeTextConfig = get_qwen3_5_text_config(atom_config)
        self.atom_config = atom_config

        self.quant_config = atom_config.quant_config

        super().__init__()
        self.packed_modules_mapping = _apply_merged_in_proj_mapping(
            dict(self.packed_modules_mapping),
            atom_config,
            f"{maybe_prefix(prefix, 'model')}.layers",
        )
        self.config = config
        self.model = Qwen3_5Model(
            atom_config=atom_config,
            prefix=maybe_prefix(prefix, "model"),
        )

        if config.tie_word_embeddings:
            self.lm_head = self.model.embed_tokens
        else:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                prefix=maybe_prefix(prefix, "lm_head"),
            )

        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.model.set_aux_hidden_state_layers(layers)

    def get_eagle3_aux_hidden_state_layers(self) -> tuple[int, ...]:
        return self.model.get_eagle3_aux_hidden_state_layers()

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ):
        hidden_states = self.model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )

        return hidden_states

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        return self.lm_head(hidden_states)


class Qwen3_5ForCausalLM(Qwen3_5ForCausalLMBase):
    pass


class Qwen3_5MoeForCausalLM(Qwen3_5ForCausalLMBase):
    def __init__(self, atom_config: Config, prefix: str = ""):
        config: Qwen3_5MoeTextConfig = get_qwen3_5_text_config(atom_config)
        config.n_shared_experts = 1
        config.n_routed_experts = config.num_experts
        super().__init__(atom_config=atom_config, prefix=prefix)
        self.config = config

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

    def detect_fused_expert_format(self, weight_name: str) -> bool:
        """Detect if weight is from fused expert checkpoint (BF16 format)."""
        return detect_fused_expert_format(weight_name)

    def get_fused_expert_mapping(self) -> list[tuple[str, str, str]]:
        """Return mapping for fused expert weights (BF16 format)."""
        return get_fused_expert_mapping()

    def load_fused_expert_weights(
        self,
        original_name: str,
        name: str,
        params_dict: dict,
        loaded_weight: torch.Tensor,
        shard_id: str,
        num_experts: int,
    ) -> bool:
        return load_fused_expert_weights(
            original_name,
            name,
            params_dict,
            loaded_weight,
            shard_id,
            num_experts,
        )


_TEXT_ONLY_WEIGHTS_MAPPING = {
    "model.language_model.": "language_model.model.",
    "lm_head.": "language_model.lm_head.",
}

_TEXT_ONLY_QUANT_EXCLUDE_NAME_MAPPING = {
    "model.language_model.": "model.",
}

_TEXT_ONLY_SKIP_WEIGHT_PREFIXES = ["model.visual."]


class Qwen3_5ForConditionalGenerationTextOnly(nn.Module):
    packed_modules_mapping = _QWEN3_5_PACKED_MODULES_MAPPING
    weights_mapping = _TEXT_ONLY_WEIGHTS_MAPPING
    quant_exclude_name_mapping = _TEXT_ONLY_QUANT_EXCLUDE_NAME_MAPPING
    skip_weight_prefixes = _TEXT_ONLY_SKIP_WEIGHT_PREFIXES

    def __init__(self, atom_config: Config, prefix: str = ""):
        super().__init__()
        self.config = atom_config.hf_config
        self.packed_modules_mapping = _apply_merged_in_proj_mapping(
            dict(self.packed_modules_mapping), atom_config
        )
        self.visual = PPMissingLayer()
        self.language_model = Qwen3_5ForCausalLM(atom_config=atom_config, prefix="")
        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.language_model.model.get_input_embeddings(input_ids)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.language_model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **_: object,
    ):
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        return self.language_model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)


class Qwen3_5MoeForConditionalGenerationTextOnly(
    Qwen3_5ForConditionalGenerationTextOnly
):
    def __init__(self, atom_config: Config, prefix: str = ""):
        nn.Module.__init__(self)
        self.config = atom_config.hf_config
        self.packed_modules_mapping = _apply_merged_in_proj_mapping(
            dict(self.packed_modules_mapping), atom_config
        )
        self.visual = PPMissingLayer()
        self.language_model = Qwen3_5MoeForCausalLM(atom_config=atom_config, prefix="")
        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    def detect_fused_expert_format(self, weight_name: str) -> bool:
        """Detect if weight is from fused expert checkpoint (BF16 format)."""
        # Qwen3.5 BF16 has: experts.gate_up_proj, experts.down_proj
        # Qwen3.5 FP8 has: experts.0.gate_proj, experts.0.up_proj, experts.0.down_proj
        return detect_fused_expert_format(weight_name)

    def get_fused_expert_mapping(self) -> list[tuple[str, str, str]]:
        """Return mapping for fused expert weights (BF16 format)."""
        # (param_name, weight_name, shard_id)
        return get_fused_expert_mapping()

    def load_fused_expert_weights(
        self,
        original_name: str,
        name: str,
        params_dict: dict,
        loaded_weight: torch.Tensor,
        shard_id: str,
        num_experts: int,
    ) -> bool:
        """Load fused expert weights (BF16 format) into per-expert parameters.

        Args:
            original_name: Original weight name from checkpoint (e.g., "experts.gate_up_proj")
            name: Mapped parameter name (e.g., "experts.w13_weight")
            params_dict: Model parameters dict
            loaded_weight: The weight tensor to load
            shard_id: Shard identifier ("w1", "w2", "w3")
            num_experts: Number of experts

        Returns:
            True if weights were loaded successfully
        """
        return load_fused_expert_weights(
            original_name,
            name,
            params_dict,
            loaded_weight,
            shard_id,
            num_experts,
        )

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.language_model.get_expert_mapping()


class _Qwen3_5MultimodalBase(nn.Module):
    packed_modules_mapping = (
        Qwen3_5ForConditionalGenerationTextOnly.packed_modules_mapping.copy()
    )

    # Weight name mapping: checkpoint -> native ATOM module names.
    hf_to_atom_mapper: ClassVar[dict[str, str]] = {
        "model.visual.": "visual.",
        "lm_head.": "language_model.lm_head.",
        "model.language_model.": "language_model.model.",
    }

    # Remap quant exclude layer names from checkpoint format to native names.
    quant_exclude_name_mapping: ClassVar[dict[str, str]] = {
        "model.visual.": "visual.",
        "lm_head.": "language_model.lm_head.",
        "model.language_model.": "language_model.model.",
    }

    language_model_cls = Qwen3_5ForCausalLM

    @staticmethod
    def get_mrope_input_positions(
        atom_config: Config,
        input_tokens: list[int],
        multimodal_data: dict,
    ) -> tuple[np.ndarray | None, int]:
        return _get_qwen3_5_mrope_input_positions(
            atom_config, input_tokens, multimodal_data
        )

    def __init__(self, atom_config: Config, prefix: str = ""):
        super().__init__()
        from atom.models.qwen3_5_vl import Qwen3VisionTransformer

        self.config = atom_config.hf_config
        multimodal_config = atom_config.multimodal_config
        if multimodal_config is None:
            raise ValueError("Qwen3.5 multimodal models require multimodal_config")

        self._prepare_text_config(atom_config)
        self.visual = Qwen3VisionTransformer(
            multimodal_config.vision_config,
            norm_eps=getattr(multimodal_config, "rms_norm_eps", 1e-6),
        )
        self.language_model = self.language_model_cls(
            atom_config=atom_config,
            prefix=maybe_prefix("", "language_model"),
        )
        self.packed_modules_mapping = _apply_merged_in_proj_mapping(
            dict(self.packed_modules_mapping),
            atom_config,
            "language_model.model.layers",
        )
        self.image_token_id = getattr(multimodal_config, "image_token_id", 248056)
        self.video_token_id = getattr(multimodal_config, "video_token_id", 248057)
        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    def _prepare_text_config(self, atom_config: Config) -> None:
        pass

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.language_model.model.get_input_embeddings(input_ids)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.language_model.embed_input_ids(input_ids)

    def get_vision_embeddings(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor
    ) -> torch.Tensor:
        return self.visual(pixel_values, grid_thw)

    def merge_multimodal_embeddings(
        self,
        input_ids: torch.Tensor,
        inputs_embeds: torch.Tensor,
        vision_embeds: torch.Tensor,
    ) -> torch.Tensor:
        mask = input_ids == self.image_token_id
        inputs_embeds[mask] = vision_embeds.to(inputs_embeds.dtype)
        return inputs_embeds

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **_: object,
    ):
        # Keep the compiled language model on the inputs_embeds path so vision
        # embeddings are not dropped after text-only warmup.
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        return self.language_model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)


class Qwen3_5MultimodalModel(_Qwen3_5MultimodalBase):
    pass


class Qwen3_5MoeMultimodalModel(_Qwen3_5MultimodalBase):
    language_model_cls = Qwen3_5MoeForCausalLM

    def _prepare_text_config(self, atom_config: Config) -> None:
        text_config = atom_config.hf_config.text_config
        if not hasattr(text_config, "n_shared_experts"):
            text_config.n_shared_experts = 1
        if not hasattr(text_config, "n_routed_experts"):
            text_config.n_routed_experts = text_config.num_experts

    def detect_fused_expert_format(self, weight_name: str) -> bool:
        return detect_fused_expert_format(weight_name)

    def get_fused_expert_mapping(self) -> list[tuple[str, str, str]]:
        return get_fused_expert_mapping()

    def load_fused_expert_weights(
        self,
        original_name: str,
        name: str,
        params_dict: dict,
        loaded_weight: torch.Tensor,
        shard_id: str,
        num_experts: int,
    ) -> bool:
        return load_fused_expert_weights(
            original_name,
            name,
            params_dict,
            loaded_weight,
            shard_id,
            num_experts,
        )

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.language_model.get_expert_mapping()
