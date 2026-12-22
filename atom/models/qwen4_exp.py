# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
import fnmatch
import itertools
import re
from typing import Any, ClassVar

import numpy as np
import torch
from aiter import QuantType, dtypes
from aiter.dist.communication_op import tensor_model_parallel_all_reduce
from aiter.dist.parallel_state import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from torch import nn

from atom.config import Config, get_current_atom_config
from atom.distributed.tp_rows import TpRowShard, _pad_rows
from atom.model_ops.base_attention import LinearAttention
from atom.model_ops.embed_head import ParallelLMHead, VocabParallelEmbedding
from atom.model_ops.fused_moe.expert_layout import zero_pad_tail
from atom.model_ops.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    MergedReplicatedLinear,
    RowParallelLinear,
)
from atom.model_ops.moe import FusedMoE
from atom.model_ops.qwen4_exp.hyperconnection import (
    HC_QUANT_ROWS_MAX,
    Qwen4ExpHyperConnection,
)
from atom.model_ops.qwen4_exp.ops.gated import (
    is_per_token_fp8_linear,
    sigmoid_mul,
    sigmoid_rmsnorm,
    sigmoid_rmsnorm_quant,
)
from atom.model_ops.qwen4_exp.ops.moe_decode import moe_decode_single_token
from atom.model_ops.qwen4_exp.ple_layer import Qwen4ExpPLELayer
from atom.model_ops.qwen4_exp.qsa_attention import (
    Qwen4ExpAttention,
    live_ple_delta,
    records_token_graphs,
)
from atom.model_ops.qwen4_exp.sp_sdma import (
    PendingReduceScatter,
    chunk_count,
    local_routing,
    projection_overlap,
)
from atom.model_ops.topK import (
    is_rocm_aiter_fusion_shared_expert_enabled_for_quant_config,
    reassign_gathered_shared_ids,
)
from atom.model_ops.utils import atom_parameter
from atom.models.qwen3_next import Qwen3NextMLP, mamba_v2_sharded_weight_loader
from atom.models.utils import (
    IntermediateTensors,
    extract_layer_index,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)
from atom.quant_spec import LayerQuantConfig, will_online_requant
from atom.utils import envs
from atom.utils.forward_context import get_forward_context
from atom.utils.region_graph import eager_region, takes_region, token_graph


def qwen4_exp_packed_modules_mapping(
    base_mapping: dict[str, Any], split_ngram_parts: int
) -> dict[str, Any]:
    """Add the checkpoint's n-gram shards to this model's packed mapping."""
    return {
        **base_mapping,
        **{
            f".ngram_embedding.shard_{shard}.": (".ngram_embedding.", shard)
            for shard in range(int(split_ngram_parts))
        },
    }


class _Qwen4ExpQuantizationConfig:
    """Read-only policy view for HF and ATOM names, without rewriting regexes.

    Exclusions take precedence over ordered layer rules, as in QuantizationConfig.
    GDN policies also recognize the packed name, but the four checkpoint shards
    remain separate queries until their compatibility has been checked.
    """

    def __init__(self, config):
        self._config = config

    def __getattr__(self, name):
        return getattr(self._config, name)

    def get_layer_quant_config(
        self, layer_name, use_online_quant=False, *, check_children=False
    ):
        names = [layer_name]
        if layer_name.rsplit(".", 1)[-1] in (
            "in_proj_qkv",
            "in_proj_z",
            "in_proj_b",
            "in_proj_a",
        ):
            names.append(layer_name.rsplit(".", 1)[0] + ".in_proj_qkvzba")
        for name in tuple(names):
            if name.startswith("model."):
                names.append("model.language_model." + name[len("model.") :])
            elif name.startswith("visual."):
                names.append("model." + name)
        field = "online_" if use_online_quant else ""
        excludes = getattr(self._config, field + "exclude_layers")
        if self.quant_method == "compressed-tensors" and not use_online_quant:
            # Exact module targets do not exclude their children in this format.
            excluded = any(
                (
                    re.search(pattern[3:], name)
                    if pattern.startswith("re:")
                    else name == pattern
                    or (check_children and pattern.startswith(name + "."))
                )
                for name in names
                for pattern in excludes
            )
        else:
            excluded = any(
                self._config._is_excluded(name, excludes, check_children=check_children)
                for name in names
            )
        if excluded:
            return LayerQuantConfig(quant_dtype=self.torch_dtype)
        for pattern, spec in getattr(self._config, field + "layer_pattern_specs"):
            if any(
                (
                    name in pattern
                    if "*" not in pattern
                    else fnmatch.fnmatch(name, pattern)
                )
                for name in names
            ):
                return spec
        return getattr(self._config, field + "global_spec")


# When fused, the sigmoid-gated shared expert occupies slot `num_experts`
# (top-k + 1). The scoped gfx942/80 CU TP2/TP4 setup (EP off, DP1) uses AITER
# for both CT PTPC FP8 and BF16, including batch 1, and enables BF16 MTP fusion.
# Outside that scope, `moe_decode_single_token` is used only when its FP8
# per-channel, 320-wide expert layout checks pass.


def _is_dynamic_ptpc_fp8(policy: LayerQuantConfig) -> bool:
    return (
        policy.quant_type == QuantType.per_Token
        and policy.quant_dtype == dtypes.fp8
        and policy.is_dynamic
    )


class Qwen4ExpRMSNormGated(nn.Module):
    """GDN's sigmoid gate with the checkpoint's BF16 cast boundaries."""

    def __init__(self, hidden_size: int, eps: float = 1e-6, dtype=None):
        super().__init__()
        self.weight = atom_parameter(torch.empty(hidden_size, dtype=dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return sigmoid_rmsnorm(x, z, self.weight, self.eps)

    def forward_quant(
        self, x: torch.Tensor, z: torch.Tensor, quant_dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return sigmoid_rmsnorm_quant(x, z, self.weight, self.eps, quant_dtype)


def install_stacked_expert_loaders(experts: FusedMoE) -> None:
    """Let `FusedMoE` accept whole-layer `[E, ...]` expert tensors as well.

    Qwen3.8-Flash-Next ships in two expert layouts and the port has to read both:

    * the internal BF16 checkpoint stacks a whole layer into one tensor --
      `experts.gate_up_proj [E, 2I, H]` with gate and up as contiguous HALVES
      (confirmed against the reference, which chunks dim 1 into `w1`/`w3`) and
      `experts.down_proj [E, H, I]`;
    * the released FP8 checkpoint stores one tensor per expert per projection
      (`experts.0.gate_proj.weight` + `weight_scale_inv`), which is the layout
      `FusedMoE`'s own loader already handles.

    So this WRAPS the stock loader rather than replacing it: a 3D tensor
    arriving with no `shard_id` is the stacked form and is written here;
    everything else -- including every FP8 scale -- falls through untouched.
    Replacing it outright would make the per-expert path call a two-argument
    function with five arguments.

    Both axes of the stacked form may be sharded, and which one is depends on
    the parallel mode: expert parallelism cuts the expert axis and leaves the
    intermediate whole, tensor parallelism the reverse. Both ranks come from
    the MoE's own parallel config rather than the model's TP group, which is
    not the same thing here.
    """
    moe_parallel = experts.moe_parallel_config
    tp_rank = moe_parallel.tp_rank
    tp_size = moe_parallel.tp_size
    expert_map = getattr(experts, "expert_map", None)
    if expert_map is None:
        # A fused shared expert occupies slots past the routed ones.
        expert_slice = slice(0, experts.expert_layout.num_routed)
    else:
        # The map can append a fused shared expert and an AITER sentinel.
        # Stacked checkpoint tensors contain routed experts only.
        routed_map = expert_map[: experts.expert_layout.num_routed]
        local = torch.nonzero(routed_map >= 0).flatten()
        first, last = int(local[0]), int(local[-1])
        if last - first + 1 != local.numel():
            raise NotImplementedError(
                "Qwen3.8-Flash-Next expert loading needs a contiguous expert-parallel range"
            )
        expert_slice = slice(first, last + 1)

    def stacked_w13(param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        physical = param.data.shape[1] // 2
        full = loaded_weight.shape[1] // 2
        if full % tp_size:
            raise ValueError(
                f"Expert intermediate {full} is not divisible by TP {tp_size}"
            )
        logical = full // tp_size
        if logical > physical:
            raise ValueError(f"Expert shard {logical} exceeds its buffer {physical}")
        stacked = loaded_weight[expert_slice]
        for half in range(2):
            source = stacked.narrow(1, half * full + tp_rank * logical, logical)
            # The checkpoint has routed rows only. A fused shared expert is
            # loaded separately into the tail and must survive either order.
            target = param.data[: stacked.shape[0]].narrow(1, half * physical, physical)
            zero_pad_tail(target, 1, logical)
            target[:, :logical].copy_(
                source.to(device=target.device, dtype=target.dtype)
            )

    def stacked_w2(param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        full = loaded_weight.shape[2]
        if full % tp_size:
            raise ValueError(
                f"Expert intermediate {full} is not divisible by TP {tp_size}"
            )
        logical = full // tp_size
        if logical > param.shape[2]:
            raise ValueError(
                f"Expert shard {logical} exceeds its buffer {param.shape[2]}"
            )
        source = loaded_weight[expert_slice].narrow(2, tp_rank * logical, logical)
        target = param.data[: source.shape[0]]
        zero_pad_tail(target, 2, logical)
        target[:, :, :logical].copy_(source.to(device=param.device, dtype=param.dtype))

    def wrap(param: nn.Parameter, stacked_loader):
        stock = param.weight_loader

        def loader(param, loaded_weight, *args, **kwargs):
            # The stacked form is the only one that arrives as a bare 3D
            # tensor with no shard id; the per-expert form always carries one.
            shard_id = kwargs.get("shard_id", args[1] if len(args) > 1 else "")
            if loaded_weight.dim() == 3 and not shard_id:
                stacked_loader(param, loaded_weight)
            else:
                stock(param, loaded_weight, *args, **kwargs)

        return loader

    experts.w13_weight.weight_loader = wrap(experts.w13_weight, stacked_w13)
    experts.w2_weight.weight_loader = wrap(experts.w2_weight, stacked_w2)


class _UnfusedSharedExpertConfig:
    """Config view that hides `n_shared_experts` from `FusedMoE`.

    Used when the selected quantization/backend keeps a standalone shared
    MLP. Every other attribute passes straight through.
    """

    def __init__(self, config) -> None:
        self._config = config

    def __getattr__(self, name: str):
        if name == "n_shared_experts":
            return 0
        return getattr(self._config, name)


class _FusedSharedExpertConfig(_UnfusedSharedExpertConfig):
    """Config view exposing exactly one fused shared expert."""

    def __getattr__(self, name: str):
        if name == "n_shared_experts":
            return 1
        return getattr(self._config, name)


def moe_pad_align(
    intermediate_size: int,
    tp_size: int,
    quant: LayerQuantConfig | None = None,
    *,
    config=None,
    fuse_shared_expert: bool = False,
) -> int | None:
    """Choose the alignment of each rank's expert intermediate.

    The 64-aligned policy requires gfx942/80 CU, TP2/TP4, EP off, DP1,
    H2560, routed/shared I640, SiLU, and the fused 513-expert/top-k-11 layout.
    Runtime weights must be BF16 or dynamic CT PTPC FP8 without block scales.
    Callers exclude sources awaiting online conversion. This is an explicit
    customer support scope, not an AITER tuned-coverage query.

    Otherwise keep the previous hint: 128 for an already 128-aligned shard,
    or None to retain the quantization method's default. For MXFP4 this
    preserves TP1's 640-wide shard instead of rounding it to 768 with its
    default alignment of 256.
    """
    if (
        quant is not None
        and config is not None
        and tp_size in (2, 4)
        and intermediate_size == 640
        and config.hidden_size == 2560
        and config.num_experts == 512
        and config.num_experts_per_tok == 10
        and config.shared_expert_intermediate_size == intermediate_size
        and config.hidden_act == "silu"
        and fuse_shared_expert
        and get_gfx_runtime() == "gfx942"
        and get_cu_num() == 80
        and (
            (quant.quant_type == QuantType.No and quant.quant_dtype == torch.bfloat16)
            or (
                quant.quant_method == "compressed-tensors"
                and _is_dynamic_ptpc_fp8(quant)
                and quant.weight_block_size is None
            )
        )
    ):
        atom_config = get_current_atom_config()
        if (
            not atom_config.enable_expert_parallel
            and atom_config.parallel_config.data_parallel_size == 1
        ):
            return 64
    return 128 if (intermediate_size // tp_size) % 128 == 0 else None


class Qwen4ExpSparseMoeBlock(nn.Module):
    """512 routed experts, top-10, plus one sigmoid-gated shared expert.

    `mlp.gate.weight [512, 2560]` and `mlp.shared_expert_gate.weight [1, 2560]`
    merge into one replicated projection, exactly as Qwen3-Next does: the tail
    column is the shared expert's gate.
    """

    def __init__(
        self, config, quant_config, prefix: str = "", fuse_shared_expert: bool = False
    ) -> None:
        super().__init__()
        self.prefix = prefix
        self.tp_size = get_tensor_model_parallel_world_size()
        self.n_routed_experts = int(config.num_experts)
        expert_quant = (
            quant_config.get_layer_quant_config(
                f"{prefix}.experts", check_children=True
            )
            if quant_config is not None
            else LayerQuantConfig(quant_dtype=torch.get_default_dtype())
        )
        self.fuse_shared = (
            fuse_shared_expert
            and is_rocm_aiter_fusion_shared_expert_enabled_for_quant_config(
                quant_config,
                shared_expert_prefix=f"{prefix}.shared_expert",
                routed_expert_prefix=f"{prefix}.experts",
            )
        )
        # A source awaiting online conversion is not the runtime MoE format.
        # Online per-token FP8 uses Fp8MoEMethod at the logical shard width.
        runtime_quant = (
            None
            if will_online_requant(
                quant_config,
                f"{prefix}.experts",
                expert_quant.quant_type,
                expert_quant.quant_dtype,
            )
            else expert_quant
        )
        pad_align = moe_pad_align(
            config.moe_intermediate_size,
            self.tp_size,
            runtime_quant,
            config=config,
            fuse_shared_expert=self.fuse_shared,
        )
        if self.tp_size > self.n_routed_experts:
            raise ValueError(
                f"TP {self.tp_size} exceeds the expert count {self.n_routed_experts}"
            )

        self.gate = MergedReplicatedLinear(
            config.hidden_size,
            [self.n_routed_experts, 1],
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.gate",
        )
        self.shared_expert = (
            None
            if self.fuse_shared
            else Qwen3NextMLP(
                config.hidden_size,
                config.shared_expert_intermediate_size,
                config.hidden_act,
                reduce_results=False,
                quant_config=quant_config,
                prefix=f"{prefix}.shared_expert",
            )
        )
        self.experts = FusedMoE(
            num_experts=self.n_routed_experts,
            top_k=int(config.num_experts_per_tok),
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            reduce_results=False,
            renormalize=getattr(config, "norm_topk_prob", True),
            quant_config=quant_config,
            use_grouped_topk=False,
            has_bias=False,
            prefix=f"{prefix}.experts",
            config=(
                _FusedSharedExpertConfig(config)
                if self.fuse_shared
                else _UnfusedSharedExpertConfig(config)
            ),
            shared_expert_scoring_func="sigmoid" if self.fuse_shared else None,
            shared_expert_prefix=f"{prefix}.shared_expert",
            pad_align=pad_align,
        )
        # The whole-MoE table is for pure TP; EP keeps its dispatch/masking
        # contract, including the real token count on padded rows.
        self.use_gfx942_tuned_moe = pad_align == 64 and not self.experts.use_ep
        install_stacked_expert_loaders(self.experts)
        self._single_token_ok: bool | None = None

    def sp_router(self):
        """A row-local router for sequence parallelism: `rows -> (topk_weights,
        topk_ids)` as this block's forward routes them, so each rank routes its
        own rows before the all-gather and `forward_routed` runs the experts on
        the gathered ones. None where the forward does more than route each row
        and run the experts (an unfused shared expert, EP, DP or PCP gathers,
        SP MegaMoE, the comm-fused backend, simulated routing, an all-reduce of
        the experts' output)."""
        ex = self.experts
        parallel = ex.moe_parallel_config
        if (
            not self.fuse_shared
            or ex.use_ep
            or ex.dp_size > 1
            or parallel.pcp_merge
            or parallel.dp_logical_ratio > 1
            or ex.sp_mega_moe is not None
            or ex._comm_fused_moe is not None
            or ex.balance_router_logits is not None
            or ex.reduce_results
        ):
            return None

        def route(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            # As forward_impl without its fused placement: `_run_experts` places.
            weights, ids, _ = ex._route(rows, self.gate(rows), False)
            return weights, ids

        return route

    def forward_routed(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """This rank's partial sum of the experts on `hidden_states`, routed
        by `sp_router` on the ranks that owned the rows."""
        reassign_gathered_shared_ids(self.experts, topk_ids)
        return self.experts._run_experts(hidden_states, topk_weights, topk_ids)

    def _single_token_supported(self) -> bool:
        """Whether `moe_decode_single_token` can read these experts.

        It indexes global expert ids into the local weights, hard-codes a
        320-wide intermediate, and reads FP8 weights with per-channel scales.
        """
        if self._single_token_ok is None:
            ex = self.experts
            s13 = getattr(ex, "w13_weight_scale", None)
            s2 = getattr(ex, "w2_weight_scale", None)
            n, two_inter = ex.w13_weight.shape[:2]
            self._single_token_ok = (
                ex.expert_map is None
                and s13 is not None
                and s2 is not None
                and ex.w13_weight.dtype == dtypes.fp8
                and ex.w2_weight.shape[-1] == 320
                and s13.numel() == n * two_inter
                and s2.numel() == n * ex.w2_weight.shape[1]
            )
        return self._single_token_ok

    def forward(
        self, hidden_states: torch.Tensor, reduce_results: bool = True
    ) -> torch.Tensor:
        """`reduce_results=False` returns this rank's partial sum (the caller
        reduce-scatters it under sequence parallelism)."""
        orig_shape = hidden_states.shape
        hidden_states = hidden_states.view(-1, orig_shape[-1])
        logits = self.gate(hidden_states)
        if self.fuse_shared:
            # The tail logit is the shared expert's sigmoid gate.
            if (
                not self.use_gfx942_tuned_moe
                and hidden_states.shape[0] == 1
                and self._single_token_supported()
            ):
                out = self._single_token_experts(hidden_states, logits)
            else:
                out = self.experts(hidden_states=hidden_states, router_logits=logits)
            if self.tp_size > 1 and reduce_results:
                out = tensor_model_parallel_all_reduce(out)
            return out.view(orig_shape)
        routed = self.experts(
            hidden_states=hidden_states,
            router_logits=logits[:, : self.n_routed_experts],
        )
        shared = self.shared_expert(hidden_states)
        out = sigmoid_mul(shared, logits[:, self.n_routed_experts :], routed)
        if self.tp_size > 1 and reduce_results:
            out = tensor_model_parallel_all_reduce(out)
        return out.view(orig_shape)

    def _single_token_experts(self, hidden_states, logits):
        ex = self.experts
        n = ex.w13_weight.shape[0]
        weights = (
            ex.w13_weight,
            ex.w13_weight_scale.view(n, -1),
            ex.w2_weight,
            ex.w2_weight_scale.view(n, -1),
        )
        if (
            ex.renormalize
            and ex.scoring_func == "softmax"
            and not ex.use_grouped_topk
            and ex.custom_routing_function is None
            and ex.e_score_correction_bias is None
            and ex.routed_scaling_factor == 1.0
            and n == self.n_routed_experts + 1
        ):
            return moe_decode_single_token(
                hidden_states,
                None,
                None,
                *weights,
                router_logits=logits,
                top_k=ex.top_k,
            )
        topk_weights, topk_ids = FusedMoE.select_experts(
            hidden_states=hidden_states,
            router_logits=logits,
            use_grouped_topk=ex.use_grouped_topk,
            top_k=ex.top_k,
            renormalize=ex.renormalize,
            topk_group=ex.topk_group,
            num_expert_group=ex.num_expert_group,
            custom_routing_function=ex.custom_routing_function,
            scoring_func=ex.scoring_func,
            e_score_correction_bias=ex.e_score_correction_bias,
            fused_shared_experts_scoring_func=ex.shared_expert_scoring_func,
            num_routing_experts=ex.global_num_experts,
            num_fused_shared_experts=ex.num_fused_shared_experts,
            routed_scaling_factor=ex.routed_scaling_factor,
        )
        return moe_decode_single_token(hidden_states, topk_ids, topk_weights, *weights)


class Qwen4ExpLinearAttention(nn.Module):
    """Gated DeltaNet, on the 36 `linear_attention` layers.

    Same recurrence as Qwen3-Next -- ATOM's `LinearAttention` / `GatedDeltaNet`
    run it unchanged. Separate checkpoint projections are packed into the
    existing MergedColumnParallelLinear at load time, with Q/K/V sharded
    independently. PTPC inputs use an FP8 QKVZ projection and a BF16 BA
    projection; unquantized inputs retain the single packed QKVZBA projection.
    An online ptpc_fp8 target on QKV/Z selects the same split, with B/A left
    at source precision whatever the online config says about them.
    """

    @property
    def mamba_type(self) -> str:
        return "gdn_attention"

    # Kept out of the class-level model mapping: the runner must not collapse
    # original quantization policies before this layer has checked every shard.
    packed_modules_mapping: ClassVar[dict] = {
        ".in_proj_qkv": (".in_proj_qkvzba", (0, 1, 2)),
        ".in_proj_z": (".in_proj_qkvzba", 3),
        ".in_proj_b": (".in_proj_qkvzba", 4),
        ".in_proj_a": (".in_proj_qkvzba", 5),
    }

    def __init__(
        self, atom_config, config, quant_config=None, prefix: str = ""
    ) -> None:
        super().__init__()
        self.quantized_inputs = False
        if quant_config is not None:
            qkv, z, b, a = (
                quant_config.get_layer_quant_config(f"{prefix}.in_proj_{projection}")
                for projection in ("qkv", "z", "b", "a")
            )
            self.quantized_inputs = any(
                policy.is_quantized for policy in (qkv, z, b, a)
            )
            if self.quantized_inputs and not (
                qkv == z
                and _is_dynamic_ptpc_fp8(qkv)
                and not b.is_quantized
                and not a.is_quantized
            ):
                raise ValueError(
                    "Qwen GDN requires unquantized inputs or matching dynamic "
                    "per-channel FP8 QKV/Z with unquantized B/A"
                )
            if quant_config.online_quant:
                qkv, z = (
                    quant_config.get_layer_quant_config(
                        f"{prefix}.in_proj_{projection}", use_online_quant=True
                    )
                    for projection in ("qkv", "z")
                )
                if qkv.is_quantized or z.is_quantized:
                    if not (qkv == z and _is_dynamic_ptpc_fp8(qkv)):
                        raise ValueError(
                            "Qwen GDN input online quantization requires matching "
                            f"ptpc_fp8 targets on {prefix}.in_proj_qkv / in_proj_z"
                        )
                    self.quantized_inputs = True
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()
        self.config = config
        self.prefix = prefix
        self.hidden_size = int(config.hidden_size)
        self.num_k_heads = int(config.linear_num_key_heads)
        self.num_v_heads = int(config.linear_num_value_heads)
        self.head_k_dim = int(config.linear_key_head_dim)
        self.head_v_dim = int(config.linear_value_head_dim)
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_kernel_size = int(config.linear_conv_kernel_dim)
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.activation = config.hidden_act
        if self.num_k_heads % self.tp_size or self.num_v_heads % self.tp_size:
            raise ValueError(
                f"TP={self.tp_size} must divide the GDN heads "
                f"(k={self.num_k_heads}, v={self.num_v_heads})"
            )

        qkvz_sizes = [self.key_dim, self.key_dim, self.value_dim, self.value_dim]
        ba_sizes = [self.num_v_heads, self.num_v_heads]
        if self.quantized_inputs:
            self.in_proj_qkvz = MergedColumnParallelLinear(
                self.hidden_size,
                qkvz_sizes,
                bias=False,
                quant_config=quant_config,
                # QKV and Z have the same policy, checked above.
                prefix=f"{prefix}.in_proj_qkv",
            )
            self.in_proj_ba = MergedColumnParallelLinear(
                self.hidden_size,
                ba_sizes,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.in_proj_ba",
            )
            self.packed_modules_mapping = {
                ".in_proj_qkv": (".in_proj_qkvz", (0, 1, 2)),
                ".in_proj_z": (".in_proj_qkvz", 3),
                ".in_proj_b": (".in_proj_ba", 0),
                ".in_proj_a": (".in_proj_ba", 1),
            }
        else:
            self.in_proj_qkvzba = MergedColumnParallelLinear(
                self.hidden_size,
                qkvz_sizes + ba_sizes,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.in_proj_qkvzba",
            )
        self.out_proj = RowParallelLinear(
            self.value_dim,
            self.hidden_size,
            bias=False,
            input_is_parallel=True,
            reduce_results=False,
            quant_config=quant_config,
            prefix=f"{prefix}.out_proj",
        )

        self.conv1d = ColumnParallelLinear(
            input_size=self.conv_kernel_size,
            output_size=self.conv_dim,
            bias=False,
            # This checkpoint module is a depthwise Conv1d, not a Linear.
            quant_config=None,
            prefix=f"{prefix}.conv1d",
        )
        self.conv1d.weight.data = self.conv1d.weight.data.unsqueeze(1)
        delattr(self.conv1d.weight, "weight_loader")
        # The depthwise conv runs over the [q | k | v] stack, so its channels
        # shard exactly like the projection above.
        self.conv1d.weight.weight_loader = mamba_v2_sharded_weight_loader(
            [
                (self.key_dim, 0, False),
                (self.key_dim, 0, False),
                (self.value_dim, 0, False),
            ],
            self.tp_size,
            self.tp_rank,
        )

        self.dt_bias = atom_parameter(torch.ones(self.num_v_heads // self.tp_size))
        self.A_log = atom_parameter(torch.empty(self.num_v_heads // self.tp_size))
        self.norm = Qwen4ExpRMSNormGated(
            self.head_v_dim,
            eps=config.rms_norm_eps,
            dtype=atom_config.torch_dtype,
        )
        self.attn = LinearAttention(
            self.hidden_size,
            self.num_v_heads,
            self.num_k_heads,
            self.head_k_dim,
            self.head_v_dim,
            self.key_dim,
            self.value_dim,
            dt_bias=self.dt_bias,
            A_log=self.A_log,
            conv1d=self.conv1d,
            activation=self.activation,
            layer_num=extract_layer_index(prefix),
            prefix=prefix,
            allow_aiter_flydsl=True,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        quantized: tuple[torch.Tensor, torch.Tensor] | None = None,
        rows: "_SequenceParallel | None" = None,
    ) -> torch.Tensor:
        """`quantized` is an optional `(fp8, scale)` copy of `hidden_states`
        that the FP8 QKVZ projection takes instead of quantizing it again.
        With `rows` (the decoder's token sharding) the first projection reads
        its input through `rows.project_input` and the output is
        reduce-scattered to this rank's rows (`rows.project_scatter`)."""
        num_tokens = hidden_states.shape[0]
        v_heads = self.num_v_heads // self.tp_size
        if self.quantized_inputs:
            if quantized is not None:
                qkvz = self.in_proj_qkvz(quantized[0], x_scale=quantized[1])
            elif rows is not None:
                qkvz = rows.project_input(self.in_proj_qkvz, hidden_states)
            else:
                qkvz = self.in_proj_qkvz(hidden_states)
            mixed_qkv, z = qkvz.split(
                [self.conv_dim // self.tp_size, self.value_dim // self.tp_size], dim=-1
            )
            b, a = self.in_proj_ba(hidden_states).chunk(2, dim=-1)
        else:
            projected = (
                self.in_proj_qkvzba(hidden_states)
                if rows is None
                else rows.project_input(self.in_proj_qkvzba, hidden_states)
            )
            mixed_qkv, z, b, a = projected.split(
                [
                    self.conv_dim // self.tp_size,
                    self.value_dim // self.tp_size,
                    v_heads,
                    v_heads,
                ],
                dim=-1,
            )
        z = z.view(num_tokens, v_heads, self.head_v_dim)

        core_attn_out = torch.empty_like(z)
        core_attn_out = self.attn(mixed_qkv, b, a, core_attn_out)
        if is_per_token_fp8_linear(self.out_proj):
            x, x_scale = self.norm.forward_quant(
                core_attn_out, z, self.out_proj.params_dtype
            )
            if rows is not None:
                return rows.project_scatter(self.out_proj, x, x_scale)
            return self.out_proj(x, x_scale=x_scale)
        x = self.norm(core_attn_out, z)
        if rows is not None:
            return rows.project_scatter(self.out_proj, x)
        return self.out_proj(x)


class _SequenceParallel(TpRowShard):
    """Token sharding of the HC residual streams across the TP ranks.

    The four-stream residual and its hyper-connections (grouped norm, two
    low-rank GEMMs, gated mean) are per-token and replicated under plain TP,
    so every rank repeats the same work on all tokens. Sharding the tokens
    splits that work TP ways; the sub-layers still see every token through an
    all-gather of their 2560-wide input, and their partial sums come back by
    reduce-scatter, which together move the same bytes as the all-reduce they
    replace. Rows are padded to a multiple of the TP size; padded rows are
    zero streams and are dropped on gather.

    Without SDMA, both collectives use the group's custom path when
    `ATOM_USE_CUSTOM_ALL_GATHER` is enabled and its custom communicator is
    available and aiter's per-tensor eligibility query accepts the input.
    The queries see contiguous tensors, including the padded rows for
    reduce-scatter. Ineligible tensors use the group's direct NCCL path.

    With `sdma` (`sp_sdma.SdmaCollectives`), the decoder's reduce-scatters
    and all-gathers run on the copy engines, overlapped with the
    hyper-connections between them (`mix_gather`); around attention, also
    with the sub-layer's input and output projections (`project_input`,
    `project_scatter`).
    """

    def __init__(self, num_tokens: int, tp_size: int, tp_rank: int, sdma=None) -> None:
        super().__init__(num_tokens, tp_size, tp_rank)
        dc = self.group.device_communicator
        self.ca = dc.ca_comm if dc is not None else None
        self.use_custom = (
            envs.ATOM_USE_CUSTOM_ALL_GATHER
            and self.ca is not None
            and not self.ca.disabled
        )
        self.sdma = sdma if sdma is not None and sdma.fits(self.chunk) else None
        if self.sdma is not None:
            self.sdma_chunks = chunk_count(self.chunk)
        # Each SDMA overlap is taken from the row count where it pays.
        self.overlap_projections = self.sdma is not None and projection_overlap(
            self.chunk, self.sdma.world
        )
        self.route_locally = self.sdma is not None and local_routing(
            self.chunk, self.sdma.world
        )
        # The all-gather `mix_gather(defer_wait=True)` left for `project_input`.
        self._ag_writer = None

    def gather(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's rows -> all `[T, ...]` rows."""
        x = x.contiguous()
        out = self.group.all_gather(
            x, use_custom=self.use_custom and self.ca.should_custom_ag(x), dim=0
        )
        return out[: self.num_tokens] if self.pad else out

    def scatter(self, x: torch.Tensor) -> "torch.Tensor | PendingReduceScatter":
        """Per-rank partial sums over all `[T, ...]` rows -> summed local rows;
        over SDMA a `PendingReduceScatter`, consumed by `mix_gather`."""
        if self.sdma is not None:
            return self.sdma.reduce_scatter(x, self.chunk, self.sdma_chunks)
        x = _pad_rows(x.contiguous(), self.pad)
        return self.group.reduce_scatter_tensor(
            x, use_custom=self.use_custom and self.ca.should_custom_rs(x, 0), dim=0
        )

    @staticmethod
    def resolve(pending):
        """`pending` with a reduce-scatter still in flight summed in full."""
        if pending is not None and isinstance(pending[0], PendingReduceScatter):
            return pending[0].result(), pending[1]
        return pending

    def mix_gather(
        self, hc, streams: torch.Tensor, pending, *, defer_wait=False, route=None
    ):
        """`hc.mix_fused(streams, pending)` on this rank's rows, the mixed rows
        all-gathered. Over SDMA, each chunk of the reduce-scatter in `pending`
        is mixed as soon as it has landed and its rows pushed to the peers
        while the next chunk is mixed. With `defer_wait`, the peers' rows of
        the result are complete only once the sub-layer's first projection
        reads them through `project_input`.

        With `route` (a MoE block's `sp_router`; over SDMA only), this rank's
        mixed rows are also routed, range by range under the all-gather, and
        the routes gathered: the result is then
        `(mixed, residuals, (weights, ids))`."""
        if self.sdma is None:
            assert route is None, "routes are gathered under the SDMA all-gather"
            mixed, residuals = hc.mix_fused(streams, pending)
            return self.gather(mixed), residuals
        block = None if pending is None else pending[0]
        if isinstance(block, PendingReduceScatter):
            bounds, chunks = block.bounds, block.chunks()
        else:
            bounds, chunks = [0, self.chunk], [(0, self.chunk, block)]
        # Every rank pushes the same ranges, so each knows the count up front.
        per_chunk = -(-self.sdma_chunks // (len(bounds) - 1))
        writer = self.sdma.all_gather(
            self.chunk, self.num_tokens, per_chunk * (len(bounds) - 1)
        )
        h_out = streams if pending is None else torch.empty_like(streams)
        routes = []
        raw_out = None
        if hc.block_inject_weight is not None:
            raw_out = streams.new_empty(streams.shape[0], hc.hc_count)
        for r0, r1, rows in chunks:
            cuts = [r0 + (r1 - r0) * k // per_chunk for k in range(per_chunk + 1)]
            for a, b in itertools.pairwise(cuts):
                hc.mix_fused_rows(
                    streams,
                    None if pending is None else (rows[a - r0 : b - r0], pending[1]),
                    slice(a, b),
                    mixed_out=writer.rows(a, b),
                    h_out=h_out,
                    raw_out=raw_out,
                )
                writer.push(a, b)
                if route is not None:
                    # A router may return views of a buffer it reuses per call
                    # (AITER's fused shared-expert top-k): keep a copy.
                    routes.append(tuple(t.clone() for t in route(writer.rows(a, b))))
        if route is not None:
            assert not defer_wait, "routes are gathered with a waited all-gather"
            gathered_routes = self._gather_routes(routes)
            return writer.finish(), (h_out, raw_out), gathered_routes
        if defer_wait:
            assert self._ag_writer is None, "an all-gather is still unconsumed"
            self._ag_writer = writer
            return writer.finish(wait=False), (h_out, raw_out)
        return writer.finish(), (h_out, raw_out)

    def _gather_routes(self, routes) -> tuple[torch.Tensor, torch.Tensor]:
        """This rank's routes, one `(weights, ids)` per row range, gathered as
        one row per token. The bytes travel as f32 words: the collective only
        copies them, so any bit pattern (ids included) arrives unchanged."""
        weights = torch.cat([w for w, _ in routes])
        ids = torch.cat([i for _, i in routes])
        rows = weights.shape[0]
        parts = [
            t.contiguous().view(torch.uint8).view(rows, -1) for t in (weights, ids)
        ]
        split = parts[0].shape[1]
        packed = torch.cat(parts, dim=1)
        assert packed.shape[1] % 4 == 0, packed.shape
        gathered = self.gather(packed.view(torch.float32)).view(torch.uint8)
        return (
            gathered[:, :split].contiguous().view(weights.dtype),
            gathered[:, split:].contiguous().view(ids.dtype),
        )

    def project_input(self, proj, x: torch.Tensor) -> torch.Tensor:
        """`proj(x)` for the first reader of a `mix_gather(defer_wait=True)`
        result: this rank's rows first, the peers' rows once they have landed,
        so the all-gather's last transfer runs under the projection. Every op
        is row-wise, so the rows are those of `proj(x)`; with
        `supports_rows_out` each range is written in place. Later readers of
        `x` see every row."""
        writer, self._ag_writer = self._ag_writer, None
        if writer is None:
            return proj(x)
        own = (self.start, min(self.start + self.chunk, self.num_tokens))
        rest = [(0, min(own[0], self.num_tokens)), (own[1], self.num_tokens)]
        # A row range of `out` must start 16-byte aligned for the FP8 GEMM.
        in_place = proj.supports_rows_out() and proj.weight.shape[0] % 8 == 0
        out = None
        for i, (a, b) in enumerate([own, *rest]):
            if i == 1:
                writer.wait()
            if b <= a:
                continue
            if in_place:
                if out is None:
                    out = x.new_empty(x.shape[0], proj.weight.shape[0])
                proj(x[a:b], out=out[a:b])
                continue
            y = proj(x[a:b])
            if out is None:
                out = y.new_empty(x.shape[0], *y.shape[1:])
            out[a:b] = y
        return out

    def project_scatter(self, proj, x: torch.Tensor, x_scale=None):
        """`scatter(proj(x, x_scale))` of a row-parallel output projection.
        Over SDMA the projection runs in row chunks, each pushed as soon as it
        is computed (the peers' rows first), so the transfers run under the
        projection of the rest."""

        # As the layer would call it: `x_scale` only for a quantized input.
        def call(r0: int, r1: int) -> torch.Tensor:
            if x_scale is None:
                return proj(x[r0:r1])
            return proj(x[r0:r1], x_scale=x_scale[r0:r1])

        if not self.overlap_projections:
            return self.scatter(call(0, x.shape[0]))

        return self.sdma.reduce_scatter(
            call, self.chunk, self.sdma_chunks, num_tokens=self.num_tokens
        )

    @classmethod
    def maybe(cls, num_tokens: int, sdma=None) -> "_SequenceParallel | None":
        """Sharding for a forward of `num_tokens`, or None to stay replicated:
        no TP, below `ATOM_QWEN4_EXP_SP_MIN_TOKENS`, or under graph capture.
        The target model adds its own fused-quant floor
        (`Qwen4ExpModel._sequence_parallel`); the MTP drafter, whose unfused
        hyper-connections never quantize, uses this gate as is."""
        min_tokens = envs.ATOM_QWEN4_EXP_SP_MIN_TOKENS
        if (
            min_tokens <= 0
            or num_tokens < min_tokens
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        tp_size = get_tensor_model_parallel_world_size()
        if tp_size == 1:
            return None
        return cls(num_tokens, tp_size, get_tensor_model_parallel_rank(), sdma)


class Qwen4ExpDecoderLayer(nn.Module):
    """PLE (layer 1 only) -> HC(attn) -> attn -> HC(mlp) -> MoE.

    The two hyper-connections carry the norms this checkpoint has instead of
    `input_layernorm` / `post_attention_layernorm`, and both the attention and
    the MLP write into all four residual streams through `combine`.
    """

    def __init__(
        self,
        atom_config: Config,
        layer_type: str,
        prefix: str = "",
        layer_num: int = 0,
        quant_config=None,
        fused_hc: bool = False,
        fuse_shared_expert: bool = False,
        drafter: bool = False,
    ) -> None:
        """`drafter`: the MTP drafter's layer (`Qwen4ExpHyperConnection`)."""
        super().__init__()
        config = atom_config.hf_config
        self.fused_hc = fused_hc
        self.layer_type = layer_type
        self.layer_idx = layer_num
        self.tp_size = get_tensor_model_parallel_world_size()

        # `ple_layer_ids` is 1-based, so [2] puts the PLE on layers.1.
        self.ple = None
        ple_layer_ids = sorted(set(getattr(config, "ple_layer_ids", []) or []))
        if (layer_num + 1) in ple_layer_ids:
            self.ple = Qwen4ExpPLELayer(
                config,
                max_total_tokens=atom_config.max_num_batched_tokens,
                max_num_reqs=atom_config.max_num_seqs,
                ple_dense_layer_id=ple_layer_ids.index(layer_num + 1),
                quant_config=quant_config,
                prefix=f"{prefix}.ple",
            )
        # False where nothing can record or pad: `_apply_ple` then runs the
        # stateful PLE directly, as main did (`records_token_graphs`).
        self.may_take_region = records_token_graphs(atom_config)

        hc_kwargs = {
            "hidden_size": config.hidden_size,
            "hc_count": config.hc_count,
            "hc_lowrank": config.hc_lowrank,
            "eps": config.rms_norm_eps,
            "drafter": drafter,
        }
        self.attn_hyper_connection = Qwen4ExpHyperConnection(
            **hc_kwargs, prefix=f"{prefix}.attn_hyper_connection"
        )
        self.mlp_hyper_connection = Qwen4ExpHyperConnection(
            **hc_kwargs, prefix=f"{prefix}.mlp_hyper_connection"
        )

        # The checkpoint writes "full_attention" for the layers that actually
        # run QSA; transformers' own config normalizes that to
        # "qwen_sparse_attention". Accept both so the port does not depend on
        # which of the two produced this config.
        if layer_type == "linear_attention":
            self.linear_attn = Qwen4ExpLinearAttention(
                atom_config,
                config,
                quant_config=quant_config,
                prefix=f"{prefix}.linear_attn",
            )
        elif layer_type in ("full_attention", "qwen_sparse_attention"):
            self.self_attn = Qwen4ExpAttention(
                config,
                atom_config,
                quant_config=quant_config,
                prefix=f"{prefix}.self_attn",
                layer_num=layer_num,
            )
        else:
            raise ValueError(f"Invalid layer_type {layer_type}")

        self.mlp = Qwen4ExpSparseMoeBlock(
            config,
            quant_config,
            prefix=f"{prefix}.mlp",
            fuse_shared_expert=fuse_shared_expert,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None,
        pending: tuple[torch.Tensor, torch.Tensor] | None = None,
        sp: "_SequenceParallel | None" = None,
    ):
        """Fused: returns `(streams, pending)` where `pending` is this layer's
        MLP combine, deferred into the next hyper-connection. Unfused: returns
        the streams; the MTP drafter runs its single layer this way.

        With `sp`, `hidden_states` and `pending` hold only this rank's token
        shard: the hyper-connections run on the shard, the sub-layer inputs
        are all-gathered and the sub-layer partial sums reduce-scattered
        (together the same traffic as the all-reduce they replace)."""
        if not self.fused_hc:
            return self._forward_unfused(positions, hidden_states, input_ids, sp)
        if self.ple is not None:
            assert sp is None, "the PLE layer needs the full token range"
            if pending is not None:
                hidden_states = self.attn_hyper_connection.apply_pending(
                    hidden_states, pending
                )
                pending = None
            hidden_states = self._apply_ple(hidden_states, input_ids)
        # Under `sp` (only above HC_QUANT_ROWS_MAX tokens, see
        # `Qwen4ExpModel._sequence_parallel`) the consumer quantizes the
        # gathered rows itself, as the unsharded path does at that size.
        quant_dtype = None if sp is not None else self._attn_input_quant_dtype()
        if sp is not None:
            # The sub-layer's first projection waits for the peers' rows.
            mixed, (hidden_states, raw) = sp.mix_gather(
                self.attn_hyper_connection,
                hidden_states,
                pending,
                defer_wait=sp.overlap_projections,
            )
            quantized = None
        elif quant_dtype is None:
            mixed, (hidden_states, raw) = self.attn_hyper_connection.mix_fused(
                hidden_states, pending
            )
            quantized = None
        else:
            mixed, quantized, (hidden_states, raw) = (
                self.attn_hyper_connection.mix_fused_quant(
                    hidden_states, pending, quant_dtype
                )
            )
        if self.layer_type == "linear_attention":
            sub_output = self.linear_attn(mixed, quantized, rows=sp)
        else:
            sub_output = self.self_attn(positions, mixed, quantized, rows=sp)
        # With `sp` the sub-layer returns its output reduce-scattered.
        if sp is None and self.tp_size > 1:
            sub_output = tensor_model_parallel_all_reduce(sub_output)
        if sp is not None:
            # Over SDMA each rank routes its own rows while they are
            # all-gathered; RCCL's blocking all-gather has nothing to overlap.
            route = self.mlp.sp_router() if sp.route_locally else None
            mixed, (hidden_states, raw), *routes = sp.mix_gather(
                self.mlp_hyper_connection, hidden_states, (sub_output, raw), route=route
            )
            moe_out = (
                self.mlp.forward_routed(mixed, *routes[0])
                if routes
                else self.mlp(mixed, reduce_results=False)
            )
            return hidden_states, (sp.scatter(moe_out), raw)
        mixed, (hidden_states, raw) = self.mlp_hyper_connection.mix_fused(
            hidden_states, (sub_output, raw)
        )
        # The MoE block owns its own all-reduce.
        return hidden_states, (self.mlp(mixed), raw)

    def _attn_input_quant_dtype(self) -> torch.dtype | None:
        """FP8 dtype of the per-token GEMM that reads the attention input, if
        the attention hyper-connection should quantize it for that GEMM."""
        if self.layer_type == "linear_attention":
            proj = getattr(self.linear_attn, "in_proj_qkvz", None)
        else:
            proj = self.self_attn.qkv_proj
        if proj is not None and is_per_token_fp8_linear(proj):
            return proj.params_dtype
        return None

    def _apply_ple(self, hidden_states, input_ids):
        if not (self.may_take_region and takes_region(hidden_states.shape[0])):
            # Nothing records and every row is scheduled: the stateful PLE
            # on these tensors, as `_ple_region` would run it.
            ple_metadata = get_forward_context().attn_metadata.ple_metadata
            if ple_metadata is not None:
                return hidden_states + self.ple.forward_with_state(
                    hidden_states, input_ids, ple_metadata
                )
        return hidden_states + _ple_region(self, hidden_states, input_ids)

    def _ple_delta(self, hidden_states, input_ids):
        """The PLE contribution. It reads per-request starts and the n-gram /
        convolution state, so a token graph's eager region (`_ple_region`).
        A prefill padded to a token-graph bucket runs its scheduled rows,
        which lead the bucket (`live_ple_delta`)."""
        delta = live_ple_delta(self.ple, hidden_states, input_ids)
        if delta is not None:
            return delta
        starts = torch.tensor(
            [0, hidden_states.shape[0]], device=hidden_states.device, dtype=torch.int32
        )
        context = torch.full(
            (1, self.ple.short_conv_dilation - 1),
            self.ple.ple_embedding.eos_token_id,
            device=hidden_states.device,
            dtype=torch.int64,
        )
        return self.ple(hidden_states, input_ids, starts, context)

    def _forward_unfused(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None,
        sp: _SequenceParallel | None = None,
    ) -> torch.Tensor:
        """The MTP drafter's layer. With `sp` the streams are token-sharded as
        in `forward`."""
        if self.ple is not None:
            assert sp is None, "the PLE layer needs the full token range"
            ple_metadata = get_forward_context().attn_metadata.ple_metadata
            # `None` only on the warmup/profiling forwards that run before the
            # state pool exists; a served token always has metadata.
            if ple_metadata is not None:
                hidden_states = hidden_states + self.ple.forward_with_state(
                    hidden_states,
                    input_ids,
                    ple_metadata,
                )
            else:
                # Profile the real embedding, projections and convolution.
                # The production pool is not allocated yet: one synthetic
                # request provides the activation/workspace peak to budget.
                starts = torch.tensor(
                    [0, hidden_states.shape[0]],
                    device=hidden_states.device,
                    dtype=torch.int32,
                )
                context = torch.full(
                    (1, self.ple.short_conv_dilation - 1),
                    self.ple.ple_embedding.eos_token_id,
                    device=hidden_states.device,
                    dtype=torch.int64,
                )
                hidden_states = hidden_states + self.ple(
                    hidden_states,
                    input_ids,
                    starts,
                    context,
                )

        mixed, residual = self.attn_hyper_connection.mix(hidden_states)
        if sp is not None:
            mixed = sp.gather(mixed)
        if self.layer_type == "linear_attention":
            sub_output = self.linear_attn(mixed, rows=sp)
        else:
            sub_output = self.self_attn(positions, mixed, rows=sp)
        # With `sp` the sub-layer returns its output reduce-scattered.
        if sp is None and self.tp_size > 1:
            sub_output = tensor_model_parallel_all_reduce(sub_output)
        hidden_states = self.attn_hyper_connection.combine(sub_output, residual)

        mixed, residual = self.mlp_hyper_connection.mix(hidden_states)
        if sp is not None:
            moe_out = sp.scatter(self.mlp(sp.gather(mixed), reduce_results=False))
        else:
            # The MoE block owns its own all-reduce.
            moe_out = self.mlp(mixed)
        return self.mlp_hyper_connection.combine(moe_out, residual)


@token_graph(per_phase=True)
class Qwen4ExpModel(nn.Module):
    def __init__(
        self, atom_config: Config, prefix: str = "", quant_config=None
    ) -> None:
        super().__init__()
        config = atom_config.hf_config
        self.config = config
        self.hc_count = int(config.hc_count)
        self.return_hc_state = atom_config.speculative_config is not None

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size
        )
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix, layer_num=None: Qwen4ExpDecoderLayer(
                atom_config,
                layer_type=config.layer_types[extract_layer_index(prefix)],
                prefix=prefix,
                layer_num=layer_num,
                quant_config=quant_config,
                fused_hc=True,
                fuse_shared_expert=True,
            ),
            prefix=f"{prefix}.layers",
            layer_num_offset=0,
        )
        # PP is rejected before model construction. The final mixer only reduces
        # the residual streams; it has no block-injection projection.
        self.hyper_connection_mixer = Qwen4ExpHyperConnection(
            hidden_size=config.hidden_size,
            hc_count=config.hc_count,
            hc_lowrank=config.hc_lowrank,
            has_block_inject=False,
            eps=config.rms_norm_eps,
            prefix=maybe_prefix(prefix, "hyper_connection_mixer"),
        )
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], config.hidden_size * config.hc_count
        )
        # Sequence parallelism starts after the last PLE layer, whose causal
        # short convolution needs every token of the request; with no layer
        # after it there is nothing to shard.
        self.sp_start_layer = 1 + max(
            (
                i
                for i in range(self.start_layer, self.end_layer)
                if self.layers[i].ple is not None
            ),
            default=-1,
        )
        # SDMA reduce-scatter / all-gather for the sharded layers
        # (`sp_sdma.SdmaCollectives`), installed by the serving framework that
        # opts in; None keeps RCCL.
        self.sp_sdma = None

    def _sequence_parallel(self, num_tokens: int) -> _SequenceParallel | None:
        """Up to `HC_QUANT_ROWS_MAX` tokens the unsharded attention HC emits
        the FP8 projection input itself (`mix_fused_quant`; not the graph
        steps of up to `HC_MFMA_ROWS_MAX` tokens, which never shard); a sharded layer
        leaves that quantization to the projection, which the unsharded path
        only does above `HC_QUANT_ROWS_MAX`. Sharding only above it keeps the
        two paths on the same quantization, whatever the env threshold. With
        no layer after the last PLE layer there is nothing to shard."""
        if self.sp_start_layer >= self.end_layer or num_tokens <= HC_QUANT_ROWS_MAX:
            return None
        return _SequenceParallel.maybe(num_tokens, self.sp_sdma)

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds=None,
    ) -> torch.Tensor:
        """Replicate the input into HC residual streams, then run the blocks."""
        if intermediate_tensors is not None:
            raise ValueError("Qwen3.8-Flash-Next does not support pipeline parallelism")
        hidden_states = (
            inputs_embeds
            if inputs_embeds is not None
            else self.get_input_embeddings(input_ids)
        ).repeat(1, self.hc_count)

        sp = self._sequence_parallel(hidden_states.shape[0])
        pending = None
        for idx in range(self.start_layer, self.end_layer):
            if sp is not None and idx == self.sp_start_layer:
                hidden_states = sp.shard(hidden_states)
                if pending is not None:
                    pending = (sp.shard(pending[0]), sp.shard(pending[1]))
            hidden_states, pending = self.layers[idx](
                positions,
                hidden_states,
                input_ids,
                pending,
                sp if sp is not None and idx >= self.sp_start_layer else None,
            )
        if sp is not None:
            pending = sp.resolve(pending)
        if self.return_hc_state:
            hidden_states = self.hyper_connection_mixer.apply_pending(
                hidden_states, pending
            )
            if sp is not None:
                hidden_states = sp.gather(hidden_states)
            return hidden_states.view(-1, self.hc_count, self.config.hidden_size)
        mixed, _ = self.hyper_connection_mixer.mix_fused(hidden_states, pending)
        return sp.gather(mixed) if sp is not None else mixed


class Qwen4ExpForConditionalGeneration(nn.Module):
    """Qwen3.8-Flash-Next target model; MTP weights belong to the separate drafter.

    The vision tower is only built when the engine was given a multimodal
    config, so a text-only deployment neither allocates its 0.9 GB nor pays
    for the mRoPE position cache the QSA side caches would then need.
    """

    # `in_proj_qkv` / `in_proj_z` / `in_proj_a` / `in_proj_b` and the separate
    # `q_proj` / `k_proj` / `v_proj` all land on parameters of the same name or
    # on a packed one, so only the MoE and the model prefix need rewriting.
    weights_mapping: ClassVar[dict[str, str]] = {
        "model.language_model.": "model.",
        "model.visual.": "visual.",
        ".mlp.experts.gate_up_proj": ".mlp.experts.w13_weight",
        ".mlp.experts.down_proj": ".mlp.experts.w2_weight",
    }
    # Keys are dot-anchored because the QSA indexer's `index_qk_proj` contains
    # a bare "k_proj" and would otherwise be rewritten into a parameter that
    # does not exist -- a silently dropped weight rather than an error.
    # N-gram shard mappings are derived per instance from the checkpoint config.
    packed_modules_mapping: ClassVar[dict] = {
        ".q_proj": (".qkv_proj", "q"),
        ".k_proj": (".qkv_proj", "k"),
        ".v_proj": (".qkv_proj", "v"),
        ".gate_proj": (".gate_up_proj", 0),
        ".up_proj": (".gate_up_proj", 1),
        "shared_expert_gate": ("gate", 1),
        ".gate.": (".gate.", 0),
    }
    # `model.visual.` is added at construction time when the tower is absent.
    skip_weight_prefixes: ClassVar[list[str]] = [
        "mtp.",
    ]
    # The shared expert stays a standalone module: the routed experts arrive
    # as one stacked tensor with no slot to fuse it into.
    disable_fused_shared_loading: ClassVar[bool] = True

    @staticmethod
    def get_mrope_input_positions(
        atom_config: Config,
        input_tokens: list[int],
        multimodal_data: dict,
    ) -> tuple[np.ndarray | None, int]:
        """Per-request T/H/W positions for an image or video prompt.

        Qwen3.8-Flash-Next's vision token ids and spatial merge match Qwen3.5's, so the
        shared builder produces the same layout.
        """
        multimodal_config = atom_config.multimodal_config
        if multimodal_config is None or not any(
            key in multimodal_data for key in ("image_grid_thw", "video_grid_thw")
        ):
            return None, 0
        vision_config = getattr(multimodal_config, "vision_config", None)
        if vision_config is None:
            return None, 0
        from atom.models.qwen3_5 import build_qwen3_5_mrope_input_positions

        return build_qwen3_5_mrope_input_positions(
            input_tokens,
            multimodal_data.get("image_grid_thw"),
            multimodal_data.get("video_grid_thw"),
            image_token_id=int(getattr(multimodal_config, "image_token_id", 248056)),
            video_token_id=int(getattr(multimodal_config, "video_token_id", 248057)),
            vision_start_token_id=int(
                getattr(multimodal_config, "vision_start_token_id", 248053)
            ),
            vision_end_token_id=int(
                getattr(multimodal_config, "vision_end_token_id", 248054)
            ),
            spatial_merge_size=int(getattr(vision_config, "spatial_merge_size", 2)),
        )

    def __init__(self, atom_config: Config, prefix: str = "") -> None:
        super().__init__()
        from atom.model_ops.attentions.qwen4_exp_attn import Qwen4ExpBackend

        # These constraints follow the model's forward signature and kernels,
        # not a blacklist of untested serving modes in the shared Config.
        if atom_config.pipeline_parallel_size > 1:
            raise ValueError("Qwen3.8-Flash-Next does not support pipeline parallelism")
        # At DP, TP, SP and PCP 1 its prefills replay token graphs under the
        # default FULL mode (`Qwen4ExpMetadataBuilder.supports_token_graph`);
        # a decode at a captured batch size replays its whole-forward graph.
        # Recording the decode as token graphs too (TR_HYBRID) is not
        # measured.
        mode = atom_config.compilation_config.cudagraph_mode
        if not atom_config.enforce_eager and mode is not None and mode.uses_tr_hybrid():
            raise ValueError("Qwen3.8-Flash-Next has no TR_HYBRID graph support")
        if atom_config.torch_dtype != torch.bfloat16:
            raise ValueError("Qwen3.8-Flash-Next requires BF16 activations")
        if atom_config.hf_config.output_gate_type != "sigmoid":
            raise ValueError("Qwen3.8-Flash-Next requires output_gate_type=sigmoid")
        Qwen4ExpBackend.validate_config(atom_config)
        config = atom_config.hf_config
        self.config = config
        self.extra_output_dims = (
            (int(config.hc_count),)
            if atom_config.speculative_config is not None
            else ()
        )
        self.packed_modules_mapping = qwen4_exp_packed_modules_mapping(
            self.packed_modules_mapping, int(config.split_ngram_parts)
        )
        self.atom_config = atom_config
        self.quant_config = (
            _Qwen4ExpQuantizationConfig(atom_config.quant_config)
            if atom_config.quant_config is not None
            else None
        )
        multimodal_config = atom_config.multimodal_config
        if multimodal_config is not None:
            from atom.models.qwen3_5_vl import Qwen3VisionTransformer

            self.visual = Qwen3VisionTransformer(
                multimodal_config.vision_config,
                norm_eps=float(getattr(config, "rms_norm_eps", 1e-6)),
            )
            self.image_token_id = int(
                getattr(multimodal_config, "image_token_id", 248056)
            )
            self.video_token_id = int(
                getattr(multimodal_config, "video_token_id", 248057)
            )
        else:
            self.visual = None
            self.skip_weight_prefixes = [*self.skip_weight_prefixes, "model.visual."]
        self.model = Qwen4ExpModel(
            atom_config=atom_config,
            prefix=maybe_prefix(prefix, "model"),
            quant_config=self.quant_config,
        )
        self.fused_shared_experts = int(
            any(
                getattr(m, "fuse_shared", False)
                for m in self.model.modules()
                if isinstance(m, Qwen4ExpSparseMoeBlock)
            )
        )
        self.disable_fused_shared_loading = not self.fused_shared_experts
        for module in self.model.modules():
            if isinstance(module, Qwen4ExpLinearAttention):
                for source, (target, shard) in module.packed_modules_mapping.items():
                    self.packed_modules_mapping[module.prefix + source] = (
                        module.prefix + target,
                        shard,
                    )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            org_num_embeddings=config.vocab_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        # with extra output dims the logits mix the hc streams first
        self.lm_head.logits_are_head = not self.extra_output_dims
        if getattr(config, "tie_word_embeddings", False):
            self.lm_head.weight = self.model.embed_tokens.weight
        self.embed_tokens = self.model.embed_tokens
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.get_input_embeddings(input_ids)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def get_vision_embeddings(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor
    ) -> torch.Tensor:
        if self.visual is None:
            raise RuntimeError("this engine was built without a vision tower")
        return self.visual(pixel_values, grid_thw)

    def merge_multimodal_embeddings(
        self,
        input_ids: torch.Tensor,
        inputs_embeds: torch.Tensor,
        vision_embeds: torch.Tensor,
    ) -> torch.Tensor:
        mask = (input_ids == self.image_token_id) | (input_ids == self.video_token_id)
        num_slots = int(mask.sum())
        if num_slots != vision_embeds.shape[0]:
            # A bare `inputs_embeds[mask] = ...` reports this as an opaque
            # broadcast error. Say which side is short: the encoder produced
            # one row per merged patch, so a mismatch means the prompt's
            # placeholder run and the image grid disagree.
            raise ValueError(
                f"vision embeddings ({vision_embeds.shape[0]}) do not match the "
                f"{num_slots} image/video placeholder tokens in this forward "
                f"({input_ids.numel()} tokens total). The encoder runs over the "
                "whole prompt, so this also fires if a multimodal prefill was "
                "chunked."
            )
        inputs_embeds[mask] = vision_embeds.to(inputs_embeds.dtype)
        return inputs_embeds

    def forward(
        self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None
    ):
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor):
        if self.extra_output_dims:
            hidden_states, _ = self.model.hyper_connection_mixer.mix(
                hidden_states.flatten(1)
            )
        return self.lm_head(hidden_states)

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        """Route `experts.N.{gate,up,down}_proj.*` onto the fused parameters.

        The released FP8 checkpoint names experts individually; the internal
        BF16 one stacks them, and those names simply never match an entry here
        and fall through to the stacked loader instead. Declaring the mapping
        therefore serves both layouts, and it covers the FP8 `weight_scale`
        tensors too, since they share the projection's name.
        """
        return FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=int(self.config.num_experts) + self.fused_shared_experts,
        )


@eager_region()
def _ple_region(layer, hidden_states, input_ids):
    """`Qwen4ExpDecoderLayer._ple_delta` as one break in a recorded forward."""
    return layer._ple_delta(hidden_states, input_ids)
