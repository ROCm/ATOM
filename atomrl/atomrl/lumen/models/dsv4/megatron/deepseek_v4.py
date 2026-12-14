# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DeepSeek-V4 attention with Lumen linear/norm (no Transformer Engine)."""

from __future__ import annotations

import copy

import einops
import torch
from megatron.core.dist_checkpointing.mapping import ShardedStateDict
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.mappings import (
    gather_from_sequence_parallel_region,
    scatter_to_sequence_parallel_region,
)
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.utils import make_sharded_tensors_for_checkpoint
from torch import nn

from atomrl.lumen.models.dsv4.megatron.indexer_replay import IndexerReplay
from atomrl.lumen.models.dsv4.megatron.indexer_training import (
    attach_indexer_loss,
    dsv4_indexer_loss,
)
from atomrl.lumen.models.dsv4.megatron.layers import (
    LumenColumnParallelLinear,
    LumenDuplicatedLinear,
    LumenNorm,
    LumenRowParallelLinear,
)
from atomrl.lumen.models.dsv4.megatron.v4_indexer import V4Indexer
from atomrl.lumen.models.dsv4.ops.compressor import DeepSeekV4Compressor
from atomrl.lumen.ops.dsv4 import (
    all_gather_cp,
    apply_rotary_emb,
    fake_quant_groups,
    fake_quant_kv_latent,
    fake_quant_weight_blockwise,
    get_compress_topk_idxs_cp,
    get_freqs_cis_for_cp,
    get_q_positions_for_cp,
    get_window_topk_idxs_cp,
    wrapped_precompute_freqs_cis,
)
from atomrl.lumen.ops.dsv4.packed import (
    dsv4_packed_layout,
    packed_compress_topk_idxs,
    packed_window_topk_idxs,
)
from atomrl.lumen.ops.dsv4.sparse_mla import get_sparse_attn_fn

_sparse_attn_fn = get_sparse_attn_fn()


def _allreduce_kv_grad_fp32(tensor: torch.Tensor, group) -> torch.Tensor:
    """Forward identity; all-reduce ``dkv`` in fp32 over ``group``.

    ROCm Megatron's ``copy_to_tensor_model_parallel_region`` has no
    ``all_reduce_grad_fp32`` argument, so this matches Miles' fp32 dkv reduce.
    """

    class _AllReduceKvGradFp32(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            ctx.group = group
            return x

        @staticmethod
        def backward(ctx, grad):
            if grad is None:
                return None
            g = grad.contiguous().float()
            torch.distributed.all_reduce(g, group=ctx.group)
            return g.to(dtype=grad.dtype)

    return _AllReduceKvGradFp32.apply(tensor)


def _enable_deepseek_v4_tf32():
    torch.backends.cuda.matmul.allow_tf32 = True


class DeepSeekV4Attention(MegatronModule):
    """DSV4 sparse MLA attention — Lumen linear/norm, aiter/tilelang kernels."""

    def __init__(
        self,
        config: TransformerConfig,
        submodules=None,
        layer_number: int = 1,
        attn_mask_type=None,
        attention_type: str | None = None,
        cp_comm_type: str | None = None,
        pg_collection=None,
        is_mtp_layer: bool = False,
    ):
        _enable_deepseek_v4_tf32()
        super().__init__(config=config)

        if pg_collection is None:
            pg_collection = ProcessGroupCollection.use_mpu_process_groups(
                required_pgs=["tp"]
            )
        else:
            assert hasattr(pg_collection, "tp")
        self.pg_collection = pg_collection
        self.tp_group = self.pg_collection.tp
        self.cp_group = pg_collection.cp if hasattr(pg_collection, "cp") else None
        self.cp_size = self.cp_group.size() if self.cp_group else 1

        # MTP layers are numbered from 1 within the MTP block; the checkpoint's per-layer
        # lists (compress_ratios) put them after the decoder layers.
        layer_id = layer_number - 1 + (config.num_layers if is_mtp_layer else 0)
        del layer_number

        self.layer_id = layer_id
        self.dim = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.n_local_heads = self.n_heads // config.tensor_model_parallel_size
        self.q_lora_rank = config.q_lora_rank
        self.o_lora_rank = config.dsv4_o_lora_rank
        self.head_dim = config.kv_lora_rank
        self.rope_head_dim = config.qk_pos_emb_head_dim
        self.nope_head_dim = self.head_dim - self.rope_head_dim
        self.n_groups = config.dsv4_o_groups
        self.n_local_groups = self.n_groups // config.tensor_model_parallel_size
        self.window_size = config.dsv4_window_size
        self.compress_ratio = (
            config.dsv4_compress_ratios[layer_id] if config.dsv4_compress_ratios else 0
        )
        self.eps = config.layernorm_epsilon
        self.use_fp8_qat = getattr(config, "lumen_dsv4_linear_fp8", False)
        self.sample_isolation = getattr(config, "dsv4_sample_isolation", False)
        self.csa_mode = getattr(config, "dsv4_csa_mode", "sparse")
        self.indexer_loss_coeff = float(
            getattr(config, "dsa_indexer_loss_coeff", None) or 0.0
        )
        self.indexer_replay = getattr(config, "dsv4_indexer_replay", False)

        assert self.o_lora_rank == 1024
        assert self.head_dim == 512
        assert self.rope_head_dim == 64
        assert self.nope_head_dim == 448
        assert self.window_size == 128

        config_no_sp = copy.copy(config)
        config_no_sp.sequence_parallel = False

        self.attn_sink = nn.Parameter(
            torch.zeros(self.n_local_heads, dtype=torch.float32)
        )
        self.attn_sink._keep_fp32 = True
        self.attn_sink.tensor_model_parallel = True
        self.attn_sink.partition_dim = 0
        self.attn_sink.partition_stride = 1

        self.wq_a = LumenDuplicatedLinear(
            self.dim,
            self.q_lora_rank,
            config=config,
            init_method=config.init_method,
            bias=False,
            skip_bias_add=False,
            skip_weight_param_allocation=False,
            parallel_mode="duplicated",
        )
        self.q_norm = LumenNorm(config_no_sp, self.q_lora_rank, eps=self.eps)
        self.wq_b = LumenColumnParallelLinear(
            self.q_lora_rank,
            self.n_heads * self.head_dim,
            config=config_no_sp,
            init_method=config.init_method,
            bias=False,
            gather_output=False,
            skip_bias_add=False,
            is_expert=False,
            tp_group=self.tp_group,
        )
        self.wkv = LumenDuplicatedLinear(
            self.dim,
            self.head_dim,
            config=config,
            init_method=config.init_method,
            bias=False,
            skip_bias_add=False,
            skip_weight_param_allocation=False,
            parallel_mode="duplicated",
        )
        self.kv_norm = LumenNorm(config_no_sp, self.head_dim, eps=self.eps)

        for p in list(self.wq_a.parameters()) + list(self.wkv.parameters()):
            p.sequence_parallel = False

        self.wo_a = LumenColumnParallelLinear(
            self.n_heads * self.head_dim // self.n_groups,
            self.n_groups * self.o_lora_rank,
            config=config_no_sp,
            init_method=config.init_method,
            bias=False,
            gather_output=False,
            skip_bias_add=False,
            is_expert=False,
            tp_group=self.tp_group,
        )
        self.wo_b = LumenRowParallelLinear(
            self.n_groups * self.o_lora_rank,
            self.dim,
            config=config_no_sp,
            init_method=config.init_method,
            bias=False,
            input_is_parallel=True,
            skip_bias_add=False,
            is_expert=False,
            tp_group=self.tp_group,
        )
        self.softmax_scale = self.head_dim**-0.5
        self.sequence_parallel = config.sequence_parallel

        self.indexer = None
        if self.compress_ratio:
            self.compressor = DeepSeekV4Compressor(
                config=config,
                head_dim=self.head_dim,
                compress_ratio=self.compress_ratio,
                rotate=False,
                cp_group=self.cp_group,
            )
            if self.compress_ratio == 4:
                self.indexer = V4Indexer(config=config, pg_collection=pg_collection)
            else:
                self.indexer = None

    def sharded_state_dict(
        self,
        prefix: str = "",
        sharded_offsets: tuple = (),
        metadata: dict | None = None,
    ) -> ShardedStateDict:
        ans = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        ans.update(
            make_sharded_tensors_for_checkpoint(
                state_dict={"attn_sink": self.attn_sink},
                prefix=prefix,
                tensor_parallel_layers_axis_map={"attn_sink": 0},
                sharded_offsets=sharded_offsets,
                tp_group=self.tp_group,
                dp_cp_group=metadata["dp_cp_group"],
            )
        )
        return ans

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask=None,
        inference_context=None,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        rotary_pos_cos_sin=None,
        attention_bias=None,
        packed_seq_params=None,
        sequence_len_offset=None,
    ) -> torch.Tensor:
        if self.sequence_parallel:
            hidden_states = gather_from_sequence_parallel_region(
                hidden_states, tensor_parallel_output_grad=False, group=self.tp_group
            )

        x = einops.rearrange(hidden_states, "s b d -> b s d")

        bsz, seqlen_local, _ = x.size()
        layout = dsv4_packed_layout(
            packed_seq_params, seqlen_local * self.cp_size, x.device
        )
        if layout is not None:
            self._check_packed(bsz)
        rope_base = (
            self.config.dsv4_compress_rope_theta
            if self.compress_ratio
            else self.config.rotary_base
        )
        freqs_cis = wrapped_precompute_freqs_cis(
            self.config,
            self.rope_head_dim,
            rope_base,
            not self.compress_ratio,
            seqlen_local * self.cp_size,
            x.device,
        )
        if layout is None:
            freqs_cis = get_freqs_cis_for_cp(
                freqs_cis, seqlen_local, self.cp_size, self.cp_group
            )
        else:
            freqs_cis = freqs_cis[layout.positions]
        win = self.window_size
        ratio = self.compress_ratio
        rd = self.rope_head_dim

        q_after_wq_a = self.wq_a(x)[0]
        qr = q = self.q_norm(q_after_wq_a)
        q_after_wq_b = self.wq_b(q)[0]
        q = q_after_wq_b.unflatten(-1, (self.n_local_heads, self.head_dim))
        q_fp32 = q.float()
        q = (
            q_fp32 * torch.rsqrt(q_fp32.square().mean(-1, keepdim=True) + self.eps)
        ).to(q.dtype)
        q = q.clone()
        apply_rotary_emb(q[..., -rd:], freqs_cis)
        if self.use_fp8_qat:
            # ATOM's FP8-KV attention kernels take an FP8 query too.
            q = fake_quant_kv_latent(q, rd)

        kv_after_wkv = self.wkv(x)[0]
        kv_vanilla = self.kv_norm(kv_after_wkv)
        kv_vanilla = kv_vanilla.clone()
        apply_rotary_emb(kv_vanilla[..., -rd:], freqs_cis)
        if self.use_fp8_qat:
            # Only the NoPE channels are rounded, so this commutes with the RoPE above.
            kv_vanilla = fake_quant_kv_latent(kv_vanilla, rd)

        seqlen_global = seqlen_local * self.cp_size
        if layout is None:
            q_positions = get_q_positions_for_cp(
                seqlen_local,
                cp_size=self.cp_size,
                cp_group=self.cp_group,
                device=x.device,
            )
            topk_idxs = get_window_topk_idxs_cp(
                q_positions, window_size=win, cp_size=self.cp_size, bsz=bsz
            )
        else:
            q_positions = layout.positions
            topk_idxs = packed_window_topk_idxs(layout, win)

        index_scores = None
        has_rows = bool(ratio) and (layout is None or layout.rows(ratio).num_rows > 0)
        indexer_kl = (
            self.indexer is not None
            and has_rows
            and self.indexer_loss_coeff > 0
            and self.training
        )
        indexer_kl = indexer_kl and torch.is_grad_enabled()
        if self.compress_ratio:
            kv_compress_offset = seqlen_global
            x_sbd = einops.rearrange(x, "b s d -> s b d")
            qr_sbd = einops.rearrange(qr, "b s d -> s b d")
            if indexer_kl:
                # The indexer is trained by the KL only, the main model by the LM loss only.
                indexer_topk_idxs, index_scores = self.indexer(
                    x_sbd.detach(),
                    qr_sbd.detach(),
                    sp_inputs_already_gathered=True,
                    with_scores=True,
                    layout=layout,
                )
            if self.indexer is None or self.csa_mode != "sparse" or not has_rows:
                # Every visible compressed row (C128 layers; C4 layers in dense and warmup).
                if layout is None:
                    compress_topk_idxs = get_compress_topk_idxs_cp(
                        q_positions, ratio=ratio, cp_size=self.cp_size, bsz=bsz
                    )
                else:
                    compress_topk_idxs = packed_compress_topk_idxs(
                        layout, ratio, kv_compress_offset
                    )
            else:
                replayed = None
                if self.indexer_replay:
                    replayed = IndexerReplay.reuse(
                        self.layer_id, self.training, (bsz, seqlen_local), x.device
                    )
                if replayed is not None:
                    # The rows an earlier forward of this sample selected; the KL of a
                    # recomputation still scores them with the indexer above.
                    compress_topk_idxs = replayed
                elif indexer_kl:
                    compress_topk_idxs = indexer_topk_idxs
                elif isinstance(self.indexer, V4Indexer):
                    compress_topk_idxs = self.indexer(
                        x_sbd, qr_sbd, sp_inputs_already_gathered=True, layout=layout
                    )
                else:
                    if self.sequence_parallel:
                        x_sbd = scatter_to_sequence_parallel_region(
                            x_sbd, group=self.tp_group
                        )
                        qr_sbd = scatter_to_sequence_parallel_region(
                            qr_sbd, group=self.tp_group
                        )
                    indexer_mask = self._compute_indexer_mask(
                        q_positions=q_positions, seqlen_global=seqlen_global
                    )
                    compress_topk_idxs = self.indexer(
                        x_sbd, qr_sbd, mask=indexer_mask, packed_seq_params=None
                    )
                if self.indexer_replay and replayed is None:
                    IndexerReplay.keep(self.layer_id, self.training, compress_topk_idxs)
                if layout is None:
                    q_first_invalid_group = (q_positions + 1).unsqueeze(1) // ratio
                    q_first_group = 0
                else:
                    q_first_invalid_group = layout.rows(ratio).token_end.unsqueeze(1)
                    q_first_group = layout.rows(ratio).token_start.unsqueeze(1)
                topk_idx_mask = (compress_topk_idxs >= q_first_invalid_group) | (
                    compress_topk_idxs < q_first_group
                )
                compress_topk_idxs = torch.where(
                    topk_idx_mask, -1, compress_topk_idxs + kv_compress_offset
                )
            topk_idxs = torch.cat([topk_idxs, compress_topk_idxs], dim=-1)
        topk_idxs = topk_idxs.int()

        kv_compress = None
        if self.compress_ratio:
            x_sbd = einops.rearrange(x, "b s d -> s b d")
            kv_compress_sbd = self.compressor(x_sbd, layout=layout)
            if kv_compress_sbd is not None:
                kv_compress = einops.rearrange(kv_compress_sbd, "s b d -> b s d")

        attn_sink = self.attn_sink
        if attn_sink.dtype != torch.float32:
            attn_sink = attn_sink.float()

        if self.cp_size > 1:
            kv_vanilla = all_gather_cp(kv_vanilla, dim=1, cp_group=self.cp_group)
            if kv_compress is not None:
                kv_compress = all_gather_cp(kv_compress, dim=1, cp_group=self.cp_group)

        if kv_compress is not None:
            kv = torch.cat([kv_vanilla, kv_compress], dim=1)
            assert kv_compress_offset == kv_vanilla.size(1)
        else:
            kv = kv_vanilla

        kv = _allreduce_kv_grad_fp32(kv, self.tp_group)

        if indexer_kl:
            o, lse = _sparse_attn_fn(
                q, kv, attn_sink, topk_idxs, self.softmax_scale, return_lse=True
            )
            kl, coverage = dsv4_indexer_loss(
                q=q,
                kv_compress=kv_compress,
                lse=lse,
                scale=self.softmax_scale,
                index_scores=index_scores,
                compress_topk_idxs=compress_topk_idxs,
                offset=kv_compress_offset,
                q_positions=q_positions,
                coverage_topk=(
                    self.indexer.index_topk if self.csa_mode == "warmup" else None
                ),
            )
        else:
            o = _sparse_attn_fn(q, kv, attn_sink, topk_idxs, self.softmax_scale)

        apply_rotary_emb(o[..., -rd:], freqs_cis, inverse=True)

        o = o.view(bsz, seqlen_local, self.n_local_groups, -1)
        if self.use_fp8_qat:
            # ATOM runs wo_a as an FP8 GEMM, its input quantized per weight block column.
            o = fake_quant_groups(o)
        wo_a = self.wo_a.weight
        if self.use_fp8_qat:
            wo_a = fake_quant_weight_blockwise(wo_a, pow2_scale=True)
        wo_a = wo_a.view(self.n_local_groups, self.o_lora_rank, -1)
        o = torch.einsum("bsgd,grd->bsgr", o, wo_a)
        x, _ = self.wo_b(o.flatten(2))

        output = einops.rearrange(x, "b s d -> s b d")
        if indexer_kl:
            output = attach_indexer_loss(
                output, kl, self.indexer_loss_coeff, self.layer_id, coverage
            )

        if self.sequence_parallel:
            output = scatter_to_sequence_parallel_region(output, group=self.tp_group)

        return output, None

    def _check_packed(self, bsz: int) -> None:
        if not self.sample_isolation:
            raise ValueError(
                "DSV4 got several packed samples but sample isolation is off (config.dsv4_sample_isolation); "
                "they would attend to each other"
            )
        if self.cp_size > 1:
            raise ValueError(
                "DSV4 sample isolation does not support context parallelism"
            )
        if bsz != 1:
            raise ValueError(
                f"DSV4 sample isolation packs the samples into one sequence; got batch {bsz}"
            )

    def _compute_indexer_mask(
        self, *, q_positions: torch.Tensor, seqlen_global: int
    ) -> torch.Tensor:
        ratio = 4
        device = q_positions.device
        k_group_idx = torch.arange(seqlen_global // ratio, device=device).unsqueeze(0)
        q_first_invalid_group = (q_positions.unsqueeze(1) + 1) // ratio
        invalid_mask = k_group_idx >= q_first_invalid_group
        return torch.where(invalid_mask, float("-inf"), 0.0)


def _dsv4_attention_module_spec(config, backend=None):
    return ModuleSpec(
        module=DeepSeekV4Attention,
        submodules=None,
        metainfo={"fuse_input_layernorm": False},
    )


def patch_dsv4_megatron_bootstrap() -> None:
    """One-time Megatron core init shims for the DSV4 spec path."""
    if getattr(patch_dsv4_megatron_bootstrap, "_done", False):
        return

    import megatron.core.utils as mu
    from packaging.version import Version as PkgVersion

    def _is_te_min_version(version, check_equality=True):
        te_v = mu.get_te_version()
        if te_v is None:
            return False
        if check_equality:
            return te_v >= PkgVersion(version)
        return te_v > PkgVersion(version)

    mu.is_te_min_version = _is_te_min_version
    import megatron.core.optimizer.optimizer_config as oc

    oc.is_te_min_version = _is_te_min_version

    from megatron.core.transformer.moe import moe_utils

    if not getattr(moe_utils, "HAVE_TE", False):
        moe_utils.te_general_gemm = None

    from megatron.core import jit

    jit.disable_jit_fuser()

    patch_dsv4_megatron_bootstrap._done = True


def get_dsv4_spec(args, config, vp_stage):
    """Megatron custom spec hook (Lumen linear/norm for attention + MoE/MLP).

    Usage::

        --spec atomrl.lumen.models.dsv4.megatron.spec get_dsv4_spec
    """
    from atomrl.lumen.patches.builders import apply_config_build, apply_model_build
    from atomrl.lumen.patches.builders.dsv4 import build_dsv4_transformer_block_spec

    apply_config_build(config, args, tags={"dsv4", "spec"})
    apply_model_build(config=config, args=args, tags={"dsv4", "spec"})
    return build_dsv4_transformer_block_spec(config, vp_stage)
