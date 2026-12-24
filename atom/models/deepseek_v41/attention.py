# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CSA2 model projections; cache storage and sparse kernels have separate owners."""

import functools
import logging
import os

import torch
from aiter import QuantType
from aiter.dist.parallel_state import get_tp_group
from aiter.ops.batched_gemm_op_a8w8 import batched_gemm_a8w8_mxscale_bpreshuffle

try:
    from aiter.ops.batched_gemm_op_a8w8 import (
        batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant,
        batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant_supported,
    )
except ImportError:
    # An aiter without the fused epilogue must still import. supported()
    # cannot run in that case, so the unfused bf16 GEMM + quantize_fp8 path
    # stays selected.
    batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant = None
    batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant_supported = None
from aiter.ops.inverse_rope_group_quant import inverse_rope_group_quant
from torch import nn

from atom.model_ops.attentions.deepseek_v41.a8w4_attention import (
    supports_a8w4_attention,
    supports_fused_a8w4_attention,
)
from atom.model_ops.attentions.deepseek_v41.fp8_attention import (
    _split as _split_kv_planes,
    fused_a8w4_attention,
    fused_attention_available,
    fused_sparse_attn_v41_paged_2src,
    sparse_attn_v41_paged_2src,
    sparse_attn_v41_paged_2src_bf16,
)
from atom.model_ops.attentions.deepseek_v41.packed_attention import (
    packed_decode,
    packed_prefill,
)
from atom.model_ops.attentions.deepseek_v41.score_planner import score_layout
from atom.model_ops.blockscale_kernels.quantization import AMAX_FLOOR_VALUE, FP8_DTYPE
from atom.model_ops.deepseek_v41.compressor import Compressor
from atom.model_ops.deepseek_v41.paged_scoring import (
    quantize_query_fp4,
    score_topk_paged,
    score_topk_quantized,
)
from atom.model_ops.fp4_mqa_ragged_metadata import Fp4MqaRaggedMetadata
from atom.model_ops.indexer.layout import _MAX_FUSED_PROJECT_ROWS, NATURAL
from atom.model_ops.indexer.query import project_query_fp4
from atom.model_ops.layernorm import (
    DualRMSNormBF16,
    DualRMSNormMXFP8,
    DualRMSNormPerToken,
    RMSNorm,
)
from atom.model_ops.linear import (
    ColumnParallelLinear,
    MergedReplicatedLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from atom.model_ops.utils import atom_parameter
from atom.model_ops.v4_kernels import sparse_attn_v4_paged_2src
from atom.utils import envs, forward_context
from atom.utils.region_graph import _recorder, eager_region, forks, join_stream

try:
    from aiter.ops.dsv41_attn_mono import (
        BUCKET_SET as _ATTN_MONO_BUCKETS,
        IOD_BUCKET_SET as _ATTN_MONO_IOD_BUCKETS,
        QKV_Q_BUCKET_SET as _QKV_Q_MONO_BUCKETS,
        RING_CONST as _ATTN_MONO_RING_CONST,
        WO_AB_BUCKET_SET as _WO_AB_MONO_BUCKETS,
        enabled as _attn_mono_enabled,
        sandwich_iod_enabled as _sandwich_iod_enabled,
        try_attn_mono as _try_attn_mono,
        try_qkv_q_iod_mono as _try_qkv_q_iod_mono,
        try_wo_ab_iod_mono as _try_wo_ab_iod_mono,
    )
except ModuleNotFoundError as _attn_mono_exc:
    if _attn_mono_exc.name != "aiter.ops.dsv41_attn_mono":
        raise
    _ATTN_MONO_BUCKETS = frozenset()
    _ATTN_MONO_IOD_BUCKETS = frozenset()
    _QKV_Q_MONO_BUCKETS = frozenset()
    _WO_AB_MONO_BUCKETS = frozenset()
    _ATTN_MONO_RING_CONST = 133
    _attn_mono_enabled = None
    _sandwich_iod_enabled = None
    _try_attn_mono = None
    _try_qkv_q_iod_mono = None
    _try_wo_ab_iod_mono = None

try:
    from aiter.ops.flydsl.dep4 import active as _dep4_active
except ModuleNotFoundError:
    _dep4_active = None


class _AttnMonoQProbe:
    __slots__ = ("shape", "dtype", "device")

    def __init__(self, shape: tuple[int, ...], device: torch.device) -> None:
        self.shape = shape
        self.dtype = torch.bfloat16
        self.device = device


def _tr_hybrid_configured(ctx=None) -> bool:
    if ctx is None:
        ctx = forward_context.get_forward_context()
    if getattr(ctx, "tr_graph", None) is not None:
        return True
    atom_cfg = getattr(ctx, "atom_config", None)
    if atom_cfg is not None and not getattr(atom_cfg, "enforce_eager", False):
        cg_mode = getattr(
            getattr(atom_cfg, "compilation_config", None), "cudagraph_mode", None
        )
        if (
            cg_mode is not None
            and hasattr(cg_mode, "uses_tr_hybrid")
            and cg_mode.uses_tr_hybrid()
        ):
            return True
    return False


def _try_decode_qkv_q_mono_for(
    layer, hidden, hidden_scale, cache, step, rope, queries, hidden_fp8
):
    """3-op front fusion (`wqkv_a + dual_rmsnorm_fused_kv_ring + wq_b_iod4_s102`) for `rows in {144..384}`."""
    if (
        _try_qkv_q_iod_mono is None
        or _sandwich_iod_enabled is None
        or not _sandwich_iod_enabled()
        or _dep4_active is None
        or not _dep4_active()
        or torch.compiler.is_compiling()
        or _recorder() is not None
        or type(layer) is not Attention
        or layer.compressor is not None
        or layer.indexer is not None
        or queries is not None
        or hidden_scale is None
        or not getattr(step, "decode", False)
        or not getattr(step, "requests", None)
        or not getattr(cache, "packed", False)
        or not getattr(cache, "window_fp8", False)
        or envs.ATOM_DSV41_A8W4_ATTN == "off"
        or (layer.heads, layer.head_dim, layer.groups, layer.o_rank)
        != (64, 512, 8, 1024)
        or getattr(layer.wo_b, "tp_size", 1) != 1
        or not layer._fuse_woa_quant
        or getattr(layer.wqkv_a, "runs_bf16", False)
        or getattr(layer.wq_b, "runs_bf16", False)
        or getattr(layer.wo_a, "runs_bf16", False)
        or getattr(layer.wo_b, "runs_bf16", False)
        or getattr(layer.wqkv_a, "bias", None) is not None
        or getattr(layer.wq_b, "bias", None) is not None
        or not isinstance(layer.qk_norm, DualRMSNormMXFP8)
        or getattr(rope, "rope_dim", None) != 64
    ):
        return None

    from atom.utils.tbo.ubatching import tbo_active

    if tbo_active():
        return None
    ctx = forward_context.get_forward_context()
    if _tr_hybrid_configured(ctx):
        return None
    fwd = getattr(ctx, "context", None)
    if fwd is not None and (
        getattr(fwd, "is_prefill", False) or getattr(fwd, "is_draft", False)
    ):
        return None
    meta = getattr(ctx, "attn_metadata", None)
    if meta is not None and getattr(meta, "image_mask", None) is not None:
        return None
    if int(getattr(step, "max_q_len", 6)) != 6:
        return None

    x_src = hidden if hidden_fp8 is None else hidden_fp8
    if not isinstance(x_src, torch.Tensor) or x_src.dtype != FP8_DTYPE:
        return None
    leading_shape = tuple(hidden.shape[:-1])
    rows = hidden.shape[:-1].numel()
    if (
        rows not in _QKV_Q_MONO_BUCKETS
        or int(getattr(step, "running_tokens", -1)) != rows
    ):
        return None

    window = cache.geometry.window(layer.spec.layer_id, cache.num_pages)
    if (
        int(window.ring_slots) != _ATTN_MONO_RING_CONST
        or int(window.slot_rows) != _ATTN_MONO_RING_CONST
        or int(window.ring_stride) != _ATTN_MONO_RING_CONST
        or int(window.run_rows) != _ATTN_MONO_RING_CONST
        or int(window.ring_start) == 1
        or int(window.ring_start) < 0
    ):
        return None

    positions = cache.rope_positions(step)
    if positions.dtype != torch.int64:
        return None

    q_shape = (rows, layer.heads, layer.head_dim)
    if not supports_fused_a8w4_attention(
        _AttnMonoQProbe(q_shape, x_src.device),
        layer.softmax_scale,
        rope,
        q_shape=q_shape,
    ):
        return None

    ring_data, ring_scale = _split_kv_planes(
        cache.ring_view(layer.spec.layer_id), layer.head_dim
    )
    return _try_qkv_q_iod_mono(
        x_fp8=x_src.reshape(rows, -1),
        x_scale=hidden_scale.reshape(rows, -1),
        wqkv_w=layer.wqkv_a.weight,
        wqkv_ws=layer.wqkv_a.weight_scale,
        q_norm_w=layer.qk_norm.q_norm.weight,
        k_norm_w=layer.qk_norm.k_norm.weight,
        eps_q=layer.qk_norm.q_norm.eps,
        eps_k=layer.qk_norm.k_norm.eps,
        amax_floor=layer.qk_norm.amax_floor,
        wqb_w=layer.wq_b.weight,
        wqb_ws=layer.wq_b.weight_scale,
        cos_cache=rope.cos_cache,
        sin_cache=rope.sin_cache,
        positions=positions.flatten(),
        ring_data=ring_data.view(torch.uint8),
        ring_scale=ring_scale.view(torch.uint8),
        batch_ids=step.batch_ids,
        cu_seqlens_q=step.cu_seqlens_q,
        slots=step.slots,
        ring_start=int(window.ring_start),
        ring_slots=int(window.ring_slots),
        slot_rows=int(window.slot_rows),
        ring_stride=int(window.ring_stride),
        run_rows=int(window.run_rows),
        leading_shape=leading_shape,
    )


def _try_decode_wo_ab_mono_for(layer, x_fp8, x_scale, leading_shape, dtype):
    """2-op back fusion (`wo_a_iod4 + wob1_hoist + wo_b_iod4_s102`) across all 40 target layers."""
    if (
        _try_wo_ab_iod_mono is None
        or _sandwich_iod_enabled is None
        or not _sandwich_iod_enabled()
        or _dep4_active is None
        or not _dep4_active()
        or dtype != torch.bfloat16
        or torch.compiler.is_compiling()
        or _recorder() is not None
        or type(layer) is not Attention
        or not layer._fuse_woa_quant
        or (layer.heads, layer.head_dim, layer.groups, layer.o_rank)
        != (64, 512, 8, 1024)
        or getattr(layer.wo_b, "tp_size", 1) != 1
        or getattr(layer.wo_a, "runs_bf16", False)
        or getattr(layer.wo_b, "runs_bf16", False)
        or getattr(layer.wo_a, "bias", None) is not None
        or getattr(layer.wo_b, "bias", None) is not None
    ):
        return None

    rows = 1
    for d in leading_shape:
        rows *= int(d)
    if rows not in _WO_AB_MONO_BUCKETS:
        return None

    from atom.utils.tbo.ubatching import tbo_active

    if tbo_active():
        return None
    ctx = forward_context.get_forward_context()
    if _tr_hybrid_configured(ctx):
        return None
    fwd = getattr(ctx, "context", None)
    if fwd is not None and (
        getattr(fwd, "is_prefill", False) or getattr(fwd, "is_draft", False)
    ):
        return None
    meta = getattr(ctx, "attn_metadata", None)
    if (
        meta is None
        or getattr(meta, "queries", None) is not None
        or getattr(meta, "image_mask", None) is not None
    ):
        return None
    step = getattr(meta, "step", None)
    if (
        step is None
        or not getattr(step, "decode", False)
        or not getattr(step, "requests", None)
        or int(getattr(step, "running_tokens", -1)) != rows
    ):
        return None

    return _try_wo_ab_iod_mono(
        x_fp8=x_fp8,
        x_scale=x_scale,
        woa_w=layer.wo_a.weight,
        woa_ws=layer.wo_a.weight_scale,
        wob_w=layer.wo_b.weight,
        wob_ws=layer.wo_b.weight_scale,
        leading_shape=tuple(leading_shape),
    )


def _try_decode_attn_mono_for(
    layer, hidden, hidden_scale, cache, step, rope, queries, hidden_fp8
):
    """Module-level dispatcher so `SimpleNamespace` test doubles never fail `AttributeError`."""
    if (
        _try_attn_mono is None
        or _attn_mono_enabled is None
        or not _attn_mono_enabled()
        or torch.compiler.is_compiling()
        or _recorder() is not None
        or type(layer) is not Attention
        or layer.compressor is not None
        or layer.indexer is not None
        or queries is not None
        or hidden_scale is None
        or not getattr(step, "decode", False)
        or not getattr(step, "requests", None)
        or not getattr(cache, "packed", False)
        or not getattr(cache, "window_fp8", False)
        or envs.ATOM_DSV41_A8W4_ATTN == "off"
        or (layer.heads, layer.head_dim, layer.groups, layer.o_rank)
        != (64, 512, 8, 1024)
        or getattr(layer.wo_b, "tp_size", 1) != 1
        or not layer._fuse_woa_quant
        or getattr(layer.wqkv_a, "runs_bf16", False)
        or getattr(layer.wq_b, "runs_bf16", False)
        or getattr(layer.wo_a, "runs_bf16", False)
        or getattr(layer.wo_b, "runs_bf16", False)
        or getattr(layer.wqkv_a, "bias", None) is not None
        or getattr(layer.wq_b, "bias", None) is not None
        or getattr(layer.wo_a, "bias", None) is not None
        or getattr(layer.wo_b, "bias", None) is not None
        or not isinstance(layer.qk_norm, DualRMSNormMXFP8)
        or getattr(rope, "rope_dim", None) != 64
    ):
        return None

    from atom.utils.tbo.ubatching import tbo_active

    if tbo_active():
        return None
    ctx = forward_context.get_forward_context()
    if _tr_hybrid_configured(ctx):
        return None
    fwd = getattr(ctx, "context", None)
    if fwd is not None and (
        getattr(fwd, "is_prefill", False) or getattr(fwd, "is_draft", False)
    ):
        return None
    meta = getattr(ctx, "attn_metadata", None)
    if meta is not None and getattr(meta, "image_mask", None) is not None:
        return None
    if int(getattr(step, "max_q_len", 6)) != 6:
        return None

    x_src = hidden if hidden_fp8 is None else hidden_fp8
    if not isinstance(x_src, torch.Tensor) or x_src.dtype != FP8_DTYPE:
        return None
    leading_shape = tuple(hidden.shape[:-1])
    rows = hidden.shape[:-1].numel()
    if (
        rows not in _ATTN_MONO_BUCKETS
        or int(getattr(step, "running_tokens", -1)) != rows
    ):
        return None
    if rows in _ATTN_MONO_IOD_BUCKETS and (
        os.environ.get("ATOM_DSV41_ATTN_MONO_IOD", "0") != "1"
        or _dep4_active is None
        or not _dep4_active()
    ):
        return None

    window = cache.geometry.window(layer.spec.layer_id, cache.num_pages)
    if (
        int(window.ring_slots) != _ATTN_MONO_RING_CONST
        or int(window.slot_rows) != _ATTN_MONO_RING_CONST
        or int(window.ring_stride) != _ATTN_MONO_RING_CONST
        or int(window.run_rows) != _ATTN_MONO_RING_CONST
        or int(window.ring_start) == 1
        or int(window.ring_start) < 0
    ):
        return None

    positions = cache.rope_positions(step)
    if positions.dtype != torch.int64:
        return None

    q_shape = (rows, layer.heads, layer.head_dim)
    if not supports_fused_a8w4_attention(
        _AttnMonoQProbe(q_shape, x_src.device),
        layer.softmax_scale,
        rope,
        q_shape=q_shape,
    ):
        return None

    prefix, prefix_indptr, second, second_indptr = cache.attention_indices(
        layer.spec, step, a8w4=True
    )
    csa_data, csa_scale = _split_kv_planes(
        cache.main_view(layer.spec.kv_owner), layer.head_dim, torch.float8_e4m3fn
    )
    ring_data, ring_scale = _split_kv_planes(
        cache.ring_view(layer.spec.layer_id), layer.head_dim
    )
    return _try_attn_mono(
        x_fp8=x_src.reshape(rows, -1),
        x_scale=hidden_scale.reshape(rows, -1),
        wqkv_w=layer.wqkv_a.weight,
        wqkv_ws=layer.wqkv_a.weight_scale,
        q_norm_w=layer.qk_norm.q_norm.weight,
        k_norm_w=layer.qk_norm.k_norm.weight,
        eps_q=layer.qk_norm.q_norm.eps,
        eps_k=layer.qk_norm.k_norm.eps,
        amax_floor=layer.qk_norm.amax_floor,
        wqb_w=layer.wq_b.weight,
        wqb_ws=layer.wq_b.weight_scale,
        cos_cache=rope.cos_cache,
        sin_cache=rope.sin_cache,
        positions=positions.flatten(),
        ring_data=ring_data.view(torch.uint8),
        ring_scale=ring_scale.view(torch.uint8),
        batch_ids=step.batch_ids,
        cu_seqlens_q=step.cu_seqlens_q,
        slots=step.slots,
        ring_start=int(window.ring_start),
        ring_slots=int(window.ring_slots),
        slot_rows=int(window.slot_rows),
        ring_stride=int(window.ring_stride),
        run_rows=int(window.run_rows),
        csa_data=csa_data,
        csa_scale=csa_scale,
        kv_indptr_prefix=prefix_indptr,
        kv_indices_prefix=prefix,
        kv_indptr_extend=second_indptr,
        kv_indices_extend=second,
        attn_sink=layer.attn_sink,
        softmax_scale=layer.softmax_scale,
        woa_w=layer.wo_a.weight,
        woa_ws=layer.wo_a.weight_scale,
        wob_w=layer.wo_b.weight,
        wob_ws=layer.wo_b.weight_scale,
        leading_shape=leading_shape,
    )

from .config import AttentionMode
from .layers import converted_linear_config, native_quant_config

logger = logging.getLogger("atom")


def _live_step():
    """The step a replayed region serves: the live forward's, not the one
    its graph recorded."""
    metadata = forward_context.get_forward_context().attn_metadata
    return {"cache": metadata.cache, "step": metadata.step}


def _live_rows():
    """`_live_step` plus bounded replay's query rows."""
    metadata = forward_context.get_forward_context().attn_metadata
    return {**_live_step(), "queries": metadata.queries}


def _log_woa_quant_path(fused: bool, why: str, *, final: bool = True) -> None:
    """Log the path once per process.

    A module with no weight is not the decision `supported()` makes. That case
    is logged once and does not hide a later module that does have weights.
    """
    state = getattr(_log_woa_quant_path, "state", None)
    if state == "final" or (not final and state == "empty"):
        return
    _log_woa_quant_path.state = "final" if final else "empty"
    logger.info("dsv41 wo_a quant: %s (%s)", "fused" if fused else "unfused", why)


class Indexer(nn.Module):
    def __init__(self, config, spec):
        super().__init__()
        self.spec = spec
        self.heads, self.head_dim = config.index_n_heads, config.index_head_dim
        self.topk = config.index_topk
        self.block_size, self.topk_blocks = (
            config.candidate_block_size,
            config.candidate_topk_blocks,
        )
        self.wq_b = ReplicatedLinear(
            config.q_lora_rank,
            self.heads * self.head_dim,
            quant_config=converted_linear_config(config),
        )
        self.weights_proj = ReplicatedLinear(config.hidden_size, self.heads, bias=False)
        # Read the fuse flag once: `project` runs it under `@eager_region`, so
        # an `os.getenv` there would cost ~1.5us every step.
        self.fuse_weights_proj = envs.ATOM_DSV41_FUSE_WEIGHTS_PROJ
        if spec.mode == AttentionMode.FULL:
            self.wk = ReplicatedLinear(config.head_dim, self.head_dim, bias=False)
            self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps)

    def project_keys(self, latent, rope, positions):
        """The BF16 index key. Whatever the plane stores it as is the cache's."""
        return rope(self.k_norm(self.wk(latent)), positions)

    def write_keys(self, latent, cache, step, rope):
        """This layer's index keys, from the compressed latent, into the plane.

        The FP4 plane's writer takes the key before its norm and does the norm
        and the RoPE itself, bit for bit `project_keys`.
        """
        spec = self.spec
        if cache.geometry.index_fp4:
            cache.write_index_fp4(
                spec.kv_owner, step, self.wk(latent)[0], spec.ratio, self.k_norm, rope
            )
            return
        positions = step.plans[spec.ratio].key_rope_positions_gpu
        index = self.project_keys(latent, rope, positions)
        cache.write_index(spec.kv_owner, step, index, spec.ratio)

    @property
    def weights_scale(self):
        return self.head_dim**-0.5 * self.heads**-0.5

    def project(self, hidden, qr, qr_scale, cache, step, rope):
        """Everything `score` needs that the index plane does not hold: the
        index query and the head weights.

        The query is left on the grid its reader rounds it to. The published
        model FP4-rounds both sides whatever it holds; the FP8 scorer quantizes
        the query itself, so rounding first would round twice, and on the FP4
        plane one kernel rotates and quantizes it (`quantize_query_fp4`, or
        `project_query_fp4` on the gfx1250 NATURAL plane, which also folds in
        the `weights_proj` projection). `qr` arrives quantized, so this GEMM
        reuses that pair rather than quantizing the tensor a second time.

        Apart from `score` so that a compressor's join has somewhere to sit
        that is neither before this nor after the plane is read.
        """
        positions = cache.rope_positions(step)
        query = self.wq_b(qr, x_scale=qr_scale).unflatten(
            -1, (self.heads, self.head_dim)
        )
        if cache.geometry.index_fp4:
            units = cache.index_units[self.spec.kv_owner]
            # `query.shape` is read only after the layout test. MFMA and
            # PRESHUFFLE never fuse, and that Size read is measurable on every
            # FP4 step. `fuse_weights_proj` is set once in `__init__`.
            if (
                self.fuse_weights_proj
                and units.layout == NATURAL
                and 0 < query.shape[1] <= _MAX_FUSED_PROJECT_ROWS
            ):
                # The query's RoPE + MXFP4 quant launch also projects the head
                # weights, folding `weights_proj` into it rather than running it
                # as a separate GEMM. The scorer still folds `weights_scale`
                # (see score_quantized), so the fused weights stay raw
                # (weights_scale=1.0 here).
                return project_query_fp4(
                    query[0], rope, positions, hidden[0], self.weights_proj.weight
                )
            weights = self.weights_proj(hidden)[0]
            return (
                quantize_query_fp4(query[0], rope, positions, layout=units.layout),
                weights,
            )
        weights = self.weights_proj(hidden)[0]
        return rope(query, positions)[0], weights

    def score(self, query, weights, cache, step):
        """This layer's top-k rows, out of the paged plane, into `step`.

        Every query row carries its own bound and its own tile list, so a
        prefill token, a decode token and a drafted token are one shape to the
        scorer and a ragged batch is not a case to it.

        First reader of the index plane, into which a boundary crossed in this
        same forward writes a row that `visible` already counts.
        """
        if cache.geometry.index_fp4:
            # `project` quantized the query; the scorer scales the weights
            self.score_quantized(
                query, weights, cache, step, weight_scale=self.weights_scale
            )
            return
        self._publish(
            *score_topk_paged(
                query,
                weights,
                *self._plane(cache, step),
                topk=self.topk,
                weights_scale=self.weights_scale,
                workspace=cache.workspace,
                **self._bounds(cache, step),
            ),
            step,
        )

    def score_quantized(self, query, scaled, cache, step, weight_scale=1.0):
        """`score` from the query already quantized (`score_topk_quantized`):
        the mono decode's K1 computes it and the scaled head weights, an FP4
        `project` the query alone (the kernel applies `weight_scale`)."""
        spec = self.spec
        ragged = self._ragged(cache, step)
        # a ragged layer's logits pack where the step laid its rows out
        packed = score_layout(step, spec.ratio) if ragged is not None else None
        self._publish(
            *score_topk_quantized(
                query,
                scaled,
                cache.index_units[spec.kv_owner],
                # FP4 reads the PAGE table (by request) or the candidates' table
                (
                    None
                    if cache.geometry.index_fp4
                    else cache.unit_tiles(step, spec.ratio)
                ),
                step.visible[spec.ratio],
                topk=self.topk,
                workspace=cache.workspace,
                weight_scale=weight_scale,
                ragged=ragged,
                packed=packed,
                **self._bounds(cache, step),
            ),
            step,
        )

    def _ragged(self, cache, step):
        """A FULL layer's FP4 rows, a request's rows one sequence
        (`Fp4MqaRaggedMetadata`) off its PAGE table, prefill and decode alike;
        None anywhere else."""
        geometry = cache.geometry
        spec = self.spec
        if not (geometry.index_fp4 and spec.candidate_source is None):
            return None
        return Fp4MqaRaggedMetadata(
            step.cu_seqlens_q,
            step.max_q_len,
            step.block_tables,
            geometry.index_blocks_per_page(spec.ratio),
        )

    def _plane(self, cache, step):
        spec = self.spec
        return (
            cache.index_units[spec.kv_owner],
            cache.unit_tiles(step, spec.ratio),
            step.visible[spec.ratio],
        )

    def _bounds(self, cache, step):
        spec = self.spec
        source = spec.candidate_source
        return {
            "candidates": (
                None
                if source is None
                else cache.candidate_blocks(step, source, spec.ratio)
            ),
            "block_size": self.block_size,
            "candidate_count": self.topk_blocks if spec.produces_candidates else 0,
        }

    def _publish(self, selected, chosen, step):
        step.selected[self.spec.layer_id] = selected.unsqueeze(0)
        if chosen is not None:
            step.candidates[self.spec.layer_id] = chosen


class Attention(nn.Module):
    def __init__(self, config, spec, *, compress_stream=None, index_stream=None):
        super().__init__()
        self.spec = spec
        self.compress_stream = compress_stream
        self.index_stream = index_stream
        self.head_dim, self.o_rank = config.head_dim, config.o_lora_rank
        tp_size = get_tp_group().world_size
        self.heads, self.groups = (
            config.num_attention_heads // tp_size,
            config.o_groups // tp_size,
        )
        self.softmax_scale = self.head_dim**-0.5
        self.attn_sink = atom_parameter(torch.empty(self.heads, dtype=torch.float32))
        # Fused [wq_a; wkv], as V4 declares it: one GEMM, and one
        # quantization of the residual instead of two of each.
        self.wqkv_a = MergedReplicatedLinear(
            config.hidden_size,
            [config.q_lora_rank, self.head_dim],
            bias=False,
            quant_config=converted_linear_config(config),
        )
        # Fused: the norm emits `(qr, qr_scale)` in the one launch, and both
        # readers of `qr` -- this layer's `wq_b` and the indexer's -- take that
        # pair instead of quantizing the same tensor once each.
        self.q_norm = RMSNorm(
            config.q_lora_rank,
            config.rms_norm_eps,
            fused_quant=True,
            quant_config=native_quant_config(),
        )
        self.wq_b = ColumnParallelLinear(
            config.q_lora_rank,
            config.num_attention_heads * self.head_dim,
            quant_config=converted_linear_config(config),
        )
        self.kv_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        # Both latents are slices of the one `wqkv_a` output and neither norm
        # reads the other's result, so they are one launch rather than two.
        # Q in the format wq_b and indexer.wq_b take, quantized once for both:
        # per token for per-channel GEMMs; for native group32 ones MXFP8, or
        # BF16 where those run in BF16.
        name = f"layers.{spec.layer_id}.qk_norm"
        if self.wq_b.quant_type.value == QuantType.per_Token.value:
            self.qk_norm = DualRMSNormPerToken(
                self.q_norm, self.kv_norm, name, quant_dtype=self.wq_b.params_dtype
            )
        elif self.wq_b.runs_bf16:
            self.qk_norm = DualRMSNormBF16(self.q_norm, self.kv_norm, name)
        else:
            self.qk_norm = DualRMSNormMXFP8(
                self.q_norm, self.kv_norm, name, amax_floor=AMAX_FLOOR_VALUE
            )
        # wo_a: grouped LoRA, FP8 + 32x32 e8m0 block scale in the checkpoint.
        # Allocated as a quantized ColumnParallelLinear so both tensors load
        # through the standard FP8 path; the grouped GEMM reads them in place,
        # the weight in the 16x16 layout `LinearBase` shuffles it into, at load
        # and after a weight sync alike. With `runs_bf16` it is BF16 after load.
        self.wo_a = ColumnParallelLinear(
            config.num_attention_heads * self.head_dim // config.o_groups,
            config.o_groups * self.o_rank,
            bias=False,
            quant_config=native_quant_config(),
        )
        self.wo_a.needs_preshuffled_weight = True
        # Fusion produces MXFP8 Q latents and eight-head output groups.
        # Per-token and BF16 projections need their original norm/output path.
        # AITER owns kernel support; the forward checks device/RoPE metadata.
        grouped_quantized_out = (
            self.groups * 8 == self.heads and not self.wo_a.runs_bf16
        )
        self._a8w4_on = envs.ATOM_DSV41_A8W4_ATTN != "off"
        self._fused_a8w4 = grouped_quantized_out and self._a8w4_on
        fused_norm = grouped_quantized_out and isinstance(
            self.qk_norm, DualRMSNormMXFP8
        )
        self.fused_attn = fused_norm and fused_attention_available(
            self.heads, self.head_dim
        )
        self._fused_attention_support = None
        self._norm_rope_a8w4 = fused_norm and envs.ATOM_DSV41_A8W4_NORM_ROPE
        self._h16_inverse = os.getenv("AITER_C16_FUSED_H16_INV_ROPE") == "1"
        self.wo_b = RowParallelLinear(
            config.o_groups * self.o_rank,
            config.hidden_size,
            quant_config=converted_linear_config(config),
            reduce_results=True,
        )
        # Set in `process_weights_after_loading`, once wo_a's shape is known.
        # Unsupported shapes stay on the unfused bf16 GEMM + quantize_fp8 path.
        self._fuse_woa_quant = False
        self.compressor = (
            Compressor(
                config.hidden_size, self.head_dim, spec.ratio, config.rms_norm_eps
            )
            if spec.mode == AttentionMode.FULL
            else None
        )
        self.indexer = (
            Indexer(config, spec)
            if spec.mode in (AttentionMode.FULL, AttentionMode.REINDEX)
            else None
        )

    def _compress_batch(self, hidden, cache, step, rope):
        """Every compression boundary in the batch, in one call.

        The cache owns where the main latent lands; what comes back is the
        unrotated latent, which is all the index key needs. A step without a
        compress plan is some rows of a forward whose compression ran over
        all of them (bounded replay), and one without requests an idle rank's
        dummy prefill: nothing to do.
        """
        if (
            not self.spec.ratio
            or self.compressor is None
            or not step.plans
            or not step.requests
        ):
            return
        owner = self.spec.kv_owner
        values, scores = self.compressor.project(hidden)
        latent = cache.compress(owner, self.compressor, values, scores, step, rope)
        if latent is not None:
            self.indexer.write_keys(latent, cache, step, rope)

    def project_qkv(self, hidden, hidden_scale=None):
        """The one GEMM the query and the KV latent both come out of.

        `hidden_scale` is the norm's when it quantized for this GEMM, which is
        every layer whose norm has no other reader; `None` leaves the GEMM to
        quantize its own input, as it does for a layer that shares one.
        """
        return torch.split(
            self.wqkv_a(hidden, x_scale=hidden_scale),
            self.wqkv_a.output_sizes,
            dim=-1,
        )

    def process_weights_after_loading(self):
        """Turn on the fused wo_a quant epilogue when this shape supports it.

        Bit-exact with the unfused bf16 GEMM plus `quantize_fp8`.
        `batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant_supported` decides
        whether this shape can take the fused entry. An aiter build that does
        not ship those symbols leaves them unset. Either case stays on the
        unfused path. The loader calls this hook; the parent block does not.
        """
        if batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant_supported is None:
            self._fuse_woa_quant = False
            _log_woa_quant_path(False, "aiter has no fused epilogue")
            return
        weight = getattr(self.wo_a, "weight", None)
        scale = getattr(self.wo_a, "weight_scale", None)
        if weight is None or scale is None or weight.numel() == 0 or scale.numel() == 0:
            self._fuse_woa_quant = False
            _log_woa_quant_path(False, "weight or scale empty", final=False)
            return
        # The fused pair is the per-1x32 FP8 a native group32 FP8 wo_b reads.
        if self.wo_b.native_a8_group_rows is None or self.wo_b.runs_bf16:
            self._fuse_woa_quant = False
            _log_woa_quant_path(False, "wo_b is not a group32 FP8 GEMM")
            return
        wo_a_ws = scale.view(self.groups, self.o_rank // 32, -1)
        k = int(weight.view(self.groups, self.o_rank, -1).shape[-1])
        self._fuse_woa_quant = (
            batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant_supported(
                tuple(wo_a_ws.shape), self.o_rank, k
            )
        )
        _log_woa_quant_path(
            self._fuse_woa_quant,
            "mxfp8 epilogue" if self._fuse_woa_quant else "shape unsupported",
        )

    def _project_out(self, output, rope, positions):
        """Inverse RoPE fused into the MXFP8 group quant, then the grouped FP8
        `wo_a` GEMM and `wo_b`. Where `wo_a.runs_bf16` (no group32 FP8 GEMM),
        the inverse RoPE runs in place in BF16 and `wo_a` is one bmm written
        through a strided view straight into `wo_b`'s input. `positions` are
        the rows' positions, in the order of `output`'s leading dims.
        """
        rows = output.shape[:-2].numel()
        if self.wo_a.runs_bf16:
            x = rope(
                output.reshape(1, rows, self.heads, self.head_dim).contiguous(),
                positions.flatten(),
                inverse=True,
            )
            # The bmm writes through y's [groups, rows, o_rank] view, so y is
            # already wo_b's [rows, groups * o_rank] input: no transpose copy.
            w = self.wo_a.weight.view(self.groups, self.o_rank, -1)
            x = x.view(rows, self.groups, -1)
            y = torch.empty(
                rows, self.groups, self.o_rank, dtype=output.dtype, device=output.device
            )
            torch.bmm(x.transpose(0, 1), w.transpose(1, 2), out=y.transpose(0, 1))
            return self.wo_b(y.view(*output.shape[:-2], -1))
        x_fp8, x_scale = inverse_rope_group_quant(
            output.reshape(rows, self.heads, self.head_dim),
            positions.flatten(),
            rope.cos_cache,
            rope.sin_cache,
            num_groups=self.groups,
            quant_group_size=32,
        )
        return self._project_quantized_out(
            x_fp8, x_scale, output.shape[:-2], output.dtype
        )

    def _project_quantized_out(self, x_fp8, x_scale, leading_shape, dtype):
        if self._fuse_woa_quant:
            woab_fn = getattr(self, "_try_decode_wo_ab_mono", None)
            if woab_fn is not None:
                woab_out = woab_fn(x_fp8, x_scale, leading_shape, dtype)
                if woab_out is not None:
                    return woab_out
        wo_a_w = self.wo_a.weight.view(self.groups, self.o_rank, -1)
        wo_a_ws = self.wo_a.weight_scale.view(self.groups, self.o_rank // 32, -1)
        if self._fuse_woa_quant:
            # wo_a GEMM emits the (e4m3, e8m0) pair wo_b reads directly, so the
            # standalone quantize_fp8 between wo_a and wo_b is removed.
            y8, y_scale = batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant(
                x_fp8, wo_a_w, x_scale, wo_a_ws
            )
            return self.wo_b(
                y8.view(*leading_shape, -1),
                x_scale=y_scale.view(*leading_shape, -1),
            )
        y = batched_gemm_a8w8_mxscale_bpreshuffle(
            x_fp8,
            wo_a_w,
            x_scale,
            wo_a_ws,
            dtype=dtype,
        )
        return self.wo_b(y.view(*leading_shape, -1))

    def _use_fused_attention(self, activation, cache, rope):
        """Whether this forward attends through `fused_sparse_attn_v41_paged_2src`:
        the layer's output groups and cache layout qualify, and AITER supports
        wq_b's BF16 output and the RoPE metadata. The normed layer input
        `activation` supplies the device. Other cases keep the unfused path.
        """
        if not (self.fused_attn and cache.kv_fp8 and not cache.packed):
            return False
        # Device and RoPE metadata are fixed for the lifetime of this layer.
        # Cache both answers after the first eligible forward.
        if self._fused_attention_support is None:
            self._fused_attention_support = fused_attention_available(
                self.heads,
                self.head_dim,
                q_dtype=torch.bfloat16,
                cos_dtype=rope.cos_cache.dtype,
                sin_dtype=rope.sin_cache.dtype,
                rope_dim=rope.rope_dim,
                device=activation.device,
            )
        return self._fused_attention_support

    def _a8w4_fusions(self, hidden, cache, rope, queries):
        """Select the raw BF16-Q ASM path and its optional KV norm fusion."""
        if not (self._fused_a8w4 and cache.packed):
            return False, False
        # wq_b returns BF16. Only the rows that reach it count toward the ASM
        # limit, even though the dual RMSNorm still prepares KV for every row.
        rows = int(
            hidden.shape[:-1].numel() if queries is None else queries.rows.numel()
        )
        fused_a8w4 = supports_fused_a8w4_attention(
            hidden.device,
            (rows, self.heads, self.head_dim),
            self.softmax_scale,
            rope,
        )
        norm_ok = (
            self._norm_rope_a8w4
            and cache.window_fp8
            and os.environ.get("ATOM_DSV41_FUSED_A8W4_NORM_KV", "1") != "0"
        )
        return fused_a8w4, fused_a8w4 and norm_ok

    def _use_a8w4_attention(self, query, cache):
        """The choice precedes RoPE: Q8 production does not rotate BF16 Q."""
        return (
            self._a8w4_on
            and cache.packed
            and supports_a8w4_attention(query, self.softmax_scale)
        )

    def _fused_output_buffers(self, rows, device):
        """Allocate the MXFP8 planes owned by the caller's captured graph."""
        group_dim = 8 * self.head_dim
        values = torch.empty(
            (rows, self.groups, group_dim), dtype=FP8_DTYPE, device=device
        )
        scales = torch.empty(
            (rows, self.groups, group_dim // 32),
            dtype=torch.float8_e8m0fnu,
            device=device,
        )
        return values, scales

    @staticmethod
    def _zero_mxfp8(values, scales):
        """Initialize an idle graph's MXFP8 planes: zero values, unit scales."""
        values.view(torch.uint8).zero_()
        scales.view(torch.uint8).fill_(127)

    def _fork_compress(self, hidden, cache, step, rope):
        """The compressor, issued before the projections, beside them.

        It reads the hidden row and its own arena state, so the top of the
        layer is the earliest it can start. `_fork_select` joins it, since the
        scorer is the first to read what it writes -- and it always has one to
        be joined at, because a layer only has a compressor in the mode that
        also gives it an indexer.

        Reports whether it forked, which is all `_fork_select` needs to know.
        """
        self._compress(hidden, cache, step, rope)
        return forks(self.compress_stream)

    @eager_region(stream=lambda self: self.compress_stream, live=_live_step)
    def _compress(self, hidden, cache, step, rope):
        """`_compress_batch` as a TR-graph break: its launches are sized by
        the boundaries the batch crosses, not by its token count."""
        self._compress_batch(hidden, cache, step, rope)

    def _fork_select(self, hidden, qr, qr_scale, cache, step, rope, *, compressed):
        """The scorer, and the compressor's join, wherever those two run.

        Moving the indexer off the main stream buys nothing by itself; what it
        buys is the other side, where the query projection and the fused
        rope/window launch stop being in front of it. Where it is not forked,
        the scorer runs on the main stream and its wait is that stream's join
        with the compressor -- the same edge, drawn on one stream fewer.

        Both waits are lines here: the projections cannot precede `qk_norm`,
        the scorer cannot precede the compressor's index row.
        """
        if self.indexer is not None:
            self._select(hidden, qr, qr_scale, cache, step, rope, compressed)

    @eager_region(stream=lambda self: self.index_stream, live=_live_step)
    def _select(self, hidden, qr, qr_scale, cache, step, rope, compressed: bool):
        """The indexer as a TR-graph break: its bands follow the context."""
        if not step.requests:  # a dummy prefill on a token graph
            return
        if step.indexer is not None:  # the standalone indexer serves the step
            if compressed:
                torch.cuda.current_stream().wait_stream(self.compress_stream)
            if step.indexer.run(self.indexer, hidden, qr, qr_scale, cache, step, rope):
                return
        projected = self.indexer.project(hidden, qr, qr_scale, cache, step, rope)
        if compressed:
            torch.cuda.current_stream().wait_stream(self.compress_stream)
        self.indexer.score(*projected, cache, step)

    def _try_decode_attn_mono(
        self, hidden, hidden_scale, cache, step, rope, queries, hidden_fp8
    ):
        """Dispatch eligible 32-layer SWA/REUSE decode buckets (`rows <= 384`) to 7-op `attn_mono`."""
        return _try_decode_attn_mono_for(
            self, hidden, hidden_scale, cache, step, rope, queries, hidden_fp8
        )

    def _try_decode_qkv_q_mono(
        self, hidden, hidden_scale, cache, step, rope, queries, hidden_fp8
    ):
        """Dispatch eligible 32-layer SWA/REUSE decode buckets (`144..384`) to 3-op `qkv_q_iod`."""
        return _try_decode_qkv_q_mono_for(
            self, hidden, hidden_scale, cache, step, rope, queries, hidden_fp8
        )

    def _try_decode_wo_ab_mono(self, x_fp8, x_scale, leading_shape, dtype):
        """Dispatch eligible 40-layer decode buckets (`144..480`) to 2-op `wo_ab_iod`."""
        return _try_decode_wo_ab_mono_for(self, x_fp8, x_scale, leading_shape, dtype)

    def _try_fused_a8w4_norm_kv(self, q_lora, kv_pre, cache, step, rope, queries):
        """Fold decode's KV RoPE + ring write into `norm_rope_quant_window` for `rows <= 240`."""
        rows_q = q_lora.shape[:-1].numel() if isinstance(q_lora, torch.Tensor) else 0
        if (
            type(self) is not Attention
            or torch.compiler.is_compiling()
            or _recorder() is not None
            or queries is not None
            or not getattr(step, "decode", False)
            or not getattr(cache, "packed", False)
            or not getattr(cache, "window_fp8", False)
            or not isinstance(self.qk_norm, DualRMSNormMXFP8)
            or self.groups * 8 != self.heads
            or self.wo_a.runs_bf16
            or not (0 < rows_q <= 240)
            or os.environ.get("ATOM_DSV41_FUSED_A8W4_NORM_KV", "1") != "1"
            or _tr_hybrid_configured()
            or not supports_fused_a8w4_attention(
                _AttnMonoQProbe((rows_q, self.heads, self.head_dim), q_lora.device),
                self.softmax_scale,
                rope,
                q_shape=(rows_q, self.heads, self.head_dim),
            )
        ):
            return None
        return self._prepare_fused_attention(
            q_lora, kv_pre, cache, step, rope, a8w4=True
        )

    def forward(
        self, hidden, hidden_scale, cache, step, rope, queries=None, *, hidden_fp8=None
    ):
        """``queries``: bounded replay's `QueryRows`, the rows of ``step`` this
        layer is asked outputs for; KV is still every row's."""
        mono_fn = getattr(self, "_try_decode_attn_mono", None)
        if mono_fn is not None:
            mono_out = mono_fn(
                hidden, hidden_scale, cache, step, rope, queries, hidden_fp8
            )
            if mono_out is not None:
                return mono_out
        qkv_q_fn = getattr(self, "_try_decode_qkv_q_mono", None)
        if qkv_q_fn is not None:
            qkv_q_out = qkv_q_fn(
                hidden, hidden_scale, cache, step, rope, queries, hidden_fp8
            )
            if qkv_q_out is not None:
                step.attention_inputs = False, None, None, None
                x_fp8, x_scale = self._fused_output_buffers(
                    qkv_q_out.shape[:-2].numel(), qkv_q_out.device
                )
                self._attend_fused_a8w4(
                    qkv_q_out,
                    None,
                    cache,
                    step,
                    rope,
                    queries,
                    x_fp8,
                    x_scale.view(torch.uint8),
                )
                return self._project_quantized_out(
                    x_fp8, x_scale, qkv_q_out.shape[:-2], qkv_q_out.dtype
                )
        compressed = self._fork_compress(hidden, cache, step, rope)
        q_lora, kv_pre = self.project_qkv(
            hidden if hidden_fp8 is None else hidden_fp8, hidden_scale
        )
        # The fused kernel rotates and quantizes Q itself, which leaves the
        # KV row alone on `rope_quant_window`; it rides on the dual RMSNorm
        # instead. A decode's window store moving ahead of the scorer is
        # safe: the scorer reads the index plane, the compressor its arena.
        fused = self._use_fused_attention(hidden, cache, rope)
        if hasattr(self, "_fused_a8w4"):
            fused_a8w4, norm_a8w4 = self._a8w4_fusions(hidden, cache, rope, queries)
        else:
            norm_kv_fn = (
                None if fused else getattr(self, "_try_fused_a8w4_norm_kv", None)
            )
            fused_norm_pair = (
                None
                if norm_kv_fn is None
                else norm_kv_fn(q_lora, kv_pre, cache, step, rope, queries)
            )
            norm_a8w4 = fused_norm_pair is not None
            fused_a8w4 = norm_a8w4
        if fused or (norm_a8w4 and hasattr(self, "_fused_a8w4")):
            qr, qr_scale = self._prepare_fused_attention(
                q_lora, kv_pre, cache, step, rope, a8w4=norm_a8w4
            )
            kv_normed = None
        elif norm_a8w4:
            qr, qr_scale = fused_norm_pair
            kv_normed = None
        else:
            qr, qr_scale, kv_normed = self.qk_norm(q_lora, kv_pre)
        self._fork_select(
            hidden, qr, qr_scale, cache, step, rope, compressed=compressed
        )
        if queries is not None:
            qr, qr_scale = queries.take(qr, qr_scale)
        query = self.wq_b(qr, x_scale=qr_scale).unflatten(
            -1, (self.heads, self.head_dim)
        )
        if not hasattr(self, "_fused_a8w4"):
            fused_a8w4 = fused_a8w4 or (
                getattr(cache, "packed", False)
                and self.groups * 8 == self.heads
                and not self.wo_a.runs_bf16
                and supports_fused_a8w4_attention(query, self.softmax_scale, rope)
            )
        prepared = (
            None
            if fused or fused_a8w4
            else self._prepare_attention(query, kv_normed, cache, step, rope, queries)
        )
        # A forked compressor was already waited at the scorer; it is named
        # too because a TR recording holds every forked stream until it is
        # joined -- with or without a forked scorer (`ATOM_DSV41_SIDE_STREAMS`
        # 1 forks the compressor alone).
        join_stream(self.index_stream, self.compress_stream)
        h16_inverse = (
            getattr(self, "_h16_inverse", False)
            and getattr(cache, "packed", False)
            and (self.heads, self.head_dim, self.groups) == (16, 512, 2)
            and not self.wo_a.runs_bf16
            and query.dtype == torch.bfloat16
            and envs.ATOM_DSV41_A8W4_ATTN != "off"
            and (prepared is None or prepared[0])
            and _gfx1250(query.device)
        )
        if fused or fused_a8w4 or h16_inverse:
            x_fp8, x_scale = self._fused_output_buffers(
                query.shape[:-2].numel(), query.device
            )
            # The eager recorder weak-refs bytes; vLLM may reject E8M0.
            out_scale = x_scale.view(torch.uint8)
            if fused_a8w4 and (not norm_a8w4 or not hasattr(self, "_fused_a8w4")):
                self._attend_fused_a8w4(
                    query, kv_normed, cache, step, rope, queries, x_fp8, out_scale
                )
            elif h16_inverse:
                self._attend(
                    query,
                    cache,
                    step,
                    queries,
                    prepared,
                    rope=rope,
                    h16_inverse=True,
                    out=x_fp8,
                    out_scale=out_scale,
                )
            else:
                self._attend(
                    query,
                    cache,
                    step,
                    queries,
                    rope=rope,
                    fused=True,
                    out=x_fp8,
                    out_scale=out_scale,
                )
            return self._project_quantized_out(
                x_fp8, x_scale, query.shape[:-2], query.dtype
            )
        output = self._attend(query, cache, step, queries, prepared)
        return self._project_out(
            output.view_as(query),
            rope,
            cache.rope_positions(step) if queries is None else queries.positions,
        )

    def _prepare_fused_attention(self, q, kv, cache, step, rope, a8w4=False):
        """Graph-owned Q planes; request-dependent KV destinations stay live."""
        qr = torch.empty_like(q, dtype=FP8_DTYPE)
        qr_scale = torch.empty(
            (*q.shape[:-1], q.shape[-1] // 32), dtype=torch.uint8, device=q.device
        )
        self._prepare_fused_attention_live(q, kv, qr, qr_scale, cache, step, rope, a8w4)
        return qr, qr_scale.view(torch.float8_e8m0fnu)

    @eager_region(live=_live_step)
    def _prepare_fused_attention_live(
        self, q, kv, qr, qr_scale, cache, step, rope, a8w4
    ):
        if not step.requests:
            self._zero_mxfp8(qr, qr_scale)
            return
        # q_out is written in place; keep the caller's graph-owned Q views.
        _, _, source, window = cache.norm_rope_quant_window(
            self.spec.layer_id,
            self.qk_norm,
            q,
            kv,
            rope,
            step,
            q_out=(qr, qr_scale.view(torch.float8_e8m0fnu)),
        )
        step.attention_inputs = a8w4, None, source, window

    def _prepare_attention(self, query, kv_normed, cache, step, rope, queries):
        """Capture fixed-shape preparation; stage variable sources live.

        A token bucket fixes ordinary BF16/fallback Q and current-KV buffers.
        Quantized prefill also stages per-request SWA history, and bounded
        replay may change the query rows, so those paths need live preparation.
        """
        if queries is not None or (
            not step.decode and (cache.kv_fp8 or (cache.packed and self._a8w4_on))
        ):
            # FP4 auto eligibility can change with live query dimensions.
            # Query inside the live region, never in the captured caller too.
            self._prepare_attention_live(query, kv_normed, cache, step, rope, queries)
            return None
        a8w4 = self._use_a8w4_attention(query, cache)
        return self._attention_inputs(
            query, kv_normed, cache, step, rope, queries, a8w4=a8w4
        )

    @eager_region(live=_live_rows)
    def _prepare_attention_live(self, query, kv_normed, cache, step, rope, queries):
        """Keep request-dependent source addresses on the live step."""
        if not step.requests:
            return
        a8w4 = self._use_a8w4_attention(query, cache)
        step.attention_inputs = self._attention_inputs(
            query, kv_normed, cache, step, rope, queries, a8w4=a8w4
        )

    def _attention_inputs(self, query, kv_normed, cache, step, rope, queries, *, a8w4):
        query_fp8 = cache.query_fp8(query, a8w4=a8w4)
        if queries is None:
            kv, window_kv = cache.rope_quant_window(
                self.spec.layer_id, query, kv_normed, rope, step, query_fp8, a8w4=a8w4
            )
        else:
            kv, window_kv = cache.rope_quant_window(
                self.spec.layer_id, None, kv_normed, rope, step, a8w4=a8w4
            )
            cache.rotate_query(query, rope, queries.positions, query_fp8)
        return a8w4, query_fp8, kv, window_kv

    @eager_region(live=_live_rows)
    def _attend_fused_a8w4(
        self, query, kv_normed, cache, step, rope, queries, out, out_scale
    ):
        if not step.requests:
            self._zero_mxfp8(out, out_scale)
            return
        # ASM rotates Q. Write Decode's KV into the ring now (unless already
        # folded into `norm_rope_quant_window` or `qkv_q_iod`), or stage
        # Prefill's KV until attention has consumed the previous window.
        if kv_normed is None:
            _, _, kv, window_kv = step.attention_inputs
            step.attention_inputs = None
        else:
            kv, window_kv = cache.rope_quant_window(
                self.spec.layer_id, None, kv_normed, rope, step, a8w4=True
            )
        self._attend(
            query,
            cache,
            step,
            queries,
            (True, None, kv, window_kv),
            rope=rope,
            fused=True,
            out=out,
            out_scale=out_scale,
        )

    @eager_region(live=_live_rows)
    def _attend(
        self,
        query,
        cache,
        step,
        queries,
        prepared=None,
        *,
        rope=None,
        fused=False,
        h16_inverse=False,
        out=None,
        out_scale=None,
    ):
        """Consume live sources in one of two output modes.

        Raw-Q fusion and H16 inverse fusion both fill graph-owned MXFP8
        buffers and return None. Only the former rotates Q here. Otherwise
        return BF16 attention for `_project_out`.
        """
        if fused or h16_inverse:
            assert out is not None and out_scale is not None
            out_scale = out_scale.view(torch.float8_e8m0fnu)
        else:
            assert out is None and out_scale is None
        if not step.requests:  # a dummy prefill on a token graph
            if fused or h16_inverse:
                self._zero_mxfp8(out, out_scale)
                return None
            return query
        if prepared is None:
            prepared = step.attention_inputs
        a8w4, query_fp8, kv, window_kv = prepared
        step.attention_inputs = None
        prefix, prefix_indptr, second, second_indptr = (
            cache.attention_indices(self.spec, step, a8w4=a8w4)
            if queries is None
            else queries.indices(cache, self.spec, a8w4=a8w4)
        )
        flat_query = query.flatten(0, 1)
        pool = cache.main_view(self.spec.kv_owner)
        if cache.packed and not a8w4:
            pool = (pool, cache.ring_view(self.spec.layer_id))
        if h16_inverse:
            positions = (
                cache.rope_positions(step) if queries is None else queries.positions
            )
        kwargs = {"out": flat_query}
        if fused:
            attend = fused_a8w4_attention if a8w4 else fused_sparse_attn_v41_paged_2src
            attending = flat_query
            kwargs = {
                "rope": rope,
                "positions": (
                    cache.rope_positions(step) if queries is None else queries.positions
                ),
                "out": out,
                "out_scale": out_scale,
            }
        elif query_fp8 is not None:
            attend = sparse_attn_v41_paged_2src
            attending = tuple(part.flatten(0, 1) for part in query_fp8)
            if a8w4:
                kwargs["pool_scale_dtype"] = torch.float8_e4m3fn
                if h16_inverse:
                    kwargs["inverse_rope_out"] = (
                        positions,
                        rope.cos_cache,
                        rope.sin_cache,
                        out,
                        out_scale,
                    )
        elif cache.kv_fp8:
            attend = sparse_attn_v41_paged_2src_bf16
            attending = flat_query
        else:
            attend = packed_prefill if cache.packed else sparse_attn_v4_paged_2src
            attending = flat_query
            if cache.packed:
                kwargs["query_tile"] = step.query_tile
        if step.decode:
            cache.write_window(self.spec.layer_id, window_kv, step)
            if cache.packed and not a8w4:
                output = packed_decode(
                    flat_query,
                    pool,
                    prefix,
                    prefix_indptr,
                    self.attn_sink,
                    self.softmax_scale,
                )
            else:
                # The window, this step's rows included, is read through the
                # ring: the second source, beside the selection in the pool.
                ring = cache.ring_view(self.spec.layer_id)
                if fused and not a8w4 and queries is None:
                    kwargs["tail_plan"] = cache.tail_plan(
                        step,
                        self.spec.ratio,
                        flat_query,
                        pool,
                        ring,
                        prefix,
                        prefix_indptr,
                        second,
                        second_indptr,
                    )
                output = attend(
                    attending,
                    pool,
                    prefix,
                    prefix_indptr,
                    ring,
                    second,
                    second_indptr,
                    self.attn_sink,
                    self.softmax_scale,
                    **kwargs,
                )
        else:
            output = attend(
                attending,
                pool,
                prefix,
                prefix_indptr,
                kv if cache.kv_fp8 or a8w4 else kv.flatten(0, -2),
                second,
                second_indptr,
                self.attn_sink,
                self.softmax_scale,
                **kwargs,
            )
            # Preserve the prior ring until every query has consumed its prefix.
            cache.write_window(self.spec.layer_id, window_kv, step)
        if h16_inverse:
            if output is not None:
                _log_h16_decline("metadata or provider" if a8w4 else "not A8W4")
                inverse_rope_group_quant(
                    output.reshape(-1, self.heads, self.head_dim),
                    positions.flatten().contiguous().long(),
                    rope.cos_cache.contiguous(),
                    rope.sin_cache.contiguous(),
                    num_groups=self.groups,
                    quant_group_size=32,
                    x_fp8=out,
                    x_scale=out_scale,
                )
            return None
        return None if fused else output


@functools.cache
def _gfx1250(device):
    return (
        device.type == "cuda"
        and torch.version.hip is not None
        and torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
        == "gfx1250"
    )


@functools.cache
def _log_h16_decline(reason):
    logger.warning(
        "H16 inverse RoPE fusion declined (%s); using separate kernels", reason
    )
