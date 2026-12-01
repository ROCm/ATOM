from typing import TYPE_CHECKING

import aiter
import torch
from aiter import dtypes, fused_qk_norm_rope_cache_quant_shuffle
from aiter.ops.triton.attention.unified_attention import unified_attention
from aiter.ops.triton.fused_kv_cache import fused_qk_rope_reshape_and_cache
from aiter.ops.triton.gluon.pa_decode_gluon import (
    get_recommended_splits,
    pa_decode_gluon_supports_arch,
)
from torch import nn
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase

from atom.config import get_current_atom_config, kv_cache_torch_dtype
from atom.model_ops.attention_mla import MLAModules
from atom.model_ops.base_attention import (
    PA_ASM_MAX_QUERY_GROUP_SIZE,
    _flydsl_arch_supported,
    cp_mha_gather_cache,
    flydsl_decode_seqs,
    gluon_decode_over_limit,
    run_pa_decode,
    run_pa_fwd_asm,
)
from atom.plugin.vllm.attention.backend import (
    AiterMhaBackendForVllm,
    AiterMhaFlexibleBlockBackendForVllm,
)
from atom.plugin.vllm.attention.layer_common import (
    _register_vllm_static_forward_context,
)
from atom.utils import envs

if TYPE_CHECKING:
    from atom.plugin.vllm.attention.metadata import (
        AiterMhaMetadataForVllm,
    )

ATOM_USE_GLUON_PA_DECODE = envs.ATOM_USE_GLUON_PA_DECODE

# the dispatch rule is based on the kernel benchmark result
#  of gluon/asm pa with model-specific shapes
_GLUON_PA_DECODE_BS_MAPPING = {
    "qwen3_moe": 64,
    "glm4_moe": 32,
    "minimax_m2": 16,
}
_NO_PS_FIXED_SPLITS = 64


def _init_vllm_mha_layer_state(
    layer,
    *,
    layer_name: str,
    kv_cache_dtype: str,
    calculate_kv_scales: bool,
    quant_config,
) -> None:
    from vllm.model_executor.layers.attention.attention import _init_kv_cache_quant
    from vllm.utils.torch_utils import kv_cache_dtype_str_to_dtype

    atom_config = get_current_atom_config()
    vllm_config = atom_config.plugin_config.vllm_config

    layer.layer_name = layer_name
    layer.kv_cache_dtype = kv_cache_dtype
    layer.kv_cache_torch_dtype = kv_cache_dtype_str_to_dtype(
        kv_cache_dtype, vllm_config.model_config
    )
    layer.calculate_kv_scales = calculate_kv_scales
    layer.quant_config = quant_config
    layer.kv_cache = torch.tensor([])

    _init_kv_cache_quant(layer, quant_config, layer_name)


def _set_default_mha_scales(layer) -> None:
    from vllm.model_executor.layers.attention.attention import set_default_quant_scales

    set_default_quant_scales(layer, register_buffer=False)
    if hasattr(layer, "_o_scale_float"):
        layer._o_scale_float = None


def _mha_backend_for_layer(layer_num: int, hf_config):
    num_hidden_layers = int(getattr(hf_config, "num_hidden_layers", 1 << 30))
    if layer_num >= num_hidden_layers:
        return AiterMhaFlexibleBlockBackendForVllm
    return AiterMhaBackendForVllm


class AttentionForVllmMHA(nn.Module, AttentionLayerBase):
    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
        alibi_slopes: list[float] | None = None,
        kv_cache_dtype="bf16",
        layer_num=0,
        use_mla: bool = False,
        mla_modules: MLAModules | None = None,
        sinks: nn.Parameter | None = None,
        per_layer_sliding_window: int | None = None,
        rotary_emb: torch.nn.Module | None = None,
        prefix: str | None = None,
        q_norm: torch.nn.Module | None = None,
        k_norm: torch.nn.Module | None = None,
        **kwargs,
    ):
        from vllm.v1.attention.backend import AttentionType

        atom_config = get_current_atom_config()
        cache_config = atom_config.plugin_config.vllm_cache_config
        quant_config = atom_config.plugin_config.vllm_quant_config
        hf_config = atom_config.hf_config

        layer_name = prefix if prefix is not None else f"MHA_{layer_num}"
        cache_dtype = (
            cache_config.cache_dtype if cache_config is not None else kv_cache_dtype
        )
        calculate_kv_scales = (
            getattr(cache_config, "calculate_kv_scales", False)
            if cache_config is not None
            else False
        )

        self.head_size_v = head_dim
        self.attn_type = AttentionType.DECODER
        self.attn_backend = _mha_backend_for_layer(layer_num, hf_config)
        self.has_sink = sinks is not None
        self.dtype = torch.get_default_dtype()

        nn.Module.__init__(self)
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.head_size = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.alibi_slopes = alibi_slopes
        self.k_cache = self.v_cache = torch.tensor([])
        self.max_model_len = 0
        self.k_scale = self.v_scale = None
        self.device = "cuda:" + str(torch.cuda.current_device())
        self.layer_num = layer_num
        self.kv_scale_float = (
            torch.finfo(torch.float8_e4m3fn).max / torch.finfo(aiter.dtypes.fp8).max
            if cache_dtype == "fp8"
            else 1.0
        )
        # On device: this is aliased into self.per_tensor_scale and reaches
        # fused_qk_rope_reshape_and_cache, which dereferences it in the kernel.
        self.kv_scale = torch.tensor(
            self.kv_scale_float, dtype=torch.float32, device=self.device
        )
        # Set by _ensure_kv_scale on the first fp8 allocation; stays None for
        # every other cache dtype, which the triton path relies on.
        self.per_tensor_scale = None
        self.per_token_quant = True
        self.sinks = sinks
        self.sliding_window = (
            per_layer_sliding_window if per_layer_sliding_window is not None else -1
        )
        self.rotary_emb = rotary_emb
        self.q_norm = q_norm
        self.k_norm = k_norm
        self.use_flash_layout = False
        self.supports_quant_query_input = False

        self.model_type = getattr(hf_config, "model_type", "")

        _init_vllm_mha_layer_state(
            self,
            layer_name=layer_name,
            kv_cache_dtype=cache_dtype,
            calculate_kv_scales=calculate_kv_scales,
            quant_config=quant_config,
        )

        _register_vllm_static_forward_context(self)

    @property
    def impl(self):
        return self

    def get_attn_backend(self):
        return self.attn_backend

    def process_weights_after_loading(
        self, act_dtype: torch.dtype = torch.bfloat16
    ) -> None:
        _set_default_mha_scales(self)

    def calc_kv_scales(self, query, key, value):
        self._q_scale.copy_(torch.abs(query).max() / self.q_range)
        self._k_scale.copy_(torch.abs(key).max() / self.k_range)
        self._v_scale.copy_(torch.abs(value).max() / self.v_range)
        self._q_scale_float = self._q_scale.item()
        self._k_scale_float = self._k_scale.item()
        self._v_scale_float = self._v_scale.item()
        self.calculate_kv_scales = False

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        positions: torch.Tensor = None,
        q_scale: torch.Tensor | None = None,
        qkv: torch.Tensor = None,
        **kwargs,
    ):
        if self.calculate_kv_scales and key is not None and value is not None:
            self.calc_kv_scales(query, key, value)
        return torch.ops.aiter.atom_vllm_mha_attention(
            query,
            key,
            value,
            self.kv_cache,
            self.layer_name,
            positions,
            q_scale,
            qkv,
        )

    def _split_kv_cache(
        self, kv_cache: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Split vLLM 0.29's ``[B, 2, N, C]`` page view into K/V page planes.

        0.29 gives K and V a head slot each inside the block (see
        ``AiterMhaBackendForVllm.customize_spec``), so a block's bytes read
        ``[K page | V page]``. ATOM's kernels instead address K and V with the
        same page id in two separate tensors, so view the cache as a flat run of
        ``2 * B`` half-pages and hand out two windows one half-page apart: block
        ``b`` is row ``2 * b`` of both planes, which is why the metadata builder
        doubles the block table and rebases the slot mapping.
        """
        num_blocks, num_slots, block_size, _ = kv_cache.shape
        assert (
            num_slots == 2
        ), f"ATOM MHA expects a [B, 2, N, C] KV page view, got {tuple(kv_cache.shape)}"
        flat = kv_cache.view(num_blocks * 2, block_size, self.num_kv_heads, -1)
        return flat[:-1], flat[1:]

    def _ensure_kv_scale(
        self, num_pages: int, num_kv_heads: int, block_size: int
    ) -> None:
        """Size the per-half-page fp8 scale rows to *this* KV cache.

        One scale row per half-page, windowed exactly like the K/V planes of
        `_split_kv_cache`, so a page id or a slot indexes cache and scale the
        same way.

        Keyed on the page count rather than on "not allocated yet": vLLM 0.29
        captures cudagraphs against a *profiling* KV cache
        (`profile_cudagraph_memory`, run before `determine_available_memory`
        decides how much cache fits), so a buffer sized on the first forward
        belongs to a cache that is thrown away. The real cache has far more
        pages, and the rope/cache kernel would then index the stale scale rows
        far out of bounds.
        """
        if self.kv_cache_dtype != "fp8":
            return
        wanted = (num_pages + 1, num_kv_heads, block_size)
        if self.k_scale is not None and tuple(self.kv_scale.shape) == wanted:
            return
        if self.per_tensor_scale is None:
            # The original kv_scale is the per-tensor scale, of value one.
            self.per_tensor_scale = self.kv_scale
        self.kv_scale = torch.zeros(*wanted, dtype=dtypes.fp32, device=self.device)
        self.k_scale = self.kv_scale[:-1]
        self.v_scale = self.kv_scale[1:]

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        """Bind the cache and size the fp8 scales against it.

        Allocating the scales here rather than on the first forward keeps them
        out of the cudagraph pool: vLLM 0.29 runs warmup and graph capture
        after the KV cache is bound, so a first-forward allocation would land
        inside a capture and hand out memory the graph replay later reuses.
        """
        super().bind_kv_cache(kv_cache)
        if self.kv_cache_dtype != "fp8":
            return
        # Only the `[num_blocks, 2, block_size, ...]` layout customize_spec asks
        # for can be split here; anything else is left to forward_impl, which
        # sizes the scales from the views it actually uses.
        if kv_cache.dim() != 4 or kv_cache.shape[1] != 2:
            return
        k_cache, _ = self._split_kv_cache(kv_cache)
        num_pages, block_size, num_kv_heads, _ = k_cache.shape
        self._ensure_kv_scale(num_pages, num_kv_heads, block_size)

    def rope_cache(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        qkv: torch.Tensor,
        position: torch.Tensor,
        attention_metadata: "AiterMhaMetadataForVllm",
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        k_scale: torch.Tensor,
        v_scale: torch.Tensor,
        flash_layout: bool = False,
    ):
        num_pages, block_size, num_kv_heads, head_size = k_cache.shape
        x = 16 // k_cache.element_size()

        if not flash_layout:
            new_key_cache = k_cache.view(
                num_pages, num_kv_heads, head_size // x, block_size, x
            )
            new_value_cache = v_cache.view(
                num_pages, num_kv_heads, block_size // x, head_size, x
            )
        else:
            new_key_cache = k_cache
            new_value_cache = v_cache

        # if flash kv_cache layout, the shape of kv_cache is:
        #
        # key_cache:   [num_blocks, block_size, num_kv_heads, head_size]
        # value_cache: [num_blocks, num_kv_heads, head_size, block_size]
        #
        # if not, the shape is:
        #
        # key_cache:   [num_blocks, num_kv_heads, head_size // x, block_size, x]
        # value_cache: [num_blocks, num_kv_heads, head_size, block_size]
        #
        # and the origin kv cache layout in fwd_args is not flash

        attn_metadata = attention_metadata
        slot_mapping = attn_metadata.slot_mapping[: q.shape[0]]

        # The AITER asm paged-attention kernel only has a bf16/bf16 variant for
        # kernel block size 16. When the KV cache uses a different block size
        # (e.g. the Eagle3 draft sharing the model's block 128 so it can join
        # vLLM's uniform-type per-layer-tensor KV cache group instead of
        # collapsing to a singleton group), asm has no kernel and the worker
        # crashes or silently produces incorrect output. The Triton path
        # (insert + decode) is block-size agnostic, so route every non-16 cache
        # through Triton, including fp8 hybrid-model pages.
        use_triton_attn = (
            self.sliding_window != -1 or self.head_dim != 128 or block_size != 16
        )
        self.use_triton_attn = use_triton_attn

        if (
            self.rotary_emb is not None
            and self.q_norm is not None
            and self.k_norm is not None
        ):
            from atom.model_ops.layernorm import GemmaRMSNorm

            if isinstance(self.q_norm, GemmaRMSNorm):
                # GemmaRMSNorm (1+w) path — use the Triton fused kernel
                from atom.model_ops.triton_fused_qkv_norm_rope_cache import (
                    triton_fused_norm_rope_cache,
                )

                q_size = self.num_heads * self.head_dim
                kv_size = self.num_kv_heads * self.head_dim
                q = q.view(-1, q_size)
                k = k.view(-1, kv_size)
                v = v.view(-1, kv_size)

                q, k = triton_fused_norm_rope_cache(
                    q,
                    k,
                    v,
                    position,
                    q_norm=self.q_norm,
                    k_norm=self.k_norm,
                    rotary_emb=self.rotary_emb,
                    num_heads=self.num_heads,
                    num_kv_heads=self.num_kv_heads,
                    head_dim=self.head_dim,
                    k_cache=new_key_cache,
                    v_cache=new_value_cache,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    slot_mapping=slot_mapping,
                    kv_cache_dtype=self.kv_cache_dtype,
                )
                # Reshape q, k for attention: [T, num_heads, head_dim]
                q = q.view(-1, self.num_heads, self.head_dim)
                k = k.view(-1, self.num_kv_heads, self.head_dim)
                v = v.view(-1, self.num_kv_heads, self.head_dim)
            else:
                # Standard RMSNorm — use existing aiter kernel
                fused_qk_norm_rope_cache_quant_shuffle(
                    q=q,
                    k=k,
                    v=v,
                    num_heads_q=self.num_heads,
                    num_heads_k=self.num_kv_heads,
                    num_heads_v=self.num_kv_heads,
                    head_dim=self.head_dim,
                    eps=self.q_norm.eps,
                    qw=self.q_norm.weight,
                    kw=self.k_norm.weight,
                    cos_sin_cache=self.rotary_emb.cos_sin_cache,
                    is_neox_style=self.rotary_emb.is_neox_style,
                    pos_ids=position,
                    k_cache=new_key_cache,
                    v_cache=new_value_cache,
                    slot_mapping=slot_mapping,
                    kv_cache_dtype=(
                        "auto" if self.kv_cache_dtype == "bf16" else self.kv_cache_dtype
                    ),
                    k_scale=k_scale,
                    v_scale=v_scale,
                )
        elif use_triton_attn and self.rotary_emb is not None:
            # `per_tensor_scale` is only populated for fp8 KV caches (see
            # forward_impl). For a bf16 cache (e.g. the Eagle3 draft routed here
            # because its block size != 16) it is absent and unused, since
            # apply_scale below is False for non-fp8 dtypes.
            k_scale = v_scale = getattr(self, "per_tensor_scale", None)
            self.per_token_quant = False
            q, k, _k_cache, _v_cache = fused_qk_rope_reshape_and_cache(
                q,
                k,
                v,
                new_key_cache,
                new_value_cache,
                slot_mapping,
                position,
                self.rotary_emb.cos_cache,
                self.rotary_emb.sin_cache,
                k_scale,
                v_scale,
                self.rotary_emb.is_neox_style,
                flash_layout=flash_layout,
                apply_scale=self.kv_cache_dtype.startswith("fp8"),
                offs=None,
                q_out=q,
                k_out=k,
                output_zeros=False,
            )
        else:
            # for asm paged attention
            asm_layout = True
            if use_triton_attn:
                asm_layout = False
            if self.rotary_emb is not None:
                assert position is not None
                q, k = self.rotary_emb(position, q, k)
            if self.q_norm is not None:
                q = self.q_norm(q)
            if self.k_norm is not None:
                k = self.k_norm(k)
            new_value_cache = new_value_cache.view(
                num_pages, num_kv_heads, head_size, block_size
            )
            if self.kv_cache_dtype == "fp8":
                aiter.reshape_and_cache_with_pertoken_quant(
                    k,
                    v,
                    new_key_cache,
                    new_value_cache,
                    k_scale,
                    v_scale,
                    slot_mapping,
                    asm_layout=asm_layout,
                )
            else:
                aiter.reshape_and_cache(
                    k,
                    v,
                    new_key_cache,
                    new_value_cache,
                    slot_mapping,
                    kv_cache_dtype="auto",
                    k_scale=None,
                    v_scale=None,
                    asm_layout=True,
                )

        return q, k, v, k_cache, v_cache, k_scale, v_scale

    def paged_attention_triton(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        k_scale: torch.Tensor,
        v_scale: torch.Tensor,
        num_decodes: int,
        out: torch.Tensor,
        attn_metadata: "AiterMhaMetadataForVllm",
        ps: bool = True,
    ):
        # q.shape[0] == num_decodes * max_query_len for MTP (one row per decode
        # token, query_len > 1). For non-MTP it equals num_decodes (query_len = 1).
        # pa_decode_gluon handles multi-token causal masking internally when
        # `query_length > 1` is passed.
        _, num_q_heads_total, _ = q.shape
        _, num_kv_heads, _, _, _ = k_cache.shape
        # Only reached through _dispatch_decode_backend, which asserts
        # decode_metadata is present and reads the same field to pick this
        # function -- so no default, and one read per step rather than two.
        decode_metadata = attn_metadata.decode_metadata
        max_qlen = decode_metadata.max_query_len
        assert num_q_heads_total % num_kv_heads == 0

        seq_lens = attn_metadata.seq_lens[:num_decodes]
        block_tables = attn_metadata.block_table[:num_decodes]

        context_partition_size = 256

        use_ps = True
        if use_ps:
            max_context_partition_num = get_recommended_splits(
                num_decodes, num_kv_heads
            )
        else:
            max_context_partition_num = _NO_PS_FIXED_SPLITS

        if self.sliding_window > 0:
            max_context_partition_num = 1
            context_partition_size = 128

        compute_type = (
            aiter.dtypes.fp8
            if self.kv_cache_dtype.startswith("fp8")
            else torch.bfloat16
        )

        if k_scale is not None and k_scale.numel() > 1:
            k_scale = k_scale.unsqueeze(-1)
            v_scale = v_scale.unsqueeze(-1)

        # Kernel takes natural q layout [batch * query_length, num_q_heads, head_size].
        # aiter's pa_decode_gluon derives batch_size = q.shape[0] // query_length,
        # reshapes to [batch, query_length, num_kv_heads, group, head_size], and
        # sizes the scratch it allocates from that batch and query_length * group.
        run_pa_decode(
            output=out,
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            context_lens=seq_lens,
            block_tables=block_tables,
            softmax_scale=self.scale,
            max_seqlen_q=max_qlen,  # query_length handles multi-token causal mask.
            max_context_partition_num=max_context_partition_num,
            context_partition_size=context_partition_size,
            compute_type=compute_type,
            q_scale=None,
            k_scale=k_scale if self.kv_cache_dtype.startswith("fp8") else None,
            v_scale=v_scale if self.kv_cache_dtype.startswith("fp8") else None,
            alibi_slopes=None,
            sinks=self.sinks,
            sliding_window=self.sliding_window,
            ps=use_ps,
            # Not yet measured at aiter's default plan ceiling.
            plan_partition_cap=max_context_partition_num,
        )
        return out

    def paged_attention_asm(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        k_scale: torch.Tensor,
        v_scale: torch.Tensor,
        num_decodes: int,
        attn_metadata: "AiterMhaMetadataForVllm",
        out: torch.Tensor,
    ):
        # Same as paged_attention_triton: only reached through the decode
        # dispatcher, which has already asserted decode_metadata is present.
        decode_metadata = attn_metadata.decode_metadata
        max_qlen = decode_metadata.max_query_len
        qo_indptr = decode_metadata.query_start_loc
        run_pa_fwd_asm(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            block_tables=attn_metadata.block_table[:num_decodes],
            context_lens=attn_metadata.seq_lens[:num_decodes],
            k_scale=k_scale,
            v_scale=v_scale,
            out=out,
            qo_indptr=qo_indptr,
            max_qlen=max_qlen,
            high_precision=0,
        )

    def extend_for_sliding_window(
        self,
        attn_metadata: "AiterMhaMetadataForVllm",
        query: torch.Tensor,
        key_cache,
        value_cache,
        output: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        max_seqlen_q: int,
        block_table: torch.Tensor,
        k_scale: torch.Tensor | None,
        v_scale: torch.Tensor | None,
    ):
        assert attn_metadata.extend_metadata is not None
        assert attn_metadata.extend_metadata.chunk_context_metadata is not None
        chunked_metadata = attn_metadata.extend_metadata.chunk_context_metadata
        swa_metadata = chunked_metadata.swa_metadata
        assert swa_metadata is not None
        swa_cu_seqlens = swa_metadata.swa_cu_seqlens
        swa_seq_starts = swa_metadata.swa_seq_starts
        swa_batch_id_per_k_token = swa_metadata.swa_batch_id_per_k_token
        swa_max_seqlens = swa_metadata.swa_max_seqlens
        swa_total_tokens = swa_metadata.swa_total_tokens
        key_fetched, value_fetched = (
            swa_metadata.swa_workspace[0],
            swa_metadata.swa_workspace[1],
        )

        cp_mha_gather_cache(
            key_cache=key_cache,
            value_cache=value_cache,
            key=key_fetched,
            value=value_fetched,
            block_tables=block_table,
            k_scales=k_scale,
            v_scales=v_scale,
            cu_seqlens_kv=swa_cu_seqlens,
            batch_id_per_k_token=swa_batch_id_per_k_token,
            seq_starts=swa_seq_starts,
            dequant=self.kv_cache_dtype.startswith("fp8"),
            kv_cache_layout="SHUFFLE",
            total_tokens=swa_total_tokens,
            per_token_quant=self.per_token_quant,
        )

        sliding_window = (
            (self.sliding_window, 0, 0)
            if self.sliding_window is not None
            else (-1, -1, 0)
        )
        aiter.flash_attn_varlen_func(
            q=query,
            k=key_fetched,
            v=value_fetched,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=swa_cu_seqlens,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=swa_max_seqlens,
            min_seqlen_q=1,
            dropout_p=0.0,
            softmax_scale=self.scale,
            causal=True,
            window_size=sliding_window,
            alibi_slopes=self.alibi_slopes,
            sink_ptr=self.sinks,
            return_lse=False,
            out=output,
        )

    def extend_forward(
        self,
        attn_metadata: "AiterMhaMetadataForVllm",
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        output: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        min_seqlen_q: int,
        block_table: torch.Tensor,
        slot_mapping: torch.Tensor,
        k_scale: torch.Tensor | None,
        v_scale: torch.Tensor | None,
    ):
        from vllm.v1.attention.ops.merge_attn_states import merge_attn_states

        if self.sliding_window != -1:
            self.extend_for_sliding_window(
                attn_metadata,
                query,
                key_cache,
                value_cache,
                output,
                cu_seqlens_q,
                max_seqlen_q,
                block_table,
                k_scale,
                v_scale,
            )
            return
        out, lse = aiter.flash_attn_varlen_func(
            q=query,
            k=key,
            v=value,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_q,
            min_seqlen_q=min_seqlen_q,
            dropout_p=0.0,
            softmax_scale=self.scale,
            causal=True,
            sink_ptr=self.sinks,
            alibi_slopes=self.alibi_slopes,
            return_lse=True,
        )
        assert attn_metadata.extend_metadata is not None
        chunk_context_metadata = attn_metadata.extend_metadata.chunk_context_metadata
        num_chunks = chunk_context_metadata.num_chunks
        workspace = chunk_context_metadata.workspace
        cu_seqlens_kv = chunk_context_metadata.cu_seq_lens_chunk
        max_seqlens = chunk_context_metadata.max_seq_lens
        chunk_starts = chunk_context_metadata.chunk_starts
        batch_id_per_k_token = chunk_context_metadata.batch_id_per_k_token
        total_token_per_batch = chunk_context_metadata.total_token_per_batch
        key_fetched, value_fetched = workspace[0], workspace[1]
        chunked_output = None
        chunked_lse = None
        for chunk_idx in range(num_chunks):
            cp_mha_gather_cache(
                key_cache=key_cache,
                value_cache=value_cache,
                key=key_fetched,
                value=value_fetched,
                block_tables=block_table,
                k_scales=k_scale,
                v_scales=v_scale,
                cu_seqlens_kv=cu_seqlens_kv[chunk_idx],
                batch_id_per_k_token=batch_id_per_k_token[chunk_idx],
                seq_starts=chunk_starts[chunk_idx],
                dequant=self.kv_cache_dtype.startswith("fp8"),
                kv_cache_layout="SHUFFLE",
                total_tokens=total_token_per_batch[chunk_idx],
                per_token_quant=self.per_token_quant,
            )

            suf_out, suf_lse = aiter.flash_attn_varlen_func(
                q=query,
                k=key_fetched,
                v=value_fetched,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_kv[chunk_idx],
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlens[chunk_idx],
                min_seqlen_q=min_seqlen_q,
                dropout_p=0.0,
                softmax_scale=self.scale,
                causal=False,
                window_size=(-1, -1, 0),
                sink_ptr=self.sinks,
                alibi_slopes=self.alibi_slopes,
                return_lse=True,
            )

            if chunked_output is None:
                chunked_output = suf_out
                chunked_lse = suf_lse
            else:
                tmp_output = torch.empty_like(out)
                tmp_lse = torch.empty_like(lse)
                merge_attn_states(
                    output=tmp_output,
                    output_lse=tmp_lse,
                    prefix_output=chunked_output,
                    prefix_lse=chunked_lse,
                    suffix_output=suf_out,
                    suffix_lse=suf_lse,
                )
                chunked_output = tmp_output
                chunked_lse = tmp_lse

        if chunked_output is None:
            # num_chunks == 0: no request in this segment has any KV preceding
            # its queries, so the causal pass over the new tokens is already the
            # whole answer and there is no prefix to merge.
            output.copy_(out)
            return

        merge_attn_states(
            output=output,
            prefix_output=chunked_output,
            prefix_lse=chunked_lse,
            suffix_output=out,
            suffix_lse=lse,
        )

    def _flydsl_takes_decode(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        num_decodes: int,
        out: torch.Tensor,
        attn_metadata: "AiterMhaMetadataForVllm",
        ps: bool = True,
    ) -> bool:
        """On GPUs without gluon decode (e.g. gfx1250), check whether FlyDSL accepts this call.

        ATOM_USE_UNIFIED_ATTN keeps the call on unified_attention.
        """
        if (
            envs.ATOM_USE_UNIFIED_ATTN
            or pa_decode_gluon_supports_arch()
            or self.sliding_window > 0
        ):
            return False
        decode_metadata = attn_metadata.decode_metadata
        max_qlen = decode_metadata.max_query_len
        seq_lens = attn_metadata.seq_lens[:num_decodes]
        block_tables = attn_metadata.block_table[:num_decodes]
        num_kv_heads = k_cache.shape[1]
        max_context_partition_num = (
            get_recommended_splits(num_decodes, num_kv_heads)
            if ps
            else _NO_PS_FIXED_SPLITS
        )
        is_fp8_kv = self.kv_cache_dtype.startswith("fp8")
        compute_type = aiter.dtypes.fp8 if is_fp8_kv else torch.bfloat16
        return bool(
            flydsl_decode_seqs(
                output=out,
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                context_lens=seq_lens,
                block_tables=block_tables,
                max_seqlen_q=max_qlen,
                max_context_partition_num=max_context_partition_num,
                context_partition_size=256,
                compute_type=compute_type,
                q_scale=None,
                alibi_slopes=self.alibi_slopes,
                sinks=self.sinks,
                sliding_window=self.sliding_window,
                ps=ps,
            )
        )

    def _reject_per_token_scales_on_unified(
        self,
        k_scale: torch.Tensor | None,
        v_scale: torch.Tensor | None,
    ) -> None:
        """unified_attention carries one descale per tensor, not per-token scales."""
        if (k_scale is not None and k_scale.numel() > 1) or (
            v_scale is not None and v_scale.numel() > 1
        ):
            if not pa_decode_gluon_supports_arch():
                if not _flydsl_arch_supported():
                    raise NotImplementedError(
                        f"layer {self.layer_num} cannot decode its per-token FP8 KV "
                        "cache on this GPU: neither gluon nor FlyDSL paged decode "
                        "supports this architecture, and unified_attention cannot "
                        "carry per-token KV scales"
                    )
                reason = (
                    "set ATOM_PA_FLYDSL=1"
                    if not envs.ATOM_PA_FLYDSL
                    else "FlyDSL paged decode did not take this call"
                )
                raise NotImplementedError(
                    f"layer {self.layer_num} cannot decode its per-token FP8 KV "
                    f"cache on this GPU: {reason}, unified_attention cannot "
                    "carry per-token KV scales, and there is no gluon fallback"
                )
            raise NotImplementedError(
                f"layer {self.layer_num} takes unified_attention for decode, "
                "which cannot carry its per-token KV scales"
            )

    def paged_attention_unified(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        k_scale: torch.Tensor | None,
        v_scale: torch.Tensor | None,
        num_decodes: int,
        out: torch.Tensor,
        attn_metadata: "AiterMhaMetadataForVllm",
        ps: bool = True,
    ):
        """Decode through AITER Triton unified_attention on the 5D SHUFFLE KV cache.

        Handles architectures without gluon PA decode (e.g. RDNA4 / gfx1201, and
        gfx1250 calls declined by FlyDSL), queries past gluon's MTP group limit,
        and explicit ATOM_USE_UNIFIED_ATTN opt-in.
        """
        if self._flydsl_takes_decode(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            num_decodes=num_decodes,
            out=out,
            attn_metadata=attn_metadata,
            ps=ps,
        ):
            return self.paged_attention_triton(
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                k_scale=k_scale,
                v_scale=v_scale,
                num_decodes=num_decodes,
                out=out,
                attn_metadata=attn_metadata,
                ps=ps,
            )

        self._reject_per_token_scales_on_unified(k_scale, v_scale)

        decode_metadata = attn_metadata.decode_metadata
        seq_lens = attn_metadata.seq_lens[:num_decodes]
        block_tables = attn_metadata.block_table[:num_decodes]
        cu_seqlens_q = decode_metadata.query_start_loc
        sliding_window = (
            (self.sliding_window - 1, 0) if self.sliding_window > 0 else (-1, -1)
        )
        is_fp8_kv = self.kv_cache_dtype.startswith("fp8")
        k_descale = (
            (k_scale if k_scale is not None else self.kv_scale) if is_fp8_kv else None
        )
        v_descale = (
            (v_scale if v_scale is not None else self.kv_scale) if is_fp8_kv else None
        )

        unified_attention(
            q=q,
            k=k_cache,
            v=v_cache,
            out=out,
            cu_seqlens_q=cu_seqlens_q,
            seqused_k=seq_lens,
            max_seqlen_q=decode_metadata.max_query_len,
            max_seqlen_k=decode_metadata.max_seq_len,
            softmax_scale=self.scale,
            causal=True,
            alibi_slopes=self.alibi_slopes,
            window_size=sliding_window,
            block_table=block_tables,
            softcap=0,
            q_descale=None,
            k_descale=k_descale,
            v_descale=v_descale,
            sinks=self.sinks,
            shuffled_kv_cache=True,
        )
        return out

    def _dispatch_decode_backend(self, num_decodes, max_qlen):
        # Route GPUs without gluon PA decode (e.g. RDNA4 / gfx1201; on gfx1250
        # paged_attention_unified delegates FlyDSL-eligible calls back to
        # paged_attention_triton), queries past gluon's MTP group limit, and
        # explicit ATOM_USE_UNIFIED_ATTN opt-in through unified_attention.
        if (
            envs.ATOM_USE_UNIFIED_ATTN
            or not pa_decode_gluon_supports_arch()
            or gluon_decode_over_limit(max_qlen, self.num_heads, self.num_kv_heads)
        ):
            return self.paged_attention_unified
        gluon_pa_decode_bs = _GLUON_PA_DECODE_BS_MAPPING.get(self.model_type, -1)
        if self.use_triton_attn:
            return self.paged_attention_triton
        if ATOM_USE_GLUON_PA_DECODE and num_decodes <= gluon_pa_decode_bs:
            return self.paged_attention_triton
        # Past ASM's envelope prefer the wider kernel: ASM would silently fall
        # back to one built for a different qlen rather than refuse.
        asm_group = int(max_qlen) * (self.num_heads // self.num_kv_heads)
        if asm_group > PA_ASM_MAX_QUERY_GROUP_SIZE:
            return self.paged_attention_triton
        return self.paged_attention_asm

    def forward_impl(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: "AiterMhaMetadataForVllm" = None,
        position: torch.Tensor = None,
        q_scale: torch.Tensor = None,
        qkv: torch.Tensor = None,
        output: torch.Tensor = None,
    ):
        # create the output here, it use query shape
        num_tokens = query.shape[0]
        output_dtype = query.dtype
        output_shape = torch.Size((num_tokens, self.num_heads * self.head_size))
        output = torch.empty(output_shape, dtype=output_dtype, device=query.device)

        # dummy run will skip attention in cuda graph capture phase
        if attn_metadata is None:
            return output.fill_(0)

        # vLLM's compiled unified_attention custom op does not pass positions into
        # impl.forward. ATOMModelBase stashes them on vLLM ForwardContext as
        # additional_kwargs["atom_positions"] (see atom/plugin/vllm/model_wrapper.py).
        if position is None:
            from vllm.forward_context import (
                get_forward_context as get_vllm_forward_context,
            )
            from vllm.forward_context import (
                is_forward_context_available,
            )

            if is_forward_context_available():
                position = get_vllm_forward_context().additional_kwargs.get(
                    "atom_positions"
                )
        if position is None:
            sfc = get_current_atom_config().compilation_config.static_forward_context
            position = sfc.get("positions")
        query = query.view(-1, self.num_heads, self.head_dim)
        key = key.view(-1, self.num_kv_heads, self.head_dim)
        value = value.view(-1, self.num_kv_heads, self.head_dim)
        output = output.view(-1, self.num_heads, self.head_dim)

        num_actual_tokens = attn_metadata.num_actual_tokens
        k_cache, v_cache = self._split_kv_cache(kv_cache)
        num_pages, block_size, num_kv_heads, _ = k_cache.shape

        if self.kv_cache_dtype == "fp8":
            target_dtype = kv_cache_torch_dtype(self.kv_cache_dtype)
            k_cache = k_cache.view(target_dtype)
            v_cache = v_cache.view(target_dtype)

        self._ensure_kv_scale(num_pages, num_kv_heads, block_size)

        # as vLLM cuda graph capture padding mechanism, here split the qkvo with
        # the actual tokens
        query = query[:num_actual_tokens]
        # vLLM can call plugin attention without fused qkv/position tensors for
        # some dense-model paths (for example Llama). Slice them only when present.
        if qkv is not None:
            qkv = qkv[:num_actual_tokens]
        if position is not None:
            position = position[:num_actual_tokens]
        if key is not None:
            key = key[:num_actual_tokens]
        if value is not None:
            value = value[:num_actual_tokens]
        output_actual_tokens = output[:num_actual_tokens]
        # rope and cache flush fusion. ATOM always use shuffle layout for kv cache
        result = self.rope_cache(
            q=query,
            k=key,
            v=value,
            qkv=qkv,
            position=position,
            attention_metadata=attn_metadata,
            k_cache=k_cache,
            v_cache=v_cache,
            k_scale=self.k_scale,
            v_scale=self.v_scale,
            flash_layout=False,
        )
        query, key, value, k_cache, v_cache, k_scale, v_scale = result

        num_decodes = attn_metadata.num_decodes
        num_prefills = attn_metadata.num_prefills
        num_extends = attn_metadata.num_extends

        num_decode_tokens = attn_metadata.num_decode_tokens
        num_extend_tokens = attn_metadata.num_extend_tokens

        num_pages, block_size, num_kv_heads, head_size = k_cache.shape
        x = 16 // k_cache.element_size()
        new_key_cache = k_cache.view(
            num_pages, num_kv_heads, head_size // x, block_size, x
        )
        new_value_cache = v_cache.view(
            num_pages, num_kv_heads, block_size // x, head_size, x
        )
        # calculate for prefills
        if num_prefills > 0:
            assert attn_metadata.prefill_metadata is not None

            # prefill part is after decode and extend
            prefill_query = query[num_decode_tokens + num_extend_tokens :]
            prefill_key = key[num_decode_tokens + num_extend_tokens :]
            prefill_value = value[num_decode_tokens + num_extend_tokens :]

            sliding_window = (
                (self.sliding_window, 0, 0)
                if self.sliding_window is not None
                else (-1, -1, 0)
            )

            aiter.flash_attn_varlen_func(
                q=prefill_query,
                k=prefill_key,
                v=prefill_value,
                cu_seqlens_q=attn_metadata.prefill_metadata.query_start_loc,
                cu_seqlens_k=attn_metadata.prefill_metadata.query_start_loc,
                max_seqlen_q=attn_metadata.prefill_metadata.max_query_len,
                max_seqlen_k=attn_metadata.prefill_metadata.max_seq_len,
                min_seqlen_q=1,
                dropout_p=attn_metadata.dropout_p,
                softmax_scale=self.scale,
                causal=True,
                window_size=sliding_window,
                alibi_slopes=None,
                sink_ptr=self.sinks,
                out=output_actual_tokens[num_decode_tokens + num_extend_tokens :],
            )

        # calculate for extends
        if num_extends > 0:
            assert attn_metadata.extend_metadata is not None
            extend_tokens_slice = slice(
                num_decode_tokens, num_decode_tokens + num_extend_tokens
            )
            extend_reqs_slice = slice(num_decodes, num_decodes + num_extends)
            extend_querys = query[extend_tokens_slice]
            extend_keys = key[extend_tokens_slice]
            extend_values = value[extend_tokens_slice]
            extend_outputs = output[extend_tokens_slice]
            extend_block_table = attn_metadata.block_table[extend_reqs_slice]
            extend_slot_mapping = attn_metadata.slot_mapping[extend_tokens_slice]
            self.extend_forward(
                attn_metadata=attn_metadata,
                query=extend_querys,
                key=extend_keys,
                value=extend_values,
                key_cache=new_key_cache,
                value_cache=new_value_cache,
                output=extend_outputs,
                cu_seqlens_q=attn_metadata.extend_metadata.query_start_loc,
                max_seqlen_q=attn_metadata.extend_metadata.max_query_len,
                max_seqlen_k=attn_metadata.extend_metadata.max_seq_len,
                min_seqlen_q=1,
                block_table=extend_block_table,
                slot_mapping=extend_slot_mapping,
                k_scale=k_scale,
                v_scale=v_scale,
            )

        # calculate for decodes
        if num_decodes > 0:
            assert attn_metadata.decode_metadata is not None

            decode_backend_func = self._dispatch_decode_backend(
                num_decodes, attn_metadata.decode_metadata.max_query_len
            )
            decode_backend_func(
                q=query[:num_decode_tokens],
                k_cache=new_key_cache,
                v_cache=new_value_cache,
                k_scale=k_scale,
                v_scale=v_scale,
                num_decodes=num_decodes,
                out=output_actual_tokens[:num_decode_tokens],
                attn_metadata=attn_metadata,
            )

        output = output.view(-1, self.num_heads * self.head_dim)

        return output

    def get_kv_cache_spec(self, vllm_config):
        from vllm.v1.attention.backend import AttentionType
        from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec

        assert self.attn_type == AttentionType.DECODER
        block_size = vllm_config.cache_config.block_size
        # `self.sliding_window` uses -1 (not None) as the "no sliding window"
        # sentinel. Only emit a SlidingWindowSpec for a *real* window (> 0);
        # otherwise emit FullAttentionSpec.
        #
        # As Eagle3 draft has no sliding window, it must be a FullAttentionSpec.
        # MLAAttentionSpec (M3's sparse indexer cache) subclasses FullAttentionSpec,
        # so a spec set of {full/sparse target, full draft} stays uniform-type and
        # vLLM allocates a separate KV tensor per layer.
        if self.sliding_window is not None and self.sliding_window > 0:
            return SlidingWindowSpec(
                block_size=block_size,
                num_kv_heads=self.num_kv_heads,
                head_size=self.head_size,
                dtype=self.kv_cache_torch_dtype,
                sliding_window=self.sliding_window,
            )
        return FullAttentionSpec(
            block_size=block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_size,
            head_size_v=self.head_size_v,
            dtype=self.kv_cache_torch_dtype,
        )
