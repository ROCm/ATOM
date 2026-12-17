# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SGLang pool ownership and fixed memory cost for the complete AITER indexer."""

import functools
import logging
from contextlib import nullcontext

import torch

from atom.utils import envs

logger = logging.getLogger(__name__)
RING_SLOTS = 8


def _enabled():
    from atom.plugin.sglang.register import _is_atom_external_model_enabled

    return envs.ATOM_QSA_AITER_INDEXER and _is_atom_external_model_enabled()


def pending_bytes(request_slots, target_layers, draft_layers=0):
    """Each pool owns one shared three-axis RoPE ring and per-layer BF16 keys."""
    pools = int(target_layers > 0) + int(draft_layers > 0)
    return (
        request_slots
        * RING_SLOTS
        * ((target_layers + draft_layers) * 128 * 2 + pools * 3 * 8)
    )


def resize_pending_ring(pool):
    """Replace the host's initial four-slot ring before it can hold live state."""
    if getattr(pool, "_atom_qsa_ring_slots", None) == RING_SLOTS:
        return
    from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE

    owner = pool.full_kv_pool
    rows = pool.qsa_num_request_slots * RING_SLOTS
    with (
        owner.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE),
        (
            torch.cuda.use_mem_pool(owner.custom_mem_pool)
            if owner.enable_custom_mem_pool
            else nullcontext()
        ),
    ):
        pool.qsa_key_state_buffer_pool = [
            key.new_zeros((rows, 1, 128)) for key in pool.qsa_key_state_buffer_pool
        ]
        pool.qsa_rope_position_buffer = pool.qsa_rope_position_buffer.new_zeros(
            (rows, 3)
        )
    pool._atom_qsa_ring_slots = RING_SLOTS
    k_bytes, v_bytes = pool.get_kv_size_bytes()
    pool.mem_usage = (k_bytes + v_bytes) / (1 << 30)


def _reserve_bytes(kvc, available_bytes):
    from sglang.srt.layers.attention.qsa.config import parse_qsa_profile
    from sglang.srt.model_executor.pool_configurator import DefaultPoolConfigurator
    from sglang.srt.runtime_context import get_disagg, get_model, get_schedule, get_spec

    profile = parse_qsa_profile(kvc.model_config.hf_config)
    if profile is None or kvc.is_draft_worker:
        return 0
    if (profile.kv_heads, profile.head_dim, profile.compress_ratio, profile.budget) != (
        1,
        128,
        4,
        2048,
    ):
        raise ValueError("ATOM_QSA_AITER_INDEXER=1 requires the BF16 Qwen QSA layout")
    if get_model().qsa_indexer_dtype not in ("auto", "bfloat16"):
        raise ValueError(
            "ATOM_QSA_AITER_INDEXER=1 requires --qsa-indexer-dtype bfloat16"
        )
    spec = get_spec()
    if (spec.speculative_num_draft_tokens or 1) > 4 or (
        spec.speculative_eagle_topk or 1
    ) != 1:
        raise ValueError(
            "The eight-slot AITER QSA ring supports MTP topk=1 and at most four rows per request"
        )
    target_layers = sum(
        kvc.layer_info.start_layer <= layer < kvc.layer_info.end_layer
        for layer in kvc.mambaish_config.full_attention_layer_ids
    )
    draft_layers = 0
    if kvc.spec_algorithm.is_eagle() or kvc.spec_algorithm.is_standalone():
        draft_layers = int(kvc.spec_aux_config.eagle_draft_num_layers or 0)
    # The standard host coefficient already charges compressed target + draft
    # keys. Only pending state and the compressed padding page remain fixed.
    provisional = DefaultPoolConfigurator(kvc).calculate_pool_sizes(
        available_bytes, get_schedule().page_size
    )
    request_slots = kvc.resolve_max_num_reqs(provisional.max_total_num_tokens) + 1
    disagg = get_disagg()
    if disagg.disaggregation_mode == "decode" or disagg.enable_pd_role_switch:
        request_slots += int(disagg.disaggregation_decode_extra_slots or 0)
    result = pending_bytes(request_slots, target_layers, draft_layers)
    result += get_schedule().page_size * 64 * (target_layers + draft_layers)
    logger.info(
        "AITER QSA memory: reuse host compressed keys; reserve %d bytes for "
        "%d request slots, eight-slot rings and compressed padding "
        "(target=%d, draft=%d layers)",
        result,
        request_slots,
        target_layers,
        draft_layers,
    )
    return result


def install():
    """Install once; all hooks remain inert outside the opted-in ATOM plugin."""
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
    from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool

    if getattr(QSATokenToKVPool, "_atom_complete_indexer_installed", False):
        return
    original_init = QSATokenToKVPool.__init__
    original_pending = QSATokenToKVPool.get_qsa_pending_state_buf_infos
    original_profile = KVCacheConfigurator._profile_available_bytes

    @functools.wraps(original_init)
    def init(self, *args, **kwargs):
        active = _enabled()
        if active:
            from atom.model_ops.qwen4_exp.ops.aiter_indexer import check_device

            check_device(kwargs["device"])
            if (
                kwargs["page_size"] != 64
                or kwargs["qsa_compress_ratio"] != 4
                or kwargs["qsa_index_kv_heads"] != 1
                or kwargs["qsa_index_head_dim"] != 128
                or kwargs["qsa_token_topk"] != 2048
                or kwargs.get("qsa_indexer_dtype", torch.bfloat16) != torch.bfloat16
            ):
                raise ValueError(
                    "AITER QSA needs BF16 index keys, page-size=64, D128 and ratio4"
                )
        original_init(self, *args, **kwargs)
        if active:
            resize_pending_ring(self)

    @functools.wraps(original_pending)
    def pending(self):
        if getattr(self, "_atom_qsa_ring_slots", None) != RING_SLOTS:
            return original_pending(self)
        if not self.full_attention_layer_id_mapping:
            return [], [], []
        return self._get_paged_state_buf_infos(
            [*self.qsa_key_state_buffer_pool, self.qsa_rope_position_buffer], RING_SLOTS
        )

    @functools.wraps(original_profile)
    def profile(self, *args, **kwargs):
        available = original_profile(self, *args, **kwargs)
        return (
            max(0, available - _reserve_bytes(self, available))
            if _enabled()
            else available
        )

    QSATokenToKVPool.__init__ = init
    QSATokenToKVPool.get_qsa_pending_state_buf_infos = pending
    KVCacheConfigurator._profile_available_bytes = profile
    QSATokenToKVPool._atom_complete_indexer_installed = True
