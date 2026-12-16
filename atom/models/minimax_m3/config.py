# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MiniMax-M3's startup checks on a ``Config``, run from ``Config.__post_init__``
the way DeepSeek-V4.1's are (``models/deepseek_v41/config.py``). GPU-free: it
imports neither the model nor AITER until the architecture check needs it."""

from atom.config import FP4_CACHE_DTYPES


def nvfp4_pages_move(config) -> bool:
    """Whether this config's NVFP4 KV and index pages move under every transport it
    runs: each registered with ``moves_nvfp4_pages``."""
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

    return config.kv_cache_dtype == "nvfp4" and (
        KVConnectorFactory.topology_moves_nvfp4_pages(config)
    )


def draft_dtype_moves(config) -> bool:
    """Whether an own-pool draft may keep a KV dtype other than the target's under this
    config's transports: a DSpark draft beside an NVFP4 KV, every transport registered
    with ``moves_own_dtype_draft``."""
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

    spec = config.speculative_config
    return (
        config.kv_cache_dtype == "nvfp4"
        and spec is not None
        and spec.method == "dspark"
        and KVConnectorFactory.topology_moves_own_dtype_draft(config)
    )


def every_attention_layer_sparse(text_config) -> bool:
    """Whether every attention layer is an indexed sparse one (MiniMax-M3.1).

    Dense attention is a layer the model's freq marks 0 (M3's original checkpoints
    have them). Read exactly: ``use_sparse_attention`` and one literal 1 a layer,
    since the model treats any non-zero as indexed sparse and another meaning must
    not pass as one.
    """
    layers = getattr(text_config, "num_hidden_layers", None)
    sparse_cfg = getattr(text_config, "sparse_attention_config", None) or {}
    freq = sparse_cfg.get("sparse_attention_freq")
    return bool(
        sparse_cfg.get("use_sparse_attention")
        and isinstance(freq, (list, tuple))
        and isinstance(layers, int)
        and len(freq) == layers
        and all(type(v) is int and v == 1 for v in freq)
    )


def _fp4_kv_refusal(config) -> str | None:
    """Why ``--kv-cache-dtype fp4|nvfp4`` cannot run this MiniMax-M3 here, or None.

    The FP4 (MXFP4 / NVFP4) KV has a writer and a reader only for indexed sparse layers
    (M3.1: every layer), so nothing falls back to FP8 for a layer or page it cannot
    hold: refused.
    """
    import torch

    if config.torch_dtype != torch.bfloat16:
        # aiter's FP4 writers and sparse PA only handle bf16; an fp16 model fails in its
        # first forward.
        return f"it needs a bfloat16 model, got {config.torch_dtype}"
    if config.kv_transfer_config and not nvfp4_pages_move(config):
        # Not verified: MXFP4 pages under any transport, NVFP4 pages under one
        # not registered with moves_nvfp4_pages.
        if config.kv_cache_dtype == "nvfp4":
            from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

            return (
                "it runs with KV offload or --kv-transfer-config only under "
                + ", ".join(KVConnectorFactory.nvfp4_page_connectors())
            )
        return "it does not run with KV offload or --kv-transfer-config"
    if config.sequence_parallel_size > 1:
        # Ulysses leaves a top-k reusing layer's qkv without index columns; the fused
        # FP4 writer checks the row width and needs them.
        return "it does not run with --sequence-parallel-size > 1"
    spec = config.speculative_config
    if spec is not None and spec.draft_kv_dtype in FP4_CACHE_DTYPES:
        # An FP4 dtype (either) is left only on a draft in the target's pool (MTP),
        # which has no FP4 attention impl to write its rows; an own-pool draft is bf16
        # and passes.
        return "the speculative draft would have FP4 KV, which it has no layout for"

    text = getattr(config.hf_config, "text_config", None) or config.hf_config
    if not every_attention_layer_sparse(text):
        return (
            "it needs every one of num_hidden_layers attention layers to be an "
            "indexed sparse one (sparse_attention_config.use_sparse_attention and "
            "a sparse_attention_freq of exactly 1 per layer, as MiniMax-M3.1); "
            "dense attention layers have no FP4 writer or reader"
        )
    return None


# The KV transfers a sharded index cache runs under, with the save policies each
# takes (None: any). Each moves a rank's whole scheduler-block entry -- its KV head's
# 128 x N tokens and the index rows of the one sub-block it owns -- as opaque bytes,
# one shard per rank, keyed by the global tokens of the entry; a rank loads back the
# object it stored, so the index rows land on their owner again. The in-process
# tier only with lazy saves: its eager form keeps a copy of what HBM holds (an
# inclusive tier no larger than HBM adds nothing; `design/tp_c128_cache_policy_1215.md`)
# and is not validated with the shards.
INDEX_DCP_OFFLOAD: dict[str, tuple[str, ...] | None] = {
    "lmcache_offload": ("lazy",),
    "lmcache_mp": None,
}


def index_dcp_transfer_refusal(config, shards: int) -> str | None:
    """Why ``config``'s ``--kv-transfer-config`` cannot move a sharded index cache
    of ``shards`` ranks, or None (no transfer, or one of `INDEX_DCP_OFFLOAD`).

    Its chunk must be whole scheduler blocks of ``128 x shards`` tokens: an object
    is then a whole number of entries, so the index rows it carries are the
    owner's whole sub-blocks. The lazy tier stores exactly one entry an object
    (`LazySaveSchedulerMixin` checks the same at its start, with a less specific
    message), the MP server whole entries.
    """
    if not config.kv_transfer_config:
        return None
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
    from atom.kv_transfer.offload.config import (
        lmcache_chunk_tokens,
        lmcache_save_policy,
    )

    entry = 128 * shards
    for name, sub in KVConnectorFactory.leaf_connectors(config) or [("?", config)]:
        kvc = sub.kv_transfer_config or {}
        if name not in INDEX_DCP_OFFLOAD:
            return (
                f"--kv-transfer-config {name} does not move its pages: only an "
                f"offload tier is wired ({', '.join(INDEX_DCP_OFFLOAD)}), whose "
                "objects are a rank's whole entries; a P/D transfer or another "
                "tier would have to describe the owner-only index rows"
            )
        role = str(kvc.get("kv_role", "")).strip().casefold()
        if role != "offload":
            return (
                f"{name} runs as an offload tier only (kv_role offload), not {role!r}"
            )
        policies = INDEX_DCP_OFFLOAD[name]
        if policies is not None:
            policy = lmcache_save_policy(kvc)
            if policy not in policies:
                return (
                    f"{name} runs with save_policy {' / '.join(policies)} only, not "
                    f"{policy!r}: the eager tier is not validated with the shards"
                )
        chunk = lmcache_chunk_tokens(kvc)
        exact = policies is not None
        if (chunk != entry) if exact else (chunk % entry):
            return (
                f"{name}'s LMCache chunk is {chunk} tokens; it must be "
                f"{'' if exact else 'a multiple of '}{entry} (a scheduler block of "
                f"128 x {shards} tokens, so an object holds whole index sub-blocks)"
            )
    return None


def index_dcp_refusal(
    config, *, gfx: str, sparse_kv_nvfp4: bool, mono: bool, plugin: bool
) -> str | None:
    """Why ``--decode-context-parallel-size`` cannot shard this MiniMax-M3's index
    cache, or None (``models/minimax_m3/index_shards`` says what it does).

    M3's KV-cache DCP is the index cache's alone: at TP == num_key_value_heads a
    rank holds one KV head, so no K/V byte is replicated over TP and only the
    indexer keys are. Read off ``config`` before `Config.fold_m3_index_dcp`
    rewrites it; ``gfx``, ``sparse_kv_nvfp4`` (``ATOM_M3_SPARSE_KV_NVFP4``),
    ``mono`` (``ATOM_MONO_ENABLE``) and ``plugin`` are passed in so the check
    stays a pure function.
    """
    dcp = config.decode_context_parallel_size
    tp = config.tensor_parallel_size
    text = getattr(config.hf_config, "text_config", None) or config.hf_config
    heads = getattr(text, "num_key_value_heads", 0)
    if plugin:
        return "the vLLM/SGLang bridges bind their own index cache"
    if not every_attention_layer_sparse(text):
        return (
            "it needs every attention layer to be an indexed sparse one (M3.1): a "
            "dense layer has no index cache to shard and keeps its K/V whole"
        )
    if tp != heads:
        # tp > heads replicates K/V too (a token split would then save them, which
        # this does not do); tp < heads puts several heads on a rank, which the
        # indexer-CP candidate exchange (the reader of the shards) rejects.
        return (
            f"it needs --tensor-parallel-size == num_key_value_heads ({heads}), got "
            f"{tp}: one KV head a rank, so only the index keys are replicated"
        )
    if dcp != tp:
        return (
            f"it shards the index over the whole TP group (the indexer-CP group); "
            f"--decode-context-parallel-size must be {tp}, got {dcp}"
        )
    if gfx != "gfx1250":
        return f"the sharded index is read by the gfx1250 CP scorers, not {gfx}"
    from atom.config import M3_V4G_INDEX_DTYPE

    if not (
        config.kv_cache_dtype == "fp8"
        and sparse_kv_nvfp4
        and config.index_cache_dtype == M3_V4G_INDEX_DTYPE
    ):
        return (
            "it runs on the gfx1250 NVFP4 stack only: --kv-cache-dtype fp8, "
            f"ATOM_M3_SPARSE_KV_NVFP4=1, --index-cache-dtype {M3_V4G_INDEX_DTYPE} "
            f"(got {config.kv_cache_dtype}, ATOM_M3_SPARSE_KV_NVFP4="
            f"{int(sparse_kv_nvfp4)}, {config.index_cache_dtype})"
        )
    if config.kv_cache_block_size != 128:
        return (
            "it needs --block-size 128 (a scheduler block becomes 128 x "
            f"{dcp} tokens), got {config.kv_cache_block_size}"
        )
    if config.dcp_config.interleave_size != 1:
        return "dcp_config.interleave_size is the MLA token interleave; leave it 1"
    transfer = index_dcp_transfer_refusal(config, dcp)
    if transfer is not None:
        return transfer
    if config.prefill_context_parallel_size > 1 or config.sequence_parallel_size > 1:
        return "it does not run with PCP or Ulysses sequence parallelism"
    if config.pipeline_parallel_size > 1:
        return "it does not run with pipeline parallelism"
    if config.enable_dp_attention:
        return "--enable-dp-attention runs attention at TP 1 (all heads, no replica)"
    if config.enable_tbo_decode:
        return "decode TBO (--enable-tbo all) is not wired for the sharded index"
    if mono:
        return "the M3 mono decode reads the whole index cache; set ATOM_MONO_ENABLE=0"
    spec = config.speculative_config
    if spec is not None and spec.method != "dspark":
        return f"speculative method {spec.method} is not wired (DSpark only)"
    dspark = getattr(config, "dspark", None)
    if getattr(dspark, "draft_window_state", False):
        # the ring's entries would be 128 x N tokens; only the paged draft
        # (`DraftKvBuilder`, an entry of N target pages) is wired
        return "--dspark-config draft_window_state is not wired with it yet"
    return None


def validate_runtime_config(config):
    """Refuse MiniMax-M3's FP4 caches (``--kv-cache-dtype fp4|nvfp4`` and
    ``--index-cache-dtype fp4|nvfp4``) where they cannot run, at startup rather
    than in the first forward. The rules, stated here and in the configuration guide
    and nowhere else; nothing falls back to FP8:

    - both caches: native ATOM (not the vLLM/SGLang bridges), ``--block-size 128``,
      gfx950, no decode or prefill context parallelism (the writer stores a rank's own tokens
      only and the sparse readers take global lengths: M3 has no DCP gather/merge);
    - an FP4 KV also: the same FP4 index cache (the default when omitted, an explicit other value is refused;
      MXFP4 and NVFP4 never pair),
      every attention layer an indexed sparse one (M3.1), a bf16 model, no sequence parallelism, no KV offload
      or ``--kv-transfer-config`` (an NVFP4 KV excepted where every transport, ``multi`` expanded, is
      registered with ``moves_nvfp4_pages``), and no speculative draft left with FP4 KV.
    """
    from atom.config import is_plugin_mode

    kv, index = config.kv_cache_dtype, config.index_cache_dtype
    if kv not in FP4_CACHE_DTYPES and index not in FP4_CACHE_DTYPES:
        return
    if is_plugin_mode():
        raise ValueError(
            "FP4 (MXFP4 / NVFP4) KV / index caches do not run under the "
            "vLLM/SGLang bridges"
        )
    if config.decode_context_parallel_size > 1:
        raise ValueError(
            "FP4 KV / index caches do not run with --decode-context-parallel-size "
            f"{config.decode_context_parallel_size} (> 1): M3's sparse readers have "
            "no DCP gather/merge over the rank-local keys"
        )
    if config.prefill_context_parallel_size > 1:
        # a PCP rank's q rows are a shard of what the sparse metadata covers, which
        # `_metadata_rows` asserts against (with or without TBO)
        raise ValueError(
            "FP4 KV / index caches do not run with --prefill-context-parallel-size "
            f"{config.prefill_context_parallel_size} (> 1)"
        )
    if kv in FP4_CACHE_DTYPES and index != kv:
        # an FP4 KV runs with its own FP4 index only: no other pairing has been
        # validated. An FP4 index under a different FP4 KV is no pairing either.
        raise ValueError(
            f"--kv-cache-dtype {kv} needs --index-cache-dtype {kv}, got {index}"
        )
    if index == "nvfp4" and kv != "nvfp4":
        # the NVFP4 index feeds the NVFP4 sparse attention only: there is no emit of
        # the page-16 table from it, and no run of it beside another KV is wired
        raise ValueError(
            f"--index-cache-dtype nvfp4 needs --kv-cache-dtype nvfp4, got {kv}"
        )
    if kv in FP4_CACHE_DTYPES:
        why = _fp4_kv_refusal(config)
        if why is not None:
            raise ValueError(f"--kv-cache-dtype {kv}: {why}")
    block_size = config.kv_cache_block_size
    from atom.model_ops.minimax_m3.geometry import SPARSE_BLOCK_SIZE

    if block_size != SPARSE_BLOCK_SIZE:
        raise ValueError(
            f"FP4 pages are {SPARSE_BLOCK_SIZE} tokens; --block-size is {block_size}"
        )
    # The live GPU, not `get_gfx()`, which follows GPU_ARCHS (a build setting).
    from aiter.jit.utils.chip_info import get_gfx_runtime

    arch = get_gfx_runtime()
    if arch != "gfx950":
        raise ValueError(f"FP4 KV / index caches need gfx950, got {arch}")
