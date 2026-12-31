# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MiniMax-M3's startup checks on a ``Config``, run from ``Config.__post_init__``
the way DeepSeek-V4.1's are (``models/deepseek_v41/config.py``). GPU-free: it
imports neither the model nor AITER until the architecture check needs it."""

from atom.config import FP4_CACHE_DTYPES
from atom.utils import envs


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


def pool_index_cp_refusal(config) -> str | None:
    """Why indexer context parallelism cannot run over an NVFP4 index beside the NVFP4
    K/V pool, or None with any other index."""
    if envs.ATOM_M3_SPARSE_KV_NVFP4 and config.index_cache_dtype == "nvfp4":
        return (
            "aiter scores no shard of the NVFP4 index beside the NVFP4 K/V pool "
            "(ATOM_M3_SPARSE_KV_NVFP4)"
        )
    return None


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


def _mha_page_region_refusal(config) -> str | None:
    """Why MiniMax-M3 cannot run over a transport declaring
    ``restricts_mha_page_regions``, or None. Only fp8 KV with fp8 index keys and
    no speculative draft has been validated on that path."""
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

    if config.kv_cache_dtype in FP4_CACHE_DTYPES or not config.kv_transfer_config:
        # an FP4 KV keeps its own transport rules (`_fp4_kv_refusal`)
        return None
    restrictors = KVConnectorFactory.topology_mha_page_region_restrictors(config)
    if not restrictors:
        return None
    who = ", ".join(restrictors)
    if config.kv_cache_dtype != "fp8" or config.index_cache_dtype != "fp8":
        return (
            f"MiniMax-M3 over {who} (--kv-transfer-config): it runs with "
            "--kv-cache-dtype fp8 and --index-cache-dtype fp8 only, got "
            f"--kv-cache-dtype {config.kv_cache_dtype} and "
            f"--index-cache-dtype {config.index_cache_dtype}"
        )
    if config.speculative_config is not None:
        return (
            f"MiniMax-M3 over {who} (--kv-transfer-config): it runs without a "
            "speculative draft, which is not in the layout that was run"
        )
    return None


def _nvfp4_pool_refusal(config) -> str | None:
    """Why the NVFP4 K/V pool (``ATOM_M3_SPARSE_KV_NVFP4``) cannot run here, or None.

    gfx1250 only: gfx950 has the NVFP4 pages of ``--kv-cache-dtype nvfp4``. The vLLM /
    SGLang bridges bind caches of their own and would silently keep fp8.
    """
    from aiter.jit.utils.chip_info import get_gfx_runtime

    from atom.config import is_plugin_mode
    from atom.distributed.ulysses_sp import sp_head_shards
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
    from atom.model_ops.minimax_m3.geometry import SPARSE_BLOCK_SIZE
    from atom.models.minimax_m3.index_schedule import reuses_index_topk

    if is_plugin_mode():
        return "it does not run under the vLLM/SGLang bridges"
    if config.kv_cache_dtype != "fp8":
        # the --kv-cache-dtype fp4 / nvfp4 page formats are another layout
        return f"it needs --kv-cache-dtype fp8, got {config.kv_cache_dtype}"
    if config.index_cache_dtype == "fp4":
        # aiter has no gfx1250 scorer for MXFP4 index pages
        return "it needs an fp8, bf16 or nvfp4 index cache, got --index-cache-dtype fp4"
    if config.kv_cache_block_size != SPARSE_BLOCK_SIZE:
        return (
            f"it needs --block-size {SPARSE_BLOCK_SIZE}, got "
            f"{config.kv_cache_block_size}"
        )
    if (
        config.kv_transfer_config
        and not KVConnectorFactory.topology_moves_nvfp4_planes(config)
    ):
        movers = KVConnectorFactory.nvfp4_plane_connectors()
        leaves = KVConnectorFactory.leaf_connectors(config) or ()
        others = sorted({name for name, _ in leaves} - set(movers))
        return (
            "it runs with KV offload or --kv-transfer-config only under "
            + ", ".join(movers)
            + (f", not under {', '.join(others)}" if others else "")
        )
    arch = get_gfx_runtime()  # the live GPU, as below
    if arch != "gfx1250":
        return f"it needs gfx1250, got {arch}"
    text = getattr(config.hf_config, "text_config", None) or config.hf_config
    for name in ("sequence", "decode_context", "prefill_context"):
        # context parallelism: as for the FP4 caches below, the sparse readers have none
        if getattr(config, f"{name}_parallel_size") > 1:
            flag = name.replace("_", "-")
            return f"it does not run with --{flag}-parallel-size > 1"
    if config.enable_tbo or config.enable_tbo_decode:
        # both micro-batches would write through the one staging buffer
        return "it does not run with --enable-tbo"
    # DP attention runs every rank at TP 1; the engine sets that after this check.
    shards = 1 if config.enable_dp_attention else config.tensor_parallel_size
    q_heads, _ = sp_head_shards(text.num_attention_heads, shards)
    kv_heads, _ = sp_head_shards(text.num_key_value_heads, shards)
    if q_heads != 16 * kv_heads:
        return (
            "it needs 16 query heads per KV head on a rank, got "
            f"{q_heads} and {kv_heads} with the attention split over {shards} ranks"
        )
    if reuses_index_topk(text):
        # such a layer writes its K/V without the index columns
        return "it does not cover layers that reuse another layer's top-k"
    if config.index_cache_dtype == "nvfp4":
        return _nvfp4_pool_index_refusal(config, kv_heads)
    return None


def _nvfp4_pool_index_refusal(config, index_heads: int) -> str | None:
    """Why ``--index-cache-dtype nvfp4`` cannot run beside the NVFP4 K/V pool on a rank
    of ``index_heads`` index heads, or None: what aiter's gfx1250 scorers do not take.
    """
    import torch
    from aiter.ops.flydsl.index_score_decode import MAX_ROWS

    index = "with --index-cache-dtype nvfp4 it"
    if config.torch_dtype != torch.bfloat16:  # their query's dtype
        return f"{index} needs a bfloat16 model, got {config.torch_dtype}"
    if (
        config.decode_context_parallel_size > 1
        or config.prefill_context_parallel_size > 1
    ):
        # they read a rank's keys as the whole context, like the FP4 pages' on gfx950
        return f"{index} does not run under decode or prefill context parallelism"
    spec = config.speculative_config
    queries = 1 + (spec.num_speculative_tokens if spec is not None else 0)
    if index_heads * queries > MAX_ROWS:
        return (
            f"{index} takes {MAX_ROWS} (index head, query token) pairs a request in a "
            f"decode step, got {index_heads} x {queries}: lower --num-speculative-tokens"
        )
    return None


def validate_runtime_config(config):
    """Refuse MiniMax-M3's FP4 caches (``--kv-cache-dtype fp4|nvfp4`` and
    ``--index-cache-dtype fp4|nvfp4``) where they cannot run, at startup rather
    than in the first forward. The rules, stated here and in the configuration guide
    (the pool's in the environment variable table) and nowhere else; nothing falls
    back to FP8:

    - both caches: native ATOM (not the vLLM/SGLang bridges), ``--block-size 128``,
      gfx950, no decode or prefill context parallelism (the writer stores a rank's own tokens
      only and the sparse readers take global lengths: M3 has no DCP gather/merge);
    - an FP4 KV also: the same FP4 index cache (the default when omitted, an explicit other value is refused;
      MXFP4 and NVFP4 never pair),
      every attention layer an indexed sparse one (M3.1), a bf16 model, no sequence parallelism, no KV offload
      or ``--kv-transfer-config`` (an NVFP4 KV excepted where every transport, ``multi`` expanded, is
      registered with ``moves_nvfp4_pages``), and no speculative draft left with FP4 KV;
    - the NVFP4 K/V pool (``ATOM_M3_SPARSE_KV_NVFP4``): `_nvfp4_pool_refusal`'s rules,
      among them KV offload or ``--kv-transfer-config`` only where every transport is
      registered with ``moves_nvfp4_planes``. It runs under fp8 dtypes, so the MoRIIO rule
      below admits it: its regions name its layout, and a peer without the pool is refused
      at the handshake. An NVFP4 index beside it (gfx1250) has these rules in place of the
      ones above, and `_nvfp4_pool_index_refusal`'s.

    Over a transport declaring ``restricts_mha_page_regions`` (MoRIIO), only fp8 KV
    with fp8 index keys and no speculative draft is admitted; any other dtype is
    refused at startup.
    """
    if envs.ATOM_M3_SPARSE_KV_NVFP4:
        why = _nvfp4_pool_refusal(config)
        if why is not None:
            raise ValueError(f"ATOM_M3_SPARSE_KV_NVFP4: {why}")
    why = _mha_page_region_refusal(config)
    if why is not None:
        raise ValueError(why)
    from atom.config import is_plugin_mode

    kv, index = config.kv_cache_dtype, config.index_cache_dtype
    if envs.ATOM_M3_SPARSE_KV_NVFP4 or (
        kv not in FP4_CACHE_DTYPES and index not in FP4_CACHE_DTYPES
    ):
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
        # without the pool above, the NVFP4 index feeds the NVFP4 sparse attention only:
        # there is no emit of the page-16 table from it, and no run of it beside another
        # KV is wired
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
