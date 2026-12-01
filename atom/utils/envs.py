# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""Centralized environment variable definitions for ATOM.

All ATOM-specific environment variables are defined in the
``environment_variables`` dict below.  Access them via attribute syntax::

    from atom.utils import envs
    if envs.ATOM_PROFILER_MORE:
        ...

Values are evaluated lazily on first access via ``__getattr__``.  To add a
new variable, append an entry to ``environment_variables`` with a lambda that
reads ``os.getenv`` and returns the typed value.

Third-party / dependency env vars (NCCL, torch, HuggingFace, AITER, FLA) are
documented at the bottom of this file but NOT managed here.
"""

import logging
import math
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

logger = logging.getLogger("atom")


def _positive_float_env(name: str, default: str) -> float:
    raw_value = os.getenv(name, default)
    try:
        value = float(raw_value)
        if math.isfinite(value) and value > 0:
            return value
    except ValueError:
        pass
    logger.warning(
        "Invalid %s=%r: expected a finite positive number; using default %s",
        name,
        raw_value,
        default,
    )
    return float(default)


def _flag_env(name: str, default: str = "0") -> bool:
    # Stripped, and empty reads as off: `VAR=` is how a shell script clears a
    # flag inline, and a bare membership test reads the empty string as ON --
    # the opposite of what the operator wrote. `VAR="off "` did the same.
    raw = os.getenv(name, default).strip().lower()
    return bool(raw) and raw not in ("0", "false", "no", "off")


def _profiler_detail_env(name: str) -> bool:
    # Unset or empty falls back to ATOM_PROFILER_MORE, so the per-option flag
    # always wins when given and ATOM_PROFILER_MORE=1 alone still enables all.
    raw = os.getenv(name) or os.getenv("ATOM_PROFILER_MORE", "0")
    return raw == "1"


def _optional_int_env(name: str, *, min_value: int | None = None) -> int | None:
    """Unset or empty reads as None; anything else must be an integer."""
    raw = os.getenv(name)
    if raw is None or raw == "":
        return None
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return value


def _int_env(name: str, default: int) -> int:
    """Unset or empty reads as ``default``; anything else must be an integer."""
    value = _optional_int_env(name)
    return default if value is None else value


def _int_env_or_default(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning(
            "Invalid %s=%r: expected an integer; using default %d",
            name,
            raw,
            default,
        )
        return default


def _nonnegative_int_env(name: str, default: int) -> int:
    value = _int_env_or_default(name, default)
    if value < 0:
        logger.warning(
            "Invalid %s=%r: expected a nonnegative integer; using default %d",
            name,
            value,
            default,
        )
        return default
    return value


def _finite_float_env(name: str, default: float, *, allow_zero: bool) -> float:
    """Unset or empty reads as ``default``; a set value must be a valid float."""
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if allow_zero and value < 0:
        raise ValueError(f"{name} must be nonnegative")
    if not allow_zero and value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


environment_variables: dict[str, Callable[[], Any]] = {
    # Optional standalone OpenTelemetry tracing (read once per process).
    "ATOM_ENABLE_OTEL_TRACE": lambda: os.getenv("ATOM_ENABLE_OTEL_TRACE", "0").lower()
    in {"1", "true"},
    "ATOM_TRACE_VERSION": lambda: os.getenv("ATOM_TRACE_VERSION", "unknown"),
    # Forward metadata transport: direct or packed. Both keep source checks.
    # Single-member groups and strided bindings retain direct copies.
    "ATOM_H2D_BACKEND": lambda: os.getenv("ATOM_H2D_BACKEND", "packed"),
    # Opt-in single-HCA engine pool: "auto" or explicit comma-separated HCAs.
    "ATOM_MOONCAKE_MATCHED_RAILS": lambda: os.getenv("ATOM_MOONCAKE_MATCHED_RAILS", ""),
    # Prefill (`kv_producer`, plain `mooncake`) only: gather the MLA tokens a
    # DCP decode rank owns into a GPU staging slot and send whole destination
    # pages instead of one RDMA descriptor per token. 0 = per-token path.
    "ATOM_PD_MLA_STAGING": lambda: _flag_env("ATOM_PD_MLA_STAGING", "1"),
    # Decode (`kv_consumer`, DCP > 1) only: give prefill stages partitions of a
    # GPU landing pool, first come, first served (see mla_landing.py). A stage
    # writes a rank's MLA rows packed into one slot with one RDMA descriptor,
    # the decode side scatters them into the paged KV and returns the slot.
    # 0 = staged per-page writes only.
    "ATOM_PD_MLA_LANDING": lambda: _flag_env("ATOM_PD_MLA_LANDING", "1"),
    # Mooncake and MoRIIO P/D: how long a failed transfer may still land. A
    # decode holds a failed receive's KV pages this long before reporting the
    # failure; a Mooncake prefill keeps a landing slot whose write failed out
    # of use this long. 0 = release at once.
    "ATOM_PD_FAILED_WRITE_HOLD_S": lambda: float(
        os.getenv("ATOM_PD_FAILED_WRITE_HOLD_S", "60")
    ),
    # MoRIIO P/D, decode side: "read" (the decode pulls) or "write" (the
    # prefill pushes). Unset = kv_transfer_config's moriio_mode, else read.
    "ATOM_MORIIO_MODE": lambda: os.getenv("ATOM_MORIIO_MODE", ""),
    # MoRIIO P/D: how long a request waits for the handshake with its peer.
    "ATOM_MORIIO_HANDSHAKE_TIMEOUT_S": lambda: float(
        os.getenv("ATOM_MORIIO_HANDSHAKE_TIMEOUT_S", "300")
    ),
    # MoRIIO P/D write mode: a prefill starts no push this long after the
    # decode asked for it.
    "ATOM_MORIIO_WRITE_TIMEOUT_S": lambda: float(
        os.getenv("ATOM_MORIIO_WRITE_TIMEOUT_S", "600")
    ),
    # MoRIIO P/D: log the layers a receive left unchanged (debugging).
    "ATOM_MORIIO_VERIFY": lambda: _flag_env("ATOM_MORIIO_VERIFY", "0"),
    # Protect reused KV prefixes from one-off prefill scans. Opt-in.
    "ATOM_PREFIX_CACHE_POLICY": lambda: os.getenv("ATOM_PREFIX_CACHE_POLICY", "lru"),
    "ATOM_PREFIX_CACHE_PROTECTED_RATIO": lambda: float(
        os.getenv("ATOM_PREFIX_CACHE_PROTECTED_RATIO", "0.5")
    ),
    # DeepSeek-V4 bounded replay: when the compressed history hits further than
    # the nearest state checkpoint by more than the window's receptive field,
    # keep the whole hit and recompute only that field (W + (L-1)(W-1) tokens)
    # to rebuild every layer's window and compressor state exactly.
    "ATOM_DSV4_STATE_REPLAY": lambda: (
        os.getenv("ATOM_DSV4_STATE_REPLAY", "0").lower() in {"1", "true", "yes", "on"}
    ),
    # KV offload without --kv-transfer-config: "lmcache" (in-process LMCache),
    # "lmcache_mp" (standalone `lmcache server`) or "mooncake_store" (a Mooncake
    # Store, no LMCache). Unset = off.
    "ATOM_KV_OFFLOAD": lambda: os.getenv("ATOM_KV_OFFLOAD", ""),
    # JSON object for that connector's kv_connector_extra_config, e.g.
    # {"lmcache.chunk_size": 256}, {"lmcache.mp.port": 5556} or
    # {"mooncake_store.master": "10.0.0.1:26051", ...}.
    "ATOM_KV_OFFLOAD_EXTRA_CONFIG": lambda: os.getenv(
        "ATOM_KV_OFFLOAD_EXTRA_CONFIG", ""
    ),
    # --- Data Parallelism ---
    "ATOM_DP_RANK": lambda: int(os.getenv("ATOM_DP_RANK", "0")),
    "ATOM_DP_RANK_LOCAL": lambda: int(os.getenv("ATOM_DP_RANK_LOCAL", "0")),
    "ATOM_DP_SIZE": lambda: int(os.getenv("ATOM_DP_SIZE", "1")),
    "ATOM_DP_SIZE_LOCAL": lambda: int(os.getenv("ATOM_DP_SIZE_LOCAL", "1")),
    "ATOM_DP_MASTER_IP": lambda: os.getenv("ATOM_DP_MASTER_IP", "127.0.0.1"),
    "ATOM_DP_MASTER_PORT": lambda: int(os.getenv("ATOM_DP_MASTER_PORT", "29500")),
    # Rendezvous base port; set per role when prefill/decode share a node.
    "ATOM_DP_BASE_PORT": lambda: int(os.getenv("ATOM_DP_BASE_PORT", "0")),
    # Token-equivalent cost of one in-flight request for the "least_tokens" DP
    # load-balance strategy. The per-rank load score is
    #   sum(prompt_tokens) + ATOM_DP_LB_REQ_EQUIV * num_in_flight_requests
    # so a larger value biases routing toward request-count balance (decode
    # pressure) and a smaller value toward prompt-token balance (prefill
    # pressure). See engine_core_mgr.CoreManager._select_dp_rank_locked.
    "ATOM_DP_LB_REQ_EQUIV": lambda: int(os.getenv("ATOM_DP_LB_REQ_EQUIV", "512")),
    # Place a new agent session on the lightest DP rank, then keep every later
    # request on that immutable cache owner. Existing sessions never spill;
    # child correlation ids are independently load-placed rather than
    # inheriting their parent's owner.
    "ATOM_DP_SESSION_AFFINITY": lambda: (
        os.getenv("ATOM_DP_SESSION_AFFINITY", "0").lower() in {"1", "true", "yes", "on"}
    ),
    # Place a new sticky session on the DP rank with the least attention load:
    # its queued prefill cost, new * (TOKEN_WEIGHT + cached + new / 2) summed over
    # the requests not yet prefilled, plus CTX_WEIGHT x the context its live
    # sessions own (the cost of their next turns, and its decode attention). A
    # session is live while it was seen in the last SESSION_IDLE_S seconds.
    "ATOM_DP_PLACE_BY_CONTEXT": lambda: _flag_env("ATOM_DP_PLACE_BY_CONTEXT", "0"),
    # DP-attention without expert parallel: every DP rank holds all the routed
    # experts and runs its own tokens through them (no cross-rank gather /
    # reduce-scatter), instead of cutting the experts TP-wise across the DP x TP
    # device space. The DP scheduler (session affinity, placement, prefill
    # balance, lockstep) is unchanged.
    "ATOM_DP_REPLICATE_EXPERTS": lambda: _flag_env("ATOM_DP_REPLICATE_EXPERTS", "0"),
    # With ATOM_DP_REPLICATE_EXPERTS (no cross-rank collective left in a
    # forward): the DP engines step independently -- no per-iteration DP state
    # all_reduce or dummy batches, a per-rank prefill delayer and step shape
    # (no cross-rank padding or prefill cost exchange), no DP metadata in the
    # forward (so no DP-sharded LM head / draft argmax). The router (session
    # affinity, placement) still spreads requests over the ranks.
    "ATOM_DP_INDEPENDENT": lambda: _flag_env("ATOM_DP_INDEPENDENT", "0")
    and _flag_env("ATOM_DP_REPLICATE_EXPERTS", "0"),
    "ATOM_DP_PLACE_TOKEN_WEIGHT": lambda: float(
        os.getenv("ATOM_DP_PLACE_TOKEN_WEIGHT", "53000")
    ),
    "ATOM_DP_PLACE_CTX_WEIGHT": lambda: float(
        os.getenv("ATOM_DP_PLACE_CTX_WEIGHT", "564")
    ),
    "ATOM_DP_PLACE_SESSION_IDLE_S": lambda: float(
        os.getenv("ATOM_DP_PLACE_SESSION_IDLE_S", "120")
    ),
    # --- DP prefill cost balancing (DP attention with more than one rank) ---
    # Under DP attention every rank prefills in the same lockstep step and the
    # step lasts as long as the slowest rank. With the same token budget, a rank
    # whose chunk attends long contexts is that straggler. The ranks exchange
    # the estimated cost of their chunk on the PrefillDelayer's per-tick
    # all_reduce (cost = new tokens x (TOKEN_WEIGHT + prior context + new / 2);
    # estimated only by ranks with prefill work) and on a prefill step aim at
    # min(costliest, mean x (1 + SLACK)): a rank above it takes fewer tokens
    # (never fewer than MIN_TOKENS).
    "ATOM_DP_PREFILL_BALANCE_TOKEN_WEIGHT": lambda: _int_env(
        "ATOM_DP_PREFILL_BALANCE_TOKEN_WEIGHT", 360000
    ),
    "ATOM_DP_PREFILL_BALANCE_SLACK": lambda: float(
        os.getenv("ATOM_DP_PREFILL_BALANCE_SLACK", "0.1")
    ),
    "ATOM_DP_PREFILL_BALANCE_MIN_TOKENS": lambda: _int_env(
        "ATOM_DP_PREFILL_BALANCE_MIN_TOKENS", 4096
    ),
    # Prefix for process titles set via set_process_title (shown in ps/top/rocm-smi)
    "ATOM_PROCESS_NAME_PREFIX": lambda: os.getenv("ATOM_PROCESS_NAME_PREFIX", "ATOM"),
    # SGLang's GLM-5.2 and DeepSeek V4 prefill CP paths still force
    # attention TP size to 1.
    # ATOM remaps the SGLang world into internal TP x PCP groups.
    # 0 means unset.
    "ATOM_SGLANG_PCP_SIZE": lambda: int(os.getenv("ATOM_SGLANG_PCP_SIZE", "0") or "0"),
    # Keep SGLang's tc_piecewise/Inductor compilation path for prefill, but
    # bypass its per-bucket CUDA Graph capture, static-buffer staging, and token
    # padding. This is an experimental ATOM SGLang-plugin-only mode.
    "ATOM_SGLANG_PREFILL_COMPILE_ONLY": lambda: (
        os.getenv("ATOM_SGLANG_PREFILL_COMPILE_ONLY", "0") == "1"
    ),
    # MTP verify under TP: sample the verify rows and the bonus rows in one
    # sampler call with one TP broadcast, instead of two calls, a broadcast of
    # the verify draws and a second one of the accepted tokens.
    "ATOM_SPEC_FUSED_VERIFY_SAMPLE": lambda: (
        os.getenv("ATOM_SPEC_FUSED_VERIFY_SAMPLE", "0") == "1"
    ),
    # Sync sampled token ids across TP ranks with aiter's custom all-gather
    # (rank 0's slice of it) instead of an RCCL broadcast. Bit-exact: the
    # gather is a memcpy. Falls back to the broadcast where the custom gather
    # is unavailable (ATOM_USE_CUSTOM_ALL_GATHER=0, no ca_comm, oversize).
    "ATOM_TP_TOKEN_SYNC_ALLGATHER": lambda: (
        os.getenv("ATOM_TP_TOKEN_SYNC_ALLGATHER", "0") == "1"
    ),
    # Stage each `batch_info` count times the MoE top-k with the counts (one
    # host-to-device copy), and hand it to aiter's fused_moe as
    # `num_valid_routes`: the gfx1250 grouped TP path then skips the
    # `num_local_tokens * topk` multiply it launches in every MoE layer. Needs
    # an aiter whose fused_moe takes `num_valid_routes`; off, nothing passes it.
    # Schedule and dispatch the next step's prefill while a pure decode forward is
    # still in flight (EngineCore._early_prefill_ok gates it: a lone engine or an
    # independent DP rank, ATOM_DP_INDEPENDENT), and let a pure
    # prefill take the previous step's speculative status after its launch
    # instead of before it. Hides the prefill schedule() and the dispatch behind
    # the decode on the GPU.
    "ATOM_EARLY_PREFILL_SCHEDULE": lambda: (
        os.getenv("ATOM_EARLY_PREFILL_SCHEDULE", "0") == "1"
    ),
    "ATOM_MOE_PRECOMPUTED_NVR": lambda: (
        os.getenv("ATOM_MOE_PRECOMPUTED_NVR", "0") == "1"
    ),
    # Broadcast EAGLE3 verification predictions and acceptance decisions from
    # TP rank 0 so every tensor-parallel rank advances with identical results.
    # SGLang lacks this broadcast path; the ATOM plugin adds it to match native
    # ATOM's tensor-parallel verification semantics.
    # Disabled by default because native SGLang normally keeps ranks in sync.
    "ATOM_SGLANG_EAGLE3_TP_VERIFY_BROADCAST": lambda: (
        os.getenv("ATOM_SGLANG_EAGLE3_TP_VERIFY_BROADCAST", "0") == "1"
    ),
    # Dynamic CPP follows SGLang's quadratic chunk-size predictor. This factor
    # interpolates between the configured initial chunk size (0) and the fitted
    # equal-latency size (1). Values around 0.6-0.85 are typically most stable.
    # Read by Config only when dynamic chunking is on and no explicit factor
    # was given.
    "ATOM_DYNAMIC_CHUNKING_SMOOTH_FACTOR": lambda: float(
        os.getenv("ATOM_DYNAMIC_CHUNKING_SMOOTH_FACTOR", "0.75")
    ),
    # --- Compilation & Execution ---
    "ATOM_USE_TRITON_GEMM": lambda: os.getenv("ATOM_USE_TRITON_GEMM", "0") == "1",
    # Qwen3.5: 1x32 MXFP8 language-model projections (attn qkv_proj / o_proj, GDN in_proj /
    # out_proj; not MTP): fp8 e4m3 + one e8m0 scale per 32 K elements on activations and weights,
    # aiter's gfx1250 Gluon gemm_afp8wfp8_preshuffle. Weights quantize at load. Default off.
    "ATOM_MXFP8_1X32": lambda: os.getenv("ATOM_MXFP8_1X32", "0") == "1",
    # With ATOM_MXFP8_1X32: the kernel that produces a projection's input (the MoE-tail RMSNorm,
    # the attention output gate, the GDN verify / chunk_o output kernels) writes it as 1x32 MXFP8
    # itself, bit-identical to its bf16 output followed by the standalone quant. 0 = the
    # standalone quant in the Linear (for A/B).
    "ATOM_MXFP8_1X32_FUSED_ACT_QUANT": lambda: (
        os.getenv("ATOM_MXFP8_1X32_FUSED_ACT_QUANT", "1") == "1"
    ),
    "ATOM_FP8_BLOCKSCALE_USE_E8M0_SCALE": lambda: (
        os.getenv("ATOM_FP8_BLOCKSCALE_USE_E8M0_SCALE", "0") == "1"
    ),
    "ATOM_GROUP32_WEIGHT_PRESHUFFLE": lambda: (
        os.getenv("ATOM_GROUP32_WEIGHT_PRESHUFFLE", "1") == "1"
    ),
    "ATOM_USE_TRITON_MXFP4_BMM": lambda: (
        os.getenv("ATOM_USE_TRITON_MXFP4_BMM", "0") == "1"
    ),
    "ATOM_USE_TRITON_MLA": lambda: os.getenv("ATOM_USE_TRITON_MLA", "0") == "1",
    # Deprecated: use ATOM_MLA_KV_SHUFFLED. Only effective together with
    # ATOM_USE_TRITON_MLA=1.
    "ATOM_USE_TRITON_MLA_SHUFFLE_KV": lambda: (
        os.getenv("ATOM_USE_TRITON_MLA_SHUFFLE_KV", "0") == "1"
    ),
    # Shuffled MLA KV cache: block_size=64 pages, NoPE/RoPE split into 16x16
    # tiles. Independent of the decode kernel.
    # Also set by the legacy ATOM_USE_TRITON_MLA=1 + ATOM_USE_TRITON_MLA_SHUFFLE_KV=1.
    "ATOM_MLA_KV_SHUFFLED": lambda: (
        os.getenv("ATOM_MLA_KV_SHUFFLED", "0") == "1"
        or (
            os.getenv("ATOM_USE_TRITON_MLA", "0") == "1"
            and os.getenv("ATOM_USE_TRITON_MLA_SHUFFLE_KV", "0") == "1"
        )
    ),
    # Run the routed experts with the aiter Triton/gluon MoE kernels instead of
    # FlyDSL fused_moe, on prefill and decode alike. For SiLU models on gfx1250
    # this selects the a8w4 GUGU (gate/up-interleaved) kernel -- the default --
    # which fuses SiLU into GEMM1's write-back and the MXFP8 requant into its
    # epilogue. SwiGLU models (GPT-OSS) and CDNA archs keep the general
    # moe_gemm_a16w4 / a4w4 / a8w4 path. Defaults to on for gfx94x, and for
    # gfx95x when ATOM_USE_TRITON_GEMM is set.
    "ATOM_USE_TRITON_MOE": lambda: os.getenv("ATOM_USE_TRITON_MOE", "0") == "1",
    # Split the routed experts by phase: FlyDSL fused_moe on prefill, the Triton
    # /gluon GUGU kernel on decode. Needs ATOM_USE_TRITON_MOE=1 (it narrows that
    # flag, it cannot enable Triton on its own) plus gfx1250 + ATOM_MOE_GU_ITLV=1
    # + SiLU, because it keeps a single copy of the weights in the FlyDSL layout
    # and hands Triton a zero-copy view of it -- which is only valid where the
    # two preshuffles agree byte-for-byte -- which is what ATOM_MOE_GU_ITLV=1
    # buys, and why the prep asserts it: only the interleaved layout is shared,
    # so at ATOM_MOE_GU_ITLV=0 the FlyDSL prep and the Triton view disagree.
    # tests/test_mxfp4_triton_moe_decode.py runs both real preps and compares.
    #
    # Arms under EP as well as TP, at both EP entry points -- the modular-kernel
    # (transport) path and the local no-transport one build the same views.
    "ATOM_USE_TRITON_MOE_DECODE": lambda: (
        os.getenv("ATOM_USE_TRITON_MOE_DECODE", "0") == "1"
    ),
    # Select the a4w4 Triton wrapper instead of the a8w4 default, on both the TP
    # and EP paths. Only chooses *which* wrapper runs -- it cannot enable the
    # Triton path on its own, and asserts if set without ATOM_USE_TRITON_MOE.
    # The weights are identical (both are w4); only the activation quant
    # differs, so no extra weight prep or memory is involved.
    "ATOM_USE_TRITON_MOE_A4W4": lambda: (
        os.getenv("ATOM_USE_TRITON_MOE_A4W4", "0") == "1"
    ),
    # Force DP-attention + EP through the collective fallback even when mori is
    # installed. This is useful for controlled A/B tests and for deployments
    # where the mori shared-memory transport is unavailable or undesirable.
    # The fallback gathers hidden/router rows across DP ranks, computes only
    # the locally owned experts, then reduce-scatters the outputs.
    "ATOM_DISABLE_MORI_EP": lambda: (
        os.getenv("ATOM_DISABLE_MORI_EP", "0").lower() in {"1", "true", "yes", "on"}
    ),
    # Use mori dispatch_combine_v2 (FlyDSL/cco, gfx1250 wave32) instead of the
    # production mori v1 (mori.ops.EpDispatchCombineOp) for the EP+DP MoE
    # all2all. v1 is authored for gfx942/950 and does not run on gfx1250; v2 is
    # the gfx1250-capable path. Only takes effect when the mori all2all path is
    # active (dp_size>1 + expert-parallel + mori installed).
    "ATOM_MORI_V2": lambda: os.getenv("ATOM_MORI_V2", "0") == "1",
    # MegaMoE stage 2 (gemm2-fused EP combine): the grouped gemm2 epilogue
    # P2P-writes its weighted per-(token,k) results straight into the peers'
    # combine staging, so combine only barriers + sums. Requires the mxfp4 weight
    # path; ignored unless ATOM_MORI_V2 is on.
    # This also selects the transport: 1 binds aiter's MegaMoEGfx1250, which owns
    # the fused dispatch/combine pair, 0 binds mori's v2 op-layer running plain
    # gather, i.e. the untouched upstream baseline. Formerly ATOM_MORI_V2_FUSED.
    "ATOM_MEGA_STAGE2_FUSED": lambda: os.getenv("ATOM_MEGA_STAGE2_FUSED", "1") == "1",
    # MegaMoE combine (return-trip) wire: bf16 | fp8 | fp4. Prefill-only; decode
    # always combines in bf16. Ignored unless ATOM_MEGA_STAGE2_FUSED is on.
    "ATOM_MEGA_COMBINE_WIRE": lambda: os.getenv("ATOM_MEGA_COMBINE_WIRE", "bf16"),
    # MegaMoE compact-plan stage 1 (aiter stage1_fused): routing/layout planning
    # fused with a flydsl TDM dispatch that writes the grouped GEMM's per-expert
    # rows directly. Needs ATOM_MEGA_STAGE2_FUSED and an fp8/fp4
    # MEGA_DISPATCH_WIRE; a bf16 wire keeps the token-major path regardless of
    # this flag.
    "ATOM_MEGA_STAGE1_FUSED": lambda: os.getenv("ATOM_MEGA_STAGE1_FUSED", "1") == "1",
    # Reuse a small MegaMoEV2 instance for native DP-unified small decode/
    # verify/draft forwards on the supported EP8, 48-experts-per-rank layout. Set to 0
    # to keep the configured max_num_batched_tokens capacity for every graph.
    "ATOM_MEGA_DECODE_FAST_PATH": lambda: (
        os.getenv("ATOM_MEGA_DECODE_FAST_PATH", "1") == "1"
    ),
    # Rows per rank of that small instance: 128, 256, 512 or 1024 (see docs).
    "ATOM_MEGA_DECODE_MTPR": lambda: _int_env("ATOM_MEGA_DECODE_MTPR", 128),
    "ATOM_MLA_PAGE_SIZE": lambda: int(os.getenv("ATOM_MLA_PAGE_SIZE", "1")),
    # Match SGLang's gfx950 prefill fast path, with or without a cached prefix:
    # cast Q/K/V to FP8 and use AITER's head-dim-256 per-tensor FMHA kernel.
    # Set to 0 for the BF16 flash_attn_varlen_func fallback.
    "ATOM_AITER_FP8_PREFILL_ATTN": lambda: (
        os.getenv("ATOM_AITER_FP8_PREFILL_ATTN", "1") == "1"
    ),
    # Pack mHC fn weights once after loading and use BF16 hi/lo computation.
    # Set to 0 before model loading to retain FP32 fn and FP32 mHC computation.
    "ATOM_MHC_USE_BF16": lambda: os.getenv("ATOM_MHC_USE_BF16", "1") == "1",
    # V4.1 delayed mHC: HIP Mega-MHC on supported gfx950 shapes, else Triton.
    "ATOM_DSV41_MHC_BACKEND": lambda: os.getenv(
        "ATOM_DSV41_MHC_BACKEND", "auto"
    ).lower(),
    # --- Kernel Fusion Toggles ---
    # fused_compress_attn: switch between Triton (default historical) and a
    # flydsl drop-in for V4-Pro Compressor (Main BF16 + Indexer FP8) paths.
    # "auto" picks flydsl when shape matches the supported configs (D ∈
    # {128, 512}, RD=64, OVERLAP=1, RATIO=4); "always" forces it (errors on
    # unsupported); "never" pins Triton. flydsl pure-GPU time beats Triton
    # across the full range on V4-Pro (1.1x small N → 2-3x at N≥4096).
    "ATOM_FUSED_COMPRESS_USE_FLYDSL": lambda: os.getenv(
        "ATOM_FUSED_COMPRESS_USE_FLYDSL", "auto"
    ).lower(),
    # gather_kv_b_proj (the MLA cached-prefix expansion): swap the Triton op for
    # the flydsl a8w8 gather-GEMM. Added 2026-09-09.
    "ATOM_USE_FLYDSL_GATHER_KV_B_PROJ": lambda: (
        os.getenv("ATOM_USE_FLYDSL_GATHER_KV_B_PROJ", "1") == "1"
    ),
    # FlyDSL FP8 prefill with fused QKV quantization and direct FP8 gather output
    # where supported. Unsupported attention inputs raise. Added 2026-09-10.
    "ATOM_USE_FLYDSL_FP8_PREFILL_ATTN": lambda: (
        os.getenv("ATOM_USE_FLYDSL_FP8_PREFILL_ATTN", "0") == "1"
    ),
    # QK-norm-rope-cache-quant fusion for Qwen3 dense and MoE; disabled by default.
    "ATOM_ENABLE_QK_NORM_ROPE_CACHE_QUANT_FUSION": lambda: (
        os.getenv("ATOM_ENABLE_QK_NORM_ROPE_CACHE_QUANT_FUSION", "0") == "1"
    ),
    # Qwen3-Next / Qwen3.5: one Triton launch each for the MoE shared-expert
    # combine `routed + sigmoid(gate) * shared` and the attention output gate
    # `o * sigmoid(gate)`, instead of three and two eager kernels. Keeps the
    # BF16 rounding of every intermediate, so the outputs match the unfused ops.
    # MoE routing on gfx1250: aiter's Triton top-8 (one program a row) in place of
    # topk_softmax for bf16 [T, 256] logits, renormalized, no shared columns. Same
    # ids and weights, ~1.5 us less a MoE layer.
    "ATOM_MOE_TRITON_TOPK": lambda: os.getenv("ATOM_MOE_TRITON_TOPK", "0") == "1",
    # MoE routing on gfx1250 TP decode (<= 128 rows): leave the top-k to aiter's
    # grouped MoE, which computes it with the routing metadata and the MXFP4
    # activation quant in one launch instead of three (topkGatingSoftmax,
    # moe_route_psum_fused, moe_fused_quant_preshuffle_routeks). Bit-identical
    # ids, weights and expert inputs; ~7 us less a MoE layer.
    "ATOM_MOE_FUSED_TOPK_ROUTE_QUANT": lambda: (
        os.getenv("ATOM_MOE_FUSED_TOPK_ROUTE_QUANT", "0") == "1"
    ),
    "ATOM_FUSED_SIGMOID_GATE": lambda: (
        os.getenv("ATOM_FUSED_SIGMOID_GATE", "0") == "1"
    ),
    # Qwen3-Next / Qwen3.5: the attention output gate `o * sigmoid(gate)` runs in
    # the unified attention's own epilogue (the 3D reduce_segments store, the
    # gfx1250 2D kernel's store) instead of `_gated_pointwise_kernel` after it.
    # Bitwise the unfused gate. Paths that end on another attention kernel apply
    # the gate after it, as before.
    "ATOM_UA_FUSED_OUTPUT_GATE": lambda: (
        os.getenv("ATOM_UA_FUSED_OUTPUT_GATE", "1") == "1"
    ),
    # Qwen3-Next / Qwen3.5: the MoE block leaves `routed + sigmoid(gate) *
    # shared` to the norm that reads it (the next layer's input norm, the final
    # norm, the MTP drafter's final norm), which adds it, adds the residual and
    # normalizes in one Triton launch (atom/model_ops/moe_tail_norm.py). The MTP
    # drafter's final norm then also covers only the rows its LM head reads (one
    # a sequence), which replaces the row gather. TP1 only (DP attention / EP,
    # or one GPU); the new residual is bitwise the unfused one, the normed
    # output within one bf16 ulp. Off by default.
    "ATOM_FUSED_MOE_TAIL_NORM": lambda: (
        os.getenv("ATOM_FUSED_MOE_TAIL_NORM", "0") == "1"
    ),
    # With ATOM_FUSED_MOE_TAIL_NORM, TP1 on aiter's gfx1250 grouped MoE (no EP
    # scatter): the routed experts' top-k gather-reduce runs in the tail norm's
    # kernel too (moe_tail_norm.moe_gather_tail_rmsnorm): one program a token
    # loads its MoE2 rows, weights and sums them, adds sigmoid(gate) * shared
    # and the residual and normalizes, bitwise moe_gather_reduce + the tail
    # kernel. The shared expert still runs between MoE2 and this kernel.
    # Eager / CUDA graphs only. Off by default.
    "ATOM_MOE_GATHER_TAIL_NORM": lambda: (
        os.getenv("ATOM_MOE_GATHER_TAIL_NORM", "0") == "1"
    ),
    # With ATOM_MOE_GATHER_TAIL_NORM, on gfx1250 at prefill sizes (>= 8192
    # output rows, moe_gather_tail_gluon.PIPE_MIN_ROWS): the fused gather + tail
    # runs as a software-pipelined Gluon kernel instead -- two programs a CU,
    # each a run of tokens, its route map read up front into LDS and every
    # token's MoE2 / shared / residual rows TDM-loaded one token ahead. Bitwise
    # the one-token kernel (and so moe_gather_reduce + the tail kernel); fewer
    # rows keep the one-token kernel. Off by default.
    "ATOM_MOE_GATHER_TAIL_NORM_PIPE": lambda: (
        os.getenv("ATOM_MOE_GATHER_TAIL_NORM_PIPE", "0") == "1"
    ),
    # With ATOM_FUSED_MOE_TAIL_NORM, under mori EP on aiter's MegaMoEGfx1250
    # (bf16 combine wire): the gated shared-expert add, the residual add and the
    # next RMSNorm run inside aiter's one-kernel combine (its cross-device wait
    # and top-k reduce in the same launch), replacing combine_sync + combine +
    # the fused tail kernel. The shared expert then runs before the dispatch.
    # Eager / CUDA graphs only (torch.compile keeps the tail kernel). Off by
    # default; needs an aiter whose MegaMoEGfx1250.forward takes combine_tail.
    "ATOM_MEGA_COMBINE_TAIL": lambda: (os.getenv("ATOM_MEGA_COMBINE_TAIL", "0") == "1"),
    # Qwen3.5 MoE TP4 decode on gfx1250: the sparse MoE block (router, top-k,
    # MXFP4 experts, shared expert, gated add), the all-reduce, the residual add
    # and the next RMSNorm in one FlyDSL kernel
    # (atom/model_ops/qwen_mono_moe/integration.py) for decode steps of up to
    # 128 rows; others run the native chain. Off by default.
    "ATOM_QWEN_MONO_MOE": lambda: (os.getenv("ATOM_QWEN_MONO_MOE", "0") == "1"),
    # Qwen3-Next / Qwen3.5 on gfx1250 (TP1, MXFP4 routed experts, bf16 shared
    # expert): steps of at most ATOM_QWEN_FHMOE_MAX_TOKENS rows run the shared
    # expert inside the routed grouped MoE (aiter FHMoE: MXFP8 weights, bf16
    # activations). With ATOM_MOE_FUSED_TOPK_ROUTE_QUANT the top-k (shared
    # column included) runs in aiter's fused top-k + route + quant kernels.
    "ATOM_QWEN_FHMOE": lambda: (os.getenv("ATOM_QWEN_FHMOE", "0") == "1"),
    "ATOM_QWEN_FHMOE_MAX_TOKENS": lambda: int(
        os.getenv("ATOM_QWEN_FHMOE_MAX_TOKENS", "1024")
    ),
    # Steps above this many rows a rank keep the separate tail kernel: aiter's
    # one-kernel combine reduces with plain buffer loads, which from ~1-4k rows
    # on lose the tail's saving to the TDM reduce they replace (4-GPU EP on
    # MI455X: ahead at 32-512 rows, even at 640-1500, behind at 3700).
    # Qwen3-Next / Qwen3.5 shared expert (bf16, gfx1250): its gate_up GEMM and
    # SiLU-and-mul in one aiter gluon GEMM with a gated epilogue; gate_up's
    # weight rows are interleaved gate / up in place at load. Off by default.
    # With ATOM_FUSED_MOE_TAIL_NORM (which hands the MTP drafter its step-0
    # rows): the MTP layer keeps those rows right after its attention, so its
    # MoE and final norm run on one row a sequence instead of the whole token
    # stream (4 x bs at decode, the prefill chunk at prefill). Each EP rank then
    # dispatches its own row count; every rank still runs the layer. Off by
    # default.
    "ATOM_MTP_SELECT_ROWS_BEFORE_MOE": lambda: (
        os.getenv("ATOM_MTP_SELECT_ROWS_BEFORE_MOE", "0") == "1"
    ),
    # Qwen3.5 / 3.6 MTP drafter on gfx1250, TP1 / DP ranks, passes of at most 16 rows
    # (atom/models/qwen3_5_draft_mono). All off by default.
    # ATOM_MTP_MONO: o_proj, the post-attention norm, the MoE, the final norm, the LM
    # head and the argmax of a draft pass as one persistent FlyDSL kernel. Needs
    # ATOM_MTP_MONO_HEAD: a checkpoint directory whose outside.safetensors holds an
    # MXFP8 1x32 lm_head (weight + weight_scale); the MTP experts are quantized to
    # MXFP4 1x32 from the served checkpoint.
    # ATOM_MTP_MONO_PRE: the embedding rows, the pre-fc norms, fc, the input norm and
    # the q/k/v projection as one kernel.
    # ATOM_MTP_MONO_CHECK (eager passes): ATOM's path serves; the kernel's hidden
    # rows and token ids are compared and logged.
    "ATOM_MTP_MONO": lambda: os.getenv("ATOM_MTP_MONO", "0") == "1",
    "ATOM_MTP_MONO_PRE": lambda: os.getenv("ATOM_MTP_MONO_PRE", "0") == "1",
    "ATOM_MTP_MONO_CHECK": lambda: os.getenv("ATOM_MTP_MONO_CHECK", "0") == "1",
    "ATOM_MTP_MONO_HEAD": lambda: os.getenv("ATOM_MTP_MONO_HEAD", ""),
    "ATOM_SHARED_EXPERT_GATED_GEMM": lambda: (
        os.getenv("ATOM_SHARED_EXPERT_GATED_GEMM", "0") == "1"
    ),
    # Qwen3-Next / Qwen3.5 sparse MoE block at TP1 (gfx1250): the router GEMM
    # and the whole bf16 shared expert (gate_up, SiLU-and-mul, down) in one
    # aiter gluon kernel, before the routed experts, on steps of up to
    # ATOM_FUSED_ROUTER_SHARED_EXPERT_MAX_TOKENS rows (larger steps keep the
    # separate GEMMs). Interleaves gate_up's rows as ATOM_SHARED_EXPERT_GATED_GEMM
    # does. Bitwise the separate GEMMs. Off by default.
    "ATOM_FUSED_ROUTER_SHARED_EXPERT": lambda: (
        os.getenv("ATOM_FUSED_ROUTER_SHARED_EXPERT", "0") == "1"
    ),
    # ATOM_FOLD_TOPK_ROUTER (with ATOM_FUSED_ROUTER_SHARED_EXPERT and
    # ATOM_MOE_FUSED_TOPK_ROUTE_QUANT): at decode sizes (<= 16 rows) the router +
    # shared expert kernel also computes the MoE top-k, routing and activation
    # quant (aiter's fused_gemm_a16w16_router_shared_expert_topk; MXFP4, or MXFP8
    # for ATOM_QWEN_MOE_A8W4 experts on the v2 kernel), so the grouped MoE skips
    # its moe_topk_route_quant launch. Bitwise the same.
    "ATOM_FOLD_TOPK_ROUTER": lambda: (
        os.getenv("ATOM_FOLD_TOPK_ROUTER", "0") == "1"
    ),
    # ATOM_ROUTER_SHARED_V2 (with ATOM_FOLD_TOPK_ROUTER): the folded router + shared
    # expert + top-k kernel is aiter's decode rewrite
    # (fused_gemm_a16w16_router_shared_expert_topk_v2): same outputs bit for bit,
    # ~2 us less a layer on gfx1250. Falls back to the fold-1 kernel where unsupported.
    "ATOM_ROUTER_SHARED_V2": lambda: (
        os.getenv("ATOM_ROUTER_SHARED_V2", "0") == "1"
    ),
    "ATOM_FUSED_ROUTER_SHARED_EXPERT_MAX_TOKENS": lambda: int(
        os.getenv("ATOM_FUSED_ROUTER_SHARED_EXPERT_MAX_TOKENS", "512")
    ),
    # With ATOM_FUSED_ROUTER_SHARED_EXPERT, steps of at least
    # ATOM_FUSED_ROUTER_SHARED_EXPERT_PREFILL_MIN_TOKENS rows above the decode
    # kernel's limit (prefill) run the router and the shared expert's gate_up
    # as one GEMM over both weights (SiLU-and-mul epilogue on the gate_up
    # tiles), then the down GEMM. Bitwise the separate GEMMs. On by default
    # with the fused flag; 0 keeps the separate GEMMs at those sizes.
    "ATOM_FUSED_ROUTER_SHARED_EXPERT_PREFILL": lambda: (
        os.getenv("ATOM_FUSED_ROUTER_SHARED_EXPERT_PREFILL", "1") == "1"
    ),
    "ATOM_FUSED_ROUTER_SHARED_EXPERT_PREFILL_MIN_TOKENS": lambda: int(
        os.getenv("ATOM_FUSED_ROUTER_SHARED_EXPERT_PREFILL_MIN_TOKENS", "513")
    ),
    # Qwen3-Next / Qwen3.5 sparse MoE block at TP1 (gfx1250), steps of
    # ATOM_QWEN_SHARED_EXPERT_SIDE_STREAM_MIN_TOKENS to _MAX_TOKENS rows: the
    # router GEMM alone on the main stream, the bf16 shared expert (gate_up +
    # SiLU-and-mul, down) on a side stream beside the routed experts, joined
    # before the norm that sums them. From _LATE_MIN_TOKENS rows the side
    # stream forks after the routing / activation-quant launch (beside the
    # expert GEMMs only) instead of right after the router. Bitwise the fused
    # router + shared kernel and the separate GEMMs. Takes precedence over
    # ATOM_FUSED_ROUTER_SHARED_EXPERT in its row range. Off by default.
    "ATOM_QWEN_SHARED_EXPERT_SIDE_STREAM": lambda: (
        os.getenv("ATOM_QWEN_SHARED_EXPERT_SIDE_STREAM", "0") == "1"
    ),
    "ATOM_QWEN_SHARED_EXPERT_SIDE_STREAM_MIN_TOKENS": lambda: int(
        os.getenv("ATOM_QWEN_SHARED_EXPERT_SIDE_STREAM_MIN_TOKENS", "129")
    ),
    "ATOM_QWEN_SHARED_EXPERT_SIDE_STREAM_MAX_TOKENS": lambda: int(
        os.getenv("ATOM_QWEN_SHARED_EXPERT_SIDE_STREAM_MAX_TOKENS", "65536")
    ),
    "ATOM_QWEN_SHARED_EXPERT_SIDE_STREAM_LATE_MIN_TOKENS": lambda: int(
        os.getenv("ATOM_QWEN_SHARED_EXPERT_SIDE_STREAM_LATE_MIN_TOKENS", "3072")
    ),
    # Qwen3.5 MTP drafter at TP > 1: the target's all-reduce fusions. o_proj, its
    # all-reduce and post_attention_layernorm run as aiter's gfx1250 GEMM +
    # all-reduce + RMSNorm (TP4, up to 128 rows; else the GEMM, then the fused
    # all-reduce + RMSNorm), and the MoE output's all-reduce runs in the final
    # norm's kernel. The input norm stays a plain norm: its input, the fc output,
    # is replicated. Off by default.
    "ATOM_MTP_FUSE_ALLREDUCE_NORM": lambda: _flag_env("ATOM_MTP_FUSE_ALLREDUCE_NORM"),
    # The MTP drafter's MoE block in the fused TP4 MoE-half kernel (as
    # ATOM_QWEN_MONO_MOE for the target); needs ATOM_MTP_FUSE_ALLREDUCE_NORM.
    "ATOM_MTP_MONO_MOE": lambda: _flag_env("ATOM_MTP_MONO_MOE"),
    # With ATOM_MTP_SELECT_ROWS_BEFORE_MOE: the drafter keeps its step-0 rows (one
    # a sequence) before o_proj instead of after post_attention_layernorm, both
    # row-wise: o_proj, its all-reduce and the norm run on those rows, the
    # attention output gate gathers them in its own launch, and the residual
    # rows are gathered by the GEMM + all-reduce + RMSNorm kernel (or one
    # index_select without it), replacing the two index_selects. Off by default.
    "ATOM_MTP_SELECT_ROWS_BEFORE_O_PROJ": lambda: _flag_env(
        "ATOM_MTP_SELECT_ROWS_BEFORE_O_PROJ"
    ),
    # Qwen3.5 MTP drafter: the attention output gate `o * sigmoid(gate)` (and the
    # step-0 row selection of ATOM_MTP_SELECT_ROWS_BEFORE_O_PROJ) in the epilogue
    # of aiter's unified-attention reduce_segments, bitwise the separate kernel.
    # Unified-attention decode only (else the separate kernel); eager / CUDA
    # graphs (the drafter is not torch.compiled). Off by default.
    "ATOM_MTP_ATTN_GATE_IN_REDUCE": lambda: _flag_env("ATOM_MTP_ATTN_GATE_IN_REDUCE"),
    # gfx1250 unified-attention decode / spec-decode verify: the split-KV reduce
    # after the 3D kernel through aiter's reduce_segments_split_gluon
    # (unified_attention(split_reduce=True)) instead of the Triton reduce_segments,
    # for the token split's 128-256-segment grid (AITER_GFX12_TOKEN_SPLIT). Not
    # bitwise (another fp32 summation order). No-op on an aiter without it. Off by
    # default.
    "ATOM_UA_SPLIT_REDUCE": lambda: _flag_env("ATOM_UA_SPLIT_REDUCE"),
    # With aiter's gfx1250 token split (AITER_GFX12_TOKEN_SPLIT=1) on unified
    # attention: a decode forward's tiles per segment, computed once on the host
    # by the attention builder from the context lengths it uploads and published
    # with them, instead of a gfx12_token_split_tiles launch before every layer's
    # attention. The same int32. Every target layer and the MTP draft's step 0
    # (the same lengths) read it; the draft's later passes take theirs from
    # ATOM_MTP_ADVANCE_TOKEN_SPLIT. Off by default.
    "ATOM_UA_DECODE_TOKEN_SPLIT": lambda: _flag_env("ATOM_UA_DECODE_TOKEN_SPLIT"),
    # With ATOM_UA_SPLIT_REDUCE: aiter's reduce_segments_split_oneshot_gluon
    # (unified_attention(split_reduce_oneshot=True)) in its place, bitwise the same
    # output: every load (the live segments' partials by TDM, the statistics, the
    # output gate) in flight at once instead of a chain of dependent round trips.
    # No-op on an aiter without it. Off by default.
    "ATOM_UA_SPLIT_REDUCE_ONESHOT": lambda: _flag_env("ATOM_UA_SPLIT_REDUCE_ONESHOT"),
    # With ATOM_MXFP8_1X32 (its fused act quant) and the one-shot split reduce: the
    # target's full-attention layers hand the output gate and o_proj's 1x32 MXFP8 input
    # to aiter's split-KV reduce (unified_attention(output_mx32=...)), which writes the
    # fp8 codes and e8m0 scales directly: the bf16 attention output and the separate
    # gate + quant kernel (_gated_mx32_kernel) go away, bitwise. Unified-attention
    # decode / verify only (else the separate kernel); eager / CUDA graphs. No-op on
    # an aiter without it. Off by default.
    "ATOM_UA_REDUCE_GATE_MX32": lambda: _flag_env("ATOM_UA_REDUCE_GATE_MX32"),
    # With ATOM_FUSED_MOE_TAIL_NORM at TP > 1 (gfx1250, TP4): a sparse MoE block
    # whose next norm all-reduces (the Qwen3.5 MTP drafter's final norm with
    # ATOM_MTP_FUSE_ALLREDUCE_NORM) leaves `routed + sigmoid(gate) * shared` to
    # that norm, which computes it while it reads its input in aiter's Gluon
    # all-reduce + RMSNorm kernel: one launch fewer, bitwise. The drafter only;
    # ATOM_FUSED_MOE_TAIL_AR_NORM_TARGET also does it for the target's layers.
    # Off by default.
    "ATOM_FUSED_MOE_TAIL_AR_NORM": lambda: _flag_env("ATOM_FUSED_MOE_TAIL_AR_NORM"),
    "ATOM_FUSED_MOE_TAIL_AR_NORM_TARGET": lambda: _flag_env(
        "ATOM_FUSED_MOE_TAIL_AR_NORM_TARGET"
    ),
    "ATOM_MEGA_COMBINE_TAIL_MAX_TOKENS": lambda: int(
        os.getenv("ATOM_MEGA_COMBINE_TAIL_MAX_TOKENS", "1024")
    ),
    # With that fusion on, batches above this token count run the Gemma q/k
    # norm, RoPE and cache write as separate kernels: the one-kernel version
    # loses at prefill sizes while saving launches at decode sizes (crossover
    # between 8192 and 16384 tokens for Qwen3.5 TP4 on MI355X).
    "ATOM_QK_NORM_ROPE_CACHE_FUSION_MAX_TOKENS": lambda: int(
        os.getenv("ATOM_QK_NORM_ROPE_CACHE_FUSION_MAX_TOKENS", "8192")
    ),
    "ATOM_ENABLE_DS_INPUT_RMSNORM_QUANT_FUSION": lambda: (
        os.getenv("ATOM_ENABLE_DS_INPUT_RMSNORM_QUANT_FUSION", "1") == "1"
    ),
    "ATOM_ENABLE_DS_QKNORM_QUANT_FUSION": lambda: (
        os.getenv("ATOM_ENABLE_DS_QKNORM_QUANT_FUSION", "1") == "1"
    ),
    "ATOM_ENABLE_DS_QKNORM_FUSION": lambda: (
        os.getenv("ATOM_ENABLE_DS_QKNORM_FUSION", "1") == "1"
    ),
    "ATOM_ENABLE_DS_INDEXER_QK_ROPE_CACHE_FUSION": lambda: (
        os.getenv("ATOM_ENABLE_DS_INDEXER_QK_ROPE_CACHE_FUSION", "1") == "1"
    ),
    # Set to 0 to stop a refused state-cache hit from placing a checkpoint of
    # its own, leaving the prompt-end anchor as the only placement. Overrides
    # --state-checkpoint-demand so the policy can be flipped without touching a
    # launch script. The rung's write traffic may cost more in evictions than
    # its reuse is worth — see `BlockManager._record_checkpoint_demand`.
    "ATOM_STATE_CHECKPOINT_DEMAND": lambda: (
        os.getenv("ATOM_STATE_CHECKPOINT_DEMAND", "1") == "1"
    ),
    # Tokens kept between the prompt-end state checkpoint and the prompt end,
    # at least; the backend's own successor room still applies when it is
    # larger. A chat template rewrites the tail of an assistant turn when the
    # next user turn is appended (Qwen3.5 drops the generation prompt's
    # `<think>`), so the next prompt diverges a few tokens before this one
    # ends; an anchor inside that suffix is never matched again. 0 keeps the
    # old placement. See docs/environment_variables.md for what a margin wider
    # than a block costs.
    "ATOM_STATE_CHECKPOINT_END_MARGIN": lambda: max(
        0, int(os.getenv("ATOM_STATE_CHECKPOINT_END_MARGIN", "0"))
    ),
    # GPU budget for PAGE state checkpoint images, in GiB; 0 (default) sets none.
    # Without one, an image is spent only once the KV pool's free list runs dry,
    # and that list holds reusable cached KV, so images displace the prefix
    # cache. Past the budget the coordinator releases the least recently used
    # unpinned READY images after each batch. With the CPU state tier attached,
    # OFFLOAD_STATE_GPU_SIZE governs instead (it releases only images the tier
    # holds). See `PagedStateCheckpointCoordinator.complete_previous_batch`.
    "ATOM_STATE_CHECKPOINT_GPU_SIZE": lambda: float(
        os.getenv("ATOM_STATE_CHECKPOINT_GPU_SIZE", "0")
    ),
    # Log `[Image Diag]` each stats interval: how state checkpoint images were
    # released, and which kind a resume short of its KV frontier needed.
    "ATOM_STATE_CHECKPOINT_DIAG": lambda: os.getenv("ATOM_STATE_CHECKPOINT_DIAG", "0")
    == "1",
    # vLLM plugin, state checkpoints: overrides the native checkpoint interval
    # (tokens; 0 = publish no state checkpoint, -1 = no rungs, anchor and demand only).
    # Unset: the model's native default.
    "ATOM_STATE_CHECKPOINT_INTERVAL_TOKENS": lambda: (
        int(v) if (v := os.getenv("ATOM_STATE_CHECKPOINT_INTERVAL_TOKENS")) else None
    ),
    # vLLM plugin, state checkpoints: after every schedule, check that no
    # request holds more than two blocks per state checkpoint group (diagnostic).
    "ATOM_STATE_CHECKPOINT_CHECK_BLOCKS": lambda: (
        os.getenv("ATOM_STATE_CHECKPOINT_CHECK_BLOCKS", "0") == "1"
    ),
    # Set to 1 to read Qwen GDN state checkpoints out of the chunk kernel's
    # interior states instead of cutting prefill chunks onto them. PAGE path
    # only (Qwen3-Next / Qwen3.5); see `PagedStateCheckpointCoordinator`.
    "ATOM_GDN_STATE_MIDSTEP": lambda: os.getenv("ATOM_GDN_STATE_MIDSTEP", "0") == "1",
    # A PAGE checkpoint's units go back to the KV pool zeroed: their bytes are a
    # state image, and the attention tail tile reads unwritten KV positions.
    "ATOM_ZERO_RELEASED_CHECKPOINT_UNITS": lambda: (
        os.getenv("ATOM_ZERO_RELEASED_CHECKPOINT_UNITS", "1") == "1"
    ),
    # A GDN prefill zeroes the speculative tail of its slots' conv window, which
    # it neither reads nor writes, so no checkpoint image carries stale bytes.
    "ATOM_GDN_ZERO_DEAD_CONV": lambda: os.getenv("ATOM_GDN_ZERO_DEAD_CONV", "1") == "1",
    # A prefill step's eager-path GDN checkpoint targets (`_checkpoint_tensors`)
    # go up non-blocking from pinned memory instead of six pageable
    # `torch.as_tensor(..., device=)` copies, each of which drains the stream
    # (every queued forward) before the step's metadata is built. Same values,
    # dtypes and shapes in fresh device tensors.
    "ATOM_PREFILL_EARLY_PREP": lambda: (
        os.getenv("ATOM_PREFILL_EARLY_PREP", "0") == "1"
    ),
    # Qwen3-Next / Qwen3.5 GDN prefill without speculative tokens (64 tokens or
    # more): the chunk KKT kernel computes the gates g and beta of its key
    # head's value heads from the in_proj rows, in place of the
    # fused_gdn_gating launch. Off by default.
    "ATOM_GDN_KKT_GATING": lambda: os.getenv("ATOM_GDN_KKT_GATING", "0") == "1",
    # Qwen3-Next / Qwen3.5 GDN prefill on gfx1250: the chunk inverse and WY
    # vectors (w, u) from the Gluon kernel fused_inverse_recompute_gfx1250
    # instead of the Triton fused_inverse_recompute. Off by default.
    "ATOM_GDN_GLUON_INVERSE": lambda: os.getenv("ATOM_GDN_GLUON_INVERSE", "0") == "1",
    # gfx1250 GDN prefill state walk (chunk_h): the four operand copies of a
    # chunk as two fused TDM loads, k^T's operand read before the first product.
    "ATOM_GDN_CHUNK_H_PAIRED_LOADS": lambda: (
        os.getenv("ATOM_GDN_CHUNK_H_PAIRED_LOADS", "0") == "1"
    ),
    # gfx1250 GDN prefill output (chunk_o) with the gated RMSNorm: the row sum of
    # squares inside the wave and an approximate silu divide (not bitwise the
    # unfused norm), z staged in h's LDS: more programs a CU.
    "ATOM_GDN_CHUNK_O_FAST_NORM": lambda: (
        os.getenv("ATOM_GDN_CHUNK_O_FAST_NORM", "0") == "1"
    ),
    # gfx1250 GDN prefill: the fused KKT kernel also writes the state walk's
    # per-chunk factors exp(g_last - g_i) and exp(g_last); chunk_h reads them
    # instead of the gates. Bit-identical outputs. On by default; 0 = chunk_h reads the gates.
    "ATOM_GDN_CHUNK_H_DECAY": lambda: os.getenv("ATOM_GDN_CHUNK_H_DECAY", "1") == "1",
    # gfx1250 GDN prefill state walk (chunk_h) in a token graph. The plan's sequence capacity
    # picks the 128-wide value tile, which leaves most CUs idle at one sequence. 2 (default) =
    # the kernel picks 32 wide while the step's workgroups fit the CUs (1-2 sequences) and 128
    # otherwise; 1 = always 32 wide (faster for one long plus short sequences, slower for 3+
    # similar ones); 0 = the capacity's tile. Same outputs bitwise.
    "ATOM_GDN_CHUNK_H_PLAN_TILE": lambda: int(
        os.getenv("ATOM_GDN_CHUNK_H_PLAN_TILE", "2")
    ),
    # gfx1250 GDN prefill state walk (chunk_h) with exact checkpoints: each chunk's checkpoint slot
    # is read a chunk ahead (a vector register), not at the chunk, where every chunk of the walk
    # waited for the load. Same outputs bitwise. On by default; 0 = read at the chunk.
    "ATOM_GDN_CHUNK_H_CKPT_AHEAD": lambda: os.getenv("ATOM_GDN_CHUNK_H_CKPT_AHEAD", "1")
    == "1",
    # gfx1250 GDN prefill state walk (chunk_h): the initial state loads unconditionally and a
    # select zeroes a cold sequence's, instead of a load masked by the sequence's flag (which
    # compiles to a branch per element: 2.7 KB of code, ~1.2 us of the prologue). Same outputs
    # bitwise. On by default; 0 = the masked load.
    "ATOM_GDN_CHUNK_H_H0_SELECT": lambda: os.getenv("ATOM_GDN_CHUNK_H_H0_SELECT", "1")
    == "1",
    # GDN state checkpoint copy: one program a block of the state looping over the step's
    # targets (one vector read of the table) instead of one program a (target, block) pair,
    # most of them padding. Same bytes written. On by default; 0 = the per-target grid.
    "ATOM_GDN_CKPT_COPY_LOOP": lambda: os.getenv("ATOM_GDN_CKPT_COPY_LOOP", "1") == "1",
    # gfx1250 GDN prefill fused KKT kernel, launches of at most this many 64-token chunks
    # (the plan capacity; 40 = the 1536-token bucket): V loads into its own LDS tile with K
    # at the start, and the grid runs head-fastest (live chunks dispatch first, a key head's
    # two value heads on one XCD). Larger launches keep the chunk-fastest grid and the V load
    # after the W store. Same outputs bitwise. 0 = never.
    "ATOM_GDN_KKT_SMALL_MAX_CHUNKS": lambda: int(
        os.getenv("ATOM_GDN_KKT_SMALL_MAX_CHUNKS", "40")
    ),
    # gfx1250: Triton / Gluon kernels whose name matches this regular expression get an
    # instruction prefetch prologue (utils/gfx1250_inst_prefetch.py): the kernel's whole code is
    # requested into the instruction cache at its start. In a layer the kernels evict each other's
    # code and a cold cache costs ~0.4-0.5 us per KB of straight-line code. Same outputs bitwise.
    # "" = off.
    "ATOM_INST_PREFETCH_KERNELS": lambda: os.getenv("ATOM_INST_PREFETCH_KERNELS", ""),
    # GDN prefill causal conv1d: token rows (the graph bucket) from which the persistent TDM
    # kernel runs instead of the rows kernel. It rounds differently (its SiLU and the
    # unrounded q / k norm input), so lowering this changes those buckets' bits; 2048 makes
    # the 2048 / 3072 buckets' conv 3-5 us faster. Default 4096 (as before).
    "ATOM_GDN_CONV_PERSISTENT_MIN_TOKENS": lambda: int(
        os.getenv("ATOM_GDN_CONV_PERSISTENT_MIN_TOKENS", "4096")
    ),
    # GDN prefill causal conv1d (buckets below ATOM_GDN_CONV_PERSISTENT_MIN_TOKENS):
    # `_causal_conv1d_fwd_rows_v2_kernel`, every load issued before the first use and no
    # branch between them (the rows kernel waits on about a dozen dependent memory round
    # trips: one scalar table load after another, each of its 8 rows in turn, then the
    # final-state rows again). Same outputs bitwise. In the GDN layer chain (instruction
    # prefetch on) 455 tokens 7.9 -> 5.5 us, 1024 9.8 -> 8.0, 3000 18.9 -> 15.9. 0 = the rows
    # kernel.
    "ATOM_GDN_CONV_ROWS_V2": lambda: os.getenv("ATOM_GDN_CONV_ROWS_V2", "1") == "1",
    # With ATOM_GDN_CONV_ROWS_V2: the GDN metadata builder also uploads the rows kernel's
    # program table packed, [programs, 8] int32 (sequence, chunk, first token, end token,
    # read slot, write slot, has-initial-state, 0) from host data, so a program reads every
    # scalar in one round trip instead of two (another 0.3-0.7 us a layer). 0 = the kernel
    # reads the sequence's entries itself.
    "ATOM_GDN_CONV_PACKED_META": lambda: (
        os.getenv("ATOM_GDN_CONV_PACKED_META", "1") == "1"
    ),
    # A8K4V8 attention prefill padded to a token-graph bucket (attention runs eagerly): the fused
    # Q/K norm + MRoPE + KV-cache write computes only the scheduled rows (aiter `num_tokens`), not
    # the bucket's pad rows, which nothing reads (the attention takes q[:scheduled]). 0 = all rows.
    "ATOM_QK_NORM_ROPE_SCHEDULED_ROWS": lambda: (
        os.getenv("ATOM_QK_NORM_ROPE_SCHEDULED_ROWS", "0") == "1"
    ),
    # Both zeroings above in one Triton launch each (`pool_layout/zero_spans.py`)
    # instead of an `index_fill_` per pool field -- per field AND per layer once
    # a pool passes 2 GiB, each writing a byte a lane. The same bytes zeroed,
    # staged through pinned memory so the upload never waits on the stream.
    # Qwen3.5 c1024 (MI455X): 705 released units 981 -> 39 us, the dead conv
    # columns of 32 slots 49 -> ~4 us.
    "ATOM_FUSED_ZERO_FILL": lambda: _flag_env("ATOM_FUSED_ZERO_FILL", "0"),
    # A prefill's `batch_id_per_k_token` from the uploaded `cu_seqlens_k` in one
    # Triton launch (`build_batch_ids_from_cu`) instead of `repeat_interleave`,
    # whose kernel walks each sequence's whole context on one wavefront: the
    # same int32 ids, 260-350 -> ~5 us at 3-47 cached sequences of 4k-190k.
    "ATOM_FAST_PREFILL_BATCH_IDS": lambda: _flag_env(
        "ATOM_FAST_PREFILL_BATCH_IDS", "0"
    ),
    # DSA sparse-indexer prefill: KV-dimension chunk size (in tokens) for
    # `fp8_mqa_logits`. The dense logits buffer is [prefill_tokens, total_kv];
    # total_kv = sum of all co-scheduled prefill contexts and is NOT bounded by
    # max_num_batched_tokens, so a concurrency burst of long-context requests
    # can drive a single allocation to tens of GiB (see GLM-5.2 OOM #1376).
    # Target peak (in MiB) for the indexer's dense fp32 logits buffer during
    # prefill. The indexer chunks along the query (Q) dimension so the buffer
    # stays ~[q_chunk, total_kv] with q_chunk = budget_bytes // (total_kv * 4);
    # q_chunk shrinks automatically as total_kv (the unbounded KV dimension)
    # grows. Under chunked prefill num_rows is already capped by
    # max_num_batched_tokens, so a fixed row count would not adapt to total_kv
    # (see GLM-5.2 OOM #1376) — a memory budget does. Each chunk still scores
    # the full KV, so every row's top-k is exact (no cross-chunk merge). Set to
    # 0 to disable this soft budget; chunking still enforces aiter's hard 2 GiB
    # buffer-descriptor cap, above which the kernel fails to compile and aborts
    # the process (see atom/model_ops/sparse_indexer_chunk.py).
    # It also sizes the decode logits workspace (`max_model_len` wide, held for
    # the server's life and counted in the KV budget) and so its band count:
    # lowering it saves memory but splits decode into more launches.
    "ATOM_SPARSE_INDEXER_LOGITS_BUDGET_MB": lambda: int(
        os.getenv("ATOM_SPARSE_INDEXER_LOGITS_BUDGET_MB", "2048")
    ),
    # DCP sparse (DSA) prefill: when QREP is active, produce the whole DCP
    # group's query heads locally, as decode does, instead of AllGather Q. The
    # pynccl gather lands rank-major, so the dim=1 reshape after it also copies
    # the whole gathered q back to token-major; this removes both. Costs a
    # group-wide q GEMM + W_K bmm per prefill token. Off by default.
    "ATOM_DCP_PREFILL_QREP": lambda: os.getenv("ATOM_DCP_PREFILL_QREP", "0") == "1",
    # DCP sparse prefill: use the non-persistent fp8 gqa64 MLA kernel, which
    # needs no work metadata. On by default; needs an aiter with ROCm/aiter#6132.
    "ATOM_DCP_SPARSE_PREFILL_NONPS": lambda: (
        os.getenv("ATOM_DCP_SPARSE_PREFILL_NONPS", "1") == "1"
    ),
    # GLM-5.2 (glm_moe_dsa): enable the fused indexer qk-rope + fp8-quant + kv-cache
    # kernel (indexer_qk_rope_quant_and_cache), same path DeepSeek-V3.2 uses. GLM's
    # indexer dims (index_head_dim=128, qk_rope_head_dim=64, per_1x128, neox rope) are
    # identical to V3.2, so the fusion is math-equivalent to the unfused path. Set to
    # "0" to fall back to the per-op Python path if a regression is suspected.
    "ATOM_ENABLE_GLM_FUSED_INDEXER": lambda: (
        os.getenv("ATOM_ENABLE_GLM_FUSED_INDEXER", "1") == "1"
    ),
    # GLM-5.3 pooled sparse indexer. Disabling it is an exact A/B only while
    # sequence length <= index_topk; the model refuses longer requests.
    "ATOM_GLM5_KPOOL": lambda: os.getenv("ATOM_GLM5_KPOOL", "1") == "1",
    # Bring-up/debug controls for the GLM-5.3 text path.
    "ATOM_GLM5_FORCE_DENSE_MLA": lambda: (
        os.getenv("ATOM_GLM5_FORCE_DENSE_MLA", "0") == "1"
    ),
    "ATOM_GLM5_DISABLE_FUSED_MHC": lambda: (
        os.getenv("ATOM_GLM5_DISABLE_FUSED_MHC", "0") == "1"
    ),
    # MiniMax-M3 indexer-only context parallelism, as an ops override for
    # dcp_config.indexer_dcp_only. Selection is bit-identical to the TP path, so
    # this is an exact A/B: it trades a per-layer all-to-all for full MMA
    # occupancy in the block scorer, winning above ~1M batch*context tokens and
    # losing below. Unset leaves the config field alone.
    "ATOM_M3_INDEXER_CP": lambda: os.getenv("ATOM_M3_INDEXER_CP"),
    # Fused decode for measured model/deployment/step geometries. Unsupported
    # configurations and forwards keep the production path. 0 disables it.
    "ATOM_MONO_ENABLE": lambda: os.getenv("ATOM_MONO_ENABLE", "1") == "1",
    # GLM-5.2 mono: run the "full" indexer layers (18 of 78) through the fused
    # MonoKernel (atom/models/glm52/mono/kernels/{kernel,layout,op}.py, built
    # with with_indexer=True), which does index Q/K/W projection, paged FP8
    # index-cache update, scoring and top-k selection inside the kernel launch
    # instead of ATOM's external Indexer module. Opt-in and off by default: the
    # measured baseline (0.9674 +/- 0.0049 on full GSM8K) is the
    # external-indexer path, and a deployment this build refuses (see
    # atom.models.glm52.mono.config.fused_indexer_refusal) falls back to it
    # unchanged. "Shared" layers (57 of 78) never use this kernel.
    "ATOM_GLM52_FUSED_INDEXER": lambda: (
        os.getenv("ATOM_GLM52_FUSED_INDEXER", "0") == "1"
    ),
    # GLM-5.2 mono: shard index scoring and selection across the TP ranks
    # inside the fused indexer (FlyDSL PR #1256's indexer_cp, vendored at
    # 42670fb5). Each rank scores a contiguous 64-token-aligned shard of the
    # query's live context and the ranks exchange score shards through
    # in-kernel peer mailboxes; selection stays exact and the index caches
    # stay replicated -- CP distributes computation, not storage.
    #
    # Off by default, and strictly narrower than ATOM_GLM52_FUSED_INDEXER:
    # CP is only ever considered for layers the fused indexer already serves,
    # so this switch alone does nothing. What it cannot serve is refused by
    # name in atom.models.glm52.mono.config.indexer_cp_refusal, and a refusal
    # leaves the fused indexer running exactly as it does with CP off.
    "ATOM_GLM52_INDEXER_CP": lambda: os.getenv("ATOM_GLM52_INDEXER_CP", "0") == "1",
    # Debug: run each mono layer next to the original one and log the difference
    # (atom/models/minimax_m3/mono/check.py). Use with --enforce-eager.
    "ATOM_MONO_CHECK": lambda: os.getenv("ATOM_MONO_CHECK", "0") == "1",
    # Debug: append every mono step's input tokens, positions and top-2 logits to
    # this file (rank 0; check.trace_logits). Use with --enforce-eager.
    "ATOM_MONO_TRACE": lambda: os.getenv("ATOM_MONO_TRACE"),
    # Debug: the mono layer kernels' per-phase stamps, a few steps per decode
    # token count saved under this path prefix (mono/timeline.py). Use with
    # --enforce-eager.
    "ATOM_MONO_TIMELINE": lambda: os.getenv("ATOM_MONO_TIMELINE"),
    # Debug: the mono kernels bound every mailbox wait (10 s): a wait that gives up
    # records its region, pair and tags, and the runner raises with them at the end
    # of the step (mono/runner.py finish_step) instead of the GPU hanging. Use
    # with --enforce-eager.
    "ATOM_MONO_DEBUG": lambda: os.getenv("ATOM_MONO_DEBUG", "0") == "1",
    # DeepSeek-V4.1: how many of an attention layer's branches leave the main
    # stream. 0 none; 1 the compressor, on the MoE's `alt_stream`, waited at
    # the scorer that first reads it; 2 the indexer as well, on one of its own.
    # Default 0 because forking measured slower per layer, not faster -- the
    # periods and the noise floor under them are in the environment doc, and
    # end-to-end throughput is too coarse to see an effect that size.
    "ATOM_DSV41_SIDE_STREAMS": lambda: int(os.getenv("ATOM_DSV41_SIDE_STREAMS", "0")),
    # Token-bucket TR graphs for prefill (`atom/utils/region_graph.py`): the
    # comma-separated token counts to record. A prefill longer than the largest
    # runs eagerly; empty records none. The default tops out at 3072 because
    # the pool grows with the largest bucket (16384 costs ~10 GB per GPU on
    # V4.1 TP4) while prefills that long are GPU-bound and gain little. Only
    # an attention backend with `supports_token_graph` takes them.
    "ATOM_TOKEN_GRAPH_SIZES": lambda: tuple(
        int(s)
        for s in os.getenv("ATOM_TOKEN_GRAPH_SIZES", "256,512,1024,2048,3072").split(
            ","
        )
        if s.strip()
    ),
    # Under DP with a drafter, the largest token-bucket TR graph to record: a
    # decode bucket past it never runs under DP, and recording it only grows
    # the graph pool.
    "ATOM_TOKEN_GRAPH_DP_MAX_TOKENS": lambda: int(
        os.getenv("ATOM_TOKEN_GRAPH_DP_MAX_TOKENS", "512")
    ),
    # DeepSeek-V4.1's decoder on a bounded-replay prefill's tail, recorded as a
    # request graph (`models/deepseek_v41/decoder_graph.py`): the comma-separated
    # `running_bs` to record at. Any other runs the same tail eagerly; empty
    # records none.
    "ATOM_DECODER_GRAPH_SIZES": lambda: tuple(
        int(s)
        for s in os.getenv("ATOM_DECODER_GRAPH_SIZES", "1,2,3,4,8,16").split(",")
        if s.strip()
    ),
    # Kimi-K3 DSpark draft: fuse the per-layer context-row KV write
    # (K3DSparkMLAAttention.write_context_kv) into one Triton kernel --
    # RMSNorm(kv_c) + rope(k_pe) + concat + paged-cache store, versus today's
    # four launches plus a throwaway `empty_like` for the rope's query side.
    # That chain runs once per draft layer (5) per drafting step over every
    # scheduled target token, and each op re-reads the 576-wide latent from HBM
    # only to hand it to the next, so the win is launch count and round trips,
    # not FLOPs. Falls back per call when the cache layout or the rope is not
    # the plain one the kernel understands (see
    # MLAAttention.write_context_kv_latent). Measured on Kimi-K3 (MI355X, TP8,
    # fp8 KV): one 4.65us kernel replaces a 14us three-kernel chain, saving 39us
    # per drafting step at B=1 and ~36us at B=64 -- 0.1% of the step, since the
    # draft runs under a cudagraph and the launches this removes cost host time,
    # not device time. Against the per-op chain the stored latent differs on
    # ~1 element in 5M, where it is the fused kernel that matches an fp64
    # reference: aiter's RMSNorm rounds x*rstd to bf16 before applying w.
    # Set to "0" to force the per-op chain if a regression is suspected. That
    # chain is the eligibility fallback above, not debug code, so it stays
    # reachable (and runs the first write of every layer) either way.
    "ATOM_DSPARK_FUSED_CTX_KV": lambda: (
        os.getenv("ATOM_DSPARK_FUSED_CTX_KV", "1") == "1"
    ),
    "ATOM_ENABLE_ALLREDUCE_RMSNORM_FUSION": lambda: (
        os.getenv("ATOM_ENABLE_ALLREDUCE_RMSNORM_FUSION", "1") == "1"
    ),
    # aiter's Gluon all-reduce + residual add + RMSNorm for
    # decode (fused calls up to 2 MiB) at TP4; aiter uses it on gfx1250 only.
    "ATOM_ENABLE_GLUON_FUSED_AR": lambda: (
        os.getenv("ATOM_ENABLE_GLUON_FUSED_AR", "1") == "1"
    ),
    # aiter's Gluon bf16 GEMM + all-reduce + residual add + RMSNorm in one kernel
    # (gemm_a16w16_all_reduce_rmsnorm) for the Qwen3.5 o_proj / out_proj and the
    # norm after it, up to 128 tokens, at TP4 on gfx1250.
    "ATOM_ENABLE_GLUON_GEMM_AR": lambda: (
        os.getenv("ATOM_ENABLE_GLUON_GEMM_AR", "1") == "1"
    ),
    # aiter's Gluon RMSNorm (+ residual add) for GemmaRMSNorm in place of the
    # HIP fused_qk_rmsnorm_group_quant kernel; on gfx1250 only.
    "ATOM_ENABLE_GLUON_GEMMA_RMSNORM": lambda: (
        os.getenv("ATOM_ENABLE_GLUON_GEMMA_RMSNORM", "1") == "1"
    ),
    # DSpark block sampling: replace the Markov head's
    #   bias = W1[x] @ W2.float().t() ; argmax(base_logits + bias)
    # with one fused Triton kernel (atom/model_ops/dspark_markov_sample.py).
    # The unfused spelling casts the whole [V, r] W2 table to fp32 INSIDE the
    # T-iteration loop (~252MB of traffic per iteration for a table that never
    # changes) and materializes two [B, V] fp32 tensors per iteration (42MB
    # each at B=64, V=163840) that only an argmax ever reads. The fused path
    # keeps W2 bf16, adds the base logits in the GEMM epilogue and reduces to
    # ids in registers, so W2 is read exactly once per block position and no
    # [B, V] intermediate exists. Covers both native DSpark block samplers,
    # Kimi-K3 (r=256) and DeepSeek-V4 (r=512); the op is shape-generic and
    # hands anything it cannot index back to the reference, but only K3 has
    # been run on hardware.
    # The bias GEMV moves from an fp32 matmul over an fp32 copy of W2 to bf16
    # MFMA with an fp32 accumulator. Every product is exact in fp32 either way,
    # so the result is equal to the reference up to accumulation order; whether
    # an argmax anywhere flips on a last-ulp tie is empirical. Measured on
    # Kimi-K3 (MI355X, TP8, fp8 KV, full GSM8K at 64 concurrency): acceptance
    # 87.08% against 87.06% unfused, accept-length distribution equal to within
    # 0.1pp, flexible-extract inside the run-to-run band (0.9477 / 0.9591 fused,
    # 0.9522 unfused). Saves 145 us per drafting step at B=1 and ~235 us at
    # B=64. Set to "0" to force the reference spelling if an acceptance-rate
    # regression is suspected -- the fastest way to rule this kernel in or out,
    # since the two paths are not bit-identical by construction. Read once when
    # the Markov head is built, so it must be set before the server starts.
    "ATOM_DSPARK_FUSED_MARKOV_SAMPLE": lambda: (
        os.getenv("ATOM_DSPARK_FUSED_MARKOV_SAMPLE", "1") == "1"
    ),
    # Replicate the vocab embedding on every TP rank (full table per rank, purely
    # local lookup) instead of TP-sharding it — eliminates the post-embedding
    # all-reduce. Applies to BOTH the main/target model and the speculative draft
    # (EAGLE3 head + MTP draft steps), so the collective is dropped on every embed
    # on the critical path. Only used where the embedding is independent of the
    # still TP-sharded lm_head (EAGLE3 draft; GLM-5.2 target+MTP, whose
    # tie_word_embeddings=False), so the lookup is bit-identical to the sharded
    # masked-embedding + all-reduce path. Trades (tp-1)/tp of the embedding's
    # memory per rank for one fewer collective per embed. Default on; set "0" to
    # fall back to the sharded VocabParallelEmbedding.
    "ATOM_REPLICATE_VOCAB_EMBED": lambda: (
        os.getenv("ATOM_REPLICATE_VOCAB_EMBED", "1") == "1"
    ),
    "ATOM_ENABLE_GDN_DECODE_LOSSY_FAST": lambda: (
        os.getenv("ATOM_ENABLE_GDN_DECODE_LOSSY_FAST", "0").lower() == "1"
    ),
    # Native ATOM Qwen3.5 GDN decode as one AITER kernel on gfx1250; "0" keeps
    # the separate conv/gating/recurrence/norm kernels.
    "ATOM_GDN_FUSED_DECODE": lambda: (
        os.getenv("ATOM_GDN_FUSED_DECODE", "1").lower() == "1"
    ),
    # --- ReplaySSM (linear-attention state) ---
    # Cache the SSM *inputs* (k, u, g) instead of one full recurrent state per
    # speculative token.  The state pool stops scaling with the MTP window --
    # e.g. Kimi-K3 at mtp_k=2, 64 seqs, tp=8 drops from 10.3 GiB to ~3.5 GiB --
    # and the full-state write moves off the per-step path (rewritten only when
    # the record buffer fills).  Rollback becomes a cursor move.
    # See atom/model_ops/fla_ops/replayssm.py.
    "ATOM_ENABLE_REPLAYSSM": lambda: (
        None
        if os.getenv("ATOM_ENABLE_REPLAYSSM") is None
        else os.getenv("ATOM_ENABLE_REPLAYSSM", "0").lower() == "1"
    ),
    # Record-buffer depth L.  Must be >= 2*(mtp_k+1); raised automatically if
    # set too low.  Larger L means fewer checkpoint write-backs but a longer
    # rebuild each step; upstream measured 8-16 as the sweet spot.
    "ATOM_REPLAYSSM_CACHE_LEN": lambda: int(
        os.getenv("ATOM_REPLAYSSM_CACHE_LEN", "16")
    ),
    # "auto" | "serial" | "ut".  The UT-transform verify route only beats the
    # serial one at verify windows >= ~12 tokens (measured on gfx950), so
    # "auto" keeps practical MTP windows on the serial route.
    "ATOM_REPLAYSSM_ROUTE": lambda: os.getenv("ATOM_REPLAYSSM_ROUTE", "auto").lower(),
    # "fp32" | "fp16" | "bf16".  Storage dtype of the KDA temporal state pool,
    # whose per-token traffic dominates KDA decode; the recurrence itself
    # always accumulates in fp32.  fp16 over bf16 when narrowing: the state is
    # O(1), so bf16's range buys nothing and its short mantissa costs accuracy.
    "ATOM_GDN_SSM_DTYPE": lambda: os.getenv("ATOM_GDN_SSM_DTYPE", "fp32").lower(),
    "ATOM_LLAMA_ENABLE_AITER_TRITON_FUSED_RMSNORM_QUANT": lambda: (
        os.getenv("ATOM_LLAMA_ENABLE_AITER_TRITON_FUSED_RMSNORM_QUANT", "1") == "1"
    ),
    "ATOM_LLAMA_ENABLE_AITER_TRITON_FUSED_SILU_MUL_QUANT": lambda: (
        os.getenv("ATOM_LLAMA_ENABLE_AITER_TRITON_FUSED_SILU_MUL_QUANT", "1") == "1"
    ),
    "ATOM_USE_MODEL_SENSITIVE_RMSNORM": lambda: (
        os.getenv("ATOM_USE_MODEL_SENSITIVE_RMSNORM", "0") == "1"
    ),
    # --- Shutdown ---
    # How long a shutting-down process waits for its children (EngineCore,
    # ModelRunner workers) to exit before it terminates them.
    "ATOM_SHUTDOWN_TIMEOUT_S": lambda: _positive_float_env(
        "ATOM_SHUTDOWN_TIMEOUT_S", "5"
    ),
    # --- Profiling & Logging ---
    "ATOM_METRICS_UPDATE_INTERVAL_S": lambda: _positive_float_env(
        "ATOM_METRICS_UPDATE_INTERVAL_S", "1.0"
    ),
    "ATOM_ENABLE_METRICS_DEVICE_TIMER": lambda: (
        os.getenv("ATOM_ENABLE_METRICS_DEVICE_TIMER", "0") == "1"
    ),
    "ATOM_TORCH_PROFILER_DIR": lambda: os.getenv("ATOM_TORCH_PROFILER_DIR", None),
    # Move the startup heap (model, compiled graph, tokenizer, KV block pool)
    # into CPython's permanent generation once warmup is done, so collections
    # stop scanning it.  On by default; set 0 to keep the old behaviour.
    # See freeze_gc_heap in atom/utils/gc_utils.py.
    "ATOM_GC_FREEZE": lambda: os.getenv("ATOM_GC_FREEZE", "1") == "1",
    # Log every garbage collection: generation, duration, objects reclaimed.
    "ATOM_GC_DEBUG": lambda: os.getenv("ATOM_GC_DEBUG", "0") == "1",
    # "t0,t1,t2" for gc.set_threshold(); empty keeps CPython's default.
    # Thresholds are per-interpreter, but this is one variable, read by every
    # process that serves -- and only the frontend was measured to reclaim
    # nothing, so setting it tunes three others blind. t0 must be >= 1: zero
    # stops collection while the watch still reports the healthy shape.
    # See tune_gc in atom/utils/gc_utils.py.
    "ATOM_GC_THRESHOLD": lambda: os.getenv("ATOM_GC_THRESHOLD", "").strip(),
    # Whether the incremental detokenizer may reuse the delta it last emitted
    # in place of one of its two decodes per update. "auto" verifies at startup
    # that this tokenizer decodes a token span the same way wherever the window
    # starts; "on"/"off" pin it. Unrelated to the KV prefix cache.
    # See enable_delta_reuse in atom/entrypoints/openai/streaming_dispatch.py.
    "ATOM_DETOKENIZER_DELTA_REUSE": lambda: (
        os.getenv("ATOM_DETOKENIZER_DELTA_REUSE", "auto").strip().lower()
    ),
    # How often the reused delta is checked against a real decode once reuse is
    # on. 1 checks every update; a mismatch corrects that call's output and
    # turns reuse off for the process.  Text, not int, for the reason
    # ATOM_GC_THRESHOLD is: it is read as an argument at a callsite that has
    # already loaded the weights, so it is parsed where a bad value can be
    # answered with a warning instead of a traceback.
    "ATOM_DETOKENIZER_AUDIT_EVERY": lambda: os.getenv(
        "ATOM_DETOKENIZER_AUDIT_EVERY", ""
    ).strip(),
    "ATOM_PROFILER_MORE": lambda: os.getenv("ATOM_PROFILER_MORE", "0") == "1",
    "ATOM_PROFILER_RECORD_SHAPES": lambda: _profiler_detail_env(
        "ATOM_PROFILER_RECORD_SHAPES"
    ),
    "ATOM_PROFILER_WITH_STACK": lambda: _profiler_detail_env(
        "ATOM_PROFILER_WITH_STACK"
    ),
    "ATOM_PROFILER_PROFILE_MEMORY": lambda: _profiler_detail_env(
        "ATOM_PROFILER_PROFILE_MEMORY"
    ),
    # When profiling is active, append detailed attention aggregates (sqsq, sqsk, sk)
    # to the prefill[]/decode[] trace labels emitted by ModelRunner.run_model.
    "ATOM_ENABLE_DETAILED_ANNOTATION": lambda: (
        os.getenv("ATOM_ENABLE_DETAILED_ANNOTATION", "0") == "1"
    ),
    "ATOM_PROFILER_TIMEOUT": lambda: float(os.getenv("ATOM_PROFILER_TIMEOUT", "300")),
    "ATOM_LOG_MORE": lambda: int(os.getenv("ATOM_LOG_MORE", "0")) != 0,
    # RTL (rocm-trace-lite) GPU kernel tracing — set to output directory to enable.
    # When set, the server launch is wrapped with `rtl trace` to collect per-kernel
    # GPU timestamps for both prefill and decode phases.
    "ATOM_RTL_TRACE_DIR": lambda: os.getenv("ATOM_RTL_TRACE_DIR", None),
    # --- Model Loading ---
    "ATOM_DISABLE_MMAP": lambda: (
        os.getenv("ATOM_DISABLE_MMAP", "false").lower() == "true"
    ),
    # Worker threads for weight loading. >1 (default 16) enables the batched
    # parallel loader (per-fused-param CPU staging flushed with one H2D copy)
    # with that many threads; set to 1 to fall back to the original sequential
    # per-expert path.
    "ATOM_LOADER_NUM_THREADS": lambda: int(os.getenv("ATOM_LOADER_NUM_THREADS", "16")),
    # Host memory (MB) the API server keeps for reusing prompt tokenization
    # across requests (`segment_tokenizer.SegmentTokenizer`): segment ids and
    # stored prompts together, counted by the bytes they retain. 0 turns it off.
    "ATOM_TOKENIZE_CACHE_MB": lambda: int(os.getenv("ATOM_TOKENIZE_CACHE_MB", "512")),
    # Worker processes the API server tokenizes prompts in
    # (`entrypoints/openai/tokenize_pool.py`). 0 tokenizes in the server's own
    # preprocessing threads, which cannot encode in parallel.
    "ATOM_TOKENIZE_PROCESSES": lambda: int(os.getenv("ATOM_TOKENIZE_PROCESSES", "0")),
    # Chat completions prepared in those worker processes instead of on the API
    # server's event loop (`entrypoints/openai/chat_offload.py`): the loop takes
    # the raw body bytes, and a worker parses and validates the request, renders
    # the chat template, encodes the prompt and hashes its prefix blocks. An
    # agentic turn resends the whole conversation (~300 KB, ~100k tokens), and
    # that per-request work on the one loop thread is what capped the server's
    # request rate. Needs ATOM_TOKENIZE_PROCESSES > 0. Multimodal, pre-tokenized,
    # n > 1 and invalid requests stay on the in-process path, which also answers
    # every error. The first results are checked against the in-process path
    # and a difference turns this off. With ATOM_PRE_ENGINE_TIMING its
    # "arrival->handler" segment then includes the worker's whole job.
    "ATOM_API_OFFLOAD_PREPROCESS": lambda: (
        os.getenv("ATOM_API_OFFLOAD_PREPROCESS", "0") == "1"
    ),
    # With ATOM_API_OFFLOAD_PREPROCESS: host memory (MB) each tokenize worker
    # keeps for a `segment_tokenizer.SegmentTokenizer`, and chat completions
    # carrying a session header (X-Session-ID and the like) go to the worker
    # that session hashes to, so a conversation's next turn re-encodes only
    # what it added. 0 (default): every worker encodes whole prompts and any
    # worker takes any request.
    "ATOM_API_OFFLOAD_TOKENIZE_CACHE_MB": lambda: int(
        os.getenv("ATOM_API_OFFLOAD_TOKENIZE_CACHE_MB", "0")
    ),
    # Cheaper SSE streaming of chat completions on the API event loop: the stream
    # detokenizer decodes through the Rust tokenizer directly once a startup
    # probe shows it returns what `tokenizer.decode` does, and every SSE event
    # one engine chunk produces is sent as one write. Same text, events and
    # usage as without it.
    "ATOM_API_STREAM_FAST": lambda: os.getenv("ATOM_API_STREAM_FAST", "0") == "1",
    # With ATOM_API_STREAM_FAST: a chat stream sends at most one batch of SSE
    # events per this many ms; tokens arriving meanwhile merge into the next
    # batch (no token waits longer). Fewer frames per request on the event
    # loop; chunk boundaries change, the streamed text does not. 0: every chunk.
    "ATOM_API_STREAM_MIN_FRAME_MS": lambda: float(
        os.getenv("ATOM_API_STREAM_MIN_FRAME_MS", "0")
    ),
    # Keep the prompt block-hash chain (frontend prefix hashing) with each
    # tokenizer-cached prefix and extend it on the next turn instead of
    # rehashing the whole prompt. Content hashes only: KV residency is still
    # BlockManager's. 0 hashes every prompt in full.
    "ATOM_TOKENIZE_CACHE_BLOCK_HASHES": lambda: os.getenv(
        "ATOM_TOKENIZE_CACHE_BLOCK_HASHES", "1"
    )
    == "1",
    # Also run the tokenizer cache for a tokenizer whose normalizer is not the
    # identity (Qwen's NFC) when none of its added tokens is normalized: the
    # backend normalizes each piece between added tokens on its own then, so
    # encoding a piece alone stays exact (`AddedTokenSplitter.segments_exact`).
    # Off: such tokenizers re-encode every prompt in full.
    "ATOM_TOKENIZE_CACHE_PER_SEGMENT_NORMALIZER": lambda: os.getenv(
        "ATOM_TOKENIZE_CACHE_PER_SEGMENT_NORMALIZER", "0"
    )
    == "1",
    # Warm the page cache with a background sequential reader instead of
    # leaving it to demand faults through the mmap. Measured on a local NVMe:
    # the fault-driven pattern sustains 3.2 GB/s where the device does 6.9 and
    # a single sequential reader alone reaches 6.06, so the gap is the access
    # pattern rather than queue depth. On DeepSeek-R1 MXFP4 (350 GiB, TP=4)
    # this takes a cold load from ~156s to ~68s and leaves the warm case
    # slightly better too, so it is on by default; turn it off for storage
    # where a second sequential reader competes with the loader instead of
    # feeding it.
    "ATOM_LOADER_PREFETCH": lambda: (
        os.getenv("ATOM_LOADER_PREFETCH", "true").lower() == "true"
    ),
    # Shards read concurrently by the prefetcher. Kept small: the device here
    # saturates at 2 streams, and every thread also competes with the loader.
    "ATOM_LOADER_PREFETCH_THREADS": lambda: int(
        os.getenv("ATOM_LOADER_PREFETCH_THREADS", "4")
    ),
    "ATOM_LOADER_PREFETCH_BLOCK_MB": lambda: int(
        os.getenv("ATOM_LOADER_PREFETCH_BLOCK_MB", "16")
    ),
    # Hint the kernel to read each shard ahead. Off by default because it never
    # paid for itself once measured on its own: the read loop runs far ahead of
    # the workers, so WILLNEED is issued for the whole checkpoint within
    # seconds, and asking for 350 GiB of read-ahead is bookkeeping the kernel
    # largely discards. Cold load 193.0s vs 194.2s -- no effect; warm load
    # 27.3s vs 42.8s -- 15.5s of pure overhead. Kept as a switch rather than
    # deleted so the behaviour can be restored on storage that behaves
    # differently. Ignored when prefetching, which supersedes it.
    "ATOM_LOADER_FADVISE": lambda: (
        os.getenv("ATOM_LOADER_FADVISE", "false").lower() == "true"
    ),
    # Fail loading when the checkpoint does not deliver every routed expert of
    # a fused MoE parameter. On by default: the alternative is a model that
    # loads happily with some expert slots left at their init values, which
    # only shows up much later as an accuracy drop. Set to false to downgrade
    # to a warning when bringing up a checkpoint that is known to be partial.
    "ATOM_LOADER_STRICT_COVERAGE": lambda: (
        os.getenv("ATOM_LOADER_STRICT_COVERAGE", "true").lower() == "true"
    ),
    # Quantize eligible modules as they load to reduce peak memory. Streaming
    # quantizes local TP shards, so results may differ slightly from offline.
    "ATOM_ONLINE_QUANT_STREAMING": lambda: (
        os.getenv("ATOM_ONLINE_QUANT_STREAMING", "0").lower() in ("1", "true")
    ),
    # Tail workers for H2D, quantization, and source release. More workers
    # increase overlap and in-flight memory; 0 runs inline.
    "ATOM_ONLINE_QUANT_STREAMING_THREADS": lambda: int(
        os.getenv("ATOM_ONLINE_QUANT_STREAMING_THREADS", "4")
    ),
    # Stage on the host and upload once per completed parameter. Disabling this
    # buffers loader calls on meta and forces a single-threaded checkpoint walk.
    "ATOM_ONLINE_QUANT_STREAMING_HOST_STAGING": lambda: (
        os.getenv("ATOM_ONLINE_QUANT_STREAMING_HOST_STAGING", "1").lower()
        in ("1", "true")
    ),
    # --- Attention Backend ---
    # Use unified_attention (flash-style) for MHA paged/prefill attention instead
    # of pa_decode_gluon. Set to 1 to enable the unified_attention path.
    "ATOM_USE_UNIFIED_ATTN": lambda: os.getenv("ATOM_USE_UNIFIED_ATTN", "0") == "1",
    # Prefix-cached prefill attention split along the context into varlen
    # sequences of one FMHA launch, plus a causal launch over the new tokens
    # and a merge (atom/model_ops/attentions/prefix_split.py). 0 keeps the
    # single launch, which walks the whole context from a handful of
    # workgroups.
    "ATOM_PREFIX_SPLIT_ATTN": lambda: os.getenv("ATOM_PREFIX_SPLIT_ATTN", "1") == "1",
    # The GDN layers of a prefill step recorded into its token graph (bucket-
    # shaped kernel grids, state by slot; atom/model_ops/fla_ops/varlen_plan.py).
    # A step that writes state checkpoints, or holds more prefill requests than
    # ATOM_GDN_GRAPH_MAX_SEQS, runs eagerly as before. 0 keeps every GDN
    # prefill eager.
    "ATOM_GDN_PREFILL_IN_GRAPH": lambda: os.getenv("ATOM_GDN_PREFILL_IN_GRAPH", "1")
    == "1",
    # Drain the compute stream before a step's state maintenance copies
    # (checkpoint stores / restores, slot relocations). 1 (the default) keeps
    # the host from running ahead of the GPU across them; see
    # `AttentionMetadataBuilder.build`. "dp": only under DP attention (where the
    # race it closes was seen); 0: never.
    "ATOM_STATE_OPS_DRAIN": lambda: os.getenv("ATOM_STATE_OPS_DRAIN", "1"),
    "ATOM_GDN_GRAPH_MAX_SEQS": lambda: int(os.getenv("ATOM_GDN_GRAPH_MAX_SEQS", "8")),
    # Mixed steps (atom/model_engine/mixed_step.py): a step that prefills also
    # carries the running decode batch. One target forward over [prefill rows |
    # decode rows] (norms, GEMMs, router/shared expert, MoE once over all rows),
    # attention and GDN per segment on today's kernels and metadata, sampling,
    # verify and draft passes per segment as today. Numerical (the decode rows'
    # GEMMs run at another M), so default off; off = today's code paths.
    "ATOM_MIXED_STEP": lambda: os.getenv("ATOM_MIXED_STEP", "0") == "1",
    # Prefill token graphs for the GDN/MHA builder (Qwen3.5 / Qwen3-Next) under
    # DP attention. A DP group replays a prefill bucket only on a step every
    # rank prefills (`ForwardMode.prefill_graph_all_ranks`); any other step --
    # a rank decoding, or idle on a dummy decode -- runs eagerly as before, and
    # no rank is held to a dummy prefill (`Scheduler.dummy_prefill`). 0 (the
    # default) records no prefill buckets under DP.
    "ATOM_DP_PREFILL_GRAPH": lambda: os.getenv("ATOM_DP_PREFILL_GRAPH", "0") == "1",
    # Force Triton attention fallbacks where available. Set to 1 to bypass
    # optional ASM/OPUS fast paths during debugging.
    "ATOM_FORCE_ATTN_TRITON": lambda: os.getenv("ATOM_FORCE_ATTN_TRITON", "0") == "1",
    # Force the OPUS kernel for DeepSeek-V4 fp8 sparse prefill instead of the
    # aiter asm kernel (`mla_sparse_prefill_fp8_asm`, the default). Escape hatch
    # for the asm path; that kernel is gfx1250-only and hard-requires H == 128,
    # so smaller local head counts fall back to OPUS regardless of this flag.
    "ATOM_FORCE_V4_PREFILL_OPUS": lambda: (
        os.getenv("ATOM_FORCE_V4_PREFILL_OPUS", "0") == "1"
    ),
    # Reuse the gfx1250 H=128 sparse-prefill ASM kernel for DeepSeek-V4 fp8
    # decode. Ineligible shapes keep the dedicated decode ASM path.
    "ATOM_USE_V4_PREFILL_ASM_FOR_DECODE": lambda: (
        os.getenv("ATOM_USE_V4_PREFILL_ASM_FOR_DECODE", "0") == "1"
    ),
    # DeepSeek-V4 HCA (compress_ratio 128) fp8 decode through aiter's
    # persistent V4-NM kernel (one launch, in-kernel split + merge) instead of
    # the decode ASM + split plan. gfx950, 128 local heads only; quietly off
    # when aiter lacks mla_decode_fwd_v4_nm_ps.
    "ATOM_V4_HCA_PERSIST": lambda: os.getenv("ATOM_V4_HCA_PERSIST", "1") == "1",
    # Calls with fewer q rows stay on the ASM path, which is faster there.
    "ATOM_V4_HCA_PERSIST_MIN_ROWS": lambda: int(
        os.getenv("ATOM_V4_HCA_PERSIST_MIN_ROWS", "15")
    ),
    # Route the paged decode to aiter's FlyDSL kernel (with its work planner)
    # instead of gluon. Needs aiter with #5809.
    "ATOM_PA_FLYDSL": lambda: os.getenv("ATOM_PA_FLYDSL", "0") == "1",
    # Qwen QSA: score decode-sized index calls (<= 256 rows) with the MFMA
    # kernel that stacks the index heads into M; 0 keeps the CUDA-core one.
    "ATOM_QSA_STACKED_DECODE_SCORER": lambda: _flag_env(
        "ATOM_QSA_STACKED_DECODE_SCORER", "1"
    ),
    # Qwen QSA: the MTP draft layer keeps BF16 KV / index caches while the
    # target's are FP8 / FP4 (an FP8 draft KV lowers the acceptance length).
    "ATOM_QSA_DRAFT_KV_BF16": lambda: _flag_env("ATOM_QSA_DRAFT_KV_BF16", "1"),
    # Use gluon pa decode for some models
    "ATOM_USE_GLUON_PA_DECODE": lambda: (
        os.getenv("ATOM_USE_GLUON_PA_DECODE", "0") == "1"
    ),
    # --- Plugin Mode ---
    "ATOM_DISABLE_VLLM_PLUGIN": lambda: (
        os.getenv("ATOM_DISABLE_VLLM_PLUGIN", "0").lower() == "1"
    ),
    # vLLM plugin, DeepSeek-V4: directory for per-process cudagraph dispatch
    # counters (modes, overridden steps, guard trips), one JSON file per
    # process, rewritten every step. Unset: off.
    "ATOM_V4_CG_INSTR_DIR": lambda: os.getenv("ATOM_V4_CG_INSTR_DIR") or None,
    "ATOM_USE_CUSTOM_ALL_GATHER": lambda: (
        os.getenv("ATOM_USE_CUSTOM_ALL_GATHER", "1").lower() == "1"
    ),
    # Pure-DP LM head strategy (only active when the model TP group is size 1 and
    # the DP group is size > 1, i.e. pure DP attention on decode; every other
    # case — TP>1, DP off, prefill, ragged/draft rows — auto-falls back to the
    # replicated path via `_can_use_dp_sharded_head`):
    #   "all2all"   -> shard vocab across the DP group + gather hidden, then a
    #                  single all-to-all delivers each rank its own rows x full
    #                  vocab (config ③, minimal comm). DEFAULT.
    #   "allgather" -> same shard/gather, but vocab all-gather + scatter rows
    #                  (config ②); kept for A/B and as a fallback.
    #   "default"   -> replicated full-vocab GEMM per DP rank (big GEMM, no comm);
    #                  explicit opt-out.
    "ATOM_DP_LM_HEAD_MODE": lambda: os.getenv(
        "ATOM_DP_LM_HEAD_MODE", "all2all"
    ).lower(),
    # Native ATOM Qwen3.5 GDN MTP verify under ReplaySSM as one AITER kernel on
    # gfx1250 (fused_gdn_verify_qkvz; needs ATOM_GDN_FUSED_DECODE); "0" keeps the
    # separate conv/gating/ReplaySSM/norm kernels.
    "ATOM_GDN_FUSED_VERIFY": lambda: (
        os.getenv("ATOM_GDN_FUSED_VERIFY", "1").lower() not in ("0", "false")
    ),
    # All-greedy TP decode steps take the target's argmax from the LM head
    # (per-shard maxima, a [rows, 2] gather) instead of all-gathering the
    # [rows, vocab] logits. Token-identical; 0 restores the logits path.
    "ATOM_GREEDY_ARGMAX_HEAD": lambda: (
        os.getenv("ATOM_GREEDY_ARGMAX_HEAD", "1").lower() in ("1", "true")
    ),
    # Speculative verify at TP > 1 with top-k sampling (k <= ATOM_TOPK_CANDIDATES):
    # the LM head hands the sampler each row's top candidates of every vocab shard
    # instead of all-gathering the [rows, vocab] logits, and the sampler draws from
    # those (ModelRunner._topk_candidates_step).
    "ATOM_TOPK_CANDIDATE_HEAD": lambda: (
        os.getenv("ATOM_TOPK_CANDIDATE_HEAD", "0").lower() in ("1", "true")
    ),
    "ATOM_TOPK_CANDIDATES": lambda: int(os.getenv("ATOM_TOPK_CANDIDATES", "20")),
    # Decode step glue (atom/model_ops/step_glue.py), TP > 1 candidate head:
    # the shard's top-k candidates (with the presence penalty) in two Triton
    # kernels instead of the penalty kernel + conversions + torch.topk.
    "ATOM_GLUE_SHARD_TOPK": lambda: os.getenv("ATOM_GLUE_SHARD_TOPK", "0") == "1",
    # The verify's sampler, rejection, presence marks and next anchors in one
    # kernel, rank-identical (counter-based noise), so no rank-0 broadcast.
    # Needs ATOM_TOPK_CANDIDATE_HEAD's candidate path.
    "ATOM_GLUE_STEP_SAMPLE": lambda: os.getenv("ATOM_GLUE_STEP_SAMPLE", "0") == "1",
    # With ATOM_GLUE_STEP_SAMPLE: compare every step's tokens across the TP
    # ranks (a host sync); on a mismatch log it and take rank 0's.
    "ATOM_GLUE_CHECK": lambda: os.getenv("ATOM_GLUE_CHECK", "0") == "1",
    # Pure-DP draft greedy argmax: shard the draft lm_head vocab across the DP
    # group so each rank reads [H, V/dp] instead of the full [H, V], exchanging
    # only the packed [N, 2]. Active only for a unified (rectangular) pure-DP
    # draft step; everything else falls back to the replicated local argmax.
    "ATOM_DP_DRAFT_ARGMAX": lambda: (
        os.getenv("ATOM_DP_DRAFT_ARGMAX", "1").lower() in ("1", "true")
    ),
    # Row count (running_tokens) above which it falls back: the hidden gather
    # grows with rows, so the shard only pays at small M. ~256 is the V4-Pro
    # crossover.
    "ATOM_DP_DRAFT_ARGMAX_MAX_ROWS": lambda: int(
        os.getenv("ATOM_DP_DRAFT_ARGMAX_MAX_ROWS", "256")
    ),
    "ATOM_USE_FLYDSL_GDR": lambda: os.getenv("ATOM_USE_FLYDSL_GDR", "0").lower() == "1",
    # Capture each declared draft pass into a per-captured-size CUDAGraph as it is
    # warmed, so the draft replays instead of relaunching every kernel. 0 drafts
    # eagerly. On by default: DSpark tp1 acceptance is 65.25% captured vs 65.21%
    # eager. Named for the draft, not a flavor -- see `DraftGraph.will_capture`.
    "ATOM_DRAFT_CUDAGRAPH": lambda: (
        os.getenv("ATOM_DRAFT_CUDAGRAPH", "1").lower() == "1"
    ),
    # Eagle/MTP draft step 0 as a graph on decode steps whose target replayed its
    # verify graph: same (running_bs, mtp_k + 1) shape, read off the target's own
    # metadata. 0 keeps step 0 eager everywhere.
    "ATOM_DRAFT_STEP0_CUDAGRAPH": lambda: (
        os.getenv("ATOM_DRAFT_STEP0_CUDAGRAPH", "1").lower() == "1"
    ),
    # --- Qwen3.5 MTP draft path (all default OFF) ---
    # Qwen3.5 MTP: the fc (2H -> H, bf16) replicated on every TP rank instead of
    # column-parallel + all-gather. Drops an RCCL all-gather and its reorder copy
    # per draft pass for 12 MB of weight per rank; the GEMM is bitwise the same.
    # A prefill chunk over 1024 tokens keeps this rank's rows and the gather.
    "ATOM_MTP_REPLICATED_FC": lambda: _flag_env("ATOM_MTP_REPLICATED_FC", "0"),
    # Full vocab embedding on every rank for the MTP draft only (the target keeps
    # its sharded one): a local lookup instead of masked-embedding + all-reduce,
    # bit-identical (x + 0 + 0 + 0). +(tp-1)/tp of the table (~0.76 GB) per rank.
    "ATOM_QWEN35_MTP_REPLICATED_EMBED": lambda: (
        os.getenv("ATOM_QWEN35_MTP_REPLICATED_EMBED", "0").lower() in ("1", "true")
    ),
    # Qwen3.5 MTP: pre_fc_norm_embedding and pre_fc_norm_hidden in one launch of
    # the two-input Gemma norm, written straight into the fc input -- no
    # torch.cat. Same kernel and math as the two norms, so bitwise the same.
    "ATOM_MTP_DUAL_PRE_FC_NORM": lambda: _flag_env("ATOM_MTP_DUAL_PRE_FC_NORM", "0"),
    # TP greedy argmax head: exchange the per-rank (max, index) packs through an
    # all-reduce of a zero-padded byte image (exact: one nonzero term a value)
    # instead of the custom all-gather, and pick the winner in one kernel. Three
    # launches instead of six; token-identical.
    "ATOM_ARGMAX_HEAD_AR_GATHER": lambda: _flag_env("ATOM_ARGMAX_HEAD_AR_GATHER", "0"),
    # With ATOM_ARGMAX_HEAD_AR_GATHER on gfx1250: the per-rank argmax pack image
    # comes out of the LM-head GEMM's epilogue (aiter gemm_a16w16_argmax_units)
    # -- the logits are never written and the separate argmax kernel goes. The
    # same GEMM tiles and bf16 logits, so the same draft ids, ties included.
    "ATOM_LM_HEAD_ARGMAX_EPILOGUE": lambda: _flag_env(
        "ATOM_LM_HEAD_ARGMAX_EPILOGUE", "0"
    ),
    # TP4 greedy argmax head on gfx1250: the GEMM's per-tile argmax keys (as
    # ATOM_LM_HEAD_ARGMAX_EPILOGUE), then one aiter kernel that reduces them,
    # exchanges the (max, token) packs over its own IPC inboxes and picks the
    # winner (argmax_exchange_pick): two launches for the head instead of four.
    # Token-identical, ties included. Its inboxes are made with the LM head.
    "ATOM_LM_HEAD_ARGMAX_EXCHANGE": lambda: _flag_env(
        "ATOM_LM_HEAD_ARGMAX_EXCHANGE", "0"
    ),
    # GDN-hybrid MTP: each draft step's context_lens fix-up and kv_indptr rebuild
    # (GDNAttentionMetadataBuilder.prepare_mtp_decode) in one Triton launch
    # instead of up to seven eager ones. Integer math, so the same result.
    "ATOM_MTP_FUSED_KV_INDPTR": lambda: _flag_env("ATOM_MTP_FUSED_KV_INDPTR", "0"),
    # Qwen3.5 MTP: the draft token's embedding gather, both pre-fc Gemma norms
    # and their concat in one launch writing the fc input (instead of gather +
    # two norm launches + torch.cat, or gather + the dual norm of
    # ATOM_MTP_DUAL_PRE_FC_NORM, which it supersedes): aiter's norm with its
    # q_row_index gather where aiter has it, else a Triton kernel reproducing
    # aiter's reduction order. Bitwise the same either way.
    "ATOM_MTP_FUSED_EMBED_PRE_FC_NORM": lambda: _flag_env(
        "ATOM_MTP_FUSED_EMBED_PRE_FC_NORM", "0"
    ),
    # Qwen3.5 MTP: the pre-fc norms and the fc in one aiter kernel
    # (fused_rmsnorm_gemm_a16w16) on a pass of up to 32 rows. norm_e(embed) is
    # a table normed once at load by the norm kernel itself (+1 GB a rank, the
    # size of the replicated embedding), gathered by id; norm_h(hidden) runs in
    # the GEMM's prologue with the norm kernel's rstd. Bitwise the same as the
    # norm kernel + fc GEMM. Needs ATOM_QWEN35_MTP_REPLICATED_EMBED (or TP 1)
    # and the replicated bf16 fc (ATOM_MTP_REPLICATED_FC or TP 1); a wider pass
    # keeps the unfused path.
    "ATOM_MTP_FUSED_FC_NORM": lambda: _flag_env("ATOM_MTP_FUSED_FC_NORM", "0"),
    # GDN-hybrid MTP (Qwen3.5 / Next): EagleProposer's eager glue between its
    # draft passes fused -- step 0's staging in one launch on a uniform verify
    # batch, and each later pass's metadata advance + input staging + draft id
    # export in one launch plus the kv_indices generation (57 launches a
    # decode step at mtp_k=3 down to 6). Same metadata and inputs, bit for bit.
    "ATOM_MTP_FUSED_DRAFT_GLUE": lambda: _flag_env("ATOM_MTP_FUSED_DRAFT_GLUE", "0"),
    # With ATOM_MTP_FUSED_DRAFT_GLUE and aiter's gfx1250 token split
    # (AITER_GFX12_TOKEN_SPLIT=1): the advance kernel also writes the next pass's
    # attention tiles per segment, which the pass's unified attention then reads
    # instead of launching gfx12_token_split_tiles. The same int32.
    "ATOM_MTP_ADVANCE_TOKEN_SPLIT": lambda: _flag_env(
        "ATOM_MTP_ADVANCE_TOKEN_SPLIT", "0"
    ),
    # MTP verify: the work after sampling in one kernel (verify_epilogue.py) --
    # the rejection, the presence marks, the next-anchor gather, and, for the
    # drafter, step 0's staging (with ATOM_MTP_FUSED_DRAFT_GLUE on a uniform
    # graphed verify) and the draft presence reset
    # (ATOM_MTP_DRAFT_PRESENCE_PENALTY). Replaces ~10 eager launches between the
    # sampler and the first draft pass. Same tokens and state, bit for bit.
    "ATOM_MTP_FUSED_VERIFY_EPILOGUE": lambda: _flag_env(
        "ATOM_MTP_FUSED_VERIFY_EPILOGUE", "0"
    ),
    # With ATOM_MTP_FUSED_VERIFY_EPILOGUE: the epilogue also writes the output
    # rows and the [accepted, rejected] status straight into pinned host slots
    # and flags them (system-scope release); the host polls the flag instead of
    # an event record, two side-stream D2H copies and their completion events
    # (output_transfer.HostHandoffRing). Not on a step with logprobs.
    "ATOM_MTP_VERIFY_HOST_HANDOFF": lambda: _flag_env(
        "ATOM_MTP_VERIFY_HOST_HANDOFF", "0"
    ),
    # The verifier's presence penalty on the draft's argmax too (TP1 LM head): a
    # draft row loses the request's presence_penalty on every token it has emitted
    # and on the drafts before it in this step, as its verify row will, so the
    # draft stops proposing the tokens the penalized target turns down. Changes
    # only the proposals: the output distribution is the verifier's either way.
    "ATOM_MTP_DRAFT_PRESENCE_PENALTY": lambda: _flag_env(
        "ATOM_MTP_DRAFT_PRESENCE_PENALTY", "0"
    ),
    # Speculative rejection sampling (model_ops/spec_rejection.py, TP1 draft LM
    # head): the draft passes draw their tokens from the draft head's
    # distribution q with the verify's sampler (aiter topk_topp_sample: top
    # ATOM_MTP_RS_DRAFT_TOPK logits, the request's temperature and top-p, the draft
    # presence penalty in its kernel) and keep its record of q; a verify row
    # accepts its draft with min(1, p/q) and otherwise draws from max(0, p - q),
    # p the official sampler's own distribution. Exact like the default rule
    # (draft = argmax, kept when the target's own sample equals it); more drafts
    # stand when q is close to p. Verify steps the fused sampler does not serve,
    # or with top_k not an int <= ATOM_MTP_RS_MAX_TOPK (at most 64), keep the
    # default rule (still exact with sampled drafts).
    # With ATOM_MTP_REJECTION_SAMPLING and ATOM_MTP_FUSED_DRAFT_GLUE: each draft
    # pass's record store (two index_copy_) runs inside the advance kernel, and
    # the last pass's store and draft id export in one launch. The same int32
    # copies; 7 launches a step at mtp_k=3 down to 1.
    "ATOM_MTP_FUSED_RS_STORE": lambda: _flag_env("ATOM_MTP_FUSED_RS_STORE", "0"),
    # GDN speculative decode: the metadata builder's padding after the ReplaySSM
    # commit (state index / mask / accepted-count fills and the query prefix
    # copy + broadcast: 5 launches and a memcpy a step) in one Triton launch.
    # The same values.
    "ATOM_GDN_FUSED_DECODE_PAD": lambda: _flag_env("ATOM_GDN_FUSED_DECODE_PAD", "0"),
    # With ATOM_MTP_REJECTION_SAMPLING: the draft sampler's uniforms from a
    # Philox kernel with a device counter instead of torch's generator, so the
    # recorded draft passes hold no torch RNG and their replays skip its two
    # seed / offset fills. Different (equally uniform) draws.
    "ATOM_MTP_DRAFT_DEVICE_RNG": lambda: _flag_env("ATOM_MTP_DRAFT_DEVICE_RNG", "0"),
    "ATOM_MTP_REJECTION_SAMPLING": lambda: _flag_env(
        "ATOM_MTP_REJECTION_SAMPLING", "0"
    ),
    "ATOM_MTP_RS_DRAFT_TOPK": lambda: int(os.getenv("ATOM_MTP_RS_DRAFT_TOPK", "20")),
    "ATOM_MTP_RS_MAX_TOPK": lambda: int(os.getenv("ATOM_MTP_RS_MAX_TOPK", "64")),
    # The MTP draft passes' LM head from a 128x128-block FP8 (e8m0 scales) copy of
    # the head (TP1): half the bytes a pass. The verify rows keep the bf16 head, so
    # only how often drafts are accepted can change, not the output distribution.
    "ATOM_MTP_DRAFT_LM_HEAD_FP8": lambda: _flag_env("ATOM_MTP_DRAFT_LM_HEAD_FP8", "0"),
    # The MTP draft passes' LM head over a subset of the vocabulary: half-open id
    # ranges, "a:b,c:d" (e.g. "0:98790,248044:248070", Qwen3.6's lowest ids and its
    # special tokens; model_ops/draft_vocab.py). Drafts outside are never proposed;
    # the verify keeps the whole head. With ATOM_MTP_DRAFT_LM_HEAD_FP8 the subset
    # head is FP8 (the full FP8 copy is not made) and its size a multiple of 128;
    # untuned on gfx1250, an odd multiple of 512 (98816 above) gets aiter's x512
    # FlyDSL tile, a multiple of 1024 (98304) an x1024 one with half the
    # workgroups (~12 us slower a pass at 24-56 rows on MI455X). TP1. "": off.
    "ATOM_MTP_DRAFT_VOCAB": lambda: os.getenv("ATOM_MTP_DRAFT_VOCAB", ""),
    # The MTP draft layer's attention over its last N positions only (0: full).
    # A mask, the KV cache is unchanged; the verify keeps full attention.
    "ATOM_MTP_DRAFT_ATTN_WINDOW": lambda: int(
        os.getenv("ATOM_MTP_DRAFT_ATTN_WINDOW", "0")
    ),
    # Diagnostics: a directory; each engine appends one JSON line per finished
    # request to spec_steps_<pid>.jsonl there (prompt length, the prompt's first
    # 64 / last 16 ids, the completion ids, and the tokens each step emitted,
    # negative for a step that verified no drafts). For offline studies of
    # drafting policies against the realized MTP outcomes. Off when empty.
    "ATOM_SPEC_STEP_LOG": lambda: os.getenv("ATOM_SPEC_STEP_LOG", ""),
    # With ATOM_MTP_FUSED_DRAFT_GLUE: skip the per-pass kv_indices generation
    # where no draft attention reads kv_indices (page sizes other than 256 / 1024,
    # whose persistent ASM decode is its only reader). kv_indptr is still written.
    "ATOM_MTP_SKIP_DRAFT_KV_INDICES": lambda: _flag_env(
        "ATOM_MTP_SKIP_DRAFT_KV_INDICES", "0"
    ),
    # Debug: all-gather each step's draft ids over TP after propose and log any
    # rank disagreement. Syncs the host every decode step -- validation only.
    "ATOM_MTP_DRAFT_RANK_CHECK": lambda: (
        os.getenv("ATOM_MTP_DRAFT_RANK_CHECK", "0").lower() in ("1", "true")
    ),
    # --- MoE (DeepSeek-style shared experts) ---
    # Dual-stream MoE only when num_tokens <= threshold; 0 disables dual-stream registration.
    # Qwen3-Next / Qwen3.5: run the unfused shared expert beside the routed
    # experts on a side stream (up to ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD tokens).
    # Off by default: captured into the decode graphs, the fork runs as a parallel
    # branch on a second stream, so every decode step runs on two streams.
    "ATOM_QWEN_SHARED_EXPERT_STREAM": lambda: (
        os.getenv("ATOM_QWEN_SHARED_EXPERT_STREAM", "0").lower() in ("1", "true")
    ),
    # Qwen3-Next / Qwen3.5: pad each rank's MXFP4 experts to 128 columns instead
    # of 256 when the shard is a multiple of 128 (TP4: 128 rather than 256).
    # Qwen3.5/3.6: the MXFP4 routed experts take MXFP8 activations (A8W4) rather
    # than MXFP4 (FusedMoE mxfp4_fp8_activations). Same weights.
    "ATOM_QWEN_MOE_A8W4": lambda: os.getenv("ATOM_QWEN_MOE_A8W4", "0") == "1",
    # With fp8_activations (ATOM_QWEN_MOE_A8W4): A8W4 on decode steps only;
    # prefill steps keep MXFP4 activations (A4W4) and their fused fp4 route quant.
    "ATOM_MOE_A8W4_PREFILL_A4W4": lambda: (
        os.getenv("ATOM_MOE_A8W4_PREFILL_A4W4", "0") == "1"
    ),
    "ATOM_QWEN_MOE_PAD_ALIGN_128": lambda: (
        os.getenv("ATOM_QWEN_MOE_PAD_ALIGN_128", "0").lower() in ("1", "true")
    ),
    # Run the engine-core and worker loops under a frame that holds one large
    # CPython data-stack chunk (atom/utils/deep_stack.py): on CPython 3.11 / 3.12
    # a hot path straddling the end of a 16 KiB frame chunk maps and unmaps a
    # chunk on every call across it, each munmap a TLB shootdown.
    "ATOM_DEEP_FRAME_STACK": lambda: (
        os.getenv("ATOM_DEEP_FRAME_STACK", "1").lower() in ("1", "true")
    ),
    "ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD": lambda: int(
        os.getenv("ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD", "1024")
    ),
    # Fuse into a per-rank replica without EPLB. EPLB always fuses it as routed.
    "ATOM_FUSE_SHARED_EXPERT": lambda: (
        os.getenv("ATOM_FUSE_SHARED_EXPERT", "1").lower() == "1"
    ),
    # Fuse an MXFP8 shared expert into MXFP4 routed experts (the Quark MXFP4
    # export of MiniMax-M3.1) by re-quantizing the shared expert MXFP8 -> MXFP4
    # at load, so the MoE runs as one 129-expert / top-5 fused MoE. Off by
    # default: the shared expert, which every token uses, then carries MXFP4
    # rounding error. Without it the shared expert stays an MXFP8 MLP.
    "ATOM_FUSE_MXFP8_SHARED_INTO_MXFP4": lambda: (
        os.getenv("ATOM_FUSE_MXFP8_SHARED_INTO_MXFP4", "0") == "1"
    ),
    # Gate/Up interleave mode for MoE weight preshuffle and kernel gate_mode.
    # "0" (default) = SEPARATED layout; "1" = INTERLEAVE layout.
    "ATOM_MOE_GU_ITLV": lambda: os.getenv("ATOM_MOE_GU_ITLV", "0") == "1",
    # --- MoE all2all (MoRI) wire format ---
    "ATOM_MORI_FP4_DISPATCH": lambda: os.getenv("ATOM_MORI_FP4_DISPATCH", "0") == "1",
    # Combine-side codec. "none" (the MoRI default) sends bf16 back;
    # "fp8_blockwise" selects EpCombineIntraNodeKernel_*_fp8bwq_*.
    "ATOM_MORI_COMBINE_QUANT": lambda: os.getenv("ATOM_MORI_COMBINE_QUANT", "none"),
    # --- EPLB ---
    # Stop periodic EPLB rebalancing after this many rebalances have run and
    # keep that expert placement for the rest of the process. Rebalances the
    # balancedness gate skips do not count. 0 (default) = no limit.
    "ATOM_EPLB_MAX_REBALANCES": lambda: _int_env("ATOM_EPLB_MAX_REBALANCES", 0),
    # --- MTP (relaxed mtp for quantized mtp) ---
    "ATOM_ENABLE_RELAXED_MTP": lambda: (
        os.getenv("ATOM_ENABLE_RELAXED_MTP", "0").lower() == "1"
    ),
    # --- Sampling ---
    # Top-k / top-p sampling: compute softmax(logits / temperature) over the
    # vocab with a split-row Triton kernel (atom/model_ops/split_softmax.py)
    # instead of the eager division and torch's one-block-a-row softmax.
    "ATOM_SAMPLER_SPLIT_SOFTMAX": lambda: (
        os.getenv("ATOM_SAMPLER_SPLIT_SOFTMAX", "0") == "1"
    ),
    # Top-k / top-p sampling from bf16 logits in two kernels (aiter
    # topk_topp_sample) when the sampler would take aiter's top-k-first path
    # with the small-k top-p draw (scalar top_k <= 64, a top_p, and
    # AITER_TOPK_FIRST_SMALL_K_TOPP=1): no fp32 softmax over the vocab, no
    # full-vocab top-k and argmax. Verification sampling also reads the verify
    # and bonus rows in place. Same algorithm and the same torch.rand draw a
    # row; the k columns are the largest logits, the lowest column first on a
    # tie (the radix top-k's tie order is not fixed).
    "ATOM_FUSED_TOPK_TOPP_SAMPLE": lambda: (
        os.getenv("ATOM_FUSED_TOPK_TOPP_SAMPLE", "0") == "1"
    ),
    # With ATOM_FUSED_TOPK_TOPP_SAMPLE: aiter's Gluon stats and select kernels
    # (gfx1250, gluon_select) and the uniform made in the kernel (Philox keyed
    # by the CUDA seed, a counter a call and the row) in place of torch.rand.
    "ATOM_SAMPLER_GLUON_SELECT": lambda: (
        os.getenv("ATOM_SAMPLER_GLUON_SELECT", "0") == "1"
    ),
    # --- Atomesh ---
    # Build atomesh when installing ATOM from source.
    "ATOM_MESH_BUILD": lambda: os.getenv("ATOM_MESH_BUILD", "0") == "1",
    # Optional Cargo features for the Atomesh package build (e.g. "ext-proc").
    "ATOM_MESH_FEATURES": lambda: os.getenv("ATOM_MESH_FEATURES", "").strip(),
    # Route the OpenAI-compatible server entrypoint through Atomesh.
    "USE_ATOMESH_ENTRYPOINTS": lambda: os.getenv("USE_ATOMESH_ENTRYPOINTS", "0") == "1",
    # --- Gradient Control ---
    # Enable gradient tracking on model parameters.  Default "0" (disabled)
    # is correct for inference; set to "1" only for training / fine-tuning.
    "ATOM_REQUIRES_GRAD": lambda: os.getenv("ATOM_REQUIRES_GRAD", "0") == "1",
    # --- Bpreshuffle for weight ---
    # Preshuffle weight.  Default "1" (enabled)
    "ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE": lambda: (
        os.getenv("ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE", "1") == "1"
    ),
    "ATOM_USE_FP4_NON_SHUFFLE_TRITON_GEMM": lambda: (
        os.getenv("ATOM_USE_FP4_NON_SHUFFLE_TRITON_GEMM", "0") == "1"
    ),
    # gfx1250 MXFP4 (per_1x32) linears through aiter's gemm_a4w4
    "ATOM_FP4_MXSCALE_USE_32X4_SCALE_SHUFFLE": lambda: (
        os.getenv("ATOM_FP4_MXSCALE_USE_32X4_SCALE_SHUFFLE", "0") == "1"
    ),
    # --- V4 Attention Backend Refactor (PR-A: kill .item(), unlock CUDAGraph) ---
    # `legacy` (default) keeps the per-seq Python dispatch loop with .item()
    # syncs in deepseek_v4.py. `new` routes through V4AttentionBackend with
    # batched Triton kernels (no GPU→CPU sync, CUDAGraph-capturable).
    # During Phase 1/2 migration, individual sites can be flipped to `new`
    # for byte-equal A/B verification via dump-bisect.
    "ATOM_V4_BACKEND": lambda: os.getenv("ATOM_V4_BACKEND", "legacy"),
    # Comma-separated layer ids to route through the new backend (others stay
    # legacy). Empty means: respect ATOM_V4_BACKEND for all layers. Used for
    # layer-by-layer bisect during migration. Example: "0,3,15,30".
    "ATOM_V4_BACKEND_LAYERS": lambda: os.getenv("ATOM_V4_BACKEND_LAYERS", ""),
    # --- Debug Dump (atom/utils/debug_helper/) ---
    # All disabled (empty / no-op) by default. Set to enable instrumentation
    # for forward / weight / sampler bisecting; safe to leave wired in
    # production paths.
    #
    # Forward hidden_state dump per Block.
    "ATOM_FWD_DUMP_DIR": lambda: os.getenv("ATOM_FWD_DUMP_DIR", ""),
    "ATOM_FWD_DUMP_LAYERS": lambda: os.getenv("ATOM_FWD_DUMP_LAYERS", ""),
    # Override for non-DeepSeek models (e.g. "DecoderLayer" for Llama).
    "ATOM_FWD_DUMP_BLOCK_CLASS": lambda: os.getenv(
        "ATOM_FWD_DUMP_BLOCK_CLASS", "Block"
    ),
    "ATOM_FWD_DUMP_LAYER_ATTR": lambda: os.getenv(
        "ATOM_FWD_DUMP_LAYER_ATTR", "layer_id"
    ),
    "ATOM_FWD_DUMP_ONE_SHOT": lambda: os.getenv("ATOM_FWD_DUMP_ONE_SHOT", "1") == "1",
    # Per-rank weight dump + sys.exit(0) — for byte-equal weight comparison.
    "ATOM_WEIGHT_DUMP_DIR": lambda: os.getenv("ATOM_WEIGHT_DUMP_DIR", ""),
    "ATOM_WEIGHT_DUMP_LAYERS": lambda: os.getenv("ATOM_WEIGHT_DUMP_LAYERS", "0"),
    "ATOM_WEIGHT_DUMP_EXIT": lambda: os.getenv("ATOM_WEIGHT_DUMP_EXIT", "1") == "1",
    # Sampler top-K logits log — int K, 0/empty disables.
    "ATOM_DEBUG_TOPK": lambda: int(os.getenv("ATOM_DEBUG_TOPK", "0") or "0"),
    "ATOM_DEBUG_TOPK_PATH": lambda: os.getenv("ATOM_DEBUG_TOPK_PATH", ""),
    # KV cache event publisher (see atom/distributed/kv_events.py).
    "ATOM_KV_EVENTS_ENABLE": lambda: os.getenv("ATOM_KV_EVENTS_ENABLE", "0") == "1",
    "ATOM_KV_EVENTS_PUBLISHER": lambda: os.getenv("ATOM_KV_EVENTS_PUBLISHER", "zmq"),
    "ATOM_KV_EVENTS_ENDPOINT": lambda: os.getenv(
        "ATOM_KV_EVENTS_ENDPOINT", "tcp://127.0.0.1:5557"
    ),
    "ATOM_KV_EVENTS_TOPIC": lambda: os.getenv("ATOM_KV_EVENTS_TOPIC", ""),
    # ROUTER endpoint for the replay socket; empty string disables replay.
    "ATOM_KV_EVENTS_REPLAY_ENDPOINT": lambda: os.getenv(
        "ATOM_KV_EVENTS_REPLAY_ENDPOINT", ""
    ),
    # Size of the replay ring buffer (distinct from the send queue depth).
    "ATOM_KV_EVENTS_REPLAY_BUFFER_STEPS": lambda: int(
        os.getenv("ATOM_KV_EVENTS_REPLAY_BUFFER_STEPS", "10000") or "10000"
    ),
    "ATOM_KV_EVENTS_HWM": lambda: int(os.getenv("ATOM_KV_EVENTS_HWM", "0") or "0"),
    "ATOM_KV_EVENTS_BUFFER_STEPS": lambda: int(
        os.getenv("ATOM_KV_EVENTS_BUFFER_STEPS", "10000") or "10000"
    ),
    # Force-skip the draft-model forward in eagle/MTP propose() and return
    # sentinel draft token ids (int max) so rejection_sampler rejects all
    # speculative tokens. Used to reproduce 100% rejection behavior — the
    # worst case for ring-buffer aliasing in compressor state caches.
    # Default: False (run the draft model normally).
    "ATOM_DEBUG_FORCE_SKIP_DRAFT_MODEL": lambda: (
        os.getenv("ATOM_DEBUG_FORCE_SKIP_DRAFT_MODEL", "0") == "1"
    ),
    # Run the DSpark draft model eager, bypassing torch.compile, while leaving
    # the target compiled. Rollback lever for the draft's compiled path; prefer
    # it over --level 0, which disables compilation for BOTH models. Note that
    # --enforce-eager does NOT disable it: support_torch_compile keys off
    # compilation_config.level only (see atom/utils/decorators.py:485).
    # Default: False (compile the draft).
    "ATOM_DSPARK_DISABLE_COMPILE": lambda: (
        os.getenv("ATOM_DSPARK_DISABLE_COMPILE", "0") == "1"
    ),
    # NOTE: DSpark runtime knobs (confidence_schedule, ragged,
    # ragged_graph_sizes, q_buckets, disable_sps_calib) are no longer env vars.
    # They are configured via --dspark-config (JSON dict) and carried in
    # config.dspark (see atom/config.py DSparkConfig). See
    # recipes/DSpark.md.
    # --- PrefillDelayer (cross-DP prefill alignment) ---
    # Master switch; default on. Set "0" to disable construction.
    # The delayer is a prefill COALESCER: it holds back prefill admission under
    # DP-attention until the accumulated prefill fills a worthwhile forward, so
    # fragmented short-input prefills / small partial tail chunks batch into one
    # forward instead of firing many tiny ones.
    "ATOM_ENABLE_PREFILL_DELAYER": lambda: (
        os.getenv("ATOM_ENABLE_PREFILL_DELAYER", "1").lower() in ("1", "true")
    ),
    # Fill target: release prefill once accumulated pending tokens reach
    # target_fill * max_num_batched_tokens (averaged across prefillable ranks).
    # In (0, 1]; higher batches harder (fewer, larger prefills) at some TTFT
    # cost. Default 0.9.
    "ATOM_PREFILL_DELAYER_TARGET_FILL": lambda: float(
        os.getenv("ATOM_PREFILL_DELAYER_TARGET_FILL", "0.9")
    ),
    # TTFT bound: max consecutive scheduler ticks a held prefill waits before
    # force-release (deterministic across ranks; replaces the old wall-clock +
    # pass-count pair).
    "ATOM_PREFILL_DELAYER_TTFT_MAX_TICKS": lambda: int(
        os.getenv("ATOM_PREFILL_DELAYER_TTFT_MAX_TICKS", "200")
    ),
    # Tight bound (ticks) for a held mid-chunked-prefill: a partial holds already
    # allocated KV, so it force-releases sooner than a fresh prefill.
    "ATOM_PREFILL_DELAYER_PARTIAL_MAX_TICKS": lambda: int(
        os.getenv("ATOM_PREFILL_DELAYER_PARTIAL_MAX_TICKS", "100")
    ),
    # Consecutive non-growing ticks after which the coalescer gives up waiting
    # (burst ended, more won't come) and releases, including while some DP rank
    # has no prefill.
    "ATOM_PREFILL_DELAYER_STALL_TICKS": lambda: int(
        os.getenv("ATOM_PREFILL_DELAYER_STALL_TICKS", "10")
    ),
    # With DP prefill cost balancing: also release while some DP rank has no
    # prefill when the work expected to reach that rank in a held decode step
    # can't pay for the requests it delays, or once they have waited as long
    # as the decode stall of one unaligned prefill step.
    "ATOM_PREFILL_DELAYER_COST_GATE": lambda: (
        os.getenv("ATOM_PREFILL_DELAYER_COST_GATE", "1").lower() in ("1", "true")
    ),
    # KV high watermark: at/above this KV usage a prefillable rank force-releases
    # (can't accumulate a bigger batch anyway).
    "ATOM_PREFILL_DELAYER_KV_HIGH_WATERMARK": lambda: float(
        os.getenv("ATOM_PREFILL_DELAYER_KV_HIGH_WATERMARK", "0.9")
    ),
    # Optional KV-usage low watermark: below it a prefillable rank force-releases
    # (GPU starving — feed it). Empty string => None => disabled.
    "ATOM_PREFILL_DELAYER_TOKEN_USAGE_LOW_WATERMARK": lambda: (
        None
        if os.getenv("ATOM_PREFILL_DELAYER_TOKEN_USAGE_LOW_WATERMARK", "") == ""
        else float(os.getenv("ATOM_PREFILL_DELAYER_TOKEN_USAGE_LOW_WATERMARK"))
    ),
    # After decode protection, bound extra coalescing by queue age. Checkpoint
    # dependency waits use TTFT_MAX_TICKS; this is not an end-to-end TTFT bound.
    # Empty string => None => disabled.
    "ATOM_PREFILL_DELAYER_MAX_QUEUE_MS": lambda: (
        None
        if os.getenv("ATOM_PREFILL_DELAYER_MAX_QUEUE_MS", "") == ""
        else float(os.getenv("ATOM_PREFILL_DELAYER_MAX_QUEUE_MS"))
    ),
    # After a prefill forward, protect this many scheduler passes for decode
    # before allowing another prefill. Mirrors SGLang's
    # --prefill-decode-interval; 0 disables the hard interval.
    # A nonzero interval also enables local coalescing on TP without PP.
    # Latency over coalescing: with a TP-local PrefillDelayer holding, still
    # finish mid-chunked-prefill seqs that have at most this many tokens left
    # (the tail after a state-checkpoint cut). 0 disables.
    "ATOM_PREFILL_TAIL_SKIPS_HOLD_TOKENS": lambda: int(
        os.getenv("ATOM_PREFILL_TAIL_SKIPS_HOLD_TOKENS", "0")
    ),
    "ATOM_PREFILL_DECODE_INTERVAL": lambda: int(
        os.getenv("ATOM_PREFILL_DECODE_INTERVAL", "0")
    ),
    # Memoise a waiting request's prefix walk across the per-tick probes (the
    # delayer, the DP chunk-cost estimate; `BlockManager.can_allocate_memoized`).
    # "0" re-walks every tick.
    "ATOM_PREFIX_WALK_MEMO": lambda: os.getenv("ATOM_PREFIX_WALK_MEMO", "1") == "1",
    # Hash the prompt block chain in the frontend and ship it to the engine.
    # "0" leaves all hashing to the engine.
    "ATOM_FRONTEND_PREFIX_HASH": lambda: (
        os.getenv("ATOM_FRONTEND_PREFIX_HASH", "1") == "1"
    ),
    # One-pass prefix-hit walk (`BlockManager._hit_walk`) whose ids `allocate`
    # claims. "0" walks block by block with a token compare per block.
    "ATOM_PREFIX_FAST_WALK": lambda: os.getenv("ATOM_PREFIX_FAST_WALK", "1") == "1",
    # --- TBO prefill ubatch splitting ---
    # Split prefill ubatches at the exact token midpoint (vLLM-DBO style),
    # cutting through a request if needed for perfectly balanced 50/50 ubatches.
    # Default on; set "0" to fall back to the request-boundary balanced split.
    "ATOM_TBO_PREFILL_TOKEN_SPLIT": lambda: (
        os.getenv("ATOM_TBO_PREFILL_TOKEN_SPLIT", "1") == "1"
    ),
    # Minimum prefill tokens (per rank) required to TBO-split.
    "ATOM_TBO_PREFILL_MIN_TOKENS": lambda: int(
        os.getenv("ATOM_TBO_PREFILL_MIN_TOKENS", "8192")
    ),
    # --- PCP MoE comm mode ---
    # Fold the PCP (prefill-context-parallel) dim into the MoE tp/ep sharding.
    # Only meaningful when prefill_context_parallel_size > 1;
    # Default "1": FusedMoE routes its 1/W rows, gathers them (hidden states in
    # the experts' format with their top-k weights and ids) to the full token
    # set, and reduce-scatters the routed experts' output back to 1/W. Costs
    # one routed-rows all-gather and one reduce-scatter per layer.
    # "0": MoE runs on each rank's 1/W token shard with no extra comm.
    "ATOM_PCP_MOE_MERGE": lambda: os.getenv("ATOM_PCP_MOE_MERGE", "1") == "1",
    # Pure-TP TBO all_reduce overlap mode (see module_dispatch_ops.tbo_all_reduce):
    #   "overlap" (default): move the AR onto the comm stream so it overlaps the
    #             partner ubatch's compute. Per-ubatch pynccl comms keep the
    #             cross-rank enqueue order consistent (hang-free).
    #   "inline": run the AR on the current stream, no overlap. Plan-A baseline.
    "ATOM_TBO_TP_AR_MODE": lambda: os.getenv("ATOM_TBO_TP_AR_MODE", "overlap"),
    # --- NUMA binding ---
    # Master switch: pin each GPU worker to its GPU-local NUMA node's CPU cores
    # and preferred memory. Default off so baseline/pinned A/B stays clean.
    "ATOM_NUMA_BIND": lambda: os.getenv("ATOM_NUMA_BIND", "0") == "1",
    # Auto-detect the GPU->NUMA-node mapping (amdsmi first, sysfs fallback).
    # Default on, so `ATOM_NUMA_BIND=1` alone is zero-config.
    "ATOM_AUTO_NUMA_BIND": lambda: os.getenv("ATOM_AUTO_NUMA_BIND", "1") == "1",
    # Explicit per-global-rank node ids (comma separated), overriding auto, e.g.
    # ATOM_NUMA_NODE="0,0,0,0,1,1,1,1". A single value applies to all ranks.
    "ATOM_NUMA_NODE": lambda: os.getenv("ATOM_NUMA_NODE", ""),
    # Raise instead of warn when binding fails.
    "ATOM_CRASH_ON_NUMA_BIND_FAILURE": lambda: (
        os.getenv("ATOM_CRASH_ON_NUMA_BIND_FAILURE", "0") == "1"
    ),
    # PP-boundary hidden_states/residual are TP-replicated; when on, each rank
    # sends only its 1/tp_size slice and the receiver all-gathers, cutting PP
    # link traffic by tp_size. Default on; set "0" for full-tensor sends.
    "ATOM_PP_SEND_ALLGATHER": lambda: os.getenv("ATOM_PP_SEND_ALLGATHER", "1") == "1",
    # Engram: read the n-gram tables with a device kernel over UVA instead of
    # gathering them on the host. Each rank's shard stays in host memory,
    # page-locked (see ATOM_ENGRAM_UVA_COPY for how), not copied to HBM; the
    # GPU pulls only the rows a step names and dequantizes them there. On by default: the host gather gives the same rows
    # but costs ~50 ms of CPU per decode step with the GPU idle behind it. Set
    # to 0 to fall back. Anything that would make it unsafe -- no CUDA, more TP
    # ranks than hash heads, a registration that will not fit -- falls back on
    # its own, so the switch is for taking the host path deliberately.
    "ATOM_ENGRAM_UVA": lambda: os.getenv("ATOM_ENGRAM_UVA", "1") == "1",
    # How the UVA path page-locks a shard (`engram.host_memory`): 1 copies it
    # into page-locked memory of exactly its size (hipHostMalloc on base pages,
    # so a fragmented page cache costs no compaction), one copy_ below 512 MiB, else one thread per 128 MiB (at least 8) up to
    # 16 and the CPUs this process may use, dropping the copied checkpoint
    # pages from the process as it goes; 0 registers the checkpoint mapping in
    # place (one thread, under the HIP runtime lock). Either way the shard is
    # resident once. Copying needs the HIP runtime; elsewhere it registers in
    # place regardless. `tools/engram/bench_uva_shard.py` measures both.
    "ATOM_ENGRAM_UVA_COPY": lambda: os.getenv("ATOM_ENGRAM_UVA_COPY", "1") == "1",
    # Where the compressed-vocab table is cached between runs. The table is
    # reproducible from the tokenizer, so this only trades startup time for
    # disk; point it at shared storage to let several servers build it once.
    "ATOM_ENGRAM_CACHE_DIR": lambda: os.getenv(
        "ATOM_ENGRAM_CACHE_DIR", str(Path.home() / ".cache" / "atom" / "engram")
    ),
    # Overlap hash/UVA lookup and TP reassembly with early layers, using private
    # IPC state where supported. Requires UVA; set 0 to disable.
    "ATOM_ENGRAM_OVERLAP": lambda: os.getenv("ATOM_ENGRAM_OVERLAP", "1") == "1",
    # Fuse FP32 post-wkv gating and residual addition; 0 selects the torch reference.
    "ATOM_ENGRAM_FUSED_GATE": lambda: os.getenv("ATOM_ENGRAM_FUSED_GATE", "1") == "1",
    # --- KV offload (LMCache) ---
    # Unset or empty always means the default, so a knob can be cleared inline.
    # A set but unusable value warns and falls back for the token thresholds
    # and lookup step counts, which only tune reuse; it is rejected at startup
    # for widths, sizes and timeouts, which shape memory and concurrency.
    # Save / load executor widths of the offload worker. DSV4 ignores
    # OFFLOAD_LOAD_WORKERS: its SLOT load path needs a serial load executor.
    "OFFLOAD_COPY_WORKERS": lambda: _int_env("OFFLOAD_COPY_WORKERS", 1),
    "OFFLOAD_LOAD_WORKERS": lambda: _int_env("OFFLOAD_LOAD_WORKERS", 1),
    # Running-plus-queued save bound. None means unset: the connector then
    # derives max(2, 2 * OFFLOAD_COPY_WORKERS) and the scheduler's state tier
    # uses 2. A kv_connector_extra_config "max_pending_saves" takes precedence.
    "OFFLOAD_MAX_PENDING_SAVES": lambda: _optional_int_env("OFFLOAD_MAX_PENDING_SAVES"),
    # Minimum external-tier hit worth loading, in tokens. And the shortest
    # prefix native lmcache_mp stores: an absolute boundary, for normal and
    # late saves alike (other connectors ignore it).
    "OFFLOAD_MIN_LOAD_TOKENS": lambda: max(
        0, _int_env_or_default("OFFLOAD_MIN_LOAD_TOKENS", 8192)
    ),
    "OFFLOAD_MIN_SAVE_TOKENS": lambda: max(
        0, _int_env_or_default("OFFLOAD_MIN_SAVE_TOKENS", 8192)
    ),
    # Scheduler steps a memoised tier-lookup answer is replayed, and steps a
    # failed lookup suppresses the next attempt.
    "OFFLOAD_LOOKUP_MEMO_STEPS": lambda: _nonnegative_int_env(
        "OFFLOAD_LOOKUP_MEMO_STEPS", 32
    ),
    "OFFLOAD_LOOKUP_RETRY_STEPS": lambda: _nonnegative_int_env(
        "OFFLOAD_LOOKUP_RETRY_STEPS", 32
    ),
    # Per-transfer offload profiling logs.
    "OFFLOAD_PROFILE": lambda: _flag_env("OFFLOAD_PROFILE"),
    # lmcache_mp sends tier lookups for the head of the waiting queue ahead of
    # admission; this is how many waiting requests per scheduling pass.
    "OFFLOAD_ASYNC_LOOKUP_DEPTH": lambda: _nonnegative_int_env(
        "OFFLOAD_ASYNC_LOOKUP_DEPTH", 16
    ),
    # How long admission may pass over a request whose async lookup has not
    # answered before it waits for the answer instead.
    "OFFLOAD_LOOKUP_DEFER_S": lambda: _finite_float_env(
        "OFFLOAD_LOOKUP_DEFER_S", 2.0, allow_zero=True
    ),
    # Admit a prefill without waiting for its external-tier lookup when the HBM
    # prefix leaves fewer than OFFLOAD_MIN_LOAD_TOKENS uncached, so no tier hit
    # could be loaded. The lookup is still sent to refresh the tier's LRU.
    # On by default; set to 0 to always wait for the lookup.
    "OFFLOAD_SKIP_LOOKUP_ON_HBM_HIT": lambda: _flag_env(
        "OFFLOAD_SKIP_LOOKUP_ON_HBM_HIT", "1"
    ),
    # Experimental: run the staging pack and copy legs on one stream.
    "OFFLOAD_SINGLE_STREAM": lambda: _flag_env("OFFLOAD_SINGLE_STREAM"),
    # GPU staging buffer size in LMCache chunks, and an upper bound in bytes.
    # Unset derives the size from the KV geometry.
    "OFFLOAD_GPU_STAGING_CHUNKS": lambda: _optional_int_env(
        "OFFLOAD_GPU_STAGING_CHUNKS", min_value=1
    ),
    "OFFLOAD_GPU_STAGING_MAX_BYTES": lambda: _optional_int_env(
        "OFFLOAD_GPU_STAGING_MAX_BYTES", min_value=1
    ),
    # Free the GPU staging buffer after each transfer instead of keeping it.
    "OFFLOAD_RELEASE_GPU_STAGING_AFTER_TRANSFER": lambda: _flag_env(
        "OFFLOAD_RELEASE_GPU_STAGING_AFTER_TRANSFER"
    ),
    # DSV4 SLOT sidecar staging rows; None means unset (1). A
    # kv_connector_extra_config "slot_sidecar_staging_slots" takes precedence.
    "OFFLOAD_SLOT_STAGING_SLOTS": lambda: _optional_int_env(
        "OFFLOAD_SLOT_STAGING_SLOTS"
    ),
    # DSV4 committed SLOT sidecar index capacity; None means unset (65536). A
    # kv_connector_extra_config "committed_sidecar_index_capacity" takes
    # precedence.
    "OFFLOAD_COMMITTED_SIDECAR_CAPACITY": lambda: _optional_int_env(
        "OFFLOAD_COMMITTED_SIDECAR_CAPACITY"
    ),
    # DSV4 wait for a saved SLOT sidecar to become visible, and its poll period.
    "OFFLOAD_PUBLICATION_TIMEOUT_S": lambda: _finite_float_env(
        "OFFLOAD_PUBLICATION_TIMEOUT_S", 5.0, allow_zero=True
    ),
    "OFFLOAD_PUBLICATION_POLL_INTERVAL_S": lambda: _finite_float_env(
        "OFFLOAD_PUBLICATION_POLL_INTERVAL_S", 0.01, allow_zero=False
    ),
    # LMCache MP transfer mode: auto or lmcache_driven (engine_driven is
    # rejected as not implemented). A kv_connector_extra_config
    # "lmcache.mp.mp_transfer_mode" takes precedence.
    "LMCACHE_MP_TRANSFER_MODE": lambda: os.getenv("LMCACHE_MP_TRANSFER_MODE", "auto"),
}


def is_set(name: str) -> bool:
    """Return True if the env var *name* is explicitly set (even if empty)."""
    val = os.getenv(name)
    return val is not None and val != ""


def __getattr__(name: str):
    # lazy evaluation of environment variables
    if name in environment_variables:
        return environment_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ---------------------------------------------------------------------------
# Third-party / dependency env vars (documented only, NOT managed here)
# ---------------------------------------------------------------------------
# MASTER_ADDR, MASTER_PORT        — PyTorch distributed; set in model_runner.py
# AITER_LOG_LEVEL                 — AITER library log verbosity
# AITER_QUICK_REDUCE_QUANTIZATION — AITER; set conditionally in model_runner.py
# TORCHINDUCTOR_CACHE_DIR         — PyTorch Inductor; set in compiler_inferface.py
# TRITON_CACHE_DIR                — Triton compiler; set in compiler_inferface.py
# HF_TOKEN                        — HuggingFace Hub auth token
# HF_HUB_ENABLE_HF_TRANSFER      — HuggingFace fast transfers
# NCCL_DEBUG, NCCL_TIMEOUT        — NCCL diagnostics
# FLA_COMPILER_MODE, FLA_CI_ENV,
#   FLA_GDN_FIX_BT, FLA_USE_CUDA_GRAPH,
#   FLA_TRIL_PRECISION             — FLA ops library
# VLLM_PP_LAYER_PARTITION         — vLLM legacy (still active in models/utils.py)
# VLLM_USE_MODELSCOPE             — vLLM legacy (benchmarks)
# LMCACHE_EC_PIN_TIMEOUT_SEC      — LMCache library's own source-pin timeout;
#                                   read in kv_transfer/offload/_offload_common.py
#                                   (offload_save_abandon_timeout_s) to derive the
#                                   engine's save-abandon window from it, so the
#                                   two stay ordered. The scheduler never reads the
#                                   env itself -- it asks the connector, via
#                                   save_abandon_timeout_s. ATOM does not own the
#                                   knob, hence no default of its own here.
