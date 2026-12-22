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


def _positive_int_env(name: str, default: int) -> int:
    value = _int_env_or_default(name, default)
    if value < 1:
        logger.warning(
            "Invalid %s=%r: expected a positive integer; using default %d",
            name,
            value,
            default,
        )
        return default
    return value


def _rs_profile_regime_env() -> str | None:
    """Which rapidserve decode steps to profile, or None for "do not".

    ``any`` is the one to reach for: it captures a single window of
    CONSECUTIVE decode steps whatever each one overlapped, and the per-step
    ``ov=`` label says which was which. One window means one server state, one
    request mix and one KV pressure across both regimes, which is what makes
    the two sides comparable at all -- two separate runs are two different
    workloads that happen to share a command line. It also cannot miss: a
    regime that never occurs during a ``solo``/``overlap`` run yields an empty
    trace, which is indistinguishable from a broken gate.

    ``solo`` / ``overlap`` remain for when a long uninterrupted stretch of one
    regime is specifically what is wanted.

    Unset / empty is the normal path and disables the gate outright. A typo
    silently profiling nothing would look exactly like a run where the regime
    never occurred, so it warns rather than guessing.
    """
    raw = (os.getenv("ATOM_RS_PROFILE_REGIME") or "").strip().lower()
    if not raw:
        return None
    if raw not in ("any", "solo", "overlap"):
        logger.warning(
            "Invalid ATOM_RS_PROFILE_REGIME=%r: expected 'any', 'solo' or "
            "'overlap'; the rapidserve profiler gate stays off",
            raw,
        )
        return None
    return raw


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


def _unit_fraction_list_env(name: str, default: str) -> list[float]:
    """Comma-separated fractions, each strictly inside (0, 1).

    The bounds are not fussiness. `_cu_mask_for_fraction` clamps the split to
    `[1, total - 1]` CUs, so 0.0 and 1.0 do not mean "no mask" and "all of it"
    -- they silently become "one CU" and "all but one", which is a pathological
    partition that looks like a working one. Rejecting them at parse time turns
    a typo into a startup error instead of a mystery slowdown.
    """
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        raw = default
    out: list[float] = []
    for piece in raw.split(","):
        piece = piece.strip()
        if not piece:
            continue
        try:
            value = float(piece)
        except ValueError as exc:
            raise ValueError(
                f"{name} must be comma-separated numbers, got {piece!r}"
            ) from exc
        if not math.isfinite(value) or not 0.0 < value < 1.0:
            raise ValueError(
                f"{name} entries must be strictly between 0 and 1, got {value}"
            )
        out.append(value)
    if not out:
        raise ValueError(f"{name} must name at least one fraction")
    # Sorted and deduplicated so the pool's key order is stable across ranks
    # and a repeated value does not build the same masked stream twice.
    return sorted(set(out))


environment_variables: dict[str, Callable[[], Any]] = {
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
    # Mooncake P/D: how long a write Mooncake gave up on may still land. A
    # decode holds a failed receive's KV pages this long before reporting the
    # failure; a prefill keeps a landing slot whose write failed out of use
    # this long. 0 = release at once.
    "ATOM_PD_FAILED_WRITE_HOLD_S": lambda: float(
        os.getenv("ATOM_PD_FAILED_WRITE_HOLD_S", "60")
    ),
    # Protect reused KV prefixes from one-off prefill scans. Opt-in.
    "ATOM_PREFIX_CACHE_POLICY": lambda: os.getenv("ATOM_PREFIX_CACHE_POLICY", "lru"),
    "ATOM_PREFIX_CACHE_PROTECTED_RATIO": lambda: float(
        os.getenv("ATOM_PREFIX_CACHE_PROTECTED_RATIO", "0.5")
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
    # Which aiter all-to-all backend the expert-parallel MoE uses. Empty ->
    # leave aiter's own default, which is hardcoded to "mori"
    # (base_device_communicator.py:126; the config-driven selection there is
    # commented out, so this is the only way to pick another one).
    #
    # Only "mori" and "flydsl" are implemented in this aiter build — its
    # selector also names naive / allgather_reducescatter / pplx / deepep_* /
    # flashinfer, but all2all.py defines no such classes and they raise
    # ImportError.
    #
    # In practice only "mori" works end to end today. "flydsl" selects and
    # builds its handle (the kwargs are filtered to its signature) but then
    # fails in the forward:
    #
    #   TypeError: FlyDSLDispatchCombineIntraNodeOp.dispatch() takes from 5 to
    #   6 positional arguments but 7 were given
    #
    # because MoriPrepareAndFinalize is written against MoRI's op contract:
    #   mori.dispatch(input, weights, scales, indices, block_num,
    #                 rdma_block_num, warp_per_block, ...) -> 4 values
    #   flydsl.dispatch(input, weights, scales, indices, packed_recv_x)
    #   flydsl.combine(input, weights, indices, packed_recv_x, cur_tok)
    # Different arity, no tuning params, a caller-supplied receive buffer, and
    # a different combine. Using it needs a FlyDSLPrepareAndFinalize, not a
    # flag. Left selectable because that adapter is the only missing piece.
    "ATOM_ALL2ALL_BACKEND": lambda: os.getenv("ATOM_ALL2ALL_BACKEND", ""),
    # Force the expert-parallel MoE off MoRI's all-to-all and onto the DP
    # all_gather / reduce path (moe.py "mode 3"). Correct but slower: every
    # rank sees every token instead of only the tokens routed to its experts.
    #
    # Same purpose as ATOM_DISABLE_MORI_EP below: a bypass for controlled A/B
    # tests and for deployments where the MoRI shared-memory transport is
    # unavailable or undesirable.
    #
    # NOTE (merge): main grew ATOM_DISABLE_MORI_EP for the same effect, plus a
    # `--moe-all2all-backend none` CLI arg. Both land in
    # FusedMoEParallelConfig.selected_all2all_backend; this one is kept as a
    # second spelling so existing rapidserve launch commands keep working.
    # Collapsing the two into ATOM_DISABLE_MORI_EP is a reasonable follow-up.
    "ATOM_DISABLE_MORI_ALL2ALL": lambda: (
        os.getenv("ATOM_DISABLE_MORI_ALL2ALL", "0") == "1"
    ),
    # Place a new agent session on the lightest DP rank, then keep every later
    # request on that immutable cache owner. Existing sessions never spill;
    # child correlation ids are independently load-placed rather than
    # inheriting their parent's owner.
    "ATOM_DP_SESSION_AFFINITY": lambda: os.getenv(
        "ATOM_DP_SESSION_AFFINITY", "0"
    ).lower()
    in {"1", "true", "yes", "on"},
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
    # Broadcast EAGLE3 verification predictions and acceptance decisions from
    # TP rank 0 so every tensor-parallel rank advances with identical results.
    # SGLang lacks this broadcast path; the ATOM plugin adds it to match native
    # ATOM's tensor-parallel verification semantics.
    # Disabled by default because native SGLang normally keeps ranks in sync.
    "ATOM_SGLANG_EAGLE3_TP_VERIFY_BROADCAST": lambda: (
        os.getenv("ATOM_SGLANG_EAGLE3_TP_VERIFY_BROADCAST", "0") == "1"
    ),
    # --- Compilation & Execution ---
    "ATOM_USE_TRITON_GEMM": lambda: os.getenv("ATOM_USE_TRITON_GEMM", "0") == "1",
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
    "ATOM_DISABLE_MORI_EP": lambda: os.getenv("ATOM_DISABLE_MORI_EP", "0").lower()
    in {"1", "true", "yes", "on"},
    # Use mori dispatch_combine_v2 (FlyDSL/cco, gfx1250 wave32) instead of the
    # production mori v1 (mori.ops.EpDispatchCombineOp) for the EP+DP MoE
    # all2all. v1 is authored for gfx942/950 and does not run on gfx1250; v2 is
    # the gfx1250-capable path. Only takes effect when the mori all2all path is
    # active (dp_size>1 + expert-parallel + mori installed).
    "ATOM_MORI_V2": lambda: os.getenv("ATOM_MORI_V2", "0") == "1",
    # Single-node low-latency EP: use MoRI's IntraNodeLL kernel instead of the
    # AsyncLL one aiter picks. Only read when low latency is actually requested
    # (`--all2all-backend low-latency`) and the EP group is intra-node;
    # otherwise inert.
    #
    # aiter maps low_latency to AsyncLL on a single node ("AsyncLL has no RDMA
    # path", device_communicators/all2all.py) and never selects IntraNodeLL at
    # all. Two things differ, and both favour IntraNodeLL on one node:
    #
    # - HEAP. AsyncLL reserves a fixed slot per (peer, token), so its symmetric
    #   heap is world * max_num_inp_token_per_rank * hidden * dtype whatever the
    #   routing does. At EP8 / 16384 tokens / 7168 hidden / bf16 that is ~1.9GB
    #   per buffer set before MoRI's ~6x headroom, and paired rapidserve
    #   allocates it TWICE per GPU -- one heap per process. IntraNodeLL packs
    #   dynamically (atomicAdd on dispTokOffset, bounded by MaxNumTokensToRecv)
    #   and so costs what the default IntraNode kernel already costs.
    # - BARRIER. IntraNodeLL drops CrossDeviceBarrierIntraNodeKernel for
    #   per-peer mailbox signalling, so a rank waits on the peers it needs
    #   rather than on the slowest of all of them. That is the only reason to
    #   want an LL kernel intra-node.
    #
    # Launch geometry still comes from aiter's LL defaults and its own
    # MORI_EP_WARP_PER_BLOCK / MORI_EP_BLOCK_NUM overrides; IntraNodeLL spends
    # 2 warps per block on non-copy work (numCopyWarps = warpNum - 2), so keep
    # warps per block >= 3.
    "ATOM_MORI_INTRANODE_LL": lambda: _flag_env("ATOM_MORI_INTRANODE_LL"),
    # Workgroups MoRI launches for the EP dispatch/combine kernels. Unset
    # leaves aiter's choice (80 single-node IntraNode, 96 low-latency, 32
    # inter-node). Launch geometry only -- no buffer is sized from it.
    #
    # aiter exposes MORI_EP_BLOCK_NUM but reads it ONLY in its low_latency
    # branch; the single-node IntraNode path hardcodes 80. This applies on
    # every path, which is what makes the knob sweepable on the default
    # (non-LL) config.
    #
    # Lower is worth trying under rapidserve. Both kernels gate on
    # `ShmemUint32WaitUntilEquals(gridBarrier, gridDim.x)` -- a grid-wide
    # barrier, so EVERY workgroup of the launch must be co-resident before any
    # of them leaves it, and the already-resident ones bare-spin (no backoff)
    # meanwhile. With a second process on the device the barrier therefore
    # costs time-to-full-residency, gated by when the last workgroup gets a CU
    # slot. Fewer workgroups is a weaker residency condition, traded against
    # less per-kernel parallelism.
    "ATOM_MORI_EP_BLOCK_NUM": lambda: _optional_int_env(
        "ATOM_MORI_EP_BLOCK_NUM", min_value=1
    ),
    # gemm2-fused EP combine: the a8w4 grouped gemm2 epilogue P2P-writes its
    # weighted per-(token,k) results straight into the peers' combine staging, so
    # combine only barriers + sums. Requires the a8w4 (fp8 act + mxfp4 weight)
    # path; ignored unless ATOM_MORI_V2 is on.
    # This also selects the transport: 1 binds aiter's MegaMoEGfx1250, which owns
    # the fused dispatch/combine pair (its dispatch kernel is picked by aiter's
    # own MEGA_DISPATCH=flydsl|mori), 0 binds mori's v2 op-layer running plain
    # gather, i.e. the untouched upstream baseline.
    "ATOM_MORI_V2_FUSED": lambda: os.getenv("ATOM_MORI_V2_FUSED", "0") == "1",
    # MegaMoE combine (return-trip) wire: bf16 | fp8 | fp4. Prefill-only; decode
    # always combines in bf16. Ignored unless ATOM_MORI_V2_FUSED is on.
    "ATOM_MEGA_COMBINE_WIRE": lambda: os.getenv("ATOM_MEGA_COMBINE_WIRE", "bf16"),
    # Reuse a small MegaMoEV2 instance for native DP-unified small decode/
    # verify/draft forwards on the supported EP8, 48-experts-per-rank layout. Set to 0
    # to keep the configured max_num_batched_tokens capacity for every graph.
    "ATOM_MEGA_DECODE_FAST_PATH": lambda: (
        os.getenv("ATOM_MEGA_DECODE_FAST_PATH", "1") == "1"
    ),
    # Rows per rank of that small instance: 128, 256, 512 or 1024 (see docs).
    "ATOM_MEGA_DECODE_MTPR": lambda: _int_env("ATOM_MEGA_DECODE_MTPR", 128),
    # Let an idle ModelRunner worker stop spinning on its RPC ring.
    #
    # aiter's vendored shm_broadcast froze vLLM's `VLLM_SLEEP_WHEN_IDLE` to a
    # module constant `False` (its env lookup is commented out), so every
    # worker gets the bare-`sched_yield` `SpinTimer` and pins a thread at ~100%
    # whether or not it has work. Under paired rapidserve that is 16 workers
    # instead of 8, and the idle half -- the prefill side between bursts --
    # burns cores that decode needs for input prep, H2D staging and its RPC
    # round trip, which is CPU work the GPU waits on.
    #
    # On: `SpinSleepTimer` keeps yielding for `busy_loop_s` after the last
    # message and only then sleeps `wait_sleep_s`, so an active worker is
    # untouched and a request arriving mid-idle waits at most that sleep.
    # Off by default: it trades a bounded wake-up latency for the cores.
    "ATOM_WORKER_SLEEP_WHEN_IDLE": lambda: os.getenv(
        "ATOM_WORKER_SLEEP_WHEN_IDLE", "0"
    )
    == "1",
    # Seconds of inactivity before an idle worker backs off, and how long it
    # sleeps per poll once it has. The sleep bounds how late a message can be
    # noticed, so shortening it recovers most of the CPU at a smaller tail.
    "ATOM_WORKER_IDLE_BUSY_LOOP_S": lambda: _finite_float_env(
        "ATOM_WORKER_IDLE_BUSY_LOOP_S", 3.0, allow_zero=True
    ),
    "ATOM_WORKER_IDLE_SLEEP_S": lambda: _finite_float_env(
        "ATOM_WORKER_IDLE_SLEEP_S", 0.005, allow_zero=False
    ),
    # Report whether the DSpark draft's padded rows are masked before they can
    # write the rolling window. Off by default: one log per shape, but it reads
    # device state. See `_check_dspark_window_pads`.
    "ATOM_DSPARK_PAD_CHECK": lambda: os.getenv("ATOM_DSPARK_PAD_CHECK", "0") == "1",
    # Log every drafted token, per request, per step: anchor, the drafts this
    # step proposed, and how many of the PREVIOUS step's drafts the target
    # rejected. Off by default -- each line forces a device sync on the step's
    # critical path. N caps the requests printed per step; 0 = all of them.
    "ATOM_LOG_DRAFT_TOKENS": lambda: os.getenv("ATOM_LOG_DRAFT_TOKENS", "0") == "1",
    "ATOM_LOG_DRAFT_TOKENS_N": lambda: _int_env("ATOM_LOG_DRAFT_TOKENS_N", 0),
    # Log the tokens each step EMITTED, per request, regardless of whether a
    # drafter exists.
    #
    # `ATOM_LOG_DRAFT_TOKENS` cannot do this: both of its log lines live inside
    # `run_draft_pass`, and every path there is gated on
    # `hasattr(self, "drafter")`. So a run with speculation off produces no
    # per-step token trail at all -- which is exactly the run you want as the
    # comparison baseline. This one sits on the sampling path instead, so it
    # reports for baseline with spec, baseline without, prefill and decode
    # alike.
    #
    # Cheaper than the draft logs: it prints `token_id_dict`, which postprocess
    # has already brought to the host, so it adds no device sync.
    "ATOM_LOG_EMITTED_TOKENS": lambda: os.getenv("ATOM_LOG_EMITTED_TOKENS", "0")
    == "1",
    # Log every scheduled batch: which sequences are in it and how many tokens
    # each was given, with the DP rank and which half produced it.
    #
    # The three schedulers build batches in three different methods
    # (`Scheduler`, `PrefillExecutor`, `DecodeScheduler`), so without one tag
    # across all of them a baseline batch and a rapidserve batch cannot be
    # compared -- which is how "rapidserve chunks and baseline does not"
    # survived as long as it did, when both call the same `checkpoint_cut`.
    #
    # Off by default: one line per scheduler step is a lot at decode rates.
    "ATOM_LOG_SCHED_BATCHES": lambda: os.getenv("ATOM_LOG_SCHED_BATCHES", "0")
    == "1",
    # Report the drafter's own parameters after load (zero/non-finite ones mean
    # a silent loading failure: the draft then drafts from zeros and every
    # token is rejected, with no error anywhere). Off by default -- it reduces
    # tensors on a device that has just finished loading.
    "ATOM_DRAFTER_WEIGHT_CHECK": lambda: os.getenv("ATOM_DRAFTER_WEIGHT_CHECK", "0")
    == "1",
    # Check that every EP rank picked the SAME MegaMoE capacity, on every
    # forward that could pick. MTPR selects the p2p wire format, so a rank that
    # chooses differently from its peers does not fail -- it waits inside
    # `megamoe_stage1` for a message in a layout nobody will send, which
    # surfaces as a hang with no rank to blame. This turns that into an
    # immediate error naming the ranks and what each chose. Off by default: it
    # is a (cheap, gloo) collective on the forward path.
    "ATOM_MEGA_VERIFY_MTPR": lambda: os.getenv("ATOM_MEGA_VERIFY_MTPR", "0") == "1",
    # Route DP pad rows (past this rank's scheduled tokens) to expert -1 on the
    # MegaMoE backend, which skips them, so padding costs no transport or GEMM.
    # Set to 0 to retain the unmasked path.
    "ATOM_MEGA_MASK_PAD_ROWS": lambda: os.getenv("ATOM_MEGA_MASK_PAD_ROWS", "1") == "1",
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
    "ATOM_DCP_SPARSE_PREFILL_NONPS": lambda: os.getenv(
        "ATOM_DCP_SPARSE_PREFILL_NONPS", "1"
    )
    == "1",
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
    # Fused per-layer decode of up to 16 tokens (MiniMax-M3 so far:
    # atom/models/minimax_m3/mono), on by default. Only a configuration the mono
    # path supports is ever routed to it; every other batch keeps the original
    # model. 0 disables it.
    "ATOM_MONO_ENABLE": lambda: os.getenv("ATOM_MONO_ENABLE", "1") == "1",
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
    "ATOM_ENABLE_METRICS_DEVICE_TIMER": lambda: os.getenv(
        "ATOM_ENABLE_METRICS_DEVICE_TIMER", "0"
    )
    == "1",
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
    "ATOM_DETOKENIZER_DELTA_REUSE": lambda: os.getenv(
        "ATOM_DETOKENIZER_DELTA_REUSE", "auto"
    )
    .strip()
    .lower(),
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
    # Force Triton attention fallbacks where available. Set to 1 to bypass
    # optional ASM/OPUS fast paths during debugging.
    "ATOM_FORCE_ATTN_TRITON": lambda: (os.getenv("ATOM_FORCE_ATTN_TRITON", "0") == "1"),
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
    "ATOM_PA_FLYDSL": lambda: (os.getenv("ATOM_PA_FLYDSL", "0") == "1"),
    # Use gluon pa decode for some models
    "ATOM_USE_GLUON_PA_DECODE": lambda: (
        os.getenv("ATOM_USE_GLUON_PA_DECODE", "0") == "1"
    ),
    # --- Plugin Mode ---
    "ATOM_DISABLE_VLLM_PLUGIN": lambda: (
        os.getenv("ATOM_DISABLE_VLLM_PLUGIN", "0").lower() == "1"
    ),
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
    # Pure-DP draft greedy argmax: shard the draft lm_head vocab across the DP
    # group so each rank reads [H, V/dp] instead of the full [H, V], exchanging
    # only the packed [N, 2]. Active only for a unified (rectangular) pure-DP
    # draft step; everything else falls back to the replicated local argmax.
    "ATOM_DP_DRAFT_ARGMAX": lambda: os.getenv("ATOM_DP_DRAFT_ARGMAX", "1").lower()
    in ("1", "true"),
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
    # --- MoE (DeepSeek-style shared experts) ---
    # Dual-stream MoE only when num_tokens <= threshold; 0 disables dual-stream registration.
    "ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD": lambda: int(
        os.getenv("ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD", "1024")
    ),
    # Fuse into a per-rank replica without EPLB. EPLB always fuses it as routed.
    "ATOM_FUSE_SHARED_EXPERT": lambda: (
        os.getenv("ATOM_FUSE_SHARED_EXPERT", "1").lower() == "1"
    ),
    # Opt-in: MoE shared||routed fork inside a PIECEWISE-captured piece. Capture
    # holds it and GSM8K is unmoved; off until a throughput win is shown. Shared
    # dispatcher, so this moves V2/V3.2/K3 too. See docs.
    "ATOM_DUAL_STREAM_PIECEWISE": lambda: os.getenv("ATOM_DUAL_STREAM_PIECEWISE", "0")
    == "1",
    # Gate/Up interleave mode for MoE weight preshuffle and kernel gate_mode.
    # "0" (default) = SEPARATED layout; "1" = INTERLEAVE layout.
    "ATOM_MOE_GU_ITLV": lambda: os.getenv("ATOM_MOE_GU_ITLV", "0") == "1",
    # --- MoE all2all (MoRI) wire format ---
    "ATOM_MORI_FP4_DISPATCH": lambda: (os.getenv("ATOM_MORI_FP4_DISPATCH", "0") == "1"),
    # Combine-side codec. "none" (the MoRI default) sends bf16 back;
    # "fp8_blockwise" selects EpCombineIntraNodeKernel_*_fp8bwq_*.
    "ATOM_MORI_COMBINE_QUANT": lambda: os.getenv("ATOM_MORI_COMBINE_QUANT", "none"),
    # --- EPLB ---
    # Stop periodic EPLB rebalancing after this many rebalances have run and
    # keep that expert placement for the rest of the process. Rebalances the
    # balancedness gate skips do not count. 0 (default) = no limit.
    "ATOM_EPLB_MAX_REBALANCES": lambda: _int_env("ATOM_EPLB_MAX_REBALANCES", 0),
    # Directory for per-expert load histogram snapshots, written by EP rank 0
    # once per rebalance interval (empty = off). Diagnostic only: it measures
    # routing skew, it does not change placement. Analyze with
    # tools/analyze_expert_load.py.
    "ATOM_EPLB_LOAD_DUMP_DIR": lambda: os.getenv("ATOM_EPLB_LOAD_DUMP_DIR", ""),
    # --- MTP (relaxed mtp for quantized mtp) ---
    "ATOM_ENABLE_RELAXED_MTP": lambda: (
        os.getenv("ATOM_ENABLE_RELAXED_MTP", "0").lower() == "1"
    ),
    # --- Atomesh ---
    # Build atomesh when installing ATOM from source.
    "ATOM_MESH_BUILD": lambda: os.getenv("ATOM_MESH_BUILD", "0") == "1",
    # Optional Cargo features for the Atomesh package build (e.g. "ext-proc").
    "ATOM_MESH_FEATURES": lambda: os.getenv("ATOM_MESH_FEATURES", "").strip(),
    # Route the OpenAI-compatible server entrypoint through Atomesh.
    "USE_ATOMESH_ENTRYPOINTS": lambda: (
        os.getenv("USE_ATOMESH_ENTRYPOINTS", "0") == "1"
    ),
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
        os.getenv("ATOM_ENABLE_PREFILL_DELAYER", "1") == "1"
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
    # (burst ended, more won't come) and releases.
    "ATOM_PREFILL_DELAYER_STALL_TICKS": lambda: int(
        os.getenv("ATOM_PREFILL_DELAYER_STALL_TICKS", "10")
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
    "ATOM_PREFILL_DECODE_INTERVAL": lambda: int(
        os.getenv("ATOM_PREFILL_DECODE_INTERVAL", "0")
    ),
    # --- RapidServe CU masking (--disagg-constrained only) ---
    # Which CU splits to build masked stream pairs for. The two halves take
    # COMPLEMENTARY masks off one fraction -- prefill gets CUs [0, split) and
    # decode [split, total) -- so a stream pair has to exist for every fraction
    # the scheduler can choose, and the scheduler must never choose one outside
    # this set.
    #
    # Comma-separated, each strictly inside (0, 1): 0.0 and 1.0 clamp to "one
    # CU" and "all but one" rather than meaning "no mask", which is a
    # pathological split that looks like a working one.
    #
    # One pair per value, built once at startup, so a long list costs stream
    # objects rather than per-step work. Default "0.5" matches the single
    # hardcoded split this replaced.
    "ATOM_CU_POOL_FRACTIONS": lambda: _unit_fraction_list_env(
        "ATOM_CU_POOL_FRACTIONS", "0.5"
    ),
    # Decode tokens below which masking is not worth it, so no mask is
    # applied however much prefill is queued.
    #
    # Magnitude matters because the operand is a MAX across the decode group:
    # ONE decoding request on ONE rank is `mtp_k + 1` tokens, and without a
    # floor that was enough to pin all eight prefill ranks to half their CUs.
    # Measured on an agentic warmup -- a continuous trickle of single-request
    # decode held the mask on for the entire run.
    #
    # 64 is the value the original lookup table sketched in a comment and
    # never applied. Set 0 to mask whenever there is any decode at all.
    "ATOM_CU_MASK_MIN_DECODE_TOKENS": lambda: _int_env(
        "ATOM_CU_MASK_MIN_DECODE_TOKENS", 64
    ),
    # --- RapidServe regime-gated profiler window (--enable-rapidserve only) ---
    # A rapidserve decode step runs either SOLO (no rank in the decode group is
    # mid-prefill) or OVERLAPPED with a prefill forward on the same GPUs.
    # Comparing the two is the reason to profile this engine at all, and a
    # whole-benchmark trace mixes them beyond reading -- besides being huge.
    # Setting this captures a short trace covering ONLY the steps that ran in
    # the named regime. Unset (the default) disables the gate outright.
    #
    # Needs --torch-profiler-dir; DecodeEngineCore warns at startup if the gate
    # is armed without one, since start_profiler silently no-ops there.
    "ATOM_RS_PROFILE_REGIME": lambda: _rs_profile_regime_env(),
    # Decode steps to capture once a window opens.
    #
    # The FIRST captured step absorbs the kineto start plus the blocking worker
    # RPC that opens the window, so it is not comparable with the rest -- ask
    # for a couple more than you intend to read and drop the leading one.
    "ATOM_RS_PROFILE_ITERS": lambda: _positive_int_env("ATOM_RS_PROFILE_ITERS", 20),
    # Consecutive matching ticks to let pass before opening a window, so it
    # opens on a settled regime rather than on the tick it happened to flip.
    "ATOM_RS_PROFILE_SKIP": lambda: _nonnegative_int_env("ATOM_RS_PROFILE_SKIP", 5),
    # Windows to capture before the gate disarms for good. Each one is its own
    # trace file, timestamped, so >1 lets you check a regime's steps are
    # actually alike instead of trusting a single sample.
    "ATOM_RS_PROFILE_WINDOWS": lambda: _positive_int_env("ATOM_RS_PROFILE_WINDOWS", 1),
    # --- RapidServe prefill-straggler decode throttle (--enable-rapidserve) ---
    # Decode sequences a rank schedules per step while its OWN in-flight prefill
    # is costlier than its peers'. 0 (the default) disables the policy; 1 is the
    # throttle as designed.
    #
    # Never 0 as an *applied* cap: under the paired topology every decode rank
    # must run one forward per step or the MoE collective inside it wedges, so 1
    # is the floor the lockstep imposes. 0 here means "do not throttle at all",
    # not "schedule nothing".
    #
    # Off by default: the throttle trades TPOT on the throttled rank for decode
    # throughput across the group, and which side of that trade a deployment
    # wants is not something the engine can infer.
    "ATOM_RS_STRAGGLER_DECODE_CAP": lambda: _nonnegative_int_env(
        "ATOM_RS_STRAGGLER_DECODE_CAP", 0
    ),
    # A rank is a straggler when its in-flight prefill cost exceeds
    # `min(costliest, mean x (1 + slack))` over the ranks that hold prefill --
    # the same comparator `Scheduler._balance_prefill_step` uses to shrink a
    # costly rank's prefill chunk, so the two policies agree on the word.
    # Default matches ATOM_DP_PREFILL_BALANCE_SLACK.
    "ATOM_RS_STRAGGLER_SLACK": lambda: _finite_float_env(
        "ATOM_RS_STRAGGLER_SLACK", 0.1, allow_zero=True
    ),
    # Absolute cost margin over target before the throttle fires, in the units
    # of `Scheduler._chunk_cost` (new tokens x (token weight + prior context +
    # new / 2)). Anti-flap backstop only -- the relative slack above already
    # scales with the group -- so it wants to be small enough not to mask a real
    # imbalance. The default is ~278 tokens at zero offset against the default
    # ATOM_DP_PREFILL_BALANCE_TOKEN_WEIGHT, i.e. noise.
    "ATOM_RS_STRAGGLER_MIN_COST": lambda: _nonnegative_int_env(
        "ATOM_RS_STRAGGLER_MIN_COST", 100_000_000
    ),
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
    # Default "1": all-gather hidden 1/W -> full before MoE and slice
    # full -> 1/W after, so MoE sees the complete token set (MoE itself is
    # untouched / PCP-agnostic). Costs one extra hidden all-gather per layer.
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
    # gathering them on the host. The tables stay in host memory (page-locked in
    # place, not copied to HBM); the GPU pulls only the rows a step names and
    # dequantizes them there. On by default: the host gather gives the same rows
    # but costs ~50 ms of CPU per decode step with the GPU idle behind it. Set
    # to 0 to fall back. Anything that would make it unsafe -- no CUDA, more TP
    # ranks than hash heads, a registration that will not fit -- falls back on
    # its own, so the switch is for taking the host path deliberately.
    "ATOM_ENGRAM_UVA": lambda: os.getenv("ATOM_ENGRAM_UVA", "1") == "1",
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
