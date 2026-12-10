# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2025 ATOM Project Contributors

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

import functools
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


def _optional_flag_env(name: str) -> bool | None:
    """Unset or empty reads as None (the caller picks the default); a set value
    is read as by `_flag_env`."""
    if os.getenv(name, "").strip() == "":
        return None
    return _flag_env(name)


def _preload_mode() -> str:
    """ATOM_PRELOAD: "off", "server" (1: take the weights from a weight cache
    daemon) or "daemon" (be one)."""
    raw = os.getenv("ATOM_PRELOAD", "").strip().lower()
    if raw == "daemon":
        return "daemon"
    if raw in ("", "0", "false", "no", "off"):  # as _flag_env reads a flag
        return "off"
    if raw in ("1", "true", "yes", "on"):
        return "server"
    raise ValueError(
        "ATOM_PRELOAD must be on (1/true/yes/on), off (0/false/no/off) or "
        f"daemon, not {raw!r}"
    )


@functools.lru_cache(maxsize=1)
def _runs_on_gfx950() -> bool:
    """The GPU this process runs on is MI355X (gfx950); False where it cannot
    tell (no aiter, no GPU)."""
    try:
        from aiter.jit.utils.chip_info import get_gfx_runtime

        return get_gfx_runtime() == "gfx950"
    except Exception:  # noqa: BLE001
        return False


def _graph_side_streams_default() -> str:
    # Off where HIP's pool has more than four hardware queues (HIP's default
    # is four) on MI355X: there the fifth queue is the first on the launch
    # queue's command processor pipe (queue ids four apart), and a graph branch
    # HIP binds to it runs several times slower (`graph_records_single_stream`).
    # Measured on gfx950 only, so other generations keep their side streams.
    raw = os.getenv("GPU_MAX_HW_QUEUES", "").strip()
    return "0" if raw.isdigit() and int(raw) > 4 and _runs_on_gfx950() else "1"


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


def _pp_layer_partition_mode() -> str:
    """``ATOM_PP_LAYER_PARTITION``: unset or empty is "even". A typo raises,
    because silently keeping the even split looks like the mode not helping."""
    from atom.models.pp_partition import EVEN, PARTITION_MODES

    mode = os.getenv("ATOM_PP_LAYER_PARTITION", "").strip().lower() or EVEN
    if mode not in PARTITION_MODES:
        raise ValueError(
            f"ATOM_PP_LAYER_PARTITION must be one of {PARTITION_MODES}, got {mode!r}"
        )
    return mode


def _non_negative_or_none(value: int | None) -> int | None:
    """A negative value clamps to 0; None stays None."""
    return None if value is None else max(0, value)


def _int_env(name: str, default: int, *, min_value: int | None = None) -> int:
    """Unset or empty reads as ``default``; anything else must be an integer
    (of at least ``min_value``)."""
    value = _optional_int_env(name, min_value=min_value)
    return default if value is None else value


def _choice_env(name: str, default: str, choices: tuple[str, ...]) -> str:
    """Unset or empty reads as ``default``; anything else must be one of
    ``choices`` (case-insensitive). A typo raises rather than falling back."""
    value = os.getenv(name, "").strip().lower() or default
    if value not in choices:
        raise ValueError(f"{name} must be one of {choices}, got {value!r}")
    return value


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


def _optional_path_env(name: str) -> str | None:
    """Unset or empty reads as None: ``VAR=`` clears a path inline."""
    return os.getenv(name) or None


def _path_env(name: str, default: str) -> str:
    """Unset or empty reads as ``default``, never as the empty path.

    ``Path("")`` is the working directory, so falling through to it would
    silently write wherever the process happens to run.
    """
    return os.getenv(name) or default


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


def _dp_sync_interval_env() -> int | None:
    """None for a non-integer, so every DP rank can reject it together; 0 and
    negative values mean 1."""
    try:
        return max(1, int(os.getenv("ATOM_DP_SYNC_INTERVAL", "1")))
    except ValueError:
        return None


environment_variables: dict[str, Callable[[], Any]] = {
    # KDA ReplaySSM decode/verify; 0 forces the native implementation.
    "ATOM_USE_AITER_REPLAYSSM_KDA": lambda: _flag_env(
        "ATOM_USE_AITER_REPLAYSSM_KDA", "1"
    ),
    # Use AITER write-back when supported; set to 0 to force ATOM's implementation.
    # Unsupported shapes, state forks and speculative decode retain ATOM's path.
    "ATOM_USE_AITER_KDA_WRITEBACK": lambda: _flag_env(
        "ATOM_USE_AITER_KDA_WRITEBACK", "1"
    ),
    # Optional standalone OpenTelemetry tracing (read once per process).
    "ATOM_ENABLE_OTEL_TRACE": lambda: os.getenv("ATOM_ENABLE_OTEL_TRACE", "0").lower()
    in {"1", "true"},
    "ATOM_TRACE_VERSION": lambda: os.getenv("ATOM_TRACE_VERSION", "unknown"),
    # Opt-in single-HCA engine pool: "auto" or explicit comma-separated HCAs.
    "ATOM_MOONCAKE_MATCHED_RAILS": lambda: os.getenv("ATOM_MOONCAKE_MATCHED_RAILS", ""),
    # Mooncake HCAs this server's engines register on, comma-separated. Unset =
    # each GPU's local HCA (rdmaN, else ionic_N).
    "ATOM_MOONCAKE_IB_DEVICE": lambda: os.getenv("ATOM_MOONCAKE_IB_DEVICE", ""),
    # E/P/D encoder: seconds an image embedding entry stays readable before its
    # pool space may be reused. A full pool with every entry inside its lease
    # refuses the encode.
    "ATOM_EC_LEASE_S": lambda: _positive_float_env("ATOM_EC_LEASE_S", "60"),
    # Prefill (`kv_producer`, plain `mooncake`) only: gather the MLA tokens a
    # DCP decode rank owns into a GPU staging slot and send one RDMA descriptor
    # per run of adjacent destination pages instead of one per token.
    # 0 = per-token path.
    "ATOM_PD_MLA_STAGING": lambda: _flag_env("ATOM_PD_MLA_STAGING", "1"),
    # Decode (`kv_consumer`, DCP > 1) only: give prefill stages partitions of a
    # GPU landing pool, first come, first served (see mooncake/landing.py). A stage
    # writes a rank's MLA rows packed into one slot with one RDMA descriptor,
    # the decode side scatters them into the paged KV and returns the slot.
    # 0 = staged writes only.
    "ATOM_PD_MLA_LANDING": lambda: _flag_env("ATOM_PD_MLA_LANDING", "1"),
    # MiniMax PP/TP1 -> TP landing, independent of incremental chunk transfer.
    "ATOM_PD_MINIMAX_LANDING": lambda: _flag_env("ATOM_PD_MINIMAX_LANDING", "0"),
    # P->D sends of a MiniMax page-staging Mooncake producer from a process of
    # their own per stage (`send_process.py`); 0 keeps them in the stage process.
    "ATOM_PD_SEND_PROCESS": lambda: _flag_env("ATOM_PD_SEND_PROCESS", "0"),
    # Mooncake and MoRIIO P/D: how long a failed transfer may still land. A
    # decode holds a failed receive's KV pages this long before reporting the
    # failure; a Mooncake prefill keeps a landing slot whose write failed out
    # of use this long. 0 = release at once.
    "ATOM_PD_FAILED_WRITE_HOLD_S": lambda: float(
        os.getenv("ATOM_PD_FAILED_WRITE_HOLD_S", "60")
    ),
    # Mooncake P/D consumer: order each receive's write request after the GPU
    # work pending on its destination memory (pages and staging row) with one
    # event on the compute stream per receive, recorded once that memory is
    # assigned and polled by the write-request thread, instead of a
    # whole-device synchronize there. The
    # device synchronize waits for the device to go idle and, while it waits,
    # holds up the runner thread's next launch (a DP-wide decode stall).
    # 0 restores the device synchronize.
    "ATOM_PD_WRITE_EVENT_FENCE": lambda: _flag_env("ATOM_PD_WRITE_EVENT_FENCE", "1"),
    # P/D decode side: serve /v1/pd/late_kv/chat/completions, the decode leg of
    # atomesh's concurrent dispatch (--atom-pd-concurrent). The router
    # streams the chat request first and P's kv_transfer_params as a second
    # line, so D parses the body while P works. 0 = route answers 404 and the
    # router falls back to its serial relay.
    "ATOM_PD_LATE_KV": lambda: _flag_env("ATOM_PD_LATE_KV", "0"),
    # Mooncake P/D, prefill (`kv_producer`): offer early handoff in
    # /kv_transfer_info (`early_handoff`). The router asks for it per request
    # (`kv_transfer_params.early_handoff`) only when the chosen D declares it
    # can receive chunked transfer (`chunked_receive`), so no D gets chunked
    # metadata it cannot serve and no model needs a per-deployment opt-out.
    # P then answers with chunked-transfer metadata (line 1 of an NDJSON body)
    # when its scheduler first schedules the request's prefill, not while the
    # request queues on P, and ends the body when the prefill ends (line 2),
    # so the router keeps P's load guard for the whole prefill. Default 1; 0 =
    # never offer (legacy relay for every pair).
    "ATOM_PD_EARLY_HANDOFF": lambda: _flag_env("ATOM_PD_EARLY_HANDOFF", "1"),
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
    # MoRIIO P/D write mode, prefill side: serve and report pushes on a
    # dedicated thread as soon as they are asked for and land, instead of from
    # the engine step's get_finished, which adds up to a few steps. Off by
    # default: under concurrency the push can start before the prefill's
    # EAGLE3 draft KV is final, so ATOM_MORIIO_VERIFY finds a few receives
    # whose draft.k/v regions differ (the target's always match).
    "ATOM_MORIIO_WRITE_THREAD": lambda: _flag_env("ATOM_MORIIO_WRITE_THREAD", "0"),
    # MoRIIO P/D: log the layers a receive left unchanged (debugging). With
    # moriio_backend fabric: compare a digest of every PAGE region's blocks
    # between the producer's source and the consumer's destination.
    "ATOM_MORIIO_VERIFY": lambda: _flag_env("ATOM_MORIIO_VERIFY", "0"),
    # MoRIIO P/D write mode, prefill side (debugging): log every forward that
    # runs a request after its final prefill forward recorded the KV-ready
    # event, with the blocks it writes and how far that request's push is.
    "ATOM_MORIIO_DIAG_POST_READY": lambda: _flag_env(
        "ATOM_MORIIO_DIAG_POST_READY", "0"
    ),
    # Speculative decoding (debugging): flag every draft KV write whose slot
    # lies outside the blocks of the forward's own requests. Checked on the
    # GPU and read back asynchronously, so it adds no synchronization.
    "ATOM_DRAFT_SLOT_CHECK": lambda: _flag_env("ATOM_DRAFT_SLOT_CHECK", "0"),
    # P/D producer: 0 surfaces each prefill's sampled token from its own
    # forward, as for a producer with recurrent state, instead of deferring it
    # to one more decode step of that request.
    "ATOM_PD_PRODUCER_DEFER_OUTPUT": lambda: _flag_env(
        "ATOM_PD_PRODUCER_DEFER_OUTPUT", "1"
    ),
    # MoRIIO P/D with moriio_backend fabric: one INFO line per request transfer
    # with its size and timings.
    "ATOM_MORIIO_TRANSFER_STATS": lambda: _flag_env("ATOM_MORIIO_TRANSFER_STATS"),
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
    "ATOM_STORE_SAVE_BATCH_CHUNKS": lambda: _int_env("ATOM_STORE_SAVE_BATCH_CHUNKS", 0),
    # --- Data Parallelism ---
    "ATOM_DP_RANK": lambda: int(os.getenv("ATOM_DP_RANK", "0")),
    "ATOM_DP_RANK_LOCAL": lambda: int(os.getenv("ATOM_DP_RANK_LOCAL", "0")),
    "ATOM_DP_SIZE": lambda: int(os.getenv("ATOM_DP_SIZE", "1")),
    "ATOM_DP_SIZE_LOCAL": lambda: int(os.getenv("ATOM_DP_SIZE_LOCAL", "1")),
    "ATOM_DP_MASTER_IP": lambda: os.getenv("ATOM_DP_MASTER_IP", "127.0.0.1"),
    "ATOM_DP_MASTER_PORT": lambda: int(os.getenv("ATOM_DP_MASTER_PORT", "29500")),
    # Rendezvous base port; set per role when prefill/decode share a node.
    "ATOM_DP_BASE_PORT": lambda: int(os.getenv("ATOM_DP_BASE_PORT", "0")),
    # Floor for the gloo and NCCL timeouts of groups a rank creates without one
    # (aiter's groups; torch's own defaults are 30 and 10 minutes) when its DP
    # or TP group or its pipeline spans nodes, in seconds.
    "ATOM_MULTINODE_PG_TIMEOUT_S": lambda: int(
        os.getenv("ATOM_MULTINODE_PG_TIMEOUT_S", "7200")
    ),
    # Token-equivalent cost of one in-flight request for the "least_tokens" DP
    # load-balance strategy. The per-rank load score is
    #   sum(prompt_tokens) + ATOM_DP_LB_REQ_EQUIV * num_in_flight_requests
    # so a larger value biases routing toward request-count balance (decode
    # pressure) and a smaller value toward prompt-token balance (prefill
    # pressure). See engine_core_mgr.CoreManager._select_dp_rank_locked.
    # Also the per-request term of session-affinity placement and of the
    # `share_cache` backlog rule (`SharedWorkPlacement`, the default); the
    # opt-in `share_cache` lockstep rule (`LockstepCostPlacement`,
    # --dp-share-cache-lockstep) does not read it.
    "ATOM_DP_LB_REQ_EQUIV": lambda: int(os.getenv("ATOM_DP_LB_REQ_EQUIV", "512")),
    # Per-rank cap on in-flight load-balanced requests. 0 sprays the whole
    # offline batch up front. >0 holds the rest and refills a rank only as it
    # finishes, so ranks finish prefilling together and the tail stays
    # all-decode (CUDA-graph replay). Only offline batch admission
    # (LLMEngine.generate / generate_multimodal) uses it; online API requests
    # keep immediate dispatch. While set, that path balances on in-flight
    # request count and ignores dp_load_balance; CoreManager warns when that
    # strategy is not least_requests. A non-integer or negative value warns
    # and reads as 0. Keep it >= max_num_seqs; a smaller cap truncates every
    # rank's running batch. CoreManager warns when that happens.
    "ATOM_DP_DISPATCH_DEPTH": lambda: _nonnegative_int_env("ATOM_DP_DISPATCH_DEPTH", 0),
    # `--dp-load-balance prefix_spread`: a rank with less queued prefill than
    # this is about to idle and may take requests from a prefix's rank with
    # over twice this queued. Must be positive; the default is two 16k prefill
    # chunks.
    "ATOM_DP_PREFIX_IDLE_TOKENS": lambda: _optional_int_env(
        "ATOM_DP_PREFIX_IDLE_TOKENS", min_value=1
    )
    or 32768,
    # Place a new agent session on the lightest DP rank, then keep every later
    # request on that immutable cache owner. Existing sessions never spill;
    # child correlation ids are independently load-placed rather than
    # inheriting their parent's owner.
    "ATOM_DP_SESSION_AFFINITY": lambda: (
        os.getenv("ATOM_DP_SESSION_AFFINITY", "0").lower() in {"1", "true", "yes", "on"}
    ),
    # DP engine loop: a rank votes "unfinished" only when a scheduling pass
    # could produce a batch (`Scheduler.has_forward_work`). Finished requests
    # awaiting their KV send (`deferred_free_blocks`), tier loads and lookups
    # in flight then leave the group idle-polling instead of running DP dummy
    # forwards back to back, which a new arrival had to wait out. None when
    # unset: the engine then turns it on only on a P/D prefill instance
    # (`kv_producer`) and leaves it off on an aggregated server and a decode
    # instance (`engine_core.dp_idle_when_blocked`); an explicit 0/1 is used
    # as is, on any role. Needs ATOM_ENABLE_PREFILL_DELAYER=0: the delayer is
    # on by default with DP > 1 and turns this off (warning only when it was
    # set explicitly). DP=1 never reads it (no DP group to vote with).
    "ATOM_DP_IDLE_WHEN_BLOCKED": lambda: _optional_flag_env(
        "ATOM_DP_IDLE_WHEN_BLOCKED"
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
    # Stopgap for a HIP device whose arch is missing from sgl_kernel
    # common_ops.so. The release image is built gfx950-only, so MI308X
    # (gfx942) SIGSEGVs in every sgl_kernel GPU op, including xgrammar's
    # vocab-mask apply. 0 keeps the native kernel. TODO: drop once the
    # image ships a gfx942 sgl_kernel.
    "ATOM_SGLANG_XGRAMMAR_HIP_TORCH_BITMASK": lambda: (
        os.getenv("ATOM_SGLANG_XGRAMMAR_HIP_TORCH_BITMASK", "1") != "0"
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
    # Keep MLA K/V absorb weights in BF16 instead of quantizing them to FP8.
    "ATOM_MLA_ABSORB_BF16": lambda: os.getenv("ATOM_MLA_ABSORB_BF16", "0") == "1",
    # Opt in to direct K-up output when aiter's capability query supports it.
    "ATOM_MLA_ABSORB_BF16_FUSE_QOUT": lambda: (
        os.getenv("ATOM_MLA_ABSORB_BF16_FUSE_QOUT", "0") == "1"
    ),
    # Deprecated: use ATOM_MLA_KV_SHUFFLED. Only effective together with
    # ATOM_USE_TRITON_MLA=1.
    "ATOM_USE_TRITON_MLA_SHUFFLE_KV": lambda: (
        os.getenv("ATOM_USE_TRITON_MLA_SHUFFLE_KV", "0") == "1"
    ),
    # gfx1250 MLA decode, BF16 absorb + fp8 shuffled KV + prestored q_out:
    # one Gluon kernel for K-up GEMM + q_pe RoPE + KV-cache write (gfx1250 B0).
    # Default off; it only changes FP8 KV decode.
    "ATOM_MLA_FUSED_KUP_QPE": lambda: _flag_env("ATOM_MLA_FUSED_KUP_QPE", "0"),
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
    # Qwen3.8-Flash-Next eager prefill on SGLang-ATOM: run QSA sparse attention
    # with aiter's FlyDSL kernel (BF16 D256, one KV head per rank) instead of
    # qsa_sparse_paged_gqa, where aiter reports it runs
    # (aiter.ops.qsa.qsa_sparse_prefill_widths()). Other steps keep the native
    # kernel. On by default; 0 / false / off disables. qsa_attention imports
    # aiter's queries at module level, so aiter with ROCm/aiter#8083 is needed
    # whether the flag is on or off.
    "ATOM_QSA_FLYDSL_ATTN": lambda: _flag_env("ATOM_QSA_FLYDSL_ATTN", "1"),
    # Split the routed experts by phase: FlyDSL fused_moe on prefill, the Triton
    # /gluon GUGU kernel on decode. Needs ATOM_USE_TRITON_MOE=1 (it narrows that
    # flag, it cannot enable Triton on its own) plus gfx1250 + SiLU, because it
    # keeps a single copy of the weights in the FlyDSL layout and hands Triton a
    # zero-copy view of it -- which is only valid where the two preshuffles agree
    # byte-for-byte. They agree only for the gate/up interleaved layout, which
    # the MXFP4 MoE always uses on gfx1250, and the prep asserts it.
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
    # --all2all-backend low-latency as vLLM runs it: mori's InterNodeV1LL, at
    # the launch geometry its handle was built with, when the EP group spans
    # nodes, and the IntraNode kernel within a node. Off keeps aiter's mapping,
    # which picks AsyncLL within a node.
    "ATOM_MORI_V1_LL": lambda: os.getenv("ATOM_MORI_V1_LL", "0") == "1",
    # MegaMoE stage 2 (aiter stage2_fused), i.e. which combine aiter's
    # MegaMoEGfx1250 runs. 1: the grouped gemm2 epilogue P2P-writes its weighted
    # per-(token,k) results straight into the peers' combine staging, so combine
    # only barriers + sums. 0: fused_moe returns its per-recv-token rows and
    # mori's combine gathers them (bf16) or pushes them as MXFP4 (fp4 wire).
    # MegaMoE runs the layer either way, so both need the mxfp4 weight path;
    # ignored unless ATOM_MORI_V2 is on. Formerly ATOM_MORI_V2_FUSED.
    "ATOM_MEGA_STAGE2_FUSED": lambda: (os.getenv("ATOM_MEGA_STAGE2_FUSED", "1") == "1"),
    # MegaMoE combine (return-trip) wire: bf16 | fp8 | fp4. Prefill-only; decode
    # combines in bf16 unless ATOM_MEGA_DECODE_COMBINE_QUANT is on. With
    # ATOM_MEGA_STAGE2_FUSED=0 mori's combine has no fp8 wire, so only bf16 | fp4.
    "ATOM_MEGA_COMBINE_WIRE": lambda: os.getenv("ATOM_MEGA_COMBINE_WIRE", "bf16"),
    # Decode steps combine on ATOM_MEGA_COMBINE_WIRE too, rather than bf16. No
    # effect on a bf16 ATOM_MEGA_COMBINE_WIRE, or on steps the Triton experts
    # run (their combine is bf16 only).
    "ATOM_MEGA_DECODE_COMBINE_QUANT": lambda: (
        os.getenv("ATOM_MEGA_DECODE_COMBINE_QUANT", "0") == "1"
    ),
    # MegaMoE stage 1 (aiter stage1_fused), i.e. which dispatch MegaMoEGfx1250
    # runs. 1: the compact plan -- routing/layout planning fused with a flydsl
    # TDM dispatch that writes the grouped GEMM's per-expert rows directly.
    # 0: mori's token-major dispatch. Needs ATOM_MEGA_STAGE2_FUSED=1 and an
    # fp8/fp4 MEGA_DISPATCH_WIRE; otherwise it is ignored and dispatch runs on
    # mori.
    "ATOM_MEGA_STAGE1_FUSED": lambda: (os.getenv("ATOM_MEGA_STAGE1_FUSED", "1") == "1"),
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
    # V4.1 delayed mHC: HIP Mega-MHC on supported gfx950/gfx1250 shapes, mega_mhc's gfx942
    # ASM seam for seams with a post where AITER supports it, else Triton.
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
    # DeepSeek-V4/V4.1 FP4 scorer and matching Q/K layout, fixed before capture.
    "ATOM_V4_UNIFIED_MQA": lambda: os.getenv("ATOM_V4_UNIFIED_MQA", "opus").lower(),
    # gather_kv_b_proj (the MLA cached-prefix expansion): swap the Triton op for
    # the flydsl a8w8 gather-GEMM. Added 2026-09-09.
    "ATOM_USE_FLYDSL_GATHER_KV_B_PROJ": lambda: (
        os.getenv("ATOM_USE_FLYDSL_GATHER_KV_B_PROJ", "1") == "1"
    ),
    # gfx1250 ASM FP8 MLA prefill attention (D192x128) with the same fused QKV
    # quantization. Exclusive with ATOM_USE_FLYDSL_FP8_PREFILL_ATTN: with both
    # set, ASM is used and a warning is logged. Unsupported configurations use
    # BF16. Added 2026-11-03.
    "ATOM_USE_ASM_FP8_PREFILL_ATTN": lambda: (
        os.getenv("ATOM_USE_ASM_FP8_PREFILL_ATTN", "0") == "1"
    ),
    # FlyDSL FP8 prefill with fused QKV quantization and direct FP8 gather output
    # where supported. Unsupported attention inputs raise. Added 2026-09-10.
    "ATOM_USE_FLYDSL_FP8_PREFILL_ATTN": lambda: (
        os.getenv("ATOM_USE_FLYDSL_FP8_PREFILL_ATTN", "0") == "1"
    ),
    # MLA chunked-context prefill on the gfx1250 FlyDSL FP8 FMHA: each chunk
    # merges into the running (O, LSE) inside the kernel when AITER supports
    # carry_state. 0 keeps merge_attn_states. Added 2026-11-27.
    "ATOM_MLA_CHUNK_CARRY": lambda: (os.getenv("ATOM_MLA_CHUNK_CARRY", "1") != "0"),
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
    # DeepSeek-V4/V4.1 shared expert: clamp + silu(gate)*up + FP8 quant in one
    # aiter triton kernel feeding w2. Ranks whose intermediate width is not a
    # multiple of 128 keep the unfused path.
    "ATOM_V4_USE_TRITON_FUSION": lambda: (
        os.getenv("ATOM_V4_USE_TRITON_FUSION", "0") == "1"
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
    # Set to 0 so that restoring a PAGE-backed state checkpoint refreshes its
    # place in the store's LRU only from its second restore on. A multi-turn
    # session resumes from its last prompt-end anchor once and files a new one
    # at the end of the same prefill, so the old image is spent the moment it
    # is read; refreshed, it holds a slot as long as the live one, and a store
    # full of such pairs keeps half the sessions it could. An image read twice
    # (a prefix sessions share) is refreshed as before.
    "ATOM_STATE_CHECKPOINT_REFRESH_FIRST_RESTORE": lambda: (
        os.getenv("ATOM_STATE_CHECKPOINT_REFRESH_FIRST_RESTORE", "1") == "1"
    ),
    # Set to 1, with ATOM_STATE_CHECKPOINT_REFRESH_FIRST_RESTORE=0, so that an
    # image's first restore moves it to the cold end of the store's LRU: a
    # session's anchor, read by its next turn -- which files the anchor that
    # supersedes it -- is spent before every image not yet read. Left where it
    # was filed, it still outlives the live anchors filed before it, so a
    # session whose turn runs longer than the store's turnover loses its newest
    # anchor (Kimi-K3 PP8 1P1D c1024, 11-21: 15% of follow-up turns resumed from
    # an older anchor, 43% of the prefill's recompute). An image read a second
    # time is shared and refreshed as before. Here and under REFRESH_FIRST_RESTORE
    # a restore is a first one only if the reader files an anchor past the
    # image: a turn that stays inside its previous anchor's block files none,
    # and the image it read is still its newest. See
    # `BlockManager._files_anchor_past`.
    "ATOM_STATE_CHECKPOINT_DEMOTE_FIRST_RESTORE": lambda: (
        os.getenv("ATOM_STATE_CHECKPOINT_DEMOTE_FIRST_RESTORE", "0") == "1"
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
    # Kimi-K3 under PP: how many state checkpoint images the per-stage store
    # holds, every stage the same count at its own image size. Unset sizes it
    # from ATOM_PP_STATE_CHECKPOINT_KV_SHARE; negative keeps the images in KV
    # blocks, where each takes the largest stage's block count on every stage.
    "ATOM_PP_STATE_CHECKPOINT_SLOTS": lambda: _optional_int_env(
        "ATOM_PP_STATE_CHECKPOINT_SLOTS"
    ),
    # Kimi-K3 under PP, ATOM_PP_STATE_CHECKPOINT_SLOTS unset: the share of the
    # KV blocks the checkpoint store may cost, in [0, 1).
    "ATOM_PP_STATE_CHECKPOINT_KV_SHARE": lambda: _finite_float_env(
        "ATOM_PP_STATE_CHECKPOINT_KV_SHARE", 0.5, allow_zero=True
    ),
    # Set to 1 to read Qwen GDN state checkpoints out of the chunk kernel's
    # interior states instead of cutting prefill chunks onto them, on both the
    # PAGE and the fork-slot path; see `StateCache.publish_midstep`. Not
    # Qwen3.8, whose PLE windows are checkpointed only where a forward ends.
    "ATOM_GDN_STATE_MIDSTEP": lambda: os.getenv("ATOM_GDN_STATE_MIDSTEP", "0") == "1",
    # Set to 0 to keep Qwen3.5's GDN input projection as two layers
    # (`in_proj_qkvz` + `in_proj_ba`) when the checkpoint quantizes them with
    # per-token FP8. The default merges them into one `in_proj_qkvzba`, which
    # saves one GEMM and one activation quant per GDN layer. Block-scale
    # checkpoints never merge: `in_proj_ba` is 32 columns per rank and
    # concatenating it onto `in_proj_qkvz` would break the 128-column scale
    # blocks. BF16 checkpoints always merge and ignore this.
    "ATOM_QWEN35_GDN_MERGE_QKVZBA": lambda: (
        os.getenv("ATOM_QWEN35_GDN_MERGE_QKVZBA", "1") == "1"
    ),
    # Set to 1 to let `GemmaRMSNorm` fold a per-token FP8 activation quant into
    # the norm, the way it already does for per_1x128 block scales. On the
    # fused all-reduce path this makes the all-reduce, the Gemma RMSNorm and
    # the quant one kernel instead of two; off that path the norm and the quant
    # stay two kernels, as today. Default 0 until measured on GPU: this changes
    # the norm's return arity for every per-token model that reads
    # `use_fused_quant`, Qwen3-Next as well as Qwen3.5.
    "ATOM_FUSED_NORM_PER_TOKEN_QUANT": lambda: (
        os.getenv("ATOM_FUSED_NORM_PER_TOKEN_QUANT", "0") == "1"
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
    # It also sizes the logits workspace (counted in the KV budget) to the larger
    # of the decode and packed FP8 prefill planes; a lower budget adds launches.
    "ATOM_SPARSE_INDEXER_LOGITS_BUDGET_MB": lambda: int(
        os.getenv("ATOM_SPARSE_INDEXER_LOGITS_BUDGET_MB", "2048")
    ),
    # DeepSeek-V4 prefill indexer under plain TP: each TP rank scores and
    # top-ks only every TP-th query row (each against the full key set) and the
    # [rows, topk] results are all-gathered back over TP. The indexer is
    # replicated across TP, so without this every rank repeats the same scoring.
    # 0 restores the full per-rank scoring. This and the bound below must be the
    # same on every rank: a split step's ranks gather together.
    "ATOM_V4_INDEXER_QSPLIT": lambda: _flag_env("ATOM_V4_INDEXER_QSPLIT", "1"),
    # The fewest index logits -- the keys a prefill step's rows see in all -- at
    # which ATOM_V4_INDEXER_QSPLIT splits the step. The split saves index
    # scoring, which grows with them, and on FP4 the logits bands a rank no
    # longer launches; it pays a per-layer top-k gather, which grows with the
    # rows. The default is a compromise measured on one setup (TP8 MI355X, FP4
    # index, prefix hits).
    "ATOM_V4_INDEXER_QSPLIT_MIN_LOGITS": lambda: int(
        os.getenv("ATOM_V4_INDEXER_QSPLIT_MIN_LOGITS", str(1 << 26))
    ),
    # gfx1250 FP4 indexer: fold the per-layer weights_proj GEMM into the query
    # RoPE/MXFP4-quant launch for a step of at most _MAX_FUSED_PROJECT_ROWS (128)
    # rows -- decode and short-prefill chunks alike. The kernel emits the head
    # weights as bf16 (weights_dtype), so the fold is a single launch with no
    # trailing cast. A larger step keeps the standalone GEMM, which is not
    # launch-bound there. Off always runs the standalone GEMM.
    "ATOM_DSV41_FUSE_WEIGHTS_PROJ": lambda: _flag_env(
        "ATOM_DSV41_FUSE_WEIGHTS_PROJ", "1"
    ),
    # DCP sparse (DSA) prefill, "q" transport: when QREP is active, produce the
    # whole DCP group's query heads locally, as decode does, instead of
    # AllGather Q. A "kv" step attends only this rank's heads and ignores it. The
    # pynccl gather lands rank-major, so the dim=1 reshape after it also copies
    # the whole gathered q back to token-major; this removes both. Costs a
    # group-wide q GEMM + W_K bmm per prefill token. Off by default.
    "ATOM_DCP_PREFILL_QREP": lambda: os.getenv("ATOM_DCP_PREFILL_QREP", "0") == "1",
    # DCP sparse prefill transport. "q" gathers the group's query heads and
    # merges partials by LSE; "kv" all-gathers the step's KV rows and attends
    # this rank's own heads over the whole top-k, with no merge. "auto" takes
    # "kv" while the step's context is under ~200K + k * its new tokens (k 52
    # with >= 16 heads a rank, 40 with fewer) and its gathered KV fits the token cap, else "q";
    # "kv" skips the first condition and warns when it cannot be taken. The cap
    # counts gathered rows (each request padded to whole local blocks), >= 0.
    "ATOM_DCP_SPARSE_PREFILL": lambda: os.getenv("ATOM_DCP_SPARSE_PREFILL", "auto"),
    "ATOM_DCP_SPARSE_PREFILL_KV_MAX_TOKENS": lambda: int(
        os.getenv("ATOM_DCP_SPARSE_PREFILL_KV_MAX_TOKENS", str(1 << 20))
    ),
    # DCP dense MLA cached-prefix prefill: prefetch the next MLA layer's context
    # chunks' compressed-KV AllGathers on a high-priority side stream while this
    # layer's attention runs (the first layer starts its own behind its
    # new-token attention); steps with fewer than 8192 new tokens gather in place.
    # Reorders communication only (the gathered KV is
    # bit-identical). Off by default.
    "ATOM_DCP_PREFILL_KV_AG_OVERLAP": lambda: (
        os.getenv("ATOM_DCP_PREFILL_KV_AG_OVERLAP", "0") == "1"
    ),
    # DCP sparse prefill, "q" transport: use the non-persistent fp8 gqa64 MLA
    # kernel, which needs no work metadata; a "kv" step runs the dcp=1 kernel
    # and its plan regardless. On by default; needs an aiter with ROCm/aiter#6132.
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
    # Kimi-K3 K2-DP (atom/models/kimi_k3/mono/k2_dp.py): on a TP 1 gfx1250 rank
    # (the DP8 EP8 decode instance), the MoE layers' router + latent
    # down-projection as one fused launch and the latent up-projection as
    # another, in place of the production BF16 GEMMs. Independent of
    # ATOM_MONO_ENABLE; default off.
    "ATOM_KIMI_MONO_DP": lambda: os.getenv("ATOM_KIMI_MONO_DP", "0") == "1",
    # Which ATOM_KIMI_MONO_DP parts bind (comma list): "k2" the MoE layers'
    # router + latent projections, "gate" the KDA verify's f_b_proj inside the
    # fused conv + ReplaySSM kernel. Both by default; for per-part A/Bs.
    # K2-DP's token rows a TDM pipeline: 0 (default) picks the build per step
    # width (k2_dp.WIDTH_POLICY: 64- or 80-row groups where they beat the
    # production GEMMs, production elsewhere); 64 or 80 forces that build at
    # every step it can take (<= 512 rows), for A/B runs.
    "ATOM_KIMI_MONO_DP_GROUP_ROWS": lambda: int(
        os.getenv("ATOM_KIMI_MONO_DP_GROUP_ROWS", "0")
    ),
    "ATOM_KIMI_MONO_DP_PARTS": lambda: frozenset(
        part
        for part in os.getenv("ATOM_KIMI_MONO_DP_PARTS", "k2,gate").split(",")
        if part
    ),
    # Kimi-K3 gfx1250 mono: all-reduce K2's routed and shared partials, and
    # o_proj's output, inside kernels over the TP group's torch.symm_mem
    # buffers (the transport aiter's custom all-reduce maps across trays)
    # instead of the custom all-reduce call. Used only where that transport
    # maps every peer; 0 keeps the custom all-reduce call.
    "ATOM_KIMI_MONO_KERNEL_AR": lambda: (
        os.getenv("ATOM_KIMI_MONO_KERNEL_AR", "1") == "1"
    ),
    # Kimi-K3 gfx1250 mono: the AttnRes seams' mix on the gfx1250 FlyDSL kernel
    # (a CTA a token, the reductions in another order); 0 keeps Triton's.
    "ATOM_KIMI_MONO_ATTN_RES": lambda: os.getenv("ATOM_KIMI_MONO_ATTN_RES", "1") == "1",
    # Kimi-K3 gfx1250 mono: that mix column-sliced over a hardware cluster's
    # CTAs a token group (``attn_res_sliced_gfx1250``) instead of a CTA a token:
    # 0 off, 4 (the default) / 8 / 16 the cluster's CTAs, 1 the 8-CTA slicing.
    "ATOM_KIMI_MONO_ATTN_RES_SLICED": lambda: {"0": 0, "1": 8}.get(
        os.getenv("ATOM_KIMI_MONO_ATTN_RES_SLICED", "4"),
        int(os.getenv("ATOM_KIMI_MONO_ATTN_RES_SLICED", "4")),
    ),
    # Kimi-K3 gfx1250 mono: the TDM GEMV's slab loop as a runtime loop with this
    # LLVM unroll hint (1: none), so a cold launch fetches one slab's code; 0
    # unrolls it at trace time.
    "ATOM_KIMI_MONO_TDM_ROLLED": lambda: int(
        os.getenv("ATOM_KIMI_MONO_TDM_ROLLED", "1")
    ),
    # Kimi-K3 gfx1250 mono: TDM GEMVs whose CUs are bound by their token bytes
    # split K over the TDM cluster instead (each CTA a quarter of the tokens
    # and of eight tasks' weights, then one cluster exchange of f32 partials):
    # a comma list of sites (front, k1), 1 for all of them; 0, the default,
    # keeps every CTA streaming every token.
    "ATOM_KIMI_MONO_SPLITK": lambda: frozenset(
        ("front", "k1")
        if os.getenv("ATOM_KIMI_MONO_SPLITK", "0") == "1"
        else (
            site
            for site in os.getenv("ATOM_KIMI_MONO_SPLITK", "0").split(",")
            if site not in ("", "0")
        )
    ),
    # Kimi-K3 gfx1250 mono: cold-launch changes to K1 and the front (the
    # same bits), a comma list: "early" issues the first weight and token
    # copies before the FP8 scales' load; "preload" preloads the kernel
    # arguments into SGPRs (K1 derives its late scratch pointer after the
    # projection), so the first copies wait on no load; "prefetch" adds
    # s_prefetch_inst of the whole kernel at the entry; "xpf" prefetches the
    # whole token input into every XCD's L2 at the entry (a freshly written
    # input is in none of them), the default; 0 leaves all of them out.
    "ATOM_KIMI_MONO_TDM_COLD": lambda: frozenset(
        site
        for site in os.getenv("ATOM_KIMI_MONO_TDM_COLD", "xpf").split(",")
        if site not in ("", "0")
    ),
    # Kimi-K3 gfx1250 mono: the other kernels' freshly written inputs
    # prefetched into every XCD's L2 (the same bits), a comma list of the
    # kernels that do it, each at its entry: "oproj" (K1's core rows),
    # "finish" (the front's router logits and shared rows), "moe" (the lite
    # finish, the front's latent for the fused MoE after it), "tail" (each
    # all-reduce CTA its share of the fused MoE's rows, their route weights
    # and the shared rows), "gather" (the gathering all-reduce's CTAs alike),
    # the default; 0 leaves all of them out.
    "ATOM_KIMI_MONO_XPF": lambda: frozenset(
        site
        for site in os.getenv("ATOM_KIMI_MONO_XPF", "gather").split(",")
        if site not in ("", "0")
    ),
    # Kimi-K3 gfx1250 mono: K1's whole-head recurrence issues its conv
    # weights and state window, gate fragments and output-norm weights before
    # waiting on the projection (the same bits), the default; 0 loads each
    # where used.
    "ATOM_KIMI_MONO_K1_HEAD_PRELOAD": lambda: os.getenv(
        "ATOM_KIMI_MONO_K1_HEAD_PRELOAD", "1"
    )
    == "1",
    # Kimi-K3 gfx1250 mono: each K1 whole-head CTA prefetches its head's
    # recurrent state into its XCD's L2 at the entry, so the state's load
    # after the projection is no cold HBM read, the default; 0 leaves it out.
    "ATOM_KIMI_MONO_K1_STATE_PREFETCH": lambda: os.getenv(
        "ATOM_KIMI_MONO_K1_STATE_PREFETCH", "1"
    )
    == "1",
    # Kimi-K3 gfx1250 mono: K1's whole-head recurrence over this many CTAs a
    # head (2, 4, 8, or "auto": the most of 4, 2 that fit the grid), each
    # advancing its share of the state rows after the whole prologue, the
    # output norm's chunk sums crossing between them (the same bits); "auto"
    # by default, 1 keeps one CTA a head.
    "ATOM_KIMI_MONO_K1_HEAD_SPLIT": lambda: os.getenv(
        "ATOM_KIMI_MONO_K1_HEAD_SPLIT", "auto"
    ),
    # Kimi-K3 gfx1250 mono: K1's gate epilogue computes a wave's eight decay
    # elements before one guarded store block, so their dependency chains
    # overlap (the same bits), the default; 0 guards each element.
    "ATOM_KIMI_MONO_K1_GATE_ILP": lambda: os.getenv("ATOM_KIMI_MONO_K1_GATE_ILP", "1")
    == "1",
    # 1, the default: Kimi-K3 gfx1250 mono K1's FP8 in-projection walks K
    # two 512-column slabs a step (one barrier pair a step) where its tokens'
    # four buffers fit LDS (to 40 rows), the same bits; 0 one slab a step.
    "ATOM_KIMI_MONO_K1_PAIRED_SLABS": lambda: os.getenv(
        "ATOM_KIMI_MONO_K1_PAIRED_SLABS", "1"
    )
    == "1",
    # Kimi-K3 gfx1250 mono: the K2 TDM GEMVs ("front", "oproj", "finalize")
    # that walk K two slabs a step where their LDS plan fits the width; 0
    # none.
    "ATOM_KIMI_MONO_PAIRED_SLABS": lambda: frozenset(
        site
        for site in os.getenv(
            "ATOM_KIMI_MONO_PAIRED_SLABS", "front,oproj,finalize"
        ).split(",")
        if site not in ("", "0")
    ),
    # Kimi-K3 gfx1250 mono: the replicated K2 front's pipeline (the same
    # bits), a comma list. "late", the default: from 33 to 50 rows (where the
    # default pipeline is unpaired and a plan deep enough fits LDS; whole
    # sustained layers ran faster at 40 and 48) a step's copies are issued
    # past its one barrier, three steps of tokens resident
    # (gemv_tdm.project(late)), the shared FP8 scales staged behind the first
    # copies; "lp" adds the paired late plan to 9 rows; "early" stages the FP8
    # scales so at every width; "hw4" the latent's FP4 by
    # v_cvt_scalef32_pk8_fp4_bf16; "u2" the late step loop unrolled twice.
    # 0 keeps the previous pipeline at every width.
    "ATOM_KIMI_MONO_FRONT_PIPE": lambda: frozenset(
        site
        for site in os.getenv("ATOM_KIMI_MONO_FRONT_PIPE", "late").split(",")
        if site not in ("", "0")
    ),
    # Kimi-K3 gfx1250 mono: K1's whole-head recurrence over a step's query
    # tokens as one chunk (the projections and outputs of the starting state
    # reduced side by side, the tokens' interactions solved per row) instead
    # of token by token; the same values in another fp32 order. 0, the
    # default, never (whole layers ran slower with it at 40-48 rows); "auto"
    # under ReplaySSM (no per-token states); 1 also DSpark's per-token states.
    "ATOM_KIMI_MONO_K1_CHUNK_RECUR": lambda: os.getenv(
        "ATOM_KIMI_MONO_K1_CHUNK_RECUR", "0"
    ),
    # 1, the default: Kimi-K3 gfx1250 mono K1 runs whole heads (split as
    # HEAD_SPLIT) at every width, not 16-row chunk tasks where those fit one
    # pass of the grid (at most two requests), rounding as the chunk tasks do
    # (the same bits); 0 keeps the chunk tasks.
    "ATOM_KIMI_MONO_K1_WHOLE_HEADS": lambda: os.getenv(
        "ATOM_KIMI_MONO_K1_WHOLE_HEADS", "1"
    )
    == "1",
    # Kimi-K3 gfx1250 mono: K1's whole-head task (a comma list, the same
    # bits). "conv": a conv round's tokens are all computed before one guarded
    # block of stores, so the last round's chains overlap as the first's do.
    # "meta" (ReplaySSM, where a head's CTA projects first): the head task's
    # metadata (its request's accepted count, slots and committed records,
    # the record buffers) is read at the entry by the waves that issue no
    # first projection copy and kept in LDS, so the other waves' copies are
    # not held behind that chain of dependent loads and the head task does
    # not walk it again ahead of its poll. "ks" (ReplaySSM, a split head):
    # the step's k and log-gate records are stored by every share, its own
    # tokens', not all by the head's first share, which finished last behind
    # them. "noack" (where a head's CTA projects first): that CTA goes on to
    # its head task past an LDS-only barrier, not past its mailbox stores'
    # confirm, which its head's loads and poll then overlap. Empty, the
    # default, keeps the task as it was.
    "ATOM_KIMI_MONO_K1_HEAD": lambda: frozenset(
        option
        for option in os.getenv("ATOM_KIMI_MONO_K1_HEAD", "").split(",")
        if option not in ("", "0")
    ),
    # Kimi-K3 gfx1250 mono: the fused MoE's gate/up K tiles, its M tiles'
    # epilogues and down tiles, and its staging loops as runtime loops, so a
    # cold launch fetches one body's code each (the same bits); 0 unrolls them
    # at trace time.
    "ATOM_KIMI_MONO_ROLLED_MOE": lambda: (
        os.getenv("ATOM_KIMI_MONO_ROLLED_MOE", "1") == "1"
    ),
    # Kimi-K3 gfx1250 mono: the lite finish routes a token by its whole CTA in
    # runtime loops (the same routes), reduces its shared down in one loop and
    # drops the gathered latent's dead unpack loops after a replicated front,
    # so a cold launch fetches far less code; 0 keeps the unrolled one-wave
    # routing.
    "ATOM_KIMI_MONO_ROLLED_LITE": lambda: (
        os.getenv("ATOM_KIMI_MONO_ROLLED_LITE", "1") == "1"
    ),
    # Kimi-K3 gfx1250 mono: widths up to this many rows run the routed experts
    # as one fused launch (moe_tdm_gfx1250.build_moe, bit-identical to AITER's
    # grouped MoE) instead of AITER's; 0 keeps AITER's everywhere. Past 48
    # rows it holds a token's first latent K tiles in LDS and reads the rest.
    "ATOM_KIMI_MONO_FUSED_MOE_ROWS": lambda: int(
        os.getenv("ATOM_KIMI_MONO_FUSED_MOE_ROWS", "64")
    ),
    # Kimi-K3 gfx1250 mono: the fused MoE's gate/up on three waves of 64 rows,
    # an MXFP4 block each, each fragment read by half the waves and each block
    # quantized and stored by its own wave; 0 runs six waves of 32.
    "ATOM_KIMI_MONO_FUSED_MOE_WIDE": lambda: int(
        os.getenv("ATOM_KIMI_MONO_FUSED_MOE_WIDE", "1")
    ),
    # Kimi-K3 gfx1250 mono: the fused MoE's WMMAs see zeros, not the last
    # pick's copy, in an M tile's columns past its expert's picks (the same
    # outputs, less switching under the power cap); 0 feeds the copies.
    "ATOM_KIMI_MONO_FUSED_MOE_ZERO_PAD": lambda: int(
        os.getenv("ATOM_KIMI_MONO_FUSED_MOE_ZERO_PAD", "1")
    ),
    # 1, the default: Kimi-K3 gfx1250 mono runs K2's gathering all-reduce,
    # routed RMSNorm and replicated finalize as one resident launch
    # (k2_tail_gfx1250, the same bits) where the gathering all-reduce runs a
    # line a thread (up to 42 rows); 0 keeps the three launches.
    "ATOM_KIMI_MONO_TAIL": lambda: os.getenv("ATOM_KIMI_MONO_TAIL", "1") == "1",
    # 1: the K2 tail's CTAs gather their all-reduce lines before they issue
    # their first finalize weight slabs, where a CTA takes one share (up to
    # 42 rows; k2_tail_gfx1250, the same bits). 0, the default, issues the
    # slabs first: at TP8 across trays the early gather made the tail 1.2 to
    # 1.9 us slower at 8 to 40 rows (faster only at TP4).
    "ATOM_KIMI_MONO_TAIL_EARLY_GATHER": lambda: (
        os.getenv("ATOM_KIMI_MONO_TAIL_EARLY_GATHER", "0") == "1"
    ),
    # 1: the K2 tail's polls of the all-reduce lines issue their loads of the
    # ranks' copies together and wait once (k2_tail_gfx1250, the same bits,
    # the same lines at the same addresses). 0, the default, keeps the
    # volatile loads, each of which the compiler waits out before it issues
    # the next: a poll then takes a memory round trip a rank (two a rank for
    # a routed line and its partner). More than one rank only.
    "ATOM_KIMI_MONO_TAIL_POLL_TOGETHER": lambda: (
        os.getenv("ATOM_KIMI_MONO_TAIL_POLL_TOGETHER", "0") == "1"
    ),
    # 1: where every up-weight slab and token slab of the K2 tail's finalize
    # fits the LDS (up to 13 rows), the tail issues the later weight slabs
    # once its lines are pushed, awaits all its copies once the flags are
    # seen and multiplies the slabs with no barrier between them
    # (k2_tail_gfx1250, the same bits). 0, the default, keeps the slab ring.
    "ATOM_KIMI_MONO_TAIL_RESIDENT": lambda: (
        os.getenv("ATOM_KIMI_MONO_TAIL_RESIDENT", "0") == "1"
    ),
    # 1: Kimi-K3 gfx1250 mono runs a full-attention layer's projections of its
    # normed input -- fused_qkv_a_proj, the q_a / kv_a RMSNorms, q_b_proj's
    # activation quant and g_proj -- as one resident launch
    # (mla_front_gfx1250: BF16 activations, the GEMVs' f32 sums in another
    # order, the norms and the quant AITER's bits) before the production
    # attention. 0, the default, keeps the production projections.
    "ATOM_KIMI_MONO_MLA_FRONT": lambda: (
        os.getenv("ATOM_KIMI_MONO_MLA_FRONT", "0") == "1"
    ),
    # 1 (with ATOM_KIMI_MONO_MLA_FRONT=1): the MLA front is followed by a
    # second resident launch (mla_absorb_gfx1250) doing the decode branch's
    # q_b_proj, W_UK absorb and fused_qk_rope_concat_and_cache_mla -- the
    # attention's q_out and the step's KV-cache entries, production's bits --
    # and the attention decodes from that q_out. 0, the default, keeps them.
    "ATOM_KIMI_MONO_MLA_ABSORB": lambda: (
        os.getenv("ATOM_KIMI_MONO_MLA_ABSORB", "0") == "1"
    ),
    # 1 (with ATOM_KIMI_MONO_MLA_ABSORB=1, under DCP = TP with project before
    # merge and the in-kernel all-reduce): the attention's back half -- the
    # W_UV batched GEMM, aiter's DCP merge (dcp_merge_ll_gfx1250), the output
    # gate and o_proj with its all-reduce -- runs as one resident launch
    # (mla_back_gfx1250), those kernels' bits. 0, the default, keeps them.
    "ATOM_KIMI_MONO_MLA_BACK": lambda: (
        os.getenv("ATOM_KIMI_MONO_MLA_BACK", "0") == "1"
    ),
    # 1: a full-attention layer whose projections the MLA front takes
    # (ATOM_KIMI_MONO_MLA_FRONT) mixes its attention-side AttnRes seam on the
    # gfx1250 FlyDSL kernel the KDA layers' and the MLP seams run
    # (ATOM_KIMI_MONO_ATTN_RES, sliced by ATOM_KIMI_MONO_ATTN_RES_SLICED).
    # NOT bit for bit with production's Triton mix at that seam: the same
    # formula and epsilons with the fp32 reductions in another order. About
    # 2 in 10^4 BF16 values of the normed row differ -- by one rounding step,
    # by more only where a value cancels to ~1e-5 of the row's largest --
    # and both rows sit within rounding of the fp64 result. 0, the default,
    # keeps production's mix.
    "ATOM_KIMI_MONO_MLA_ATTN_RES": lambda: (
        os.getenv("ATOM_KIMI_MONO_MLA_ATTN_RES", "0") == "1"
    ),
    # 1: the Kimi-K3 DSpark draft's MLA layers (K3DSparkMLAAttention) run their
    # decode path from the input norm's FP8 row to the attention's q_out on
    # gfx1250 as two resident launches -- mla_draft_front_gfx1250
    # (fused_qkv_a_proj and fused_qk_rmsnorm_group_quant) and
    # mla_absorb_draft_gfx1250 (q_b_proj with fp32 activation scales, W_UK,
    # rope + cache) -- production's bits, and the attention decodes from that
    # q_out. 0, the default, keeps the production kernels.
    "ATOM_KIMI_MONO_MLA_DRAFT": lambda: (
        os.getenv("ATOM_KIMI_MONO_MLA_DRAFT", "0") == "1"
    ),
    # 1: the Kimi-K3 DSpark draft's attention o_proj runs its activation
    # quant, its GEMM and its TP all-reduce on gfx1250 as one resident launch
    # (draft_proj_ar_gfx1250: production's bits, the in-kernel one-shot
    # all-reduce of the o_proj kernel). 0, the default, keeps the production
    # kernels.
    "ATOM_KIMI_MONO_DRAFT_OPROJ_AR": lambda: (
        os.getenv("ATOM_KIMI_MONO_DRAFT_OPROJ_AR", "0") == "1"
    ),
    # 1: the Kimi-K3 DSpark draft's dense MLP runs down_proj -- its
    # activation quant, its GEMM and its TP all-reduce -- on gfx1250 as one
    # resident launch (draft_proj_ar_gfx1250, production's bits), behind
    # production's gate_up_proj and SiLU * mul or, at the widths
    # ATOM_KIMI_MONO_DRAFT_GATE_UP_ROWS gives it, behind
    # draft_gate_up_gfx1250. 0, the default, keeps the production kernels.
    "ATOM_KIMI_MONO_DRAFT_MLP": lambda: (
        os.getenv("ATOM_KIMI_MONO_DRAFT_MLP", "0") == "1"
    ),
    # With ATOM_KIMI_MONO_DRAFT_OPROJ_AR / ATOM_KIMI_MONO_DRAFT_MLP: the
    # widest step (rows) whose projections run on draft_proj_ar_gfx1250. Its
    # all-reduce pushes a rank's whole partial to every rank in one hop;
    # past about 0.5 MB a rank (TP8: 37 rows up) aiter itself takes its
    # two-shot all-reduce instead of its one-shot. 48 by default, from
    # one-GPU measurements only (the fabric hop is not in them).
    "ATOM_KIMI_MONO_DRAFT_AR_ROWS": lambda: int(
        os.getenv("ATOM_KIMI_MONO_DRAFT_AR_ROWS", "48")
    ),
    # With ATOM_KIMI_MONO_DRAFT_MLP=1: the widest step (rows) whose
    # gate_up_proj, split-K reduce and SiLU * mul run as one resident launch
    # (draft_gate_up_gfx1250, production's bits; the widths production's
    # GEMM splits K in 4 or 8: up to 48 rows at the TP8 shard). 35 by
    # default: past it the launch is within 1 us of production's three
    # (one GPU). 0: production's GEMM and activation at every width.
    "ATOM_KIMI_MONO_DRAFT_GATE_UP_ROWS": lambda: int(
        os.getenv("ATOM_KIMI_MONO_DRAFT_GATE_UP_ROWS", "35")
    ),
    # 1: on gfx1250 a Kimi-K3 TP8 DSpark greedy verify step's tail runs in the
    # step-tail kernels (atom.models.kimi_k3.step_tail): the LM head on this
    # rank's vocab shard, the cross-rank argmax and the draft verification in
    # one launch (no logits all-gather, no sampler / rejection sampler, no TP id
    # broadcast: the model hands the engine the verdict), and the draft block's
    # head and Markov sampling in another. Production's token ids and verdict.
    # Any other deployment or step keeps the production path. 0, the default,
    # keeps today's kernels and engine path.
    # A cross-rank wait that gives up (a peer silent for 2 s) fails the step
    # with a RuntimeError before the engine reads that step's ids on the
    # host: with deferred output in the next step -- the stale step's ids
    # have by then fed the draft block and the next forward on the device,
    # never the client -- else in the step itself.
    "ATOM_KIMI_MONO_STEP_TAIL": lambda: (
        os.getenv("ATOM_KIMI_MONO_STEP_TAIL", "0") == "1"
    ),
    # On gfx1250, the parts of the Kimi-K3 DSpark draft's context path of a
    # decode step that run on the step-gap kernels
    # (atom.models.kimi_k3.step_gap.draft_context), a comma list; 1: all of
    # them; 0 or empty, the default: none, production's kernels.
    #   kv: the projected context is quantized once and one launch projects
    #       all five layers' kv_a and rope rows (the draft front's GEMV:
    #       production's fused_qkv_a_proj bits at the width's split-K), in
    #       place of a quant and a full GEMM a layer.
    #   store (takes kv with it): the five layers' cache writes are one
    #       launch (production's fused norm + rope + store program with a
    #       layer axis), not five.
    # The cache rows are production's. A layer, a width or a step a part
    # does not take runs production's kernels.
    "ATOM_KIMI_MONO_DRAFT_CONTEXT": lambda: frozenset(
        ("kv", "store")
        if os.getenv("ATOM_KIMI_MONO_DRAFT_CONTEXT", "0") == "1"
        else (
            part
            for part in os.getenv("ATOM_KIMI_MONO_DRAFT_CONTEXT", "0").split(",")
            if part not in ("", "0")
        )
    ),
    # 1: the Kimi-K3 DSpark drafter derives a block's paged metadata (its
    # positions, KV write slots, context lengths and their running sum) in
    # one launch (atom.models.kimi_k3.step_gap.block_meta: integer arithmetic,
    # the same buffers and attention metadata) in place of the 24 torch
    # elementwise launches of DSparkProposer._build_paged_block_metadata.
    # Only for the standalone MLA draft sharded over DCP, and only while that
    # method's source is the one mirrored; else the drafter's own method. 0,
    # the default, keeps it.
    "ATOM_KIMI_MONO_STEP_LEAN": lambda: (
        os.getenv("ATOM_KIMI_MONO_STEP_LEAN", "0") == "1"
    ),
    # 1: Kimi-K3's token embedding (the target's, which its DSpark draft
    # shares) looks ids up in a whole table held on every TP rank
    # (atom.models.kimi_k3.step_gap.embed_local): one launch, no TP
    # all-reduce. The table is all-gathered from the ranks' shards once, at
    # the decode installer, and brought to what production's all-reduce
    # returns (-0.0 and BF16 denormals to +0.0); every rank binds it or none
    # does. 2.35 GB a rank. Production's rows. 0, the default, keeps the
    # vocabulary-sharded lookup and its all-reduce.
    "ATOM_KIMI_MONO_EMBED_LOCAL": lambda: (
        os.getenv("ATOM_KIMI_MONO_EMBED_LOCAL", "0") == "1"
    ),
    # The K2 tail's remote pushes on waves of their own, so the store drain
    # before its flag waits for no fabric ack (k2_tail_gfx1250, the same
    # bits); 0 keeps every wave pushing and reducing its own line.
    "ATOM_KIMI_MONO_TAIL_SPLIT": lambda: (
        os.getenv("ATOM_KIMI_MONO_TAIL_SPLIT", "0") == "1"
    ),
    # 1, the default: under the fused MoE, each routing CTA of the gfx1250 lite
    # finish finishes its own token's HERD routes and runs no shared down
    # (build_packed_finish(parallel_herd=True), the same bits); 0 leaves HERD
    # to one CTA.
    "ATOM_KIMI_MONO_PARALLEL_HERD": lambda: (
        os.getenv("ATOM_KIMI_MONO_PARALLEL_HERD", "1") == "1"
    ),
    # Kimi-K3 gfx1250 mono: a rolled finish's routing CTA (stage_route_cta)
    # takes its prefilter bound, the lane maxima's width-th largest, without
    # the readlane loop (the same bits): its waves split the compares of every
    # lane maximum with the others, LDS permutes and atomics, and the bound is
    # the minimum of those with fewer than width above them, the default; 0
    # keeps the loop.
    "ATOM_KIMI_MONO_ROUTE_SPLIT_BOUND": lambda: (
        os.getenv("ATOM_KIMI_MONO_ROUTE_SPLIT_BOUND", "1") == "1"
    ),
    # Kimi-K3 gfx1250 mono: a parallel-HERD routing CTA drops and orders its
    # token's candidates without serial scans (the same bits): the drop a
    # wave butterfly arg-min, the kept sum the scan's adds unrolled, the places
    # ranked by ballots of the ids' bits, the default; 0 keeps the scans.
    "ATOM_KIMI_MONO_HERD_WAVE_DROP": lambda: (
        os.getenv("ATOM_KIMI_MONO_HERD_WAVE_DROP", "1") == "1"
    ),
    # 1, the default: a parallel-HERD routing CTA of the gfx1250 lite finish
    # keeps its own token's candidates in registers (stage_herd_token_local,
    # the same bits): its wave 0 places and stores them while the other waves
    # poll the other tokens', no barrier waits for a store, and the drop is
    # prepared during the polls; 0 drains its stores and polls every token's.
    "ATOM_KIMI_MONO_HERD_OWN_LOCAL": lambda: (
        os.getenv("ATOM_KIMI_MONO_HERD_OWN_LOCAL", "1") == "1"
    ),
    # With ATOM_KIMI_MONO_HERD_OWN_LOCAL=1: the s_sleep units between a
    # routing CTA's polls of the other tokens' candidates.
    "ATOM_KIMI_MONO_HERD_POLL_SPACE": lambda: int(
        os.getenv("ATOM_KIMI_MONO_HERD_POLL_SPACE", "1")
    ),
    # 1, the default: up to 32 rows the gfx1250 lite finish's own-candidates
    # routing CTAs (ATOM_KIMI_MONO_HERD_OWN_LOCAL=1) are token k's CTA 8 k --
    # the first XCD's, among the first dispatched -- and their candidates
    # exchange stays in that XCD's L2 (the same bits); 0 keeps them the last
    # CTAs, exchanging at device scope.
    "ATOM_KIMI_MONO_LITE_ROUTE_XCD": lambda: (
        os.getenv("ATOM_KIMI_MONO_LITE_ROUTE_XCD", "1") == "1"
    ),
    # 1, the default: the gfx1250 lite finish's shared down sums and stores
    # eight outputs (16 B) a thread, not two (the same bits); 0 keeps pairs.
    "ATOM_KIMI_MONO_LITE_SD_WIDE": lambda: (
        os.getenv("ATOM_KIMI_MONO_LITE_SD_WIDE", "1") == "1"
    ),
    # 1: the gfx1250 lite finish's shared down issues its rows' loads before
    # its weights', so staging the rows waits for no weight from HBM (the
    # same bits); 0, the default, issues the weights first.
    "ATOM_KIMI_MONO_LITE_SD_ROWS_FIRST": lambda: (
        os.getenv("ATOM_KIMI_MONO_LITE_SD_ROWS_FIRST", "0") == "1"
    ),
    # Kimi-K3 gfx1250 mono: the o_proj all-reduce in one fabric hop, every
    # rank's partials pushed to every rank and summed there in rank order (the
    # same bits as the owner's sums, k2_oproj_ar_gfx1250), the default; its
    # banks take tp/2 times more. 0 keeps the reduce-scatter then gather.
    "ATOM_KIMI_MONO_OPROJ_AR_ONESHOT": lambda: (
        os.getenv("ATOM_KIMI_MONO_OPROJ_AR_ONESHOT", "1") == "1"
    ),
    # 1: the o_proj all-reduce's polls (k2_oproj_ar_gfx1250, one-shot and
    # two-hop) issue their loads of the ranks' lines together and wait once
    # (the same bits, the same lines at the same addresses). 0, the default,
    # keeps the volatile loads, each waited out before the next: a memory
    # round trip a rank a poll. More than one rank only.
    "ATOM_KIMI_MONO_OPROJ_AR_POLL_TOGETHER": lambda: (
        os.getenv("ATOM_KIMI_MONO_OPROJ_AR_POLL_TOGETHER", "0") == "1"
    ),
    # 1: the same for the gathering all-reduce's polls (k2_allreduce_gfx1250,
    # seven- and six-element lines). 0, the default, keeps the volatile
    # loads. More than one rank only.
    "ATOM_KIMI_MONO_GATHER_AR_POLL_TOGETHER": lambda: (
        os.getenv("ATOM_KIMI_MONO_GATHER_AR_POLL_TOGETHER", "0") == "1"
    ),
    # 1: the same for the DSpark draft projection all-reduce's polls
    # (draft_proj_ar_gfx1250). 0, the default, keeps the volatile loads.
    # More than one rank only.
    "ATOM_KIMI_MONO_DRAFT_AR_POLL_TOGETHER": lambda: (
        os.getenv("ATOM_KIMI_MONO_DRAFT_AR_POLL_TOGETHER", "0") == "1"
    ),
    # 1: the same for the MLA back half's polls (mla_back_gfx1250): its
    # merge's lines of the DCP shards and its all-reduce's of the TP ranks,
    # each where its group has more than one rank. 0, the default, keeps the
    # volatile loads.
    "ATOM_KIMI_MONO_MLA_BACK_POLL_TOGETHER": lambda: (
        os.getenv("ATOM_KIMI_MONO_MLA_BACK_POLL_TOGETHER", "0") == "1"
    ),
    # The gathering all-reduce's CTA barrier between its gathers and its
    # pushes (k2_allreduce_gfx1250); "0" drops it.
    "ATOM_KIMI_MONO_GATHER_AR_PREPUSH_BARRIER": lambda: (
        os.getenv("ATOM_KIMI_MONO_GATHER_AR_PREPUSH_BARRIER", "1") == "1"
    ),
    # Debug: run each mono layer next to the original one and log the difference
    # (atom/models/minimax_m3/mono/check.py; the gfx1250 V4.1 step: the launch
    # beside the production forward, mono/gfx1250/debug.py). Use with --enforce-eager.
    "ATOM_MONO_CHECK": lambda: os.getenv("ATOM_MONO_CHECK", "0") == "1",
    # Debug: append every mono step's input tokens, positions and top-2 logits to
    # this file (rank 0; check.trace_logits). Use with --enforce-eager.
    "ATOM_MONO_TRACE": lambda: os.getenv("ATOM_MONO_TRACE"),
    # Debug: the mono layer kernels' per-phase stamps, a few steps per decode
    # token count saved under this path prefix (mono/timeline.py; the gfx1250
    # V4.1 step: where its time goes, averaged every 64 steps, logged and
    # appended to <prefix>_r<rank>.jsonl). Use with --enforce-eager.
    "ATOM_MONO_TIMELINE": lambda: os.getenv("ATOM_MONO_TIMELINE"),
    # Debug: the mono kernels bound every mailbox wait (10 s): a wait that gives up
    # records its region, pair and tags, and the runner raises with them at the end
    # of the step (mono/runner.py finish_step) instead of the GPU hanging. Use
    # with --enforce-eager.
    "ATOM_MONO_DEBUG": lambda: os.getenv("ATOM_MONO_DEBUG", "0") == "1",
    # gfx950 mono mailbox retry spacing in s_sleep units (1..127, unset: 4; 16
    # beside a KV transfer or offload connector, set by Config). Read and
    # checked by atom/mono/polling.py at import, which needs no ATOM import; 1
    # restores the pre-backoff polling (ROCm/ATOM#3369).
    "ATOM_MONO_POLL_SLEEP_UNITS": lambda: os.getenv("ATOM_MONO_POLL_SLEEP_UNITS"),
    # DeepSeek-V4.1: how many of an attention layer's branches leave the main
    # stream. 0 none; 1 the compressor, on the MoE's `alt_stream`, waited at
    # the scorer that first reads it; 2 the indexer as well, on one of its own.
    # Default 0 because forking measured slower per layer, not faster -- the
    # periods and the noise floor under them are in the environment doc, and
    # end-to-end throughput is too coarse to see an effect that size.
    "ATOM_DSV41_SIDE_STREAMS": lambda: int(os.getenv("ATOM_DSV41_SIDE_STREAMS", "0")),
    # Direct NVFP4 CSA / MXFP8 SWA attention; off retains the BF16 adapter.
    "ATOM_DSV41_A8W4_ATTN": lambda: os.getenv("ATOM_DSV41_A8W4_ATTN", "auto")
    .strip()
    .lower(),
    # DeepSeek-V4.1 mono decode's high-interactivity (hi) monokernels (the
    # `mono/hi` package, imported only with this on): on the decode steps it
    # serves, every decoder layer, the verify head, the DSpark draft and the
    # round's glue run the hi programs (atom/models/deepseek_v41/mono/hi_*.py).
    # "auto" (default): on for the deployment they serve (MI355X, TP2 / TP4 /
    # TP8, BF16 KV, DSpark, ...: `mono/hi_gate.py`; at TP8 ATOM's own path
    # starts on gfx950 through the shared expert's in-place K pad, 288 -> 320,
    # until ROCm/aiter#7967), any other keeps ATOM's mono path; "1": on, or an
    # error naming why not; "0": off.
    "ATOM_DSV41_MONO_HI": lambda: os.getenv("ATOM_DSV41_MONO_HI", "auto"),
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
    # records none. `ForwardMode.decide` rounds a step's batch up the cudagraph
    # capture ladder, so `running_bs` is always a capture size: the default is
    # the usual ladder (1..8, 12, 16, ...) up to 16. Without 5, 6, 7 and 12,
    # steps of 5-7 and 9-12 requests ran the decoder eagerly.
    "ATOM_DECODER_GRAPH_SIZES": lambda: tuple(
        int(s)
        for s in os.getenv("ATOM_DECODER_GRAPH_SIZES", "1,2,3,4,5,6,7,8,12,16").split(
            ","
        )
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
    # DSpark block sampling: replace the Markov head's
    #   bias = W1[x] @ W2.float().t() ; argmax(base_logits + bias)
    # with one fused Triton kernel (atom/model_ops/dspark_markov_argmax.py).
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
    # Once ATOM_SPEC_LOSSLESS_SAMPLING arms, Kimi-K3 honours this only on steps
    # that replay the greedy block (no row draws q).
    # Under TP, "0" also turns off the sharded greedy block of both
    # DeepSeek-V4.1 and MiniMax-M3.1 (`_sharded_markov_sample` requires
    # `markov.fused_sample`): their greedy blocks all-gather the logits
    # instead of exchanging each position's (max, id), and on DeepSeek-V4.1
    # the sampled block gathers them too rather than keep the LM head sharded.
    "ATOM_DSPARK_FUSED_MARKOV_SAMPLE": lambda: (
        os.getenv("ATOM_DSPARK_FUSED_MARKOV_SAMPLE", "1") == "1"
    ),
    # Lossless speculative sampling: the DSpark draft samples its block from q
    # and the verify accepts by the probability ratio (u * q < p). Off by
    # default; needs an aiter with ROCm/aiter#6954 under TP; where it arms,
    # ATOM_ENABLE_RELAXED_MTP is refused. See docs/model_ops_guide.md.
    "ATOM_SPEC_LOSSLESS_SAMPLING": lambda: _flag_env("ATOM_SPEC_LOSSLESS_SAMPLING"),
    # Diagnostics: a path prefix. Each engine process appends one JSON line per
    # finished request to `<prefix>.dp<rank>.<pid>.jsonl`: its prompt (context),
    # cached and output tokens; TTFT and end-to-end time; on a P/D consumer, when
    # it began waiting for its remote KV and when that KV arrived; and with
    # speculative decoding, k and the steps, drafts and accepted drafts it went
    # through. Off when empty (the default).
    "ATOM_REQUEST_LOG": lambda: os.getenv("ATOM_REQUEST_LOG", ""),
    # Diagnostics: a path prefix. Each rank appends one JSON line per forward
    # to `<prefix>.pp<rank>.dp<rank>.<pid>.jsonl`: where its stream spent the
    # step (the wait for a PP stage's upstream payload, the forward, the idle
    # gap before it, the host time to queue it), from events read back without
    # synchronizing (`atom/model_engine/step_timing.py`). Off when empty.
    "ATOM_STEP_TIMING": lambda: os.getenv("ATOM_STEP_TIMING", ""),
    # Time every Nth step under ATOM_STEP_TIMING (1, the default: all).
    "ATOM_STEP_TIMING_EVERY": lambda: int(os.getenv("ATOM_STEP_TIMING_EVERY", "1")),
    # Tokens of context a paged DSpark draft block attends: the newest W
    # (including the block's own rows), 0 (default) = the whole context.
    "ATOM_DSPARK_DRAFT_WINDOW": lambda: int(
        os.getenv("ATOM_DSPARK_DRAFT_WINDOW", "0")
    ),
    # Kimi-K3 DSpark GQA draft (RadixArk): the order of its own KV pool. SHUFFLE
    # is written by `reshape_and_cache(asm_layout=True)` and read with
    # `shuffled_kv_cache`, the layout gfx1250's 3D Gluon `unified_attention`
    # needs; FLASH takes Triton there, whose split read's Gluon reduce does not
    # compile for the draft's 448 folded query heads. "auto" (default): SHUFFLE
    # on gfx1250 at DCP 1, else FLASH; "1" / "0" force it (SHUFFLE is DCP 1
    # only). Both ends of a P/D pair must agree; a mismatch fails their first
    # transfer.
    "ATOM_DSPARK_GQA_SHUFFLED_KV": lambda: (
        os.getenv("ATOM_DSPARK_GQA_SHUFFLED_KV", "auto").strip().lower()
    ),
    # The same draft's block read over an fp8 pool: cast q to the pool's fp8
    # (clamped), wherever aiter's gfx950 Gluon gate would not already.
    "ATOM_DSPARK_GQA_FP8_Q": lambda: _flag_env("ATOM_DSPARK_GQA_FP8_Q"),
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
    # 1: run the KDA ReplaySSM decode / verify step (replayssm_sigmoid_gating_delta_rule) on aiter's HIP kernel
    # (aiter.ops.kda_replayssm) whenever the call is one it supports -- K = V = 128, a verify window of <= 8 tokens,
    # cache_len <= 16, bf16 activations, fp32 checkpoint -- and on the Triton kernel otherwise.  0 (default): Triton.
    "ATOM_REPLAYSSM_KDA_HIP": lambda: os.getenv("ATOM_REPLAYSSM_KDA_HIP", "0") == "1",
    # 1 (default): on gfx1250, run the KDA speculative verify (short conv + ReplaySSM step) as one aiter Gluon
    # kernel (aiter.ops.triton.attention.kda_replayssm_conv) whenever it covers the call, ahead of the HIP kernel
    # of ATOM_REPLAYSSM_KDA_HIP. 0: off.
    "ATOM_REPLAYSSM_KDA_GLUONCONV": lambda: os.getenv("ATOM_REPLAYSSM_KDA_GLUONCONV", "1") == "1",
    # "fp32" | "fp16" | "bf16".  Storage dtype of the KDA temporal state pool,
    # whose per-token traffic dominates KDA decode; the recurrence itself
    # always accumulates in fp32.  fp16 over bf16 when narrowing: the state is
    # O(1), so bf16's range buys nothing and its short mantissa costs accuracy.
    "ATOM_GDN_SSM_DTYPE": lambda: os.getenv("ATOM_GDN_SSM_DTYPE", "fp32").lower(),
    # 1 (default): Kimi-K3 prefill runs the KDA recurrence on the state pool in
    # place (aiter FlashKDA's paged state cache: no gather of the initial
    # states, no V-first transpose copy, no scatter of the final states) when
    # the pool is fp32 and the step forks no state; 0 gathers as before.
    "ATOM_KDA_PAGED_PREFILL": lambda: os.getenv("ATOM_KDA_PAGED_PREFILL", "1") == "1",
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
    # How long the nodes of a TP group that spans nodes wait for each other at
    # startup: a remote node for the engine's endpoints, the engine for every
    # remote rank to subscribe to its broadcast queue, a rank on the
    # model-runner store. The store wait also applies to a pipeline that spans
    # nodes. Process groups take ATOM_MULTINODE_PG_TIMEOUT_S.
    "ATOM_MULTINODE_TP_TIMEOUT_S": lambda: _positive_float_env(
        "ATOM_MULTINODE_TP_TIMEOUT_S", "1800"
    ),
    # --- Profiling & Logging ---
    "ATOM_METRICS_UPDATE_INTERVAL_S": lambda: _positive_float_env(
        "ATOM_METRICS_UPDATE_INTERVAL_S", "1.0"
    ),
    "ATOM_ENABLE_METRICS_DEVICE_TIMER": lambda: (
        os.getenv("ATOM_ENABLE_METRICS_DEVICE_TIMER", "0") == "1"
    ),
    # Unset reads as None, and so does empty: `ATOM_TORCH_PROFILER_DIR=` is
    # how a launcher clears the variable inline, and Config would otherwise
    # abort startup on os.makedirs("") for the empty path.
    "ATOM_TORCH_PROFILER_DIR": lambda: _optional_path_env("ATOM_TORCH_PROFILER_DIR"),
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
    # Level name for the "atom" logger and its console handler (DEBUG, INFO,
    # WARNING, ...); applied by atom.utils.set_atom_log_level(), which turns
    # NOTSET and unknown names into INFO.
    "ATOM_LOG_LEVEL": lambda: os.getenv("ATOM_LOG_LEVEL", "INFO"),
    # Path prefix of a per-prefill prefix-cache trace: when set, a scheduler
    # appends one JSON line per prefill sequence to "<prefix>.<pid>.jsonl"
    # (`Scheduler._record_cache_reuse`), its tokens along the reuse chain
    # full >= reusable >= compressed >= wanted >= cached plus what the CPU
    # tier served, so a run can split the reuse it declined by request.
    # Empty: off.
    "ATOM_PREFIX_CACHE_TRACE": lambda: os.getenv("ATOM_PREFIX_CACHE_TRACE", ""),
    # RTL (rocm-trace-lite) GPU kernel tracing. No Python code outside tests
    # consumes this value: it names the output directory that
    # .github/scripts/atom_test.sh passes to `rtl trace -o` when
    # ENABLE_RTL_PROFILER=1, and reads back when the server stops; an empty
    # value falls back to /app/rtl_traces there. Empty reads as unset here,
    # like the other directory knobs.
    "ATOM_RTL_TRACE_DIR": lambda: _optional_path_env("ATOM_RTL_TRACE_DIR"),
    # --- Model Loading ---
    # Weight cache (docs/environment_variables.md): off, server or daemon.
    "ATOM_PRELOAD": _preload_mode,
    # The launch's name, set by its API server for its own processes.
    "ATOM_PRELOAD_LAUNCH": lambda: os.getenv("ATOM_PRELOAD_LAUNCH"),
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
    # Keep the prompt block-hash chain (frontend prefix hashing) with each
    # tokenizer-cached prefix and extend it on the next turn instead of
    # rehashing the whole prompt. Content hashes only: KV residency is still
    # BlockManager's. 0 hashes every prompt in full.
    "ATOM_TOKENIZE_CACHE_BLOCK_HASHES": lambda: os.getenv(
        "ATOM_TOKENIZE_CACHE_BLOCK_HASHES", "1"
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
    # Directory rank 0 writes the online_quant_info_*.json dump to, when set.
    # Its own knob so that a launcher collecting the dump no longer has to
    # hand the engine a profiler directory to get it.
    "ATOM_ONLINE_QUANT_INFO_DIR": lambda: _optional_path_env(
        "ATOM_ONLINE_QUANT_INFO_DIR"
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
    # Qwen3.8-Flash-Next under TP: forwards with at least this many tokens
    # (eager prefill) keep the hyper-connection residual streams token-sharded
    # across the TP ranks (reduce-scatter + all-gather instead of all-reduce),
    # so the replicated HC norm/GEMM work is split TP ways. The target model
    # additionally never shards forwards of at most HC_QUANT_ROWS_MAX (1024)
    # tokens, so they keep the fused HC FP8 quant; the MTP drafter (no fused
    # quant) follows this value alone. 0 disables.
    "ATOM_QWEN4_EXP_SP_MIN_TOKENS": lambda: _nonnegative_int_env(
        "ATOM_QWEN4_EXP_SP_MIN_TOKENS", 1024
    ),
    # Qwen3.8-Flash-Next under the SGLang plugin: run the sequence-parallel
    # reduce-scatters / all-gathers on the copy engines (mori CCO SDMA),
    # overlapped with the hyper-connections. gfx942 only; needs mori with CCO
    # SDMA, FlyDSL and aiter's SdmaComm (fallback: docs/environment_variables.md).
    "ATOM_QWEN4_EXP_SP_SDMA": lambda: _flag_env("ATOM_QWEN4_EXP_SP_SDMA", "0"),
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
    # DP > 1 (single- or multi-node; not read under PP): after a sync that saw
    # unfinished work, run the cross-DP state all_reduce only every N engine
    # rounds (1 = every round, at most 16; 0 and negative values mean 1).
    # Utility commands, abort and shutdown are applied only on rounds that sync,
    # and once the group drains every rank still runs up to N-1 dummy rounds
    # before the next sync.
    "ATOM_DP_SYNC_INTERVAL": _dp_sync_interval_env,
    # Pure-DP LM head strategy (only active when the model TP group is size 1 and
    # the DP group is size > 1, i.e. pure DP attention on decode; every other
    # case — TP>1, DP off, prefill, ragged/draft rows — falls back to the
    # replicated path via `_can_use_dp_sharded_head`, except that "argmax" fails
    # at startup without pure DP):
    #   "all2all"   -> shard vocab across the DP group + gather hidden, then a
    #                  single all-to-all delivers each rank its own rows x full
    #                  vocab (config ③, minimal comm). DEFAULT.
    #   "allgather" -> same shard/gather, but vocab all-gather + scatter rows
    #                  (config ②); kept for A/B and as a fallback.
    #   "argmax"    -> same shard/gather, but exchange each shard's (max, id) and
    #                  return greedy ids; the sampler is skipped. For all-greedy
    #                  workloads only: startup fails without a single DP-sharded
    #                  ParallelLMHead, with the model's own head output
    #                  (verify_head) or with speculative decoding, and requests
    #                  with temperature != 0, logprobs, structured output or a
    #                  required channel are rejected.
    #   "default"   -> replicated full-vocab GEMM per DP rank (big GEMM, no comm);
    #                  explicit opt-out.
    "ATOM_DP_LM_HEAD_MODE": lambda: os.getenv(
        "ATOM_DP_LM_HEAD_MODE", "all2all"
    ).lower(),
    # Pure-DP draft greedy argmax: shard the draft lm_head vocab across the DP
    # group so each rank reads [H, V/dp] instead of the full [H, V], exchanging
    # only the packed [N, 2]. Active only for a unified (rectangular) pure-DP
    # draft step; everything else falls back to the replicated local argmax.
    # DeepSeek-V4.1's DSpark greedy block takes it too, with the Markov pick
    # over the DP group and the GEMM padded to stay bit-identical
    # (`dp_vocab_shard_pad`).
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
    # --- MoE (DeepSeek-style shared experts) ---
    # 0 records every CUDA graph on one stream: the side-stream forks (dual-
    # stream MoE, DeepSeek-V4's compressors, the Engram lookup, `side_stream`
    # regions) run inline in the graph window, its warmup forward included.
    # Unset, it follows GPU_MAX_HW_QUEUES on gfx950 (`_graph_side_streams_default`).
    "ATOM_GRAPH_SIDE_STREAMS": lambda: _flag_env(
        "ATOM_GRAPH_SIDE_STREAMS", _graph_side_streams_default()
    ),
    # Dual-stream MoE only when num_tokens <= threshold; 0 disables dual-stream registration.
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
    # "0" (default) = SEPARATED layout; "1" = INTERLEAVE layout. Always
    # INTERLEAVE on gfx1250: aiter's gfx1250 fused_moe takes no other layout.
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
    # --- Structured output ---
    # Hold tool calls to the declared schemas when the tool parser declares a
    # grammar for them (Kimi-K3) and the structured-output backend is available.
    "ATOM_TOOL_CALL_GRAMMAR": lambda: (
        os.getenv("ATOM_TOOL_CALL_GRAMMAR", "0").lower() == "1"
    ),
    # --- MTP (relaxed mtp for quantized mtp) ---
    "ATOM_ENABLE_RELAXED_MTP": lambda: (
        os.getenv("ATOM_ENABLE_RELAXED_MTP", "0").lower() == "1"
    ),
    # --- API image input ---
    # Let image URLs in API requests reach any address, through the system
    # proxy if one is set. By default they must resolve to public addresses.
    "ATOM_IMAGE_URL_ALLOW_PRIVATE": lambda: (
        os.getenv("ATOM_IMAGE_URL_ALLOW_PRIVATE", "0").lower() == "1"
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
    # Consecutive ticks with no change in the group's work (pending did not
    # grow, no rank turned (non-)prefillable, no arrival) after which the
    # coalescer releases an underfilled or unaligned prefill.
    "ATOM_PREFILL_DELAYER_STALL_TICKS": lambda: int(
        os.getenv("ATOM_PREFILL_DELAYER_STALL_TICKS", "10")
    ),
    # With DP prefill cost balancing: also release while some DP rank has no
    # prefill and cannot align within the TTFT bound when the work expected
    # to reach that rank in a held decode step can't pay for the requests it
    # delays, or once they have waited as long as the decode stall of one
    # unaligned prefill step.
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
    "ATOM_PREFILL_DECODE_INTERVAL": lambda: int(
        os.getenv("ATOM_PREFILL_DECODE_INTERVAL", "0")
    ),
    # Initial ramp, armed only with a positive ATOM_PREFILL_DECODE_INTERVAL or the
    # adaptive admit policy (off by default, "1" enables): while admission's
    # own probe on every DP rank counts a fresh request into a free seq slot and
    # fills target_fill of a prefill chunk (or the batch budget cannot take the
    # next request), prefill is released at once, ahead of the interval and the
    # adaptive rule. It ends when a rank cannot (or KV runs high) and re-arms
    # once the group has no decode. A release whose forward also decodes (mixed
    # batching) arms no interval, as no mixed forward does: intended.
    "ATOM_PREFILL_INITIAL_RAMP": lambda: _flag_env("ATOM_PREFILL_INITIAL_RAMP"),
    # Order of the waiting queue at prefill admission (`Scheduler._order_waiting`).
    # "fcfs": arrival order. "cached_first": the fewest prompt tokens left to
    # compute (prompt minus the HBM prefix hit or the offload tier's known
    # prefix) first, ties by arrival; a request waiting
    # ATOM_PREFILL_ORDER_MAX_WAIT_S or longer goes first, in arrival order.
    # A request the offload tier has not been asked about yet ranks by the
    # connector's pin-free estimate (`tier_probe`; umbp_store's prefetched
    # answers and its optional tier index, `offload/tier_index.py`).
    "ATOM_PREFILL_ORDER": lambda: os.getenv("ATOM_PREFILL_ORDER", "fcfs").strip(),
    "ATOM_PREFILL_ORDER_MAX_WAIT_S": lambda: _finite_float_env(
        "ATOM_PREFILL_ORDER_MAX_WAIT_S", 60.0, allow_zero=True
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
    # Read a chat request's `prompt_token_ids_b64` (base64 of
    # `array("I", ids).tobytes()`, uint32 little-endian) instead of a JSON id
    # list. A P/D prefill leg (`do_remote_decode`) whose ids came this way does
    # not echo them to the PD router, which already sends the same field to
    # decode; every other request keeps its `return_token_ids` echo. A request
    # without the field is unchanged. Enable on P and D together (a mixed
    # setup is not supported). Upgrade P and D before a client sends the
    # field. A P or D that runs an ATOM without this change, or sets it to 0,
    # makes the pair mixed. "0": the field is ignored.
    "ATOM_PROMPT_IDS_B64": lambda: os.getenv("ATOM_PROMPT_IDS_B64", "1") == "1",
    # One-pass prefix-hit walk (`BlockManager._hit_walk`) whose ids `allocate`
    # claims. "0" walks block by block with a token compare per block.
    "ATOM_PREFIX_FAST_WALK": lambda: os.getenv("ATOM_PREFIX_FAST_WALK", "1") == "1",
    # --- TBO prefill ubatch splitting ---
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
    # Batches the PP head keeps in flight, middle prefill chunks included,
    # before it waits for the oldest to come back. At the default (the stage
    # count), one slow batch stalls the head while the stages ahead of it
    # drain. Unset or 0 means pipeline_parallel_size; negative is an error.
    "ATOM_PP_MAX_INFLIGHT": lambda: (
        _optional_int_env("ATOM_PP_MAX_INFLIGHT", min_value=0) or 0
    ),
    # Experimental Kimi-K3 TP1 PP prefill token graphs, one set per metadata
    # ring slot. Decode stays eager. Without this opt-in PP needs --enforce-eager.
    "ATOM_PP_CUDAGRAPH": lambda: os.getenv("ATOM_PP_CUDAGRAPH", "0") == "1",
    # Set to 1 to move a PP hop between two stages on the same host off NCCL
    # onto a mailbox (atom/distributed/pp_mailbox.py): the upstream copies its
    # output into a ring slot in the downstream GPU's memory with the copy
    # engine and bumps a counter; the downstream's stream waits on the counter
    # and returns a credit. No kernel spins on a peer and no CPU waits for one,
    # so a send no longer holds CUs while the next stage is busy. Kimi-K3,
    # TP 1, eager or PP prefill graphs; fabric hops opt in separately. All stages agree.
    "ATOM_PP_MAILBOX": lambda: os.getenv("ATOM_PP_MAILBOX", "0") == "1",
    # Ring slots per mailbox hop: how many microbatches a stage may have written
    # ahead of the next stage reading them. Each slot holds a forward's largest
    # payload (max_num_batched_tokens rows) in the receiver's memory.
    "ATOM_PP_MAILBOX_SLOTS": lambda: _int_env("ATOM_PP_MAILBOX_SLOTS", 2, min_value=1),
    # Set to 1 to check, once per microbatch, that a mailbox slot carries the
    # rows the receiving stage runs (a host sync each time: debugging only).
    "ATOM_PP_MAILBOX_CHECK": lambda: os.getenv("ATOM_PP_MAILBOX_CHECK", "0") == "1",
    # Set to 1 (with ATOM_PP_MAILBOX=1) to move a PP hop between two hosts of one
    # scale-up fabric (UALink pod) onto a mailbox too: a torch.symm_mem ring on
    # mori's MORI backend, written by one stage and read by the next, with no NCCL
    # rendezvous (atom/distributed/pp_fabric.py). The PP group must be the whole
    # world; a hop that either end cannot map stays on NCCL.
    "ATOM_PP_MAILBOX_FABRIC": lambda: os.getenv("ATOM_PP_MAILBOX_FABRIC", "0") == "1",
    # How a fabric hop moves the payload. push: the sender's kernel stores it into
    # the receiver's ring. pull: the sender copies it into its own ring with the
    # copy engine, and the receiver's copy-in reads it across the fabric.
    "ATOM_PP_MAILBOX_FABRIC_MODE": lambda: _choice_env(
        "ATOM_PP_MAILBOX_FABRIC_MODE", "push", ("push", "pull")
    ),
    # How a fabric hop waits for a counter the peer writes. kernel: a one-thread
    # kernel polls it with system-scope loads. stream: hipStreamWaitValue64.
    "ATOM_PP_MAILBOX_FABRIC_WAIT": lambda: _choice_env(
        "ATOM_PP_MAILBOX_FABRIC_WAIT", "kernel", ("kernel", "stream")
    ),
    # Workgroups (256 threads each) of a fabric hop's push copy kernel: more move
    # the payload faster and take more CUs from the sender's next forward.
    "ATOM_PP_MAILBOX_FABRIC_CTAS": lambda: _int_env(
        "ATOM_PP_MAILBOX_FABRIC_CTAS", 32, min_value=1
    ),
    # Set to 1 to send, on an NCCL PP hop, only the AttnRes bank blocks closed
    # before the next stage's first layer (Kimi-K3); the receiver rebuilds the
    # full bank. Mailbox hops always do. Every stage must agree.
    "ATOM_PP_TRIM_BANK": lambda: os.getenv("ATOM_PP_TRIM_BANK", "0") == "1",
    # How the layers split across PP stages when VLLM_PP_LAYER_PARTITION (an
    # explicit list, which always wins) is unset: "even" (default) by count;
    # "kv_balanced" for the largest KV pool every stage can page, which the
    # drafter's KV on the last stage of a hybrid caps under "even". See
    # atom/models/pp_partition.py.
    "ATOM_PP_LAYER_PARTITION": lambda: _pp_layer_partition_mode(),
    # kv_balanced: layers a stage may hold above the even split's largest
    # stage, i.e. how much compute balance it may trade for pool. 0 keeps the
    # even split's slowest stage.
    "ATOM_PP_PARTITION_MAX_EXTRA_LAYERS": lambda: _int_env(
        "ATOM_PP_PARTITION_MAX_EXTRA_LAYERS", 1, min_value=0
    ),
    # Engram: read the n-gram tables with a device kernel over UVA instead of
    # gathering them on the host. Each rank's shard stays in host memory,
    # page-locked (`engram.host_memory.pin_rows`), not copied to HBM; the
    # GPU pulls only the rows a step names and dequantizes them there. On by default: the host gather gives the same rows
    # but costs ~50 ms of CPU per decode step with the GPU idle behind it. Set
    # to 0 to fall back. Anything that would make it unsafe -- no CUDA, more TP
    # ranks than hash heads, a registration that will not fit -- falls back on
    # its own, so the switch is for taking the host path deliberately.
    # Also governs the Qwen3.8 PLE n-gram table (~95 GiB): page-locked on the
    # host and read over UVA by default on gfx950 / gfx942, in HBM elsewhere,
    # for a dummy load, under the SGLang / RTP-LLM plugins and with 0, except
    # where Qwen Mono serves the deployment (`atom/models/qwen38/mono/ple.py`),
    # which ignores it.
    "ATOM_ENGRAM_UVA": lambda: os.getenv("ATOM_ENGRAM_UVA", "1") == "1",
    # Where the compressed-vocab table is cached between runs. The table is
    # reproducible from the tokenizer, so this only trades startup time for
    # disk; point it at shared storage to let several servers build it once.
    # Empty reads as the default, like the other directory knobs: Path("") is
    # the working directory, so `ATOM_ENGRAM_CACHE_DIR=` would otherwise drop
    # the cache beside whatever directory the server was launched from.
    "ATOM_ENGRAM_CACHE_DIR": lambda: _path_env(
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
    # Opt-in (default off). Mooncake Store only: renew a load's lease keys on
    # the bounded renewal executor instead of blocking the scheduler thread.
    "ATOM_STORE_ASYNC_RENEW": lambda: _flag_env("ATOM_STORE_ASYNC_RENEW"),
    # Running-plus-queued save bound. None means unset: the connector then
    # derives max(2, 2 * OFFLOAD_COPY_WORKERS) and the scheduler's state tier
    # uses 2. A kv_connector_extra_config "max_pending_saves" takes precedence.
    "OFFLOAD_MAX_PENDING_SAVES": lambda: _optional_int_env("OFFLOAD_MAX_PENDING_SAVES"),
    # Retries of one request's failed chunked (dense / KV-store) save, counted
    # since its last stored save, before the save is dropped and the request's
    # blocks are released without it. 0 drops at the first failure.
    "OFFLOAD_MAX_FAILED_SAVE_RETRIES": lambda: _nonnegative_int_env(
        "OFFLOAD_MAX_FAILED_SAVE_RETRIES", 3
    ),
    # Early tier load (a waiting request whose async lookup answered gets its
    # blocks and its load on any scheduler tick): the KV-pressure bounds.
    # No early allocation once the KV pool would be fuller than this fraction.
    "ATOM_OFFLOAD_EARLY_LOAD_KV_WATERMARK": lambda: _finite_float_env(
        "ATOM_OFFLOAD_EARLY_LOAD_KV_WATERMARK", 0.7, allow_zero=True
    ),
    # Cap on the blocks held by early-loaded requests, as a fraction of the pool.
    "ATOM_OFFLOAD_EARLY_LOAD_MAX_FRAC": lambda: _finite_float_env(
        "ATOM_OFFLOAD_EARLY_LOAD_MAX_FRAC", 0.15, allow_zero=True
    ),
    # Default on (0 turns it off). Offload load wait, the doorbell part
    # (`atom/kv_transfer/offload/load_wait.py`): each step of the
    # single-engine and DP loops runs the early tier load ahead of schedule()
    # and ships its loads, workers ring a doorbell when a load job ends, and
    # after a ring the engine fetches one completion answer before schedule()
    # so a landed load is admitted one forward earlier. Installed only when
    # the KV connector's offload tier loads early (`supports_early_load`:
    # Mooncake Store); any other connector (dense or DSV4 offload, P/D only)
    # gets no hook, so the flag changes nothing there.
    "ATOM_OFFLOAD_LOAD_EVENT_WAIT": lambda: _flag_env(
        "ATOM_OFFLOAD_LOAD_EVENT_WAIT", "1"
    ),
    # Default on (0 turns it off). With ATOM_OFFLOAD_LOAD_EVENT_WAIT, also
    # hold the step for the loads it started while the trade pays
    # (`LoadWaitState.budget_s`: tick * gain / (cost * dp_size), at most one
    # forward, 0 while any rank of the DP group has a running decode). The DP
    # peers the hold delays are charged through cost * dp_size, and their
    # decodes through the group flag carried on the per-step DP state sync.
    "ATOM_OFFLOAD_LOAD_WAIT_HOLD": lambda: _flag_env(
        "ATOM_OFFLOAD_LOAD_WAIT_HOLD", "1"
    ),
    # Minimum external-tier hit worth loading, in tokens. None when unset: each
    # tier then uses its own default (`KVConnectorFactory.resolve_min_load_tokens`).
    "OFFLOAD_MIN_LOAD_TOKENS": lambda: _non_negative_or_none(
        _optional_int_env("OFFLOAD_MIN_LOAD_TOKENS")
    ),
    # The shortest prefix native lmcache_mp stores: an absolute boundary, for
    # normal and late saves alike (other connectors ignore it).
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
    # save_policy lazy (lazy_save.py): once HBM holds a chunk loaded from the
    # tier, the tier evicts its copy first and HBM demotes the block again
    # before it evicts it, so a chunk both tiers hold costs the tier no room.
    # Off by default; umbp_store refuses it (UMBP has no call that makes an
    # object the next it evicts).
    "ATOM_OFFLOAD_LAZY_EXCLUSIVE": lambda: _flag_env("ATOM_OFFLOAD_LAZY_EXCLUSIVE"),
    # Lazy saves: the most dirty blocks HBM holds back for demotion, as a
    # fraction of the pool; past it the oldest unsaved block is evicted rather
    # than a clean one. Unset: no bound.
    "ATOM_OFFLOAD_LAZY_HELD_MAX_FRAC": lambda: (
        float(os.environ["ATOM_OFFLOAD_LAZY_HELD_MAX_FRAC"])
        if os.environ.get("ATOM_OFFLOAD_LAZY_HELD_MAX_FRAC", "").strip()
        else None
    ),
    # umbp_store: classify each admitted request's reusable prefix (served from
    # HBM, from the tier, held by the tier but not loaded, evicted from both)
    # and log the totals once a minute (offload/miss_accounting.py). Off by
    # default; the digest set it keeps costs about 100 bytes a chunk.
    "ATOM_OFFLOAD_MISS_ACCOUNTING": lambda: _flag_env("ATOM_OFFLOAD_MISS_ACCOUNTING"),
    # umbp_store, Kimi-K3 (debugging): each stage remembers a digest of every
    # KDA state image it stores and checks a load against it twice -- the bytes
    # the server returned and the Active Slot after the scatter. Counted in the
    # stage's [OFFLOAD-STATE-STATS] line (verify_ok / verify_server_mismatch /
    # verify_slot_mismatch / verify_unknown / verify_put_differs). Off by
    # default: every store and load copies its image to the host.
    "ATOM_UMBP_STATE_VERIFY": lambda: _flag_env("ATOM_UMBP_STATE_VERIFY"),
    # umbp_store (debugging), ATOM_UMBP_STATE_VERIFY's twin for the KV leg:
    # each worker keeps a digest of every chunk it packs for a put, and checks
    # each chunk it loads, once its unpack is done, twice -- the bytes the
    # server returned, and the destination blocks packed back -- counted in
    # [OFFLOAD-STORE-STATS] (kv_verify_ok / kv_verify_server_mismatch /
    # kv_verify_dest_mismatch / kv_verify_unknown), an ERROR line per
    # mismatch. Off by default: every save and load copies its chunks to the
    # host, and the check holds the copy reaper.
    "ATOM_UMBP_KV_VERIFY": lambda: _flag_env("ATOM_UMBP_KV_VERIFY"),
    # umbp_store: a load's unpacks and the KDA images' copies run on a copy
    # stream of each copying thread's own, ordered by events (the forward
    # stream waits for none of them; `tier_copy_stream`). 0 puts them back on
    # the forward's stream (still pipelined). On by default.
    "ATOM_UMBP_COPY_STREAM": lambda: _flag_env("ATOM_UMBP_COPY_STREAM", "1"),
    # umbp_store, Kimi-K3: threads per stage that load KDA state images, when
    # umbp_store.state_load_workers does not set it. Unset: 4. Also the
    # stage's KV load threads when OFFLOAD_LOAD_WORKERS is unset.
    "ATOM_UMBP_STATE_LOAD_WORKERS": lambda: _optional_int_env(
        "ATOM_UMBP_STATE_LOAD_WORKERS", min_value=1
    ),
    # umbp_store, Kimi-K3, save_policy lazy: do not store a KDA image whose
    # boundary has a newer anchor on the same chain (one branch below it, and
    # that anchor's image still in HBM or in the tier), with its KV (T1) or out
    # of a tight checkpoint store (T2), and stop refreshing such an image
    # already in the tier so its LRU ages it out. Shared prefixes (two or more
    # branches) are kept. On by default; 0 stores them as before (A/B).
    "ATOM_UMBP_SKIP_SUPERSEDED_IMAGES": lambda: _flag_env(
        "ATOM_UMBP_SKIP_SUPERSEDED_IMAGES", "1"
    ),
    # umbp_store: early tier load. A waiting request's load (for Kimi-K3 both
    # legs, KV and KDA image) starts as soon as its prefetched lookup has
    # answered, on any scheduler tick and wherever it waits, instead of only
    # when the admission pass reaches it with prefill budget to spare; it
    # prefills at its turn. Bounded like the Mooncake Store's
    # (ATOM_OFFLOAD_EARLY_LOAD_*) and by the tier's load threads in flight, and
    # stands down while a load is late or the waiting queue grows as prefill
    # throughput falls. Needs umbp_store.lookup_threads > 0. Off by default
    # until a P run validates it (a Kimi-K3 P with it on stalled once, cause
    # unproven); 1 turns it on.
    "ATOM_UMBP_EARLY_LOAD": lambda: _flag_env("ATOM_UMBP_EARLY_LOAD", "0"),
    # Chunks of computed prompts the miss accounting remembers, oldest dropped.
    "ATOM_OFFLOAD_MISS_ACCOUNTING_CHUNKS": lambda: _nonnegative_int_env(
        "ATOM_OFFLOAD_MISS_ACCOUNTING_CHUNKS", 4_000_000
    ),
    # lmcache_mp sends tier lookups for the head of the waiting queue ahead of
    # admission; this is how many waiting requests per scheduling pass.
    "OFFLOAD_ASYNC_LOOKUP_DEPTH": lambda: _nonnegative_int_env(
        "OFFLOAD_ASYNC_LOOKUP_DEPTH", 16
    ),
    # How long admission may pass over a request whose async lookup has not
    # answered; after it `lmcache_mp` waits for the answer and the Mooncake
    # Store admits the request without one.
    "OFFLOAD_LOOKUP_DEFER_S": lambda: _finite_float_env(
        "OFFLOAD_LOOKUP_DEFER_S", 2.0, allow_zero=True
    ),
    # lmcache_mp: a scheduler-process thread sends and advances tier lookups
    # as requests arrive, instead of only when the scheduler runs a pass.
    "OFFLOAD_MP_LOOKUP_THREAD": lambda: _flag_env("OFFLOAD_MP_LOOKUP_THREAD"),
    # Lookups that thread keeps in flight or answered but not yet consumed.
    # Each answered one holds tier read locks until it is consumed.
    "OFFLOAD_MP_LOOKUP_WINDOW": lambda: max(
        1, _int_env_or_default("OFFLOAD_MP_LOOKUP_WINDOW", 64)
    ),
    # lmcache_mp: TP workers submit transfers from a thread instead of the
    # forward thread, fenced by reused producer events.
    "OFFLOAD_MP_TRANSFER_THREAD": lambda: _flag_env("OFFLOAD_MP_TRANSFER_THREAD"),
    # lmcache_mp: a prefill chunk's save is emitted in the step that computes
    # it and submitted once that step's forward has finished, instead of at the
    # next step.
    "OFFLOAD_MP_SAVE_SAME_STEP": lambda: _flag_env("OFFLOAD_MP_SAVE_SAME_STEP"),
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
    # LMCache's own chunk size, as the connector configures LMCache with it.
    # Read on the ATOM side only by `prefix_spread` and `share_cache`, which
    # predict loads with it and check it against an LMCache MP server's chunk
    # at registration.
    "LMCACHE_CHUNK_SIZE": lambda: _int_env("LMCACHE_CHUNK_SIZE", 256),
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
# MASTER_ADDR, MASTER_PORT        — PyTorch distributed; set in process_env.py
# AITER_LOG_LEVEL                 — AITER library log verbosity
# AITER_QUICK_REDUCE_QUANTIZATION — AITER; set conditionally in process_env.py
# TORCHINDUCTOR_CACHE_DIR         — PyTorch Inductor; set in process_env.py
# TRITON_CACHE_DIR                — Triton compiler; set in process_env.py
# HF_TOKEN                        — HuggingFace Hub auth token
# HF_HUB_ENABLE_HF_TRANSFER      — HuggingFace fast transfers
# NCCL_DEBUG, NCCL_TIMEOUT        — NCCL diagnostics
# FLA_COMPILER_MODE, FLA_CI_ENV,
#   FLA_GDN_FIX_BT, FLA_USE_CUDA_GRAPH,
#   FLA_TRIL_PRECISION             — FLA ops library
# VLLM_PP_LAYER_PARTITION         — vLLM legacy (still active in models/utils.py);
#                                   wins over ATOM_PP_LAYER_PARTITION
# VLLM_USE_MODELSCOPE             — vLLM legacy (benchmarks)
# LMCACHE_EC_PIN_TIMEOUT_SEC      — LMCache library's own source-pin timeout;
#                                   read in kv_transfer/offload/_offload_common.py
#                                   (offload_save_abandon_timeout_s) to derive the
#                                   engine's save-abandon window from it, so the
#                                   two stay ordered. The scheduler never reads the
#                                   env itself -- it asks the connector, via
#                                   save_abandon_timeout_s. ATOM does not own the
#                                   knob, hence no default of its own here.
