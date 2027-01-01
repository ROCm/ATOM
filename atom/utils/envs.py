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


def _strict_flag_env(name: str, default: bool) -> bool:
    """``0`` or ``1`` (stripped; unset or empty reads as ``default``); anything
    else raises, so a typo fails the load instead of reading as either."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    if raw not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1, got {raw!r}")
    return raw == "1"


def _nf12_env() -> int:
    """0, 1 or 2 (stripped; unset or empty reads as 0); anything else raises."""
    raw = os.getenv("ATOM_STREAM_GEMM_NF12", "").strip() or "0"
    if raw not in ("0", "1", "2"):
        raise ValueError(f"ATOM_STREAM_GEMM_NF12 must be 0, 1 or 2, got {raw!r}")
    return int(raw)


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


def _non_negative_or_none(value: int | None) -> int | None:
    """A negative value clamps to 0; None stays None."""
    return None if value is None else max(0, value)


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


def _optional_nonnegative_int_env(name: str) -> int | None:
    """Unset or empty reads as None (the caller's default); negative or
    unparsable warns and also reads as None."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return None
    try:
        value = int(raw)
    except ValueError:
        value = -1
    if value < 0:
        logger.warning(
            "Invalid %s=%r: expected a nonnegative integer; using the default",
            name,
            raw,
        )
        return None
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
    "ATOM_DP_SESSION_PREFIX_OWNER_TOKENS": lambda: _nonnegative_int_env(
        "ATOM_DP_SESSION_PREFIX_OWNER_TOKENS", 0
    ),
    "ATOM_DP_SESSION_PREFIX_OWNER_MAX_EXTRA_REQS": lambda: _nonnegative_int_env(
        "ATOM_DP_SESSION_PREFIX_OWNER_MAX_EXTRA_REQS", 16
    ),
    "ATOM_PREFILL_SHORT_FIRST_ROWS": lambda: _nonnegative_int_env(
        "ATOM_PREFILL_SHORT_FIRST_ROWS", 0
    ),
    "ATOM_PREFILL_SHORT_FIRST_LONG_ROWS": lambda: _nonnegative_int_env(
        "ATOM_PREFILL_SHORT_FIRST_LONG_ROWS", 4096
    ),
    "ATOM_PREFILL_SHORT_FIRST_MAX_SKIPS": lambda: _nonnegative_int_env(
        "ATOM_PREFILL_SHORT_FIRST_MAX_SKIPS", 32
    ),
    # Prefill order on a server with a KV connector: the request with the fewest
    # tokens left first, less this many for every second it has waited. Unset: off.
    "ATOM_PREFILL_SHORTEST_FIRST_CREDIT": lambda: (
        _finite_float_env("ATOM_PREFILL_SHORTEST_FIRST_CREDIT", 0.0, allow_zero=True)
        if os.getenv("ATOM_PREFILL_SHORTEST_FIRST_CREDIT")
        else None
    ),
    # With it: a request that has waited longer than this many seconds goes before
    # every request that has not, the oldest first, so no prompt waits past it for
    # shorter ones. Unset: no bound.
    "ATOM_PREFILL_SHORTEST_FIRST_MAX_WAIT_S": lambda: (
        _finite_float_env(
            "ATOM_PREFILL_SHORTEST_FIRST_MAX_WAIT_S", 0.0, allow_zero=False
        )
        if os.getenv("ATOM_PREFILL_SHORTEST_FIRST_MAX_WAIT_S")
        else None
    ),
    # With the bound: the requests past it take at most this many new tokens of a pass
    # together while another request is ready to compute, and the load-ahead gate
    # counts them as this many together. 0: off, they take the whole pass.
    "ATOM_PREFILL_AGED_SHARE_TOKENS": lambda: _nonnegative_int_env(
        "ATOM_PREFILL_AGED_SHARE_TOKENS", 0
    ),
    # With the credit: the prompts in progress that do not finish in a pass compete
    # with the waiting requests by their key, after the last pieces. 0: they go first.
    "ATOM_PREFILL_ORDER_REMAINDERS": lambda: os.getenv(
        "ATOM_PREFILL_ORDER_REMAINDERS", "0"
    ).lower()
    in {"1", "true", "yes", "on"},
    # With it: a waiting request's tier load starts once less than this many tokens of
    # prefill go before it, on an answer of the tier not older than the seconds below.
    # 0: as soon as its lookup answers.
    "ATOM_PREFILL_LOAD_AHEAD_TOKENS": lambda: _nonnegative_int_env(
        "ATOM_PREFILL_LOAD_AHEAD_TOKENS", 0
    ),
    "ATOM_PREFILL_LOOKUP_STALE_S": lambda: _finite_float_env(
        "ATOM_PREFILL_LOOKUP_STALE_S", 2.0, allow_zero=True
    ),
    # Optional standalone OpenTelemetry tracing (read once per process).
    "ATOM_ENABLE_OTEL_TRACE": lambda: os.getenv("ATOM_ENABLE_OTEL_TRACE", "0").lower()
    in {"1", "true"},
    # Opt-in gate for in-place CUDA graph recapture: exposes HTTP POST /recapture
    # (404 when off) and switches custom all-reduce to copy-in before first capture.
    "ATOM_ENABLE_RECAPTURE": lambda: os.getenv("ATOM_ENABLE_RECAPTURE", "0").lower()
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
    # failure, unless every failed producer rank reported it never started
    # writing (Mooncake); a Mooncake prefill keeps a landing slot whose write failed out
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
    # Mooncake P/D consumer: at most this many producer ranks write into this
    # decode rank at once, over all its receives (0 = no limit). A receive sends
    # its write request to every pipeline stage together, so PP8 is 8 senders
    # into one NIC port, and under expert parallelism over nodes the instance's
    # expert exchange shares that port. With 1 the stages take turns; set
    # MC_NUM_QP_PER_EP=1 on both sides with it (Mooncake's default is 2). The
    # turn ends on the stage's write-done. A chunked receive
    # (early handoff, the router's default for a decode without DCP) takes no
    # turn unless ATOM_PD_RECV_CHUNKED_TURN_MS gives it short ones. In every mode
    # MC_NUM_QP_PER_EP x MC_MAX_WR (64 KB each) on the producer bounds the bytes a
    # stage has in flight.
    "ATOM_PD_RECV_STAGE_LIMIT": lambda: int(os.getenv("ATOM_PD_RECV_STAGE_LIMIT", "0")),
    # Under that limit, the milliseconds after which a stage of a chunked receive lets
    # the next one be asked, if it has not reported by then; 0: a chunked receive asks
    # every stage at once, whatever the limit.
    "ATOM_PD_RECV_CHUNKED_TURN_MS": lambda: float(
        os.getenv("ATOM_PD_RECV_CHUNKED_TURN_MS", "0")
    ),
    # Mooncake P/D decode: score the DSA index in FP4 (--index-cache-dtype fp4
    # --index-cache-layout mfma) although the prefill keeps and sends it in FP8.
    # A request's FP8 index pages land in a pool of ATOM_PD_INDEX_LANDING_TOKENS
    # tokens, held back from the KV budget (never below --max-model-len, 0 = just
    # that), and one kernel converts them once every producer rank has reported.
    # A receive the pool has no room for is asked for when an earlier one is done.
    "ATOM_PD_INDEX_FP4": lambda: _flag_env("ATOM_PD_INDEX_FP4", "0"),
    "ATOM_PD_INDEX_LANDING_TOKENS": lambda: int(
        os.getenv("ATOM_PD_INDEX_LANDING_TOKENS", "0")
    ),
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
    # With ATOM_PD_EARLY_HANDOFF: a request is handed over from the pass on that ends its
    # prompt, not from its first one; until then P treats it as one without early handoff.
    # P answers once at most this many passes are in front of that pass in the pipeline
    # (0: once it is the next to come out; at least ATOM_PP_MAX_INFLIGHT: when it is
    # scheduled). Every pipeline stage then ends its part of the transfer by itself, right
    # behind that pass on its own GPU, and the last one adds the first token. Unset
    # (default): answer with the first pass; every stage's part ends with the head's
    # metadata for the finished request.
    "ATOM_PD_EARLY_HANDOFF_LAST_PASS": lambda: _optional_int_env(
        "ATOM_PD_EARLY_HANDOFF_LAST_PASS", min_value=0
    ),
    # P/D producer (`kv_producer`, PP=1) whose attention keeps recurrent state
    # (Kimi-K3, GDN hybrids, DeepSeek-V4.1 CSA2): 1 = defer output like every
    # other role, holding each handoff request's T0 in flight instead of
    # decoding it (`defers_output`, `Scheduler._inflight_token_block`).
    # Default 0 = such a producer runs undeferred. Paged producers always
    # defer; PP and --enable-dwdp never do (ignored there).
    "ATOM_PD_PRODUCER_DEFER_OUTPUT": lambda: _flag_env(
        "ATOM_PD_PRODUCER_DEFER_OUTPUT", "0"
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
    # Floor each prompt-end state checkpoint (the anchor the next turn resumes
    # from) onto the offload tier's chunk grid, as the joint load does. The
    # LMCache MP native-state tier stores a boundary only on that grid, so an
    # off-grid anchor never reaches the CPU tier. Off by default.
    "ATOM_SCHED_ANCHOR_TIER_CHUNK": lambda: _flag_env(
        "ATOM_SCHED_ANCHOR_TIER_CHUNK", "0"
    ),
    # LMCache MP native-state saves for a request that finishes while its
    # on-grid prompt-end image is already being stored (a max_tokens=1 request
    # whose finish lands a step after its prefill): keep the save open until
    # the image lands. An image not yet begun does not count. Off by default.
    "ATOM_SCHED_SAVE_PENDING_CKPT": lambda: _flag_env(
        "ATOM_SCHED_SAVE_PENDING_CKPT", "0"
    ),
    # Queue-aware eviction (off by default): a free cached KV block or a PAGE
    # state checkpoint whose hash is in a waiting request's prompt chain is spent only
    # after every other evictable one, and then from the request furthest back
    # in the queue first (a checkpoint store's many-block take can still reach
    # claimed blocks while an unclaimed image survives, as on main). Under FIFO
    # admission plain LRU evicts the queue head's prefix first -- it was
    # released longest ago -- which is exactly the one needed next. Order only:
    # nothing is pinned, so admission fit is unchanged.
    "ATOM_SCHED_RETAIN_WAITING_PREFIX": lambda: _flag_env(
        "ATOM_SCHED_RETAIN_WAITING_PREFIX", "0"
    ),
    # Release an earlier turn's PAGE prompt-end anchor once a deeper image on
    # the same prompt chain is READY, instead of keeping it until the LRU
    # reaches it. Rungs and decode images are kept. Off by default.
    "ATOM_SCHED_DROP_SUPERSEDED_CKPT": lambda: _flag_env(
        "ATOM_SCHED_DROP_SUPERSEDED_CKPT", "0"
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
    # The CPU offload budget's split over PP stages, one number a stage in any
    # unit (`scale_cpu_size_for_pp`); unset: by layer count. A load needs every
    # stage's part, so the first stage to run full sets what all of them keep:
    # give each its bytes a session, KV and state image together.
    "ATOM_OFFLOAD_PP_SHARES": lambda: tuple(
        float(share)
        for share in os.getenv("ATOM_OFFLOAD_PP_SHARES", "").split(",")
        if share.strip()
    ),
    # JSON object for that connector's kv_connector_extra_config, e.g.
    # {"lmcache.chunk_size": 256}, {"lmcache.mp.port": 5556} or
    # {"mooncake_store.master": "10.0.0.1:26051", ...}.
    "ATOM_KV_OFFLOAD_EXTRA_CONFIG": lambda: os.getenv(
        "ATOM_KV_OFFLOAD_EXTRA_CONFIG", ""
    ),
    "ATOM_STORE_SAVE_BATCH_CHUNKS": lambda: _int_env("ATOM_STORE_SAVE_BATCH_CHUNKS", 0),
    # Opt-in: the in-place packs of a KV-store save run on a stream of the save
    # thread's own instead of the forward's, once their pass is done, and do not
    # wait for the passes launched since; the staging tables of saves and loads are
    # uploaded on a stream of their own as well. Not where the forward runs kernels
    # that need every CU at once (persistent ones: MiniMax-M3's and DeepSeek-V4.1's
    # mono decode).
    "ATOM_STORE_SAVE_SIDE_STREAM": lambda: _flag_env("ATOM_STORE_SAVE_SIDE_STREAM"),
    # Opt-in, Mooncake Store only: the in-place unpacks of KV loads run on a stream
    # of their own instead of the forward's, and wait for the passes launched before
    # that use a block they write, not for all of them
    # (`ModelRunner.track_kv_blocks`). Refused at start where that cannot be told or
    # where the server may decode with persistent kernels
    # (`mooncake_store.config.check_load_side_stream`).
    "ATOM_STORE_LOAD_SIDE_STREAM": lambda: _flag_env("ATOM_STORE_LOAD_SIDE_STREAM"),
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
    # or TP group spans nodes, in seconds.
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
    # --enable-dwdp: after mapping the peers' expert slices, stage every layer
    # once and check each block against its owner's, the shared tail too (byte
    # sums), before serving.
    "ATOM_DWDP_VERIFY": lambda: os.getenv("ATOM_DWDP_VERIFY", "0") == "1",
    # --enable-dwdp: time the compute stream's waits on the expert copies and
    # log them every 50 forwards (two events per MoE layer run).
    "ATOM_DWDP_STATS": lambda: os.getenv("ATOM_DWDP_STATS", "0") == "1",
    # --enable-dwdp without a P/D kv_producer role: aggregated serving, where
    # every decode step pulls every peer's experts. Off: DWDP is for prefill.
    "ATOM_DWDP_AGGREGATED": lambda: os.getenv("ATOM_DWDP_AGGREGATED", "0") == "1",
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
    # SGLang plugin, HIP EAGLE: skip SGLang's automatic rejection sampling, so
    # requests that ask for temperature/top-p are verified greedily. Restart
    # required; installs only on the plugin's supported SGLang versions.
    "ATOM_SGLANG_DISABLE_REJECTION_SAMPLING": lambda: _flag_env(
        "ATOM_SGLANG_DISABLE_REJECTION_SAMPLING"
    ),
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
    # tests/gpu/test_mxfp4_triton_moe_decode.py runs both real preps and compares.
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
    # Kimi-K3 with EP MegaMoE and one DP rank under TP attention: every MegaMoE call
    # comes from the model's MoE row tail, where a rank hands over its own rows
    # (`MegaFusedExperts`' ``local_rows``). Any other call raises: the ranks would
    # hold the same rows, and the TP reduction would add their sums once a rank.
    # Off by default.
    "ATOM_MEGA_ROW_TAIL": lambda: os.getenv("ATOM_MEGA_ROW_TAIL", "0") == "1",
    # Free the raw MXFP4 weight scales once MegaMoE has built its own copies, as it
    # frees the raw weights. Off by default.
    "ATOM_MEGA_FREE_RAW_SCALES": lambda: (
        os.getenv("ATOM_MEGA_FREE_RAW_SCALES", "0") == "1"
    ),
    # Activation x weight format of the MegaMoE (--moe-backend mega) routed
    # experts: auto (the checkpoint's declared expert activation quant: a4w4
    # for MXFP4 activations, else a8w4), a8w4 (MXFP8 activations)
    # or a4w4 (MXFP4 activations). An explicit a8w4 / a4w4 applies to the
    # target model's layers only: a speculative draft's (MTP / DSpark) MoE
    # layers keep the auto format. The MXFP4 expert weights and their MegaMoE
    # layout are the same for every value.
    "ATOM_MEGA_MOE_QUANT": lambda: os.getenv("ATOM_MEGA_MOE_QUANT", "auto")
    .strip()
    .lower(),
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
    # Mooncake Store state tier: retire the state image a request resumed from
    # once the newer image it left is fresh in the Store, and have every holder
    # remove it (non-force). An image more than one of this engine's requests
    # resumed from (HBM restores plus Store loads) is a shared prefix and
    # stays. For a namespace one engine owns: off with more than one DP rank;
    # servers of one model and layout on one Store master share it undetected.
    # Off by default.
    "ATOM_STORE_STATE_DROP_SUPERSEDED": lambda: (
        os.getenv("ATOM_STORE_STATE_DROP_SUPERSEDED", "0") == "1"
    ),
    # Smallest gap, in tokens, a demand checkpoint is placed for: how much
    # further the KV reached than the state the hit could resume from. A rung
    # costs a chunk cut and an image whatever it saves, and on the AgentX trace
    # the gaps are bimodal -- one block, or a whole forked context -- so a
    # threshold keeps the reuse without the writes (docs/environment_variables.md
    # has the counts). 0 places every demand, as before. Above 0 the KV a CPU
    # tier holds counts as reached too, not only HBM's.
    "ATOM_STATE_CHECKPOINT_DEMAND_MIN_TOKENS": lambda: max(
        0, int(os.getenv("ATOM_STATE_CHECKPOINT_DEMAND_MIN_TOKENS", "0"))
    ),
    # The interval ladder (--state-checkpoint-interval-tokens > 0) places rungs only
    # on a prompt of which at least this many tokens are computed here. A prompt
    # that resumes near its end adds a rung nobody branches from; one computed
    # from far back is the first of a family (sub-agents, side calls) that share
    # its head. 0: every prompt, as before.
    "ATOM_STATE_CHECKPOINT_LADDER_MIN_NEW_TOKENS": lambda: max(
        0, int(os.getenv("ATOM_STATE_CHECKPOINT_LADDER_MIN_NEW_TOKENS", "0"))
    ),
    # Most interval rungs a prompt keeps, those nearest its end; 0: no bound. A long
    # first context otherwise stores an image every interval of its whole length,
    # and what branches from it branches near its end.
    "ATOM_STATE_CHECKPOINT_LADDER_MAX_RUNGS": lambda: max(
        0, int(os.getenv("ATOM_STATE_CHECKPOINT_LADDER_MAX_RUNGS", "0"))
    ),
    # Whether generation keeps ladder images too, one an interval past the last
    # image. Traffic whose next turn repeats another answer never uses one.
    "ATOM_STATE_CHECKPOINT_LADDER_DECODE": lambda: _flag_env(
        "ATOM_STATE_CHECKPOINT_LADDER_DECODE", "1"
    ),
    # Mooncake Store state tier: seconds a state image counts as held after it was
    # last stored, loaded or found. An admission that needs one longer unseen waits
    # up to OFFLOAD_LOOKUP_DEFER_S for the workers' word on it, which under pipeline
    # parallelism comes back behind every pass in flight. A longer window trades
    # those waits for a load that misses now and then and is recomputed.
    "ATOM_STATE_TIER_VERIFIED_S": lambda: float(
        os.getenv("ATOM_STATE_TIER_VERIFIED_S", "5")
    ),
    # Mooncake Store state tier: keep the fp32 parts of a state image as fp16, about
    # half its bytes; HBM keeps fp32. Off by default.
    "ATOM_STATE_TIER_FP16": lambda: _flag_env("ATOM_STATE_TIER_FP16"),
    # Mooncake Store state tier: seconds after which a state image a conversation has
    # moved past is removed; negative: never, eviction finds it in the tier's own
    # time. Another rule for the images ATOM_STORE_STATE_DROP_SUPERSEDED retires: set
    # one of the two.
    "ATOM_STATE_TIER_DROP_SUPERSEDED_S": lambda: float(
        os.getenv("ATOM_STATE_TIER_DROP_SUPERSEDED_S", "-1")
    ),
    # With it: no lookup asks for (and so leases) an image the conversation has moved
    # past, and a part of one the Store refuses to remove is asked for again this many
    # seconds later, a few times at most, never forced. Longer than the Store's read
    # lease (10 s by default). Negative: refused parts are left to eviction.
    "ATOM_STATE_TIER_DROP_RETRY_S": lambda: float(
        os.getenv("ATOM_STATE_TIER_DROP_RETRY_S", "-1")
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
    # A PAGE state image at each prompt's exact end as well, so that a prompt which
    # goes on from there computes nothing twice; without it the next turn resumes at
    # the last hash block's end (docs/environment_variables.md).
    "ATOM_STATE_CHECKPOINT_PROMPT_END": lambda: _flag_env(
        "ATOM_STATE_CHECKPOINT_PROMPT_END", "0"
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
    # Set to 1 to read Qwen GDN state checkpoints out of the chunk kernel's
    # interior states instead of cutting prefill chunks onto them, on both the
    # PAGE and the fork-slot path; see `StateCache.publish_midstep`. Qwen3.8's
    # PLE layer writes its windows at the same positions.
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
    # of the decode and prefill planes (packed FP8 prefill rows, or with an FP4
    # index cache at DCP 1 a step's rows at max_model_len); a lower budget adds
    # launches.
    "ATOM_SPARSE_INDEXER_LOGITS_BUDGET_MB": lambda: int(
        os.getenv("ATOM_SPARSE_INDEXER_LOGITS_BUDGET_MB", "2048")
    ),
    # Rows from which a Kimi KDA layer runs its fused input projection as two
    # GEMMs, q|k|v|g and the narrow b|f_a, instead of one whose width ends in a
    # part-filled tile. 0: always one. Needs tuned rows for the wide width
    # (TP1: N 49152).
    "ATOM_KDA_INPROJ_SPLIT_ROWS": lambda: int(
        os.getenv("ATOM_KDA_INPROJ_SPLIT_ROWS", "0")
    ),
    # Index top-k by aiter's sampled kernels, which read a row of logits once
    # where the one-block radix kernel reads it once a pass. FP8 prefill rows at
    # DCP 1: each band of logits is packed with one row stride for it. Paged
    # rows (decode): the band as it is. Bands it does not serve, and TP > 1
    # (stable order), keep the radix kernel.
    "ATOM_INDEX_TOPK_SAMPLED": lambda: (
        os.getenv("ATOM_INDEX_TOPK_SAMPLED", "0") == "1"
    ),
    # Decode's index top-k by the length-aware kernels of an aiter that has them
    # (model_ops/indexer/topk_bylen.py): exact, two launches a layer instead of
    # five. Before ATOM_INDEX_TOPK_SAMPLED, which keeps the bands it does not take.
    "ATOM_INDEX_TOPK_BYLEN": lambda: os.getenv("ATOM_INDEX_TOPK_BYLEN", "0") == "1",
    # Once the engine is built (after graph capture), cap torch's caching
    # allocator so the device keeps this many GiB free beside what lives
    # outside torch (RCCL, ROCr scratch, HIP graphs): past the cap the
    # allocator frees its unused blocks and retries, instead of growing its
    # cache to the device's end. 0 (default): no cap. Changes the memory
    # policy (atom/utils/torch_reserved_cap.py). Applied after ATOM's CUDA-graph
    # capture, or after an eager server's cache warm-up: not in plugin mode.
    "ATOM_TORCH_CAP_HEADROOM_GIB": lambda: float(
        os.getenv("ATOM_TORCH_CAP_HEADROOM_GIB", "0")
    ),
    # Under that cap, how far below it an eager server gives its unused cache back
    # between two forwards, before the allocator has to in the middle of one. 0: never.
    "ATOM_TORCH_CAP_EARLY_GIB": lambda: float(
        os.getenv("ATOM_TORCH_CAP_EARLY_GIB", "2.5")
    ),
    # An eager server's cap as a number of GiB, in place of the headroom: it needs no
    # reading of the device's free memory, which can come out larger than the device
    # beside a large host pool. 0 (default): off.
    "ATOM_TORCH_CAP_GIB": lambda: float(os.getenv("ATOM_TORCH_CAP_GIB", "0")),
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
    # DCP prefill, FP4 index cache in the MFMA layout: stage the gathered index
    # keys in two kernels (pack this rank's rows; write every staged byte from
    # its gathered row, zero for a page's tail) instead of the gather + cat,
    # index_select, zero fills and index_put. Bit-identical. Off by default.
    "ATOM_DCP_FP4_INDEX_STAGE_FUSED": lambda: _flag_env(
        "ATOM_DCP_FP4_INDEX_STAGE_FUSED", "0"
    ),
    # Row-parallel DSA prefill under DCP (atom/model_ops/dsa_row_parallel.py):
    # a sparse prefill step of at least 4096 new tokens splits its rows across
    # the DCP group: each rank scores and attends its rows with all the
    # group's heads over the step's gathered KV (the "kv" transport's, within
    # ATOM_DCP_SPARSE_PREFILL_KV_MAX_TOKENS), and one all-to-all hands each
    # rank its heads back. Off by default. Changes numerics against the "q"
    # transport: one softmax a row, as the "kv" transport.
    "ATOM_DSA_ROW_PARALLEL_PREFILL": lambda: (
        os.getenv("ATOM_DSA_ROW_PARALLEL_PREFILL", "0") == "1"
    ),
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
    # DCP prefill over an FP4 index: build the per-key places the indexer's gather
    # in the layer reads and writes by when a layer first gathers, not in every
    # step's preparation, where a step whose keys travel another way waits for
    # them. Same values. Off by default: built every step.
    "ATOM_DCP_LAZY_INDEX_GATHER": lambda: _flag_env("ATOM_DCP_LAZY_INDEX_GATHER", "0"),
    # `upload_numpy`: a pinned block for every size, not only past the pageable
    # limit. A runtime may let smaller pageable copies wait for the work queued on
    # the stream as well; a step prepared behind a running one then waits for it
    # here. Same bytes. Off by default.
    "ATOM_H2D_PINNED_UPLOADS": lambda: _flag_env("ATOM_H2D_PINNED_UPLOADS", "0"),
    # DSA MTP verify decode: skip the step's dense persistent MLA plan when no
    # layer decodes off it (no dense MLA layer in the target, nor in a drafter
    # that decodes under the target's metadata). Off by default.
    "ATOM_MLA_SKIP_UNREAD_DENSE_PLAN": lambda: _flag_env(
        "ATOM_MLA_SKIP_UNREAD_DENSE_PLAN", "0"
    ),
    # DSA MTP verify decode under DCP: keep the target's native per-token MLA
    # template in its buffers while the step's geometry repeats, instead of
    # planning it again; the layers rewrite only its items' KV ranges.
    # Bit-identical. Off by default: planned every step.
    "ATOM_MLA_SPARSE_MTP_PLAN_REUSE": lambda: _flag_env(
        "ATOM_MLA_SPARSE_MTP_PLAN_REUSE", "0"
    ),
    # DSA MTP verify decode under DCP: skip the step's `kv_indices` when no layer
    # reads them (every MLA layer of the target sparse, a block drafter or none),
    # and keep the indexer's per-token block-table rows while the block table
    # stays the same. Off by default: both built every step.
    "ATOM_MLA_SKIP_UNREAD_VERIFY_INDICES": lambda: _flag_env(
        "ATOM_MLA_SKIP_UNREAD_VERIFY_INDICES", "0"
    ),
    # DCP sparse prefill, "q" transport: use the non-persistent fp8 gqa64 MLA
    # kernel, which needs no work metadata; a "kv" step runs the dcp=1 kernel
    # and its plan regardless. On by default; needs an aiter with ROCm/aiter#6132.
    "ATOM_DCP_SPARSE_PREFILL_NONPS": lambda: (
        os.getenv("ATOM_DCP_SPARSE_PREFILL_NONPS", "1") == "1"
    ),
    # DSA models under DCP: a decode step on the whole-row sparse template plans
    # each query row as heads // 16 rows of 16 heads, so a small batch spreads
    # over that many times the CUs. Changes accumulation order. Off by default.
    "ATOM_MLA_DCP_DECODE_HEAD_SPLIT": lambda: _flag_env(
        "ATOM_MLA_DCP_DECODE_HEAD_SPLIT", "0"
    ),
    # DSA models under DCP on gfx950 at 96/128 gathered heads: the fewest decode
    # rows from which an FP8 step takes the whole-row sparse template. 16 by
    # default (ROCm/ATOM#3622); Kimi-K3.1's recipe sets 1 (measured there only).
    "ATOM_MLA_DCP_DECODE_TEMPLATE_MIN_ROWS_FP8": lambda: (
        _optional_int_env("ATOM_MLA_DCP_DECODE_TEMPLATE_MIN_ROWS_FP8", min_value=1)
        or 16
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
    # MiniMax-M3 sequence-parallel prefill (atom/models/minimax_m3/sp_prefill.py),
    # in ATOM's own engine (not the vLLM / SGLang plugins) under pure TP only (no
    # PP / DP / PCP): from ATOM_M3_SP_MIN_TOKENS tokens (each TBO micro-batch from
    # ATOM_M3_SP_MIN_UBATCH_TOKENS) the residual stream is sharded by tokens and
    # the two per-layer TP all-reduces become an all-to-all + reduce-scatter and
    # gathers. Costs an unsharded o_proj (~3.1 GB per rank at TP4).
    "ATOM_M3_SP_PREFILL": lambda: os.getenv("ATOM_M3_SP_PREFILL", "0") == "1",
    "ATOM_M3_SP_MIN_TOKENS": lambda: int(os.getenv("ATOM_M3_SP_MIN_TOKENS", "4096")),
    "ATOM_M3_SP_MIN_UBATCH_TOKENS": lambda: int(
        os.getenv("ATOM_M3_SP_MIN_UBATCH_TOKENS", "8192")
    ),
    # SP MoE layers: gather MXFP4 codes + routing and run aiter's FlyDSL MXFP4
    # prefill chain where it supports the layer (0: gather bf16 rows and call the
    # layer).
    "ATOM_M3_SP_FLYDSL_MOE": lambda: os.getenv("ATOM_M3_SP_FLYDSL_MOE", "1") == "1",
    # TP MegaMoE + ATOM_M3_SP_PREFILL: an SP step that is also a TBO step runs
    # SP prefill's own MoE path ("native") or MegaMoE, each launch exclusive.
    "ATOM_M3_SP_MEGA_MOE_TBO": lambda: os.getenv("ATOM_M3_SP_MEGA_MOE_TBO", "native"),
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
    # The widest verify step (rows) the shared mono LM head takes, in place of the measured
    # crossovers of atom/mono/lm_head/serves.py; 0: none, ATOM's picks take every step.
    # Unset: those crossovers, no cap where none was measured.
    "ATOM_MONO_LM_HEAD_MAX_ROWS": lambda: _optional_nonnegative_int_env(
        "ATOM_MONO_LM_HEAD_MAX_ROWS"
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
    # Kimi-K3 mono: on each full-attention (MLA) layer that runs K2, the v-up
    # BMM, g_proj, sigmoid and mul become K2's first stage (kernels/stages/
    # mla_post.py) instead of four kernels between the MLA decode and K2. Needs
    # g_proj and kv_b_proj in the FP8 online quant (they are in the recipe).
    # Not bit-identical to the four kernels (GEMM summation order). On by
    # default; 0 turns it off. Anything but 0 / 1 raises.
    "ATOM_MONO_MLA_POST": lambda: _strict_flag_env("ATOM_MONO_MLA_POST", True),
    # Kimi-K3 mono: the NEXT MLA layer's prep as tail stages of the preceding
    # layer's K2 (kernels/stages/mla_prep.py: the attention seam + per-token
    # FP8 quant (P0) and the fused q_a / kv_a projection (P1);
    # kernels/stages/mla_prep_qkv.py: its two RMSNorms (P2), q_b, the absorb
    # BMM, rope and the FP8 KV-cache write (P3 .. P5)). Not bit-identical
    # (row-reduction / GEMM order). On by default; 0 turns it off. Anything but
    # 0 / 1 raises.
    "ATOM_MONO_MLA_PREP": lambda: _strict_flag_env("ATOM_MONO_MLA_PREP", True),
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
    # Fold KV RoPE and quantization into the dual norm for fused A8W4.
    "ATOM_DSV41_A8W4_NORM_ROPE": lambda: _flag_env("ATOM_DSV41_A8W4_NORM_ROPE", "1"),
    # DeepSeek-V4.1 mono decode's high-interactivity (hi) monokernels (the
    # `mono/hi` package, imported only with this on): on the decode steps it
    # serves, every decoder layer, the verify head, the DSpark draft and the
    # round's glue run the hi programs (atom/models/deepseek_v41/mono/hi_*.py).
    # "0" (default): off, ATOM's mono path; "1": on, for the deployment they
    # serve (MI355X, TP2 / TP4 / TP8, BF16 KV, DSpark, ...: `mono/hi_gate.py`;
    # at TP8 ATOM's own path starts on gfx950 through the shared expert's
    # in-place K pad, 288 -> 320, until ROCm/aiter#7967), any other an error
    # naming why not.
    "ATOM_DSV41_MONO_HI": lambda: os.getenv("ATOM_DSV41_MONO_HI", "0"),
    # The standalone FP4 indexer on ordinary gfx950 V4.1 decode: on by default
    # for TP2/4/8 and attention DP2/4/8 (DP selections stay local to each
    # attention rank); an installed HI and its per-step fallback keep their
    # indexer. Set 0 for the native indexer.
    "ATOM_DSV41_MONO_INDEXER": lambda: os.getenv("ATOM_DSV41_MONO_INDEXER", "1") == "1",
    # Token-bucket TR graphs for prefill (`atom/utils/region_graph.py`): the
    # comma-separated token counts to record. A prefill longer than the largest
    # runs eagerly; empty records none. Unset, a backend may record its own
    # (`prefill_token_graph_sizes`) instead. The default tops out at 3072 because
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
    # that replay the greedy block (no row samples q).
    # Under TP, "0" also turns off the sharded greedy block of both
    # DeepSeek-V4.1 and MiniMax-M3.1 (`_sharded_markov_sample` requires
    # `markov.fused_sample`): their greedy blocks all-gather the logits
    # instead of exchanging each position's (max, id), and on DeepSeek-V4.1
    # the sampled block gathers them too rather than keep the LM head sharded.
    "ATOM_DSPARK_FUSED_MARKOV_SAMPLE": lambda: (
        os.getenv("ATOM_DSPARK_FUSED_MARKOV_SAMPLE", "1") == "1"
    ),
    # MiniMax-M3.1's sharded greedy DSpark block (TP 4, up to 64 requests,
    # up to 8 positions, Markov rank 256) in one persistent launch per rank
    # (`dspark_markov_persistent`): the ranks push each position's packed
    # (max, id) words into each other's slots over HIP IPC instead of a launch
    # and an all-gather per position. The same ids. "0" keeps the per-position
    # launches. Read when the block buffers are built (eagerly, before capture).
    "ATOM_DSPARK_MARKOV_PERSISTENT": lambda: (
        os.getenv("ATOM_DSPARK_MARKOV_PERSISTENT", "1") == "1"
    ),
    # The part of a Kimi-K3.1 decode step outside its layers, with the released DSpark
    # draft at TP1 (model_ops/k31_tail, gfx950): the draft's K/V glue, its context
    # write and its window read in one launch each, the verify's picks in one, and no
    # MLA work plan that no layer reads. What it does not serve keeps today's launches.
    # Off by default.
    "ATOM_K31_TAIL": lambda: _flag_env("ATOM_K31_TAIL", "0"),
    # Lossless speculative sampling: the DSpark draft samples its block from q
    # and the verify accepts by the probability ratio (u * q < p). Off by
    # default; needs an aiter with ROCm/aiter#6954 under TP; where it arms,
    # ATOM_ENABLE_RELAXED_MTP is refused. See docs/model_ops_guide.md.
    "ATOM_SPEC_LOSSLESS_SAMPLING": lambda: _flag_env("ATOM_SPEC_LOSSLESS_SAMPLING"),
    # The most tokens a lossless TP draft position samples on every rank (the
    # replicated launch); unset: `REPLICATED_MAX_TOKENS` on gfx950, where it was
    # measured, 0 on any other GPU; 0: owner launches only.
    "ATOM_SPEC_LOSSLESS_REPLICATED_TOKENS": lambda: _optional_int_env(
        "ATOM_SPEC_LOSSLESS_REPLICATED_TOKENS", min_value=0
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
    # The same for Kimi-K3 / K3.1 (2.35 GB a rank in place of a TP-th of it): the
    # target's step and the DSpark block that shares the table lose an all-reduce each.
    "ATOM_KIMI_REPLICATE_VOCAB_EMBED": lambda: _flag_env(
        "ATOM_KIMI_REPLICATE_VOCAB_EMBED"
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
    # "fp32" | "bf16". Storage dtype of the k and u records of the KDA models;
    # unset: the model dtype. With ATOM_GDN_SSM_DTYPE=fp32, "fp32" makes every
    # stored byte of the recurrent state fp32.
    "ATOM_REPLAYSSM_RECORD_DTYPE": lambda: (
        os.getenv("ATOM_REPLAYSSM_RECORD_DTYPE", "").lower()
    ),
    # "auto" | "serial" | "ut" | "mm".  Resolved once per record pool
    # (`resolve_replayssm_route`): in native ATOM, "auto" takes the gfx950
    # matrix-product verify ("mm") on its measured shape (Qwen3.8 TP1: GDN,
    # 48 v-heads per rank, K = V = 128, 4-token window, fp32 checkpoint, BF16
    # records, 16-record ring); the SGLang plugin takes "mm" only when set to
    # "mm".  Elsewhere "auto" picks per step, the UT transform at windows >= 12
    # tokens (where it beats the serial kernel on gfx950) and serial below.
    "ATOM_REPLAYSSM_ROUTE": lambda: os.getenv("ATOM_REPLAYSSM_ROUTE", "auto").lower(),
    # Set to 1 to run the SGLang plugin's GDN verify under ReplaySSM (MTP
    # target-verify) conv, SiLU, q/k/v split and gating in one Triton launch
    # instead of two: causal_conv1d_update computes the gates in the conv
    # launch. Read when each GDN layer is built.
    "ATOM_SGLANG_REPLAYSSM_FUSED_FRONT": lambda: _flag_env(
        "ATOM_SGLANG_REPLAYSSM_FUSED_FRONT", "0"
    ),
    # Spec decode: write the linear-attention spec masks, query start loc and
    # accepted-count padding, and advance the ReplaySSM record cursor, in one
    # launch instead of six. Same values. Read at builder construction.
    "ATOM_GDN_FUSED_SPEC_TAIL": lambda: _flag_env("ATOM_GDN_FUSED_SPEC_TAIL"),
    # Kimi-K3 / K3.1, one request: a verify step is prepared before the host knows what
    # the verify before it accepted, and takes that count on the device
    # (`device_verdict`). Off by default; read at builder construction. _CHECK compares
    # every such step's metadata with the host's own values (a device wait a step).
    "ATOM_KIMI_DEVICE_VERDICT": lambda: _flag_env("ATOM_KIMI_DEVICE_VERDICT"),
    "ATOM_KIMI_DEVICE_VERDICT_CHECK": lambda: _flag_env(
        "ATOM_KIMI_DEVICE_VERDICT_CHECK"
    ),
    # A model that watches its own steps (`StepOverrideModel`) is handed the runner's
    # events behind a forward's staged inputs and behind its outputs, and sends what it
    # uploads for a step with the step's inputs (`stage_step`): it then needs no event of
    # its own on the compute stream. Off by default; read once at startup.
    "ATOM_STEP_OVERRIDE_EVENTS": lambda: _flag_env("ATOM_STEP_OVERRIDE_EVENTS"),
    # A verify step that takes its verdict on the device (ATOM_KIMI_DEVICE_VERDICT) is
    # staged on a stream of its own while the draft pass of the step before runs
    # (`side_staging`): its uploads and metadata launches leave the compute stream. Off
    # by default; read once at startup.
    "ATOM_STAGE_BESIDE_DRAFT": lambda: _flag_env("ATOM_STAGE_BESIDE_DRAFT"),
    # A verify step of a linear-attention + sparse MLA model (Kimi-K3.1): that launch,
    # taken with this alone too, also fills the token block tables; the accepted counts
    # go up with the step's metadata, and KV indices that no layer reads are not
    # generated. One launch for ten. Same values. Read at builder construction.
    "ATOM_DECODE_TAIL_ONE_LAUNCH": lambda: _flag_env("ATOM_DECODE_TAIL_ONE_LAUNCH"),
    # The scatter of a step's packed metadata reads the pinned arena over the bus itself:
    # one launch an upload, no copy to the device in front of it.
    "ATOM_UPLOAD_IN_PLACE": lambda: _flag_env("ATOM_UPLOAD_IN_PLACE"),
    # With ATOM_DECODE_TAIL_ONE_LAUNCH: that launch also tells the host that the step's
    # uploads are done, by a number in coherent host memory, in place of an event
    # between it and the decode graph. Pipeline parallel size 1.
    "ATOM_STAGING_DONE_WORD": lambda: _flag_env("ATOM_STAGING_DONE_WORD"),
    # A verify on a head's ids also writes each request's last emitted token, which the
    # runner otherwise gathers from the emitted ids in a launch of its own.
    "ATOM_VERIFY_NEXT_IDS": lambda: _flag_env("ATOM_VERIFY_NEXT_IDS"),
    # Deferred output with a drafter, pipeline parallel size 1: a verify's ids and counts
    # and a pass's drafts are stored into coherent host memory by a small launch on their
    # stream, in place of an event on it and copies on another. Vocabularies below 2^18.
    "ATOM_OUTPUTS_BY_WORDS": lambda: _flag_env("ATOM_OUTPUTS_BY_WORDS"),
    # Deferred output with a drafter: a step's accepted counts, which the next step's
    # preparation waits for, are copied to the host ahead of its ids, not behind them.
    "ATOM_SPEC_STATUS_FIRST": lambda: _flag_env("ATOM_SPEC_STATUS_FIRST"),
    # A linear-attention prefill's metadata is prepared without reading anything
    # back from the device: replay cursors are parked by a scatter minimum
    # instead of a masked index, checkpoint targets go up from pinned memory,
    # and the KDA kernel wrapper gets the sequence bounds from the host. Same
    # results. Off by default.
    "ATOM_GDN_PREFILL_NO_WAIT": lambda: _flag_env("ATOM_GDN_PREFILL_NO_WAIT", "0"),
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
    # How long the nodes of a TP group that spans nodes wait for each other at
    # startup: a remote node for the engine's endpoints, the engine for every
    # remote rank to subscribe to its broadcast queue, a rank on the
    # model-runner store. Process groups take ATOM_MULTINODE_PG_TIMEOUT_S.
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
    # Seconds between further freezes while serving, 0 = none: keeps the running
    # requests' token lists out of the collections (`gc_utils._start_refreeze`).
    "ATOM_GC_REFREEZE_S": lambda: float(os.getenv("ATOM_GC_REFREEZE_S", "0") or 0),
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
    # Write log lines on a thread of their own (`ThreadedConsoleHandler`), so that a
    # busy disk behind the log does not hold the thread that logs.
    "ATOM_LOG_THREAD": lambda: _flag_env("ATOM_LOG_THREAD"),
    # Mooncake P/D producer diagnostics (default off): log each block hand-over's
    # descriptor count, and one line per request and stage for a chunked send with
    # its parts (pending, executor queue, wait for chunks, event sync, writes,
    # hand-off wait, state write, notify), at INFO. Changes nothing it measures.
    "ATOM_PD_LOG_DESCRIPTORS": lambda: _flag_env("ATOM_PD_LOG_DESCRIPTORS"),
    # RTL (rocm-trace-lite) GPU kernel tracing. No Python code outside tests
    # consumes this value: it names the output directory that
    # .github/scripts/atom_test.sh passes to `rtl trace -o` when
    # ENABLE_RTL_PROFILER=1, and reads back when the server stops; an empty
    # value falls back to /app/rtl_traces there. Empty reads as unset here,
    # like the other directory knobs.
    "ATOM_RTL_TRACE_DIR": lambda: _optional_path_env("ATOM_RTL_TRACE_DIR"),
    # --- Model Loading ---
    # Weight cache (docs/weight_cache.md): off, server or daemon.
    "ATOM_PRELOAD": _preload_mode,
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
    # tokens, so they keep the fused HC FP8 quant (except the graph-captured
    # mixes ATOM_QWEN4_EXP_HC_MFMA covers); the MTP drafter (no fused quant)
    # follows this value alone. 0 disables.
    "ATOM_QWEN4_EXP_SP_MIN_TOKENS": lambda: _nonnegative_int_env(
        "ATOM_QWEN4_EXP_SP_MIN_TOKENS", 1024
    ),
    # Qwen3.8-Flash-Next under the SGLang plugin: run the sequence-parallel
    # reduce-scatters / all-gathers on the copy engines (mori CCO SDMA),
    # overlapped with the hyper-connections. gfx942 only; needs mori with CCO
    # SDMA, FlyDSL and aiter's SdmaComm (fallback: docs/environment_variables.md).
    "ATOM_QWEN4_EXP_SP_SDMA": lambda: _flag_env("ATOM_QWEN4_EXP_SP_SDMA", "0"),
    # Qwen3.8-Flash-Next on gfx950: target-model hyper-connection mixes of
    # 3..36 tokens in CUDA-graph forwards (capture buckets of at most 36 rows:
    # MTP 3 verify at batch <= 8 with the default capture sizes) take two
    # FlyDSL MFMA launches (`hc_mfma`) instead of five; eager forwards and the
    # SGLang / RTP-LLM plugins' graphs (no `in_hipgraph`) keep the five. 0
    # keeps the five-launch path everywhere.
    "ATOM_QWEN4_EXP_HC_MFMA": lambda: _flag_env("ATOM_QWEN4_EXP_HC_MFMA", "1"),
    # Use gluon pa decode for some models
    "ATOM_USE_GLUON_PA_DECODE": lambda: (
        os.getenv("ATOM_USE_GLUON_PA_DECODE", "0") == "1"
    ),
    # Extensions (`atom/extensions.py`, entry point group `atom.extensions`) loaded
    # into the model runners: a comma-separated allow-list of entry point names in load order, `*` or `all` for every installed
    # one; unset or empty loads nothing.
    "ATOM_EXTENSIONS": lambda: os.getenv("ATOM_EXTENSIONS", ""),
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
    # case — TP>1, DP off, prefill, ragged/draft rows, or a unified decode above
    # the mode's token bound (measured at warmup, ATOM_DP_LM_HEAD_MAX_TOKENS)
    # under "all2all" / "allgather" — falls back to the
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
    # Token threshold of the DP-sharded decode head under "all2all" /
    # "allgather": a unified decode whose DP-agreed running_tokens (tokens per
    # rank, MTP verify rows included) is above it runs the replicated full-vocab
    # GEMM on its own rows instead, with no collective. Sharding saves weight
    # reads, not FLOPs: every rank still multiplies sum(rows) x V/dp = rows x V,
    # so once that GEMM is no longer weight-read bound the hidden all-gather
    # and the logits exchange are pure overhead. Where that happens depends on
    # the machine (arch, DP size, intra- or inter-node collectives) and the
    # model's H and V, so unset (None) it is measured once at warmup, before
    # the memory profile and graph capture (`ParallelLMHead.calibrate_dp_head`):
    # the configured mode's sharded head against the replicated GEMM on the
    # loaded weight, at a ladder of tokens per rank up to the largest decode;
    # each point's time is the best round of the per-round maximum over the
    # DP ranks and, under context parallelism, the CP group, so every rank
    # picks the same bound: the last count before the sharded head first loses (0:
    # it loses at 1 token, so no decode shards). Rank 0 logs the table. A set
    # value overrides the measurement for both modes; 0 keeps every unified
    # decode sharded (the old behaviour), so a measured 0 is pinned with
    # ATOM_DP_LM_HEAD_MODE="default" instead. Negative or unparsable warns and
    # measures. "argmax" ignores it: its sampler takes ids, which the
    # replicated path does not produce. Read once at head init.
    "ATOM_DP_LM_HEAD_MAX_TOKENS": lambda: _optional_nonnegative_int_env(
        "ATOM_DP_LM_HEAD_MAX_TOKENS"
    ),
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
    # Deprecated vLLM-only alias; the common GDN policy owns its precedence.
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
    # Kimi-K3 at TP1 with experts that forbid the side stream (MegaMoE): run the
    # router, the latent down-projection and the shared gate_up as the one
    # merged BF16 GEMM the dual-stream path uses (N 16768 on Kimi-K3.1), through
    # the same opaque op. Needs a tuned row for that width at the decode row
    # counts: without one AITER falls back to an untuned kernel. Off by default.
    "ATOM_KIMI_K3_SINGLE_STREAM_FRONT_MERGE": lambda: (
        os.getenv("ATOM_KIMI_K3_SINGLE_STREAM_FRONT_MERGE", "0") == "1"
    ),
    # Kimi-K3's KDA decode / verify step under ReplaySSM (gfx950, bf16 projections,
    # fp32 state pool) in one FlyDSL launch from the in_proj output to o_proj's
    # input: conv, f_b_proj, gate, recurrence and output norm. The recurrence
    # multiplies the checkpoint with the step's keys and queries at once instead
    # of rebuilding the state and walking the tokens
    # (`atom.model_ops.fla_ops.kda_lowrank`). Set ATOM_REPLAYSSM_CACHE_LEN=24 with
    # it: a longer record cache pays here, unlike on the split path. A step it
    # does not fit takes the other paths. Off by default.
    "ATOM_KIMI_K3_KDA_LOWRANK": lambda: _flag_env("ATOM_KIMI_K3_KDA_LOWRANK", "0"),
    # Fuse into a per-rank replica on a layer EPLB does not place; on a layer
    # EPLB places it is fused as routed. Ignored on MegaMoE's MoRI dispatch
    # (MoRI v2 DP + EP, stage 1 not fused) without EPLB, where the shared MLP
    # stays separate: that dispatch gives wrong output for LOCAL_REPLICA rows
    # (ROCm/aiter#8734). Under a global EPLB the switch is not read, and a
    # layer EPLB does not place is refused on that dispatch.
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
    # MiniMax-M3.1 as a TP1 P/D prefill producer on gfx950: decoder layers on fused
    # kernels, same bits (atom/model_ops/minimax_m3/tp1_prefill.py). 0: generic.
    "ATOM_M3_TP1_PREFILL": lambda: _flag_env("ATOM_M3_TP1_PREFILL", "1"),
    # MiniMax-M3 `--moe-backend mega` on pure TP: the steps aiter serves that
    # way (`MegaMoeTP.small_ok`, 8-128 rows) run `MegaMoeTP.forward_small`,
    # TP-partial, all-reduced by the next layer's fused AR + RMSNorm, instead
    # of the MegaMoE kernel. "0": MegaMoE on every step.
    "ATOM_M3_TP_SMALL_MOE": lambda: os.getenv("ATOM_M3_TP_SMALL_MOE", "1") == "1",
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
    # Learn the EPLB placement from decode load too: on every real forward in
    # which the DP group ran tokens, every rank commits its expert load (an
    # idle rank a zero pass) and the schedule advances once. A P/D decode
    # instance never prefills, so without this it never rebalances. Needs the
    # DP group to be the EPLB migration group (DP attention + EP; refused at
    # EPLB init otherwise) and an all-to-all MoE backend (MoRI or RCCL; the DP
    # gather path is refused at start-up). Not supported under simulated DP
    # (dp_logical_size above the real DP size), which takes the gather path
    # whatever the backend when there is more than one real DP rank.
    # 0 (default) = prefill-only statistics.
    "ATOM_EPLB_DECODE_STATS": lambda: _flag_env("ATOM_EPLB_DECODE_STATS", "0"),
    # With ATOM_EPLB_DECODE_STATS: hold the schedule until the DP group has run
    # this many real scheduled tokens, then drop the load window and start.
    # 0 (default) = start at once.
    "ATOM_EPLB_DECODE_ARM_TOKENS": lambda: _int_env("ATOM_EPLB_DECODE_ARM_TOKENS", 0),
    # The same start point in forwards that ran real tokens; with both set the
    # first one reached starts the schedule. 0 (default) = off.
    "ATOM_EPLB_DECODE_ARM_FORWARDS": lambda: _int_env(
        "ATOM_EPLB_DECODE_ARM_FORWARDS", 0
    ),
    # With ATOM_EPLB_DECODE_STATS: a model that places only some MoE layers
    # (DeepSeek-V4.1 with decoder bounded replay places the layers before the
    # decoder) places every layer: on decode load every row runs every layer.
    # Ignored without decode statistics. 0 (default) = the model's own choice.
    "ATOM_EPLB_DECODER_LAYERS": lambda: _flag_env("ATOM_EPLB_DECODER_LAYERS", "0"),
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
    # Per-rank checksums of every model and drafter parameter and buffer,
    # written here on demand by POST /debug/state_checksum (the route answers
    # only while this is set). Empty disables.
    "ATOM_DIAG_DIR": lambda: os.getenv("ATOM_DIAG_DIR", ""),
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
    # DSA index scoring on gfx950: AITER's FlyDSL paged FP8 kernel instead of the
    # Triton one (at most 8 rows a request; an AITER whose kernel reads ATOM's
    # 144-byte index rows, its `supports_pages`, else the Triton one stays).
    # Same ids; off by default.
    "ATOM_INDEX_FP8_FLYDSL": lambda: os.getenv("ATOM_INDEX_FP8_FLYDSL", "0") == "1",
    # DSA index scoring of FP8 decode rows (at most 8 a request, 64 requests) on
    # model_ops/index_stream/decode.hip, before ATOM_INDEX_FP8_FLYDSL: each index
    # page is read once for all rows of its request, and the 256 CUs share the
    # pages by bytes, so uneven contexts cost no more than even ones. gfx950 with
    # 256 CUs. Logits within the rounding of AITER's; off by default.
    "ATOM_INDEX_FP8_STREAM": lambda: os.getenv("ATOM_INDEX_FP8_STREAM", "0") == "1",
    # The same for packed FP8 prefill bands (model_ops/index_stream/prefill.hip, 16
    # rows a workgroup, the keys through a ring in LDS), instead of AITER's
    # fp8_mqa_logits or the one of ATOM_K31_KERN_DIR: that one's logits bit for bit,
    # AITER's within the last bit. Off by default.
    "ATOM_INDEX_FP8_STREAM_PREFILL": lambda: (
        os.getenv("ATOM_INDEX_FP8_STREAM_PREFILL", "0") == "1"
    ),
    # Packed FP8 prefill rows scored and top-k'd without a plane of logits
    # (model_ops/index_stream/prefill_topk.hip): a threshold a row from a sample of
    # its keys, the few keys at or above it listed, the exact top-k of those; rows
    # the threshold fails are scored again. The logits compared are those of
    # ATOM_INDEX_FP8_STREAM_PREFILL, the ids an exact top-k's, in no order. Before
    # that switch and ATOM_INDEX_TOPK_SAMPLED, which keep the bands it does not
    # take. gfx950 with 256 CUs; off by default.
    # The same switch for a prefill on an FP4 index in the mfma layout at TP 1 and
    # DCP 1 (index_stream/prefill_topk_fp4.py), a server having one index or the other:
    # a step's rows in one launch whatever its contexts, off the key pages. Its logits
    # are AITER's within 2e-6 of a row's largest, so ids may differ among keys that
    # close to the cut (further from it only where nearly all of a row's products
    # cancel: the rounding follows the terms, not their sum). The logits workspace is
    # then what one launch works in, about 0.8 GiB for 16K rows.
    "ATOM_INDEX_SCORE_TOPK_PREFILL": lambda: (
        os.getenv("ATOM_INDEX_SCORE_TOPK_PREFILL", "0") == "1"
    ),
    # A decode step's rows on an FP4 index in the mfma layout at TP 1 and DCP 1 scored
    # and top-k'd without a plane of logits, their ids' cache slots looked up as they
    # are written (index_stream/decode_topk_fp4.py): three launches a layer, recorded
    # with the step, before AITER's scorer and ATOM_INDEX_TOPK_BYLEN, which keep what
    # it does not take. For requests of equally many rows, 8 at most, and steps of at
    # most 128 rows; not for a step that mono kernels serve (ATOM_MONO_ENABLE). Ids as
    # ATOM_INDEX_SCORE_TOPK_PREFILL's on an FP4 index: exact but for keys that close to
    # the cut, in no order. gfx950 with 256 CUs; off by default.
    "ATOM_INDEX_SCORE_TOPK_DECODE": lambda: (
        os.getenv("ATOM_INDEX_SCORE_TOPK_DECODE", "0") == "1"
    ),
    # BF16 GEMMs of at most 128 rows whose shape is in model_ops/stream_gemm/table.csv
    # run on ATOM's weight-stream kernel instead of AITER's tuned one (gfx950 with
    # 256 CUs; built with hipcc at start-up). Half the rounding error; off by default.
    "ATOM_STREAM_GEMM": lambda: os.getenv("ATOM_STREAM_GEMM", "0") == "1",
    # With ATOM_STREAM_GEMM: GEMMs of decode rows read the dense weights whose shape is in
    # model_ops/stream_gemm/nf12.csv in 12 bits a value, each of which decodes to its own
    # BF16 bits (model_ops/stream_gemm/nf12_weights.py). 1: held beside the BF16, for
    # three quarters of its memory more; 2, on a decode server of at most 128 rows a
    # pass: in place of it, for a quarter less. Off by default.
    "ATOM_STREAM_GEMM_NF12": _nf12_env,
    # Kimi-K3 attention residual at decode rows (<= 128, BF16, 1-8 banks) on
    # model_ops/stream_gemm/attn_res.hip instead of the Triton kernel. The sums are
    # laid out differently: about 0.02 % of the BF16 outputs move by one step.
    "ATOM_KIMI_K3_ATTN_RES_HIP": lambda: (
        os.getenv("ATOM_KIMI_K3_ATTN_RES_HIP", "0") == "1"
    ),
    # Kimi-K3 attention residual at decode rows (<= 128): the close of a block sums the
    # closed banks once for all the sites that read them, and a site then costs what
    # one bank costs (model_ops/stream_gemm/res_banks.py; needs ATTN_RES_HIP). The
    # banks are mixed in another order: about 0.02 % of the BF16 outputs move by one step.
    "ATOM_KIMI_K3_RES_BANKS": lambda: os.getenv("ATOM_KIMI_K3_RES_BANKS", "0") == "1",
    # Kimi-K3 attention residual at prefill rows (> 128) on attn_res.hip as well
    # (needs ATTN_RES_HIP; default off): a row's result then no longer depends on
    # whether its pass has more than 128 rows. Same one-step BF16 moves as at decode.
    "ATOM_KIMI_K3_ATTN_RES_HIP_PREFILL": lambda: (
        os.getenv("ATOM_KIMI_K3_ATTN_RES_HIP_PREFILL", "0") == "1"
    ),
    # Kimi-K3.1 prefill at DCP 1 (gfx950): a directory of kernels outside ATOM to run
    # in place of AITER's (`model_ops/k31_kern.py` names the modules it must hold);
    # empty (default): none. ATOM_K31_KERN: a comma list of those to bind: moe (the
    # A4W4 experts' GEMMs), mla (sparse attention), mqa (index scores), kda (conv,
    # recurrence and output norm), kvb (tile sizes of the absorb GEMMs); not in the
    # default list: kvbq (the prefill K-up writes the FP8 q_out), vgate (the DSA
    # output gate in the V-up) and ofp8 (sparse MLA hands the V-up an FP8 o). Both
    # are read once, at import.
    "ATOM_K31_KERN_DIR": lambda: os.getenv("ATOM_K31_KERN_DIR", ""),
    "ATOM_K31_KERN": lambda: os.getenv("ATOM_K31_KERN", "moe,mla,mqa,kda,kvb"),
    # Kimi-K3.1 prefill: small kernels to run on model_ops/k31_small (gfx950), a comma
    # list of q, v, situ, sort, nope, vg; empty: none. See that module. vg is
    # prefill-only: an engine without --enforce-eager or a P/D decode refuses it at start.
    "ATOM_K31_SMALL": lambda: os.getenv("ATOM_K31_SMALL", ""),
    # Kimi-K3.1 decode rows (<= 128): launches of the DSA / MLA half to fold into their
    # neighbours (model_ops/dsa_fold, gfx950 with 256 CUs), 1 for all or a comma list
    # of that module's names; empty: none.
    "ATOM_K31_DSA_FOLD": lambda: os.getenv("ATOM_K31_DSA_FOLD", ""),
    # Debug: with a forced acceptance length (--spec-decode-acceptance-length), verify
    # drafts for real while this file exists; checked once a step on every node, so
    # one server start serves an accuracy check and a benchmark.
    "ATOM_SPEC_REAL_ACCEPT_FILE": lambda: os.getenv("ATOM_SPEC_REAL_ACCEPT_FILE", ""),
    # Kimi-K3 decode rows (<= 128, BF16): router, latent down-projection and top-16 in
    # one launch, routed norm and latent up-projection in one
    # (model_ops/stream_gemm/fused.py). Needs ATOM_STREAM_GEMM=1. At TP1 the MoE block
    # then runs inside its opaque op; one that torch.compile traces keeps its launches.
    "ATOM_KIMI_K3_FUSED_LAUNCHES": lambda: _flag_env(
        "ATOM_KIMI_K3_FUSED_LAUNCHES", "0"
    ),
    # Context tokens the MLA DSpark draft's block attends, counted back from the
    # block's end (`DSparkProposer._window_pages`); 0 keeps the whole context.
    # A draft-only approximation: it changes which tokens are proposed, never
    # what the target verifies. The full-context block costs about
    # 209K FLOP a (row, context token) a layer, 10 TFLOP a step at 9 requests of
    # 157K tokens; the released Kimi-K3.1 draft was trained on 2,048 tokens.
    "ATOM_DSPARK_BLOCK_WINDOW": lambda: int(os.getenv("ATOM_DSPARK_BLOCK_WINDOW", "0")),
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
    # DP attention, a decode instance behind P/D: (1) a remote-KV admission (a P/D
    # consumer's receive) is no prefill work, so it neither counts in the cross-DP
    # prefill vote nor waits for the delayer; without this every receive waits until
    # all DP ranks align, and a release that finds only receives runs a padding-only
    # forward on every rank. (2) A rank whose running batch is full is not
    # prefillable, and a group prefill tick that ran no prefill is not repeated.
    # Local prefills stay held and aligned, as does a receive queued behind one.
    # Off by default.
    "ATOM_DP_ROBUST": lambda: _flag_env("ATOM_DP_ROBUST"),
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
    # Shortest-first admission: order the head of `waiting` by the prefill
    # tokens each request would compute; requests that own blocks, preemption
    # victims and requests waiting at least this many seconds keep their order
    # ahead of the rest.
    # 0 (default) keeps FIFO.
    "ATOM_SCHED_SHORTEST_FIRST_AGE_S": lambda: max(
        0.0, float(os.getenv("ATOM_SCHED_SHORTEST_FIRST_AGE_S", "0") or "0")
    ),
    # With ATOM_SCHED_SHORTEST_FIRST_AGE_S: a waiting request whose prefix the
    # offload tier has answered it holds is ordered by the tokens it computes
    # after that load, not by everything HBM lacks (which sorts it last until
    # the age cap). 0 (default) counts HBM alone.
    "ATOM_SCHED_SHORTEST_FIRST_TIER_HIT": lambda: _flag_env(
        "ATOM_SCHED_SHORTEST_FIRST_TIER_HIT", "0"
    ),
    # Most context, summed over a prefill step's requests, that admission adds
    # requests up to: past ATOM_DCP_SPARSE_PREFILL_KV_MAX_TOKENS a DSA model's
    # step leaves its fast path. 0 (default) sets no limit.
    "ATOM_SCHED_PREFILL_CONTEXT_CAP_TOKENS": lambda: max(
        0, int(os.getenv("ATOM_SCHED_PREFILL_CONTEXT_CAP_TOKENS", "0") or "0")
    ),
    # While a chunked prefill is in progress, leave up to this many tokens of
    # the step's prefill budget to waiting requests whose whole prefill fits
    # in it, so short requests are admitted beside the long prefill instead of
    # queueing until its last chunk. 0 (default) disables.
    "ATOM_SCHED_PARTIAL_RESERVE_TOKENS": lambda: max(
        0, int(os.getenv("ATOM_SCHED_PARTIAL_RESERVE_TOKENS", "0") or "0")
    ),
    # Partial reserve: a waiting request that would not finish in it is passed
    # over while a chunked prefill goes on, instead of ending the count for the
    # shorter ones behind it. "0" (default) ends the count. "1" to enable.
    "ATOM_SCHED_PARTIAL_RESERVE_SKIP_LONG": lambda: (
        os.getenv("ATOM_SCHED_PARTIAL_RESERVE_SKIP_LONG", "0") == "1"
    ),
    # With one of the two orders above: a prompt that a prefill step would cut
    # starts in it with at least this many tokens, or waits for a step with
    # nothing before it; not one above the limit below, which takes what is left
    # to it. 0 (default) starts it with whatever is left.
    "ATOM_SCHED_PARTIAL_FIRST_TOKENS": lambda: _nonnegative_int_env(
        "ATOM_SCHED_PARTIAL_FIRST_TOKENS", 0
    ),
    # With ATOM_SCHED_PARTIAL_RESERVE_TOKENS: a waiting prompt with more new
    # tokens than this leaves the reserve to those behind it that have no more,
    # as a chunked prefill in progress does. 0 (default): it takes the step.
    "ATOM_SCHED_PARTIAL_RESERVE_LONG_TOKENS": lambda: _nonnegative_int_env(
        "ATOM_SCHED_PARTIAL_RESERVE_LONG_TOKENS", 0
    ),
    # With an interval set and DP=1: the shorter interval armed instead after a
    # prefill-only forward while at least two requests wait (capped at the
    # interval), so a queue drains sooner. 0 (default) keeps one interval.
    "ATOM_PREFILL_DECODE_INTERVAL_WHEN_QUEUED": lambda: int(
        os.getenv("ATOM_PREFILL_DECODE_INTERVAL_WHEN_QUEUED", "0") or "0"
    ),
    # With an interval set and DP=1: while fewer than MIN_BS requests decode, the
    # interval ends early, once MIN_STEPS decode passes ran since the prefill
    # (capped at the interval). MIN_BS 0 (default) keeps the whole interval
    # whatever the decode batch.
    "ATOM_PREFILL_DECODE_INTERVAL_MIN_BS": lambda: _nonnegative_int_env(
        "ATOM_PREFILL_DECODE_INTERVAL_MIN_BS", 0
    ),
    "ATOM_PREFILL_DECODE_INTERVAL_MIN_STEPS": lambda: _nonnegative_int_env(
        "ATOM_PREFILL_DECODE_INTERVAL_MIN_STEPS", 0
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
    # Memoise a waiting request's prefix walk across the per-tick probes (the
    # delayer, the DP chunk-cost estimate, the short-first prefill order, the
    # shortest-first sort and the partial-reserve count;
    # `BlockManager.can_allocate_memoized`).
    # "0" re-walks every tick.
    "ATOM_PREFIX_WALK_MEMO": lambda: os.getenv("ATOM_PREFIX_WALK_MEMO", "1") == "1",
    # Hash the prompt block chain in the frontend and ship it to the engine.
    # "0" leaves all hashing to the engine.
    "ATOM_FRONTEND_PREFIX_HASH": lambda: (
        os.getenv("ATOM_FRONTEND_PREFIX_HASH", "1") == "1"
    ),
    # gRPC Session: a decode request (kv_transfer_params.do_remote_prefill) also
    # returns its kv_transfer_params_output, this instance's own block table,
    # in its Completions item. No router reads it and it is put Value by Value
    # on the Session's loop, so "0" (the default) leaves it out; a prefill
    # request's, which its router hands to the decode instance, always goes.
    "ATOM_GRPC_DECODE_KV_OUTPUT": lambda: (
        os.getenv("ATOM_GRPC_DECODE_KV_OUTPUT", "0") == "1"
    ),
    # gRPC Session: tell the router this engine's hash block size (GetServerInfo's
    # `prefix_hash_block_size`), so it hashes each prompt's block chain itself
    # and sends it as RequestSpec.prompt_hash_chain; the API process then ships
    # that chain instead of hashing. "0" (the default): the router is told 0 and
    # sends none, and a chain a client sends anyway is not read. The hashes are
    # the client's word: only their fingerprint and three sampled links are
    # checked, so a client can name another prompt's blocks and be served, and
    # publish, KV that is not its prompt's. "1" only where nothing but a trusted
    # router (atomesh) reaches the gRPC port.
    "ATOM_GRPC_ROUTER_PREFIX_HASH": lambda: (
        os.getenv("ATOM_GRPC_ROUTER_PREFIX_HASH", "0") == "1"
    ),
    # gRPC Session: kv_transfer_params block ids as packed int64 frames, not one
    # Value per id. The server offers to read them (GetServerInfo's
    # `packed_int_lists`) and packs its own for a client whose Session call says
    # it reads them. "0": neither, as an older server.
    "ATOM_GRPC_PACKED_INT_LISTS": lambda: (
        os.getenv("ATOM_GRPC_PACKED_INT_LISTS", "1") == "1"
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
    # and preferred memory (the node sysfs gives the GPU's PCI address). Default
    # on: an unbound worker lands on either socket, and the ranks on the far
    # one launch late every step.
    "ATOM_NUMA_BIND": lambda: os.getenv("ATOM_NUMA_BIND", "1") == "1",
    # Explicit node ids by the worker's local GPU index (comma separated),
    # overriding the detected node, e.g. ATOM_NUMA_NODE="0,0,0,0,1,1,1,1". A
    # single value applies to every GPU; an index past the list takes its last.
    "ATOM_NUMA_NODE": lambda: os.getenv("ATOM_NUMA_NODE", ""),
    # With ATOM_NUMA_BIND: narrow each worker to one L3 domain (CCD) of its
    # node, the k-th domain for the node's k-th GPU by PCI address, so workers
    # on different GPUs of a node with as many domains as GPUs share no core
    # or L3, and a worker's main thread wakes on a warm L3. A GPU's own
    # workers (RapidServe's prefill and decode sets) share its domain. The
    # whole node where sysfs names no L3 or ATOM_NUMA_NODE sets the nodes.
    "ATOM_NUMA_BIND_L3": lambda: os.getenv("ATOM_NUMA_BIND_L3", "0") == "1",
    # PP-boundary hidden_states/residual are TP-replicated; when on, each rank
    # sends only its 1/tp_size slice and the receiver all-gathers, cutting PP
    # link traffic by tp_size. Default on; set "0" for full-tensor sends.
    "ATOM_PP_SEND_ALLGATHER": lambda: os.getenv("ATOM_PP_SEND_ALLGATHER", "1") == "1",
    # Batches the PP head keeps in flight, middle prefill chunks included,
    # before it waits for the oldest to come back. At the default (the stage
    # count), one slow batch stalls the head while the stages ahead of it
    # drain. Unset or 0 means pipeline_parallel_size (twice it over the IPC
    # boundary below); negative is an error.
    "ATOM_PP_MAX_INFLIGHT": lambda: (
        _optional_int_env("ATOM_PP_MAX_INFLIGHT", min_value=0) or 0
    ),
    # A second bound for the PP head, in tokens: it launches no batch while those in
    # flight hold this many, each counted PP_BATCH_TOKENS more for what a batch costs
    # whatever its size. Batches of unequal size starve the stages behind a long one;
    # with ATOM_PP_MAX_INFLIGHT raised, short ones then fill the line and full ones do
    # not make it longer. One batch a stage is always let through. 0 = no such bound.
    "ATOM_PP_INFLIGHT_TOKENS": lambda: (
        _optional_int_env("ATOM_PP_INFLIGHT_TOKENS", min_value=0) or 0
    ),
    # The PP head launches one batch a step, so each launch is followed by the
    # step's completion collect and the busy loop's input pull (opt-in).
    "ATOM_PP_HEAD_STEP_LAUNCH": lambda: (
        os.getenv("ATOM_PP_HEAD_STEP_LAUNCH", "0") == "1"
    ),
    # "lo,div", pipeline parallelism only: a pass takes about 1/div of the new tokens
    # that running and waiting requests are expected to need, a power of two from lo
    # up to --max-num-batched-tokens (`Scheduler._pp_adaptive_tokens`), so that a
    # short queue still makes enough passes to keep every stage busy. Empty (default):
    # every pass may fill --max-num-batched-tokens.
    "ATOM_PP_ADAPTIVE_BUDGET": lambda: os.getenv("ATOM_PP_ADAPTIVE_BUDGET", ""),
    # Buffers a pipeline stage stages its steps' state copies from, in turn
    # (`DescriptorStaging`): how many forwards it launches ahead of its GPU.
    "ATOM_PP_STATE_COPY_BUFFERS": lambda: (
        _optional_int_env("ATOM_PP_STATE_COPY_BUFFERS", min_value=1) or 1
    ),
    # Forwards a pipeline stage launches ahead of the one its GPU has begun
    # (`ModelRunner._gate_staging_reuse`), whether or not they copy a state.
    # 0 (default): no such bound.
    "ATOM_PP_LAUNCH_LEAD": lambda: (
        _optional_int_env("ATOM_PP_LAUNCH_LEAD", min_value=0) or 0
    ),
    # The last pipeline stage launches a batch before it reads back the sampled ids
    # of the one before, also with a drafter that only writes context K/V
    # (`ModelRunner.set_pp_async_out`). Over the IPC boundary below, where a last
    # stage without a drafter always does. Default off.
    "ATOM_PP_LAST_STAGE_AHEAD": lambda: _flag_env("ATOM_PP_LAST_STAGE_AHEAD"),
    # "0,1,..", one entry for each border between pipeline stages (Kimi-K3, one GPU a
    # stage): 1 runs the MLP half of the last layer in front of the border on the stage
    # behind it (`atom/models/pp_mlp_shift.py`). VLLM_PP_LAYER_PARTITION stays the
    # partition of the attention halves. Empty (default): borders between layers only.
    "ATOM_PP_MLP_SHIFT": lambda: os.getenv("ATOM_PP_MLP_SHIFT", "").replace(" ", ""),
    # PP stage boundary over HIP IPC (`pp_ipc.py`) on a MiniMax-M3 P/D prefill
    # producer at PP4 with one rank a stage on gfx950; 0 keeps NCCL everywhere.
    "ATOM_PP_IPC": lambda: os.getenv("ATOM_PP_IPC", "1") == "1",
    # The same boundary for a Kimi-K3 server at PP4 or PP8 with one rank a stage on
    # gfx950. Needs ATOM_PP_IPC, which is on by default. Off by default.
    "ATOM_PP_IPC_K3": lambda: os.getenv("ATOM_PP_IPC_K3", "0") == "1",
    # Benchmark only: a restored PAGE image keeps its predecessor at its LRU
    # place, so a prefill benchmark's chained warm-up anchors survive. Off.
    "ATOM_BENCH_KEEP_PREDECESSOR": lambda: _flag_env("ATOM_BENCH_KEEP_PREDECESSOR"),
    # Benchmark only: the released Kimi-K3.1 DSpark draft's window ring under PP
    # without a P/D producer, to measure a stage's draft cost. Off.
    "ATOM_BENCH_DSPARK_RING_PP": lambda: _flag_env("ATOM_BENCH_DSPARK_RING_PP"),
    # Order the boundary's transfers by flags in uncached device memory instead of
    # HIP interprocess events (`pp_ipc._Flags`).
    "ATOM_PP_IPC_FLAGS": lambda: os.getenv("ATOM_PP_IPC_FLAGS", "0") == "1",
    # Kimi-K3 over the IPC boundary: keep the attention-residual bank's storage
    # block-major ([blocks, T, H], read as its [T, blocks, H] view), so the
    # written blocks are one contiguous run. The boundary then copies them once,
    # ring to bank; token-major it clones the ring slot, copies that into the
    # bank by stride and gathers the bank again to send it.
    "ATOM_PP_BANK_BLOCK_MAJOR": lambda: (
        os.getenv("ATOM_PP_BANK_BLOCK_MAJOR", "0") == "1"
    ),
    # Default off. PP on the Mooncake Store with one rank a stage: a later stage
    # starts a step's tier loads when the step's metadata arrives, not behind
    # the passes queued ahead of it (`atom/model_engine/pp_load_ahead.py`).
    "ATOM_PP_LOAD_AHEAD": lambda: _flag_env("ATOM_PP_LOAD_AHEAD"),
    # Default off. PP on the Mooncake Store with ATOM_PP_LAUNCH_LEAD and
    # ATOM_PREFILL_SHORTEST_FIRST_CREDIT: the head puts a batch together only when its
    # launch would not wait for the GPU, and between two passes it reads lookups and
    # starts loads (`atom/model_engine/pp_loads_between.py`).
    "ATOM_PP_HEAD_LOADS_BETWEEN": lambda: _flag_env("ATOM_PP_HEAD_LOADS_BETWEEN"),
    # Slots of the receiver's IPC ring (pp_ipc.SLOTS, default 3): 2 gives a slot's
    # bytes of every stage back to the KV pool; a sender then waits on the
    # next stage one batch earlier.
    "ATOM_PP_IPC_SLOTS": lambda: (
        _optional_int_env("ATOM_PP_IPC_SLOTS", min_value=2) or 3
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
    # Programs a layer of the Engram UVA gather when it runs forked on the side
    # stream (a prefill's lookup beside the early layers). The gather is bound
    # by host-memory latency and bandwidth, not by CUs: uncapped it launches
    # one persistent program a CU a layer (512 at 16K tokens on MI355X) and
    # holds nearly every CU for ~2.7 ms, starving the compute stream it is
    # meant to overlap. 32 keeps the gather at ~2.8 ms and frees the CUs.
    # The kernel strides over its rows, so the rows are the same at any cap.
    # An inline lookup (decode, or ATOM_GRAPH_SIDE_STREAMS=0) is never capped,
    # nor is the vLLM plugin's lookup (it forks on every step, decode too).
    # 0 removes the cap; a negative or non-integer value warns and keeps 32.
    "ATOM_ENGRAM_UVA_SIDE_PROGRAMS": lambda: _nonnegative_int_env(
        "ATOM_ENGRAM_UVA_SIDE_PROGRAMS", 32
    ),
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
    # the bounded renewal executor instead of blocking the scheduler thread. The
    # load waits for it, except over a state tier (Kimi-K3), where it goes out
    # at once.
    "ATOM_STORE_ASYNC_RENEW": lambda: _flag_env("ATOM_STORE_ASYNC_RENEW"),
    # Opt-in (default off). Mooncake Store only: lookups lease no chunk past
    # the hit, and remove the rank objects past a hit some rank truncated.
    # Needs the batch_probe_key and batch_remove bindings.
    "ATOM_STORE_COEVICT_ORPHANS": lambda: _flag_env("ATOM_STORE_COEVICT_ORPHANS"),
    # Opt-in (default off). Mooncake Store state tier only: a lookup asks the
    # state images apart from the KV chunks, only at boundaries within the KV
    # hit, and leases only the deepest image every holder has (one pool:
    # batch_probe_key "LastHitOnly"), so no lookup keeps shallower images alive.
    "ATOM_STORE_IMAGE_PROBE_LASTHIT": lambda: _flag_env(
        "ATOM_STORE_IMAGE_PROBE_LASTHIT"
    ),
    # Opt-in (default off). Mooncake Store state tier only: a prompt-end anchor
    # stays on the hash-block grid instead of the Store's chunk grid, and the
    # prompt's KV from the last chunk boundary to that anchor is stored as one
    # tail object of its own key; a lookup that stops at a chunk boundary also
    # asks for the tails of the next chunk, so a continuation resumes there.
    "ATOM_STORE_PROMPT_TAIL": lambda: _flag_env("ATOM_STORE_PROMPT_TAIL"),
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
    # lmcache_mp starts a waiting request's tier load once its lookup has
    # answered, on any step, not at its turn to prefill. "0" (default) at its turn.
    "ATOM_OFFLOAD_EARLY_LOAD_MP": lambda: _flag_env("ATOM_OFFLOAD_EARLY_LOAD_MP", "0"),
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
    # Default off. With ATOM_OFFLOAD_LOAD_EVENT_WAIT on a P/D producer, also
    # start tier loads while a forward runs: each tier lookup that answers
    # wakes the engine thread out of its wait for the forward, and the loads it
    # starts go to the workers beside the RPC stream
    # (`OffloadLoadWait._midforward_pass`).
    "ATOM_OFFLOAD_MIDFORWARD_LOAD": lambda: _flag_env("ATOM_OFFLOAD_MIDFORWARD_LOAD"),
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
    # lmcache_mp: hold a decoding request's prompt save until it finishes
    # (emitted then as a late save), off the decode steps. For low load (C1).
    "OFFLOAD_MP_DEFER_DECODE_SAVE": lambda: _flag_env("OFFLOAD_MP_DEFER_DECODE_SAVE"),
    # lmcache_mp worker: keep each request's LMCache key tuple and extend it by
    # the new tokens, instead of building the whole prefix again for every
    # transfer. Costs host memory (Python ints). Off by default.
    "OFFLOAD_MP_KEY_TUPLE_REUSE": lambda: _flag_env("OFFLOAD_MP_KEY_TUPLE_REUSE"),
    # lmcache_mp worker: take the destruction of interprocess events (which
    # waits for the GPU) off the step path a save is submitted on. A worker
    # without a transfer thread reuses producer fences too (unless its adapter
    # records its own events); finished transfers' futures (the server's
    # imported completion event, the fence) and replaced fences are dropped at
    # step boundaries where the GPU is idle (up to 8 a boundary), and at any
    # boundary once more than 8192 are held. The vLLM plugin's off-step worker
    # holds only replaced fences; its finished futures go back to its transfer
    # thread as without the switch.
    "ATOM_OFFLOAD_ASYNC_PREFILL_SAVE": lambda: _flag_env(
        "ATOM_OFFLOAD_ASYNC_PREFILL_SAVE"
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
    # LMCache's own chunk size, as the connector configures LMCache with it.
    # Read on the ATOM side only by `prefix_spread` and `share_cache`, which
    # predict loads with it and check it against an LMCache MP server's chunk
    # at registration.
    "LMCACHE_CHUNK_SIZE": lambda: _int_env("LMCACHE_CHUNK_SIZE", 256),
    # At start, the first device's process of each machine warns about every AITER
    # JIT module (module_*.so in AITER_JIT_DIR) older than its sources in the AITER
    # git checkout (their last commit, or mtime where uncommitted): AITER reuses a
    # built module whatever its sources, so such a module may run old code silently
    # (utils/aiter_jit_check.py). Read-only, a 10 s budget; on by default, 0 skips it.
    "ATOM_CHECK_AITER_JIT": lambda: _flag_env("ATOM_CHECK_AITER_JIT", "1"),
}


def is_set(name: str) -> bool:
    """Return True if the env var *name* is set to a non-empty value."""
    val = os.getenv(name)
    return val is not None and val != ""


def is_present(name: str) -> bool:
    """Whether *name* is in the environment at all, an empty value included."""
    return name in os.environ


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
