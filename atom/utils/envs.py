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


def _dp_sync_backend_env() -> str:
    value = os.getenv("ATOM_DP_SYNC_BACKEND", "gloo").lower()
    if value not in ("gloo", "rccl"):
        raise ValueError("ATOM_DP_SYNC_BACKEND must be 'gloo' or 'rccl'")
    return value


def _dp_state_sync_backend_env() -> str:
    value = os.getenv("ATOM_DP_STATE_SYNC_BACKEND", "gloo").lower()
    if value not in ("gloo", "rccl"):
        raise ValueError("ATOM_DP_STATE_SYNC_BACKEND must be 'gloo' or 'rccl'")
    return value


def _dp_sync_verify_env() -> int:
    raw = os.getenv("ATOM_DP_SYNC_VERIFY", "0")
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError("ATOM_DP_SYNC_VERIFY must be a nonnegative int64") from error
    if not 0 <= value <= (1 << 63) - 1:
        raise ValueError("ATOM_DP_SYNC_VERIFY must be a nonnegative int64")
    return value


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


def _non_negative_or_none(value: int | None) -> int | None:
    """A negative value clamps to 0; None stays None."""
    return None if value is None else max(0, value)


def _int_env(name: str, default: int) -> int:
    """Unset or empty reads as ``default``; anything else must be an integer."""
    value = _optional_int_env(name)
    return default if value is None else value


def _max_parked_loads_env() -> int | str:
    """ATOM_MAX_PARKED_LOADS: "auto", a bound N > 0, or 0 for none (unset,
    empty, "0" or "-1"). Anything else raises."""
    raw = (os.getenv("ATOM_MAX_PARKED_LOADS") or "").strip().lower()
    if raw == "auto":
        return "auto"
    value = _optional_int_env("ATOM_MAX_PARKED_LOADS", min_value=-1)
    return max(0, value or 0)


def _pp_layer_partition_mode() -> str:
    """ATOM_PP_LAYER_PARTITION, refused when it names no mode."""
    from atom.models.pp_partition import PARTITION_MODES

    mode = (os.getenv("ATOM_PP_LAYER_PARTITION") or "even").strip().lower()
    if mode not in PARTITION_MODES:
        raise ValueError(
            f"ATOM_PP_LAYER_PARTITION must be one of {PARTITION_MODES}, got {mode!r}"
        )
    return mode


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


def _optional_finite_float_env(name: str, *, allow_zero: bool) -> float | None:
    """Unset or empty reads as None (the caller picks the default); a set value
    is read as by `_finite_float_env`."""
    if os.getenv(name, "").strip() == "":
        return None
    return _finite_float_env(name, 0.0, allow_zero=allow_zero)


def _dp_sync_interval_env() -> int | None:
    """None for a non-integer, so every DP rank can reject it together; 0 and
    negative values mean 1."""
    try:
        return max(1, int(os.getenv("ATOM_DP_SYNC_INTERVAL", "1")))
    except ValueError:
        return None


environment_variables: dict[str, Callable[[], Any]] = {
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
    # MoRIIO P/D, prefill side, whatever its own mode (each decode picks its
    # mode): how long a finished prefill's KV (and its per-request state slot)
    # waits for its decode to take it, from the prefill's handoff (its answer)
    # rather than its forward. A later push request is refused, a read
    # starts no later than the deadline the handoff names, and the prefill
    # releases the source a write timeout plus ATOM_PD_FAILED_WRITE_HOLD_S
    # later. Bounds only the wait for the first ask: under PP, or when one
    # prefill rank feeds several decode ranks, a decode that dies between
    # asking and releasing still holds the source until the prefill restarts.
    # Unset = MoRIIOConstants.ABORT_REQUEST_TIMEOUT (3600); 0 = wait forever.
    "ATOM_MORIIO_ABORT_REQUEST_TIMEOUT_S": lambda: _optional_finite_float_env(
        "ATOM_MORIIO_ABORT_REQUEST_TIMEOUT_S", allow_zero=True
    ),
    # MoRIIO P/D: log the layers a receive left unchanged (debugging). With
    # protocol fabric: compare a digest of every PAGE region's blocks
    # between the producer's source and the consumer's destination, and of
    # the state slot a push moves with them (the DSpark draft window's ring).
    "ATOM_MORIIO_VERIFY": lambda: _flag_env("ATOM_MORIIO_VERIFY", "0"),
    # MoRIIO P/D with protocol fabric: one INFO line per push with its
    # size and timings, on the prefill (a state slot's bytes counted in).
    "ATOM_MORIIO_TRANSFER_STATS": lambda: _flag_env("ATOM_MORIIO_TRANSFER_STATS"),
    # Diagnostic: log free HBM and the torch allocator per forward.
    "ATOM_STEP_MEM_LOG": lambda: _flag_env("ATOM_STEP_MEM_LOG"),
    # MoRIIO P/D, prefill side: serve the decode's push requests on a thread
    # of their own as they arrive, and report each push as it lands, instead
    # of from the engine step's get_finished. Off by default.
    "ATOM_MORIIO_WRITE_THREAD": lambda: _flag_env("ATOM_MORIIO_WRITE_THREAD", "0"),
    # FABRIC pushes give mori their segment arrays as they are, without the GIL,
    # instead of as Python lists converted under it (0.1-0.2 us a segment);
    # lists again, with a warning, on a mori that cannot be called so
    # (`moriio/batch_buffers.py`).
    "ATOM_MORIIO_PUSH_BUFFERS": lambda: _flag_env("ATOM_MORIIO_PUSH_BUFFERS", "0"),
    # MoRIIO P/D with protocol fabric, prefill side: post a push at most
    # this many copy segments at a time, taking turns with the other pushes,
    # so no post holds the pushing thread long (~13 ms at the default). 0
    # posts each push whole.
    "ATOM_MORIIO_PUSH_SEGMENT_BATCH": lambda: int(
        os.getenv("ATOM_MORIIO_PUSH_SEGMENT_BATCH", "65536")
    ),
    # MoRIIO P/D with protocol fabric, prefill side: plan a push cut for a
    # consumer at another TP size (or made by a PP stage) as array operations
    # over all regions, not region by region. The same segments, in less time
    # under the GIL. Off by default.
    "ATOM_MORIIO_PLAN_ARRAYS": lambda: _flag_env("ATOM_MORIIO_PLAN_ARRAYS", "0"),
    # MoRIIO P/D write mode, decode side: ask the prefill to push only the
    # blocks past this decode's own prefix-cache hit on the prompt, not the
    # whole prompt (a model without per-request state, or whose state is the
    # DSpark draft window's ring a fabric push moves whole). Off by default.
    "ATOM_MORIIO_INCREMENTAL_PUSH": lambda: _flag_env(
        "ATOM_MORIIO_INCREMENTAL_PUSH", "0"
    ),
    # With ATOM_MORIIO_INCREMENTAL_PUSH, write mode, decode side: also skip
    # the held blocks for a receive into a pool other pools read (UMBP) and
    # for a request with per-request state (its slot is still pushed whole).
    # Off by default.
    "ATOM_MORIIO_INCREMENTAL_PUSH_ALL": lambda: _flag_env(
        "ATOM_MORIIO_INCREMENTAL_PUSH_ALL", "0"
    ),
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
    # Opt-in (default off): a KV-store save into padded Store slots (a chunk
    # that is no page multiple) packs them in place with the PAGE codec's
    # strided pack, instead of through the block GPU connector's staging buffer.
    "ATOM_STORE_STRIDED_PACK": lambda: _flag_env("ATOM_STORE_STRIDED_PACK"),
    # Opt-in (default off): KV-store saves pack on the forward's stream right
    # behind the forward that computed them, a window at a time, and a put
    # thread puts each once its pack ran; off, the save thread packs and puts.
    "ATOM_STORE_SAVE_BEHIND_FORWARD": lambda: _flag_env(
        "ATOM_STORE_SAVE_BEHIND_FORWARD"
    ),
    # On by default: where PP stages push their load terminals to the head
    # (one rank a stage, `stages_push_kv_reports`), a KV-store worker's save
    # reports go there too instead of waiting for the stage's next KV poll.
    "ATOM_STORE_PUSH_SAVE_REPORTS": lambda: _flag_env(
        "ATOM_STORE_PUSH_SAVE_REPORTS", "1"
    ),
    # KV-store loads: 0 waits for each window's unpack before the next get;
    # 1 overlaps them and waits once per load; 2 reports the load at enqueue.
    "ATOM_STORE_LOAD_PIPELINE": lambda: _int_env("ATOM_STORE_LOAD_PIPELINE", 0),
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
    # Place a new agent session on the lightest DP rank, then keep every later
    # request on that immutable cache owner. Existing sessions never spill;
    # child correlation ids are independently load-placed rather than
    # inheriting their parent's owner.
    # P/D decode session placement (atom/model_engine/dp_balance.py): a request's
    # context term equals its fixed term at this many context tokens (default:
    # the MiniMax-M3.1 DP4 step fit, ~480K); the request-equivalents by which a
    # session's owner must out-weigh the lightest rank before a turn moves; the
    # seconds before a moved session may move again.
    "ATOM_DP_BALANCE_CTX_TOKENS_PER_REQUEST": lambda: _finite_float_env(
        "ATOM_DP_BALANCE_CTX_TOKENS_PER_REQUEST", 491520.0, allow_zero=False
    ),
    "ATOM_DP_BALANCE_MOVE_MARGIN": lambda: _finite_float_env(
        "ATOM_DP_BALANCE_MOVE_MARGIN", 1.0, allow_zero=True
    ),
    "ATOM_DP_BALANCE_MOVE_COOLDOWN_S": lambda: _finite_float_env(
        "ATOM_DP_BALANCE_MOVE_COOLDOWN_S", 60.0, allow_zero=True
    ),
    "ATOM_DP_SESSION_AFFINITY": lambda: (
        os.getenv("ATOM_DP_SESSION_AFFINITY", "0").lower() in {"1", "true", "yes", "on"}
    ),
    # DP placement under lockstep: unset, a request's explicit
    # `data_parallel_rank` (a DP-aware router's pick) always binds; N >= 0, the
    # rank a request is steered to binds only while it has at most N more
    # in-flight requests than the least loaded rank, else the least loaded
    # rank takes it. On a P/D decode with ATOM_DP_SESSION_AFFINITY=1 the steer
    # is the session's owner (the rank holding its KV, whose prefix the
    # producer then skips) and a new session goes to the least loaded rank;
    # the router's explicit rank, picked before the prefill, is not used for
    # a session. Elsewhere the steer is the explicit rank, and past N the
    # engine's own policy places the request (`CoreManager._bounded_hint_locked`,
    # `_session_move_locked`).
    "ATOM_DP_HINT_LOAD_SLACK": lambda: _optional_int_env(
        "ATOM_DP_HINT_LOAD_SLACK", min_value=0
    ),
    # P/D decode with ATOM_DP_SESSION_AFFINITY=1: balance without moving a
    # session. The router's explicit rank is not used for a session; a turn of
    # a session that has an owner rank stays there, and a session without one
    # goes to the lightest rank by the decode's own load (requests plus context,
    # `dp_balance`). No session moves, whatever ATOM_DP_HINT_LOAD_SLACK says;
    # that still bounds a sessionless request's explicit rank
    # (`CoreManager._balances_new_sessions`).
    "ATOM_DP_BALANCE_NEW_SESSIONS": lambda: (
        os.getenv("ATOM_DP_BALANCE_NEW_SESSIONS", "0").lower()
        in {"1", "true", "yes", "on"}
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
    # DP engine loop: seconds an idle busy loop (no rank has work) waits before
    # its next state sync; 0 spins as before. Input or KV output wakes it
    # early. Back-to-back gloo all_reduces between DEP8 trays (tens of
    # thousands a second) lost a TCP segment that was never redelivered and
    # hung the group in `_sync_dp_state`.
    "ATOM_DP_IDLE_SYNC_WAIT_S": lambda: _finite_float_env(
        "ATOM_DP_IDLE_SYNC_WAIT_S", 0.002, allow_zero=True
    ),
    # Transport of the engine-level DP state vote (`_sync_dp_state`,
    # hold_round included): "gloo" (default) keeps the TCP group; "rccl" builds
    # a separate RCCL group in each engine core process on its rank's first
    # GPU, so the per-pass vote never touches TCP. Set identically on every DP
    # rank. Independent of ATOM_DP_SYNC_BACKEND (the model runners' metadata).
    "ATOM_DP_STATE_SYNC_BACKEND": _dp_state_sync_backend_env,
    # Rendezvous port of that RCCL group; 0 = the DP master port + 50.
    "ATOM_DP_STATE_SYNC_PORT": lambda: int(os.getenv("ATOM_DP_STATE_SYNC_PORT", "0")),
    # 1: the state vote's flags ride the step's DP metadata gather
    # (`sync_dp_metadata`), and a round after a forward whose gather saw the
    # group busy (work, no hold, no shutdown, no utility command pending) takes
    # that result instead of a vote of its own: one collective and one host
    # wait less per decode step. Every other round (idle, held, shutting down,
    # a command pending, or the first after a non-forward round) votes as
    # before, on ATOM_DP_STATE_SYNC_BACKEND. Excludes ATOM_DP_SYNC_INTERVAL > 1.
    # Set identically on every DP rank (checked at startup).
    "ATOM_DP_STATE_VOTE_PIGGYBACK": lambda: os.getenv(
        "ATOM_DP_STATE_VOTE_PIGGYBACK", "0"
    )
    == "1",
    # With the piggyback on: at most this many busy rounds in a row take the
    # gather's result before one votes on its own anyway (0 = no bound).
    "ATOM_DP_STATE_VOTE_PIGGYBACK_MAX_ROUNDS": lambda: max(
        0, int(os.getenv("ATOM_DP_STATE_VOTE_PIGGYBACK_MAX_ROUNDS", "256"))
    ),
    # ATOM_DP_STATE_SYNC_BACKEND=gloo only: > 0 runs the state vote on a gloo
    # group of its own with this collective timeout (seconds), instead of the
    # DP CPU group (whose timeout is ATOM_MULTINODE_PG_TIMEOUT_S, 2 h). A vote
    # that times out logs the ranks' state and ends the engine loop with
    # `DPStateVoteTimeout`, a clean exit instead of a hang. 0 = off.
    "ATOM_DP_STATE_GLOO_TIMEOUT_S": lambda: _finite_float_env(
        "ATOM_DP_STATE_GLOO_TIMEOUT_S", 0.0, allow_zero=True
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
    # 1: a rank keeps admitting requests until its step holds MIN_TOKENS, also
    # when the ones it has are already past the target cost. 0: the floor sizes
    # one request's chunk only, and admission ends at the target.
    "ATOM_DP_PREFILL_BALANCE_FLOOR_ACROSS": lambda: _flag_env(
        "ATOM_DP_PREFILL_BALANCE_FLOOR_ACROSS"
    ),
    # ATOM_DP_PREFILL_COST_ORDER=1 (default off; needs the cost balancing
    # above): no rank shrinks for it. Each rank takes its waiting requests in
    # the order that makes its chunk cost what the group's chunks cost on
    # average -- or, when a rank resumes partial prefills only and so cannot
    # choose, what the costliest such rank's costs -- instead of in arrival
    # order. A request that waited ATOM_DP_PREFILL_COST_ORDER_MAX_WAIT_S goes
    # first, in arrival order.
    "ATOM_DP_PREFILL_COST_ORDER": lambda: _flag_env("ATOM_DP_PREFILL_COST_ORDER"),
    "ATOM_DP_PREFILL_COST_ORDER_MAX_WAIT_S": lambda: _finite_float_env(
        "ATOM_DP_PREFILL_COST_ORDER_MAX_WAIT_S", 5.0, allow_zero=True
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
    # Activation x weight format of the MegaMoE (--moe-backend mega) routed
    # experts: auto (the method's own choice, a8w4), a8w4 (MXFP8 activations)
    # or a4w4 (MXFP4 activations). The MXFP4 expert weights and their MegaMoE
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
    # The same split where aiter fused_qknorm_idxrqknorm takes the Gemma q/k
    # norm + RoPE (gfx1250, plain NeoX RoPE, head_dim 128): prefill batches
    # above this token count run it, then the cache write (crossover near 500
    # tokens for the MiniMax-M3 dense layers, TP4 on MI455X, page 128).
    # Decode batches take its cache insert at any size.
    "ATOM_QK_NORM_ROPE_CACHE_FUSION_MAX_TOKENS_AITER": lambda: int(
        os.getenv("ATOM_QK_NORM_ROPE_CACHE_FUSION_MAX_TOKENS_AITER", "512")
    ),
    # MiniMax-M3 on gfx1250: batches of at most this many tokens may leave the
    # split-K reduction of the per-token FP8 QKV GEMM to the q/k norm + RoPE +
    # cache kernel that consumes it; 0 keeps the standalone reduce kernel.
    "ATOM_SPLITK_CONSUMER_REDUCE_MAX_M": lambda: int(
        os.getenv("ATOM_SPLITK_CONSUMER_REDUCE_MAX_M", "64")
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
    # The indexer-CP gate, as ops overrides for dcp_config: a decode step of at
    # most LOCAL_MAX_BS requests whose longest context is below MIN_CTX tokens
    # runs the TP-local indexer on decode graphs recorded for it
    # (`index_local_step`). Unset leaves the config fields (0: CP on every
    # step, today's kernels and graphs; 2).
    "ATOM_M3_INDEXER_CP_MIN_CTX": lambda: _optional_int_env(
        "ATOM_M3_INDEXER_CP_MIN_CTX", min_value=0
    ),
    "ATOM_M3_INDEXER_CP_LOCAL_MAX_BS": lambda: _optional_int_env(
        "ATOM_M3_INDEXER_CP_LOCAL_MAX_BS", min_value=1
    ),
    # Validation only: every gated step, all TP ranks agree on the step's mode
    # over the CPU group before it launches, and raise instead of hanging.
    "ATOM_M3_INDEXER_CP_AGREE_CHECK": lambda: _flag_env(
        "ATOM_M3_INDEXER_CP_AGREE_CHECK"
    ),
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
    # MiniMax-M3 indexer CP on gfx1250 with the FP4 index cache: score with the
    # FlyDSL kernel (minimax_m3/indexer_cp_score_flydsl.py) instead of the Triton
    # `_context_score`. Bit-identical scores; opt-in until it has served.
    "ATOM_M3_CP_SCORE_FLYDSL": lambda: (
        os.getenv("ATOM_M3_CP_SCORE_FLYDSL", "0") == "1"
    ),
    # With ATOM_M3_CP_SCORE_FLYDSL=1: the launch deals its workgroups over the
    # requests by context length (minimax_m3/indexer_cp_deal.py) instead of the
    # same number to each. Bit-identical scores.
    "ATOM_M3_CP_DEAL": lambda: os.getenv("ATOM_M3_CP_DEAL", "0") == "1",
    # MiniMax-M3: store the sparse (indexed) layers' K/V as NVFP4 (e2m1 + E4M3 per
    # 16) in their own pool; dense layers, the draft and --kv_cache_dtype are
    # unchanged.
    "ATOM_M3_SPARSE_KV_NVFP4": lambda: (
        os.getenv("ATOM_M3_SPARSE_KV_NVFP4", "0") == "1"
    ),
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
    # Experimental: CUDA graphs under pipeline parallelism. Each PP in-flight
    # slot (the forward_vars ring) records its own prefill token graphs, so a
    # replay reads its own slot's staging buffers; decode runs eagerly. Off,
    # pipeline_parallel_size > 1 still requires --enforce-eager.
    "ATOM_PP_CUDAGRAPH": lambda: _flag_env("ATOM_PP_CUDAGRAPH"),
    # MiniMax-M3, prefill sizes (an all-reduce input of at least aiter's ar2s floor, 32 MiB): keep the
    # residual stream sequence-parallel -- each TP rank holds only the rows it owns in aiter's two-shot
    # AR + RMSNorm -- so the owner normalizes (and MXFP8-quantizes) its rows and the all-gather carries
    # the normed output, not the bf16 sum. Normed outputs are bit-identical; below the floor nothing
    # changes. Needs an aiter with tensor_model_parallel_sp_fused_allreduce_rmsnorm*.
    "ATOM_M3_PREFILL_SP_AR": lambda: _flag_env("ATOM_M3_PREFILL_SP_AR"),
    # MiniMax-M3 with ATOM_M3_PREFILL_SP_AR, MoE layers at prefill sizes (the sequence-parallel
    # range, TP2 / TP4): run the MoE front on the rows each rank owns after the post-attention
    # reduce-scatter. 1: the router GEMM + top-k on the own rows only (the kernel the whole
    # prefill's GEMM takes, so the same logits), then an all-gather of the routes. 2: also the
    # MoE inputs from the AR's owner epilogue -- the shared expert's MXFP8 and the routed
    # experts' MXFP4 A1, all-gathered in place of the bf16 rows; the experts skip both quants.
    # Every MoE output byte is the same; 0 (default) keeps the replicated front.
    "ATOM_M3_SP_MOE_FRONT": lambda: int(os.getenv("ATOM_M3_SP_MOE_FRONT", "0") or "0"),
    # The own-row router of ATOM_M3_SP_MOE_FRONT: "gemm" (default) the tuned router GEMM of the
    # whole prefill's row count on the own rows + topk_gating; "fused" aiter's FlyDSL router GEMM
    # + top-k launch without split-K (only where it reproduces that GEMM's logits; see the PG
    # tests).
    "ATOM_M3_SP_MOE_ROUTER": lambda: os.getenv("ATOM_M3_SP_MOE_ROUTER", "gemm").strip()
    or "gemm",
    # MiniMax-M3: fold the routed scale and the shared expert's add into the
    # routed MoE's gather-reduce (aiter `moe_output_epilogue`), one launch in
    # place of gather-reduce + mul + add. Bitwise the same output; eager paths
    # (the dual-stream op) only. Default off for A/B.
    "ATOM_MINIMAX_M3_MOE_GLUE_FUSION": lambda: _flag_env(
        "ATOM_MINIMAX_M3_MOE_GLUE_FUSION"
    ),
    # MiniMax-M3, with ATOM_MINIMAX_M3_MOE_GLUE_FUSION on the dual-stream op: the
    # routed MoE's last launch (gather-reduce + routed scale + shared add) is not
    # run; the next all-reduce + RMSNorm computes those rows in its prologue
    # (aiter `moe_defer_tail`, the k5 one-shot kernel, AITER_K5_AR=1; any other
    # AR path runs the launch first). Bitwise the same. Default off for A/B.
    "ATOM_MINIMAX_M3_MOE_TAIL_IN_AR": lambda: _flag_env(
        "ATOM_MINIMAX_M3_MOE_TAIL_IN_AR"
    ),
    # MiniMax-M3 dual-stream MoE with the glue epilogue: launch the fused router
    # before the shared MLP's kernels (the shared MLP still depends only on the
    # MoE input), so a captured graph keeps the routed chain on the parent's
    # stream and puts the shared MLP on the side stream. Same kernels and bytes.
    # Default off for A/B.
    "ATOM_MINIMAX_M3_MOE_ROUTED_FIRST": lambda: _flag_env(
        "ATOM_MINIMAX_M3_MOE_ROUTED_FIRST"
    ),
    # MiniMax-M3: the router GEMM and the biased sigmoid top-k run as one
    # aiter launch (gfx1250 FlyDSL `flydsl_moe_router_topk`) in place of the
    # gate GEMM + topk_gating pair; bitwise the same routing. Row counts whose
    # tuned router GEMM is not the FlyDSL kernel keep the pair. Default off.
    "ATOM_MINIMAX_M3_MOE_FRONT_FUSION": lambda: _flag_env(
        "ATOM_MINIMAX_M3_MOE_FRONT_FUSION"
    ),
    # With ATOM_MINIMAX_M3_MOE_FRONT_FUSION: the fused router also writes each
    # 8-token group's expert counts and the A1 route/quant reads them instead
    # of re-counting every id (same bytes). Opt-in: on MI455X each launch is
    # faster but the pair is slower in sequence so far.
    "ATOM_MINIMAX_M3_MOE_FRONT_COUNTS": lambda: _flag_env(
        "ATOM_MINIMAX_M3_MOE_FRONT_COUNTS"
    ),
    # With ATOM_MINIMAX_M3_MOE_FRONT_FUSION: the fused router also writes the
    # layer input as token-major MXFP4 rows (and the shared fold's MXFP8 copy),
    # and the MXFP4 experts' decode GEMM1 re-derives the route and gathers
    # them (aiter `moe_router_quant_rows`), so the A1 route/quant launch does
    # not run. Same GEMM and MoE output bytes. Default off for A/B.
    "ATOM_MINIMAX_M3_MOE_ROUTER_QUANT": lambda: _flag_env(
        "ATOM_MINIMAX_M3_MOE_ROUTER_QUANT"
    ),
    # Unfiltered temperature sampling of at most ATOM_SAMPLER_SPLIT_V_MAX_ROWS
    # rows: split each vocabulary row over many programs (two Triton launches,
    # `atom/model_ops/sampler_split.py`) instead of aiter's one-workgroup-a-row
    # kernel plus the separate greedy argmax. Same noise and score; greedy rows
    # bitwise the same. Default off for A/B.
    "ATOM_SAMPLER_SPLIT_V": lambda: _flag_env("ATOM_SAMPLER_SPLIT_V"),
    # MiniMax-M3.1 DSpark draft context rows (`project_context`): each TP rank
    # computes 1/TP of the BF16 `fc` output columns (column-parallel instead of
    # replicated) and all-gathers them before `hidden_norm`. Read at
    # construction: it decides how `fc` is built and loaded. Default off for A/B.
    "ATOM_DSPARK_FC_TP": lambda: _flag_env("ATOM_DSPARK_FC_TP"),
    # MiniMax-M3.1 DSpark draft on gfx1250 TP4: its layers fold the TP all-reduce
    # of o_proj / down_proj into the next Gemma RMSNorm with the MXFP8 output
    # (the k5 one-shot AR + norm + MXFP8 the target's layers already take there,
    # `fused_allreduce_gemma_rms_norm_quant`), which is also what the two-launch
    # draft layer (ATOM_DSPARK_DRAFT_LAUNCHES) needs. gfx950 folds without it
    # (aiter's pull AR). Default off for A/B.
    "ATOM_DSPARK_FUSED_AR": lambda: _flag_env("ATOM_DSPARK_FUSED_AR"),
    # A DSpark P/D producer returns its sampled token in the final prefill step
    # (the path that waits for the ids on the host) instead of a later one. The
    # draft context K/V, commit and transfer-ready event are as before, and so
    # are consumers and PP stages. Off by default.
    "ATOM_DSPARK_PD_IMMEDIATE_OUTPUT": lambda: _flag_env(
        "ATOM_DSPARK_PD_IMMEDIATE_OUTPUT"
    ),
    # With ATOM_DSPARK_PD_IMMEDIATE_OUTPUT: a pass that finishes prompts replies
    # when it is launched, as a pass of middle chunks does, so the engine
    # schedules and prepares the next one while the device runs it. The sampled
    # ids follow in a message of their own and only the output that carries them
    # waits for it (`model_engine.first_tokens`). One stage, one runner a DP
    # rank. 0 (default): the reply waits for the ids.
    "ATOM_DSPARK_PD_REPLY_AT_LAUNCH": lambda: _flag_env(
        "ATOM_DSPARK_PD_REPLY_AT_LAUNCH"
    ),
    # With it: how many ms before the end expected of such a pass the next one
    # is scheduled, so that it still takes in what arrives and lands meanwhile.
    # Must cover the engine's work between two passes. 0: at once.
    "ATOM_DSPARK_PD_SCHEDULE_LEAD_MS": lambda: float(
        os.getenv("ATOM_DSPARK_PD_SCHEDULE_LEAD_MS", "45")
    ),
    # MiniMax-M3.1 DSpark draft context rows: project only the K/V rows of each
    # layer's `qkv_proj` (a row view of the same weight), not the query that the
    # context write drops. Default off for A/B.
    "ATOM_DSPARK_CTX_KV_ONLY": lambda: _flag_env("ATOM_DSPARK_CTX_KV_ONLY"),
    # MiniMax-M3.1 DSpark draft context K/V (one GEMM for every layer): every
    # layer's k_norm + RoPE + cache write in one launch (`LayersKvNormRopeCache`)
    # instead of one a layer. Same bytes. Default on; "0" keeps a launch a layer.
    "ATOM_DSPARK_CTX_KV_ONE_LAUNCH": lambda: _flag_env(
        "ATOM_DSPARK_CTX_KV_ONE_LAUNCH", "1"
    ),
    # DSpark draft context K/V (`compute_draft_kv`, eager after the target
    # forward) on a side stream beside the step's LM head, verify and sampling,
    # joined before the draft reads it (`ModelRunner._compute_draft_kv`). The
    # same kernels on the same inputs, so the same bytes; only where the
    # drafter declares the write collective-free and no KV connector fences the
    # forward's writes (`after_forward`). Default off for A/B.
    "ATOM_DSPARK_CTX_KV_OVERLAP": lambda: _flag_env("ATOM_DSPARK_CTX_KV_OVERLAP"),
    # With ATOM_DSPARK_CTX_KV_OVERLAP, on a decode step of the MiniMax-M3.1
    # draft: the block pass waits for that context K/V write itself, a launch in
    # front of its first K/V write (`StreamGate`, bounded), so its metadata,
    # embedding and first projection run while the write still does. Without it
    # the forward's stream waits ahead of the pass. The same kernels, and the
    # same order of the two K/V writes, so the same bytes. Default off for A/B.
    "ATOM_DSPARK_LATE_CTX_KV_JOIN": lambda: _flag_env("ATOM_DSPARK_LATE_CTX_KV_JOIN"),
    # MiniMax-M3.1 DSpark draft with its window kept as per-request rings
    # (`draft_window_state`): a prefill's context K/V is computed for the rows the
    # rings keep, each request's last ones, not for the prompt in front of them,
    # which the write drops (`DraftWindowStateBuilder.ring_rows`). The fc keeps the
    # kernel of the whole step, so the same bytes. Default off for A/B.
    "ATOM_DSPARK_CTX_RING_ROWS": lambda: _flag_env("ATOM_DSPARK_CTX_RING_ROWS"),
    # MiniMax-M3.1 DSpark draft layers as two launches each around the production
    # paged attention (C4 round 1, `atom/model_ops/dspark_draft_mono.py`): qkv +
    # q/k norm + RoPE + K/V cache write, then gate_up + SwiGLU-OAI + down + the
    # k5 all-reduce + residual + the next layer's norm. gfx1250, TP4, blocks of
    # 1..8 rows, the draft's all-reduces folded into its norms; anything else
    # keeps production. Default on; "0" keeps production.
    "ATOM_DSPARK_DRAFT_LAUNCHES": lambda: _flag_env("ATOM_DSPARK_DRAFT_LAUNCHES", "1"),
    # The most rows a block takes the DSpark draft launches above at: 8, 16 or
    # 32 (two or four requests of a 7- or 8-row block), where the extension's
    # kernels take them (the pre launch's BLOCK_ROWS, the MLP launch's counter
    # block for that size). Default 8, the 1..8-row bound, for A/B.
    "ATOM_DSPARK_DRAFT_ROWS": lambda: _int_env("ATOM_DSPARK_DRAFT_ROWS", 8),
    # MiniMax-M3.1 DSpark draft: sample the block off each rank's vocab shard of
    # the LM head, exchanging (max, id) per position instead of all-gathering the
    # [B * T, V] logits, where `_sharded_markov_sample` allows it. Same ids.
    # Default on; "0" keeps the all-gathered path.
    "ATOM_DSPARK_SHARDED_MARKOV": lambda: _flag_env("ATOM_DSPARK_SHARDED_MARKOV", "1"),
    # MiniMax-M3.1 DSpark draft at TP 1 (DP attention): the greedy block over
    # the whole vocab with each position's tiles folding their bests by
    # atomic_max (`dspark_markov_block_argmax_local`): T + 1 launches for the
    # 2T of the per-position op. Same ids. Default on; "0" keeps the per-position op.
    "ATOM_DSPARK_LOCAL_MARKOV_BLOCK": lambda: _flag_env(
        "ATOM_DSPARK_LOCAL_MARKOV_BLOCK", "1"
    ),
    # A deferred DSpark decode on the Aiter MHA builder (MiniMax-M3.1) takes the
    # previous verify's verdict on the device: the runner builds the step's
    # metadata at the reservation without waiting for the rejected counts, and
    # one launch shifts it by them (`atom/model_ops/spec_decode_shift.py`,
    # `AiterAttentionMetadataBuilder.consumes_device_verdict`). Unset: one
    # engine only (no DP, PP, PCP / SP), the C4 decode it was measured on; "1":
    # a DP-attention group too; "0": off (the host waits for the verdict).
    "ATOM_M3_DEVICE_VERDICT": lambda: _optional_flag_env("ATOM_M3_DEVICE_VERDICT"),
    # A deferred DSpark decode of one engine (no DP, PP, PCP / SP, KV connector)
    # sends the previous step's output once its target is launched, before its
    # sampling and drafting (`ModelRunner._early_output_step`). Default on;
    # "0" sends it at the end of the step.
    "ATOM_DSPARK_EARLY_OUTPUT": lambda: _flag_env("ATOM_DSPARK_EARLY_OUTPUT", "1"),
    "ATOM_SAMPLER_SPLIT_V_MAX_ROWS": lambda: int(
        os.getenv("ATOM_SAMPLER_SPLIT_V_MAX_ROWS", "256")
    ),
    # ...and of at most this many requests (a verification call's rows are its
    # requests' draft positions). Default 8: the small-batch (C4) regime only.
    "ATOM_SAMPLER_SPLIT_V_MAX_REQS": lambda: int(
        os.getenv("ATOM_SAMPLER_SPLIT_V_MAX_REQS", "8")
    ),
    # MiniMax-M3 NVFP4 sparse layers on gfx1250 with a native MXFP8 o_proj: the
    # paged attention writes o_proj's MXFP8 input (E4M3 + E8M0 per 32) instead
    # of its BF16 output, which o_proj then quantized itself. Opt-in for A/B.
    "ATOM_MINIMAX_M3_PA_MXFP8_OUT": lambda: _flag_env("ATOM_MINIMAX_M3_PA_MXFP8_OUT"),
    # Prefill token graphs: an eager region that takes its result tensor from
    # `region_graph.region_output` (MiniMax-M3's MXFP8 attention and its last layer on
    # the rows that are read) writes it into the next segment's buffer, in place of a new
    # tensor and a copy. Same bytes.
    "ATOM_TOKEN_GRAPH_DIRECT_OUTPUT": lambda: _flag_env(
        "ATOM_TOKEN_GRAPH_DIRECT_OUTPUT"
    ),
    # gfx1250 MiniMax-M3 sparse layers: the native-MXFP8 QKV GEMM, the q/k Gemma
    # norm + RoPE and the NVFP4 K/V + index-key inserts in one launch (aiter
    # mxfp8_qkv_norm_rope_nvfp4_insert) for decode-sized token counts. Needs the
    # MXFP8 AR + RMSNorm producer (ATOM_MINIMAX_M3_GLUON_AR_MXFP8=1), the NVFP4
    # K/V pool (ATOM_M3_SPARSE_KV_NVFP4=1) and --index-cache-dtype fp4; any other
    # call keeps the GEMM + fused_qknorm_idxrqknorm. Opt-in for A/B.
    "ATOM_M3_FUSED_QKV_CHAIN": lambda: _flag_env("ATOM_M3_FUSED_QKV_CHAIN"),
    # gfx1250 MiniMax-M3 sparse layers: o_proj's native-MXFP8 GEMM (the PA
    # epilogue's E4M3 + E8M0 input, ATOM_MINIMAX_M3_PA_MXFP8_OUT=1) through aiter's
    # decode-shaped mxfp8_decode_gemm for the token counts it serves; anything else
    # keeps the linear's tuned GEMM. Opt-in for A/B.
    "ATOM_M3_FAST_OPROJ": lambda: _flag_env("ATOM_M3_FAST_OPROJ"),
    # MiniMax-M3's sparse attention on gfx1250 with NVFP4 K/V and an NVFP4 index: the
    # q / k / index norm + RoPE + K / V / index-key insert of a reduced qkv runs on a
    # FlyDSL kernel (mono/gfx1250/qk_norm_insert.py) instead of aiter's
    # fused_qknorm_idxrqknorm. Same bytes.
    "ATOM_MINIMAX_M3_FLY_QK_NORM": lambda: _flag_env("ATOM_MINIMAX_M3_FLY_QK_NORM"),
    # With ATOM_MINIMAX_M3_FLY_QK_NORM, from 2048 rows a step on: the QKV GEMM does
    # the norms, RoPE and inserts in its epilogue (mono/gfx1250/qkv_head_norm.py), one
    # launch for both. Needs the MXFP8 rows the input norms write for a native MXFP8
    # QKV, and an aiter, or an extension, with that GEMM (else the two launches
    # stay). Same bytes.
    # Where it is unset, the name it had in earlier builds is read.
    "ATOM_MINIMAX_M3_QKV_HEAD_NORM": lambda: _flag_env(
        "ATOM_MINIMAX_M3_QKV_HEAD_NORM", os.getenv("M3F_QKV_HEAD_NORM", "0")
    ),
    # With ATOM_MINIMAX_M3_QKV_HEAD_NORM and p_bf16=1 in
    # ATOM_M3_SPARSE_PREFILL_REUSE_OPTS: that epilogue multiplies the q heads by
    # softmax_scale * log2(e), before q's only rounding, on the prefill steps whose
    # attention then takes P = 2**score, and the attention multiplies no score. The
    # index query, K, V and the index keys are the same bytes. Changes q's last bits.
    # Needs an aiter, or an extension, whose GEMM has the factor.
    # Where it is unset, the name it had in earlier builds is read.
    "ATOM_MINIMAX_M3_QKV_SCALED_QUERY": lambda: _flag_env(
        "ATOM_MINIMAX_M3_QKV_SCALED_QUERY", os.getenv("M3F_QKV_SCALED_QUERY", "0")
    ),
    # MiniMax-M3 gfx1250 decode graphs under indexer CP, NVFP4 K/V and
    # ATOM_M3_PA_FUSED_REDUCE: one launch of an extension runs the candidate
    # exchange and the sparse attention behind it (minimax_m3/indexer_cp_attention.py;
    # `minimax_m3.gfx1250.pa_exchange`). Same bytes. Default off.
    "ATOM_M3_CP_PA_EXCHANGE": lambda: _flag_env("ATOM_M3_CP_PA_EXCHANGE"),
    # Stage O (C4 decode, gfx1250 TP4, round 1): a MoE layer whose sparse PA writes
    # the fast o_proj's MXFP8 input runs o_proj + the post-attention k5 all-reduce
    # + residual + Gemma RMSNorm as one launch (aiter `flydsl_oproj_ar`) on the
    # steps production takes the k5 Gluon-order all-reduce for (1..32 rows), with
    # production's bits; every other call keeps production's path
    # (`atom/models/minimax_m3/launch_a.py`). Default on; "0" keeps production.
    "ATOM_M3_STAGE_O": lambda: _flag_env("ATOM_M3_STAGE_O", "1"),
    # MiniMax-M3 gfx1250 decode: the QKV chain and its indexer-CP scores as one
    # launch (aiter `flydsl_aq1`) on the steps it serves. Default off: on the
    # 12-08 rebase stack the launch alone measured 0.045 ms a step slower at 8
    # rows (the paged attention behind it slows down); "1" turns it on.
    "ATOM_M3_AQ": lambda: _flag_env("ATOM_M3_AQ", "0"),
    # ... and the indexer-CP candidate exchange inside that launch (the full AQ),
    # where the launch and the candidate mailbox serve it. Default on; "0" keeps
    # the exchange launch behind the AQ1 launch.
    "ATOM_M3_AQ_EXCHANGE": lambda: _flag_env("ATOM_M3_AQ_EXCHANGE", "1"),
    # ... and a step that does not run the indexer CP (the CP gated by context
    # length: `index_local`) in that launch's local mode, where the extension's
    # launch has one: this rank's own index head over every block and the
    # selection in the launch, no candidate exchange. It engages only with
    # ATOM_M3_AQ, ATOM_M3_CP_SCORE_FLYDSL and the gate on; two requests need the
    # extension at plugin_poc c189face or later. Default off (the launch needs a
    # gate of at most 262144 tokens; measured on MiniMax-M3.1-Flash TP4, DSpark
    # K = 7, only); "1" turns it on, else production's chain and local top-k
    # serve those steps.
    "ATOM_M3_AQ_LOCAL": lambda: _flag_env("ATOM_M3_AQ_LOCAL", "0"),
    # The local AQ on its own: a TP-local decode step (`index_local`, the gate of
    # ATOM_M3_INDEXER_CP_MIN_CTX) of at most this many requests runs the
    # extension's local launch (QKV chain + this rank's own index head over every
    # block + the top-16, one launch), whatever ATOM_M3_AQ / ATOM_M3_AQ_LOCAL
    # say; the indexer-CP steps keep ATOM_M3_AQ's setting. 3-4 requests need the
    # extension's 32-row local launch (LOCAL_MAX_REQS 4). 0 (default): unchanged.
    "ATOM_M3_AQ_LOCAL_REQS": lambda: _int_env("ATOM_M3_AQ_LOCAL_REQS", 0),
    # Diagnostic: each eager local-AQ call also runs production's local top-k
    # on the same inputs and logs how the two selections differ. Default off.
    "ATOM_M3_AQ_LOCAL_CHECK": lambda: _flag_env("ATOM_M3_AQ_LOCAL_CHECK"),
    # MiniMax-M3 gfx1250 decode graphs of 1-16 requests under indexer CP: one launch of
    # an extension runs the QKV chain and this rank's index scores
    # (minimax_m3/indexer_cp_qkv_score.py; `minimax_m3.gfx1250.qkv_score`). Same
    # bytes. Needs ATOM_M3_FUSED_QKV_CHAIN and ATOM_M3_CP_SCORE_FLYDSL. Default off.
    "ATOM_M3_QKV_SCORE": lambda: _flag_env("ATOM_M3_QKV_SCORE"),
    # MiniMax-M3 gfx1250: the fused router GEMM + top-k (aiter
    # `flydsl_moe_router_topk`) from an extension (`ext_kernels` name
    # `minimax_m3.gfx1250.moe_router`, e.g. m31f_mi455's LDS-staged router for
    # 8..32-row decode batches): aiter's arguments and bytes; it serves the
    # calls it takes and hands the rest to aiter's. Default off; "1" with no
    # extension providing it keeps aiter's launch. Read at the first launch.
    "ATOM_M3_EXT_ROUTER": lambda: _flag_env("ATOM_M3_EXT_ROUTER", "0"),
    # MiniMax-M3 gfx1250 TP4 decode: the routed GEMM2, its deferred tail and the
    # all-reduce that takes it as one launch (`mono/gfx1250/moe_tail_ar`), where
    # this aiter's GEMM2 builder serves it. Default on; "0" keeps production's
    # launches (and the MoE front then runs the shared down itself).
    "ATOM_M3_MOE_TAIL_LAUNCH": lambda: _flag_env("ATOM_M3_MOE_TAIL_LAUNCH", "1"),
    # ... and where that launch stands against the shared expert's side stream.
    # "ar" (default): a tail whose addend needs the stream join keeps
    # production's two launches (GEMM2, then the join and the all-reduce).
    # "first": the join in front of the one launch (GEMM2 behind it). "none":
    # no join in a recorded decode graph; the launch waits for the addend's
    # rows itself (the data is its own flag), the step's last layer joins.
    # "none" is for 1-user experiments only: at 16 users one decode step sat
    # in that wait until its bound ran out (257.6 s) in 2 of 2 runs (none in
    # a 1-user run); the model logs a warning when it is set.
    "ATOM_M3_MOE_TAIL_JOIN": lambda: (
        os.getenv("ATOM_M3_MOE_TAIL_JOIN", "ar").strip().lower() or "ar"
    ),
    # MiniMax-M3 MoE front launch (`mf`): the K splits of its shared gate_up, i.e.
    # the sum order of the production kernel it stands in for. 4 (default):
    # split-K 4; 8: the stream kernel's 8 K waves (the 12-08 rebase's aiter runs
    # the shared gate_up that way at 8 rows). Measured on that stack: the same
    # greedy text at 4 and at 8, and 8 costs 3.5 us more a call.
    "ATOM_M3_MF_GATE_UP_SPLIT": lambda: int(
        os.getenv("ATOM_M3_MF_GATE_UP_SPLIT", "4").strip() or "4"
    ),
    # MiniMax-M3's MLPs at TP 1 on gfx1250, on an MXFP8 input of 1024 rows or more:
    # SwiGLU and its MXFP8 quant run in the gate/up GEMM's epilogue
    # (model_ops/minimax_m3/gate_up.py) instead of on its stored bf16 output. The
    # same bytes; the weight is held twice (~38 MB a shared expert).
    "ATOM_MINIMAX_M3_FUSED_GATE_UP": lambda: _flag_env("ATOM_MINIMAX_M3_FUSED_GATE_UP"),
    # Diagnostic: on eager calls, compare the MoE front launch's routes and shared
    # output with production's kernels on the same rows and log the counts.
    "ATOM_M3_MF_CHECK": lambda: _flag_env("ATOM_M3_MF_CHECK"),
    # The kernel behind the MiniMax-M3 launch-A seam: "stage_o" (default, a module
    # of `atom/models/minimax_m3/launch_a_kernels`: o_proj + all-reduce + norm,
    # production's bytes) or "mf" (an extension's, `atom/model_ops/ext_kernels.py`;
    # without one the seam serves stage_o. The MoE front: + router +
    # shared expert; on the 12-08 rebase stack its greedy text differs from
    # production's and it wins only with the MoE tail launch behind it).
    "ATOM_M3_LAUNCH_A_KERNEL": lambda: (
        os.getenv("ATOM_M3_LAUNCH_A_KERNEL", "stage_o").strip() or "stage_o"
    ),
    # MiniMax-M3 NVFP4 sparse decode on gfx1250: merge the top-k window's
    # partitions inside the paged attention (workgroup clusters, or one CTA a
    # row whose wave groups split the pages) instead of the separate PS reduce
    # kernel (`sparse_attn_nvfp4.fused_reduce_split`). Opt-in for A/B.
    "ATOM_M3_PA_FUSED_REDUCE": lambda: _flag_env("ATOM_M3_PA_FUSED_REDUCE"),
    # Its plan-free cluster launch's `xcd_rows` (consecutive sequences a XCD,
    # `sparse_attn_nvfp4._pa_placement`) when positive; 0 (default) keeps a
    # request's rows (8 at MTP 8 with one KV head). The grid pads to xcd_rows x
    # XCDs clusters, so 8 runs 1-4 requests on the first 1-4 XCDs of a 512-CTA
    # grid while 4 spreads them over 2-8 XCDs. MI455X TP4 decode (8 rows a
    # request, top-16), us a launch at 1/2/3/4 requests: 8: 4.4/4.3/4.6/5.2,
    # 4: 3.7/4.0/4.1/4.2. Placement only: the same bytes.
    "ATOM_M3_PA_XCD_ROWS": lambda: _int_env("ATOM_M3_PA_XCD_ROWS", 0),
    # The same launch, by itself or behind the candidate exchange
    # (ATOM_M3_CP_PA_EXCHANGE): every XCD takes the same number of decode rows where
    # that takes two or more off the fullest one (`sparse_attn_nvfp4._even_rows`; 8
    # rows a request on 8 XCDs: 1-6 and 9-12 requests). Placement only: the same
    # bytes. ATOM_M3_PA_XCD_ROWS overrides it. Off by default.
    "ATOM_M3_PA_EVEN_XCDS": lambda: _flag_env("ATOM_M3_PA_EVEN_XCDS"),
    # MiniMax-M3 NVFP4 sparse prefill on gfx1250: aiter's K/V-reuse kernel
    # (`pa_sparse_prefill_nvfp4`: a CTA walks the union of the selected pages of
    # ATOM_M3_SPARSE_PREFILL_REUSE_TQ consecutive tokens) instead of the
    # one-token-a-CTA paged decode, for prefills of at least
    # ATOM_M3_SPARSE_PREFILL_REUSE_MIN_ROWS tokens; BF16 or MXFP8 output. Same
    # result to rounding. On by default: it needs no work plan, where the paged
    # decode refreshes a planner per step for every prefill layer (one plan a
    # 65536-sequence chunk), and is the M3.1 recipes' prefill. 0 keeps the paged
    # decode for A/B.
    "ATOM_M3_SPARSE_PREFILL_REUSE": lambda: _flag_env(
        "ATOM_M3_SPARSE_PREFILL_REUSE", "1"
    ),
    # Tokens a reuse CTA takes; 0 (default): the implementation's own (v1 4,
    # v2 2, v3 8: `sparse_attn_nvfp4.PREFILL_REUSE_TILE_ROWS`).
    "ATOM_M3_SPARSE_PREFILL_REUSE_TQ": lambda: int(
        os.getenv("ATOM_M3_SPARSE_PREFILL_REUSE_TQ", "0")
    ),
    "ATOM_M3_SPARSE_PREFILL_REUSE_MIN_ROWS": lambda: int(
        os.getenv("ATOM_M3_SPARSE_PREFILL_REUSE_MIN_ROWS", "256")
    ),
    # The reuse kernel's implementation: v1, v2 (default, the M3.1 D recipe's:
    # rows batched in one basic block, lazy softmax rebase) or v3 (the tile's
    # rows split over the waves, 8 tokens a CTA; aiter runs v2 on small
    # grids); ATOM_M3_SPARSE_PREFILL_REUSE_OPTS "key=int,..." passes that
    # implementation's options (v2: rebase_log2, waves_per_eu, all_rows,
    # v_hoist, fence, v_wide, ...; v3: mxfp8=1 lets v3 write o_proj's MXFP8
    # input itself instead of running v2 for it; pair_by=1 gives a wave two rows
    # that select the same pages; p_bf16=1 computes P = 2**score in BF16 without a
    # softmax reference, on the layers whose q and k norms bound their scores
    # (`sparse_attn_nvfp4.score_bound`); both change last bits).
    "ATOM_M3_SPARSE_PREFILL_REUSE_IMPL": lambda: os.getenv(
        "ATOM_M3_SPARSE_PREFILL_REUSE_IMPL", "v2"
    ),
    "ATOM_M3_SPARSE_PREFILL_REUSE_OPTS": lambda: os.getenv(
        "ATOM_M3_SPARSE_PREFILL_REUSE_OPTS", ""
    ),
    # MiniMax-M3 prefill index block scores over the NVFP4 index cache on gfx1250:
    # aiter's FlyDSL scorer (`aiter.ops.flydsl.index_score_prefill`) instead of
    # the Triton `_index_block_score_kernel`; the same scores bit for bit, so the
    # same top-k. On by default; 0 keeps the Triton scorer.
    "ATOM_M3_INDEX_SCORE_FLYDSL_PREFILL": lambda: _flag_env(
        "ATOM_M3_INDEX_SCORE_FLYDSL_PREFILL", "1"
    ),
    "ATOM_M3_INDEX_SCORE_FLYDSL_MIN_ROWS": lambda: int(
        os.getenv("ATOM_M3_INDEX_SCORE_FLYDSL_MIN_ROWS", "2048")
    ),
    # MiniMax-M3 prefill indexer over the NVFP4 index cache on gfx1250: aiter's
    # fused FlyDSL scorer + top-16 (`index_topk_prefill_nvfp4`) instead of a
    # scorer and a selector, the scores never written; the same selection.
    # On by default; 0 keeps the scorer and the selector. _OPTS: its launch
    # keywords, "key=int,..." (chunk_blocks; empty: from the grid); aiter
    # validates them.
    "ATOM_M3_INDEX_TOPK_FLYDSL_PREFILL": lambda: _flag_env(
        "ATOM_M3_INDEX_TOPK_FLYDSL_PREFILL", "1"
    ),
    "ATOM_M3_INDEX_TOPK_FLYDSL_PREFILL_OPTS": lambda: os.getenv(
        "ATOM_M3_INDEX_TOPK_FLYDSL_PREFILL_OPTS", ""
    ),
    # MiniMax-M3's prefill block selection on gfx1250, from 2048 queries at 4 index
    # heads: one wave a row selects its 16 blocks and writes its row of the block
    # table (mono/gfx1250/block_topk.py), where aiter's topk_per_row_small_k or the
    # Triton selector and the table's own launch ran; up to 8192 blocks the scorer +
    # this selector also run instead of aiter's fused scorer + top-16. The same blocks
    # in the same order, equal scores included.
    "ATOM_MINIMAX_M3_FLY_BLOCK_TOPK": lambda: _flag_env(
        "ATOM_MINIMAX_M3_FLY_BLOCK_TOPK"
    ),
    # MiniMax-M3 prefill index top-k: the widest tile (blocks, a power of two)
    # the Triton packed selector sorts at once. Same selection at any value.
    # Unset: 256 on gfx1250, else 1024 (`_prefill_topk_block_size_k`).
    "ATOM_M3_PREFILL_TOPK_BLOCK_SIZE_K": lambda: _optional_int_env(
        "ATOM_M3_PREFILL_TOPK_BLOCK_SIZE_K"
    ),
    # MiniMax-M3 gfx1250 FP4 index: the whole decode indexer through aiter's
    # `index_topk_decode_nvfp4` -- the FlyDSL scorer on its length-proportional
    # plan and a wave-a-row FlyDSL selector with the sparse-table emit -- in
    # place of the Triton scorer and `_topk_index_packed_kernel`: the same
    # score bits (the Triton scorer's WMMA pair), so the same ids, order, table
    # and lengths. On by default (0: the Triton path).
    "ATOM_M3_DECODE_INDEX_TOPK_FLYDSL": lambda: _flag_env(
        "ATOM_M3_DECODE_INDEX_TOPK_FLYDSL", "1"
    ),
    # With it: a decode forward's first layer that runs that FlyDSL scorer
    # records the scorer's plan (each workgroup's request, blocks and
    # block-table window) and the later layers read it instead of the lengths
    # and the block table (`index_topk.DecodeScorePlan`): one dependent load
    # round trip less a layer, the same score bits. Needs an aiter with
    # `index_topk_decode_score_plan` (else ignored).
    "ATOM_M3_DECODE_INDEX_SHARED_PLAN": lambda: _flag_env(
        "ATOM_M3_DECODE_INDEX_SHARED_PLAN", "0"
    ),
    # Debug: save rank 0's fresh MiniMax-M3 prefill top-k selections of the
    # first ATOM_M3_DUMP_PREFILL_TOPK_CHUNKS prefill forwards whose longest
    # cached prefix is at least ATOM_M3_DUMP_PREFILL_TOPK_MIN_PREFIX tokens to
    # this directory (`minimax_m3/prefill_topk_dump.py`). Empty = off.
    "ATOM_M3_DUMP_PREFILL_TOPK": lambda: os.getenv(
        "ATOM_M3_DUMP_PREFILL_TOPK", ""
    ).strip(),
    "ATOM_M3_DUMP_PREFILL_TOPK_CHUNKS": lambda: int(
        os.getenv("ATOM_M3_DUMP_PREFILL_TOPK_CHUNKS", "4")
    ),
    "ATOM_M3_DUMP_PREFILL_TOPK_MIN_PREFIX": lambda: int(
        os.getenv("ATOM_M3_DUMP_PREFILL_TOPK_MIN_PREFIX", "8192")
    ),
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
    # MiniMax-M3 at TP 1: a MoE layer's post-attention residual add + Gemma
    # RMSNorm also writes its separate shared expert's native MXFP8 input in the
    # same aiter fused_qk_rmsnorm_group_quant launch (the routed experts take
    # the bf16 row). Same bytes as the gate_up's own quant. Opt-in for A/B.
    "ATOM_M3_TP1_NORM_MXFP8": lambda: _flag_env("ATOM_M3_TP1_NORM_MXFP8"),
    # MiniMax-M3 at TP 1 on gfx1250: both norms of a decoder layer (residual add +
    # Gemma RMSNorm + group-32 MXFP8; with ATOM_M3_TP1_NORM_MXFP8 a MoE layer's
    # post-attention one, which also writes the bf16 row) run on one FlyDSL kernel
    # (mono/gfx1250/gemma_norm.py) instead of ATOM's Triton kernel and aiter's
    # fused_qk_rmsnorm_group_quant, with the bytes a compiled model gets from those.
    "ATOM_MINIMAX_M3_FLY_NORM": lambda: _flag_env("ATOM_MINIMAX_M3_FLY_NORM"),
    # MiniMax-M3 at TP 1 with one rank a MoE on gfx1250, with ATOM_MINIMAX_M3_FLY_NORM: a
    # MoE layer's post-attention norm also writes its row as MXFP4, and the routed experts
    # read that instead of quantizing the bf16 row in a launch of their own (aiter
    # `moe_quantized_input`; steps past 8192 rows). The same bytes. Opt-in for A/B.
    "ATOM_MINIMAX_M3_NORM_FP4_ROWS": lambda: _flag_env("ATOM_MINIMAX_M3_NORM_FP4_ROWS"),
    # MiniMax-M3 at TP 1 with one rank a MoE on gfx1250, with ATOM_MINIMAX_M3_FLY_NORM
    # and ATOM_MINIMAX_M3_MOE_GLUE_FUSION: the routed MoE's gather-reduce (+ routed scale
    # + shared add) runs in the next layer's input-norm launch
    # (mono/gfx1250/kernels/gather_norm.py). The same bytes. Opt-in for A/B.
    "ATOM_MINIMAX_M3_MOE_TAIL_IN_NORM": lambda: _flag_env(
        "ATOM_MINIMAX_M3_MOE_TAIL_IN_NORM"
    ),
    # MiniMax-M3 on one gfx1250 rank with NVFP4 K/V and a v4g_fp4 index: a prefill's last
    # layer writes the K, V and index keys of every row, then runs its attention, MoE and
    # the final norm on each request's last row alone -- on none where the step ends no
    # prompt (model_ops/minimax_m3/last_rows.py). Those rows take the decode kernels, the
    # block selection's too: the logits may differ, by more than rounding where another
    # block makes the cut. Off with a draft model and wherever else the other rows are
    # read (`last_rows.conditions`). Opt-in for A/B.
    "ATOM_MINIMAX_M3_LAST_LAYER_LOGIT_ROWS": lambda: _flag_env(
        "ATOM_MINIMAX_M3_LAST_LAYER_LOGIT_ROWS"
    ),
    # The same for a deployment whose DSpark draft taps the last layer and keeps its
    # window as per-request rings (`draft_window_state`): the rows a prefill reads
    # behind the caches are those that go to a ring, each request's last ones, and the
    # LM head's. They take the prefill kernels, in the attention's own row tiles, and
    # the final norm's residual output is the tap. Every row where another reader is
    # there or the draft keeps no ring (`last_rows.conditions`). Opt-in for A/B.
    "ATOM_MINIMAX_M3_LAST_LAYER_RING_ROWS": lambda: _flag_env(
        "ATOM_MINIMAX_M3_LAST_LAYER_RING_ROWS"
    ),
    # MiniMax-M3 at TP 1 on gfx1250, with ATOM_M3_TP1_NORM_MXFP8, the fused router
    # (ATOM_MINIMAX_M3_MOE_FRONT_FUSION), ATOM_MINIMAX_M3_MOE_ROUTED_FIRST, the glue
    # epilogue and the dual stream: a MoE layer's post-attention residual add +
    # Gemma RMSNorm runs in the router's launch (aiter flydsl_moe_norm_router_topk:
    # a 16-row tile's cluster normalizes its rows, then routes them), one launch
    # and one kernel boundary fewer on the main stream. The shared expert's MXFP8
    # input stays the norm kernel's, launched on the shared expert's stream. Same
    # bytes when aiter's AITER_MOE_NORM_ROUTER_ARITH names the norm kernel's
    # arithmetic (its op test's --probe says which). Opt-in for A/B.
    "ATOM_M3_NORM_ROUTER_FUSION": lambda: _flag_env("ATOM_M3_NORM_ROUTER_FUSION"),
    # MiniMax-M3 EP decode at TP 1 (DP attention) on gfx1250, with the one-launch
    # EP combine tail and an MXFP8 next input norm: a MoE layer's combine tail runs
    # in the next layer's input-norm launch (residual add + Gemma RMSNorm + MXFP8,
    # mono/gfx1250/ep_combine_tail.ep_tail_input_norm) instead of two launches.
    # With ATOM_MINIMAX_M3_FLY_NORM the same bytes; without it the residual is, and the
    # norm's square sum is summed in another order (rare one-step E4M3 / E8M0
    # differences). Opt-in for A/B.
    "ATOM_MINIMAX_M3_EP_TAIL_NORM": lambda: _flag_env("ATOM_MINIMAX_M3_EP_TAIL_NORM"),
    # The most tokens a rank of a step whose EP combine runs as ATOM's one-launch tail
    # (mono/gfx1250/ep_combine_tail.py), and with ATOM_MINIMAX_M3_EP_TAIL_NORM inside
    # the next input norm. Unset: 2048, decode and verify steps. A prefill server sets
    # its step size (16384).
    "ATOM_MINIMAX_M3_EP_TAIL_MAX_ROWS": lambda: _optional_int_env(
        "ATOM_MINIMAX_M3_EP_TAIL_MAX_ROWS", min_value=1
    ),
    # With ATOM_MINIMAX_M3_EP_TAIL_NORM: the fewest rows of a step whose combine
    # tail is deferred into the next input norm (under DP every rank runs the
    # group's height, so these are the step's rows, not a rank's own requests).
    # Unset: mono/gfx1250/ep_combine_tail.TAIL_NORM_MIN_ROWS (64), where the fused
    # launch -- one workgroup a row -- started to win on DP4 / EP4. An A/B knob
    # for layouts whose ranks run fewer rows (DEP8); read at construction.
    "ATOM_MINIMAX_M3_EP_TAIL_NORM_MIN_ROWS": lambda: _optional_int_env(
        "ATOM_MINIMAX_M3_EP_TAIL_NORM_MIN_ROWS", min_value=1
    ),
    # MiniMax-M3 EP decode on aiter's gfx1250 MegaMoE (ATOM_MORI_V2, compact
    # dispatch + fused-scatter combine): its MXFP8 shared expert runs inside
    # MegaMoE (aiter SharedExperts: gate/up on the stage-1 kernel's workgroups
    # during the dispatch wait, down beside GEMM2) instead of the second-stream
    # shared MLP; the glue epilogue still adds its output in the one-launch
    # combine tail. Needs a 1x32 MXFP8 shared expert and aiter's
    # shared_add_by_caller. Not bitwise the side-stream MLP (other GEMM
    # kernels). Read at construction. Opt-in.
    "ATOM_M3_MEGA_FUSED_SHARED": lambda: _flag_env("ATOM_M3_MEGA_FUSED_SHARED"),
    # The one-launch EP combine tail (plain or with the next input norm): its
    # cross-device barrier pushes the phase to the peers before the arrival
    # fetch-add, which moves off the polling wave (kernels/ep_combine_tail.py,
    # `early_push`). Same protocol and bytes. Read per launch build. Opt-in.
    "ATOM_M3_EP_TAIL_EARLY_PUSH": lambda: _flag_env("ATOM_M3_EP_TAIL_EARLY_PUSH"),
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
    # MiniMax-M3.1's sharded greedy DSpark block (TP 4, up to 64 requests,
    # up to 8 positions, Markov rank 256) in one persistent launch per rank
    # (`dspark_markov_persistent`): the ranks push each position's packed
    # (max, id) words into each other's slots over HIP IPC instead of a launch
    # and an all-gather per position. The same ids. "0" keeps the per-position
    # launches. Read when the block buffers are built (eagerly, before capture).
    "ATOM_DSPARK_MARKOV_PERSISTENT": lambda: (
        os.getenv("ATOM_DSPARK_MARKOV_PERSISTENT", "1") == "1"
    ),
    # Lossless speculative sampling: the DSpark draft samples its block from q
    # and the verify accepts by the probability ratio (u * q < p). Off by
    # default; needs an aiter with ROCm/aiter#6954 under TP; where it arms,
    # ATOM_ENABLE_RELAXED_MTP is refused. See docs/model_ops_guide.md.
    "ATOM_SPEC_LOSSLESS_SAMPLING": lambda: _flag_env("ATOM_SPEC_LOSSLESS_SAMPLING"),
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
    # MiniMax-M3 TP: every rank keeps the whole embedding table (2.29 GiB at 200064 x 6144) beside its shard, so
    # the target's and the DSpark block's embeddings are local lookups without an all-reduce. The table comes out of the
    # KV cache: MI455X TP4 at --gpu-memory-utilization 0.9 has 161969 KV blocks instead of 164141 (-1.3 %).
    "ATOM_M3_EMBED_FULL": lambda: _flag_env("ATOM_M3_EMBED_FULL"),
    # With ATOM_M3_EMBED_FULL (and, for the target, ATOM_M3_L0_AQ): the lookup, the first layer's Gemma RMSNorm and the
    # MXFP8 quantize of its QKV input in one launch, for the DSpark block (1: the bytes of its two
    # launches) and also the target (2: aiter's norm sums in another order, so a rare last bit may move);
    # model_ops/embed_norm_mxfp8.py.
    "ATOM_M3_EMBED_NORM": lambda: _int_env("ATOM_M3_EMBED_NORM", 0),
    # With ATOM_DSPARK_CTX_FC_SHARD, 8 context rows: the fc columns' all-gather, the norm + MXFP8, the K/V GEMM and
    # every context layer's k_norm + RoPE + cache write in one launch (model_ops/ctx_kv_tail.py).
    "ATOM_DSPARK_CTX_KV_TAIL": lambda: _flag_env("ATOM_DSPARK_CTX_KV_TAIL"),
    # The dense layers' one launch (ATOM_M3_DMF) also runs the next layer's input all-reduce + norm + MXFP8 (its ``ar2``).
    "ATOM_M3_DMF_AR2": lambda: _flag_env("ATOM_M3_DMF_AR2"),
    # The forward's last all-reduce + final norm writes the runner's outputs and the last DSpark tap itself, no copy
    # launches (model_ops/last_ar.py).
    "ATOM_M3_LAST_AR": lambda: _flag_env("ATOM_M3_LAST_AR"),
    # The DSpark draft layer's pre launch and its paged attention in one launch (model_ops/dspark_draft_mono.py).
    "ATOM_DSPARK_DRAFT_PREPA": lambda: _flag_env("ATOM_DSPARK_DRAFT_PREPA"),
    # With ATOM_DSPARK_CTX_KV_OVERLAP and ATOM_M3_EMBED_NORM, one request a step: the draft block's metadata and first
    # launch run beside the context K/V write; the forward's stream waits for that write behind them.
    "ATOM_DSPARK_LATE_JOIN": lambda: _flag_env("ATOM_DSPARK_LATE_JOIN"),
    # DSpark on the device verdict (ATOM_M3_DEVICE_VERDICT), one request a step: the deferred ids' fill, the metadata
    # shift and the sparse rows' valid-column map in one launch (model_ops/step_prologue.py).
    "ATOM_M3_STEP_PROLOGUE": lambda: _flag_env("ATOM_M3_STEP_PROLOGUE"),
    # MiniMax-M3 TP, gfx1250: an all-greedy verify step takes the LM head and its rows' greedy ids over every rank in
    # one launch (model_ops/lm_head_pick.py), no logits.
    "ATOM_M3_LM_HEAD_PICK": lambda: _flag_env("ATOM_M3_LM_HEAD_PICK"),
    # DSpark on gfx1250, one request a step: the draft's LM head and the whole greedy Markov block in one resident
    # launch a TP rank (model_ops/lm_head_markov.py).
    "ATOM_DSPARK_HEAD_MARKOV": lambda: _flag_env("ATOM_DSPARK_HEAD_MARKOV"),
    # With ATOM_DSPARK_CTX_KV_OVERLAP: the context FC (377 MB) runs in order ahead of the LM head instead of beside it
    # (both are bandwidth bound), only the short rest of the context write on the side stream.
    "ATOM_DSPARK_CTX_FC_FIRST": lambda: _flag_env("ATOM_DSPARK_CTX_FC_FIRST"),
    # With ATOM_DSPARK_DRAFT_LAUNCHES, a 7-row draft block: everything after a draft layer's attention (o_proj, both
    # all-reduces + norms, the MLP) in the one resident launch an extension provides (dspark_draft_mono.layer_launch).
    "ATOM_DSPARK_DRAFT_LAYER": lambda: _flag_env("ATOM_DSPARK_DRAFT_LAYER"),
    # The five draft layers of one request's 7-row block in one resident launch (dspark_draft_mono.block_launch).
    "ATOM_DSPARK_DRAFT_BLOCK": lambda: _flag_env("ATOM_DSPARK_DRAFT_BLOCK"),
    # MiniMax-M3 dense layers at one request x 8 rows (gfx1250 TP4): o_proj, all-reduce + norm and the MLP in the one
    # launch an extension provides (models/minimax_m3/dense_mf.py).
    "ATOM_M3_DMF": lambda: _flag_env("ATOM_M3_DMF"),
    # MiniMax-M3's first layer at one request x 8 rows: QKV, norm / RoPE / inserts and index scores in the AQ launch of
    # the later layers, its QKV summed in the K order of the GEMM that serves the layer otherwise (the same bytes).
    "ATOM_M3_L0_AQ": lambda: _flag_env("ATOM_M3_L0_AQ"),
    # The context fc of one verified block (8 rows): each TP rank a quarter of the output columns, then gathered; the
    # replicated fc's bytes (model_ops/ctx_fc_shard.py).
    "ATOM_DSPARK_CTX_FC_SHARD": lambda: _flag_env("ATOM_DSPARK_CTX_FC_SHARD"),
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
    # One log line per target forward (needs the device timer): the wall clock
    # at its launch, host launch time (wall and thread CPU) and GPU time. Off by default.
    "ATOM_FORWARD_LAUNCH_LOG": lambda: _flag_env("ATOM_FORWARD_LAUNCH_LOG"),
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
    # Under "all2all", an all-greedy verify (no logprobs, structured output,
    # required channel or relaxed acceptance) takes each row's greedy pick off
    # the all_to_all's receive (`dp_head_picks`) instead of the [rows, V]
    # logits: no permute copy, row gathers or topk launches; the same ids and
    # collectives. 0 (the default) keeps the logits: under a mixed prefill +
    # decode load (DEP4, 64 GSM8K requests at once) the picks path left two DP
    # ranks in its all_to_all while the other two went on to the next step's
    # DP metadata all_gather (NCCL watchdog abort after 600 s); off until that
    # divergence is fixed.
    "ATOM_DP_LM_HEAD_PICKS": lambda: (
        os.getenv("ATOM_DP_LM_HEAD_PICKS", "0").lower() in ("1", "true")
    ),
    # A DSpark draft's target taps captured into the column blocks of one
    # [tokens, taps * hidden] buffer instead of one buffer a tap, so the FC
    # reads them joined (`DSparkDraft.concat_taps`) without the eager
    # torch.cat of every step's rows: the same bytes. Every tap on this PP
    # stage, no context parallelism; a mono runner refuses the strided
    # buffers (its steps then take the original path). 0 (default): a buffer
    # a tap.
    "ATOM_DSPARK_JOINED_TAPS": lambda: (
        os.getenv("ATOM_DSPARK_JOINED_TAPS", "0").lower() in ("1", "true")
    ),
    # A DSpark decode graph's hidden states and target taps read where its
    # forward wrote them, held with the recording (`ModelRunner._graph_outputs`,
    # `keep_taps`), instead of copied into the capture buffers: a target whose
    # all-reduces write the taps (MiniMax-M3 at up to 128 rows), whose decode
    # graphs then record the eager forward. The same bytes; about 74 KB a row
    # of every recorded size at 6144 columns. Default off for A/B.
    "ATOM_DSPARK_TAPS_BY_REF": lambda: _flag_env("ATOM_DSPARK_TAPS_BY_REF"),
    # The taps of separate buffers joined for the FC (`DSparkDraft.concat_taps`)
    # by `join_columns` (one launch, a workgroup a row and 4 KB tile) instead of
    # torch.cat. The same bytes; taps it does not take keep torch.cat. Default
    # off for A/B.
    "ATOM_DSPARK_TAP_JOIN_LAUNCH": lambda: _flag_env("ATOM_DSPARK_TAP_JOIN_LAUNCH"),
    # The DEP8 vocab shard (25008 x 6144) of the all2all DP-sharded LM head:
    # the top row count `lm_head_wide` serves it at (its range 64..192 by
    # default); above it, and at 0 throughout, `tgemm.mm` serves the shard,
    # with the bf16 table's tuned rows where it holds them.
    "ATOM_LM_HEAD_WIDE_SHARD_MAX_ROWS": lambda: int(
        os.getenv("ATOM_LM_HEAD_WIDE_SHARD_MAX_ROWS", "192")
    ),
    # The replicated full-vocabulary head (200064 x 6144) at 193..384 rows on
    # gfx1250: two launches of the wide head, which stops at 192 rows, over the
    # halves of the rows, instead of tgemm.mm's 128-row tiles; the same bytes. A
    # DP decode rank's DSpark draft head (7 rows a request) passes 192 rows at
    # 28 requests. Opt-in.
    "ATOM_LM_HEAD_WIDE_SPLIT": lambda: _flag_env("ATOM_LM_HEAD_WIDE_SPLIT"),
    # The DP-sharded decode head (ATOM_DP_LM_HEAD_MODE allgather / all2all /
    # argmax) serves a step only while its DP-agreed padded height (each rank's
    # running_tokens) is at most this many rows; a taller step runs the
    # replicated head on the rank's own rows. 0 (default): no bound.
    "ATOM_DP_LM_HEAD_SHARD_MAX_ROWS": lambda: max(
        0, int(os.getenv("ATOM_DP_LM_HEAD_SHARD_MAX_ROWS", "0"))
    ),
    # An all-greedy verify (`dp_greedy_verify`: no logprobs, structured output,
    # required channel, relaxed acceptance or context parallelism) that reaches
    # the logits path (no verify head, the DP picks off or not this head) takes
    # every row's greedy id in one `topk_select(logits, 1, tie="low")` over the
    # LM head's rows and verifies on them (`RejectionSampler.forward_row_ids`),
    # instead of gathering the target rows and the bonus rows out of the logits
    # (two index_selects of [rows, V]) and taking each one's argmax: the
    # rejection sampler and the greedy bonus sampler both pick a row by that
    # call, so the ids are the same. Local to the rank: no collective changes.
    # 0 (default) keeps the gathers.
    "ATOM_GREEDY_VERIFY_ROW_IDS": lambda: (
        os.getenv("ATOM_GREEDY_VERIFY_ROW_IDS", "0").lower() in ("1", "true")
    ),
    # With ATOM_DP_LM_HEAD_PICKS, on a step whose every DP rank verifies all
    # greedy (a DP-AND voted in the step's DP sync, one more int a rank), each
    # rank reduces its vocab shard to each row's (max, id) and the group
    # all-gathers those [dp x rows, 2] instead of all_to_all-ing the [rows, V/dp]
    # logits; the same ids. Every other step keeps the logits exchange, on every
    # rank alike. 0 (default): the field is not sent and nothing changes.
    "ATOM_DP_LM_HEAD_PICKS_EXCHANGE": lambda: (
        os.getenv("ATOM_DP_LM_HEAD_PICKS_EXCHANGE", "0").lower() in ("1", "true")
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
    # Backend of the per-step packed DP metadata all_gather (ForwardMode.decide):
    # "gloo" (CPU group) or "rccl" (the DP device group; RCCL selects the
    # transport for the machine topology). Set identically on every DP rank.
    "ATOM_DP_SYNC_BACKEND": _dp_sync_backend_env,
    # Debug: every N device-backend syncs also run the gloo all_gather and raise
    # on any mismatch (0 = off). Set identically on every DP rank.
    "ATOM_DP_SYNC_VERIFY": _dp_sync_verify_env,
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
    # --prefill-admit-policy adaptive only (off by default, "1" enables): under a
    # sustained backlog the throughput rule alone decides the cycle, without the
    # 40-decision floor; the floor then bounds only the product rule
    # (`PrefillDelayer._adapt_decide`, the module-level comment of
    # prefill_delayer.py).
    "ATOM_PREFILL_ADAPTIVE_BACKLOG_NO_FLOOR": lambda: _flag_env(
        "ATOM_PREFILL_ADAPTIVE_BACKLOG_NO_FLOOR"
    ),
    # Order of the waiting queue at prefill admission (`Scheduler._order_waiting`).
    # "fcfs": arrival order. "cached_first": the fewest prompt tokens left to
    # compute (prompt minus the HBM prefix hit or the offload tier's known
    # prefix) first, ties by arrival; a request waiting
    # ATOM_PREFILL_ORDER_MAX_WAIT_S or longer goes first, in arrival order.
    # A request the LMCache offload tier has not been asked about yet ranks by
    # the scheduler's pin-free record of the tier's chunks (prehashed saves and
    # a tier size estimate needed, `offload/tier_index.py`).
    "ATOM_PREFILL_ORDER": lambda: os.getenv("ATOM_PREFILL_ORDER", "fcfs").strip(),
    "ATOM_PREFILL_ORDER_MAX_WAIT_S": lambda: _finite_float_env(
        "ATOM_PREFILL_ORDER_MAX_WAIT_S", 60.0, allow_zero=True
    ),
    # Under "cached_first": the share of a pass's prefill budget kept from the
    # running prefills' next chunks for short ready requests at the head of the
    # waiting queue. 0: none is kept. The scheduler caps it at 0.75.
    "ATOM_PREFILL_SHORT_LANE": lambda: _finite_float_env(
        "ATOM_PREFILL_SHORT_LANE", 0.0, allow_zero=True
    ),
    # One engine that prefills and decodes (no DP group, PP or RapidServe): how long, in
    # ms, the schedule of the next pass waits behind the start of the last one
    # (`model_engine.late_plan`), so that the requests which follow the outputs it
    # brought are in it. For a pass of 16384 prefill tokens or more, less in proportion
    # behind a shorter one. 0: it does not wait.
    "ATOM_PREFILL_LATE_PLAN_MS": lambda: _finite_float_env(
        "ATOM_PREFILL_LATE_PLAN_MS", 0.0, allow_zero=True
    ),
    # Opt-in. Bound on the requests an engine admits with an offload tier load
    # not yet terminal (`Scheduler._parked_load_limit`): "auto" derives it on a
    # P/D producer from the tier's load lanes (2 x load threads x PP stages);
    # N > 0 bounds at N on any engine whose tier counts its lanes; unset, 0 or
    # -1: seats alone.
    "ATOM_MAX_PARKED_LOADS": _max_parked_loads_env,
    # A P/D producer whose per-request state holds only trailing positions (a
    # DSpark draft window ring): the forward that finishes a prompt runs to its
    # end instead of stopping at the last block boundary for the checkpoint, and
    # the image of that boundary is copied behind it, out of a ring that still
    # holds every row a resume there reads. A prompt it cannot do that for keeps
    # its last block in a forward of its own. 0 (default): every prompt does.
    "ATOM_PREFILL_JOIN_LAST_BLOCK": lambda: _flag_env("ATOM_PREFILL_JOIN_LAST_BLOCK"),
    # Memoise a waiting request's prefix walk across the per-tick probes (the
    # delayer, the DP chunk-cost estimate; `BlockManager.can_allocate_memoized`).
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
    # Torch intra-op threads of each model-runner worker (`torch.set_num_threads`,
    # `numa_utils.cap_worker_threads`). "" or 0 leaves the count to the cap (4
    # when the deployment runs more than one worker, unless OMP_NUM_THREADS /
    # MKL_NUM_THREADS set one); a positive integer wins over both. Not a
    # positive integer: logged and ignored.
    "ATOM_WORKER_TORCH_THREADS": lambda: os.getenv(
        "ATOM_WORKER_TORCH_THREADS", ""
    ).strip(),
    # Host waits on GPU work (atom/utils/host_wait.py), all off by default. 1:
    # model-runner workers and P/D send processes take
    # hipDeviceScheduleBlockingSync before their first queue.
    "ATOM_HIP_BLOCKING_SYNC": lambda: _flag_env("ATOM_HIP_BLOCKING_SYNC", "0"),
    # > 0: the background waits (Store save / load fences, the state tier's
    # staged copies, the last PP stage's sampled ids, the P/D send relay) poll
    # query() with this many us of sleep in between; 0 = synchronize().
    "ATOM_HOST_WAIT_POLL_US": lambda: _int_env("ATOM_HOST_WAIT_POLL_US", 0),
    # > 0: the same for a PP stage's forward thread waiting at its
    # forward_vars slot gate (`ModelRunner._gate_staging_reuse`).
    "ATOM_GATE_WAIT_POLL_US": lambda: _int_env("ATOM_GATE_WAIT_POLL_US", 0),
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
    # The PP head's GIL switch interval in seconds; unset or 0 keeps CPython's 5 ms.
    "ATOM_HEAD_SWITCH_INTERVAL": lambda: _finite_float_env(
        "ATOM_HEAD_SWITCH_INTERVAL", 0.0, allow_zero=True
    ),
    # PP stage boundary over HIP IPC (`pp_ipc.py`) on a MiniMax-M3 P/D prefill
    # producer at PP4 with one rank a stage on gfx950; 0 keeps NCCL everywhere.
    "ATOM_PP_IPC": lambda: os.getenv("ATOM_PP_IPC", "1") == "1",
    # Over the NCCL stage boundary, a prefill-only P/D producer's last stage
    # with one rank a stage reports a batch's sampled ids after launching the
    # next forward, as the IPC boundary's always does
    # (`pp_engine_core.pp_last_async_out_over_nccl`). Opt-in: unmeasured.
    "ATOM_PP_LAST_ASYNC_OUT": lambda: _flag_env("ATOM_PP_LAST_ASYNC_OUT"),
    # How the layers split across PP stages when VLLM_PP_LAYER_PARTITION (an
    # explicit list, which always wins) is unset: "even" (default) by count;
    # "kv_balanced" for the split whose largest per-stage KV bytes per token is
    # smallest, which the drafter's KV on the last stage caps under "even".
    # See atom/models/pp_partition.py.
    "ATOM_PP_LAYER_PARTITION": lambda: _pp_layer_partition_mode(),
    # kv_balanced: layers a stage may hold above the even split's largest
    # stage, i.e. how much compute balance it may trade for KV pool.
    "ATOM_PP_PARTITION_MAX_EXTRA_LAYERS": lambda: max(
        0, _int_env("ATOM_PP_PARTITION_MAX_EXTRA_LAYERS", 1)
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
    # Renew waiting requests' Store leases before admission, default off.
    # The keeper and ATOM_STORE_ASYNC_RENEW have separate ticket lifecycles.
    "ATOM_STORE_LEASE_KEEPER": lambda: _flag_env("ATOM_STORE_LEASE_KEEPER"),
    # Extend the keeper to the requests Phase 2 can reach, default off.
    "ATOM_STORE_KEEP_REACH": lambda: _flag_env("ATOM_STORE_KEEP_REACH"),
    # Run scheduler Store RPCs in a helper process, default off.
    "ATOM_STORE_LOOKUP_PROCESS": lambda: _flag_env("ATOM_STORE_LOOKUP_PROCESS"),
    # Opt-in (default off). Mooncake Store only: a request's KV saves go out
    # batch by batch, several in flight at once, and next to a state tier its
    # KV saves take no count bound unless one is set. Off: one save of a
    # request in flight, and a state tier's KV saves share its stores' bound.
    "ATOM_STORE_UNCAPPED_SAVES": lambda: _flag_env("ATOM_STORE_UNCAPPED_SAVES"),
    # On by default. A draft window on the Mooncake Store may have one image
    # store in flight per state slot; 0: its image stores take the state
    # stores' bound alone.
    "ATOM_STORE_WINDOW_STORES_PER_SLOT": lambda: _flag_env(
        "ATOM_STORE_WINDOW_STORES_PER_SLOT", "1"
    ),
    # Opt-in (default off). Mooncake Store only: a load's in-place unpacks are
    # enqueued on the forward's stream without a host fence; their slots come
    # back once each window's event completed.
    "ATOM_STORE_DEFER_UNPACK": lambda: _flag_env("ATOM_STORE_DEFER_UNPACK"),
    # With it: the share (0-1) of the usable load region deferred windows may
    # hold; a window past it is unpacked with a fence.
    "ATOM_STORE_DEFER_UNPACK_MAX_FRAC": lambda: min(
        1.0,
        _finite_float_env("ATOM_STORE_DEFER_UNPACK_MAX_FRAC", 0.75, allow_zero=True),
    ),
    # With OFFLOAD_PROFILE or the deferred unpack: time every Nth in-place
    # unpack kernel with a pair of GPU timing events ([UNPACK-PROF]); 0: none.
    "ATOM_STORE_UNPACK_GPU_TIMING_EVERY": lambda: _nonnegative_int_env(
        "ATOM_STORE_UNPACK_GPU_TIMING_EVERY", 8
    ),
    # Opt-in (default off), experimental. Mooncake Store only: stage packs and
    # unpacks on side streams instead of the forward's stream. Risk of an
    # engine hang with persistent kernels (`STAGES_ON_FORWARD_STREAM`).
    "ATOM_STORE_SIDE_STREAM_COPY": lambda: _flag_env("ATOM_STORE_SIDE_STREAM_COPY"),
    # Opt-in (default off). Offload promotion: publish a loaded prefix into
    # the HBM cache index with the prompt's block-hash chain (the one admission
    # built, or the frontend's when adopted) instead of rehashing every loaded
    # block on the scheduler thread. Used only when the chain continues from
    # the same parent; otherwise the blocks are rehashed as before.
    "ATOM_OFFLOAD_PUBLISH_PROMPT_CHAIN": lambda: _flag_env(
        "ATOM_OFFLOAD_PUBLISH_PROMPT_CHAIN"
    ),
    # Running-plus-queued save bound. None means unset: the connector then
    # derives max(2, 2 * OFFLOAD_COPY_WORKERS) (a state tier's stores x PP where
    # the tier spans the stages, which its KV saves share unless
    # ATOM_STORE_UNCAPPED_SAVES lifts it), and the scheduler's state tier
    # behind a connector that sets none uses 2. A kv_connector_extra_config
    # "max_pending_saves" takes precedence.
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
    # A pool the DP ranks share (`umbp_pool`): start a waiting request's copy
    # from another rank's pool on any scheduler tick, and keep a request whose
    # copy is in flight out of the prefillable count. 0 starts the copy when
    # admission or the prefillable probe first reaches the request.
    "ATOM_POOL_EARLY_COPY": lambda: os.getenv("ATOM_POOL_EARLY_COPY", "1") == "1",
    # A UMBP pool: asking other pools for a prefix (the probe, then the grant
    # of destination blocks, which UMBP makes room for by evicting) runs on the
    # pool's ask threads, and a later pass commits the answer and starts the
    # copy (`UmbpL1Pool.advance_asks`). The scheduler then never waits for
    # either RPC. Until the commit the blocks the grant may take are not free
    # here (and count in ATOM_POOL_COPY_BUDGET at that bound), and a block
    # taken here meanwhile is no destination. On a PP head the answers are
    # also committed while the pipeline is full. 0 (default): the ask runs on
    # the scheduler's thread.
    "ATOM_POOL_ASK_ASYNC": lambda: _flag_env("ATOM_POOL_ASK_ASYNC"),
    # A P/D producer whose pool copies from others: the pool's bookkeeping (take
    # requests in, free what was sent, ask other pools, index what landed, tell
    # the service) runs on the engine thread while it waits for a forward, not
    # between two (`kv_transfer.pool.midforward`). With synchronous asks their
    # RPCs run there too. 0 (default): all of it between two forwards.
    "ATOM_POOL_MIDFORWARD": lambda: _flag_env("ATOM_POOL_MIDFORWARD"),
    # With ATOM_POOL_MIDFORWARD, one engine without DP: a pass that has other work
    # leaves the answered asks that need blocks to the forward it sends, as under
    # DP. 0 (default): only under DP, where a forward or a dummy follows every
    # pass; one engine's passes take every answer themselves, and a grant evicts
    # at UMBP between two forwards.
    "ATOM_POOL_MIDFORWARD_HOLD_ASKS": lambda: _flag_env(
        "ATOM_POOL_MIDFORWARD_HOLD_ASKS"
    ),
    # PAGE checkpoint images of a draft window kept as per-request state: the
    # stage holding the ring sums each image's bytes by (region, entry) as it
    # stores it and checks a restore against those sums, counting mismatches
    # and restores of images it never summed (logged every 256 copy batches).
    # A diagnostic for images that leave HBM and come back (a UMBP pool's
    # image layer); costs a reduction over each image on the device, and the
    # sums of up to 4096 images. 0 (default): off, and ops carry no hash.
    "ATOM_STATE_IMAGE_VERIFY": lambda: _flag_env("ATOM_STATE_IMAGE_VERIFY"),
    # With the early copy: a rank whose waiting requests are all mid-copy has
    # the group hold its prefill for it (within the delayer's bounds). 0 counts
    # that rank as blocked, so the group fires and it runs a dummy prefill.
    "ATOM_POOL_COPY_HOLDS_PREFILL": lambda: (
        os.getenv("ATOM_POOL_COPY_HOLDS_PREFILL", "1") == "1"
    ),
    # With ATOM_POOL_ASK_ASYNC: only the probe runs on the ask threads, and the
    # pass that takes in its answer gets the blocks itself. A grant sent beside
    # the scheduler's claims and releases evicts prefix blocks they have just
    # used, before UMBP hears of it: the prefix then has a hole, and its next
    # turn recomputes everything behind it. 0 (default): both run there.
    "ATOM_POOL_ASK_PROBE_ONLY": lambda: _flag_env("ATOM_POOL_ASK_PROBE_ONLY"),
    # A pool the DP ranks share: on a pass where no rank of the group has
    # anything to run and this rank's waiting requests are all mid-copy, wait
    # this long at most (milliseconds) for those copies and admit what landed
    # in the same pass. Otherwise the pass runs a dummy step on every rank and
    # the copy is only seen after it. 0 never waits.
    "ATOM_POOL_COPY_WAIT_MS": lambda: _int_env("ATOM_POOL_COPY_WAIT_MS", 300),
    # A pool the DP ranks share: a pass waits this long at most (milliseconds,
    # one budget a pass) for the copies its waiting requests are held back
    # for, indexes what landed and schedules those requests in the same pass.
    # A copy takes milliseconds, a pass ends in a step of hundreds: without
    # the wait a request whose prefix is copied in starts one step late. 0
    # never waits: a copy is indexed at the top of the next pass.
    "ATOM_POOL_COPY_INPASS_WAIT_MS": lambda: _int_env(
        "ATOM_POOL_COPY_INPASS_WAIT_MS", 20
    ),
    # A pool the DP ranks share: the prefill delayer's pending tokens count a
    # waiting request past its prefix hit in this rank's pool (the admission
    # probe), not at its whole prompt. Fuller prefill forwards, later first
    # tokens. Off: the upper bound every other configuration uses.
    "ATOM_POOL_PROBED_PENDING": lambda: (
        os.getenv("ATOM_POOL_PROBED_PENDING", "0") == "1"
    ),
    # A pool the DP ranks share: when a waiting request's prefix is asked for
    # from other ranks, mark what this rank already holds of it as just used.
    # Under eviction pressure that part is this rank's oldest copy of the
    # prefix and would be evicted to make room for the rest.
    "ATOM_POOL_REFRESH_LOCAL_PREFIX": lambda: (
        os.getenv("ATOM_POOL_REFRESH_LOCAL_PREFIX", "1") == "1"
    ),
    # A pool is asked for a request's prefix once (`_fetch_shared_prefix`), on
    # the request's first walk, which with ATOM_PREFILL_ORDER=cached_first is
    # the tick it arrives. A request that then waits longer than the pool keeps
    # free blocks finds the copy evicted at admission and recomputes it. With
    # this set, admission asks again for a request last asked this many seconds
    # ago or longer (only what is missing locally is copied). 0 asks once.
    "ATOM_POOL_COPY_REASK_S": lambda: _finite_float_env(
        "ATOM_POOL_COPY_REASK_S", 0.0, allow_zero=True
    ),
    # A pool the DP ranks share: a copy brought in for a waiting request (and
    # the local part `ATOM_POOL_REFRESH_LOCAL_PREFIX` refreshes) is released
    # tail first, so the head of the prefix is the most recently used. Off
    # (default): head first, which makes the prefix's first copied block the
    # pool's coldest, and the first slots any later grant evicts -- one evicted
    # block there and the request hits nothing past its local part.
    "ATOM_POOL_COPY_TAIL_FIRST": lambda: _flag_env("ATOM_POOL_COPY_TAIL_FIRST"),
    # A pool the DP ranks share: seconds a copy that landed stays held for the
    # request it was made for, so other requests' grants cannot evict it before
    # that request is admitted (its `allocate` then claims the blocks and the
    # hold is let go; so does its deallocation, or the deadline). What a later
    # ask for the same request copies (ATOM_POOL_COPY_REASK_S, or one for an
    # image another request's copy did not bring) is held with it.
    # 0 (default): landed blocks are released at once.
    "ATOM_POOL_COPY_KEEP_LANDED_S": lambda: _finite_float_env(
        "ATOM_POOL_COPY_KEEP_LANDED_S", 0.0, allow_zero=True
    ),
    # Admission, the landing of a P/D prefix and what a grant evicts go to the KV
    # pool as whole runs of blocks instead of block by block, where UMBP manages
    # every block (a share ratio of 1). The same blocks, index, eviction order,
    # events and UMBP calls, for less of the scheduler's thread. Opt-in.
    "ATOM_KV_BLOCK_RUNS": lambda: _flag_env("ATOM_KV_BLOCK_RUNS"),
    # 0: the cached_first ordering probe starts no copy, so a request deep in
    # the queue does not pull its prefix in long before it can run; the early
    # copy (the first waiting requests) and admission start it. 1 as before.
    "ATOM_POOL_ORDER_PROBE_COPIES": lambda: (
        os.getenv("ATOM_POOL_ORDER_PROBE_COPIES", "1") == "1"
    ),
    # Share of the pool's blocks the copies of requests still waiting may hold
    # (in flight, or landed and not yet admitted) before the early copy starts
    # no more; the ordering probe then starts none either. A burst whose
    # prefixes are more than the pool otherwise has its copies evict each
    # other (and what was local). 0: no bound.
    "ATOM_POOL_COPY_BUDGET": lambda: _finite_float_env(
        "ATOM_POOL_COPY_BUDGET", 0.0, allow_zero=True
    ),
    # A pool the DP ranks share: a waiting request reserves all it needs, once,
    # or nothing (`BlockManager.reserve`): its prefix blocks here are held, all
    # missing ones are copied in and held, and the blocks of its new tokens are
    # kept free for it, until its admission takes them or it goes. In arrival
    # order; the first that does not fit keeps those behind it waiting. The
    # value is how many full passes of new tokens the reserved requests may
    # have before no more are reserved for a copy, each counted for one pass at
    # most. What they hold is no longer there for the prefixes of later turns:
    # keep it small (3; at 24 a long queue took most of the pool). Replaces
    # ATOM_POOL_COPY_REASK_S, _COPY_BUDGET, _COPY_KEEP_LANDED_S,
    # _ORDER_PROBE_COPIES, _REFRESH_LOCAL_PREFIX, _COPY_INPASS_WAIT_MS and
    # _EARLY_COPY with its _SCAN and _FIFO, which do nothing with it. 0: off.
    "ATOM_POOL_RESERVE_PASSES": lambda: _int_env("ATOM_POOL_RESERVE_PASSES", 0),
    # Copies from other pools and the backing store a rank runs at once, one
    # thread each. The calls release the GIL and copy outside UMBP's lock.
    "ATOM_POOL_FETCH_THREADS": lambda: _int_env("ATOM_POOL_FETCH_THREADS", 4),
    # With ATOM_POOL_RESERVE_PASSES, 1: the newest waiting request reserves
    # first, not the oldest: in a long queue its prefix is the one still in some
    # pool's HBM. One that waited ATOM_PREFILL_ORDER_MAX_WAIT_S goes before them.
    "ATOM_POOL_RESERVE_NEWEST": lambda: _flag_env("ATOM_POOL_RESERVE_NEWEST"),
    # Share of the KV pool's usable blocks a prefill admission leaves free or
    # cached once the request has taken its blocks (`BlockManager._evaluate`).
    # A prefill engine whose pool is a write-back L1 cache (a UMBP pool shared
    # with the decode engine) otherwise admits prompts until the pool is
    # drained: each request in partial prefill holds its whole context, the
    # admissions evict the prefix cache the next requests hit, and the newest
    # cached blocks go before their writes have landed and are lost. 0: off.
    "ATOM_POOL_ADMIT_HEADROOM": lambda: _finite_float_env(
        "ATOM_POOL_ADMIT_HEADROOM", 0.0, allow_zero=True
    ),
    # Waiting requests the early pool copy looks at
    # (`_early_copy_shared_prefixes`). With a small pool (P on PP2) the
    # prefixes of 64 waiting requests are more than it holds, and their copies
    # evict each other before the requests run.
    "ATOM_POOL_EARLY_COPY_SCAN": lambda: _int_env("ATOM_POOL_EARLY_COPY_SCAN", 64),
    # 1: those are the ones that arrived first, not the first ones of
    # `waiting`. cached_first ranks a request by its local hit, so one whose
    # prefix only another pool holds sits at the back until it is copied in;
    # in arrival order it is copied in turn, then ranks by the hit that landed.
    "ATOM_POOL_EARLY_COPY_FIFO": lambda: (
        os.getenv("ATOM_POOL_EARLY_COPY_FIFO", "0") == "1"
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
    # In-process lmcache_offload (MiniMax-M3 layout): the scheduler hashes each
    # prompt's LMCache chunk chain once, answers its tier lookup from it, and
    # ships a save as the hashes of its new chunks instead of the whole token
    # prefix, so the TP workers do no O(context) work per save. Off by default.
    "ATOM_OFFLOAD_PREHASHED_SAVE": lambda: _flag_env("ATOM_OFFLOAD_PREHASHED_SAVE"),
    # With ATOM_OFFLOAD_PREHASHED_SAVE: tier lookups run on a scheduler-side
    # thread, and a request whose HBM prefix leaves too little uncached to load
    # is admitted without waiting for its lookup. Off by default.
    "ATOM_OFFLOAD_ASYNC_TIER_LOOKUP": lambda: _flag_env(
        "ATOM_OFFLOAD_ASYNC_TIER_LOOKUP"
    ),
    # PP: split the LMCache CPU budget across stages by their KV bytes per
    # token where ATOM estimates them (MiniMax-M3), not by layer count, which
    # misses a drafter's KV on the last stage. Off by default.
    "ATOM_OFFLOAD_PP_SPLIT_BY_KV_BYTES": lambda: _flag_env(
        "ATOM_OFFLOAD_PP_SPLIT_BY_KV_BYTES"
    ),
    # save_policy lazy: once HBM holds a chunk loaded from the CPU tier, the
    # tier evicts its copy first and HBM demotes the block again before it
    # evicts it, so a chunk both tiers hold costs the tier no room
    # (lazy_save.py). Off by default.
    "ATOM_OFFLOAD_LAZY_EXCLUSIVE": lambda: _flag_env("ATOM_OFFLOAD_LAZY_EXCLUSIVE"),
    # save_policy lazy: the blocks a finished demotion hands back to HBM's free
    # list queue for eviction in the order demotions finish, behind the ones
    # handed back earlier, instead of each demotion's going ahead of all of
    # them (`BlockPool.set_fifo_return`). Off by default.
    "ATOM_OFFLOAD_LAZY_FIFO_RETURN": lambda: _flag_env("ATOM_OFFLOAD_LAZY_FIFO_RETURN"),
    # In-process lmcache_offload, the workers with prehashed saves (M3's, the
    # lazy dense one): the CPU-tier calls a step's
    # metadata asks of a TP worker -- reordering the tier's copies of chunks
    # HBM holds (`tier_cold_chunks`) and releasing the pins of lookups the step
    # does not load -- run on its save thread, ahead of the step's demotions,
    # instead of on the dispatch path ahead of the forward, which then never
    # waits for LMCache's CPU-tier lock (prehashed.py). Off by default.
    "ATOM_OFFLOAD_TIER_OPS_OFF_DISPATCH": lambda: _flag_env(
        "ATOM_OFFLOAD_TIER_OPS_OFF_DISPATCH"
    ),
    # Milliseconds a TP worker's connector dispatch (`start_load_kv`, ahead of
    # the forward) may take before it logs a warning with its rank; 0 logs
    # nothing. A slow rank enters the step's collectives late.
    "ATOM_OFFLOAD_DISPATCH_WARN_MS": lambda: _nonnegative_int_env(
        "ATOM_OFFLOAD_DISPATCH_WARN_MS", 0
    ),
    # save_policy lazy: with the CPU tier full, each demotion also reclaims the
    # tier's copy of one chunk HBM holds per two chunks it stores, most recently
    # used first, and keys that block unsaved (lazy_save.py). On by default;
    # 0 keeps every copy.
    "ATOM_OFFLOAD_LAZY_DUP_FIRST": lambda: _flag_env(
        "ATOM_OFFLOAD_LAZY_DUP_FIRST", "1"
    ),
    # Tier copies of HBM-held chunks that duplicate-first reclaims per chunk a
    # demotion stores (lazy_save.py); 0 reclaims none.
    "ATOM_OFFLOAD_LAZY_DUP_FIRST_RATE": lambda: _finite_float_env(
        "ATOM_OFFLOAD_LAZY_DUP_FIRST_RATE", 0.5, allow_zero=True
    ),
    # Seconds a KV aggregation may wait on a worker before the manager logs it
    # and dumps the missing workers' and its own thread stacks (once per
    # aggregation). Lower it to catch shorter pipeline stalls.
    "ATOM_KV_AGG_STALL_S": lambda: _positive_float_env("ATOM_KV_AGG_STALL_S", "10"),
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
    # A load's staging groups hold at most this many chunks, and the load
    # thread waits for each before it enqueues the next, so the device never
    # holds more than one group of a load. 0 (default) enqueues the whole load
    # at once (`run_staged_pipeline(paced=...)`).
    "ATOM_OFFLOAD_PACED_LOAD": lambda: (
        _optional_int_env("ATOM_OFFLOAD_PACED_LOAD", min_value=0) or 0
    ),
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
