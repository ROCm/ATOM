# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""KV occupancy line and engine-stall watchdog (passive).

``[KV-OCC]`` every 10 s says where the KV pool's blocks are, including the ones
an offload save pins (invisible to ``kv_cache_blocks_deferred_free``, which only
counts whole-request deferrals). ``[KV-STALL]`` says when the engine had running
requests and scheduled nothing for >= 1 s, and why.
"""

from __future__ import annotations

import logging
import time

logger = logging.getLogger("atom")

OCC_INTERVAL_S = 10.0
STALL_MIN_S = 1.0
STALL_REPORT_EVERY_S = 5.0


class _State:
    __slots__ = (
        "last_fwd",
        "next_occ",
        "stall_next_report",
        "stall_reason",
        "stall_since",
        "stall_total_s",
        "stalls",
    )

    def __init__(self) -> None:
        now = time.monotonic()
        self.next_occ = now + OCC_INTERVAL_S
        self.last_fwd = now
        self.stall_since = None
        self.stall_next_report = 0.0
        self.stall_reason = ""
        self.stalls = 0
        self.stall_total_s = 0.0


def _pool(sched) -> dict:
    kv = getattr(getattr(sched, "block_manager", None), "kv", None)
    fn = getattr(kv, "eviction_stats", None)
    try:
        return fn() if callable(fn) else {}
    except Exception:
        logger.debug("[KV-OCC] eviction_stats failed", exc_info=True)
        return {}


def snapshot(sched) -> dict:
    p = _pool(sched)
    conn = getattr(sched, "kv_connector", None)
    running = list(getattr(sched, "running", ()))
    running_ctx = 0
    for seq in running:
        running_ctx += len(getattr(seq, "block_table", ()) or ())
    pinned_fn = getattr(conn, "pinned_save_blocks", None)
    stats_fn = getattr(conn, "get_statistics", None)
    offload = stats_fn() if callable(stats_fn) else {}
    total = int(p.get("blocks_total", 0))
    free = int(p.get("blocks_free", 0))
    reusable = int(p.get("blocks_free_reusable", 0))
    return {
        "used": int(p.get("blocks_used", 0)),
        "total": total,
        "running": len(running),
        "waiting": len(getattr(sched, "waiting", ())),
        "running_ctx": running_ctx,
        "partial": int(getattr(sched, "_partial_prefill_count", 0)),
        "parked": int(getattr(sched, "_num_parked_remote_kv", 0)),
        "deferred": len(getattr(sched, "deferred_free_blocks", ())),
        "save_pinned": int(pinned_fn()) if callable(pinned_fn) else -1,
        "cached_free": reusable,
        "vacant": free - reusable,
        "save_inflight": int(offload.get("saves_pending", 0)),
        "budget_skips": int(getattr(conn, "f1_budget_skips", 0)),
        "held_dropped": int(getattr(conn, "f1_stale_dropped", 0)),
        "dec_blocked": int(getattr(sched, "f1_decode_blocked_steps", 0)),
    }


def on_schedule(sched, result) -> None:
    """Call once per ``Scheduler.schedule()`` with its result."""
    st = getattr(sched, "_f1_diag", None)
    if st is None:
        st = sched._f1_diag = _State()
    now = time.monotonic()
    try:
        got = (
            result is not None
            and bool(result[1])
            and not getattr(result[0], "is_dummy_run", False)
        )
        if not got and (result is None or not result[1]):
            # Deferred-output final-token hold yields an empty decode batch;
            # EngineCore immediately flushes the owed output in this step.
            # That is progress, not a stall (watchdog false positive).
            got = bool(getattr(sched, "owes_output", lambda: False)())
            if got and now - st.last_fwd >= STALL_MIN_S:
                logger.info(
                    "[KV-FLUSH] owed-output flush progress after %.1fs idle "
                    "(deferred_output_hold suppressed)",
                    now - st.last_fwd,
                )
    except Exception:
        logger.debug("[KV-OCC] step result unreadable", exc_info=True)
        got = result is not None
    running = len(getattr(sched, "running", ()))
    if got:
        if st.stall_since is not None:
            dur = now - st.stall_since
            if dur >= STALL_MIN_S:
                st.stalls += 1
                st.stall_total_s += dur
                s = snapshot(sched)
                logger.warning(
                    "[KV-STALL] end dur=%.1fs reason=%s running=%d waiting=%d "
                    "used=%d/%d save_pinned=%d parked=%d dec_blocked=%d "
                    "(stalls=%d total=%.0fs)",
                    dur,
                    st.stall_reason,
                    s["running"],
                    s["waiting"],
                    s["used"],
                    s["total"],
                    s["save_pinned"],
                    s["parked"],
                    s["dec_blocked"],
                    st.stalls,
                    st.stall_total_s,
                )
            st.stall_since = None
        st.last_fwd = now
    elif running > 0 or getattr(sched, "_num_parked_remote_kv", 0):
        if st.stall_since is None:
            st.stall_since = now
            st.stall_next_report = now + STALL_REPORT_EVERY_S
            st.stall_reason = getattr(sched, "_f1_block_reason", "") or "other"
        else:
            reason = getattr(sched, "_f1_block_reason", "")
            if reason:
                st.stall_reason = reason
            if now >= st.stall_next_report and now - st.stall_since >= STALL_MIN_S:
                st.stall_next_report = now + STALL_REPORT_EVERY_S
                s = snapshot(sched)
                logger.warning(
                    "[KV-STALL] ongoing %.1fs reason=%s running=%d waiting=%d "
                    "used=%d/%d save_pinned=%d parked=%d dec_blocked=%d",
                    now - st.stall_since,
                    st.stall_reason,
                    s["running"],
                    s["waiting"],
                    s["used"],
                    s["total"],
                    s["save_pinned"],
                    s["parked"],
                    s["dec_blocked"],
                )
    if now >= st.next_occ:
        st.next_occ = now + OCC_INTERVAL_S
        s = snapshot(sched)
        logger.info(
            "[KV-OCC] used=%(used)d/%(total)d running=%(running)d "
            "waiting=%(waiting)d running_ctx=%(running_ctx)d partial=%(partial)d "
            "parked=%(parked)d deferred_free=%(deferred)d "
            "save_pinned=%(save_pinned)d cached_free=%(cached_free)d "
            "vacant=%(vacant)d save_inflight=%(save_inflight)d "
            "budget_skips=%(budget_skips)d held_dropped=%(held_dropped)d "
            "dec_blocked=%(dec_blocked)d",
            s,
        )
        swa = getattr(getattr(sched, "block_manager", None), "swa", None)
        if swa is not None:  # hybrid KV (atom/model_engine/swa_window.py)
            logger.info(
                "[SWA-HYBRID] stats %s",
                " ".join(f"{k}={v}" for k, v in swa.stats().items()),
            )
            conn = getattr(sched, "kv_connector", None)
            tails = getattr(conn, "_swa_tails", None)
            if (
                tails is not None
            ):  # offload tier: the SWA tail index and the joint-boundary counters (atom/kv_transfer/offload/muse_swa.py)
                logger.info(
                    "[SWA-HYBRID] offload tails=%d pending=%d %s",
                    len(tails),
                    len(getattr(conn, "_swa_pending", ())),
                    " ".join(f"{k}={v}" for k, v in conn.swa_stats.items()),
                )
