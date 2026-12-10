# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""KV occupancy line and engine-stall watchdog.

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
    except Exception:  # noqa: BLE001 - diagnostics must never raise
        return {}


def _pressure(sched) -> dict | None:
    """The connector's save counters, or None when it keeps none.

    Read through the connector's ``save_pressure`` (every scheduler-side shell
    forwards it), never off its attributes: a shell that does not forward them
    would print zeros that look like measurements.
    """
    fn = getattr(getattr(sched, "kv_connector", None), "save_pressure", None)
    try:
        return fn() if callable(fn) else None
    except Exception:  # noqa: BLE001 - diagnostics must never raise
        return None


def decode_block_reason(sched) -> str:
    """Why a decode step found no page and no victim to preempt."""
    sp = _pressure(sched)
    if sp is not None and sp.get("pinned", 0) > 0:
        return "decode_pages_pinned_by_save"
    if getattr(sched, "deferred_free_blocks", None):
        return "decode_pages_deferred_free"
    return "decode_no_free_pages"


def snapshot(sched) -> dict:
    p = _pool(sched)
    sp = _pressure(sched)
    running = list(getattr(sched, "running", ()))
    running_ctx = 0
    for seq in running:
        running_ctx += len(getattr(seq, "block_table", ()) or ())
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
        "save_pinned": int(sp["pinned"]) if sp else -1,
        "cached_free": reusable,
        "vacant": free - reusable,
        "save_inflight": int(sp["inflight"]) if sp else -1,
        "budget_skips": int(sp["budget_skips"]) if sp else -1,
        "held_dropped": int(sp["held_dropped"]) if sp else -1,
        "dec_blocked": int(getattr(sched, "decode_blocked_steps", 0)),
    }


def on_schedule(sched, result) -> None:
    """Call once per ``Scheduler.schedule()`` with its result."""
    st = getattr(sched, "_kv_occ_diag", None)
    if st is None:
        st = sched._kv_occ_diag = _State()
    now = time.monotonic()
    try:
        got = (
            result is not None
            and bool(result[1])
            and not getattr(result[0], "is_dummy_run", False)
        )
    except Exception:  # noqa: BLE001 - diagnostics must never raise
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
            st.stall_reason = getattr(sched, "_decode_block_reason", "") or "other"
        else:
            reason = getattr(sched, "_decode_block_reason", "")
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
