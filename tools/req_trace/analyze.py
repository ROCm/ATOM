# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Where do requests wait? Analyse ATOM_REQ_TRACE JSONL (stdlib only).

    python tools/req_trace/analyze.py DIR [DIR ...] [--skip-s 60] [--top 10]
    python tools/req_trace/analyze.py --compare A_DIR B_DIR

Each DIR holds ``req_<pid>.jsonl`` files from any mix of P and D processes
(copy every node's ATOM_REQ_TRACE_DIR into one place). Prints:

* a stage table per role (D: decode instance, P: prefill instance), each stage
  the time between two consecutive milestones: count, mean, p50, p90, p99 and
  mean concurrency (Little's law, L = sum of stage time / window);
* the D admission wait split by defer reason (what the waiting loop said);
* the P/D transfer legs joined by transfer id (D's write request -> P sees it
  -> P's last write done);
* forward steps per process: duration by batch shape and by the number of KV
  receives in flight on that process (where decode stalls come from);
* the N slowest requests' timelines.

``--compare`` prints the stage tables of two runs side by side.
"""

from __future__ import annotations

import argparse
import bisect
import collections
import glob
import itertools
import json
import math
import os
import sys
from dataclasses import dataclass, field

# Milestones in order, per role. A stage is the span between two milestones
# a request has, in this order; a milestone a request lacks is skipped.
D_MILESTONES = [
    "recv",
    "queued",
    "park",
    "kv_done",
    "kv_landed",
    "sched_decode",
    "first_tok",
    "finish",
]
P_MILESTONES = [
    "recv",
    "queued",
    "park",
    "tier_done",
    "kv_landed",
    "sched_prefill",
    "prefill_done",
    "first_tok",
    "finish",
    "send_done",
]
XFER_MILESTONES = ["d_wreq", "p_wreq", "p_sent"]


def load(dirs: list[str]) -> list[dict]:
    recs = []
    for d in dirs:
        paths = sorted(glob.glob(os.path.join(d, "**", "req_*.jsonl"), recursive=True))
        if not paths and os.path.isfile(d):
            paths = [d]
        for p in paths:
            with open(p) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        recs.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue  # a torn last line of a killed process
    recs.sort(key=lambda r: r["t"])
    return recs


@dataclass
class Req:
    key: tuple
    first: dict = field(default_factory=dict)  # event -> first t
    last: dict = field(default_factory=dict)  # event -> last t
    defers: list = field(default_factory=list)  # (t, reason)
    xfer: str = ""
    req: str = ""
    dp: int = 0

    @property
    def role(self) -> str:
        # A decode instance's request is scheduled straight to decode after
        # its receive; a prefill (or local) request prefills, even when it
        # parked first for an offload-tier load.
        if "sched_decode" in self.first or (
            "kv_done" in self.first and "sched_prefill" not in self.first
        ):
            return "D"
        return "P"


def build(recs: list[dict]):
    reqs: dict[tuple, Req] = {}
    xfers: dict[str, dict] = collections.defaultdict(dict)
    steps: dict[int, list] = collections.defaultdict(list)
    outs: list[dict] = []
    for r in recs:
        ev = r.get("ev")
        if ev == "step":
            steps[r["pid"]].append(r)
            continue
        if ev == "outs" or ev.endswith("_gap"):
            outs.append(r)
            continue
        if r.get("seq") is None:
            if r.get("xfer"):
                x = xfers[r["xfer"]]
                x.setdefault(ev, r["t"])
                if ev == "p_sent":
                    x["p_sent"] = r["t"]  # the last write of a chunked send
            continue
        key = (r["pid"], r["seq"])
        q = reqs.get(key)
        if q is None:
            q = reqs[key] = Req(key)
        q.first.setdefault(ev, r["t"])
        q.last[ev] = r["t"]
        q.xfer = q.xfer or r.get("xfer", "")
        q.req = q.req or r.get("req", "")
        q.dp = r.get("dp", 0)
        if ev == "defer":
            q.defers.append((r["t"], r.get("reason", "?")))
    return reqs, xfers, steps, outs


def pct(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    i = min(len(xs) - 1, max(0, math.ceil(p / 100 * len(xs)) - 1))
    return xs[i]


_ABS: dict = {"from": None, "to": None}


def window_of(recs, skip_s: float, tail_s: float):
    """[first record + skip_s, last record - tail_s], narrowed to the
    absolute --from / --to epoch seconds when given."""
    t0 = recs[0]["t"] + skip_s
    t1 = recs[-1]["t"] - tail_s
    if _ABS["from"] is not None:
        t0 = max(t0, _ABS["from"])
    if _ABS["to"] is not None:
        t1 = min(t1, _ABS["to"])
    return t0, t1


def in_window(q: Req, t0: float, t1: float) -> bool:
    start = min(q.first.values())
    return t0 <= start <= t1


def stage_rows(reqs, milestones, role, t0, t1):
    """(stage name, durations) for requests of `role` that start in the window."""
    spans = collections.OrderedDict()
    for a, b in itertools.pairwise(milestones):
        spans[f"{a}->{b}"] = []
    total = []
    for q in reqs.values():
        if q.role != role or not in_window(q, t0, t1):
            continue
        have = [m for m in milestones if m in q.first]
        for a, b in itertools.pairwise(have):
            d = q.first[b] - q.first[a]
            spans.setdefault(f"{a}->{b}", []).append(d)
        if len(have) >= 2:
            total.append(q.first[have[-1]] - q.first[have[0]])
    spans[f"{milestones[0]}..end (total)"] = total
    return [(k, v) for k, v in spans.items() if v]


def fmt_table(rows, window_s, title):
    out = [f"\n## {title}  (window {window_s:.0f} s)"]
    out.append(
        f"{'stage':<28}{'n':>7}{'mean':>9}{'p50':>9}{'p90':>9}{'p99':>9}{'L':>8}"
    )
    for name, xs in rows:
        mean = sum(xs) / len(xs)
        conc = sum(xs) / window_s if window_s > 0 else float("nan")
        out.append(
            f"{name:<28}{len(xs):>7}{mean:>9.3f}{pct(xs, 50):>9.3f}"
            f"{pct(xs, 90):>9.3f}{pct(xs, 99):>9.3f}{conc:>8.2f}"
        )
    return "\n".join(out)


def little(reqs, role, t0, t1, milestones):
    """Throughput, mean latency and mean in-flight: L = X * W."""
    done = [
        q
        for q in reqs.values()
        if q.role == role and "finish" in q.first and t0 <= q.first["finish"] <= t1
    ]
    if not done:
        return ""
    w = t1 - t0
    start = [m for m in milestones if m != "finish"]
    lat = []
    for q in done:
        s = next((q.first[m] for m in start if m in q.first), None)
        if s is not None:
            lat.append(q.first["finish"] - s)
    x = len(done) / w
    wmean = sum(lat) / len(lat) if lat else float("nan")
    return (
        f"Little ({role}): X={x:.2f} req/s, W={wmean:.3f} s, "
        f"L=X*W={x * wmean:.1f} requests in system"
    )


def defer_breakdown(reqs, t0, t1, role="D"):
    """Admission wait split by the last defer reason in force: on D queued ->
    park / first decode, on P queued -> first prefill chunk. Time before any
    defer is 'not_reached' (queued behind others the loop never got to, or
    between passes). Also the number of defer records per reason (a request
    is recorded again only when its reason changes)."""
    tot = collections.Counter()
    hits = collections.Counter()
    records = collections.Counter()
    n = 0
    for q in reqs.values():
        if q.role != role or not in_window(q, t0, t1) or "queued" not in q.first:
            continue
        end = (
            q.first.get("park", q.first.get("sched_decode"))
            if role == "D"
            else q.first.get("sched_prefill")
        )
        if end is None:
            continue
        n += 1
        cur, t = "not_reached", q.first["queued"]
        seen = set()
        for td, reason in q.defers:
            if td > end:
                break
            records[reason] += 1
            tot[cur] += max(0.0, td - t)
            cur, t = reason, td
            seen.add(reason)
        tot[cur] += max(0.0, end - t)
        for r in seen:
            hits[r] += 1
    if not n:
        return ""
    out = [f"\n## {role} admission wait by defer reason ({n} requests)"]
    out.append(
        f"{'reason':<22}{'mean s/req':>12}{'share':>8}{'reqs hit':>10}{'records':>9}"
    )
    total = sum(tot.values()) or 1.0
    for reason, s in tot.most_common():
        out.append(
            f"{reason:<22}{s / n:>12.3f}{s / total:>8.1%}{hits.get(reason, 0):>10}"
            f"{records.get(reason, 0):>9}"
        )
    return "\n".join(out)


def xfer_table(reqs, xfers, t0, t1):
    by_x = {}
    for q in reqs.values():
        if q.xfer:
            by_x.setdefault((q.xfer, q.role), q)
    rows = collections.OrderedDict(
        (k, [])
        for k in (
            "D park->d_wreq",
            "d_wreq->p_wreq",
            "p_wreq->p_sent",
            "P prefill_done->p_sent",
            "p_sent->D kv_done",
        )
    )
    for x, ev in xfers.items():
        d = by_x.get((x, "D"))
        p = by_x.get((x, "P"))
        if d is None or not in_window(d, t0, t1):
            continue
        if "park" in d.first and "d_wreq" in ev:
            rows["D park->d_wreq"].append(ev["d_wreq"] - d.first["park"])
        if "d_wreq" in ev and "p_wreq" in ev:
            rows["d_wreq->p_wreq"].append(ev["p_wreq"] - ev["d_wreq"])
        if "p_wreq" in ev and "p_sent" in ev:
            rows["p_wreq->p_sent"].append(ev["p_sent"] - ev["p_wreq"])
        if p is not None and "prefill_done" in p.first and "p_sent" in ev:
            rows["P prefill_done->p_sent"].append(
                ev["p_sent"] - p.first["prefill_done"]
            )
        if "p_sent" in ev and "kv_done" in d.first:
            rows["p_sent->D kv_done"].append(d.first["kv_done"] - ev["p_sent"])
    return [(k, v) for k, v in rows.items() if v]


def _group_rows(peers, pid, step):
    """(max, sum) decode rows over `pid`'s DP peers in `step`: each peer's
    step ending nearest to it, within the step's own duration (at least 5
    ms); None when a peer has none there, or `pid` has no peers."""
    if pid not in peers or len(peers) < 2:
        return None
    tol = max(step["dur"], 0.005)
    rows = [step.get("n_dec", 0)]
    for other, (ends, ndec) in peers.items():
        if other == pid:
            continue
        i = bisect.bisect_left(ends, step["t"])
        best = min(
            (j for j in (i - 1, i) if 0 <= j < len(ends)),
            key=lambda j: abs(ends[j] - step["t"]),
            default=None,
        )
        if best is None or abs(ends[best] - step["t"]) > tol:
            return None
        rows.append(ndec[best])
    return max(rows), sum(rows)


def step_report(reqs, steps, t0, t1):
    """Forward duration per process, by batch shape and by KV receives in
    flight on that process (D requests between park and kv_done)."""
    recv_iv = collections.defaultdict(list)  # pid -> [(start, end)]
    for q in reqs.values():
        if q.role == "D" and "park" in q.first:
            end = q.first.get("kv_done", q.first.get("kv_landed"))
            if end is not None:
                recv_iv[q.key[0]].append((q.first["park"], end))
    out = ["\n## Forward steps per process (dur in ms)"]
    # DP peers step together: a step's time follows the group's rows, not
    # this rank's. Index every decoding process's steps by end time, to read
    # the rows its peers ran in the same step (`_group_rows`).
    peers = {
        pid: (
            [s["t"] for s in sorted(ss, key=lambda s: s["t"])],
            [s.get("n_dec", 0) for s in sorted(ss, key=lambda s: s["t"])],
        )
        for pid, ss in steps.items()
        if any(s.get("n_dec", 0) for s in ss)
    }
    for pid, ss in sorted(steps.items()):
        ss = [s for s in ss if t0 <= s["t"] <= t1]
        if not ss:
            continue
        durs = [s["dur"] * 1e3 for s in ss]
        med = pct(durs, 50)
        dp = ss[0].get("dp", 0)
        pp = ss[0].get("pp", 0)
        out.append(
            f"pid {pid} dp{dp} pp{pp}: {len(ss)} steps, mean {sum(durs) / len(durs):.2f}"
            f" p50 {med:.2f} p90 {pct(durs, 90):.2f} p99 {pct(durs, 99):.2f}"
            f" max {max(durs):.1f}"
        )
        iv = sorted(recv_iv.get(pid, []))
        starts = [a for a, _ in iv]
        ends = sorted(b for _, b in iv)
        buckets = collections.defaultdict(list)
        shape = collections.defaultdict(list)
        # (decode rows bucket) -> receive open? -> durations: the receive
        # effect at a like batch size.
        paired = collections.defaultdict(lambda: ([], []))
        # The same at like GROUP rows (max and sum over the DP peers' steps):
        # receives arrive when the whole group is busier, so a per-rank
        # bucket charges them the group's larger batch.
        grouped = collections.defaultdict(lambda: ([], []))

        stall = []
        for s in ss:
            # A step's wall interval is [t - dur, t]; count receives open in it.
            a, b = s["t"] - s["dur"], s["t"]
            n_open = bisect.bisect_right(starts, b) - bisect.bisect_left(ends, a)
            key = (
                "0"
                if n_open <= 0
                else ("1-2" if n_open <= 2 else ("3-6" if n_open <= 6 else "7+"))
            )
            buckets[key].append(s["dur"] * 1e3)
            kind = "decode" if s.get("n_pre", 0) == 0 else "mixed/prefill"
            shape[kind].append(s["dur"] * 1e3)
            if kind == "decode":
                nb = s.get("n_dec", 0)
                paired[min(nb // 8 * 8, 64)][1 if n_open > 0 else 0].append(
                    s["dur"] * 1e3
                )
                grows = _group_rows(peers, pid, s)
                if grows is not None:
                    grouped[(grows[0] // 4, grows[1] // 16)][
                        1 if n_open > 0 else 0
                    ].append(s["dur"] * 1e3)
            if s["dur"] * 1e3 > 2 * med:
                stall.append((s, n_open))
        for name, grp in (("by receives in flight", buckets), ("by batch kind", shape)):
            parts = [
                f"{k}: n={len(v)} mean {sum(v) / len(v):.2f} p99 {pct(v, 99):.2f}"
                for k, v in sorted(grp.items())
            ]
            out.append(f"   {name}: " + " | ".join(parts))
        rows = []
        for nb, (off, on) in sorted(paired.items()):
            if len(off) >= 20 and len(on) >= 20:
                mo, mn = sum(off) / len(off), sum(on) / len(on)
                rows.append(
                    f"{nb}-{nb + 7}: {mo:.2f}->{mn:.2f} ({(mn / mo - 1) * 100:+.0f}%,"
                    f" n {len(off)}/{len(on)})"
                )
        if rows:
            out.append(
                "   decode step at like batch (rows), no receive -> receive open: "
                + " | ".join(rows)
            )
        # Matched on group rows: each bucket's on-off difference, weighted by
        # its smaller side.
        diff = weight = 0.0
        for off, on in grouped.values():
            if len(off) >= 5 and len(on) >= 5:
                w = min(len(off), len(on))
                diff += w * (sum(on) / len(on) - sum(off) / len(off))
                weight += w
        if weight:
            out.append(
                "   receive open vs not at like group rows (DP peers' max, sum):"
                f" {diff / weight:+.2f} ms (matched weight {weight:.0f})"
            )
        if stall:
            with_rcv = sum(1 for _, n in stall if n > 0)
            with_pre = sum(1 for s, _ in stall if s.get("n_pre", 0) > 0)
            lost = sum(s["dur"] * 1e3 - med for s, _ in stall)
            out.append(
                f"   stalls (>2x p50): {len(stall)} ({len(stall) / len(ss):.1%}),"
                f" {lost / 1e3:.1f} s over p50; with a receive open {with_rcv},"
                f" with prefill rows {with_pre}"
            )
    return "\n".join(out)


def output_gaps(outs, t0, t1, big_s=0.1):
    """Stream-output stalls by layer: where a request's outputs leave the
    engine core (core), reach the API process (mgr), leave as SSE (http).
    A stall that first appears at a layer arose between it and the one
    before; one absent at every layer arose past the API server."""
    n = collections.Counter()
    gaps = collections.defaultdict(list)
    for r in outs:
        if not t0 <= r["t"] <= t1:
            continue
        if r["ev"] == "outs":
            for k, v in r.items():
                if k in ("core", "mgr", "http"):
                    n[k] += v
        else:
            gaps[r["ev"][: -len("_gap")]].append(r["gap"])
    if not n and not gaps:
        return ""
    out = [f"\n## Stream output stalls by layer (>= {big_s * 1e3:.0f} ms)"]
    out.append(
        f"{'layer':<8}{'outputs':>10}{'stalls':>8}{'per 1k':>8}{'stall s':>9}{'max s':>8}"
    )
    for layer in ("core", "mgr", "http"):
        g = [x for x in gaps.get(layer, []) if x >= big_s]
        tot = n.get(layer, 0)
        out.append(
            f"{layer:<8}{tot:>10}{len(g):>8}{(len(g) / tot * 1e3 if tot else 0):>8.2f}"
            f"{sum(g):>9.1f}{(max(g) if g else 0):>8.2f}"
        )
    return "\n".join(out)


def prefill_report(reqs, steps, t0, t1):
    """P side: per request queue / Store load / prefill span and the forwards
    that ran its chunks; per forward how many requests and tokens it packs;
    per PP stage its busy share and the idle gaps (bubbles) between steps."""
    pre = [
        q
        for q in reqs.values()
        if q.role == "P" and in_window(q, t0, t1) and "sched_prefill" in q.first
    ]
    if not pre:
        return ""
    out = ["\n## P prefill breakdown (s)"]
    rows = collections.OrderedDict(
        (k, [])
        for k in ("queue (excl. Store)", "Store load", "prefill span", "to send done")
    )
    for q in pre:
        store = (
            q.first["tier_done"] - q.first["park"]
            if "park" in q.first and "tier_done" in q.first
            else 0.0
        )
        rows["queue (excl. Store)"].append(
            q.first["sched_prefill"] - q.first["queued"] - store
        )
        if store:
            rows["Store load"].append(store)
        if "prefill_done" in q.first:
            rows["prefill span"].append(
                q.first["prefill_done"] - q.first["sched_prefill"]
            )
        if "send_done" in q.first and "prefill_done" in q.first:
            rows["to send done"].append(q.first["send_done"] - q.first["prefill_done"])
    for k, v in rows.items():
        if v:
            out.append(
                f"{k:<22} n {len(v):>6} mean {sum(v) / len(v):.3f} p50 {pct(v, 50):.3f}"
                f" p90 {pct(v, 90):.3f}"
            )
    for pid, ss in sorted(steps.items()):
        ss = sorted((x for x in ss if t0 <= x["t"] <= t1), key=lambda x: x["t"])
        if not ss or not any(x.get("n_pre") for x in ss):
            continue
        span = ss[-1]["t"] - ss[0]["t"] or 1.0
        busy = sum(x["dur"] for x in ss)
        gaps = [(b["t"] - b["dur"]) - a["t"] for a, b in itertools.pairwise(ss)]
        packed = [x for x in ss if x.get("n_pre")]
        nreq = [x["n_pre"] for x in packed]
        ntok = [x["tok_pre"] for x in packed]
        out.append(
            f"pid {pid} pp{ss[0].get('pp', 0)}: {len(ss)} steps, busy {busy / span:.1%},"
            f" gap mean {sum(gaps) / max(len(gaps), 1) * 1e3:.2f} ms"
            f" p90 {pct(gaps, 90) * 1e3:.2f} ms | per prefill forward: requests"
            f" mean {sum(nreq) / len(nreq):.2f} p90 {pct(nreq, 90)}, tokens mean"
            f" {sum(ntok) / len(ntok):.0f} p90 {pct(ntok, 90)}"
        )
    return "\n".join(out)


def top_n(reqs, n, t0, t1, role="D"):
    rows = []
    for q in reqs.values():
        if q.role != role or not in_window(q, t0, t1) or "finish" not in q.first:
            continue
        s = min(q.first.values())
        rows.append((q.first.get("first_tok", q.first["finish"]) - s, q))
    rows.sort(key=lambda x: -x[0])
    out = [f"\n## {n} slowest {role} requests to first token"]
    for lat, q in rows[:n]:
        s = min(q.first.values())
        evs = sorted(
            [(t - s, e) for e, t in q.first.items() if e != "defer"]
            + [(t - s, f"defer:{r}") for t, r in q.defers]
        )
        tl = " ".join(f"{e}@{d:.3f}" for d, e in evs if e != "finish")
        out.append(f"{lat:7.3f}s req={q.req or q.key} dp{q.dp}: {tl}")
    return "\n".join(out)


def report(dirs, skip_s, tail_s, top):
    recs = load(dirs)
    if not recs:
        return f"no req_*.jsonl records under {dirs}"
    reqs, xfers, steps, outs = build(recs)
    t0, t1 = window_of(recs, skip_s, tail_s)
    w = t1 - t0
    out = [
        (
            f"# req_trace: {len(recs)} records, {len(reqs)} requests,"
            f" {sum(len(s) for s in steps.values())} steps, window {w:.0f} s"
        )
    ]
    for role, ms in (("D", D_MILESTONES), ("P", P_MILESTONES)):
        rows = stage_rows(reqs, ms, role, t0, t1)
        if rows:
            out.append(fmt_table(rows, w, f"{role} stages (s)"))
            out.append(little(reqs, role, t0, t1, ms))
    out.append(defer_breakdown(reqs, t0, t1, "D"))
    out.append(defer_breakdown(reqs, t0, t1, "P"))
    xr = xfer_table(reqs, xfers, t0, t1)
    if xr:
        out.append(fmt_table(xr, w, "P/D transfer legs (s)"))
    out.append(step_report(reqs, steps, t0, t1))
    out.append(output_gaps(outs, t0, t1))
    out.append(prefill_report(reqs, steps, t0, t1))
    if top:
        out.append(top_n(reqs, top, t0, t1, "D"))
    return "\n".join(x for x in out if x)


def compare(a_dir, b_dir, skip_s, tail_s):
    out = [f"# A = {a_dir}\n# B = {b_dir}"]
    loaded = []
    for d in (a_dir, b_dir):
        recs = load([d])
        reqs, _, _, _ = build(recs)
        t0, t1 = window_of(recs, skip_s, tail_s)
        loaded.append((reqs, t0, t1))
    for role, ms in (("D", D_MILESTONES), ("P", P_MILESTONES)):
        ra = dict(stage_rows(loaded[0][0], ms, role, loaded[0][1], loaded[0][2]))
        rb = dict(stage_rows(loaded[1][0], ms, role, loaded[1][1], loaded[1][2]))
        names = list(dict.fromkeys(list(ra) + list(rb)))
        if not names:
            continue
        out.append(f"\n## {role} stages: mean / p90 (s)")
        out.append(
            f"{'stage':<28}{'A mean':>9}{'B mean':>9}{'d%':>8}{'A p90':>9}{'B p90':>9}"
        )
        for k in names:
            a, b = ra.get(k, []), rb.get(k, [])
            am = sum(a) / len(a) if a else float("nan")
            bm = sum(b) / len(b) if b else float("nan")
            d = (bm / am - 1) * 100 if a and b and am else float("nan")
            out.append(
                f"{k:<28}{am:>9.3f}{bm:>9.3f}{d:>7.1f}%{pct(a, 90):>9.3f}{pct(b, 90):>9.3f}"
            )
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dirs", nargs="*")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    ap.add_argument("--skip-s", type=float, default=0.0, help="drop warm-up seconds")
    ap.add_argument("--tail-s", type=float, default=0.0, help="drop drain seconds")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--from", dest="t_from", type=float, help="window start, epoch s")
    ap.add_argument("--to", dest="t_to", type=float, help="window end, epoch s")
    args = ap.parse_args(argv)
    _ABS["from"], _ABS["to"] = args.t_from, args.t_to
    if args.compare:
        print(compare(*args.compare, args.skip_s, args.tail_s))
    elif args.dirs:
        print(report(args.dirs, args.skip_s, args.tail_s, args.top))
    else:
        ap.print_help()
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
