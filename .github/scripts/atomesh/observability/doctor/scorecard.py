# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The routing scorecard of a run directory: its numbers, validity and verdict.

README.md beside this file lists every key of scorecard.json and how each
number is defined.
"""

from __future__ import annotations

import bisect
import functools
import json
import math
import statistics
from pathlib import Path

from . import page, records, replay, rundir, shadow
from .records import number, percentile

# The engines' metric names. `unit` are the labels that tell the units of one
# scrape target apart, where a target serves several; `stage` is a label whose
# values a request passes one after the other, so their times add up.
ENGINES = {
    "atom": {
        "queue": "atom:request_queue_time_seconds",
        "compute": "atom:prefill_request_gpu_forward_seconds",
        "forward": "atom:gpu_forward_seconds",
        "waiting": ("atom:scheduler_requests", {"state": "waiting"}),
        "running": ("atom:scheduler_requests", {"state": "running"}),
        "queued_prefill_tokens": ("atom:dp_queued_prefill_tokens", {}),
        "prompt": "atom:prefix_cache_full_tokens_total",
        "gpu": "atom:prefix_cache_cached_tokens_total",
        "lower": "atom:prefix_cache_offload_tokens_total",
        "unit": ("dp_rank", "rank"),
        "stage": "pp_rank",
    },
    "vllm": {
        "queue": "vllm:request_queue_time_seconds",
        "compute": "vllm:request_prefill_time_seconds",
        "forward": None,
        "waiting": ("vllm:num_requests_waiting", {}),
        "running": ("vllm:num_requests_running", {}),
        "queued_prefill_tokens": None,
        "prompt": "vllm:prefix_cache_queries_total",
        "gpu": "vllm:prefix_cache_hits_total",
        "lower": "vllm:external_prefix_cache_hits_total",
        "unit": (),
        "stage": None,
    },
}
ENGINES["mocker"] = ENGINES["atom"]
GAUGES = ("waiting", "running", "queued_prefill_tokens")
ROUTER_LOAD = "mesh_worker_prefill_tokens"
# The branches of `dp_sticky` that place a request of a session.
SESSION_BRANCHES = ("hit", "new", "inherit", "rebind", "expired", "rebalance")

# When a number of the verdict counts as small or large (README.md, "Verdict").
MIN_CONTROLLABLE_SHARE = 0.25
LARGE_LOSS = 0.05  # of the tokens the lower level computes
MODEL_GAP_POINTS = 0.03
MODEL_GAP_OF_MISS = 0.10
HIGH_IDLE_WHILE_WAITING = 0.10
HIGH_IMBALANCE_P90 = 2.0
# The floor of work for the load numbers: a scrape counts for them when the
# pool's waiting requests add up to one or more. Below it a unit mid-prefill
# beside idle ones would read as an imbalance of the unit count.
QUEUE_FLOOR = 1.0
SERIES_BUCKETS = 60  # points of the page's charts over the window
# Checks on the data.
MIN_JOINED = 0.98
MIN_COVERAGE = 0.90
MAX_FAILED = 0.05
MAX_SOURCE_SPREAD = 0.01
MAX_COUNT_SPREAD = 0.05
MIN_LOAD_SCRAPES = 100  # of the gauges: fewer are named, no check fails


@functools.cache
def labels(text: str) -> dict:
    return rundir.labels(text)


def series(targets: list, name: str, **match):
    """(target, labels, increase) of a counter's series whose labels include `match`."""
    for target in targets:
        for (metric, text), value in target.increase.items():
            parsed = labels(text)
            if metric == name and all(parsed.get(k) == v for k, v in match.items()):
                yield target, parsed, value


def increase(targets: list, name: str, **match) -> float | None:
    """The window's increase of a counter, its matching series together."""
    found = [value for _, _, value in series(targets, name, **match)]
    return sum(found) if found else None


def mean_of(targets: list, histogram: str, stage: str | None = None, **match):
    """(mean, samples) of a histogram over the window; with a `stage` label
    the means of its values add up."""
    total: dict = {}
    for suffix in ("_sum", "_count"):
        for _, parsed, value in series(targets, histogram + suffix, **match):
            cell = total.setdefault(parsed.get(stage), {"_sum": 0.0, "_count": 0.0})
            cell[suffix] += value
    stages = [cell for cell in total.values() if cell["_count"]]
    if not stages:
        return None
    return sum(c["_sum"] / c["_count"] for c in stages), max(
        c["_count"] for c in stages
    )


def grid(targets: list) -> tuple | None:
    """The first scrape time of the targets and their scrape interval."""
    spans = [b - a for t in targets for a, b in zip(t.times, t.times[1:])]
    if not spans:
        return None
    return min(t.times[0] for t in targets if t.times), statistics.median(spans)


def ticks(targets: list, gauge: tuple, unit_labels: tuple, keyed: bool = False):
    """A gauge per unit at the scrape times every unit has a sample for.

    A unit is a scrape target, or one value of a unit label inside it. A
    tick is one scrape interval, and holds one scrape of a target: the
    series of that scrape add up per unit, and of two scrapes of a target
    that fall into one tick the later one counts. A target's ticks are
    counted from its own first scrape, so targets scraped half an interval
    apart share their ticks and none is split over two. With `keyed` the
    ticks come by their number, which is the same for every gauge of the
    same targets.
    """
    name, match = gauge
    if grid(targets) is None:
        return {} if keyed else []
    origin, step = grid(targets)
    table: dict = {}
    units = set()
    for target in targets:
        first = target.times[0] if target.times else origin
        shift = math.floor((first - origin) / step + 0.5)
        for at, samples in zip(target.times, target.gauges):
            scrape: dict = {}
            for (metric, text), value in samples.items():
                parsed = labels(text)
                if metric != name or any(parsed.get(k) != v for k, v in match.items()):
                    continue
                unit = (
                    target.name,
                    next((parsed[k] for k in unit_labels if k in parsed), ""),
                )
                scrape[unit] = scrape.get(unit, 0.0) + value
            if scrape:
                units.update(scrape)
                tick = shift + math.floor((at - first) / step + 0.5)
                table.setdefault(tick, {})[target.name] = scrape
    whole = {}
    for at, scrapes in sorted(table.items()):
        row = {
            unit: value for scrape in scrapes.values() for unit, value in scrape.items()
        }
        if len(row) == len(units):
            whole[at] = row
    return whole if keyed else list(whole.values())


def at_edges(targets: list, name: str, by: str, **match) -> tuple | None:
    """A counter as it stood at the window's first and at its last scrape, by
    the values of its label `by`; None when the last scrape has no such series."""
    first, last = {}, {}
    for target in targets:
        for held, scrapes in ((first, target.gauges[:1]), (last, target.gauges[-1:])):
            for scrape in scrapes:
                for (metric, text), value in scrape.items():
                    parsed = labels(text)
                    if metric == name and all(
                        parsed.get(k) == v for k, v in match.items()
                    ):
                        held[parsed.get(by)] = held.get(parsed.get(by), 0.0) + value
    return (first, last) if last else None


def join_route(rows: list, requests: list, pool: str) -> tuple[dict, str]:
    """The unit each request went to, from the route log: by request id where
    the log has it, else by time and arrival order."""
    rows = [row for row in rows if row["pool"] == pool]
    known = {r["request_id"] for r in requests}
    logged = {row["request_id"] for row in rows} - {None}
    by_id = {
        row["request_id"]: row["unit"] for row in rows if row["request_id"] in known
    }
    if logged and 2 * len(by_id) >= len(logged):
        return by_id, "request id"
    # The log line is written at dispatch, after the request arrived: each line
    # takes the oldest request that had started by then and has no line yet.
    timed = sorted(
        (row for row in rows if row["ts"] is not None), key=lambda row: row["ts"]
    )
    placement, waiting, cursor = {}, [], 0
    for row in timed:
        # The router's own clock has whole seconds.
        until = (row["ts"] + (1.0 if row["ts"] == int(row["ts"]) else 0.0)) * 1000.0
        while cursor < len(requests) and requests[cursor]["t_start_ms"] <= until:
            waiting.append(requests[cursor]["request_id"])
            cursor += 1
        if waiting:
            placement[waiting.pop(0)] = row["unit"]
    return placement, "time and arrival order"


class Card:
    """A scorecard being filled in: numbers by key path, and what is wrong."""

    def __init__(self):
        self.data: dict = {}
        self.reasons: list[str] = []
        self.ok = True

    def put(self, path: str, value) -> None:
        node = self.data
        *parents, leaf = path.split(".")
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = value

    def get(self, path: str):
        node = self.data
        for key in path.split("."):
            node = node.get(key) if isinstance(node, dict) else None
        return node["value"] if isinstance(node, dict) and "value" in node else None

    def leave_out(self, path: str, why: str) -> None:
        self.reasons.append(f"{path}: {why}")

    def fail(self, what: str) -> None:
        self.ok = False
        self.reasons.append(f"check: {what}")


def analyze(run: Path, ladder: bool = True, jobs: int = 1) -> dict:
    """The scorecard of a run directory. Without `ladder` the replay is
    skipped; `jobs` is the number of processes it may use."""
    config = rundir.read_config(run)
    start, end = config["start"] + config["warmup_s"], config["end"]
    requests = rundir.read_requests(run)
    for index, request in enumerate(requests):
        request.setdefault("request_id", f"#{index + 1}")
    names = ENGINES.get(config["backend"])
    wanted = tuple(names[k][0] for k in GAUGES if names and names[k])
    wanted += (ROUTER_LOAD, shadow.COUNTER)
    if names:
        wanted += (names["queue"] + "_sum", names["queue"] + "_count")
    targets = rundir.read_metrics(run, config, start, end, wanted)
    routers = [t for t in targets if t.role == "router"]
    route = rundir.read_route_log(run)
    decisions = records.read(run)
    pools = {t.role for t in targets} | {row["pool"] for row in route or ()}
    pools |= {
        pool for legs in (decisions.legs.values() if decisions else ()) for pool in legs
    }
    pools |= {
        parsed.get("pool")
        for _, parsed, _ in series(routers, "mesh_route_branch_total")
    }
    pool = "prefill" if "prefill" in pools else "regular"
    engines = [t for t in targets if t.role == pool]

    def in_window(request):
        first_token = request["t_start_ms"] + request.get("ttft_ms", 0.0)
        return start * 1000.0 <= first_token < end * 1000.0

    window = [r for r in requests if in_window(r)]
    card = Card()
    card.put(
        "run",
        {k: config[k] for k in ("scene", "policy", "backend", "model")}
        | {"pool": pool}
        | {k: config[k] for k in ("config", "commit", "nodes") if config.get(k)}
        | {"units": config.get("units", "").replace(",", " ").split()},
    )
    card.put("window.start_utc", config["bench_start_utc"])
    card.put("window.warmup_s", config["warmup_s"])
    card.put("window.end_utc", config["bench_end_utc"])
    card.put("window.seconds", number(end - start, len(window), "config.md"))
    card.put(
        "window.requests", number(len(window), len(window), "bench/requests.jsonl")
    )
    if not window:
        card.fail(
            "no request of bench/requests.jsonl has its first token inside the window"
        )
    failed = [r for r in window if r.get("status", 200) != 200 or "ttft_ms" not in r]
    if len(failed) > MAX_FAILED * max(len(window), 1):
        card.fail(f"{len(failed)} of {len(window)} requests in the window failed")
    check_series(card, targets, start, end)

    placement = "no decision records and no router/route.log: the unit of each request is unknown"
    guessed = False
    sampled = (
        decisions.sample if decisions is not None and decisions.sample < 1 else None
    )
    if decisions is not None:
        if decisions.dropped:
            card.fail(f"the recorder dropped {decisions.dropped} rows")
        if decisions.cut_off:
            card.fail(
                f"router/{decisions.cut_off[0]} has no last stats row: it was cut off"
            )
        placement, how = (
            records.placement(decisions, requests, pool),
            "router/decisions",
        )
        how += "-*.ndjson, by request id"
    elif route is not None:
        placement, how = join_route(route, requests, pool)
        guessed = how != "request id"
        how = f"router/route.log, by {how}"
    if guessed:
        # Matching lines to requests by time is a guess, not a join: it is
        # said, never counted as joined, and not replayed.
        share = sum(r["request_id"] in placement for r in window) / max(len(window), 1)
        card.put("window.matched_by_time", number(share, len(window), how))
        card.leave_out(
            "window.joined",
            "the lines of router/route.log carry no request id of the client's requests: they "
            "are matched to the requests by time and arrival order, which is a guess",
        )
        placement = (
            "router/route.log has no request ids, and its match by time is not replayed"
        )
    if not isinstance(placement, str):
        share = sum(r["request_id"] in placement for r in window) / max(len(window), 1)
        card.put("window.joined", number(share, len(window), how))
        if share < MIN_JOINED and sampled:
            # A capture of a part of the sessions is no fault of the run: the
            # numbers of its decisions stand, the placement of all requests does not.
            placement = f"the capture sampled {sampled:g} of the sessions: L3 needs the unit of every request"
        elif share < MIN_JOINED:
            ended = (
                decisions.stopped & {"max_seconds", "max_bytes"} if decisions else ()
            )
            why = (
                f": the capture stopped at {' and '.join(sorted(ended))}"
                if ended
                else ""
            )
            card.fail(
                f"{how.split(',')[0]} covers {100 * share:.1f}% of the window's requests{why}"
            )
            placement = f"{how.split(',')[0]} does not cover the window's requests"
    one_step = "the replay was not asked for"
    if ladder:
        chains = rundir.read_chains(run)
        if decisions is not None and decisions.chains.rows:
            # Records of a sample of the sessions have the chains of that sample only.
            def covered(known):
                return sum(r["request_id"] in known for r in requests) if known else 0

            if covered(decisions.chains) >= covered(chains):
                chains = decisions.chains
                chains.origin = "the decision records' chains"
        exact = (
            "decision records" if decisions is not None else "route log: approximate"
        )
        partial = (
            sampled if decisions is not None and chains is decisions.chains else None
        )
        untokenized = 0
        if decisions is not None and chains is decisions.chains:
            # A request the router had no tokens of in time is recorded without
            # its chain: the capture never delays a request.
            untokenized = sum(
                r["request_id"] in decisions.legs and r["request_id"] not in chains.rows
                for r in window
            )
            source = "requests of the window with a decision row and no block chain: the router did not have their tokens in time for the record"
            share = untokenized / max(len(window), 1)
            card.put("window.untokenized", number(share, untokenized, source))
            if share > 1 - MIN_JOINED and not isinstance(placement, str):
                placement = f"{untokenized} of the window's {len(window)} requests were recorded without their chain: L3 needs the chain of every request"
        one_step = cache_ladder(
            card,
            config,
            requests,
            chains,
            placement,
            exact,
            pool,
            in_window,
            jobs,
            partial,
            admission(names, engines, window),
            shadow.picks(decisions, requests, pool) if decisions else {},
            untokenized,
        )
    recorded = records.branches(decisions, window, pool) if decisions else None
    router_numbers(card, routers, pool, len(window), recorded)
    router_misses(card, routers, pool)
    session_switches(card, routers, pool)
    engine_numbers(card, config, names, engines, routers, window)
    load_view(card, names, routers, engines)
    if names and engines:
        load_series(card, config, names, engines, window)
    bound_below_engines(card)
    if ladder:
        measured_round_robin(card, run, config)
    if decisions is not None:
        borrowed = records.with_client_counts(decisions, requests)
        if borrowed:
            card.leave_out(
                "info, decision",
                f"{borrowed} decision rows carry no prompt token count: the client's count of "
                "the request stands in, in the numbers taken from the rows",
            )
        scope = window
        if sampled:
            scope = [r for r in window if r["request_id"] in decisions.legs]
            card.leave_out(
                "info, decision",
                f"the capture sampled {sampled:g} of the sessions: the numbers from the decision "
                f"rows are of the {len(scope)} recorded requests of the window",
            )
        for figure in (
            records.coverage,
            records.miss_by_reason,
            records.regret,
            records.ttft_by_branch,
        ):
            figure(card, decisions, scope, pool)
        records.sensitivity(card, decisions, scope, pool)
        part = sum(
            records.cut(leg)
            for leg in (
                records.prompt_leg(decisions, r["request_id"], pool) for r in scope
            )
            if leg
        )
        if part:
            most = decisions.max_candidates
            card.leave_out(
                "info, decision",
                f"{part} decision rows list a part of the candidates their policy weighed"
                f"{f', at most {most}' if most else ''}: the reasons of a miss, the regret and "
                "the shadow's load go by the listed ones, which hold the units they need; the "
                "sensitivity needs every candidate and leaves these rows out",
            )
        counter = at_edges(routers, shadow.COUNTER, "outcome", pool=pool)
        shadow.section(card, decisions, scope, pool, counter, one_step, len(routers))
    else:
        why = "needs decision records"
        for key in (
            "info.comparable_coverage",
            "info.miss_by_reason",
            "decision.regret",
            "decision.ttft_by_branch",
        ):
            card.leave_out(key, why)
        card.leave_out("decision.sensitivity", why)
    wait = mean_of(routers, "mesh_router_dispatch_wait_seconds")
    source = "mean of mesh_router_dispatch_wait_seconds, router scrapes"
    if not wait and decisions is not None:
        # The router's histogram is not on every route; its records are.
        waits = [
            end["t_dispatch_ms"] / 1000.0
            for end in (decisions.ends.get(r["request_id"]) for r in window)
            if end and "t_dispatch_ms" in end
        ]
        if waits:
            wait = (sum(waits) / len(waits), len(waits))
            source = "mean t_dispatch_ms of the decision records' end rows"
    if wait:
        card.put("overhead.dispatch_wait_ms", number(1000 * wait[0], wait[1], source))
        timed = [r["ttft_ms"] for r in window if "ttft_ms" in r]
        if timed:
            # The router's own part of the time to first token, which routing does not move.
            source += " / mean time to first token (bench/requests.jsonl)"
            share = 1000 * wait[0] * len(timed) / sum(timed)
            card.put("overhead.dispatch_wait_share", number(share, wait[1], source))
    else:
        card.leave_out(
            "overhead.dispatch_wait_ms", "no mesh_router_dispatch_wait_seconds"
        )
    card.put("validity", {"ok": card.ok, "reasons": card.reasons})
    card.put("verdict", verdict(card))
    card.put("thresholds", thresholds())
    order = (
        "run",
        "window",
        "controllable_share",
        "cache",
        "load",
        "info",
        "decision",
        "overhead",
    )
    merged = {key: {} for key in order[3:]} | card.data
    return {
        key: merged[key]
        for key in (*order, "shadow", "series", "validity", "verdict", "thresholds")
        if key in merged
    }


def check_series(card: Card, targets: list, start: float, end: float) -> None:
    routers = [target.name for target in targets if target.role == "router"]
    if len(routers) > 1:
        card.leave_out(
            "metrics",
            f"{len(routers)} files hold a router's mesh_ series ({', '.join(routers)}): their "
            f"counters are added, as those of {len(routers)} routers. Two files of one router's "
            "scrapes count each of its selections twice: keep one of them",
        )
    for target in targets:
        name = f"metrics/{target.name}"
        if target.role is None:
            card.leave_out(
                name, "not read: neither the router's nor named in config.md's targets"
            )
            continue
        if target.skipped:
            card.leave_out(name, f"{target.skipped} empty or cut scrapes skipped")
        if len(target.times) < 2:
            card.fail(f"{name} has {len(target.times)} scrapes inside the window")
            continue
        covered = (target.times[-1] - target.times[0]) / (end - start)
        if covered < MIN_COVERAGE:
            card.fail(f"{name} covers {100 * covered:.0f}% of the window")
        spans = [b - a for a, b in zip(target.times, target.times[1:])]
        if max(spans) > 3 * statistics.median(spans) + 1:
            card.fail(f"{name} has a gap of {max(spans):.0f} s")
        if target.reset:
            card.fail(f"a counter of {name} went down: the process restarted")


LEVELS = {
    "L0": "one cache without bound",
    "L0_at_start": "one cache without bound",
    "L1": "one cache of the pool's capacity",
    "L2.longest_prefix": "per-unit caches, each request to the unit holding its longest prefix",
    "L2.session_sticky": "per-unit caches, a session on its parent's unit or the one with fewest sessions",
    "rr": "per-unit caches, requests dealt round-robin",
    "L3": "per-unit caches, each request on the unit the router sent it to",
}


def cache_ladder(
    card,
    config,
    requests,
    chains,
    placement,
    exact,
    pool,
    in_window,
    jobs,
    partial=None,
    admitted=None,
    elsewhere=None,
    untokenized=0,
):
    """L0 to L3, the round-robin replay, the losses and the efficiency.
    `partial` is the share of the sessions a capture sampled, when the chains
    are that capture's, and `untokenized` the window's requests it recorded
    without their chain. `elsewhere` names, per request, another unit than the
    one the router sent it to: what the request would have reused there, one
    step ahead, is returned as `replay.replay` gives it, or why there is none."""
    usable = [
        r
        for r in requests
        if chains and r["request_id"] in chains and r.get("prompt_tokens")
    ]
    lengths = sum(len(chains.chain(r["request_id"])) for r in usable)
    if not lengths:
        why = "no block chains of the requests: neither decision records with blocks, which is where the requests of a chat run get theirs, nor bench/chains.jsonl"
        for key in ("L0", "L1", "L2", "L3", "rr", "efficiency"):
            card.leave_out(f"cache.{key}", why)
        return "no block chains of the requests"
    window = [r for r in requests if in_window(r)]
    if chains.foreign:
        card.leave_out(
            "cache",
            f"{len(chains.foreign)} requests are hashed another way than most "
            f"({chains.scheme} blocks of {chains.block} tokens): they are not replayed",
        )
    missing = sum(r["request_id"] not in chains for r in window) - untokenized
    if untokenized:
        # No fault of the run, as a session that was not sampled is none.
        card.leave_out(
            "cache",
            f"{untokenized} of the window's {len(window)} requests were recorded without "
            "their chain (the router did not have their tokens in time): the levels are "
            "replayed on the others, and what they and those requests reuse of each other "
            "is not seen",
        )
    if missing > (1 - MIN_JOINED) * len(window) and partial:
        card.leave_out(
            "cache",
            f"the capture sampled {partial:g} of the sessions: the levels are replayed on the "
            f"{len(window) - missing} of the window's {len(window)} requests it recorded, and "
            "what they and the other requests reuse of each other is not seen",
        )
    elif missing > (1 - MIN_JOINED) * len(window):
        card.fail(
            f"{missing} of {len(window)} requests in the window have no block chain"
        )
    per_block = chains.block or sum(r["prompt_tokens"] for r in usable) / lengths
    built, left_out = replay.levels(config, per_block, placement)

    def times(request):
        """When the request's chain is looked up (its admission: its first
        token less its prefill, where the engines' prefill speed is known;
        else its start), when the blocks it computes exist (its first token;
        its start when it has none), and when its unit lets go of them: a
        prefill unit at the first token, another at the request's end."""
        took = request.get("ttft_ms" if pool == "prefill" else "e2e_ms")
        if took is None:
            return None
        start = request["t_start_ms"]
        first = start + request.get("ttft_ms", 0.0)
        looked_up = start
        if admitted and "ttft_ms" in request:
            missed = admitted["missed"]
            if admitted["per_request"] and "cached_tokens" in request:
                missed = max(request["prompt_tokens"] - request["cached_tokens"], 0)
            looked_up = max(start, first - 1000.0 * missed / admitted["speed"])
        return looked_up, first, start + took

    if admitted:
        looked = (
            "a request looks its chain up at its admission (its first token less its "
            f"prefill, at the engines' {admitted['speed']:,.0f} tokens a second) and its "
            "blocks enter at its first token"
        )
    else:
        looked = "a request looks its chain up at its start and its blocks enter at its first token"
        card.leave_out(
            "cache",
            "the engines' prefill time is not known: a request's chain is looked up when it "
            "is sent, not when it is admitted; where requests queue the levels read low",
        )

    decode = pool != "prefill"
    totals = replay.replay_in_processes(
        jobs,
        requests,
        chains,
        built,
        times,
        in_window,
        decode,
        {"L3": elsewhere or {}},
    )
    replayed = totals["L0"]["n"]
    if replayed < MIN_JOINED * len(window):
        # The engines count the reuse of every request: levels of a part of
        # them are not set against it (see `verdict`).
        why = []
        if partial and missing > 0:
            why.append(f"the capture sampled {partial:g} of the sessions")
        if untokenized:
            why.append(f"{untokenized} recorded without a chain")
        why = "; ".join(why) or "the others have no chain or no prompt token count"
        source = f"requests of the window the levels were replayed on, of all its requests: {why}"
        card.put(
            "cache.covered",
            number(replayed / len(window), replayed, source) | {"why": why},
        )
    size = (
        f"{chains.block} tokens"
        if chains.block
        else f"{per_block:.1f} tokens on average"
    )
    blocks = (
        f"replay of {chains.origin} ({chains.scheme or 'unnamed'} blocks of {size})"
    )
    tiered = bool(config.get("lower_tier_blocks") or config.get("share_groups"))
    rates = {}
    for key, total in totals.items():
        if not total["n"]:
            continue
        enter = "a request's blocks enter at its start"
        source = f"{blocks}: {LEVELS[key]}; {enter if key.endswith(replay.AT_START) else looked}"
        if key == "L3":
            source += f" ({exact})"
        reused = total["gpu"] + total["group"] + total["store"]
        rates[key] = {
            "": number(reused / total["prompt"], total["n"], source),
            "_gpu": number(
                total["gpu"] / total["prompt"],
                total["n"],
                source + "; device tier only",
            ),
            "miss": number((total["prompt"] - reused) / total["n"], total["n"], source),
        }
    references = {k[3:]: v[""] for k, v in rates.items() if k.startswith("L2.")}
    if references:
        best = max(references, key=lambda name: references[name]["value"])
        rates["L2"] = dict(rates[f"L2.{best}"])
        rates["L2"][""] = rates["L2"][""] | {
            "reference": best,
            "references": references,
        }
    for key in ("L0", "L0_at_start", "L1", "L2", "rr", "L3"):
        if key not in rates:
            why = left_out.get(key, "no request of the window could be replayed")
            card.leave_out(f"cache.{key}", why)
            continue
        card.put(f"cache.{key}", rates[key][""])
        card.put(f"cache.miss_per_request.{key}", rates[key]["miss"])
        if tiered and not key.startswith("L0"):
            card.put(f"cache.{key}_gpu", rates[key]["_gpu"])
    for name, upper, lower in (
        ("capacity_loss", "L0", "L1"),
        ("partition_loss", "L1", "L2"),
        ("routing_loss", "L2", "L3"),
    ):
        difference(card, name, upper, lower)
    ladder_order(card)
    l2, l3, rr = (card.get(f"cache.{k}") for k in ("L2", "L3", "rr"))
    if None not in (l2, l3, rr) and l2 > rr:
        source = "(L3 - rr) / (L2 - rr)"
        card.put(
            "cache.efficiency",
            number((l3 - rr) / (l2 - rr), rates["L3"][""]["n"], source),
        )
    else:
        card.leave_out("cache.efficiency", "needs L2, L3 and rr, with L2 above rr")
    return totals["L3"]["elsewhere"] if "L3" in totals else left_out["L3"]


def admission(names: dict | None, engines: list, window: list) -> dict | None:
    """What places a request's lookup at its admission to the engine: the
    engines' prefill speed (the tokens they computed a request over their
    mean prefill time), the tokens a request computes on average, and
    whether the client's cached-token counts are the engines' own, so that
    each request's prefill can be taken from its own count."""
    if not names or not engines:
        return None
    prompt = increase(engines, names["prompt"])
    compute = mean_of(engines, names["compute"], stage=names["stage"])
    count = mean_of(engines, names["queue"])
    if not prompt or not compute or not count or compute[0] <= 0:
        return None
    reused = (increase(engines, names["gpu"]) or 0.0) + (
        increase(engines, names["lower"]) or 0.0
    )
    missed = (prompt - reused) / count[1]
    if missed <= 0:
        return None
    client = [r for r in window if "cached_tokens" in r and r.get("prompt_tokens")]
    seen = sum(r["prompt_tokens"] for r in client)
    share = sum(r["cached_tokens"] for r in client) / seen if seen else None
    return {
        "speed": missed / compute[0],
        "missed": missed,
        "per_request": share is not None
        and abs(share - reused / prompt) <= MAX_SOURCE_SPREAD,
    }


def ladder_order(card: Card) -> None:
    """L0 >= L1 >= L2 by what the levels are. A lower level far above an
    upper one is the replay failing on this run, not a result."""
    for upper, lower in (("L0", "L1"), ("L1", "L2")):
        high, low = card.get(f"cache.{upper}"), card.get(f"cache.{lower}")
        if None not in (high, low) and low - high > LARGE_LOSS * (1.0 - high):
            card.fail(
                f"the ladder is inverted: {lower} {100 * low:.2f}% is above {upper} "
                f"{100 * high:.2f}%, which the levels rule out: the replay does not hold for this run"
            )
    loss = card.get("cache.routing_loss")
    if loss is not None and loss < -1e-4:
        card.leave_out(
            "cache.routing_loss",
            "negative: the router's placements reuse more than the reference's. L2 is the "
            "better of two placement rules, not a bound on what routing can reach",
        )


def bound_below_engines(card: Card) -> None:
    """Says why, when the engines report more reuse than the cache without bound."""
    l0, l5, early = (card.get(f"cache.{k}") for k in ("L0", "L5", "L0_at_start"))
    if l0 is None or l5 is None or l5 <= l0:
        return
    why = (
        f"the engines report more reuse ({100 * l5:.2f}%) than this bound ({100 * l0:.2f}%): "
        "the times of the replay's lookups and of its blocks are estimates"
    )
    if early is not None:
        why += f"; with every block in from its request's start the bound is {100 * early:.2f}%"
    card.leave_out("cache.L0", why)


def difference(card: Card, name: str, upper: str, lower: str) -> None:
    high, low = card.get(f"cache.{upper}"), card.get(f"cache.{lower}")
    if high is None or low is None:
        card.leave_out(f"cache.{name}", f"needs {upper} and {lower}")
    else:
        n = card.data["cache"][upper]["n"]
        card.put(f"cache.{name}", number(high - low, n, f"{upper} - {lower}"))


def router_numbers(
    card: Card, routers: list, pool: str, requests: int, recorded: dict | None = None
) -> None:
    """What the router's own counters say: L4, its view of L5, the estimate
    error, the branches and what it saw at selection."""
    at = f"{{pool={pool}}}, router scrapes"
    estimate, errors = (
        "mesh_route_cache_estimate_tokens_total",
        "mesh_route_cache_estimate_error_ratio",
    )
    prompt = increase(routers, estimate, pool=pool, kind="prompt")
    count = increase(routers, errors + "_count", pool=pool)
    if prompt and count:
        estimated = increase(routers, estimate, pool=pool, kind="estimated")
        actual = increase(routers, estimate, pool=pool, kind="actual")
        card.put(
            "cache.L4",
            number(estimated / prompt, count, f"estimated / prompt of {estimate}{at}"),
        )
        source = f"(estimated - actual) / prompt of {estimate}{at}"
        card.put(
            "cache.estimate_error", number((estimated - actual) / prompt, count, source)
        )

        def upto(bound):
            return increase(routers, errors + "_bucket", pool=pool, le=bound) or 0.0

        shares = {
            "under": (upto("-0.01") / count, "below -1%"),
            "exact": ((upto("0.01") - upto("-0.01")) / count, "within 1%"),
            "over": (1.0 - upto("0.01") / count, "above 1%"),
        }
        for name, (share, what) in shares.items():
            source = f"requests with (estimated - actual) / prompt {what}, {errors}{at}"
            card.put(f"info.estimate_{name}", number(share, count, source))
    else:
        why = f"no {estimate}: the policy made no estimate, or metrics/ has no router scrapes"
        for key in ("cache.L4", "cache.estimate_error", "info.estimate_exact"):
            card.leave_out(key, why)
    seen = increase(routers, "mesh_route_cache_tokens_total", pool=pool, kind="prompt")
    if seen:
        cached = increase(
            routers, "mesh_route_cache_tokens_total", pool=pool, kind="cached"
        )
        source = f"cached / prompt of mesh_route_cache_tokens_total{at}"
        served = increase(routers, "mesh_router_requests_total") or requests
        card.put("cache.L5_router", number(cached / seen, served, source))
    branches: dict = {}
    for _, parsed, value in series(routers, "mesh_route_branch_total", pool=pool):
        key = (parsed.get("policy"), parsed.get("branch"))
        branches[key] = branches.get(key, 0.0) + value
    told = f"mesh_route_branch_total{at}"
    if not branches and recorded:
        # No scrape of the router, but its decision rows name each branch.
        branches = recorded
        told = f"branch of the decision rows of the window's requests, {pool} leg"
    decisions = sum(branches.values())
    if not decisions:
        card.leave_out(
            "decision.branches", "no mesh_route_branch_total in the router scrapes"
        )
        return
    card.put("decision.policy", max(branches, key=branches.get)[0])
    for (_, branch), value in sorted(branches.items(), key=lambda item: -item[1]):
        if value:
            card.put(
                f"decision.branches.{branch}", number(value / decisions, value, told)
            )
        active = mean_of(
            routers,
            "mesh_route_selected_worker_active_requests",
            pool=pool,
            branch=branch,
        )
        if active:
            source = f"mean of mesh_route_selected_worker_active_requests{at}"
            card.put(
                f"decision.selected_active_requests.{branch}", number(*active, source)
            )
    match = mean_of(routers, "mesh_route_prefix_match_ratio", pool=pool)
    if match:
        source = f"mean of mesh_route_prefix_match_ratio{at}"
        card.put("decision.prefix_match_ratio", number(*match, source))


def router_misses(card: Card, routers: list, pool: str) -> None:
    """The prompt tokens the units requests went to did not hold on their
    device, by the reason the router counted them under."""
    name, missed = "mesh_route_miss_tokens_total", {}
    for _, parsed, value in series(routers, name, pool=pool):
        reason = parsed.get("reason", "unnamed")
        missed[reason] = missed.get(reason, 0.0) + value
    total = sum(missed.values())
    if not total:
        card.leave_out("info.router_miss_by_reason", f"no {name}")
        return
    for reason, tokens in sorted(missed.items()):
        source = f"reason {reason} of {name}{{pool={pool}}}, router scrapes: its share of the counter's tokens; n is its tokens"
        card.put(
            f"info.router_miss_by_reason.{reason}",
            number(tokens / total, tokens, source),
        )


def session_switches(card: Card, routers: list, pool: str) -> None:
    """The session requests of `dp_sticky` that ran on another worker than
    the session's request before."""
    key, changes = "decision.session_switch_rate", "mesh_session_worker_change_total"
    sessions = sum(
        value
        for _, parsed, value in series(
            routers, "mesh_route_branch_total", pool=pool, policy="dp_sticky"
        )
        if parsed.get("branch") in SESSION_BRANCHES
    )
    if not sessions:
        card.leave_out(
            key, "mesh_route_branch_total has no session requests of dp_sticky"
        )
        return
    moved: dict = {}
    for _, parsed, value in series(routers, changes, pool=pool):
        reason = parsed.get("reason", "unnamed")
        moved[reason] = moved.get(reason, 0.0) + value
    if not moved:
        card.leave_out(
            key,
            f"no {changes} series: no session request changed its worker, or the router does not count it",
        )
        return
    source = f"{changes}{{pool={pool}}} over the dp_sticky session requests of mesh_route_branch_total, router scrapes"
    card.put(key, number(sum(moved.values()) / sessions, sessions, source))
    for reason, count in sorted(moved.items()):
        card.put(
            f"decision.session_switches.{reason}",
            number(count / sessions, count, f"{source}; reason {reason}"),
        )


def load_view(card: Card, names: dict | None, routers: list, engines: list) -> None:
    """The prefill load the router holds for each unit against the queue the
    unit's engine reports, scrape by scrape."""
    key = "load.view_correlation"
    gauge = names and names["queued_prefill_tokens"]
    if not gauge:
        card.leave_out(
            key, "the backend's engines have no gauge of queued prefill tokens"
        )
        return
    both = routers + engines
    seen = ticks(both, (ROUTER_LOAD, {}), ("worker",), keyed=True)
    own = ticks(both, gauge, names["unit"], keyed=True)
    if not seen or not own:
        missing = ROUTER_LOAD if not seen else gauge[0]
        card.leave_out(key, f"no {missing} in the scrapes")
        return
    workers = {worker for row in seen.values() for _, worker in row}
    if len(engines) != 1 or not all("@" in worker for worker in workers):
        card.leave_out(
            key,
            f"which engine unit each router worker is, is known only for the DP ranks of one engine ({len(engines)} engine scrape targets)",
        )
        return
    pairs = []
    for at in sorted(set(seen) & set(own)):
        mine = {
            worker.rsplit("@", 1)[1]: value for (_, worker), value in seen[at].items()
        }
        pairs += [
            (mine[rank], value) for (_, rank), value in own[at].items() if rank in mine
        ]
    if len(pairs) < 3:
        card.leave_out(
            key,
            "fewer than 3 samples of a unit in both the router's and the engines' scrapes",
        )
        return
    source = f"{ROUTER_LOAD} of the router against {gauge[0]} of the engine, per unit and scrape"
    gap = sum(abs(seen_ - own_) for seen_, own_ in pairs) / len(pairs)
    card.put(
        "load.view_gap_tokens",
        number(gap, len(pairs), f"mean absolute difference: {source}"),
    )
    held = sum(own_ for _, own_ in pairs) / len(pairs)
    if held:
        card.put(
            "load.view_gap_share",
            number(
                gap / held,
                len(pairs),
                f"load.view_gap_tokens / the engines' mean: {source}",
            ),
        )
    try:
        value = statistics.correlation(*zip(*pairs))
    except statistics.StatisticsError:
        card.leave_out(
            key,
            "the router's load or the engines' queue does not vary over the scrapes",
        )
        return
    card.put(key, number(value, len(pairs), f"Pearson correlation: {source}"))


def engine_numbers(card, config, names, engines, routers, window) -> None:
    """What the engines of the pool measured: L5, the controllable share and the load."""
    scrapes = (
        f"{len(engines)} {engines[0].role if engines else 'engine'} scrape targets"
    )
    timed = [r["ttft_ms"] / 1000.0 for r in window if "ttft_ms" in r]
    ttft = mean_of(routers, "mesh_router_ttft_seconds")
    ttft = (*ttft, "mesh_router_ttft_seconds") if ttft else None
    if timed:
        ttft = (sum(timed) / len(timed), len(timed), "bench/requests.jsonl")
    client = [r for r in window if "cached_tokens" in r and r.get("prompt_tokens")]
    if client:
        share = sum(r["cached_tokens"] for r in client) / sum(
            r["prompt_tokens"] for r in client
        )
        source = "cached_tokens / prompt_tokens of bench/requests.jsonl"
        card.put("cache.L5_client", number(share, len(client), source))
    if names is None or not engines:
        why = (
            f"no engine metric names for backend {config['backend']}"
            if names is None
            else "no scrapes of the pool's engines in metrics/"
        )
        for key in ("controllable_share", "load"):
            card.leave_out(key, why)
    else:
        engine_times(card, names, engines, ttft, scrapes)
        engine_load(card, config, names, engines, scrapes)
    prompt = names and increase(engines, names["prompt"])
    if prompt:
        gpu = increase(engines, names["gpu"]) or 0.0
        lower = increase(engines, names["lower"]) or 0.0
        count = (mean_of(engines, names["queue"]) or (0, len(window)))[1]
        source = f"over {names['prompt']}, {scrapes}"
        both = f"{names['gpu']} + {names['lower']} {source}"
        card.put("cache.L5", number((gpu + lower) / prompt, count, both))
        card.put(
            "cache.L5_gpu", number(gpu / prompt, count, f"{names['gpu']} {source}")
        )
        source = f"{names['prompt']} less the reused tokens, per sample of {names['queue']}, {scrapes}"
        card.put(
            "cache.miss_per_request.L5",
            number((prompt - gpu - lower) / max(count, 1), count, source),
        )
    else:
        other = next(
            (
                k
                for k in ("L5_router", "L5_client")
                if card.get(f"cache.{k}") is not None
            ),
            None,
        )
        if other:
            card.put("cache.L5", card.data["cache"][other])
        else:
            card.leave_out(
                "cache.L5", "no reuse counters of the engines, the router or the client"
            )
    seen = {k: card.get(f"cache.{k}") for k in ("L5", "L5_router", "L5_client")}
    seen = {k: v for k, v in seen.items() if v is not None}
    if seen and max(seen.values()) - min(seen.values()) > MAX_SOURCE_SPREAD:
        listed = ", ".join(f"{k} {100 * v:.1f}%" for k, v in seen.items())
        card.leave_out(
            "cache.L5_router, cache.L5_client", f"not the engines' count ({listed})"
        )
    difference(card, "model_gap", "L3", "L5")
    computed, took = card.get("cache.miss_per_request.L5"), card.get("load.compute_s")
    if computed and took:
        source = "tokens the engines computed per request (miss_per_request.L5) / load.compute_s"
        card.put(
            "decision.prefill_tokens_per_s",
            number(computed / took, card.data["cache"]["L5"]["n"], source),
        )
    for tier in ("", "_gpu"):
        # Where the engines' reuse lies between round-robin and the reference:
        # the efficiency with L5 in place of L3, so the model gap is in it.
        key = f"cache.efficiency_observed{tier}"
        best, rr, seen = (card.get(f"cache.{k}{tier}") for k in ("L2", "rr", "L5"))
        if None in (best, rr, seen):
            continue
        if best - rr <= LARGE_LOSS * (1.0 - rr):
            card.leave_out(
                key,
                f"round-robin reuses as much as the reference (L2{tier} - rr{tier})",
            )
            continue
        source = f"(L5{tier} - rr{tier}) / (L2{tier} - rr{tier}): L5 stands in for L3"
        card.put(
            key,
            number((seen - rr) / (best - rr), card.data["cache"]["L5"]["n"], source),
        )


def engine_times(card: Card, names: dict, engines: list, ttft, scrapes: str) -> None:
    queue = mean_of(engines, names["queue"])
    compute = mean_of(engines, names["compute"], stage=names["stage"])
    if ttft is None or queue is None:
        why = "no time to first token" if ttft is None else f"no {names['queue']}"
        card.leave_out("controllable_share", why)
        card.leave_out("load.queue_share", why)
        return
    if abs(queue[1] - ttft[1]) > MAX_COUNT_SPREAD * ttft[1]:
        card.fail(
            f"{names['queue']} has {queue[1]:.0f} samples in the window, time to first token {ttft[1]}"
        )
    over = f"({scrapes}) / mean time to first token ({ttft[2]})"
    card.put(
        "load.ttft_s", number(ttft[0], ttft[1], f"mean time to first token, {ttft[2]}")
    )
    card.put("load.queue_s", number(*queue, f"mean {names['queue']}, {scrapes}"))
    card.put(
        "load.queue_share",
        number(queue[0] / ttft[0], ttft[1], f"mean {names['queue']} {over}"),
    )
    if compute is None:
        card.leave_out(
            "controllable_share",
            f"no {names['compute']}: the prompt's compute time is unknown",
        )
        return
    card.put("load.compute_s", number(*compute, f"mean {names['compute']}, {scrapes}"))
    source = f"(mean {names['queue']} + mean {names['compute']}) {over}"
    card.put(
        "controllable_share", number((queue[0] + compute[0]) / ttft[0], ttft[1], source)
    )


def idle_ticks(waiting: dict, running: dict, config: dict) -> dict:
    """Per tick that both gauges have, while a request waits in the pool:
    whether a unit has none waiting and room to run one, and whether a unit
    has none waiting and runs none."""
    limit = float(config["max_num_seqs"]) if config.get("max_num_seqs") else None
    found = {}
    for at in sorted(set(waiting) & set(running)):
        wait, run = waiting[at], running[at]
        queued = sum(wait.values()) >= QUEUE_FLOOR
        free = any(
            wait[u] == 0 and (limit is None or run.get(u, 0) < limit) for u in wait
        )
        empty = any(wait[u] == 0 and run.get(u, 0) == 0 for u in wait)
        found[at] = (queued and free, queued and empty)
    return found


def engine_load(
    card: Card, config: dict, names: dict, engines: list, scrapes: str
) -> None:
    keyed = {
        k: ticks(engines, names[k], names["unit"], keyed=True) if names[k] else {}
        for k in GAUGES
    }
    idle = idle_ticks(keyed["waiting"], keyed["running"], config)
    waiting = [keyed["waiting"][at] for at in idle]
    if len(waiting) < 2 or len(waiting[0]) < 2:
        why = f"needs {names['waiting'][0]} of two or more units over time"
        for key in ("idle_while_waiting", "imbalance_p50", "imbalance_p90"):
            card.leave_out(f"load.{key}", why)
        return
    if len(waiting) < MIN_LOAD_SCRAPES:
        card.leave_out(
            "load.idle_while_waiting, load.imbalance",
            f"{len(waiting)} scrapes of the gauges in the window: a coarse sample",
        )
    limit = float(config["max_num_seqs"]) if config.get("max_num_seqs") else None
    hits = sum(free for free, _ in idle.values())
    empty = sum(empty for _, empty in idle.values())
    idle = "has none" + (f" and runs fewer than {limit:g}" if limit else "")
    source = "scrapes where a unit has waiting requests and another {}; "
    source += f"{names['waiting'][0]}, {len(waiting[0])} units, {scrapes}"
    card.put(
        "load.idle_while_waiting",
        number(hits / len(waiting), len(waiting), source.format(idle)),
    )
    nothing = "has none and runs none"
    card.put(
        "load.empty_while_waiting",
        number(empty / len(waiting), len(waiting), source.format(nothing)),
    )
    spread = {}
    for key, rows in keyed.items():
        # The spread of work that waits is a finding where a request waits:
        # one unit mid-prefill beside idle ones is the load of a light run.
        ratios = [
            max(r.values()) * len(r) / sum(r.values())
            for at, r in rows.items()
            if sum(r.values()) > 0
            and (
                key == "running"
                or sum(keyed["waiting"].get(at, {}).values()) >= QUEUE_FLOOR
            )
        ]
        if ratios:
            source = f"max / mean of {names[key][0]} over the units, at the scrapes where it is not 0 everywhere"
            source += f"{'' if key == 'running' else ' and a request waits in the pool'}; {scrapes}"
            spread[key] = {
                "p50": number(percentile(ratios, 0.5), len(ratios), source),
                "p90": number(percentile(ratios, 0.9), len(ratios), source),
            }
            card.put(f"load.max_over_mean.{key}", spread[key])
    headline = spread.get("queued_prefill_tokens") or spread.get("waiting")
    for key in ("p50", "p90"):
        if headline:
            card.put(f"load.imbalance_{key}", headline[key])
        else:
            card.leave_out(
                f"load.imbalance_{key}",
                "no scrape shows a queue, a request waiting in the pool: the spread of the "
                "work in flight is not a finding",
            )
    if names["forward"]:
        steps: dict = {}
        for suffix in ("_sum", "_count"):
            for target, parsed, value in series(engines, names["forward"] + suffix):
                unit = (
                    target.name,
                    next((parsed[k] for k in names["unit"] if k in parsed), ""),
                )
                steps.setdefault(unit, {"_sum": 0.0, "_count": 0.0})[suffix] += value
        means = [
            cell["_sum"] / cell["_count"] for cell in steps.values() if cell["_count"]
        ]
        if len(means) > 1:
            source = (
                f"max / mean over the units of the mean {names['forward']}; {scrapes}"
            )
            card.put(
                "load.forward_max_over_mean",
                number(max(means) * len(means) / sum(means), len(means), source),
            )


def load_series(
    card: Card, config: dict, names: dict, engines: list, window: list
) -> None:
    """The three load numbers over the window, in at most SERIES_BUCKETS
    buckets of whole scrape intervals, for the page's charts."""
    waiting = ticks(engines, names["waiting"], names["unit"], keyed=True)
    running = ticks(engines, names["running"], names["unit"], keyed=True)
    spread = names["queued_prefill_tokens"] or names["waiting"]
    queued = ticks(engines, spread, names["unit"], keyed=True)
    if len(waiting) < 2:
        return
    origin, step = grid(engines)
    paired = idle_ticks(waiting, running, config)
    totals = {
        suffix: {
            at: sum(row.values())
            for at, row in ticks(
                engines, (names["queue"] + suffix, {}), (), keyed=True
            ).items()
        }
        for suffix in ("_sum", "_count")
    }
    first_tokens = sorted(
        (r["t_start_ms"] + r["ttft_ms"], r["ttft_ms"]) for r in window if "ttft_ms" in r
    )
    numbered = sorted(waiting)
    per = max(1, math.ceil(len(numbered) / SERIES_BUCKETS))
    series: dict = {
        k: [] for k in ("seconds", "idle_while_waiting", "imbalance", "queue_share")
    }
    for index in range(0, len(numbered), per):
        chunk = numbered[index : index + per]
        low = chunk[0]
        high = numbered[min(index + per, len(numbered) - 1)]
        series["seconds"].append(
            round(
                origin + (low + high) / 2 * step - config["start"] - config["warmup_s"],
                1,
            )
        )
        idle = [paired[at][0] for at in chunk if at in paired]
        series["idle_while_waiting"].append(
            round(sum(idle) / len(idle), 6) if idle else None
        )
        ratios = [
            max(row.values()) * len(row) / sum(row.values())
            for row in (
                queued.get(at)
                for at in chunk
                if sum(waiting[at].values()) >= QUEUE_FLOOR
            )
            if row and sum(row.values()) > 0
        ]
        series["imbalance"].append(
            round(statistics.median(ratios), 6) if ratios else None
        )
        share = None
        if all(k in totals[x] for x in totals for k in (low, high)) and high > low:
            spent = totals["_sum"][high] - totals["_sum"][low]
            done = totals["_count"][high] - totals["_count"][low]
            edges = [1000 * (origin + at * step) for at in (low, high)]
            took = [
                ttft
                for _, ttft in first_tokens[
                    bisect.bisect_left(first_tokens, (edges[0],)) : bisect.bisect_left(
                        first_tokens, (edges[1],)
                    )
                ]
            ]
            if done > 0 and spent >= 0 and took:
                share = round(spent / done / (sum(took) / len(took) / 1000), 6)
        series["queue_share"].append(share)
    series["bucket_s"] = round(per * step, 3)
    series["source"] = (
        f"per bucket of {per} scrape intervals: the share of scrapes with a unit idle while "
        f"another waits; the median of max / mean of {spread[0]}; the mean of {names['queue']} "
        "over the mean time to first token of the requests whose first token fell in it"
    )
    card.put("series", series)


def measured_round_robin(card: Card, run: Path, config: dict) -> None:
    """The reuse of the same scene's round-robin run, when it lies beside
    this one or beside the run this one retries (`<run>.retry<n>`). The other
    run is not this card's business: whatever is wrong with it leaves the
    number out and is named."""
    other = run.parent / f"run_{config['scene']}_round_robin"
    if (
        run.name.split(".retry")[0] != f"run_{config['scene']}_{config['policy']}"
        or other == run
        or not other.is_dir()
    ):
        return
    try:
        measured = analyze(other, ladder=False)["cache"].get("L5")
    # Whatever fails in another run is not this card's failure.
    except Exception as problem:  # noqa: BLE001
        said = str(problem) or type(problem).__name__
        card.leave_out("cache.rr_measured", f"{other.name} cannot be read: {said}")
        return
    if measured is None:
        card.leave_out("cache.rr_measured", f"{other.name} has no L5")
        return
    source = f"L5 of {other.name} (measured, another run): {measured['source']}"
    card.put("cache.rr_measured", number(measured["value"], measured["n"], source))
    l2, l5, rr = card.get("cache.L2"), card.get("cache.L5"), measured["value"]
    if l2 is not None and l5 is not None and l2 > rr:
        source = (
            f"(L5 - rr_measured) / (L2 - rr_measured), rr_measured from {other.name}"
        )
        card.put(
            "cache.efficiency_measured",
            number((l5 - rr) / (l2 - rr), card.data["cache"]["L5"]["n"], source),
        )


def thresholds() -> dict:
    """What the verdict calls small or large, for the reader of a card."""
    return {
        "min_controllable_share": MIN_CONTROLLABLE_SHARE,
        "large_loss_of_computed": LARGE_LOSS,
        "model_gap_points": MODEL_GAP_POINTS,
        "model_gap_of_computed": MODEL_GAP_OF_MISS,
        "high_idle_while_waiting": HIGH_IDLE_WHILE_WAITING,
        "high_imbalance_p90": HIGH_IMBALANCE_P90,
        "queue_floor_requests": QUEUE_FLOOR,
        "said": (
            f"routing is not the bottleneck below a controllable share of {MIN_CONTROLLABLE_SHARE:.0%}; "
            f"a loss is large above {LARGE_LOSS:.0%} of the tokens the lower level computes; the replay "
            f"model is off above {100 * MODEL_GAP_POINTS:.0f} points or {MODEL_GAP_OF_MISS:.0%} of the "
            f"tokens the engines compute; the load is uneven above {HIGH_IDLE_WHILE_WAITING:.0%} "
            f"idle-while-waiting or an imbalance P90 of {HIGH_IMBALANCE_P90:g}, at the scrapes "
            "where a request waits in the pool"
        ),
    }


def verdict(card: Card) -> str:
    """The verdict: the first question that settles the reading (README, Verdict)."""
    if not card.ok:
        failed = [r[len("check: ") :] for r in card.reasons if r.startswith("check: ")]
        return "data insufficient for a verdict: " + "; ".join(failed)
    share = card.get("controllable_share")
    if share is None:
        share = card.get("load.queue_share")
        if share is None or share < MIN_CONTROLLABLE_SHARE:
            return (
                "no verdict: the share of the time to first token that routing controls is unknown"
                + (
                    ""
                    if share is None
                    else f" (the prefill queue alone is {100 * share:.0f}%)"
                )
            )
    elif share < MIN_CONTROLLABLE_SHARE:
        return (
            f"the system's bottleneck is not routing: routing controls {100 * share:.0f}% of the "
            "time to first token; look at decode, KV transfer, rendering and tokenization"
        )
    idle, skew = card.get("load.idle_while_waiting"), card.get("load.imbalance_p90")
    uneven = (idle is not None and idle > HIGH_IDLE_WHILE_WAITING) or (
        skew is not None and skew > HIGH_IMBALANCE_P90
    )
    load = "idle-while-waiting " + ("unknown" if idle is None else f"{100 * idle:.0f}%")
    load += "" if skew is None else f", imbalance P90 {skew:.2f}"
    covered = card.data.get("cache", {}).get("covered")
    if covered:
        return (
            f"no verdict on the cache side: the levels are replayed on "
            f"{100 * covered['value']:.1f}% of the window's requests ({covered['why']}), and "
            f"the engines' count of the reuse is of all of them, so the two do not compare; {load}"
        )
    l0, l1, l2, l3, l4, l5 = (card.get(f"cache.L{i}") for i in range(6))
    if l5 is None or l0 is None:
        return "no verdict on the cache side: needs the replay (L0) and the engines' reuse (L5)"

    def large(upper, lower):
        return upper - lower > LARGE_LOSS * (1.0 - lower)

    def off(model):
        gap = abs(model - l5)
        return gap > MODEL_GAP_POINTS or gap > MODEL_GAP_OF_MISS * (1.0 - l5)

    if l3 is not None and off(l3):
        return (
            f"fix the replay model first: it expects {100 * l3:.1f}% reuse for the router's "
            f"placements, the engines report {100 * l5:.1f}%; then look at the engines' checkpoints and eviction"
        )
    if l3 is None and l5 > l0 and off(l0):
        return (
            f"fix the replay model first: the engines report {100 * l5:.1f}% reuse, more than "
            f"the {100 * l0:.1f}% of a cache without bound"
        )
    if l1 is not None and large(l0, l1):
        return f"capacity is short: L0 - L1 is {100 * (l0 - l1):.1f} points; add KV capacity or a lower tier"
    if None not in (l1, l2) and large(l1, l2):
        return (
            f"the cache is cut into too many units: L1 - L2 is {100 * (l1 - l2):.1f} points; "
            "share it between ranks, or use fewer and larger units"
        )
    if l2 is None:
        return "no verdict on routing: the partition reference L2 is missing"
    routed = l5 if l3 is None else l3
    name = (
        "L2 - L5 (routing loss and model gap together, no L3)"
        if l3 is None
        else "L2 - L3"
    )
    gap = f"{name} is {100 * (l2 - routed):.2f} points"
    if large(l2, routed) and l3 is None:
        return (
            f"{gap}: either routing loses reuse or the replay model is off; a route log "
            "at sample rate 1.0 or decision records tell which"
        )
    if large(l2, routed) and l4 is not None and off(l4):
        return (
            f"the router's view is off: it estimated {100 * l4:.1f}% reuse, the engines report "
            f"{100 * l5:.1f}%; look at the event stream, the hash scheme and tiers it cannot see"
        )
    # A hit in a peer or a lower tier is a load, not a reuse in place. When the
    # engines lean on loads far more than the reference placement would, what
    # the affinity is worth hangs on what a load costs, which the card does not know.
    here, there = card.get("cache.L2_gpu"), card.get("cache.L5_gpu")
    tiers = ""
    if here is not None and there is not None and large(here, there):
        tiers = (
            f"in the device tier alone the engines reuse {100 * there:.1f}% where the "
            f"reference reuses {100 * here:.1f}%, the rest is loaded from a peer or a lower tier"
        )
    if large(l2, routed):
        return (
            f"affinity is too weak: {gap}; tune the thresholds and weights, or session stickiness"
            + (f"; {tiers}" if tiers else "")
        )
    if tiers:
        return (
            f"the reading hangs on what a load costs: {gap} with loads counted as reuse, but "
            f"{tiers}; {load}; measure a block's load time against computing it: unless a "
            "load is nearly free, affinity is too weak in the device tier"
        )
    if uneven:
        return (
            f"affinity is too strong or the load view is stale: {gap}, but {load}; look at the "
            "load term, updates from engine progress and charging at selection"
        )
    return (
        f"routing is close to the reference: {gap} and {load}; the remaining margin is on "
        "the system side"
    )


def write(card: dict, name: str, output: Path) -> str:
    """Writes scorecard.json, scorecard.txt and scorecard.html; returns the text."""
    text = render(card, name)
    output.mkdir(parents=True, exist_ok=True)
    (output / "scorecard.json").write_text(
        json.dumps(card, indent=2, allow_nan=False) + "\n"
    )
    (output / "scorecard.txt").write_text(text)
    (output / "scorecard.html").write_text(page.render(card, name))
    return text


def render(card: dict, name: str) -> str:
    """The text form of the card; a number left out is `-`."""

    def value(path: str):
        node = card
        for key in path.split("."):
            node = node.get(key) if isinstance(node, dict) else None
        return node.get("value") if isinstance(node, dict) else None

    def shown(path: str, form: str = "{:.1%}") -> str:
        return "-" if value(path) is None else form.format(value(path))

    def row(label: str, what: str, figure: str, extra: str = "") -> str:
        return f"{(label.ljust(24) + what).ljust(62)} {figure:>9}{extra}".rstrip()

    def level(label: str, what: str, key: str, loss: str = "") -> str:
        extra = ""
        if loss:
            extra = f"   {loss.replace('_', ' '):<15}{shown('cache.' + loss, '{:.2%}').rstrip('%'):>6} pt"
        if value(f"cache.miss_per_request.{key}") is not None:
            extra = f"{extra:<27}   {value(f'cache.miss_per_request.{key}'):>7,.0f} miss tokens/request"
        if value(f"cache.{key}_gpu") is not None:
            extra += f"   device tier {shown(f'cache.{key}_gpu', '{:.2%}')}"
        return row(label, what, shown(f"cache.{key}", "{:.2%}"), extra)

    cache, decision = card.get("cache", {}), card.get("decision", {})
    reference = (
        (cache.get("L2") or {}).get("reference", "best reference").replace("_", " ")
    )
    branches = decision.get("branches", {})
    both = f"{shown('load.imbalance_p50', '{:.2f}')} / {shown('load.imbalance_p90', '{:.2f}')}"
    estimates = " / ".join(
        shown(f"info.estimate_{k}", "{:.0%}") for k in ("exact", "under", "over")
    )
    title = f"ROUTING SCORECARD  {name}   window {value('window.seconds'):.0f} s   "
    title += (
        f"requests {value('window.requests'):,.0f}   joined {shown('window.joined')}"
    )
    if value("window.matched_by_time") is not None:
        title += f"   matched by time, not joined: {shown('window.matched_by_time')}"
    if value("window.untokenized"):
        title += f"   recorded without their chain {shown('window.untokenized')}"
    lines = [
        title,
        row(
            "controllable share",
            "P queue + P compute / TTFT",
            shown("controllable_share"),
        ),
        level("cache   L0 ideal", "unbounded shared cache", "L0")
        + f"   blocks reusable from the start {shown('cache.L0_at_start', '{:.2%}')}",
        level("        L1 capacity", "one LRU, pool capacity", "L1", "capacity_loss"),
        level(
            "        L2 partition", f"per-unit LRU, {reference}", "L2", "partition_loss"
        ),
        level("        L3 routed", "router's picks, same caches", "L3", "routing_loss"),
        level("        L4 estimated", "router's estimate at decision", "L4"),
        level("        L5 observed", "engine-reported reuse", "L5", "model_gap"),
        row(
            "        cache efficiency  (L3 - RR) / (L2 - RR)",
            "",
            shown("cache.efficiency", "{:.2f}"),
        )
        + f"   RR {shown('cache.rr', '{:.2%}')}"
        + f"   with L5 for L3 {shown('cache.efficiency_observed', '{:.2f}')}"
        + f"   device tier {shown('cache.efficiency_observed_gpu', '{:.2f}')}",
        row("load    idle-while-waiting share", "", shown("load.idle_while_waiting"))
        + f"   with nothing running on the idle unit {shown('load.empty_while_waiting')}",
        row("        imbalance max/mean  P50 / P90", "", both),
        row("        queue share of TTFT", "", shown("load.queue_share")),
        row("info    estimate exact / under / over", "", estimates),
        row("        comparable coverage", "", shown("info.comparable_coverage")),
        row(
            f"decision  branches {decision.get('policy', '')}: "
            + (" / ".join(branches) or "-"),
            "",
            " / ".join(f"{b['value']:.0%}" for b in branches.values()) or "-",
        ),
        row(
            f"        regret P50 / P90 (cost-model error {shown('decision.cost_model_error', '{:.0%}')})",
            "",
            f"{shown('decision.regret_p50_ms', '{:.0f} ms')} / {shown('decision.regret_p90_ms', '{:.0f} ms')}",
        ),
        f"VERDICT  {card['verdict']}",
        f"thresholds  {card['thresholds']['said']}",
        *shadow.lines(card),
    ]
    if card["validity"]["reasons"]:
        lines.append("left out, or not to be relied on:")
        lines += [f"  {reason}" for reason in card["validity"]["reasons"]]
    return "\n".join(lines) + "\n"
