# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The routing scorecard of a run directory: its numbers, validity and verdict.

README.md beside this file lists every key of scorecard.json and how each
number is defined.
"""

from __future__ import annotations

import bisect
import json
import math
import statistics
from pathlib import Path

from . import page, records, replay, rundir, shadow, system
from .metrics import (
    MAX_STAGE_COUNT_SPREAD,
    at_edges,
    compute_time,
    fits,
    grid,
    increase,
    mean_of,
    ranges,
    series,
    ticks,
)
from .records import number, percentile

# The engines' metric names. `unit` are the labels that tell the units of one
# scrape target apart, where a target serves several; `stage` is a label whose
# values a request passes one after the other, so their times add up.
# `handover` is the counter of the prompt tokens a decode engine loaded, the
# KV a prefill engine handed over among them, where the backend has one:
# ATOM's `lower` counts the reuse from a lower tier and no hand-over.
# ATOM counts a request that waits for KV from elsewhere as `waiting_kv` and
# not as `waiting`: on a prefill engine the load from a store its ranks share,
# on a decode engine the prefill's hand-over. Such a request has its unit and
# goes into one of its next batches, so a request that waits is either.
ENGINES = {
    "atom": {
        "queue": "atom:request_queue_time_seconds",
        "compute": "atom:prefill_request_gpu_forward_seconds",
        "forward": "atom:gpu_forward_seconds",
        "waiting": ("atom:scheduler_requests", {"state": ("waiting", "waiting_kv")}),
        "running": ("atom:scheduler_requests", {"state": "running"}),
        "queued_prefill_tokens": ("atom:dp_queued_prefill_tokens", {}),
        "prompt": "atom:prefix_cache_full_tokens_total",
        "gpu": "atom:prefix_cache_cached_tokens_total",
        "lower": "atom:prefix_cache_offload_tokens_total",
        "handover": None,
        "ttft": "atom:time_to_first_token_seconds",
        "render": None,
        "step": "atom:gpu_forward_seconds",
        "output": "atom:generation_tokens_total",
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
        "handover": "vllm:external_prefix_cache_hits_total",
        "ttft": "vllm:time_to_first_token_seconds",
        "render": "vllm:request_render_duration_seconds",
        "step": "vllm:inter_token_latency_seconds",
        "output": "vllm:generation_tokens_total",
        "unit": ("engine",),
        "stage": None,
    },
}
ENGINES["mocker"] = ENGINES["atom"]
# The backends whose units inside one scrape target, the DP ranks of an
# engine, run their batches in one step. The mocker's virtual workers export
# ATOM's names and each steps on its own.
IN_STEP = ("atom",)
GAUGES = ("waiting", "running", "queued_prefill_tokens")
ROUTER_LOAD = "mesh_worker_prefill_tokens"
# The branches of `dp_sticky` that place a request of a session.
SESSION_BRANCHES = ("hit", "new", "inherit", "rebind", "expired", "rebalance")

# When a number of the verdict counts as small or large (README.md, "Verdict").
MIN_CONTROLLABLE_SHARE = 0.25
LARGE_LOSS = 0.05  # of the tokens the lower level computes
MODEL_GAP_POINTS = 0.03
MODEL_GAP_OF_MISS = 0.10
# The share of the waiting requests a unit could have taken at once, above
# which a placement lost and at or below which it could not have gained.
HIGH_MISPLACED_WAIT = 0.10
# A pool whose units have a request waiting for this share of their time is
# saturated: its queue is capacity, not placement.
SATURATED = 0.90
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


def scraped(names: dict | None) -> tuple:
    """The series that are read scrape by scrape, as line prefixes: the
    gauges, the router's load and shadow counter, and of the engines the
    queue histogram for the page's chart, the reuse counters for what a
    backlogged unit computes and the decode step for its fit to the batch."""
    wanted = tuple(names[k][0] for k in GAUGES if names and names[k])
    wanted += (ROUTER_LOAD, shadow.COUNTER)
    if names:
        wanted += tuple(names[k] for k in ("prompt", "gpu", "lower"))
        for histogram in (names["queue"], names["step"]):
            wanted += (histogram + "_sum", histogram + "_count")
    return wanted


def analyze(run: Path, ladder: bool = True, jobs: int = 1) -> dict:
    """The scorecard of a run directory. Without `ladder` the replay is
    skipped; `jobs` is the number of processes it may use."""
    config = rundir.read_config(run)
    start, end = config["start"] + config["warmup_s"], config["end"]
    requests = rundir.read_requests(run)
    for index, request in enumerate(requests):
        request.setdefault("request_id", f"#{index + 1}")
    names = ENGINES.get(config["backend"])
    slots(config)
    check_block_tokens(config)
    wanted = scraped(names)
    targets = rundir.read_metrics(run, config, start, end, wanted)
    finite_samples(targets)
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
    # Throughput counts the answers that ended in the window, whenever they began, up to
    # the last of them: the client stops sending at the window's end and the rest drains.
    ended = [
        (r["t_start_ms"] + r["e2e_ms"], r.get("output_tokens"))
        for r in requests
        if "e2e_ms" in r
        and start * 1000.0 <= r["t_start_ms"] + r["e2e_ms"] < end * 1000.0
    ]
    uncounted = sum(tokens is None for _, tokens in ended)
    if uncounted:
        # An answer without its token count is not an answer of no tokens.
        card.leave_out(
            "client.output_tokens_per_s",
            f"{uncounted} of the {len(ended)} answers that ended in the window have no "
            "output_tokens in bench/requests.jsonl",
        )
    elif ended and max(ended)[0] > start * 1000.0:
        seconds = max(ended)[0] / 1000.0 - start
        source = (
            "output_tokens of the answers that ended in the window / the seconds from "
            "the window's start to the last of them, bench/requests.jsonl"
        )
        card.put(
            "client.output_tokens_per_s",
            number(sum(t for _, t in ended) / seconds, len(ended), source),
        )
    if not window:
        card.fail(
            "no request of bench/requests.jsonl has its first token inside the window"
        )
    failed = [r for r in window if r.get("status", 200) != 200 or "ttft_ms" not in r]
    if len(failed) > MAX_FAILED * max(len(window), 1):
        card.fail(f"{len(failed)} of {len(window)} requests in the window failed")
    check_series(card, targets, start, end, names)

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
    decoders = [t for t in targets if t.role == "decode"]
    if names and engines:
        load_series(card, config, names, engines, window)
        scrapes = f"{len(engines)} {pool} scrape targets"
        system.unit_queues(card, names, engines, scrapes)
        system.capacity(card, names, engines, scrapes, MIN_LOAD_SCRAPES)
        ttft = first_token(routers, window)
        system.path(card, config, names, engines, decoders, ttft)
        if decoders:
            scrapes = f"{len(decoders)} decode scrape targets"
            system.decode(card, names, decoders, scrapes, False)
        elif pool == "regular":
            system.decode(card, names, engines, scrapes, True)
        else:
            card.leave_out("decode", "metrics/ has no file of a decode engine")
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
    headroom(card)
    card.put("validity", {"ok": card.ok, "reasons": card.reasons})
    card.put("verdict", verdict(card))
    card.put("thresholds", thresholds())
    order = (
        "run",
        "window",
        "controllable_share",
        "cache",
        "load",
        "capacity",
        "path",
        "decode",
        "client",
        "info",
        "decision",
        "overhead",
    )
    merged = {key: {} for key in order[3:]} | card.data
    odd = not_finite(merged)
    if odd:
        raise rundir.RunError(
            f"{run}: no scorecard: {', '.join(odd)}: not a finite number, as an input "
            "it is made of (a sample, a row of bench/, a key of config.md) is not one"
        )
    return {
        key: merged[key]
        for key in (*order, "shadow", "series", "validity", "verdict", "thresholds")
        if key in merged
    }


def finite_samples(targets: list) -> None:
    """The exposition format allows NaN and Inf as a sample. Of a series that
    is read scrape by scrape such a sample cannot be counted with: it is
    named, as what the tool cannot read."""
    for target in targets:
        for at, scrape in zip(target.times, target.gauges):
            for (metric, text), value in scrape.items():
                if not math.isfinite(value):
                    raise rundir.RunError(
                        f"metrics/{target.name}: {metric}{text} is {value} at the "
                        f"scrape of unix second {at:.3f}, not a number to count with"
                    )


def not_finite(node, path: str = "") -> list:
    """The key paths of a card under which a number is NaN or infinite."""
    if isinstance(node, dict):
        return [
            found
            for key, value in node.items()
            for found in not_finite(value, f"{path}.{key}" if path else key)
        ]
    if isinstance(node, list):
        return [found for value in node for found in not_finite(value, path)]
    return [path] if isinstance(node, float) and not math.isfinite(node) else []


def went_down(target, names: dict | None) -> tuple | None:
    """(series, scrape time) of the first counter of a target that is lower
    at a scrape than at the one before: the process restarted in between.
    Of the series that are kept scrape by scrape, those that only grow."""
    growing = {shadow.COUNTER}
    if names:
        growing |= {names[key] for key in ("prompt", "gpu", "lower")}
        growing |= {names[key] + "_count" for key in ("queue", "step")}
    scrapes = zip(target.gauges, target.gauges[1:], target.times[1:])
    for before, after, at in scrapes:
        for (metric, text), value in before.items():
            if metric in growing and after.get((metric, text), value) < value:
                return metric + text, at
    return None


def check_series(
    card: Card, targets: list, start: float, end: float, names: dict | None = None
) -> None:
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
        if statistics.median(spans) <= 0:
            # Two scrapes a second under stamps of whole seconds, or a file
            # that holds its scrapes twice: no scrape interval to count in.
            card.fail(
                f"{name} has scrapes under the same time stamp (a median scrape "
                "interval of 0 s): its scrapes cannot be told apart"
            )
            continue
        if max(spans) > 3 * statistics.median(spans) + 1:
            card.fail(f"{name} has a gap of {max(spans):.0f} s")
        # A process that was fresh at the window's start and restarts in it
        # ends above its first scrape: only the scrapes between show it.
        fell = went_down(target, names)
        if fell:
            card.fail(
                f"a counter of {name} went down {fell[1] - start:.0f} s into the window "
                f"({fell[0]}): the process restarted"
            )
        elif target.reset:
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
    source = f"tokens of one block of {chains.origin}"
    source += "" if chains.block else ": the requests' prompt tokens over their blocks"
    card.put("cache.block_tokens", number(per_block, len(usable), source))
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
    compute = (compute_time(engines, names) or {}).get("value")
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
    covered = card.data.get("cache", {}).get("covered")
    if covered:
        # The bound of a part of the requests bounds their reuse, not everyone's.
        card.leave_out(
            "cache.L0",
            f"the engines report more reuse ({100 * l5:.2f}%) than this bound "
            f"({100 * l0:.2f}%), which is of {100 * covered['value']:.1f}% of the window's "
            f"requests ({covered['why']}): the engines' count is of all of them, and the "
            "others may reuse more of their prompts than these",
        )
        return
    why = (
        f"the engines report more reuse ({100 * l5:.2f}%) than this bound ({100 * l0:.2f}%): "
        "the times of the replay's lookups and of its blocks are estimates"
    )
    if early is not None:
        why += f"; with every block in from its request's start the bound is {100 * early:.2f}%"
    card.leave_out("cache.L0", why)


def of_a_part(card: Card) -> str | None:
    """Why no level is set against the engines' count: the levels are
    replayed on a part of the window's requests (`cache.covered`), and the
    engines count the reuse of all of them."""
    covered = card.data.get("cache", {}).get("covered")
    if not covered:
        return None
    return (
        f"the levels are replayed on {100 * covered['value']:.1f}% of the window's "
        f"requests ({covered['why']}) and the engines count the reuse of all of them: a "
        "level of a part and L5 of all do not compare"
    )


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


def first_token(routers: list, window: list) -> tuple | None:
    """(mean, samples, where from) of the time to first token: the client's,
    else the router's."""
    timed = [r["ttft_ms"] / 1000.0 for r in window if "ttft_ms" in r]
    if timed:
        return sum(timed) / len(timed), len(timed), "bench/requests.jsonl"
    ttft = mean_of(routers, "mesh_router_ttft_seconds")
    return (*ttft, "mesh_router_ttft_seconds") if ttft else None


def token_intervals(card: Card, window: list) -> None:
    """The time between two tokens of an answer, as the client saw it: each
    answer's mean, and over the answers the mean and the P90 of that."""
    spaced = [
        (r["e2e_ms"] - r["ttft_ms"]) / (r["output_tokens"] - 1)
        for r in window
        if "ttft_ms" in r and "e2e_ms" in r and (r.get("output_tokens") or 0) > 1
    ]
    if not spaced:
        return
    source = (
        "of (e2e_ms - ttft_ms) / (output_tokens - 1) over the window's answers of two "
        "tokens or more, bench/requests.jsonl"
    )
    mean = sum(spaced) / len(spaced)
    card.put("client.itl_ms", number(mean, len(spaced), f"mean {source}"))
    slow = percentile(spaced, 0.9)
    card.put("client.itl_p90_ms", number(slow, len(spaced), f"p90 {source}"))
    if slow > 0:
        source = (
            "1000 / client.itl_p90_ms: the tokens a second of an answer at that P90"
        )
        card.put("client.interactivity_p90", number(1000.0 / slow, len(spaced), source))


def in_flight(card: Card, config: dict, window: list) -> None:
    """Where the client's requests are at a time, as means over the window:
    before their first token, and between it and their end. With `sessions`
    in the run block, the third part of a closed loop: the sessions that are
    between two requests."""
    seconds = card.get("window.seconds")
    timed = [r for r in window if "ttft_ms" in r and "e2e_ms" in r]
    if not timed or not seconds:
        return
    count = len(timed)
    whole = sum(r["e2e_ms"] for r in timed) / 1000.0
    first = sum(r["ttft_ms"] for r in timed) / 1000.0
    source = "of the window's answers, bench/requests.jsonl"
    card.put("client.request_s", number(whole / count, count, f"mean e2e_ms {source}"))
    over = f"{source}, their sum / the window's seconds"
    card.put(
        "client.before_first_token",
        number(first / seconds, count, f"ttft_ms {over}"),
    )
    card.put(
        "client.after_first_token",
        number((whole - first) / seconds, count, f"e2e_ms - ttft_ms {over}"),
    )
    if not config.get("sessions"):
        return
    try:
        between = float(config["sessions"]) - whole / seconds
    except ValueError:
        between = -1.0
    if not math.isfinite(between) or between < 0:
        card.leave_out(
            "client.between_requests",
            f"sessions of config.md ({config['sessions']}) is not a number of sessions "
            "that holds the requests in flight",
        )
        return
    source = "sessions of config.md less client.before_first_token and client.after_first_token"
    card.put("client.between_requests", number(between, count, source))


def engine_numbers(card, config, names, engines, routers, window) -> None:
    """What the engines of the pool measured: L5, the controllable share and the load."""
    scrapes = (
        f"{len(engines)} {engines[0].role if engines else 'engine'} scrape targets"
    )
    timed = [r["ttft_ms"] / 1000.0 for r in window if "ttft_ms" in r]
    ttft = first_token(routers, window)
    if timed:
        token_intervals(card, window)
        in_flight(card, config, window)
        source = "of the time to first token, bench/requests.jsonl"
        card.put("client.ttft_s", number(ttft[0], len(timed), f"mean {source}"))
        for name, share in (("p50", 0.5), ("p90", 0.9)):
            card.put(
                f"client.ttft_{name}_s",
                number(percentile(timed, share), len(timed), f"{name} {source}"),
            )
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
        for key in ("controllable_share", "load", "capacity", "path", "decode"):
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
    part = of_a_part(card)
    if part:
        card.leave_out("cache.model_gap, cache.efficiency_observed", part)
    else:
        difference(card, "model_gap", "L3", "L5")
    computed, took = card.get("cache.miss_per_request.L5"), card.get("load.compute_s")
    if computed and took:
        source = "tokens the engines computed per request (miss_per_request.L5) / load.compute_s"
        card.put(
            "decision.prefill_tokens_per_s",
            number(computed / took, card.data["cache"]["L5"]["n"], source),
        )
    for tier in () if part else ("", "_gpu"):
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
    compute = compute_time(engines, names)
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
    if compute["value"] is None:
        low, high = ((queue[0] + compute[end]) / ttft[0] for end in ("low", "high"))
        card.leave_out(
            "load.compute_s, controllable_share",
            f"{compute['how']}; with the queue that is {100 * low:.0f}% to "
            f"{100 * high:.0f}% of the time to first token",
        )
        return
    took = compute["value"]
    card.put("load.compute_s", number(*took, f"{compute['how']}, {scrapes}"))
    share = (queue[0] + took[0]) / ttft[0]
    if share > 1.0:
        # The engines' queue and compute time are a part of the time to first
        # token: more than the whole is no share of it.
        card.leave_out(
            "controllable_share",
            f"mean {names['queue']} ({queue[0]:.3f} s) and load.compute_s ({took[0]:.3f} s) "
            f"are {100 * share:.0f}% of the mean time to first token ({ttft[0]:.3f} s, "
            f"{ttft[2]}): the engines' times and the time to first token are not of the "
            "same requests, or the compute time counts a time more than once",
        )
        return
    source = f"(mean {names['queue']} + load.compute_s) {over}"
    card.put("controllable_share", number(share, ttft[1], source))


def slots(config: dict) -> float | None:
    """`max_num_seqs` of the run block: the requests a unit runs at once."""
    given = config.get("max_num_seqs")
    if not given:
        return None
    try:
        limit = float(given)
    except ValueError:
        limit = math.nan
    if not (math.isfinite(limit) and limit > 0):
        raise rundir.RunError(
            f"config.md: max_num_seqs is '{given}', not a number of requests"
        )
    return limit


def check_block_tokens(config: dict) -> None:
    """`block_tokens` of the run block, the tokens of one KV block of a unit,
    is a number of tokens where it is given: the replay scales the units'
    capacities by it, and no other value gives it a count of blocks."""
    given = config.get("block_tokens")
    if not given:
        return
    try:
        size = float(given)
    except ValueError:
        size = math.nan
    if not (math.isfinite(size) and size > 0):
        raise rundir.RunError(
            f"config.md: block_tokens is '{given}', not a number of tokens"
        )


def named(gauge: tuple) -> str:
    """A gauge as a scrape writes its series."""
    name, match = gauge
    labels = ",".join(
        (
            f'{key}=~"{"|".join(value)}"'
            if isinstance(value, tuple)
            else f'{key}="{value}"'
        )
        for key, value in match.items()
    )
    return name + (f"{{{labels}}}" if labels else "")


def idle_ticks(waiting: dict, running: dict, config: dict) -> dict:
    """Per tick at which both gauges have the same units: whether a request
    waits in the pool while a unit has none waiting and room to run one, and
    whether one waits while a unit has none waiting and runs none. A tick
    without a queue is neither: the shares made of these are of all ticks."""
    limit = slots(config)
    found = {}
    for at in sorted(set(waiting) & set(running)):
        wait, run = waiting[at], running[at]
        if wait.keys() != run.keys():
            continue
        queued = sum(wait.values()) >= QUEUE_FLOOR
        free = any(wait[u] == 0 and (limit is None or run[u] < limit) for u in wait)
        empty = any(wait[u] == 0 and run[u] == 0 for u in wait)
        found[at] = (queued and free, queued and empty)
    return found


def rank_of(target, gauge: tuple, unit_labels: tuple, value: str) -> str:
    """A unit inside a scrape target as the target's series of a gauge name
    it, `<label> <value>`: by the first of the unit labels they carry, which
    is how `ticks` tells the units of a target apart."""
    name, match = gauge
    for scrape in target.gauges:
        for metric, text in scrape:
            parsed = rundir.labels(text)
            if metric != name or not fits(parsed, match):
                continue
            label = next((k for k in unit_labels if k in parsed), None)
            if label and parsed[label] == value:
                return f"{label} {value}"
    return f'unit "{value}"'


def bare_ranks(names: dict, engines: list, keyed: dict) -> list:
    """The units inside a scrape target, the DP ranks of an engine, that
    report their waiting requests and never their running ones, beside ranks
    of the target that report both: `metrics/<target> (<label> <value>, ...)`
    per target."""
    held = {
        key: {unit for row in keyed[key].values() for unit in row}
        for key in ("waiting", "running")
    }
    found = []
    for target in engines:
        mine = {unit for unit in held["waiting"] if unit[0] == target.name}
        bare = sorted(unit[1] for unit in mine - held["running"])
        if bare and mine & held["running"]:
            ranks = (
                rank_of(target, names["waiting"], names["unit"], value)
                for value in bare
            )
            found.append(f"metrics/{target.name} ({', '.join(ranks)})")
    return found


def part_of_the_pool(config: dict, names: dict, engines: list, keyed: dict) -> dict:
    """Why a gauge of waiting or of running requests is not the pool's: a
    scrape target that never reports it is no unit of it, and its numbers
    would be of the other units; so is a rank inside a target that reports
    its waiting requests and never its running ones. Such a gauge is emptied."""
    why = {}
    for key in ("waiting", "running"):
        seen = {unit[0] for row in keyed[key].values() for unit in row}
        if len(seen) < len(engines):
            # A target may report the gauge at scrapes another has none of.
            rows = ticks(engines, names[key], names["unit"], keyed=True, partial=True)
            seen = {unit[0] for row in rows.values() for unit in row}
        lacking = [target.name for target in engines if target.name not in seen]
        if lacking:
            why[key] = (
                f"metrics/{', metrics/'.join(lacking)}: no {named(names[key])} in the "
                "window's scrapes, and the gauge of a part of the pool is not the pool's"
            )
    # A target without the gauge is named before the ranks of another are.
    ranks = () if "running" in why else bare_ranks(names, engines, keyed)
    if ranks:
        # The running requests of the target's other ranks are not the target's.
        why["running"] = (
            f"{', '.join(ranks)}: no {named(names['running'])} in the window's "
            "scrapes, and the gauge of a part of the pool is not the pool's"
        )
    units = len(next(iter(keyed["waiting"].values()), ()))
    listed = config.get("units", "").replace(",", " ").split()
    if "waiting" not in why and 0 < units < len(listed):
        why["waiting"] = why["running"] = (
            f"the scrapes hold {named(names['waiting'])} of {units} units and config.md "
            f"names {len(listed)}: the gauge of a part of the pool is not the pool's"
        )
    for key in why:
        keyed[key] = {}
    return why


def chord(mean: float, low: float, high: float, cap: float) -> float:
    """The least the mean of min(x, cap) can be over samples x between `low`
    and `high` whose mean is `mean`. min(x, cap) bends downward, so the least
    lies on the straight line between its values at the two ends."""
    if high <= low:
        return min(mean, cap)
    share = min(max((mean - low) / (high - low), 0.0), 1.0)
    return min(low, cap) + share * (min(high, cap) - min(low, cap))


# The load numbers that set a unit beside another, and the spread of a queue.
PLACED = (
    "idle_while_waiting",
    "empty_while_waiting",
    "misplaced_wait",
    "misplaced_wait_bound",
)
SPREAD = ("imbalance_p50", "imbalance_p90")
IN_STEP_NOTE = (
    "of one run, not a measure to set two runs against each other by: the units "
    "inside a scrape target are the DP ranks of an engine, which run their batches "
    "in one step. A rank with nothing waiting steps when its engine's busiest rank "
    "does, and a request waits for that step, so what a scrape shows beside a rank "
    "without a queue is not what another placement gains"
)


def placed_load(
    card: Card,
    config: dict,
    names: dict,
    engines: list,
    keyed: dict,
    idle: dict,
    scrapes: str,
) -> None:
    """Whether a unit could have taken a request that another kept waiting:
    as shares of the scrapes, and of the requests waiting at the scrapes that
    show a queue the least and the most a placement could have spared
    (README.md, `load.misplaced_wait`)."""
    limit = slots(config)
    waiting, running = keyed["waiting"], keyed["running"]
    units = len(waiting[next(iter(idle))])
    spans = {
        key: ranges(engines, names[key], names["unit"])
        for key in ("waiting", "running")
    }
    means = sorted({*spans["waiting"]["means"], *spans["running"]["means"]})
    sliced = bool(spans["waiting"]["sliced"] or spans["running"]["sliced"])
    of = f"{names['waiting'][0]}, {units} units, {scrapes}"
    through = ""
    if sliced or means:
        through = "; a gauge that is the mean of a slice of time counts by that mean, which is 0 when the gauge was 0 through the slice"
    room = "has none" + (f" and runs fewer than {limit:g}" if limit else "")
    for key, count, what in (
        ("idle_while_waiting", sum(free for free, _ in idle.values()), room),
        (
            "empty_while_waiting",
            sum(bare for _, bare in idle.values()),
            "has none and runs none",
        ),
    ):
        source = f"scrapes where a unit has waiting requests and another {what}, of all scrapes; {of}{through}"
        card.put(f"load.{key}", number(count / len(idle), len(idle), source))
    waited = least = most = 0.0
    for at in idle:
        wait, run = waiting[at], running[at]
        pool = sum(wait.values())
        if pool < QUEUE_FLOOR:
            continue
        waited += pool
        empty = sum(wait[u] == 0 and run[u] == 0 for u in wait)
        if means:
            least += min(pool, empty)
            continue
        # Per unit, the lowest and the highest of its waiting and of its
        # running requests over what the scrape stands for.
        held = {
            u: (*spans["waiting"]["spans"][at][u], *spans["running"]["spans"][at][u])
            for u in wait
        }
        spared = chord(
            pool,
            sum(low for low, _, _, _ in held.values()),
            sum(high for _, high, _, _ in held.values()),
            empty,
        )
        beside = pool if any(h[0] == 0 and h[2] == 0 for h in held.values()) else 0.0
        if limit:
            # Requests that wait for a slot: a unit with none waiting takes
            # one for each slot it has free.
            free = sum(
                limit - h[3] for u, h in held.items() if wait[u] == 0 and h[3] < limit
            )
            full = [u for u, h in held.items() if h[2] >= limit]
            for_a_slot = chord(
                sum(wait[u] for u in full),
                sum(held[u][0] for u in full),
                sum(held[u][1] for u in full),
                free,
            )
            spared = max(spared, for_a_slot)
            if not beside and any(h[0] == 0 and h[2] < limit for h in held.values()):
                beside = sum(wait[u] for u, h in held.items() if h[3] >= limit)
        least += spared
        most += beside
    both = "load.misplaced_wait, load.misplaced_wait_bound"
    if not waited:
        card.leave_out(both, "no scrape shows a queue, a request waiting in the pool")
        return
    source = "of the requests waiting at the scrapes that show a queue, "
    if means:
        one = (
            "one for each unit that had none waiting and ran none through a whole scrape "
            "interval: an estimate from means, neither the least nor the most a placement loses"
        )
        card.put(
            "load.misplaced_wait",
            number(least / waited, waited, f"{source}{one}; {of}"),
        )
        card.leave_out(
            "load.misplaced_wait_bound",
            f"the scrapes of {', '.join(means)} hold the waiting and the running requests "
            "as means of a scrape interval without its lowest and highest sample (files of "
            "an earlier `doctor scrapes`): whether a unit was empty for a part of an interval "
            "is not known. load.misplaced_wait counts the units that were empty through a "
            "whole interval and is an estimate, not what a placement loses for certain; "
            "write the scrape files again with `doctor scrapes` for both figures",
        )
        return
    one = "the least a placement loses: one for each unit that had none waiting and ran none"
    every = "all that waited at a scrape where a unit had none waiting and ran none"
    if limit:
        one += (
            f", or the requests waiting on a unit that ran {limit:g}, one for each free "
            "slot of the units with none waiting, whichever is more"
        )
        every += (
            f", else those waiting on a unit that ran {limit:g} at a scrape where a unit "
            "with none waiting ran fewer"
        )
    if sliced:
        one += (
            "; a mean of a slice counts by what held through the slice, the waiting "
            "requests by the least their lowest and highest sample allow"
        )
        every += "; a mean of a slice counts by its lowest sample, as a unit may have been so at an instant of the slice"
    card.put(
        "load.misplaced_wait", number(least / waited, waited, f"{source}{one}; {of}")
    )
    card.put(
        "load.misplaced_wait_bound",
        number(most / waited, waited, f"{source}{every}; {of}"),
    )


def in_step(card: Card, config: dict, waiting: dict, scrapes: str) -> None:
    """Names the load numbers that set one unit beside another as numbers of
    one run where units of the pool step together (IN_STEP): the most units
    inside one scrape target goes on the card as `load.units_in_step`, by
    which a comparison knows to rank no configuration by those numbers."""
    if config.get("backend") not in IN_STEP:
        return
    inside: dict = {}
    for target, _ in next(iter(waiting.values())):
        inside[target] = inside.get(target, 0) + 1
    if max(inside.values()) < 2:
        return
    source = f"the most units inside one scrape target, which step together; {scrapes}"
    card.put("load.units_in_step", number(max(inside.values()), len(inside), source))
    card.leave_out(", ".join(f"load.{key}" for key in PLACED), IN_STEP_NOTE)


def engine_load(
    card: Card, config: dict, names: dict, engines: list, scrapes: str
) -> None:
    keyed = {
        k: ticks(engines, names[k], names["unit"], keyed=True) if names[k] else {}
        for k in GAUGES
    }
    absent = part_of_the_pool(config, names, engines, keyed)
    for key in ("waiting", "running"):
        pool = [sum(row.values()) for row in keyed[key].values()]
        if pool:
            source = f"mean over the scrapes of {names[key][0]}, the units together; {scrapes}"
            card.put(
                f"load.{key}_requests", number(sum(pool) / len(pool), len(pool), source)
            )
        elif key in absent:
            card.leave_out(f"load.{key}_requests", absent[key])
    units = len(next(iter(keyed["waiting"].values()), ()))
    why = absent.get("waiting")
    if why is None and (len(keyed["waiting"]) < 2 or units < 2):
        why = f"needs {names['waiting'][0]} of two or more units over time"
    if why:
        for key in ("queued", *PLACED, *SPREAD):
            card.leave_out(f"load.{key}", why)
        return
    idle = idle_ticks(keyed["waiting"], keyed["running"], config)
    paired = len(idle) > 1
    if not paired:
        # Without the running requests of the same units nothing says whether a
        # unit could have taken a request: the queue alone is read.
        why = absent.get("running") or (
            f"needs {named(names['running'])} of the units at two or more of the "
            f"scrapes that have their {named(names['waiting'])}"
        )
        for key in PLACED:
            card.leave_out(f"load.{key}", why)
    waiting = [keyed["waiting"][at] for at in (idle if paired else keyed["waiting"])]
    if len(waiting) < MIN_LOAD_SCRAPES:
        # The numbers made of these scrapes, among them the two figures the
        # verdict's load side goes by.
        card.leave_out(
            "load.queued, load.idle_while_waiting, load.misplaced_wait, "
            "load.misplaced_wait_bound, load.imbalance",
            f"{len(waiting)} scrapes of the gauges in the window: a coarse sample",
        )
    queued = sum(sum(row.values()) >= QUEUE_FLOOR for row in waiting)
    card.put(
        "load.queued",
        number(
            queued / len(waiting),
            len(waiting),
            "scrapes where the pool's waiting requests add up to one or more, of all "
            f"scrapes; {names['waiting'][0]}, {scrapes}",
        ),
    )
    if paired:
        placed_load(card, config, names, engines, keyed, idle, scrapes)
        in_step(card, config, keyed["waiting"], scrapes)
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
    buckets of whole scrape intervals, for the page's charts. The buckets are
    cut on the grid of the scrape interval (`grid`), not at the scrapes' own
    stamps: a bucket runs from the tick of its first scrape to the tick of
    the next one's, and the last to the window's end: the scrapes left over
    are no whole bucket, so its length is given beside the others'."""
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
        k: []
        for k in (
            "seconds",
            "idle_while_waiting",
            "imbalance",
            "queue_share",
            "ttft_s",
            "requests",
        )
    }
    for index in range(0, len(numbered), per):
        chunk = numbered[index : index + per]
        low = chunk[0]
        high = numbered[min(index + per, len(numbered) - 1)]
        begins, ends = (origin + at * step for at in (low, high))
        if index + per >= len(numbered):
            ends = max(config["end"], begins)
        series["seconds"].append(
            round((begins + ends) / 2 - config["start"] - config["warmup_s"], 1)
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
        edges = [1000 * begins, 1000 * ends]
        took = [
            ttft
            for _, ttft in first_tokens[
                bisect.bisect_left(first_tokens, (edges[0],)) : bisect.bisect_left(
                    first_tokens, (edges[1],)
                )
            ]
        ]
        series["ttft_s"].append(
            round(sum(took) / len(took) / 1000, 6) if took else None
        )
        series["requests"].append(len(took))
        share = None
        if all(k in totals[x] for x in totals for k in (low, high)) and high > low:
            spent = totals["_sum"][high] - totals["_sum"][low]
            done = totals["_count"][high] - totals["_count"][low]
            if done > 0 and spent >= 0 and took:
                share = round(spent / done / (sum(took) / len(took) / 1000), 6)
        series["queue_share"].append(share)
    series["bucket_s"] = round(per * step, 3)
    series["last_bucket_s"] = round(ends - begins, 3)
    series["source"] = (
        f"per bucket of {per} scrape intervals: the share of scrapes with a unit idle while "
        f"another waits; the median of max / mean of {spread[0]}; the mean of {names['queue']} "
        "over the mean time to first token of the requests whose first token fell in it; "
        "that mean time to first token, and the number of those requests. The buckets are "
        "cut on the grid of the scrape interval, the first scrape plus whole median "
        "intervals, not at the scrapes' own stamps. The last bucket runs from its place "
        "on that grid to the window's end, last_bucket_s seconds"
    )
    card.put("series", series)


def measured_round_robin(card: Card, run: Path, config: dict) -> None:
    """The reuse of the same scene's round-robin run, when it lies beside
    this one or beside the run this one retries (`<run>.retry<n>`). The
    round-robin run and its own retries have no such neighbour: a retry is
    not measured against the attempt it replaces. The other run is not this
    card's business: whatever is wrong with it leaves the number out and is
    named."""
    other = run.parent / f"run_{config['scene']}_round_robin"
    mine = run.name.split(".retry")[0]
    if (
        mine != f"run_{config['scene']}_{config['policy']}"
        or mine == other.name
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
    part = of_a_part(card)
    if part:
        card.leave_out("cache.efficiency_measured", part)
    elif l2 is not None and l5 is not None and l2 > rr:
        source = (
            f"(L5 - rr_measured) / (L2 - rr_measured), rr_measured from {other.name}"
        )
        card.put(
            "cache.efficiency_measured",
            number((l5 - rr) / (l2 - rr), card.data["cache"]["L5"]["n"], source),
        )


def headroom(card: Card) -> None:
    """The tokens the engines compute above the reference placement (L2), as
    a share of what they compute, and the same in points of the device tier.
    It holds what routing could still gain on the cache side and the replay's
    model gap together: miss L5 - miss L2 is (miss L3 - miss L2), the
    router's placements against the reference, plus (miss L5 - miss L3), the
    engines against the replay of those placements. With L3 the first part
    is given beside it. Negative where the router reuses more than the
    reference, which is a reference and no bound. On the load side the gain
    lies between load.misplaced_wait and its bound, within what the pool's
    capacity leaves."""
    reference = card.get("cache.miss_per_request.L2")
    observed = card.get("cache.miss_per_request.L5")
    part = of_a_part(card)
    if part:
        card.leave_out("cache.headroom, cache.headroom_gpu", part)
    elif reference is None or not observed:
        card.leave_out(
            "cache.headroom",
            "no cache.miss_per_request.L2 or no cache.miss_per_request.L5",
        )
    else:
        source = (
            "(miss_per_request.L5 - miss_per_request.L2) / miss_per_request.L5: the share "
            "of the tokens the engines compute that the reference placement would not; "
            "the routing loss and the replay's model gap together"
        )
        count = card.data["cache"]["miss_per_request"]["L5"]["n"]
        card.put(
            "cache.headroom", number((observed - reference) / observed, count, source)
        )
        routed = card.get("cache.miss_per_request.L3")
        if routed is not None:
            source = (
                "(miss_per_request.L3 - miss_per_request.L2) / miss_per_request.L5: the "
                "part of cache.headroom that is the router's placements against the "
                "reference; the rest is the model gap"
            )
            card.put(
                "cache.headroom_routing",
                number((routed - reference) / observed, count, source),
            )
    block = card.get("cache.block_tokens")
    if block and observed:
        source = (
            "cache.block_tokens / miss_per_request.L5: a level counts what a request "
            "computes in whole blocks, so it is no nearer the engines' count than this"
        )
        count = card.data["cache"]["miss_per_request"]["L5"]["n"]
        card.put("cache.resolution", number(block / observed, count, source))
    device, engines = card.get("cache.L2_gpu"), card.get("cache.L5_gpu")
    if device is not None and engines is not None and not part:
        count = card.data["cache"]["L5_gpu"]["n"]
        card.put(
            "cache.headroom_gpu",
            number(device - engines, count, "L2_gpu - L5_gpu, the device tier alone"),
        )


def thresholds() -> dict:
    """What the verdict calls small or large, for the reader of a card."""
    return {
        "min_controllable_share": MIN_CONTROLLABLE_SHARE,
        "large_loss_of_computed": LARGE_LOSS,
        "model_gap_points": MODEL_GAP_POINTS,
        "model_gap_of_computed": MODEL_GAP_OF_MISS,
        "high_misplaced_wait": HIGH_MISPLACED_WAIT,
        "queue_floor_requests": QUEUE_FLOOR,
        "saturated_backlogged_share": SATURATED,
        # What decides whether a number is on the card: choices too, not
        # measured limits.
        "min_load_scrapes": MIN_LOAD_SCRAPES,
        "min_backlogged_unit_seconds": system.MIN_BACKLOGGED_S,
        "min_unit_queue_samples": system.MIN_UNIT_SAMPLES,
        "fit_buckets": system.FIT_BUCKETS,
        "min_fit_buckets": system.MIN_FIT_BUCKETS,
        "min_fit_batch_spread": system.MIN_FIT_SPREAD,
        "max_stage_overlap": system.MAX_OVERLAP,
        "max_stage_count_spread": MAX_STAGE_COUNT_SPREAD,
        "said": (
            f"routing is not the bottleneck below a controllable share of {MIN_CONTROLLABLE_SHARE:.0%}; "
            f"a loss is large above {LARGE_LOSS:.0%} of the tokens the lower level computes; the replay "
            f"model is off above {100 * MODEL_GAP_POINTS:.0f} points or {MODEL_GAP_OF_MISS:.0%} of the "
            f"tokens the engines compute; the load is uneven when a unit could have taken more "
            f"than {HIGH_MISPLACED_WAIT:.0%} of the waiting requests at once for certain "
            f"(load.misplaced_wait), even when none could have taken more than that "
            f"(load.misplaced_wait_bound), and not settled between the two; the pool is "
            f"saturated when a request waits on its units at {SATURATED:.0%} of their scrapes "
            "or more"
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
    # The load side. A placement lost what a unit could have taken at once
    # for certain, and could not have gained more than what one may have
    # taken: uneven above the line by the first, even at or below it by the
    # second, and not settled between them. The spread of the queues alone
    # says neither: with fewer requests waiting than units no placement
    # spreads them evenly, and among busy units it moves who waits.
    least, most = (card.get(f"load.misplaced_wait{end}") for end in ("", "_bound"))
    skew = card.get("load.imbalance_p90")
    uneven, between = None, ""
    if least is None and card.get("load.queued") == 0:
        uneven, load = False, "no request waits in the pool at any scrape"
    elif least is None:
        load = "the misplaced wait is unknown"
    elif most is None:
        load = (
            f"misplaced wait {100 * least:.1f}% by the means of the scrape intervals, "
            "with no upper figure"
        )
    else:
        load = f"misplaced wait {100 * least:.1f}% to {100 * most:.1f}%"
        if least > HIGH_MISPLACED_WAIT:
            uneven = True
        elif most <= HIGH_MISPLACED_WAIT:
            uneven = False
        else:
            between = (
                "; what a placement could have spared lies on both sides of "
                f"{HIGH_MISPLACED_WAIT:.0%} of the waiting"
            )
    load += "" if skew is None else f", imbalance P90 {skew:.2f}"
    backlogged = card.get("capacity.backlogged_share")
    saturated = None if backlogged is None else backlogged >= SATURATED
    full = ""
    if saturated:
        full = (
            f"the pool is saturated: a request waits on its units at {100 * backlogged:.0f}% "
            "of their scrapes, so the queue is capacity"
        )
    # Without the share nothing says whether the queue is capacity: it is
    # said, never read as a pool that is not saturated.
    unknown = (
        "; whether the pool is saturated is unknown (no capacity.backlogged_share)"
        if saturated is None
        else ""
    )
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
            + (f"; {full}" if full else unknown)
        )
    if uneven and full:
        return (
            f"{full}, and its queues are uneven: {gap}, {load}; the load term moves who "
            "waits, more prefill capacity or less prefill work moves how long"
        )
    if uneven:
        return (
            f"affinity is too strong or the load view is stale: {gap}, but {load}; look at the "
            f"load term, updates from engine progress and charging at selection{unknown}"
        )
    if full:
        return (
            f"{full}: {gap} and {load}; add prefill capacity, or spare prefill work "
            "(cache.headroom is what the reference placement would spare, the replay's "
            "model gap included)"
        )
    if uneven is None:
        return f"no verdict on the load side: {gap}, but {load}{between}{unknown}"
    if unknown:
        return f"routing is close to the reference: {gap} and {load}{unknown}"
    return (
        f"routing is close to the reference: {gap} and {load}; the remaining margin is on "
        "the system side"
    )


def write(card: dict, name: str, output: Path) -> str:
    """Writes scorecard.json, scorecard.txt and scorecard.html; returns the text."""
    # All three are made before the directory is: a card that cannot be
    # written leaves no empty directory for a later reader to take for a run's.
    text = render(card, name)
    odd = not_finite(card)
    if odd:
        raise rundir.RunError(
            f"{output}: no scorecard is written: {', '.join(odd)} is not a finite number"
        )
    encoded = json.dumps(card, indent=2, allow_nan=False) + "\n"
    html = page.render(card, name)
    output.mkdir(parents=True, exist_ok=True)
    (output / "scorecard.json").write_text(encoded)
    (output / "scorecard.txt").write_text(text)
    (output / "scorecard.html").write_text(html)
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
    spared = f"{shown('load.misplaced_wait')} to {shown('load.misplaced_wait_bound')}"
    if value("load.misplaced_wait") is not None and (
        value("load.misplaced_wait_bound") is None
    ):
        # Scrape files with means alone give one figure, and it is no lower end.
        spared = f"{shown('load.misplaced_wait')}, an estimate from means with no upper figure"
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
        row(
            "        headroom  tokens computed above L2",
            "",
            shown("cache.headroom"),
        )
        + f"   device tier {shown('cache.headroom_gpu', '{:.2%}').rstrip('%')} pt"
        + f"   resolved to {shown('cache.resolution')}"
        + "   (the load side: misplaced wait, capacity)",
        row("load    idle-while-waiting share", "", shown("load.idle_while_waiting"))
        + f"   with nothing running on the idle unit {shown('load.empty_while_waiting')}"
        + f"   of all scrapes; a request waits at {shown('load.queued')}"
        + f"   misplaced wait {spared}"
        + (
            "   (units of an engine step together: of this run, not for comparing runs)"
            if value("load.units_in_step")
            else ""
        ),
        row("        imbalance max/mean  P50 / P90", "", both),
        row("        queue share of TTFT", "", shown("load.queue_share"))
        + f"   queue of the slowest / fastest unit {shown('load.queue_slowest_s', '{:.2f}')}"
        f" / {shown('load.queue_fastest_s', '{:.2f}')} s"
        + f"   waiting / running {shown('load.waiting_requests', '{:.1f}')}"
        f" / {shown('load.running_requests', '{:.1f}')} requests",
        row(
            "capacity  tokens computed/s a unit",
            "",
            shown("capacity.computed_tokens_per_s_per_unit", "{:,.0f}"),
        )
        + f"   with work waiting {shown('capacity.backlogged_tokens_per_s_per_unit', '{:,.0f}')}"
        + f"   utilization {shown('capacity.utilization', '{:.2f}')}"
        + f"   a request waiting at {shown('capacity.backlogged_share')} of the units' scrapes"
        + f"   queue / compute {shown('capacity.queue_over_compute', '{:.2f}')}",
        row(
            "path    outside engines / render / queue / compute (s)",
            "",
            " / ".join(
                shown(key, "{:.3f}")
                for key in (
                    "path.outside_engines_s",
                    "path.render_s",
                    "load.queue_s",
                    "load.compute_s",
                )
            ),
        )
        + f"   hand-over {shown('path.handover_s', '{:.3f}')}"
        + f"   decode first step {shown('path.decode_first_s', '{:.3f}')}",
        row(
            "decode  batch / step (ms) / tokens/s a unit",
            "",
            f"{shown('decode.batch', '{:.1f}')} / {shown('decode.step_ms', '{:.1f}')} / "
            f"{shown('decode.output_tokens_per_s_per_unit', '{:,.0f}')}",
        )
        + f"   step = {shown('decode.step_fit.intercept_ms', '{:.1f}')} + "
        f"{shown('decode.step_fit.per_request_ms', '{:.3f}')} x batch (ms)"
        + f"   reused in place {shown('decode.reused_in_place')}",
        row(
            "client  TTFT mean / P50 / P90 (s)",
            "",
            " / ".join(
                shown(f"client.{key}", "{:.2f}")
                for key in ("ttft_s", "ttft_p50_s", "ttft_p90_s")
            ),
        )
        + f"   output tokens/s {shown('client.output_tokens_per_s', '{:,.0f}')}"
        + f"   ITL P90 {shown('client.itl_p90_ms', '{:.2f} ms')}"
        + f"   in flight before / after the first token {shown('client.before_first_token', '{:.1f}')}"
        f" / {shown('client.after_first_token', '{:.1f}')}"
        + f"   between requests {shown('client.between_requests', '{:.1f}')}",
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
