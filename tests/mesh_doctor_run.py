# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A run directory small enough to work out by hand, for the `doctor` tests."""

import gzip
import json
from pathlib import Path

T0 = 1_796_000_000  # bench start, unix seconds
U0, U1 = "http://p:1@0", "http://p:1@1"

# One warm-up request, then five in the window; 10 tokens a block.
#            id    at  session parent chain                        unit
REQUESTS = (
    ("w1", 1, "A", None, [1, 2, 3, 4], U0),
    ("r1", 20, "A", None, [1, 2, 3, 4, 5, 6], U0),
    ("r2", 30, "B", "A", [1, 2, 7, 8], U1),
    ("r3", 40, "B", "A", [1, 2, 7, 8, 9], U1),
    ("r4", 50, "C", None, [11, 12, 13, 14, 15, 16], U0),
    ("r5", 60, "A", None, [1, 2, 3, 4, 5, 6, 17], U0),
)
# Tokens the five window requests (60 + 40 + 50 + 60 + 70 = 280 prompt tokens)
# reuse, worked out from the rules of the cache model's vectors:
#   L0, no bound:                         40 + 20 + 40 + 0 + 60 = 160
#   L1, one cache of 12 blocks:           40 + 20 + 40 + 0 + 30 = 130  (r4 pushes out 6, 5, 4)
#   L2, either reference, 6 blocks each:  40 + 20 + 40 + 0 + 30 = 130  (C goes to the empty unit)
#   L3, the router's units:               40 +  0 + 40 + 0 +  0 =  80  (B on u1; r4 empties u0)
#   round-robin (u0, u1, u0, ...):         0 + 20 + 20 + 0 + 30 =  70
PROMPT = 280

CONFIG = {
    "scene": "tiny",
    "policy": "agentic",
    "backend": "atom",
    "model": "m",
    "bench_start_utc": "2026-11-30T00:53:20Z",
    "bench_end_utc": str(T0 + 110),
    "warmup_s": "10",
    "block_tokens": "10",
    "kv_capacity_blocks": "6",
    "units": f"{U0} {U1}",
}

ROUTER_END = """\
# TYPE mesh_route_branch_total counter
mesh_route_branch_total{pool="prefill",policy="agentic",branch="hit"} 13
mesh_route_branch_total{pool="prefill",policy="agentic",branch="miss"} 2
mesh_route_branch_total{pool="decode",policy="least_load",branch="least_load"} 15
# TYPE mesh_route_cache_tokens_total counter
mesh_route_cache_tokens_total{pool="prefill",kind="prompt"} 1280
mesh_route_cache_tokens_total{pool="prefill",kind="cached"} 1080
# TYPE mesh_route_cache_estimate_tokens_total counter
mesh_route_cache_estimate_tokens_total{pool="prefill",kind="prompt"} 1280
mesh_route_cache_estimate_tokens_total{pool="prefill",kind="estimated"} 1100
mesh_route_cache_estimate_tokens_total{pool="prefill",kind="actual"} 1080
# TYPE mesh_route_cache_estimate_error_ratio histogram
mesh_route_cache_estimate_error_ratio_bucket{pool="prefill",le="-0.01"} 11
mesh_route_cache_estimate_error_ratio_bucket{pool="prefill",le="0"} 12
mesh_route_cache_estimate_error_ratio_bucket{pool="prefill",le="0.01"} 14
mesh_route_cache_estimate_error_ratio_bucket{pool="prefill",le="+Inf"} 15
mesh_route_cache_estimate_error_ratio_sum{pool="prefill"} 0.5
mesh_route_cache_estimate_error_ratio_count{pool="prefill"} 15
# TYPE mesh_route_prefix_match_ratio histogram
mesh_route_prefix_match_ratio_sum{pool="prefill",policy="agentic"} 12.5
mesh_route_prefix_match_ratio_count{pool="prefill",policy="agentic"} 15
# TYPE mesh_route_selected_worker_active_requests histogram
mesh_route_selected_worker_active_requests_sum{pool="prefill",policy="agentic",branch="hit"} 19
mesh_route_selected_worker_active_requests_count{pool="prefill",policy="agentic",branch="hit"} 13
# TYPE mesh_router_requests_total counter
mesh_router_requests_total{model="m"} 15
# TYPE mesh_selected_dp_rank_total counter
mesh_selected_dp_rank_total{pool="prefill",worker="http://p:1",dp_rank="0"} 9
mesh_selected_dp_rank_total{pool="prefill",worker="http://p:1",dp_rank="1"} 6
mesh_selected_dp_rank_total{pool="decode",worker="http://d:1",dp_rank="none"} 15
"""
# The same series at the window's first scrape: 10 requests earlier.
ROUTER_START = (
    ROUTER_END.replace(" 13\n", " 10\n")
    .replace('branch="miss"} 2', 'branch="miss"} 0')
    .replace(" 15\n", " 10\n")
    .replace(" 1280\n", " 1000\n")
    .replace(" 1080\n", " 1000\n")
    .replace(" 1100\n", " 1000\n")
    .replace('le="-0.01"} 11', 'le="-0.01"} 10')
    .replace('le="0"} 12', 'le="0"} 10')
    .replace('le="0.01"} 14', 'le="0.01"} 10')
    .replace('_sum{pool="prefill"} 0.5', '_sum{pool="prefill"} 0')
    .replace(" 12.5\n", " 10\n")
    .replace(" 19\n", " 10\n")
)

# Waiting requests and queued prefill tokens of the two ranks at six scrapes.
WAITING = ((2, 0), (0, 0), (1, 1), (0, 3), (0, 0), (4, 0))
QUEUED = ((100, 300), (0, 0), (50, 50), (0, 400), (0, 0), (30, 10))
SCRAPE_AT = (12, 32, 52, 72, 92, 108)


def engine_scrape(index: int) -> str:
    done = 5 if index == len(SCRAPE_AT) - 1 else 0
    lines = [
        "# TYPE atom:request_queue_time_seconds histogram",
        "# TYPE atom:prefill_request_gpu_forward_seconds histogram",
        "# TYPE atom:gpu_forward_seconds histogram",
        "# TYPE atom:prefix_cache_full_tokens_total counter",
        f"atom:prefix_cache_full_tokens_total {5000 + 56 * done}",
        "# TYPE atom:prefix_cache_cached_tokens_total counter",
        f"atom:prefix_cache_cached_tokens_total {4000 + 14 * done}",
        "# TYPE atom:prefix_cache_offload_tokens_total counter",
        f"atom:prefix_cache_offload_tokens_total {100 + 2 * done}",
        "# TYPE atom:scheduler_requests gauge",
        "# TYPE atom:dp_queued_prefill_tokens gauge",
        "# TYPE atom:scheduler_kv_cache_blocks gauge",
    ]
    for rank in (0, 1):
        # 5 requests in the window: 1.0 s of queue and 0.5 s of prefill in all.
        share = (3, 2)[rank] if done else 0
        lines += [
            f'atom:request_queue_time_seconds_sum{{dp_rank="{rank}"}} {7 + 0.2 * share}',
            f'atom:request_queue_time_seconds_count{{dp_rank="{rank}"}} {40 + share}',
            f'atom:prefill_request_gpu_forward_seconds_sum{{dp_rank="{rank}",pp_rank="0"}} {3 + 0.1 * share}',
            f'atom:prefill_request_gpu_forward_seconds_count{{dp_rank="{rank}",pp_rank="0"}} {40 + share}',
            f'atom:gpu_forward_seconds_sum{{dp_rank="{rank}"}} {(1.0, 3.0)[rank] * (1 + done)}',
            f'atom:gpu_forward_seconds_count{{dp_rank="{rank}"}} {10 * (1 + done)}',
            f'atom:scheduler_requests{{dp_rank="{rank}",state="waiting"}} {WAITING[index][rank]}',
            f'atom:scheduler_requests{{dp_rank="{rank}",state="running"}} {3 + rank}',
            f'atom:dp_queued_prefill_tokens{{rank="{rank}"}} {QUEUED[index][rank]}',
            f'atom:scheduler_kv_cache_blocks{{dp_rank="{rank}",state="total"}} 6',
        ]
    return "\n".join(lines) + "\n"


def route_line(request: str, unit: str, at: float, with_id: bool = True) -> str:
    worker, rank = unit.split("@")
    span = f'http_request{{method=POST request_id="{request}"}}: ' if with_id else ""
    stamp = f"2026-11-30 00:{53 + int(at + 20) // 60:02d}:{int(at + 20) % 60:02d}"
    return (
        f"\x1b[2m{stamp}\x1b[0m \x1b[32m INFO\x1b[0m {span}mesh::route: src/observability/route_trace.rs:188: "
        f'Selected worker pool="prefill" policy="agentic" branch="hit" worker="{worker}" dp_rank={rank} '
        f"match_ratio=0.5 active_requests=1 media_count=0\n"
        f'{stamp}  INFO {span}mesh::route: Selected worker pool="decode" policy="least_load" '
        f'branch="least_load" worker="http://d:1" dp_rank=0 active_requests=1 media_count=0\n'
    )


def make_run(root: Path, name: str = "run_tiny_agentic", **change) -> Path:
    """The tiny run; `change` replaces config keys (None drops one) or, for
    `chains`, `route`, `route_ids`, `router`, `engine`, a part of the run."""
    run = root / name
    for part in ("metrics", "bench", "router"):
        (run / part).mkdir(parents=True)
    parts = {
        k: change.pop(k, True)
        for k in ("chains", "route", "route_ids", "router", "engine")
    }
    config = {k: v for k, v in (CONFIG | change).items() if v is not None}
    block = "".join(f"{k}: {v}\n" for k, v in config.items())
    (run / "config.md").write_text(
        f"# tiny\n\nA run for the tests.\n\n```run\n{block}```\n"
    )
    with (
        (run / "bench/requests.jsonl").open("w") as requests,
        gzip.open(run / "bench/chains.jsonl.gz", "wt") as chains,
        (run / "router/route.log").open("w") as route,
    ):
        chains.write(json.dumps({"hash": {"scheme": "test", "block": 10}}) + "\n")
        seen: dict = {}
        for request, at, session, parent, chain, unit in REQUESTS:
            row = {
                "request_id": request,
                "session": session,
                "t_start_ms": (T0 + at) * 1000,
                "ttft_ms": 500.0,
                "e2e_ms": 2500.0,
                "prompt_tokens": 10 * len(chain),
                "cached_tokens": 10 * len(chain) - 20,
                "output_tokens": 5,
                "status": 200,
            }
            if parent:
                row["parent_session"] = parent
            requests.write(json.dumps(row) + "\n")
            # Continue the request with the longest common prefix seen so far.
            best = max(seen, key=lambda r: common(seen[r], chain), default=None)
            keep = common(seen[best], chain) if best else 0
            blocks = {"keep": keep, "append": chain[keep:]} | (
                {"after": best} if keep else {}
            )
            chains.write(json.dumps({"request_id": request, "blocks": blocks}) + "\n")
            seen[request] = chain
            route.write(route_line(request, unit, at, parts["route_ids"]))
    if not parts["chains"]:
        (run / "bench/chains.jsonl.gz").unlink()
    if not parts["route"]:
        (run / "router/route.log").unlink()
    if parts["router"]:
        text = "".join(
            f"# scrape_ts_ms {(T0 + at) * 1000}\n"
            + (ROUTER_START if i == 0 else ROUTER_END)
            for i, at in enumerate(SCRAPE_AT)
        )
        # Scrapes of the warm-up and after the bench: not the window's.
        early = f"# scrape_ts_ms {(T0 + 2) * 1000}\n" + ROUTER_START.replace(
            " 1000\n", " 0\n"
        )
        late = f"# scrape_ts_ms {(T0 + 115) * 1000}\n" + ROUTER_END.replace(
            " 1280\n", " 9999\n"
        )
        (run / "metrics/router.prom").write_text(early + text + late)
    if parts["engine"]:
        with gzip.open(run / "metrics/prefill-0.prom.gz", "wt") as handle:
            for index, at in enumerate(SCRAPE_AT):
                handle.write(
                    f"# scrape_ts_ms {(T0 + at) * 1000 + 40}\n" + engine_scrape(index)
                )
    return run


def common(a: list, b: list) -> int:
    return next(
        (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))
    )


def make_flat_run(
    root: Path, servers: dict, name: str = "run_flat_plain", **change
) -> Path:
    """A run on vLLM rank servers that comes to the load side of the verdict.

    Its requests share no block and its engines report no reuse: every level
    of the ladder is 0, and the cache side has no finding. `servers` maps a
    file of metrics/ to what that server's gauges of (waiting, running)
    requests hold at its scrapes, one every 2 s from the bench's start to
    its end: a number is an instant, (mean, lowest, highest) the mean of a
    slice as `doctor scrapes` writes it, None a gauge the server does not
    export. One request a second gets its first token after 0.5 s, of which
    the engines report 0.2 s of queue and 0.1 s of prefill: routing controls
    60% of it. `change` replaces config keys.
    """
    scrapes = len(next(iter(servers.values())))
    seconds = 2 * (scrapes - 1)
    run = root / name
    for part in ("metrics", "bench", "router"):
        (run / part).mkdir(parents=True)
    config = {
        "scene": "flat",
        "policy": "plain",
        "backend": "vllm",
        "model": "m",
        "bench_start_utc": str(T0),
        "bench_end_utc": str(T0 + seconds),
        "warmup_s": "0",
        "block_tokens": "100",
        "kv_capacity_blocks": "100000",
        "units": " ".join(f"http://p:{index}" for index in range(len(servers))),
    } | change
    block = "".join(f"{k}: {v}\n" for k, v in config.items() if v is not None)
    (run / "config.md").write_text(f"# flat\n\n```run\n{block}```\n")
    starts = range(1, seconds - 1)  # seconds after the bench's start
    with (
        (run / "bench/requests.jsonl").open("w") as requests,
        (run / "bench/chains.jsonl").open("w") as chains,
    ):
        chains.write(json.dumps({"hash": {"scheme": "test", "block": 100}}) + "\n")
        for index, at in enumerate(starts):
            row = {
                "request_id": f"f{index}",
                "session": f"s{index}",
                "t_start_ms": (T0 + at) * 1000,
                "ttft_ms": 500.0,
                "e2e_ms": 2500.0,
                "prompt_tokens": 1000,
                "cached_tokens": 0,
                "output_tokens": 5,
                "status": 200,
            }
            requests.write(json.dumps(row) + "\n")
            blocks = {"keep": 0, "append": [1000 * index + j for j in range(10)]}
            chains.write(
                json.dumps({"request_id": row["request_id"], "blocks": blocks}) + "\n"
            )
    for server, (stem, held) in enumerate(servers.items()):
        lines = []
        for scrape, gauges in enumerate(held):
            # The requests dealt to this server in turn that had their first
            # token by the scrape.
            served = sum(
                index % len(servers) == server and at + 0.5 <= 2 * scrape
                for index, at in enumerate(starts)
            )
            lines += [
                f"# scrape_ts_ms {(T0 + 2 * scrape) * 1000}",
                "# TYPE vllm:prefix_cache_queries_total counter",
                f"vllm:prefix_cache_queries_total {1000 * served}",
                "# TYPE vllm:prefix_cache_hits_total counter",
                "vllm:prefix_cache_hits_total 0",
                "# TYPE vllm:external_prefix_cache_hits_total counter",
                "vllm:external_prefix_cache_hits_total 0",
                "# TYPE vllm:request_queue_time_seconds histogram",
                f"vllm:request_queue_time_seconds_sum {0.2 * served}",
                f"vllm:request_queue_time_seconds_count {served}",
                "# TYPE vllm:request_prefill_time_seconds histogram",
                f"vllm:request_prefill_time_seconds_sum {0.1 * served}",
                f"vllm:request_prefill_time_seconds_count {served}",
            ]
            for state, sample in zip(("waiting", "running"), gauges):
                gauge = f"vllm:num_requests_{state}"
                if isinstance(sample, tuple):
                    lines += [
                        f"{gauge}{suffix} {part}"
                        for suffix, part in zip(
                            ("", ":slice_min", ":slice_max"), sample
                        )
                    ]
                elif sample is not None:
                    lines.append(f"{gauge} {sample}")
        (run / f"metrics/{stem}.prom").write_text("\n".join(lines) + "\n")
    return run


# What the router decided for the tiny run's requests, as its decision record
# has it. Per request: branch, then for u0 and u1 the candidate as the policy
# weighed it, the estimate (None: the policy made none), the engine's count
# (None: no usage in the response) and the milliseconds from dispatch to the
# first byte.
# `agentic`'s cost with 10 tokens a request in flight:
# inflight_prefill + (prompt - gpu) + 10 * active.
DECISIONS = {
    "w1": ("miss", {"gpu": 0}, {"gpu": 0}, 0, 0, 100),
    "r1": (
        "hit",
        {"gpu": 40},
        {"gpu": 0, "inflight_prefill": 100, "active": 1},
        40,
        40,
        100,
    ),
    "r2": (
        "relocate",
        {"gpu": 20, "active": 5},
        {"gpu": 0, "inflight_prefill": 20},
        None,
        0,
        150,
    ),
    "r3": (
        "hit",
        {"gpu": 50, "healthy": False},
        {"gpu": 40, "inflight_prefill": 70, "active": 1},
        40,
        40,
        400,
    ),
    "r4": (
        "miss",
        {"gpu": 0, "store": 30},
        {"gpu": 0, "inflight_prefill": 50, "active": 1},
        0,
        None,
        75,
    ),
    "r5": ("hit", {"gpu": 60}, {"gpu": 20}, 60, 0, 250),
}


# What a shadow policy, `prefix_hash`, would have selected for the tiny run's
# requests beside `agentic`: its branch and its unit, None where it selected
# none. The tokens a request would have reused on that unit when it was
# looked up, by the caches as the router's placements (REQUESTS) left them,
# against those it reused on its own; and the unit's load against its own
# unit's, by the candidates of DECISIONS:
#   r1  u0, its own
#   r2  u0: 20 (blocks 1, 2 of r1) against 0; 5 requests against 0, 0 tokens in flight against 20
#   r3  u0: 20 (blocks 1, 2) against 40;      0 requests against 1, 0 tokens against 70
#   r4  none
#   r5  u1: 20 (blocks 1, 2 of r2) against 0; both idle
# r3's first attempt went to u0, where the shadow agreed. The router counts
# every selection: the warm-up's before the window's first scrape, six after.
SHADOW = {
    "w1": ("ring_hit", U1),
    "r1": ("ring_hit", U0),
    "r2": ("ring_hit", U0),
    "r3": ("load_balance_walk", U0),
    "r4": ("no_tokens", None),
    "r5": ("ring_hit", U1),
}
SHADOW_FIRST = {"other_target": 1}
SHADOW_LAST = {"agreed": 2, "other_target": 4, "no_pick": 1}


def count_shadow(run: Path, first: dict = SHADOW_FIRST, last: dict = SHADOW_LAST):
    """Adds the router's count of its shadow's outcomes to its scrapes of the
    window: `first` to the first of them, `last` to the others."""
    path = run / "metrics/router.prom"

    def series(counts: dict) -> str:
        return "# TYPE mesh_route_shadow_total counter\n" + "".join(
            f'mesh_route_shadow_total{{pool="prefill",outcome="{name}"}} {count}\n'
            for name, count in counts.items()
        )

    text = path.read_text()
    assert text.count(ROUTER_START) == 1
    text = text.replace(ROUTER_START, ROUTER_START + series(first))
    path.write_text(text.replace(ROUTER_END, ROUTER_END + series(last)))


def write_decisions(
    run: Path,
    dropped: int = 0,
    stats: bool = True,
    blocks: bool = True,
    form: str = "old",
    estimated: tuple = (),
    shadow: dict | None = None,
    cut: tuple = (),
    untokenized: tuple = (),
) -> Path:
    """A decision record of the tiny run, as the doctor's README describes
    it ("router/decisions-*.ndjson"): a `meta` row, a `prefill` and a `decode` decision and an
    `end` row per request, a `stats` row. r3's first attempt went to u0 and
    failed. In the `old` form every decision row of a request carries its
    `hash` and `blocks`, in the `new` one only the first. The requests of
    `estimated` have `prompt_tokens_est` in place of `prompt_tokens`. The
    prefill rows of the requests of `shadow` (as SHADOW) carry a shadow
    policy's pick. For the requests of `cut` the policy weighed 40 prefill
    candidates and the row lists the two it must (`candidates_total`, under
    a capture of at most 2 a row). The requests of `untokenized` are recorded
    without their chain, as when the router had no tokens of them in time."""
    rows = [
        {
            "row": "meta",
            "ts_ms": T0 * 1000,
            "router": {"version": "0.0.0"},
            "capture": {"sample": 1.0, "max_seconds": 3600, "max_bytes": 4294967296}
            | ({"max_candidates": 2} if cut else {}),
            "policies": {
                "prefill": {
                    "name": "agentic",
                    "params": {"request_token_equivalent": 10},
                },
                "decode": {"name": "least_load", "params": {}},
            },
            "hash": {"scheme": "router", "block": 10},
        }
    ]
    latest: dict = {}
    for request, at, session, parent, chain, unit in REQUESTS:
        branch, on_u0, on_u1, estimate, engine, took = DECISIONS[request]
        prompt = 10 * len(chain)
        candidates = []
        for name, seen in ((U0, on_u0), (U1, on_u1)):
            base = {
                "unit": name,
                "healthy": True,
                "active": 0,
                "inflight_prefill": 0,
            } | seen
            cost = base["inflight_prefill"] + prompt - base["gpu"] + 10 * base["active"]
            candidates.append(base | {"cost": float(cost)})
        before = latest.get(session)
        keep = common(before[1], chain) if before else 0
        hashes = {"keep": keep, "append": [2**63 + block for block in chain[keep:]]}
        if keep:
            hashes["after"] = before[0]
        if request not in untokenized:
            latest[session] = (request, chain)
        leg = {
            "row": "decision",
            "ts_ms": (T0 + at) * 1000 + 10,
            "request_id": request,
            "attempt": 0,
            "session": f"h:{abs(hash(session)) % 16**16:016x}",
            "model": "m",
            "pool": "prefill",
            "policy": "agentic",
            "branch": branch,
            "prompt_tokens": prompt,
            "candidates": candidates,
            "chosen": unit,
            "dispatched": unit,
        }
        if estimate is not None:
            leg["est_cached_tokens"] = estimate
        if request in cut:
            leg["candidates_total"] = 40
        if request in (shadow or ()):
            picked_by, picked = shadow[request]
            leg["shadow"] = {"policy": "prefix_hash", "branch": picked_by}
            if picked is not None:
                leg["shadow"] |= {"chosen": picked, "cost_shadow": 1.5}
        if blocks and request not in untokenized:
            leg |= {"hash": {"scheme": "router", "block": 10}, "blocks": hashes}
        end = {
            "row": "end",
            "ts_ms": (T0 + at) * 1000 + 2500,
            "request_id": request,
            "attempt": 0,
            "status": 200,
            "engine_prompt_tokens": prompt,
            "t_dispatch_ms": 10.0,
            "t_first_byte_ms": 10.0 + took,
        }
        if engine is not None:
            end["engine_cached_tokens"] = engine
        mine = []
        if request == "r3":
            failed = leg | {"chosen": U0, "dispatched": U0, "branch": "relocate"}
            mine += [
                failed,
                {
                    "row": "end",
                    "ts_ms": leg["ts_ms"] + 5,
                    "request_id": request,
                    "attempt": 0,
                    "status": 503,
                },
            ]
            leg, end = leg | {"attempt": 1}, end | {"attempt": 1}
        decode = {
            k: leg[k]
            for k in (
                "row",
                "ts_ms",
                "request_id",
                "attempt",
                "session",
                "model",
                "prompt_tokens",
            )
        }
        decode |= {"pool": "decode", "policy": "least_load", "branch": "least_load"}
        decode |= {
            "candidates": [
                {
                    "unit": "http://d:1@0",
                    "healthy": True,
                    "active": 1,
                    "inflight_prefill": 0,
                }
            ]
        }
        decode |= {"chosen": "http://d:1@0", "dispatched": "http://d:1@0"}
        if "blocks" in leg:
            decode |= {"hash": leg["hash"], "blocks": hashes}
        mine += [leg, decode, end]
        decisions = [row for row in mine if row["row"] == "decision"]
        for row in decisions[1:] if form == "new" else ():
            row.pop("hash", None)
            row.pop("blocks", None)
        for row in decisions if request in (*estimated, *untokenized) else ():
            row["prompt_tokens_est"] = row.pop("prompt_tokens")
        rows += mine
    if stats:
        written = len(rows) - 1
        rows.append(
            {
                "row": "stats",
                "ts_ms": (T0 + 120) * 1000,
                "written": written,
                "dropped": dropped,
                "stopped": "shutdown",
            }
        )
    path = run / "router/decisions-20261130T005320000Z-0000.ndjson"
    path.write_text("".join(json.dumps({"v": 1} | row) + "\n" for row in rows))
    return path
