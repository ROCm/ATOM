# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Build a run directory `doctor analyze` reads from what a run left behind.

`import` links a delivered directory (metrics/, bench/, router/, a free-text
config.md) into a new one and writes the `run` block of its config.md from
what the scrapes and the client output say; what they do not say it asks for.
`chains` adds the requests' block chains from the AgentX trace dataset.
`scrapes` turns aiperf's server metrics export into scrape files.
Nothing is written into the source.
"""

from __future__ import annotations

import bisect
import datetime as dt
import functools
import glob
import gzip
import json
import re
import shutil
import subprocess
from array import array
from pathlib import Path

from . import rundir, scorecard
from .metrics import SLICE_MAX, SLICE_MIN

POLICIES = ("round_robin", "cache_aware", "power_of_two", "prefix_hash", "dp_sticky")


def lines_of(path: Path):
    """Text lines of a plain, gzip or zstd file. A file that cannot be opened
    or read to its end is named: what it holds up to there is not the file."""
    if path.suffix == ".zst":
        if not shutil.which("zstd"):
            raise rundir.RunError(f"{path}: reading it needs the zstd command")
        if not path.is_file():
            raise rundir.RunError(f"{path} is missing")
        with subprocess.Popen(
            ["zstd", "-dc", str(path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        ) as pipe:
            yield from pipe.stdout
        if pipe.returncode:
            raise rundir.RunError(
                f"{path}: cannot be read to its end (zstd -dc ended with status "
                f"{pipe.returncode})"
            )
    else:
        for _, line in rundir.numbered_lines(path):
            yield line


def json_lines(path: Path):
    """The values of a file of JSON lines; a line that is not JSON names the
    file and the line."""
    for number, line in enumerate(lines_of(path), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except ValueError as problem:
            raise rundir.RunError(f"{path}:{number}: not JSON ({problem})") from problem
        yield value


def json_of(path: Path):
    """The JSON value a file holds; a file that is not JSON is named."""
    text = "".join(lines_of(path))
    try:
        return json.loads(text)
    except ValueError as problem:
        raise rundir.RunError(f"{path}: not JSON ({problem})") from problem


def aiperf_requests(path: Path):
    """Rows of bench/requests.jsonl from aiperf's (AgentX's) profile_export.jsonl.

    `aiperf` keeps where the request sits in the trace dataset, for `chains`.
    """

    def metric(metrics, *names):
        found = (
            metrics[n] for n in names if isinstance(metrics, dict) and n in metrics
        )
        return next(found, {}).get("value")

    for record in json_lines(path):
        meta, metrics = record["metadata"], record.get("metrics") or {}
        row = {
            "request_id": meta.get("x_request_id"),
            "session": meta.get("x_correlation_id"),
            "turn": meta.get("turn_index"),
            "parent_session": meta.get("parent_correlation_id"),
            "t_start_ms": meta["request_start_ns"] // 1_000_000,
            "ttft_ms": metric(metrics, "time_to_first_token"),
            "e2e_ms": metric(metrics, "request_latency"),
            "prompt_tokens": metric(
                metrics, "usage_prompt_tokens", "input_sequence_length"
            ),
            "cached_tokens": metric(metrics, "usage_prompt_cache_read_tokens"),
            "output_tokens": metric(
                metrics, "usage_completion_tokens", "output_sequence_length"
            ),
            "status": 0 if record.get("error") else 200,
            "aiperf": {
                "phase": meta.get("benchmark_phase"),
                "trace": meta.get("source_trace_id"),
                "outer": meta.get("source_outer_idx"),
                "inner": meta.get("source_inner_idx"),
                "root": meta.get("root_correlation_id") or meta.get("x_correlation_id"),
            },
        }
        row["aiperf"] = {
            key: value for key, value in row["aiperf"].items() if value is not None
        }
        yield {key: value for key, value in row.items() if value is not None}


def vllm_bench_requests(path: Path, bench_end: float):
    """Rows from `vllm bench serve --save-result --save-detailed`.

    Its start times are on a clock without an origin, so the end of the last
    response is put at `bench_end` (unix seconds). It has no ids or sessions.
    """
    result = json_of(path)
    starts, took = result["start_times"], result["latencies"]
    last = max(start + latency for start, latency in zip(starts, took))
    for index, start in enumerate(starts):
        row = {
            "t_start_ms": int((bench_end - (last - start)) * 1000),
            "prompt_tokens": result["input_lens"][index],
            "output_tokens": result["output_lens"][index],
            "status": 0 if result["errors"][index] else 200,
        }
        if not result["errors"][index]:
            row["ttft_ms"] = 1000.0 * result["ttfts"][index]
            row["e2e_ms"] = 1000.0 * took[index]
        yield row


def find_requests(source: Path) -> Path | None:
    for pattern in ("profile_export.jsonl*", "requests.jsonl*", "*.json"):
        found = sorted(
            p for p in (source / "bench").rglob(pattern) if "aiperf_" not in p.name
        )
        if found:
            return found[0]
    return None


def iso(seconds: float) -> str:
    stamp = dt.datetime.fromtimestamp(seconds, dt.timezone.utc)
    return stamp.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def inferred(out: Path, name: str, rows: list) -> dict:
    """What the scrapes, the client output and the directory name say about the run."""
    keys: dict = {}
    scene = re.fullmatch(r"run_(.+?)_(" + "|".join(POLICIES) + r"|[^_]+)", name)
    if scene:
        keys["scene"], keys["policy"] = scene[1], scene[2]
    done = [r for r in rows if "e2e_ms" in r]
    if done:
        keys["bench_start_utc"] = iso(min(r["t_start_ms"] for r in rows) / 1000.0)
        keys["bench_end_utc"] = iso(
            max(r["t_start_ms"] + r["e2e_ms"] for r in done) / 1000.0
        )
    measured = [
        r["t_start_ms"] for r in rows if r.get("aiperf", {}).get("phase") == "profiling"
    ]
    if measured and len(measured) < len(rows):
        keys["warmup_s"] = (
            f"{(min(measured) - min(r['t_start_ms'] for r in rows)) / 1000.0:.3f}"
        )
    elif measured:
        keys["warmup_s"] = "0"
    sized = (
        "atom:scheduler_kv_cache_blocks",
        "vllm:cache_config_info",
        "vllm:simple_kv_offload_info",
    )
    targets = rundir.read_metrics(out, {}, 0.0, float("inf"), sized)
    routers = [t for t in targets if t.role == "router"]
    engines = [t for t in targets if t.role != "router"]
    rows_of = scorecard.series
    pools = {p.get("pool") for _, p, _ in rows_of(routers, "mesh_route_branch_total")}
    pool = "prefill" if "prefill" in pools else "regular"
    policies = {
        p["policy"]: v
        for _, p, v in rows_of(routers, "mesh_route_branch_total", pool=pool)
    }
    if policies:
        keys["policy"] = max(policies, key=policies.get)
    models = {
        p.get("model") for _, p, _ in rows_of(routers, "mesh_router_requests_total")
    } - {None}
    if len(models) == 1:
        keys["model"] = models.pop()
    units = sorted(
        p["worker"] + ("" if p.get("dp_rank", "none") == "none" else "@" + p["dp_rank"])
        for _, p, _ in rows_of(routers, "mesh_selected_dp_rank_total", pool=pool)
    )
    if units:
        keys["units"] = " ".join(units)
    prefixes = {
        metric.split(":")[0]
        for t in engines
        for metric, _ in t.increase
        if ":" in metric
    }
    if len(prefixes) == 1:
        keys["backend"] = prefixes.pop()
    roles = {}
    for target in engines:
        if pool == "regular":
            roles[target.name] = "regular"
        elif target.role or target.name[0] in "pd":
            roles[target.name] = (
                target.role or {"p": "prefill", "d": "decode"}[target.name[0]]
            )
    if roles:
        keys["targets"] = " ".join(
            f"{name}={role}" for name, role in sorted(roles.items())
        )
    sizes, block = set(), set()
    for target in (t for t in engines if roles.get(t.name) == pool):
        for (metric, text), value in target.gauges[-1].items() if target.gauges else ():
            parsed = rundir.labels(text)
            if (
                metric == "atom:scheduler_kv_cache_blocks"
                and parsed.get("state") == "total"
            ):
                sizes.add(int(value))
            elif (
                metric == "vllm:cache_config_info"
                and parsed.get("block_size", "").isdigit()
            ):
                block.add(int(parsed["block_size"]))
                # The block pool. `kv_cache_size_tokens` is smaller for a model
                # with several KV groups, as it counts the blocks of all of them
                # for a running request. On DeepSeek-V4.1-Flash the engines'
                # device-tier reuse fits the pool and not that figure.
                if parsed.get("num_gpu_blocks", "").isdigit():
                    sizes.add(int(parsed["num_gpu_blocks"]))
            elif metric == "vllm:simple_kv_offload_info" and parsed.get(
                "capacity_blocks"
            ):
                keys["lower_tier_blocks"] = parsed["capacity_blocks"]
    if sizes:
        # Units need not be equal; the smallest is the one that binds first.
        keys["kv_capacity_blocks"] = str(min(sizes))
    if len(block) == 1:
        keys["block_tokens"] = str(block.pop())
    return keys


def import_run(
    source: Path,
    out: Path,
    requests: Path | None,
    given: dict,
) -> list[str]:
    """Build `out` from `source`; returns the required keys nothing settles."""
    for name in ("metrics", "bench", "router"):
        (out / name).mkdir(parents=True, exist_ok=True)
    for kind in ("metrics", "router"):
        for path in (
            sorted((source / kind).glob("*")) if (source / kind).is_dir() else ()
        ):
            link = out / kind / path.name
            if path.is_file() and not link.exists():
                link.symlink_to(path.resolve())
    requests = requests or find_requests(source)
    if requests is None:
        raise rundir.RunError(
            f"no per-request client output under {source / 'bench'}; pass --requests"
        )
    if requests.name.startswith("requests.jsonl"):
        rows = list(json_lines(requests))
    elif requests.suffix == ".json":
        if "bench_end_utc" not in given:
            raise rundir.RunError(
                f"{requests} has no wall-clock times: pass --set bench_end_utc=<when the bench ended>"
            )
        rows = list(
            vllm_bench_requests(requests, rundir.timestamp(given["bench_end_utc"]))
        )
    else:
        rows = list(aiperf_requests(requests))
    rows.sort(key=lambda row: row["t_start_ms"])
    with gzip.open(out / "bench" / "requests.jsonl.gz", "wt") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    keys = inferred(out, source.resolve().name, rows) | given
    missing = [key for key in rundir.REQUIRED if not keys.get(key)]
    delivered = source / "config.md"
    text = (
        delivered.read_text() if delivered.is_file() else f"# {source.resolve().name}\n"
    )
    text = re.sub(
        r"^```run[ \t]*\n.*?^```\n?", "", text, flags=re.MULTILINE | re.DOTALL
    ).rstrip("\n")
    block = "".join(f"{key}: {value}\n" for key, value in keys.items())
    (out / "config.md").write_text(f"{text}\n\n```run\n{block}```\n")
    return missing


def common_prefix(a: list, b: list) -> int:
    """Length of the common prefix, by halving: slices compare fast."""
    low, high = 0, min(len(a), len(b))
    while low < high:
        middle = (low + high + 1) // 2
        if a[low:middle] == b[low:middle]:
            low = middle
        else:
            high = middle - 1
    return low


def agentx_traces(rows: list, dataset: Path) -> dict:
    """The traces the requests replay, from the dataset's Arrow files."""
    try:
        import pyarrow  # only this function needs it
    except ImportError as problem:
        raise rundir.RunError(
            "reading the dataset needs pyarrow, which is not installed"
        ) from problem

    wanted = {row["aiperf"]["trace"] for row in rows if "aiperf" in row}
    traces = {}
    for path in sorted(glob.glob(str(dataset / "*.arrow"))):
        with open(path, "rb") as handle:
            table = pyarrow.ipc.open_stream(handle).read_all()
        for index, trace in enumerate(table.column("id").to_pylist()):
            if trace in wanted:
                entries = table.slice(index, 1).to_pylist()[0]["requests"]
                traces[trace] = [
                    json.loads(e) if isinstance(e, str) else e for e in entries
                ]
    return traces


def agentx_chains(rows: list, traces: dict):
    """Rows of bench/chains.jsonl for requests replayed from the AgentX traces.

    The dataset names each 64-token block of a request by a hash id. Two
    requests reuse each other's KV as far as their token streams agree, which
    is not as far as their hash ids agree: a session's first request is one
    user message, each later turn appends an assistant and a user message, so
    another session shares a request's blocks only inside that first message.
    A block here is therefore a node of a tree: the path of hash ids from the
    trace's root, with the session added to every step past its first message.
    Nodes are numbered as they appear; a request's chain is its path.
    """
    children: dict = {}  # (parent node, hash id[, session]) -> node
    made_at: list = []  # first node of each request's new nodes, ascending
    made_by: list = []  # the request that made them
    first_message: dict = {}  # session -> hash ids of its first message
    previous: dict = {}  # session -> (hash ids, nodes) of its latest request
    yield {"hash": {"scheme": "agentx-trace"}}
    for row in rows:
        ref = row.get("aiperf") or {}
        entry = None
        if ref.get("trace") in traces and ref.get("outer") is not None:
            entry = traces[ref["trace"]][ref["outer"]]
            if ref.get("inner") is not None:
                entry = entry["requests"][ref["inner"]]
        if not entry or not entry.get("hash_ids") or "request_id" not in row:
            continue
        ids, session = entry["hash_ids"], row["session"]
        if session not in first_message:
            first_message[session] = ids
            if row.get("turn"):
                # The session's first record is a later turn: its first message
                # is the earliest request of the same list starting alike.
                top = traces[ref["trace"]]
                earlier = (
                    top[ref["outer"]]["requests"][: ref["inner"]]
                    if ref.get("inner") is not None
                    else [e for e in top[: ref["outer"]] if "requests" not in e]
                )
                starts = (
                    e["hash_ids"]
                    for e in earlier
                    if e.get("hash_ids", [None])[0] == ids[0]
                )
                first_message[session] = next(starts, ids)
        shared = common_prefix(first_message[session], ids)
        before, nodes = previous.get(session, ([], array("Q")))
        kept = common_prefix(before, ids)
        nodes = nodes[:kept]
        node = nodes[-1] if nodes else ("root", ref["root"])
        fresh = None
        for position in range(kept, len(ids)):
            step = (
                (node, ids[position])
                if position < shared
                else (node, ids[position], session)
            )
            node = children.get(step) if fresh is None else None
            if node is None:
                node = len(children) + 1
                children[step] = node
                fresh = position if fresh is None else fresh
            nodes.append(node)
        previous[session] = (ids, nodes)
        blocks: dict = {"keep": len(ids) if fresh is None else fresh}
        if blocks["keep"]:
            # The request that made the last kept node has the same path up to it.
            maker = bisect.bisect_right(made_at, nodes[blocks["keep"] - 1]) - 1
            blocks["after"] = made_by[maker]
        if fresh is not None:
            blocks["range"] = [nodes[fresh], len(ids) - fresh]
            made_at.append(nodes[fresh])
            made_by.append(row["request_id"])
        yield {"request_id": row["request_id"], "blocks": blocks}


def aiperf_scrapes(
    export: Path, out: Path, names: dict, step: float = 2.0
) -> list[str]:
    """Scrape files from aiperf's server_metrics_export.json, one per endpoint.

    The export has, per series, what each second added (counters, histograms)
    or averaged (gauges); a scrape every `step` seconds gets the running
    totals, from zero at the export's first second, so only increases mean
    anything. A gauge of a scrape is the mean of the last slice that ended
    by then, not an instant: the engines' waiting and running requests come
    with that slice's lowest and highest sample, as series `<name>:slice_min`
    and `<name>:slice_max`, for the numbers that ask whether a unit was empty
    at some instant. Only the series `doctor analyze` reads are kept. `names`
    maps an endpoint URL to its file name; others are named after host and
    port.
    """
    data = json_of(export)
    if not isinstance(data, dict):
        raise rundir.RunError(f"{export}: not a server metrics export: no JSON object")
    ranged = {
        engine[key][0]
        for engine in scorecard.ENGINES.values()
        for key in ("waiting", "running")
    }
    wanted = {
        "mesh_",
        "atom:scheduler_kv_cache_blocks",
        "vllm:cache_config_info",
        "vllm:simple_kv_offload_info",
    }
    for engine in scorecard.ENGINES.values():
        wanted |= {
            v if isinstance(v, str) else v[0]
            for k, v in engine.items()
            if v and k not in ("unit", "stage")
        }
    wanted = tuple(wanted)
    endpoints: dict = {}
    for phase in ("warmup_metrics", "metrics"):
        for metric, body in (data.get(phase) or {}).items():
            name = metric + "_total" if body["type"] == "counter" else metric
            for one in body["series"] if name.startswith(wanted) else ():
                key = (
                    name,
                    body["type"],
                    tuple(sorted((one.get("labels") or {}).items())),
                )
                endpoints.setdefault(one["endpoint_url"], {}).setdefault(
                    key, []
                ).extend(one.get("timeslices") or [])
    written = []
    out.mkdir(parents=True, exist_ok=True)
    for endpoint, families in sorted(endpoints.items()):
        stem = names.get(endpoint) or re.sub(
            r"[^A-Za-z0-9]+", "_", endpoint.split("//")[-1].split("/")[0]
        )
        slices = [s for part in families.values() for s in part]
        at = min(s["start_ns"] for s in slices) / 1e9 + step
        end = max(s["end_ns"] for s in slices) / 1e9
        state = {
            key: {"next": 0, "total": 0.0, "sum": 0.0, "buckets": {}, "gauge": None}
            for key in families
        }
        with gzip.open(out / f"{stem}.prom.gz", "wt") as handle:
            while at < end + step:
                lines = [f"# scrape_ts_ms {int(at * 1000)}"]
                lines += sorted({f"# TYPE {name} {kind}" for name, kind, _ in families})
                for key in sorted(families):
                    name, kind, labels = key
                    part, cell = families[key], state[key]
                    cell["gauge"] = cell["span"] = None
                    while (
                        cell["next"] < len(part)
                        and part[cell["next"]]["end_ns"] / 1e9 <= at
                    ):
                        piece = part[cell["next"]]
                        cell["next"] += 1
                        cell["total"] += piece.get("total", piece.get("count", 0.0))
                        cell["sum"] += piece.get("sum", 0.0)
                        cell["gauge"] = piece.get("avg")
                        cell["span"] = (piece.get("min"), piece.get("max"))
                        for bound, count in (piece.get("buckets") or {}).items():
                            cell["buckets"][bound] = (
                                cell["buckets"].get(bound, 0) + count
                            )
                    text = functools.partial(exposition_labels, labels)
                    if kind == "gauge":
                        if cell["gauge"] is not None:
                            lines.append(f"{name}{text()} {cell['gauge']}")
                            if name in ranged and None not in cell["span"]:
                                low, high = cell["span"]
                                lines += [
                                    f"{name}{SLICE_MIN}{text()} {low}",
                                    f"{name}{SLICE_MAX}{text()} {high}",
                                ]
                    elif kind == "counter":
                        lines.append(f"{name}{text()} {cell['total']}")
                    else:
                        for bound, count in cell["buckets"].items():
                            lines.append(f"{name}_bucket{text(le=bound)} {count}")
                        lines += [
                            f"{name}_sum{text()} {cell['sum']}",
                            f"{name}_count{text()} {cell['total']}",
                        ]
                handle.write("\n".join(lines) + "\n")
                at += step
        written.append(stem)
    return written


def exposition_labels(labels: tuple, **more) -> str:
    pairs = [*labels, *more.items()]
    escaped = (
        f'{k}="{str(v).replace(chr(92), chr(92) * 2).replace(chr(34), chr(92) + chr(34))}"'
        for k, v in pairs
    )
    return "{" + ",".join(escaped) + "}" if pairs else ""
