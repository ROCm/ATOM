# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Readers of a run directory: config.md, metrics/, bench/ and router/."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import sys
import zlib
from array import array
from collections import Counter, OrderedDict
from pathlib import Path

# The report scripts this package sits beside own the exposition parser.
OBSERVABILITY = str(Path(__file__).resolve().parent.parent)
if OBSERVABILITY not in sys.path:
    sys.path.insert(0, OBSERVABILITY)

from export_report import timestamp
from router_metrics_delta import delta, parse

REQUIRED = (
    "scene",
    "policy",
    "backend",
    "model",
    "bench_start_utc",
    "bench_end_utc",
    "warmup_s",
)
ROLES = ("router", "prefill", "decode", "regular")
SCRAPE = re.compile(r"# (scrape_ts_ms|scraped_at) (\S+)[^\n]*\n?")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
LABEL = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="((?:[^"\\]|\\.)*)"')
ROUTE_FIELD = re.compile(r'(\w+)=(?:"((?:[^"\\]|\\.)*)"|(\S+))')
ROUTE_TIME = re.compile(r"(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}:\d{2}(?:\.\d+)?)Z?")


# What opening or reading a file raises when it cannot be opened, when a
# compressed file ends early, is not gzip, or is damaged.
UNREADABLE = (EOFError, OSError, zlib.error)


class RunError(Exception):
    """The run directory lacks something a reader cannot do without."""


def open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open(encoding="utf-8", errors="replace")


def unreadable(path: Path, problem: Exception, where: str = "") -> RunError:
    """The error of a file that cannot be read: it names the file, and says
    `cut` of a compressed file that ends early."""
    what = "cut" if isinstance(problem, EOFError) else "cannot be read"
    return RunError(f"{path}: {what}{where} ({problem})")


def read_text(path: Path) -> str:
    """The text of a file, plain or `.gz`; one that cannot be read is named."""
    try:
        with open_text(path) as handle:
            return handle.read()
    except UNREADABLE as problem:
        raise unreadable(path, problem) from problem


def numbered_lines(path: Path):
    """(line number, line) of a text file, plain or `.gz`; one that cannot be
    read is named, with the last line that was read."""
    number = 0
    try:
        with open_text(path) as handle:
            for number, line in enumerate(handle, 1):
                yield number, line
    except UNREADABLE as problem:
        raise unreadable(path, problem, f" after line {number}") from problem


def either(directory: Path, name: str) -> Path | None:
    """`name` or `name.gz` in the directory."""
    for candidate in (directory / name, directory / (name + ".gz")):
        if candidate.is_file():
            return candidate
    return None


def json_rows(path: Path):
    """(line number, object) of a file of JSON lines; a line that is not a
    JSON object, and a file that cannot be read, name file and line."""
    for number, line in numbered_lines(path):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as problem:
            raise RunError(f"{path}:{number}: not JSON ({problem})") from problem
        if not isinstance(row, dict):
            raise RunError(f"{path}:{number}: not a JSON object")
        yield number, row


def read_block(path: Path) -> str:
    if not path.is_file():
        raise RunError(f"{path} is missing")
    block = re.search(
        r"^```run[ \t]*\n(.*?)^```", read_text(path), re.MULTILINE | re.DOTALL
    )
    if block is None:
        raise RunError(f"{path} has no ```run block")
    return block[1]


def read_config(run: Path) -> dict:
    """The `run` block of config.md, with the times as unix seconds."""
    path = run / "config.md"
    config = {}
    for line in read_block(path).splitlines():
        key, colon, value = line.partition(":")
        if colon and key.strip():
            config[key.strip()] = value.strip()
    missing = [key for key in REQUIRED if not config.get(key)]
    if missing:
        raise RunError(f"{path}: the run block lacks {', '.join(missing)}")
    try:
        config["start"] = timestamp(config["bench_start_utc"])
        config["end"] = timestamp(config["bench_end_utc"])
        config["warmup_s"] = float(config["warmup_s"])
    except (ValueError, TypeError, argparse.ArgumentTypeError) as exc:
        raise RunError(f"{path}: {exc}") from exc
    for key, seconds in (
        ("bench_start_utc", config["start"]),
        ("bench_end_utc", config["end"]),
        ("warmup_s", config["warmup_s"]),
    ):
        if not math.isfinite(seconds):
            raise RunError(f"{path}: {key} is {seconds}, not a number of seconds")
    if not config["start"] + config["warmup_s"] < config["end"]:
        raise RunError(f"{path}: bench start plus warm-up is not before bench end")
    return config


def labels(text: str) -> dict:
    return dict(LABEL.findall(text))


class Target:
    """One scrape target's samples inside a window.

    `increase`: the growth of every counter and histogram series between the
    first and the last scrape of the window, by (name, label text). `gauges`:
    per scrape, the wanted gauge series. `skipped`: empty or cut scrapes.
    """

    def __init__(self, name: str):
        self.name, self.role = name, None
        self.times: list[float] = []
        self.gauges: list[dict] = []
        self.increase: dict = {}
        self.reset = False
        self.skipped = 0
        self.first = self.last = None

    def add(self, at: float, text: str, wanted: tuple) -> None:
        self.times.append(at)
        kept = "".join(
            line for line in text.splitlines(True) if line.startswith(wanted)
        )
        self.gauges.append(parse(kept)[2])
        self.first = self.first or text
        self.last = text

    def close(self, declared: dict) -> None:
        if self.last and re.search(r"^mesh_", self.last, re.MULTILINE):
            self.role = "router"
        else:
            named = next((role for role in ROLES if self.name.startswith(role)), None)
            self.role = declared.get(self.name, named)
        if len(self.times) > 1:
            text, self.reset = delta(self.first, self.last)
            self.increase = parse(text)[2]
        self.first = self.last = None


def scrape_time(path: Path, kind: str, stamp: str) -> float:
    """The unix seconds of the line `# <kind> <stamp>` that heads a scrape."""
    try:
        at = int(stamp) / 1000.0 if kind == "scrape_ts_ms" else timestamp(stamp)
    except (ValueError, argparse.ArgumentTypeError) as problem:
        raise RunError(
            f"{path}: '# {kind} {stamp}' is no time ({problem})"
        ) from problem
    if not math.isfinite(at):
        raise RunError(f"{path}: '# {kind} {stamp}' is no time")
    return at


def read_metrics(
    run: Path, config: dict, start: float, end: float, wanted: tuple
) -> list:
    """The targets of metrics/, one per file `<name>.prom[.gz]`.

    A file is the scrapes of one endpoint, each after a line
    `# scrape_ts_ms <unix ms>` (or `# scraped_at <ISO 8601>`). An empty scrape
    and one cut short, which does not end with a newline, are skipped. The
    router's file is the one with `mesh_` series; an engine's role comes from
    `targets` in config.md (`<name>=<role>` pairs) or from a name that starts
    with the role. A file that cannot be read, a scrape whose stamp is no
    time, and a sample that is read and whose value is no number, name the
    file.
    """
    declared = dict(
        pair.partition("=")[::2] for pair in config.get("targets", "").split()
    )
    targets = []
    for path in sorted((run / "metrics").glob("*.prom*")):
        if path.suffix not in (".prom", ".gz"):
            continue
        target = Target(path.name.split(".prom")[0])
        parts = SCRAPE.split(read_text(path))
        if len(parts) < 4:
            raise RunError(
                f"{path}: no '# scrape_ts_ms <unix ms>' line before its scrapes"
            )
        try:
            for kind, stamp, text in zip(parts[1::3], parts[2::3], parts[3::3]):
                at = scrape_time(path, kind, stamp)
                if not start <= at <= end:
                    continue
                if not text.strip() or not text.endswith("\n"):
                    target.skipped += 1
                else:
                    target.add(at, text, wanted)
            target.close(declared)
        except ValueError as problem:
            # Of the exposition parser: a sample whose value is no number.
            raise RunError(f"{path}: not Prometheus text ({problem})") from problem
        targets.append(target)
    return targets


def read_requests(run: Path) -> list[dict]:
    """bench/requests.jsonl, ordered by start time. A request without its
    start, and one whose start or time to first token is NaN or infinite,
    which the JSON reader takes, name the file and the line: such a time
    compares with no window's edge, and its request would be in no window
    without a word."""
    path = either(run / "bench", "requests.jsonl")
    if path is None:
        raise RunError(f"{run / 'bench' / 'requests.jsonl'} is missing")
    rows = []
    for number, row in json_rows(path):
        if not isinstance(row.get("t_start_ms"), (int, float)):
            raise RunError(f"{path}:{number}: no t_start_ms")
        for key in ("t_start_ms", "ttft_ms"):
            value = row.get(key)
            if isinstance(value, float) and not math.isfinite(value):
                raise RunError(
                    f"{path}:{number}: {key} is {value}, not a number of milliseconds"
                )
        rows.append(row)
    rows.sort(key=lambda row: row["t_start_ms"])
    return rows


class Chains:
    """Block chains by request, kept as `{after, keep, append}` and built on demand."""

    def __init__(self, cached: int = 4096):
        self.rows: dict = {}
        self.scheme = self.block = None
        self.origin = "bench/chains.jsonl"
        self.cache: OrderedDict = OrderedDict()
        self.cached = cached
        self.kinds: dict = {}  # request -> the (scheme, block) of its hashes
        self.tokens: dict = {}  # request -> the prompt tokens its chain was hashed from
        self.foreign: set = set()  # requests hashed another way than most

    def add(self, request_id: str, blocks: dict, hash_: dict | None = None) -> None:
        if hash_:
            self.scheme, self.block = hash_.get("scheme"), hash_.get("block")
        self.kinds[request_id] = (self.scheme, self.block)
        first, count = blocks.get("range", (0, 0))
        self.rows[request_id] = (
            blocks.get("after"),
            int(blocks.get("keep", 0)),
            blocks["append"] if "append" in blocks else range(first, first + count),
        )

    def settle(self) -> None:
        """Hashes compare only within one scheme and block size (a router with
        KV events hashes by 16 tokens until a rank reports its block size).
        The scheme and size of most requests become the chains'; a request
        hashed another way can neither reuse nor be reused, and is set aside."""
        kinds = Counter(self.kinds.values())
        if kinds:
            self.scheme, self.block = kinds.most_common(1)[0][0]
        self.foreign = {
            request
            for request, kind in self.kinds.items()
            if kind != (self.scheme, self.block)
        }

    def __contains__(self, request_id) -> bool:
        return request_id in self.rows and request_id not in self.foreign

    def chain(self, request_id: str) -> array:
        path, current, base = [], request_id, None
        while base is None:
            base = self.cache.get(current)
            if base is not None:
                self.cache.move_to_end(current)
                break
            after, keep, append = self.rows[current]
            path.append((current, keep, append))
            if len(path) > len(self.rows):
                raise RunError(f"chain of {request_id} continues itself")
            if after is None:
                base = array("Q")
            elif after not in self.rows:
                raise RunError(
                    f"chain of {current} continues {after}, which is unknown"
                )
            current = after
        for current, keep, append in reversed(path):
            if keep > len(base):
                raise RunError(f"chain of {current} keeps {keep} of {len(base)} blocks")
            base = base[:keep] + array("Q", append)
            self.cache[current] = base
            if len(self.cache) > self.cached:
                self.cache.popitem(last=False)
        return base


def read_chains(run: Path) -> Chains | None:
    """bench/chains.jsonl: per request `{request_id, blocks}`, as in a decision
    record; a row with `hash` gives the scheme and block size of what follows."""
    path = either(run / "bench", "chains.jsonl")
    if path is None:
        return None
    chains = Chains()
    for _, row in json_rows(path):
        if "request_id" in row:
            chains.add(row["request_id"], row.get("blocks", {}), row.get("hash"))
        elif "hash" in row:
            chains.scheme = row["hash"].get("scheme")
            chains.block = row["hash"].get("block")
    chains.settle()
    return chains


def read_route_log(run: Path) -> list[dict] | None:
    """The `Selected worker` lines of router/route.log, in file order.

    A line carries the request id when the router logged it inside the request
    span, and the time of the log line: the container runtime's prefix when
    there is one, else the router's own, which has whole seconds.
    """
    path = either(run / "router", "route.log")
    if path is None:
        return None
    rows = []
    for number, raw in numbered_lines(path):
        if "Selected worker" not in raw:
            continue
        line = ANSI.sub("", raw)
        head, _, tail = line.partition("Selected worker")
        fields = {k: quoted or bare for k, quoted, bare in ROUTE_FIELD.findall(tail)}
        if "pool" not in fields or "worker" not in fields:
            continue
        when = ROUTE_TIME.search(head)
        try:
            ts = timestamp(f"{when[1]}T{when[2]}Z") if when else None
        except ValueError as problem:
            raise RunError(f"{path}:{number}: {when[0]} is no time") from problem
        request = re.search(r'request_id="([^"]*)"', head)
        rank = fields.get("dp_rank")
        rows.append(
            {
                "ts": ts,
                "request_id": request[1] if request else None,
                "pool": fields["pool"],
                "policy": fields.get("policy"),
                "branch": fields.get("branch"),
                "unit": fields["worker"] + (f"@{rank}" if rank is not None else ""),
            }
        )
    return rows
