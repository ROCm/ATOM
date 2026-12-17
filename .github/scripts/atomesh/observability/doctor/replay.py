# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The levels of the hit-rate ladder: a run's requests replayed through the
cache model under reference placements and under the router's own."""

from __future__ import annotations

import heapq
import itertools
import multiprocessing
import re
from collections import Counter

from .cache_model import CacheModel

POOL = "pool"
AT_START = "_at_start"


class LeftOut(Exception):
    """A level cannot be computed; the message says what the run lacks."""


def blocks_value(text: str, what: str):
    """`unbounded` or a block count."""
    if text == "unbounded":
        return None
    if not text.isdigit():
        raise LeftOut(f"config.md: {what} is '{text}', not a block count")
    return int(text)


def geometry(config: dict, tokens_per_block: float) -> dict:
    """The pool's units, groups and lower tiers from config.md, with the
    capacities converted from the engines' blocks to the chains' blocks."""
    for key in ("units", "kv_capacity_blocks", "block_tokens"):
        if not config.get(key):
            raise LeftOut(f"config.md has no {key}")
    names = re.split(r"[\s,]+", config["units"].strip())
    scale = float(config["block_tokens"]) / tokens_per_block

    def scaled(blocks):
        return None if blocks is None else int(blocks * scale)

    capacity = dict.fromkeys(names)
    given = config["kv_capacity_blocks"].split()
    if len(given) == 1 and "=" not in given[0]:
        capacity = dict.fromkeys(
            names, scaled(blocks_value(given[0], "kv_capacity_blocks"))
        )
    else:
        pairs = dict(item.partition("=")[::2] for item in given)
        if set(pairs) != set(names):
            raise LeftOut("config.md: kv_capacity_blocks does not name every unit once")
        for name, text in pairs.items():
            capacity[name] = scaled(blocks_value(text, "kv_capacity_blocks"))
    group = {}
    for index, members in enumerate(config.get("share_groups", "").split()):
        for name in members.split("+"):
            if name not in capacity:
                raise LeftOut(f"config.md: share_groups names {name}, not one of units")
            group[name] = f"g{index}"
    lower, tiers = {}, {}
    if config.get("lower_tier_blocks"):
        size, _, scope = config["lower_tier_blocks"].partition(" ")
        size = scaled(blocks_value(size, "lower_tier_blocks"))
        if scope.strip() not in ("", "shared"):
            raise LeftOut(
                "config.md: lower_tier_blocks is '<blocks>' or '<blocks> shared'"
            )
        for name in names:
            lower[name] = POOL if scope.strip() else name
            tiers[lower[name]] = size
    units = {
        n: {"capacity": capacity[n], "group": group.get(n), "lower": lower.get(n)}
        for n in names
    }
    return {"units": units, "lower_tiers": tiers}


def pooled(shape: dict) -> dict:
    """The same capacity as one unit: every device tier in one, every lower tier in one."""

    def total(sizes):
        sizes = list(sizes)
        return None if None in sizes else sum(sizes)

    tiers = shape["lower_tiers"]
    unit = {"capacity": total(u["capacity"] for u in shape["units"].values())}
    if tiers:
        unit["lower"] = POOL
        private = set(tiers) != {POOL}
        size = total(tiers.values()) if private else tiers[POOL]
        return {"units": {POOL: unit}, "lower_tiers": {POOL: size}}
    return {"units": {POOL: unit}, "lower_tiers": {}}


def round_robin(names):
    turn = itertools.cycle(names)
    return lambda request, chain, model: next(turn)


def longest_prefix(names):
    """The unit that reuses most of the chain; ties go to the emptiest unit."""

    def place(request, chain, model):
        def reuse(name):
            hit = model.lookup(name, chain)
            held = len(model.units[name].holders)
            return (-sum(hit.values()), -hit["gpu"], held, names.index(name))

        return min(names, key=reuse)

    return place


def session_sticky(names):
    """A session stays on one unit: its parent's if that is placed, else the
    unit with the fewest sessions."""
    home, sessions = {}, Counter()

    def place(request, chain, model):
        session = request.get("session")
        if session is None or session not in home:
            unit = home.get(request.get("parent_session"))
            if unit is None:
                unit = min(names, key=lambda name: (sessions[name], names.index(name)))
            if session is None:
                return unit
            home[session] = unit
            sessions[unit] += 1
        return home[session]

    return place


def recorded(placement: dict):
    return lambda request, chain, model: placement.get(request["request_id"])


def levels(config: dict, tokens_per_block: float, placement: dict | str) -> tuple:
    """The models and placement rules of every level that can be computed, and
    why the others are left out. `placement` is the unit of each request, or
    why that is not known."""
    built = {
        key: (CacheModel({POOL: {}}), lambda request, chain, model: POOL)
        for key in ("L0", "L0" + AT_START)
    }
    left_out = {}
    try:
        shape = geometry(config, tokens_per_block)
    except LeftOut as reason:
        for key in ("L1", "L2", "rr", "L3"):
            left_out[key] = str(reason)
        if isinstance(placement, str):
            left_out["L3"] = placement
        return built, left_out
    names = list(shape["units"])
    single = pooled(shape)
    built["L1"] = (
        CacheModel(single["units"], single["lower_tiers"]),
        lambda request, chain, model: POOL,
    )
    for key, rule in (
        ("L2.longest_prefix", longest_prefix(names)),
        ("L2.session_sticky", session_sticky(names)),
        ("rr", round_robin(names)),
    ):
        built[key] = (CacheModel(shape["units"], shape["lower_tiers"]), rule)
    if isinstance(placement, str):
        left_out["L3"] = placement
    elif set(placement.values()) - set(names):
        strangers = sorted(set(placement.values()) - set(names))
        left_out["L3"] = (
            f"a request went to {strangers[0]}, which is not one of config.md's units"
        )
    else:
        built["L3"] = (
            CacheModel(shape["units"], shape["lower_tiers"]),
            recorded(placement),
        )
    return built, left_out


def replay(
    requests: list,
    chains,
    built: dict,
    times,
    in_window,
    decode=False,
    elsewhere=None,
) -> dict:
    """Tokens reused per level and tier over the window's requests.

    Every request with a chain runs through every level, warm-up included.
    `times(request)` gives, in unix ms, when the request's chain is looked up
    (its admission to the engine; left out, its start), when the blocks it
    computes exist and when its unit lets go of its blocks, or None for a
    request that is not replayed. Requests take their turn in the order of
    their lookups: an engine admits a queued request long after it was sent,
    and holds none of its blocks until then. A request holds the prefix it reuses from
    its start and the rest from the first of the two times: an engine has a
    block only once its prefill ran. A level whose name ends with `AT_START`
    puts the whole chain in at the start instead, as a replay without times
    does (rule 3 of the vectors). The block of the prompt's last token never
    counts as reused: an engine computes that token again.

    With `decode` the unit also generated the output: the blocks the session's
    next request has right after this chain, as far as the output's tokens go,
    join the chain before the unit lets go.

    `elsewhere` asks a level what a request would have reused on another unit
    than its own, one step ahead: `{level: {request id: unit}}`. The unit's
    cache is looked at as the level's placements left it when the request
    looks its chain up, and nothing is changed by it. The level's total then
    has `elsewhere`: per such request of the window, its prompt tokens, the
    tokens it reused on its own unit and those it would have reused there.
    """
    usable = [
        r
        for r in requests
        if r.get("request_id") in chains
        and r.get("prompt_tokens")
        and times(r) is not None
    ]
    following, latest = {}, {}
    for request in usable if decode else ():
        session = request.get("session")
        if session is None:
            continue
        if session in latest:
            following[latest[session]] = request["request_id"]
        latest[session] = request["request_id"]

    def moments(request):
        found = times(request)
        return found if len(found) == 3 else (request["t_start_ms"], *found)

    totals: dict = {}
    for at_start in (False, True):
        levels = {k: v for k, v in built.items() if k.endswith(AT_START) == at_start}
        if levels:
            # A level without times takes the requests as they were sent.
            at = (lambda r: r["t_start_ms"]) if at_start else (lambda r: moments(r)[0])
            totals |= _one_pass(
                usable,
                chains,
                levels,
                at,
                moments,
                in_window,
                decode,
                following,
                elsewhere or {},
            )
    return {key: totals[key] for key in built}


def _one_pass(
    usable,
    chains,
    built,
    at,
    moments,
    in_window,
    decode,
    following,
    elsewhere,
) -> dict:
    """The levels of `built` over the requests in the order of `at`."""
    totals = {
        key: {"n": 0, "prompt": 0, "gpu": 0.0, "group": 0.0, "store": 0.0}
        | ({"elsewhere": {}} if key in elsewhere else {})
        for key in built
    }
    pending: list = []
    started = set()

    def computed(request_id, chain):
        for model, _ in built.values():
            if request_id in model.running:
                held = len(model.running[request_id][1])
                if held < len(chain):
                    model.extend(request_id, chain[held:])

    def finish(request_id, chain, output_blocks):
        after = following.get(request_id)
        if after is not None and output_blocks:
            sequel = chains.chain(after)
            if sequel[: len(chain)] == chain:
                output = sequel[len(chain) : len(chain) + output_blocks]
                for model, _ in built.values():
                    if request_id in model.running:
                        model.extend(request_id, output)
        for model, _ in built.values():
            if request_id in model.running:
                model.finish(request_id)

    for serial, request in enumerate(sorted(usable, key=at)):
        request_id, prompt = request["request_id"], request["prompt_tokens"]
        chain = chains.chain(request_id)
        if not chain or request_id in started:
            continue
        started.add(request_id)
        while pending and pending[0][0] <= at(request):
            _, _, event, *details = heapq.heappop(pending)
            event(*details)
        tokens = chains.block or prompt / len(chain)
        # The block of the last token, by the count the chain was hashed from:
        # the router's, for a chain of its records, can differ from the client's.
        hashed = chains.tokens.get(request_id, prompt)
        last = (hashed - 1) // chains.block if chains.block else len(chain) - 1
        head = chain[: max(last, 0)]
        counted = in_window(request)
        for key, (model, place) in built.items():
            unit = place(request, head, model)
            if unit is None:
                continue
            other = elsewhere.get(key, {}).get(request_id)
            # Before the request takes hold of its prefix: on the caches as
            # the requests before it left them.
            there = (
                model.lookup(other, head)
                if other in model.units and other != unit
                else None
            )
            hit = model.start(request_id, unit, head, not key.endswith(AT_START))
            if key.endswith(AT_START):
                model.extend(request_id, chain[len(head) :])
            if counted:
                total = totals[key]
                total["n"] += 1
                total["prompt"] += prompt
                for tier, blocks in hit.items():
                    total[tier] += blocks * tokens
                if other in model.units:
                    here = sum(hit.values()) * tokens
                    total["elsewhere"][request_id] = (
                        prompt,
                        here,
                        here if there is None else sum(there.values()) * tokens,
                    )
        _, exist, released = moments(request)
        output = 0
        if decode and chains.block:
            # The session's next prompt is this prompt and its answer, cut into
            # blocks from the start: the answer first fills the block the
            # prompt left partial.
            answered = hashed + request.get("output_tokens", 0)
            output = max(answered // chains.block - len(chain), 0)
        elif decode:
            output = int(request.get("output_tokens", 0) / tokens)
        heapq.heappush(pending, (exist, 2 * serial, computed, request_id, chain))
        heapq.heappush(
            pending, (released, 2 * serial + 1, finish, request_id, chain, output)
        )
    return totals


_JOB: tuple = ()


def _one_level(key: str) -> dict:
    requests, chains, built, *rest = _JOB
    return replay(requests, chains, {key: built[key]}, *rest)


def replay_in_processes(jobs: int, requests, chains, built: dict, *rest) -> dict:
    """`replay`, with the levels spread over `jobs` forked processes: a level
    takes minutes on an hour of requests, and the levels do not share state."""
    if jobs <= 1 or len(built) <= 1:
        return replay(requests, chains, built, *rest)
    global _JOB
    _JOB = (requests, chains, built, *rest)
    try:
        with multiprocessing.get_context("fork").Pool(min(jobs, len(built))) as pool:
            parts = pool.map(_one_level, list(built))
    finally:
        _JOB = ()
    return {key: total for part in parts for key, total in part.items()}
