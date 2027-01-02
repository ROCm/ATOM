# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The router's decision records (router/decisions-*.ndjson) and the numbers
only they give: the exact placement, the comparable coverage, the miss by
reason, the regret and the parameter sensitivity.

README.md beside this file, "router/decisions-*.ndjson", says what is read
of the rows: the keys, their types and units, and what an absent key means.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from .rundir import Chains, RunError, numbered_lines


def number(value: float, n: float, source: str) -> dict:
    """A number of the card: its value, the samples behind it, where it is from."""
    return {"value": value, "n": int(n), "source": source}


def percentile(values: list, q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


TIERS = ("gpu", "group", "store", "predicted")
REASONS = ("elsewhere_device", "lower_tier", "peer_lower_tier", "filtered", "uncached")
# The branch a row without `branch` is counted under.
UNNAMED = "unnamed"


class Records:
    """Per request, the rows of its last attempt; and the requests' chains."""

    def __init__(self):
        self.legs: dict = {}  # request -> {pool: decision row}
        self.ends: dict = {}  # request -> end row
        self.attempt: dict = {}  # request -> its last attempt
        self.chains = Chains()
        self.policies: dict = {}  # pool -> {"name", "params"}
        self.dropped = 0
        self.cut_off: list[str] = []  # files without a last `stats` row
        self.sample = 1.0  # the smallest share of the sessions a file captured
        self.stopped: set = set()  # why the files' captures ended
        self.shadowed: list = []  # every decision row with a shadow's pick, retries too
        self.max_candidates = (
            None  # the most candidates a row lists, when the capture says
        )

    def add(self, row: dict, file_hash: dict | None) -> None:
        kind, request = row.get("row"), row.get("request_id")
        if kind == "meta":
            self.policies.update(row.get("policies", {}))
            self.sample = min(self.sample, row.get("capture", {}).get("sample", 1.0))
            self.max_candidates = row.get("capture", {}).get(
                "max_candidates", self.max_candidates
            )
        elif kind == "stats":
            self.dropped += row.get("dropped", 0)
            self.stopped.add(row.get("stopped"))
        elif kind in ("decision", "end") and request is not None:
            # A request's chain is taken from the first of its rows that has
            # one. The router writes it once; an older one wrote it on every
            # row of the request (the other leg, a retry), where a later row
            # may continue a request that itself continues this one.
            blocks = row.pop("blocks", None)
            if blocks is not None and request not in self.chains.rows:
                self.chains.add(request, blocks, row.get("hash") or file_hash)
                if "prompt_tokens" in row:
                    self.chains.tokens[request] = row["prompt_tokens"]
            if kind == "decision" and "shadow" in row:
                self.shadowed.append(row)
            attempt = row.get("attempt", 0)
            if attempt < self.attempt.get(request, 0):
                return
            if attempt > self.attempt.get(request, 0):
                self.legs.pop(request, None)
                self.ends.pop(request, None)
            self.attempt[request] = attempt
            if kind == "end":
                self.ends[request] = row
                return
            self.legs.setdefault(request, {})[row.get("pool")] = row


def read(run: Path) -> Records | None:
    """The decision records of router/, or None without a file of them. A
    line that is not JSON is the one the router was writing when it stopped;
    a file that cannot be read (a compressed one that ends early, is not gzip
    or is damaged) and a line that is JSON and no object name themselves."""
    paths = sorted((run / "router").glob("decisions-*.ndjson*"))
    if not paths:
        return None
    records = Records()
    for path in paths:
        last, file_hash = None, None
        for number, line in numbered_lines(path):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                last = "cut"  # the line the router was writing when it died
                continue
            if not isinstance(row, dict):
                raise RunError(f"{path}:{number}: not a JSON object")
            last = row.get("row")
            if last == "meta":
                file_hash = row.get("hash")
            records.add(row, file_hash)
        if last != "stats":
            records.cut_off.append(path.name)
    records.chains.settle()
    return records


def prompt_leg(records: Records, request: str, pool: str) -> dict | None:
    return records.legs.get(request, {}).get(pool)


def prompt_of(leg: dict):
    """The prompt as the policy counted it: its tokens, or, for a request the
    router did not tokenize, its estimate from the text's bytes; for a row
    that has neither, the count of the client's row (`client_prompt_tokens`,
    put there by `with_client_counts`)."""
    counted = leg.get("prompt_tokens", leg.get("prompt_tokens_est"))
    return leg.get("client_prompt_tokens") if counted is None else counted


def with_client_counts(records: Records, requests: list) -> int:
    """Gives the decision rows without a prompt count the client's, which is
    the engine's from the response. Returns how many rows took it."""
    taken = 0
    for request in requests:
        for leg in records.legs.get(request["request_id"], {}).values():
            counted = "prompt_tokens" in leg or "prompt_tokens_est" in leg
            if not counted and request.get("prompt_tokens"):
                leg["client_prompt_tokens"] = request["prompt_tokens"]
                taken += 1
    return taken


def by_estimate(legs: list) -> str:
    """For a number's source: how many of its decisions had the estimate only."""
    count = sum(
        "prompt_tokens_est" in leg and "prompt_tokens" not in leg for leg in legs
    )
    client = sum("client_prompt_tokens" in leg for leg in legs)
    said = ""
    if count:
        said += (
            f"; {count} of the decisions count the prompt by the router's text estimate"
        )
    if client:
        said += (
            f"; {client} of the decisions have no prompt count and take the client's"
        )
    return said


def cut(leg: dict) -> bool:
    """Whether the row lists a part of the candidates its policy weighed
    (`--decision-record-max-candidates`). The chosen and the dispatched unit,
    the shadow's pick, the candidate with the most reusable tokens and the
    lowest-cost or least loaded ones are always listed."""
    return leg.get("candidates_total", 0) > len(leg.get("candidates", ()))


def by_part(legs: list) -> str:
    """For a number's source: how many of its decisions list a part of their
    candidates, for a number that needs only those always listed."""
    count = sum(cut(leg) for leg in legs)
    if not count:
        return ""
    return (
        f"; {count} of the decisions list a part of their candidates, the ones this number "
        "needs among them"
    )


def placement(records: Records, requests: list, pool: str) -> dict:
    """The unit each request's prompt was sent to."""
    found = {}
    for request in requests:
        leg = prompt_leg(records, request["request_id"], pool)
        if leg is not None and "dispatched" in leg:
            found[request["request_id"]] = leg["dispatched"]
    return found


def branches(records: Records, window: list, pool: str) -> dict:
    """(policy, branch) of the decisions that placed the window's prompts,
    and how many each. A row without `branch` is counted under `unnamed`;
    the policy of a row without `policy` is None."""
    counts: dict = {}
    for request in window:
        leg = prompt_leg(records, request["request_id"], pool)
        if leg is not None:
            key = (leg.get("policy"), leg.get("branch") or UNNAMED)
            counts[key] = counts.get(key, 0.0) + 1
    return counts


def ttft_by_branch(card, records: Records, window: list, pool: str) -> None:
    """The client's time to first token of the requests each branch placed:
    whether the requests a policy moved off their blocks were the faster for it."""
    times: dict = {}
    for request in window:
        leg = prompt_leg(records, request["request_id"], pool)
        if leg is not None and "ttft_ms" in request:
            branch = leg.get("branch") or UNNAMED
            times.setdefault(branch, []).append(request["ttft_ms"] / 1000.0)
    if not times:
        card.leave_out(
            "decision.ttft_by_branch",
            "no request of the window has a decision row and a first token",
        )
        return
    for branch, values in sorted(times.items(), key=lambda item: -len(item[1])):
        ordered = sorted(values)
        source = f"time to first token (bench/requests.jsonl) of the requests whose {pool} leg took branch {branch}"
        for name, value in (
            ("mean_s", sum(ordered) / len(ordered)),
            ("p50_s", percentile(ordered, 0.5)),
            ("p90_s", percentile(ordered, 0.9)),
        ):
            card.put(
                f"decision.ttft_by_branch.{branch}.{name}",
                number(value, len(ordered), source),
            )


def coverage(card, records: Records, window: list, pool: str) -> None:
    """Requests whose estimate can be set against the engine's count, and why
    the others cannot."""
    reasons = dict.fromkeys(
        ("no_record", "no_end", "no_estimate", "no_engine_count"), 0
    )
    for request in window:
        leg = prompt_leg(records, request["request_id"], pool)
        end = records.ends.get(request["request_id"])
        if leg is None:
            reasons["no_record"] += 1
        elif end is None:
            reasons["no_end"] += 1
        elif "est_cached_tokens" not in leg:
            reasons["no_estimate"] += 1
        elif "engine_cached_tokens" not in end:
            reasons["no_engine_count"] += 1
    total = max(len(window), 1)
    source = "requests whose decision row has est_cached_tokens and whose end row has engine_cached_tokens"
    comparable = len(window) - sum(reasons.values())
    card.put(
        "info.comparable_coverage", number(comparable / total, len(window), source)
    )
    for reason, count in reasons.items():
        if count:
            source = f"requests of the window that cannot be compared: {reason.replace('_', ' ')}"
            card.put(
                f"info.not_comparable.{reason}", number(count / total, count, source)
            )


def reusable(candidate: dict) -> int:
    return sum(candidate.get(tier, 0) for tier in TIERS)


def candidate_of(candidates, unit) -> dict | None:
    """The candidate that is `unit`. A candidate without `unit` matches no
    unit, and a row that does not name the unit has no candidate of it."""
    if unit is None:
        return None
    return next((c for c in candidates if c.get("unit") == unit), None)


def miss_by_reason(card, records: Records, window: list, pool: str) -> None:
    """The prompt tokens the dispatched unit's device tier lacked, by where
    the router saw them at the decision."""
    tokens = dict.fromkeys((*REASONS, "unknown"), 0)
    prompt = 0
    used = []
    for request in window:
        leg = prompt_leg(records, request["request_id"], pool)
        if leg is None or prompt_of(leg) is None or not leg.get("candidates"):
            continue
        own = candidate_of(leg["candidates"], leg.get("dispatched"))
        if own is None:
            continue
        used.append(leg)
        total = prompt_of(leg)
        prompt += total
        if not any(tier in own for tier in TIERS):
            tokens["unknown"] += total  # the index knows nothing of the unit
            continue
        others = [c for c in leg["candidates"] if c is not own]
        healthy = [c for c in others if c.get("healthy", True)]
        # Hits are prefixes: walk the prompt from the unit's own device hit on.
        reach = own.get("gpu", 0)
        for reason, upto in (
            ("elsewhere_device", max((c.get("gpu", 0) for c in healthy), default=0)),
            ("lower_tier", reusable(own)),
            ("peer_lower_tier", max((reusable(c) for c in healthy), default=0)),
            ("filtered", max((reusable(c) for c in others), default=0)),
            ("uncached", total),
        ):
            upto = min(upto, total)
            if upto > reach:
                tokens[reason] += upto - reach
                reach = upto
    if not used:
        card.leave_out(
            "info.miss_by_reason", "no decision row with candidates in the window"
        )
        return
    if not any(tier in c for leg in used for c in leg["candidates"] for tier in TIERS):
        policy = used[0].get("policy", "the policy")
        card.leave_out(
            "info.miss_by_reason",
            f"the candidates of {policy}'s decision rows have no reusable tokens by tier "
            "(the policy weighs none): the miss cannot be split by where the blocks were",
        )
        return
    for reason, count in tokens.items():
        source = f"prompt tokens the dispatched unit's device tier lacked, {reason.replace('_', ' ')}, over prompt tokens; candidates of the decision rows"
        card.put(
            f"info.miss_by_reason.{reason}",
            number(
                count / prompt, len(used), source + by_estimate(used) + by_part(used)
            ),
        )


def regret(card, records: Records, window: list, pool: str) -> None:
    """How much sooner the best candidate would have finished the prefill, by
    what the router saw: (in-flight prefill tokens + the prompt tokens the
    candidate would not reuse) / the engines' prefill speed."""
    speed = card.get("decision.prefill_tokens_per_s")
    if not speed:
        card.leave_out(
            "decision.regret_p50_ms",
            "needs the engines' prefill speed (compute time and reuse counters)",
        )
        return

    def seconds(leg, candidate):
        missing = max(prompt_of(leg) - reusable(candidate), 0)
        return (candidate.get("inflight_prefill", 0) + missing) / speed

    regrets, errors, used = [], [], []
    for request in window:
        leg = prompt_leg(records, request["request_id"], pool)
        if leg is None or prompt_of(leg) is None:
            continue
        healthy = [c for c in leg.get("candidates", ()) if c.get("healthy", True)]
        chosen = candidate_of(healthy, leg.get("chosen"))
        if chosen is None:
            continue
        used.append(leg)
        regrets.append(
            1000.0 * (seconds(leg, chosen) - min(seconds(leg, c) for c in healthy))
        )
        end = records.ends.get(request["request_id"], {})
        if "t_first_byte_ms" in end and "t_dispatch_ms" in end:
            measured = (end["t_first_byte_ms"] - end["t_dispatch_ms"]) / 1000.0
            if measured > 0:
                errors.append(abs(seconds(leg, chosen) - measured) / measured)
    if not regrets:
        card.leave_out(
            "decision.regret_p50_ms",
            "no decision row with its chosen candidate in the window",
        )
        return
    source = "estimated prefill completion of the chosen candidate less the best candidate's, by the router's inputs; lower-tier load time not counted"
    source += by_estimate(used) + by_part(used)
    ordered = sorted(regrets)
    for name, q in (("p50", 0.5), ("p90", 0.9)):
        value = percentile(ordered, q)
        card.put(f"decision.regret_{name}_ms", number(value, len(ordered), source))
    if errors:
        source = "median of |estimated - measured| / measured, measured = dispatch to first byte of the end rows"
        card.put(
            "decision.cost_model_error",
            number(statistics.median(errors), len(errors), source),
        )
    else:
        card.leave_out(
            "decision.cost_model_error",
            "no end row with t_dispatch_ms and t_first_byte_ms",
        )


def sensitivity(card, records: Records, window: list, pool: str) -> None:
    """Decisions that flip when one term of `agentic`'s cost is dropped or
    doubled: in-flight prefill tokens, uncached tokens, in-flight requests."""
    policy = records.policies.get(pool, {})
    if policy.get("name") != "agentic":
        card.leave_out(
            "decision.sensitivity",
            f"no cost formula for policy {policy.get('name', 'unknown')}",
        )
        return
    per_request = policy.get("params", {}).get("request_token_equivalent")
    if per_request is None:
        card.leave_out(
            "decision.sensitivity", "the meta row has no request_token_equivalent"
        )
        return

    def best(leg, candidates, scale):
        def cost(c):
            cached = c.get("gpu", c.get("predicted", 0))
            return (
                scale.get("inflight", 1) * c.get("inflight_prefill", 0)
                + scale.get("miss", 1) * max(prompt_of(leg) - cached, 0)
                + scale.get("active", 1) * per_request * c.get("active", 0)
            )

        least = min(cost(c) for c in candidates)
        return {c.get("unit") for c in candidates if cost(c) == least}

    flips = dict.fromkeys(
        [
            f"{term}_{how}"
            for term in ("inflight", "miss", "active")
            for how in ("dropped", "doubled")
        ],
        0,
    )
    decisions = reproduced = partial = 0
    for request in window:
        leg = prompt_leg(records, request["request_id"], pool)
        if leg is None or prompt_of(leg) is None or leg.get("policy") != "agentic":
            continue
        if cut(leg):
            # Under another weight a candidate the row does not list may win.
            partial += 1
            continue
        healthy = [c for c in leg.get("candidates", ()) if c.get("healthy", True)]
        if len(healthy) < 2 or candidate_of(healthy, leg.get("chosen")) is None:
            continue
        decisions += 1
        if leg["chosen"] not in best(leg, healthy, {}):
            continue  # the formula does not give the recorded choice: nothing to flip
        reproduced += 1
        for key in flips:
            term, how = key.rsplit("_", 1)
            flips[key] += leg["chosen"] not in best(
                leg, healthy, {term: 0 if how == "dropped" else 2}
            )
    if partial:
        card.leave_out(
            "decision.sensitivity",
            f"{partial} agentic decisions list a part of their candidates (candidates_total): "
            "what a decision would be under another weight needs every candidate, they are "
            "left out",
        )
    if not decisions:
        if not partial:
            card.leave_out(
                "decision.sensitivity",
                "no agentic decision with two healthy candidates in the window",
            )
        return
    source = "agentic decisions with two or more healthy candidates whose recorded choice the cost formula gives"
    if partial:
        source += (
            f"; {partial} decisions that list a part of their candidates are left out"
        )
    card.put(
        "decision.sensitivity.reproduced",
        number(reproduced / decisions, decisions, source),
    )
    for key, count in flips.items():
        term, how = key.rsplit("_", 1)
        source = (
            f"decisions that change when the {term} term of agentic's cost is {how}"
        )
        card.put(
            f"decision.sensitivity.{key}",
            number(count / max(reproduced, 1), reproduced, source),
        )
