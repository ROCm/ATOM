# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The `shadow` section of the scorecard: what the pool's shadow policy would
have done differently, from the `shadow` object of the decision rows.

A shadow policy is asked beside the live one and decides nothing; the keys
read of its object are in README.md, "router/decisions-*.ndjson". Nothing of
this section enters the verdict,
`doctor compare`'s numbers or the gate's.
"""

from __future__ import annotations

from collections import Counter

from .records import UNNAMED, number, prompt_leg

OUTCOMES = ("agreed", "other_target", "no_pick")
COUNTER = "mesh_route_shadow_total"
LOADS = {"active": "requests in flight", "inflight_prefill": "prefill tokens in flight"}
ONE_STEP = (
    "a comparison one step ahead: each pick is set against the caches as the live placements "
    "left them, as if it alone had been followed. Had the shadow's earlier picks been followed, "
    "its later ones would have met other caches, so this is not what a run under the shadow "
    "policy gives: for that, replay the same trace with the shadow as the live policy"
)
# The same in short, for the source of every number of the comparison.
ALONE = (
    "one step ahead, each pick followed alone: not what a run under the shadow policy gives "
    "(shadow.one_step.said)"
)


def outcome(leg: dict) -> str:
    """As the router counts it: `agreed` on the unit the live policy selected."""
    picked = leg["shadow"].get("chosen")
    if picked is None:
        return "no_pick"
    return "agreed" if picked == leg.get("chosen") else "other_target"


def followed(leg: dict) -> bool:
    """Whether the request ran on the unit the live policy selected. Where DP
    rank mapping sent it elsewhere, the shadow's pick would have been moved
    too, and where to is not recorded."""
    return leg.get("chosen") == leg.get("dispatched")


def picks(records, requests: list, pool: str) -> dict:
    """The unit the shadow picked for each request that can be set against
    the unit it ran on."""
    found = {}
    for request in requests:
        leg = prompt_leg(records, request["request_id"], pool)
        if leg and "chosen" in leg.get("shadow", ()) and followed(leg):
            found[request["request_id"]] = leg["shadow"]["chosen"]
    return found


def section(
    card, records, window: list, pool: str, counter, compared, routers: int = 1
) -> None:
    """Fills `shadow` when the window's decision rows carry the object.

    `counter` is the router's own count of the outcomes at the window's first
    and last scrape, or None without one, summed over the `routers` files of
    router scrapes; `compared` what the replay of the router's placements
    found for the requests of `picks`, or why it has nothing."""
    found = [
        (request, leg)
        for request, leg in (
            (request, prompt_leg(records, request["request_id"], pool))
            for request in window
        )
        if leg and "shadow" in leg
    ]
    if not found:
        return
    names = Counter(leg["shadow"].get("policy") for _, leg in found)
    card.put("shadow.policy", names.most_common(1)[0][0])
    card.put(
        "shadow.live_policy",
        Counter(leg.get("policy") for _, leg in found).most_common(1)[0][0],
    )
    rows = f"{pool} decision rows of the window's requests that carry a shadow object"
    card.put("shadow.selections", number(len(found), len(found), rows))
    agreement(card, found, rows)
    against_counter(card, records, pool, counter, routers)
    one_step(card, found, compared)
    load(card, found)


def agreement(card, found: list, rows: str) -> None:
    """Whom the shadow picked against the live policy's unit: over all
    selections, and within each branch of the live policy and of the shadow."""
    told = (
        "the shadow picked the unit the live policy selected",
        "the shadow picked another unit",
        "the shadow picked no unit",
    )
    seen = Counter(outcome(leg) for _, leg in found)
    for name, what in zip(OUTCOMES, told):
        source = f"{rows}: {what}; n is their number"
        card.put(
            f"shadow.agreement.{name}",
            number(seen[name] / len(found), seen[name], source),
        )
    for key, whose, branch_of in (
        ("by_live_branch", "the live policy's", lambda leg: leg.get("branch")),
        ("by_shadow_branch", "the shadow's", lambda leg: leg["shadow"].get("branch")),
    ):
        table = Counter((branch_of(leg) or UNNAMED, outcome(leg)) for _, leg in found)
        sizes = Counter()
        for (branch, _), count in table.items():
            sizes[branch] += count
        for branch, size in sizes.most_common():
            for name, what in zip(OUTCOMES, told):
                source = f"{rows} whose branch by {whose} count is {branch}: {what}; n is their number"
                card.put(
                    f"shadow.agreement.{key}.{branch}.{name}",
                    number(table[branch, name] / size, table[branch, name], source),
                )


def against_counter(card, records, pool: str, counter, routers: int = 1) -> None:
    """Sets the rows against the router's own count of the outcomes.

    The counter's total at a scrape says how many selections the router had
    counted by then, and the rows in the order of their times are those
    selections: the rows from its total at the window's first scrape to its
    total at the last are counted by outcome and set against its growth. No
    clock but the router's is read, so a scrape taken in the middle of the
    traffic cuts the rows where it cut the counter. That holds for one file
    of router scrapes: the sum of several, scraped at their own instants, is
    the total of no instant, and of one router scraped twice it is twice its
    count."""
    key = "shadow.agreement.counter"
    if routers > 1:
        card.leave_out(
            key,
            f"metrics/ has {routers} files of router scrapes: the rows' outcomes are not "
            f"checked against the sum of their {COUNTER}",
        )
        return
    if counter is None:
        card.leave_out(
            key,
            f"no {COUNTER} in the router's scrapes: the rows' outcomes are not checked "
            "against the router's own count",
        )
        return
    first, last = counter
    grew = {name: last.get(name, 0.0) - first.get(name, 0.0) for name in OUTCOMES}
    total = sum(grew.values())
    if total <= 0:
        card.leave_out(
            key, f"{COUNTER} did not grow between the window's first and last scrape"
        )
        return
    source = f"growth of {COUNTER}{{pool={pool}}} between the router's first and last scrape of the window"
    for name in OUTCOMES:
        card.put(
            f"{key}.{name}",
            number(grew[name] / total, grew[name], f"{source}; n is its count"),
        )
    if records.sample < 1:
        card.leave_out(
            key,
            f"the capture sampled {records.sample:g} of the sessions: its rows are not "
            "counted against the router's counter, which counts every selection",
        )
        return
    asked = sorted(
        (row.get("ts_ms", 0), serial, outcome(row))
        for serial, row in enumerate(records.shadowed)
        if row.get("pool") == pool
    )
    cut = asked[int(sum(first.values())) : int(sum(last.values()))]
    seen = Counter(name for _, _, name in cut)
    if any(seen[name] != grew[name] for name in OUTCOMES):
        listed = ", ".join(
            f"{name} {seen[name]:,} against {grew[name]:,.0f}" for name in OUTCOMES
        )
        card.leave_out(
            "shadow.agreement",
            f"the decision rows do not count what the router's {COUNTER} counts over the "
            f"window's scrapes ({listed}; {len(asked):,} rows in all, the counter at "
            f"{sum(last.values()):,.0f}): the counter also has selections that were made again "
            "before a dispatch, that selected no unit, or of requests the capture left out",
        )


def one_step(card, found: list, compared) -> None:
    """The prompt tokens each request would have reused on the shadow's unit
    against those it reused on its own, by the replay of the router's
    placements."""
    key = "shadow.one_step"
    if not isinstance(compared, dict):
        card.leave_out(
            key, f"needs the replay of the router's placements (L3): {compared}"
        )
        return
    moved = sum("chosen" in leg["shadow"] and not followed(leg) for _, leg in found)
    if moved:
        card.leave_out(
            key,
            f"{moved} requests were sent to another unit than the live policy selected (DP rank "
            "mapping): where the shadow's pick would have been sent is not recorded, they are left out",
        )
    rows = [
        (outcome(leg), *compared[request["request_id"]], leg["shadow"].get("branch"))
        for request, leg in found
        if request["request_id"] in compared
    ]
    missing = sum("chosen" in leg["shadow"] for _, leg in found) - moved - len(rows)
    if missing:
        card.leave_out(
            key,
            f"{missing} requests with a pick of the shadow are not in the replay (no block "
            "chain, or a unit that is not one of config.md's): they are left out",
        )
    if not rows:
        card.leave_out(key, "no request with a pick of the shadow was replayed")
        return
    card.put(f"{key}.said", ONE_STEP)
    source = (
        "prompt tokens a request would have reused on the unit the shadow picked, less those it "
        "reused on its own unit, in the replay of the router's placements (cache.L3), loads from "
        f"a peer or a lower tier counted as reuse; positive is saved, negative is cost; {ALONE}"
    )

    def put(path: str, part: list, what: str) -> None:
        saved = sum(there - here for _, _, here, there, _ in part)
        told = f"{what}: {source}"
        card.put(f"{path}.tokens_saved", number(saved, len(part), f"sum, {told}"))
        card.put(
            f"{path}.tokens_saved_per_request",
            number(saved / len(part), len(part), f"per request, {told}"),
        )
        computed = sum(prompt - here for _, prompt, here, _, _ in part)
        if computed > 0:
            card.put(
                f"{path}.share_of_computed",
                number(
                    saved / computed,
                    len(part),
                    f"over the prompt tokens these requests computed on their own units, {told}",
                ),
            )

    put(key, rows, "the requests with a pick of the shadow")
    for name, what in (
        ("agreed", "the requests on whose unit the shadow agreed (none to save)"),
        ("other_target", "the requests for which the shadow picked another unit"),
    ):
        part = [row for row in rows if row[0] == name]
        if part:
            put(f"{key}.{name}", part, what)
    apart = [row for row in rows if row[0] == "other_target"]
    for name, what, count in (
        ("reuses_more", "more", sum(there > here for _, _, here, there, _ in apart)),
        ("reuses_less", "less", sum(there < here for _, _, here, there, _ in apart)),
    ):
        if apart:
            told = (
                "requests for which the shadow picked another unit, and that would have reused "
                f"{what} there than on their own; n is their number; {ALONE}"
            )
            card.put(
                f"{key}.other_target.{name}", number(count / len(apart), count, told)
            )
    # A pick that leaves a request's blocks for a shorter queue costs tokens by
    # its nature; one that finds blocks the live policy did not look for saves them.
    by_branch: dict = {}
    for _, _, here, there, branch in apart:
        by_branch.setdefault(branch or UNNAMED, []).append(there - here)
    for branch, saved in sorted(by_branch.items(), key=lambda item: -len(item[1])):
        told = f"sum, the requests for which the shadow picked another unit by its branch {branch}: {source}"
        card.put(
            f"{key}.other_target.by_shadow_branch.{branch}.tokens_saved",
            number(sum(saved), len(saved), told),
        )


def load(card, found: list) -> None:
    """The load of the shadow's unit against the live policy's at the
    decision, where the two differ."""
    apart = [leg for _, leg in found if outcome(leg) == "other_target"]
    if not apart:
        card.leave_out(
            "shadow.load",
            "the shadow picked another unit on no selection of the window",
        )
        return
    for key, what in LOADS.items():
        seen: Counter = Counter()
        for leg in apart:
            # A candidate without `unit` matches no unit, not a row without `chosen`.
            units = {c["unit"]: c for c in leg.get("candidates", ()) if "unit" in c}
            live = units.get(leg.get("chosen"), {}).get(key)
            other = units.get(leg["shadow"]["chosen"], {}).get(key)
            if live is not None and other is not None:
                seen[
                    "busier" if other > live else "idler" if other < live else "same"
                ] += 1
        compared = sum(seen.values())
        if not compared:
            card.leave_out(
                f"shadow.load.{key}", f"the candidates of the rows carry no `{key}`"
            )
            continue
        for name, than in (
            ("busier", "more than"),
            ("idler", "fewer than"),
            ("same", "as many as"),
        ):
            source = (
                "selections on which the shadow picked another unit, and that unit had "
                f"{than} the live policy's {what} (`{key}` of the row's candidates); n is their number"
            )
            card.put(
                f"shadow.load.{key}.{name}",
                number(seen[name] / compared, seen[name], source),
            )


def lines(card: dict) -> list:
    """The section as lines of text; empty without the section."""
    if not card.get("shadow"):
        return []
    return agreement_lines(card) + comparison_lines(card)


def counted(card: dict) -> str:
    """What the card says of the rows against the router's counter."""
    reasons = card["validity"]["reasons"]
    if any(reason.startswith("shadow.agreement") for reason in reasons):
        return "not checked against the router's counter, or not the same: see below"
    return "the router's counter counts the same"


def agreement_lines(card: dict) -> list:
    part = card["shadow"]
    agreement_ = part["agreement"]

    def by_branch(key: str) -> str:
        cells = []
        for branch, cell in agreement_.get(key, {}).items():
            size = sum(cell[name]["n"] for name in OUTCOMES)
            cells.append(f"{branch} {cell['agreed']['value']:.1%} of {size:,}")
        return ", ".join(cells)

    head = (
        f"shadow  {part['policy']} beside {part['live_policy']}, "
        f"{part['selections']['value']:,.0f} selections: agreed / other unit / no pick"
    )
    shares = " / ".join(f"{agreement_[name]['value']:.1%}" for name in OUTCOMES)
    return [
        f"{head.ljust(86)} {shares}   {counted(card)}",
        f"        agreed, by the live policy's branch: {by_branch('by_live_branch')}",
        f"        agreed, by the shadow's branch: {by_branch('by_shadow_branch')}",
    ]


def comparison_lines(card: dict) -> list:
    """The one-step comparison, with what it is not, and the load."""
    part = card["shadow"]
    found = []
    step = part.get("one_step", {})
    if "tokens_saved_per_request" in step:
        text = (
            "        one step ahead, prefill tokens the shadow's picks would have saved (or cost) "
            f"had each been followed alone: {spared(step['tokens_saved_per_request']['value'])} a request"
        )
        if "share_of_computed" in step:
            text += f", {abs(step['share_of_computed']['value']):.2%} of those computed"
        apart = step.get("other_target")
        if apart:
            each = ", ".join(
                f"{branch} {spared(cell['tokens_saved']['value'])} on {cell['tokens_saved']['n']:,}"
                for branch, cell in apart["by_shadow_branch"].items()
            )
            text += (
                f"; where it picked another unit {spared(apart['tokens_saved']['value'])} "
                f"on {apart['tokens_saved']['n']:,}, by its branch: {each}"
            )
        found += [text, f"        {step['said']}"]
    for key, what in LOADS.items():
        cell = part.get("load", {}).get(key)
        if cell:
            shares = " / ".join(
                f"{cell[name]['value']:.1%}" for name in ("busier", "idler", "same")
            )
            found.append(
                f"        the other unit it picked, by {what}: busier / idler / as busy   {shares}"
            )
    return found


def spared(tokens: float) -> str:
    return f"{'saved' if tokens >= 0 else 'cost'} {abs(tokens):,.0f}"
