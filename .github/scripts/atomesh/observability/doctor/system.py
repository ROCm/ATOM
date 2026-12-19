# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The system side of a run: what the pool computed against what its units
compute with work waiting, where the time to first token goes, and what the
decode side does with its batch.

None of these numbers is the router's doing. They say what routing has to
work with: a queue that comes from capacity is not one a placement removes.
README.md beside this file defines every key.
"""

from __future__ import annotations

import itertools
import statistics

from .metrics import compute_time, grid, increase, mean_of, series, ticks
from .records import number

# Unit-seconds of scrape intervals with work waiting before their rate is
# given as what a unit computes with work waiting: a minute of one unit, in
# whatever units and scrape intervals it comes. A choice, not a measured limit.
MIN_BACKLOGGED_S = 60.0
# The step of a decode unit is fitted to its batch over this many buckets of
# the window, when the batch varies by this share of its mean or more.
FIT_BUCKETS = 60
MIN_FIT_BUCKETS = 10
MIN_FIT_SPREAD = 0.2
# Samples of a unit's queue time before its mean is set beside the others'.
MIN_UNIT_SAMPLES = 30
# When a P/D deployment sends the decode request, by backend, where config.md
# does not say (`pd_dispatch`): together with the prefill request, so that
# the decode engine waits for the prefill's KV, or after the prefill engine
# answered.
PD_DISPATCH = {"vllm": "together", "atom": "after_prefill", "mocker": "after_prefill"}
# An overlap of the stages larger than this share of the time to first token
# says the stages do not follow each other as `pd_dispatch` has it.
MAX_OVERLAP = 0.05


def unit_queues(card, names: dict, engines: list, scrapes: str) -> None:
    """The mean queue time of each unit that reports its own: whether one
    unit's requests wait longer than another's over the whole window, which
    the spread of the queues at the scrapes does not say."""
    cells: dict = {}
    for suffix in ("_sum", "_count"):
        for target, parsed, value in series(engines, names["queue"] + suffix):
            unit = (
                target.name,
                next((parsed[k] for k in names["unit"] if k in parsed), ""),
            )
            cells.setdefault(unit, {"_sum": 0.0, "_count": 0.0})[suffix] += value
    means = sorted(
        cell["_sum"] / cell["_count"]
        for cell in cells.values()
        if cell["_count"] >= MIN_UNIT_SAMPLES
    )
    if len(means) < 2:
        return
    source = f"of the units' mean {names['queue']}; {len(means)} units, {scrapes}"
    card.put(
        "load.queue_slowest_s", number(means[-1], len(means), f"the largest {source}")
    )
    card.put(
        "load.queue_fastest_s", number(means[0], len(means), f"the smallest {source}")
    )
    if means[0] > 0:
        card.put(
            "load.queue_slowest_over_fastest",
            number(
                means[-1] / means[0],
                len(means),
                f"the largest over the smallest {source}",
            ),
        )


def backlogged_share(card, names: dict, engines: list, scrapes: str, coarse: int):
    """The share of their time the pool's units have a request waiting: of
    each unit's own ticks those with one or more waiting, and the mean of
    that over the units. A tick is one scrape interval and holds one scrape
    of a unit, the later one where two fall into it (`ticks`): with a scrape
    loop that jitters a unit has fewer ticks than scrapes. A unit is read by
    the gauge it reports itself, so the rank servers of one backend and the
    ranks of one engine of another read alike."""
    key = "capacity.backlogged_share"
    rows = ticks(engines, names["waiting"], names["unit"], keyed=True, partial=True)
    held: dict = {}  # unit -> per tick of its own, whether a request waits on it
    for row in rows.values():
        for unit, waits in row.items():
            held.setdefault(unit, []).append(waits >= 1)
    lacking = sorted({t.name for t in engines} - {unit[0] for unit in held})
    if not held:
        why = f"no {names['waiting'][0]} of the pool's engines"
        if grid(engines) is None:
            why = "the scrapes of the pool's engines give no scrape interval"
        card.leave_out(key, why)
        return
    if lacking:
        card.leave_out(
            key,
            f"metrics/{', metrics/'.join(lacking)}: no {names['waiting'][0]} in the "
            "window's scrapes, and the share of a part of the pool is not the pool's",
        )
        return
    share = statistics.fmean(sum(seen) / len(seen) for seen in held.values())
    source = (
        "share of a unit's ticks at which one or more requests wait on it "
        f"({names['waiting'][0]}), the mean over the units; a tick is one scrape "
        "interval and holds one scrape of a unit, the later one where two fall into "
        f"it; {len(held)} units, {scrapes}"
    )
    card.put(key, number(share, sum(map(len, held.values())), source))
    fewest = min(map(len, held.values()))
    if fewest < coarse:
        card.leave_out(
            key, f"{fewest} scrapes of a unit in the window: a coarse sample"
        )


def capacity(card, names: dict, engines: list, scrapes: str, coarse: int = 0) -> None:
    """What the pool's engines computed, what a unit computes when it has
    work waiting (the run's own measure of the pool's capacity), and the
    share of their time its units have a request waiting. Fewer than
    `coarse` scrapes of a unit are named as a coarse sample of that share."""
    backlogged_share(card, names, engines, scrapes, coarse)
    stamps: dict = {}  # tick -> target -> the time of its scrape
    counters = {
        key: ticks(engines, (names[key], {}), (), keyed=True)
        for key in ("gpu", "lower")
    }
    counters["prompt"] = ticks(
        engines, (names["prompt"], {}), (), keyed=True, stamps=stamps
    )
    numbered = sorted(counters["prompt"])
    rates = "capacity.computed_tokens_per_s, capacity.utilization"
    if len(numbered) < 2:
        why = f"needs {names['prompt']} of the pool's engines at two scrapes or more"
        card.leave_out(rates, why)
        return

    def computed(at: int) -> dict:
        """Per scrape target, the prompt tokens it had computed by the tick."""
        return {
            target: value
            - sum(counters[k].get(at, {}).get(target, 0.0) for k in ("gpu", "lower"))
            for target, value in counters["prompt"][at].items()
        }

    waiting = ticks(engines, names["waiting"], names["unit"], keyed=True)
    members: dict = {}  # scrape target -> its units, by the gauge of waiting requests
    for unit in next(iter(waiting.values()), {}):
        members.setdefault(unit[0], []).append(unit)
    units = sum(map(len, members.values())) or len(counters["prompt"][numbered[0]])
    # Each target's own increase over the seconds between its own first and
    # last scrape: a tick is a scrape interval only on average.
    done: dict = {}
    for key, sign in (("prompt", 1.0), ("gpu", -1.0), ("lower", -1.0)):
        for target, _, value in series(engines, names[key]):
            done[target.name] = done.get(target.name, 0.0) + sign * value
    seconds = {t.name: t.times[-1] - t.times[0] for t in engines if t.times}
    total = sum(
        tokens / seconds[name] for name, tokens in done.items() if seconds[name] > 0
    )
    # The increase of a counter is that of a series which a `# TYPE` line of
    # the window's first or last scrape calls a counter. A file without the
    # line has the prompt counter at its last scrape and no increase: what
    # its engine computed is not known, which is not an engine that computed
    # nothing.
    prompt = names["prompt"]
    untyped = [
        target.name
        for target in engines
        if target.gauges
        and any(metric == prompt for metric, _ in target.gauges[-1])
        and not any(metric == prompt for metric, _ in target.increase)
    ]
    if untyped:
        card.leave_out(
            rates,
            f"metrics/{', metrics/'.join(untyped)}: no `# TYPE {prompt} counter` line in "
            f"the first and in the last scrape of the window, without which {prompt} is "
            "not read as a counter and has no increase over the window: its tokens are "
            "not in what the pool's engines computed",
        )
    if total <= 0:
        if not untyped:
            card.leave_out(rates, "the pool's engines computed no prompt token")
        return
    what = (
        f"prompt tokens the engines computed ({names['prompt']} less the reused ones)"
    )
    over = f"over the seconds from the window's first to its last scrape; {scrapes}"
    rate = total / units
    card.put(
        "capacity.computed_tokens_per_s",
        number(total, len(numbered), f"{what} {over}"),
    )
    card.put(
        "capacity.computed_tokens_per_s_per_unit",
        number(rate, len(numbered), f"{what} {over}, per unit of {units}"),
    )
    queue, compute = card.get("load.queue_s"), card.get("load.compute_s")
    if queue is not None and compute:
        source = "load.queue_s / load.compute_s"
        count = card.data["load"]["queue_s"]["n"]
        card.put("capacity.queue_over_compute", number(queue / compute, count, source))
    # A target whose every unit has a request waiting at both ends of a scrape
    # interval had work for all of it: what it computed then is what it can.
    # The counters of a target are of its units together, so the rate asks
    # for all of them; the share above does not.
    tokens = busy = 0.0
    intervals = 0
    for before, after in itertools.pairwise(numbered):
        if after - before != 1 or before not in waiting or after not in waiting:
            continue
        was, now = computed(before), computed(after)
        for target, value in now.items():
            mine = members.get(target[0])
            if not mine or target not in was:
                continue
            if all(waiting[at][unit] >= 1 for at in (before, after) for unit in mine):
                tokens += value - was[target]
                took = stamps[after][target[0]] - stamps[before][target[0]]
                busy += len(mine) * took
                intervals += 1
    if busy < MIN_BACKLOGGED_S or tokens <= 0:
        found = (
            "every unit of a scrape target had a request waiting at both ends of "
            f"{intervals} scrape intervals, {busy:.0f} unit-seconds"
        )
        card.leave_out(
            "capacity.backlogged_tokens_per_s_per_unit, capacity.utilization",
            (
                f"{found}: fewer than {MIN_BACKLOGGED_S:g}, too few to tell what a unit "
                "computes with work waiting"
                if busy < MIN_BACKLOGGED_S
                else f"{found}, and no prompt token was computed in them"
            ),
        )
        return
    source = (
        "prompt tokens computed in the scrape intervals at both ends of which every unit "
        f"of a scrape target had a request waiting, per unit and second; {scrapes}"
    )
    card.put(
        "capacity.backlogged_tokens_per_s_per_unit",
        number(tokens / busy, intervals, source),
    )
    source = "capacity.computed_tokens_per_s_per_unit / capacity.backlogged_tokens_per_s_per_unit"
    card.put("capacity.utilization", number(rate * busy / tokens, intervals, source))


def path(
    card, config: dict, names: dict, engines: list, decoders: list, ttft: tuple | None
) -> None:
    """The time to first token by where it is spent: outside the engines, in
    the engine that computes the prompt (rendering, queue, compute), and for a
    P/D pool in the hand-over to the decode engine and its first step."""

    def stage(targets: list, key: str):
        name = names.get(key)
        if key == "compute":
            return (compute_time(targets, names) or {}).get("value") if name else None
        return mean_of(targets, name) if name else None

    own = {key: stage(engines, key) for key in ("ttft", "render", "queue", "compute")}
    piped = (compute_time(engines, names) or {}).get("stages", 1) > 1
    if ttft is None:
        card.leave_out("path", "no time to first token of the client or the router")
        return
    if own["ttft"] is None:
        why = f"no {names.get('ttft')} of the pool's engines"
        if config["backend"] == "atom":
            # ATOM records it in its HTTP entry point, when it sends the first
            # token itself.
            why += (
                ": an ATOM engine records it for the requests it answers over HTTP, not "
                "over the gRPC link, and not for a prefill that hands over early"
            )
        elif config["backend"] == "mocker":
            why += ": the mocker's virtual workers export none"
        card.leave_out("path", why)
        return
    role = engines[0].role
    of = f"{len(engines)} {role} scrape targets"
    source = f"mean {names['ttft']}, {of}"
    card.put("path.engine_ttft_s", number(*own["ttft"], source))
    if own["render"]:
        card.put(
            "path.render_s", number(*own["render"], f"mean {names['render']}, {of}")
        )
    if piped:
        card.leave_out(
            "path.engine_other_s",
            f"the compute time of the {names['stage']} stages of a pipeline is taken from "
            "path.engine_ttft_s, so nothing of it is left over",
        )
    elif own["queue"] and own["compute"]:
        rest = own["ttft"][0] - sum(
            own[k][0] for k in ("render", "queue", "compute") if own[k]
        )
        source = "path.engine_ttft_s less the engines' mean rendering, queue and compute time"
        card.put("path.engine_other_s", number(rest, own["ttft"][1], source))
    outside = ttft[0] - own["ttft"][0]
    said = f"mean time to first token ({ttft[2]}) less path.engine_ttft_s"
    far = {key: stage(decoders, key) for key in ("ttft", "render", "queue", "compute")}
    if role == "prefill" and (far["ttft"] is None or far["queue"] is None):
        card.leave_out(
            "path.handover_s",
            "the decode engines' time to first token and queue time are not in metrics/",
        )
        return
    if role == "prefill":
        mode = config.get("pd_dispatch") or PD_DISPATCH.get(config["backend"])
        if mode not in ("together", "after_prefill"):
            card.leave_out(
                "path.handover_s",
                f"pd_dispatch is {mode}: neither together nor after_prefill",
            )
            return
        of = f"{len(decoders)} decode scrape targets"
        for key in ("ttft", "render", "queue", "compute"):
            if far[key]:
                source = f"mean {names[key]}, {of}"
                card.put(f"path.decode_{key}_s", number(*far[key], source))
        admitted = (far["render"][0] if far["render"] else 0.0) + far["queue"][0]
        ahead = own["ttft"][0] if mode == "together" else 0.0
        handover, first = admitted - ahead, far["ttft"][0] - admitted
        outside -= handover + first
        if min(handover, outside) < -MAX_OVERLAP * ttft[0]:
            card.leave_out(
                "path.handover_s, path.outside_engines_s",
                f"negative ({handover:.3f} s and {outside:.3f} s): the stages do not follow "
                f"each other as pd_dispatch: {mode} has it; set pd_dispatch in config.md "
                "where the other order applies. A decode request that is sent while the "
                "prefill engine computes is neither order, and has no hand-over figure",
            )
            return
        sent = (
            "the decode request is sent with the prefill request"
            if mode == "together"
            else "the decode request is sent when the prefill engine has answered"
        )
        source = (
            "the decode engines' mean rendering and queue time"
            + (", less path.engine_ttft_s" if mode == "together" else "")
            + f": {sent} (pd_dispatch: {mode})"
        )
        card.put("path.handover_s", number(handover, far["queue"][1], source))
        source = (
            "path.decode_ttft_s less the decode engines' mean rendering and queue time"
        )
        card.put("path.decode_first_s", number(first, far["ttft"][1], source))
        said += ", path.handover_s and path.decode_first_s"
    card.put("path.outside_engines_s", number(outside, ttft[1], said))


def decode(card, names: dict, decoders: list, scrapes: str, own_pool: bool) -> None:
    """What the decode side does: the requests a unit decodes at once, what
    it puts out, the time of a step and how it grows with the batch."""
    running = ticks(decoders, names["running"], names["unit"], keyed=True)
    if not running:
        card.leave_out("decode", f"no {names['running'][0]} of the decode engines")
        return
    units = sorted(next(iter(running.values())))
    held = {u: statistics.fmean(row[u] for row in running.values()) for u in units}
    batch = statistics.fmean(held.values())
    of = f"{len(units)} decode units, {scrapes}"
    source = f"mean of {names['running'][0]} over the scrapes and the units; {of}"
    if own_pool:
        source += "; of a pool that decodes itself: the requests a unit runs, in prefill or in decode"
    card.put("decode.batch", number(batch, len(running), source))
    if len(units) > 1 and min(held.values()) > 0:
        source = f"max / min over the units of their mean {names['running'][0]}; {of}"
        spread = max(held.values()) / min(held.values())
        card.put("decode.batch_max_over_min", number(spread, len(units), source))
    spans = [t.times[-1] - t.times[0] for t in decoders if len(t.times) > 1]
    put_out = increase(decoders, names["output"]) if names.get("output") else None
    if put_out and spans:
        per_unit = put_out / statistics.fmean(spans) / len(units)
        source = f"{names['output']} over the seconds between the window's first and last scrape, per unit; {of}"
        card.put(
            "decode.output_tokens_per_s_per_unit", number(per_unit, put_out, source)
        )
        if batch > 0 and not own_pool:
            source = "decode.batch / decode.output_tokens_per_s_per_unit: the mean time between two tokens of a request"
            card.put(
                "decode.token_interval_ms",
                number(1000.0 * batch / per_unit, len(running), source),
            )
    step = (
        mean_of(decoders, names["step"], stage=names["stage"])
        if names.get("step")
        else None
    )
    if step:
        source = f"mean {names['step']}; {of}"
        if own_pool and names["step"] == names.get("forward"):
            source += "; of a pool that decodes itself: its prefill forwards too"
        card.put("decode.step_ms", number(1000.0 * step[0], step[1], source))
        if not own_pool:
            step_fit(card, names, decoders, running, units, of)
    if own_pool:
        # The running requests of such a pool are in prefill as well as in
        # decode: the batch is not the requests a unit decodes at once.
        card.leave_out(
            "decode.token_interval_ms, decode.step_fit",
            f"the pool decodes itself: {names['running'][0]} counts its requests in "
            "prefill as well as in decode, so the batch is not the requests a unit "
            "decodes at once",
        )
    prompt = None if own_pool else increase(decoders, names["prompt"])
    if prompt:
        source = f"{names['gpu']} over {names['prompt']}; {of}"
        share = (increase(decoders, names["gpu"]) or 0.0) / prompt
        card.put("decode.reused_in_place", number(share, prompt, source))
        if names.get("handover"):
            source = f"{names['handover']} over {names['prompt']}; {of}"
            share = (increase(decoders, names["handover"]) or 0.0) / prompt
            card.put("decode.loaded", number(share, prompt, source))
        else:
            card.leave_out(
                "decode.loaded",
                f"{names['lower']} counts what the engines reuse from a lower tier, not "
                "the KV the prefill engines hand over: what the decode engines loaded "
                "is not known",
            )


def step_fit(
    card, names: dict, decoders: list, running: dict, units: list, of: str
) -> None:
    """The decode step against the batch, over buckets of the window: least
    squares of the buckets' mean step on their mean batch. The step of a
    bucket is made as the window's: the means of the stages added up."""
    staged = (names["stage"],) if names["stage"] else ()
    totals = {
        suffix: {
            at: by_stage(row)
            for at, row in ticks(
                decoders, (names["step"] + suffix, {}), staged, keyed=True
            ).items()
        }
        for suffix in ("_sum", "_count")
    }
    numbered = sorted(set(running) & set(totals["_sum"]) & set(totals["_count"]))
    per = max(1, -(-len(numbered) // FIT_BUCKETS))
    points = []
    for index in range(0, len(numbered) - per, per):
        low, high = numbered[index], numbered[index + per]
        grown = {
            suffix: {
                stage: total - totals[suffix][low].get(stage, 0.0)
                for stage, total in totals[suffix][high].items()
            }
            for suffix in totals
        }
        stages = grown["_count"]
        if stages and all(
            steps > 0 and grown["_sum"].get(stage, -1.0) >= 0
            for stage, steps in stages.items()
        ):
            took = sum(grown["_sum"][stage] / steps for stage, steps in stages.items())
            chunk = numbered[index : index + per]
            held = statistics.fmean(
                value for at in chunk for value in running[at].values()
            )
            points.append((held, 1000.0 * took))
    batches = [held for held, _ in points]
    key = "decode.step_fit"
    if len(points) < MIN_FIT_BUCKETS:
        card.leave_out(key, f"{len(points)} buckets of the window have a step time")
        return
    middle = statistics.fmean(batches)
    if max(batches) - min(batches) < MIN_FIT_SPREAD * middle:
        card.leave_out(
            key,
            f"the batch stays between {min(batches):.1f} and {max(batches):.1f} over the "
            "window: too narrow to fit the step to it",
        )
        return
    steps = [took for _, took in points]
    try:
        slope, intercept = statistics.linear_regression(batches, steps)
        explained = statistics.correlation(batches, steps) ** 2
    except statistics.StatisticsError:
        card.leave_out(key, "the step time does not vary over the window")
        return
    source = (
        f"least squares of the mean {names['step']} on the mean batch of a unit, over "
        f"{len(points)} buckets of {per} scrape intervals; {of}"
    )
    card.put(f"{key}.intercept_ms", number(intercept, len(points), source))
    card.put(f"{key}.per_request_ms", number(slope, len(points), source))
    card.put(f"{key}.r2", number(explained, len(points), source))


def by_stage(row: dict) -> dict:
    """A tick's values by the stage alone, the scrape targets together."""
    found: dict = {}
    for (_, stage), value in row.items():
        found[stage] = found.get(stage, 0.0) + value
    return found
