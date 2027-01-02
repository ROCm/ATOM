# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The system side of the scorecard: what the pool computes against what its
units compute with work waiting, the path of the time to first token, the
decode side, and what a placement loses for certain."""

import contextlib
import gzip
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / ".github/scripts/atomesh/observability"
sys.path[:0] = [str(SCRIPTS), str(Path(__file__).resolve().parent)]

from doctor import rundir, scorecard, system
from mesh_doctor_run import T0, make_flat_run, make_run

VLLM, ATOM = scorecard.ENGINES["vllm"], scorecard.ENGINES["atom"]


def exposition(counters=None, gauges=None, histograms=None) -> str:
    """One scrape: `{name: {label text: value}}` of counters and gauges, and
    `{name: {label text: (sum, count)}}` of histograms."""
    lines = []
    for kind, families in (("counter", counters), ("gauge", gauges)):
        for name, series in (families or {}).items():
            lines.append(f"# TYPE {name} {kind}")
            lines += [f"{name}{labels} {value}" for labels, value in series.items()]
    for name, series in (histograms or {}).items():
        lines.append(f"# TYPE {name} histogram")
        for labels, (total, count) in series.items():
            lines += [f"{name}_sum{labels} {total}", f"{name}_count{labels} {count}"]
    return "\n".join(lines) + "\n"


def target(name: str, role: str, names: dict, scrapes) -> rundir.Target:
    """A scrape target of (seconds after T0, text) scrapes, read as `analyze` reads it."""
    made = rundir.Target(name)
    for at, text in scrapes:
        made.add(T0 + float(at), text, scorecard.scraped(names))
    made.close({name: role})
    return made


def rank_server(name: str, scrapes: list, role: str = "prefill") -> rundir.Target:
    """A vLLM rank server scraped every 2 s. A scrape is its (waiting,
    running) requests: a number is an instant, (mean, lowest, highest) the
    mean of a slice as `doctor scrapes` writes it, None a gauge the scrape
    does not have."""
    texts = []
    for index, held in enumerate(scrapes):
        gauges = {}
        for key, sample in zip(("waiting", "running"), held):
            gauge = VLLM[key][0]
            if isinstance(sample, tuple):
                for suffix, part in zip(("", ":slice_min", ":slice_max"), sample):
                    gauges[gauge + suffix] = {"": part}
            elif sample is not None:
                gauges[gauge] = {"": sample}
        texts.append((2 * index, exposition(gauges=gauges)))
    return target(name, role, VLLM, texts)


def value(card: scorecard.Card, path: str):
    node = card.data
    for key in path.split("."):
        node = node[key]
    return node["value"], node["n"]


class UnitQueuesTest(unittest.TestCase):
    def rank_server(self, name: str, seconds: float, requests: int) -> rundir.Target:
        """A vLLM rank server whose `requests` requests of the window queued
        for `seconds` in all."""
        scrapes = [
            (at, exposition(histograms={VLLM["queue"]: {"": (total, count)}}))
            for at, total, count in ((0, 5.0, 10), (60, 5.0 + seconds, 10 + requests))
        ]
        return target(name, "prefill", VLLM, scrapes)

    def test_the_slowest_and_the_fastest_unit(self):
        engines = [
            self.rank_server("prefill-0", 60.0, 40),
            self.rank_server("prefill-1", 20.0, 40),
            self.rank_server("prefill-2", 90.0, 29),
        ]
        card = scorecard.Card()
        system.unit_queues(card, VLLM, engines, "3 prefill scrape targets")
        # 1.5 s and 0.5 s a request; the 29 requests of the third unit, which
        # waited longest, are too few to set its mean beside the others'.
        self.assertEqual(value(card, "load.queue_slowest_s"), (1.5, 2))
        self.assertEqual(value(card, "load.queue_fastest_s"), (0.5, 2))
        self.assertEqual(value(card, "load.queue_slowest_over_fastest"), (3.0, 2))
        self.assertIn(
            "2 units, 3 prefill", card.data["load"]["queue_slowest_s"]["source"]
        )

    def test_one_unit_has_no_spread(self):
        card = scorecard.Card()
        engines = [self.rank_server("prefill-0", 60.0, 40)]
        system.unit_queues(card, VLLM, engines, "1 prefill scrape targets")
        self.assertEqual((card.data, card.reasons), ({}, []))

    def test_the_ranks_of_one_engine_are_its_units(self):
        """An ATOM engine's queue time carries the DP rank."""
        scrapes = [
            (
                at,
                exposition(
                    histograms={
                        ATOM["queue"]: {
                            '{dp_rank="0"}': (first, count),
                            '{dp_rank="1"}': (second, count),
                        }
                    }
                ),
            )
            for at, first, second, count in ((0, 1.0, 1.0, 5), (60, 81.0, 21.0, 45))
        ]
        engines = [target("prefill-0", "prefill", ATOM, scrapes)]
        card = scorecard.Card()
        system.unit_queues(card, ATOM, engines, "1 prefill scrape targets")
        self.assertEqual(value(card, "load.queue_slowest_s"), (2.0, 2))
        self.assertEqual(value(card, "load.queue_slowest_over_fastest"), (4.0, 2))

    def test_the_card_of_a_run_has_them(self):
        with (
            tempfile.TemporaryDirectory() as root,
            mock.patch.object(system, "MIN_UNIT_SAMPLES", 2),
        ):
            card = scorecard.analyze(make_run(Path(root)), ladder=False)
        # 0.6 s over three requests on one rank, 0.4 s over two on the other.
        load = card["load"]
        self.assertAlmostEqual(load["queue_slowest_s"]["value"], 0.2)
        self.assertAlmostEqual(load["queue_slowest_over_fastest"]["value"], 1.0)
        self.assertIn(
            "   queue of the slowest / fastest unit 0.20 / 0.20 s   waiting / running 1.8 / 7.0 requests\n",
            scorecard.render(card, "tiny"),
        )

    def test_a_unit_whose_requests_never_wait(self):
        engines = [
            self.rank_server("prefill-0", 60.0, 40),
            self.rank_server("prefill-1", 0.0, 40),
        ]
        card = scorecard.Card()
        system.unit_queues(card, VLLM, engines, "2 prefill scrape targets")
        self.assertEqual(value(card, "load.queue_fastest_s"), (0.0, 2))
        self.assertNotIn("queue_slowest_over_fastest", card.data["load"])


class InFlightTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)

    def test_where_the_requests_are_at_a_time(self):
        card = scorecard.analyze(make_run(self.root, sessions="2"), ladder=False)
        client = card["client"]
        # Five answers of 2.5 s, 0.5 s of it before the first token, in a
        # window of 100 s: 0.125 requests in flight, of 2 sessions.
        self.assertEqual(
            (client["request_s"]["value"], client["request_s"]["n"]), (2.5, 5)
        )
        self.assertAlmostEqual(client["before_first_token"]["value"], 0.025)
        self.assertAlmostEqual(client["after_first_token"]["value"], 0.1)
        self.assertAlmostEqual(client["between_requests"]["value"], 1.875)
        self.assertEqual(client["between_requests"]["n"], 5)
        self.assertIn(
            "   in flight before / after the first token 0.0 / 0.1   between requests 1.9\n",
            scorecard.render(card, "tiny"),
        )
        # The pool's requests at the six scrapes: 2, 0, 2, 3, 0 and 4 wait, 7 run.
        load = card["load"]
        self.assertAlmostEqual(load["waiting_requests"]["value"], 11 / 6)
        self.assertEqual(
            (load["running_requests"]["value"], load["running_requests"]["n"]), (7.0, 6)
        )
        # Three and two requests of the window on the two ranks: too few for
        # a mean queue time of each.
        self.assertNotIn("queue_slowest_s", load)

    def test_without_the_sessions_of_the_client(self):
        card = scorecard.analyze(make_run(self.root), ladder=False)
        self.assertNotIn("between_requests", card["client"])
        self.assertIn("before_first_token", card["client"])
        self.assertFalse([r for r in card["validity"]["reasons"] if "sessions" in r])

    def test_sessions_that_do_not_hold_the_requests_in_flight(self):
        for given in ("many", "0.1"):
            with self.subTest(given):
                run = make_run(self.root, f"run_{given}", sessions=given)
                card = scorecard.analyze(run, ladder=False)
                self.assertNotIn("between_requests", card["client"])
                self.assertIn(
                    f"client.between_requests: sessions of config.md ({given}) is not a "
                    "number of sessions that holds the requests in flight",
                    card["validity"]["reasons"],
                )


class CapacityTest(unittest.TestCase):
    def rank_server(
        self,
        name: str,
        backlogged: range,
        light: float = 0,
        working: int = 100,
        bare: tuple = (),
        blind: tuple = (),
    ) -> rundir.Target:
        """A vLLM rank server scraped every 2 s for 96 s: it computes
        `working` prompt tokens over an interval with a request waiting at
        both ends, else 40, and reuses 10 on its device and loads 5 beside
        either. 2 requests wait at the scrapes of `backlogged`, `light` at
        the others. The scrapes of `bare` lack the counters, those of `blind`
        the gauge of waiting requests."""
        computed, scrapes = 1000, []
        for index in range(49):
            reused, loaded = 10 * index, 5 * index
            counters = {
                VLLM["prompt"]: {"": computed + reused + loaded},
                VLLM["gpu"]: {"": reused},
                VLLM["lower"]: {"": loaded},
            }
            gauges = {
                VLLM["waiting"][0]: {"": 2 if index in backlogged else light},
                VLLM["running"][0]: {"": 3},
            }
            if index in blind:
                del gauges[VLLM["waiting"][0]]
            scrapes.append(
                (
                    2 * index,
                    exposition(
                        counters=None if index in bare else counters, gauges=gauges
                    ),
                )
            )
            both = index in backlogged and index + 1 in backlogged
            computed += working if both else 40
        return target(name, "prefill", VLLM, scrapes)

    def capacity(self, engines: list, names: dict = VLLM, **limits) -> scorecard.Card:
        card = scorecard.Card()
        of = f"{len(engines)} prefill scrape targets"
        with contextlib.ExitStack() as stack:
            for name, limit in limits.items():
                stack.enter_context(mock.patch.object(system, name, limit))
            system.capacity(card, names, engines, of)
        return card

    def test_what_the_pool_computed_and_what_a_unit_computes_with_work_waiting(self):
        engines = [
            self.rank_server("prefill-0", range(10, 31)),
            self.rank_server("prefill-1", range(0)),
        ]
        card = scorecard.Card()
        card.put("load.queue_s", scorecard.number(3.0, 7, "test"))
        card.put("load.compute_s", scorecard.number(1.5, 7, "test"))
        system.capacity(card, VLLM, engines, "2 prefill scrape targets")
        # 20 intervals of 100 tokens and 28 of 40 on one unit, 48 of 40 on the
        # other, in the 96 s between the first and the last scrape.
        self.assertEqual(value(card, "capacity.computed_tokens_per_s"), (52.5, 49))
        self.assertEqual(
            value(card, "capacity.computed_tokens_per_s_per_unit"), (26.25, 49)
        )
        self.assertEqual(value(card, "capacity.queue_over_compute"), (2.0, 7))
        # A request waits on one unit at 21 of its 49 scrapes, on the other at none.
        share, count = value(card, "capacity.backlogged_share")
        self.assertAlmostEqual(share, (21 / 49 + 0) / 2)
        self.assertEqual(count, 98)
        # 20 intervals of 2 s on one unit are 40 unit-seconds, fewer than the 60
        # the rate is given from.
        self.assertNotIn("utilization", card.data["capacity"])
        self.assertEqual(
            card.reasons,
            [
                (
                    "capacity.backlogged_tokens_per_s_per_unit, capacity.utilization: every "
                    "unit of a scrape target had a request waiting at both ends of 20 scrape "
                    "intervals, 40 unit-seconds: fewer than 60, too few to tell what a unit "
                    "computes with work waiting"
                )
            ],
        )
        card = self.capacity(engines, MIN_BACKLOGGED_S=40.0)
        self.assertEqual(card.reasons, [])
        # 2,000 tokens in the 40 s one unit was backlogged.
        self.assertEqual(
            value(card, "capacity.backlogged_tokens_per_s_per_unit"), (50.0, 20)
        )
        self.assertEqual(value(card, "capacity.utilization"), (0.525, 20))

    def test_a_minute_of_a_unit_with_work_waiting_gives_its_rate(self):
        """30 intervals of 2 s are the 60 unit-seconds the rate asks for, 29 are not."""
        enough = self.capacity([self.rank_server("prefill-0", range(10, 41))])
        self.assertEqual(enough.reasons, [])
        self.assertEqual(
            value(enough, "capacity.backlogged_tokens_per_s_per_unit"), (50.0, 30)
        )
        short = self.capacity([self.rank_server("prefill-0", range(10, 40))])
        self.assertNotIn("backlogged_tokens_per_s_per_unit", short.data["capacity"])
        self.assertIn("29 scrape intervals, 58 unit-seconds", short.reasons[0])

    def test_the_ranks_of_one_engine_are_backlogged_together_for_the_rate_alone(self):
        """An ATOM engine counts the prompt tokens of its DP ranks together:
        it has work for all of an interval when every rank has a request
        waiting at both ends of it. Each rank's share of time with a request
        waiting is its own."""
        waits = {0: range(5, 16), 1: range(8, 13)}
        computed, scrapes = 0, []
        for index in range(21):
            waiting = ATOM["waiting"][0]
            scrapes.append(
                (
                    2 * index,
                    exposition(
                        counters={
                            ATOM["prompt"]: {"": computed + 7 * index},
                            ATOM["gpu"]: {"": 7 * index},
                        },
                        gauges={
                            waiting: {
                                f'{{dp_rank="{rank}",state="waiting"}}': int(
                                    index in waits[rank]
                                )
                                for rank in (0, 1)
                            }
                        },
                    ),
                )
            )
            both = all(index in w and index + 1 in w for w in waits.values())
            computed += 300 if both else 100
        engine = target("prefill-0", "prefill", ATOM, scrapes)
        card = self.capacity([engine], ATOM, MIN_BACKLOGGED_S=16.0)
        # 4 intervals of 300 tokens and 16 of 100 in 40 s, on two ranks.
        self.assertEqual(
            value(card, "capacity.computed_tokens_per_s_per_unit"), (35.0, 21)
        )
        # The 4 intervals of 2 s are 16 unit-seconds of the two ranks.
        self.assertEqual(
            value(card, "capacity.backlogged_tokens_per_s_per_unit"), (75.0, 4)
        )
        # A request waits on one rank at 11 of its 21 scrapes, on the other at 5.
        share, count = value(card, "capacity.backlogged_share")
        self.assertAlmostEqual(share, (11 / 21 + 5 / 21) / 2)
        self.assertEqual(count, 42)
        utilization, _ = value(card, "capacity.utilization")
        self.assertAlmostEqual(utilization, 35 / 75)

    def twins(self) -> tuple:
        """One pool in the two layouts of its scrapes: four units, each with
        3 requests waiting at 24 of every 25 scrapes (unit u has none at the
        scrapes k with k % 25 == 6 u) and computing 100 prompt tokens an
        interval. As four vLLM rank servers, a scrape target a unit; and as
        one ATOM engine of four DP ranks, whose prompt counter has no rank."""

        def waits(unit: int, scrape: int) -> int:
            return 0 if scrape % 25 == 6 * unit else 3

        servers = [
            target(
                f"prefill-{unit}",
                "prefill",
                VLLM,
                [
                    (
                        2 * k,
                        exposition(
                            counters={VLLM["prompt"]: {"": 100 * k}},
                            gauges={VLLM["waiting"][0]: {"": waits(unit, k)}},
                        ),
                    )
                    for k in range(200)
                ],
            )
            for unit in range(4)
        ]
        ranks = [
            (
                2 * k,
                exposition(
                    counters={ATOM["prompt"]: {"": 400 * k}},
                    gauges={
                        ATOM["waiting"][0]: {
                            f'{{dp_rank="{unit}",state="waiting"}}': waits(unit, k)
                            for unit in range(4)
                        }
                    },
                ),
            )
            for k in range(200)
        ]
        return servers, [target("prefill-0", "prefill", ATOM, ranks)]

    def test_the_share_of_time_with_a_request_waiting_is_each_units_own(self):
        """The same pool reads the same whichever way its units are scraped."""
        servers, engine = self.twins()
        for names, engines, intervals in ((VLLM, servers, 733), (ATOM, engine, 136)):
            card = self.capacity(engines, names)
            self.assertEqual(card.reasons, [])
            # Each unit has a request waiting at 192 of its 200 scrapes.
            self.assertEqual(value(card, "capacity.backlogged_share"), (0.96, 800))
            self.assertEqual(
                value(card, "capacity.computed_tokens_per_s_per_unit"), (50.0, 200)
            )
            # The rate is of the intervals with work at both ends: a rank
            # server's own (199 less the 15 or 16 beside its 8 scrapes without
            # a request waiting), an engine's when all four ranks have it (199
            # less the 63 beside the 32 such scrapes).
            self.assertEqual(
                value(card, "capacity.backlogged_tokens_per_s_per_unit"),
                (50.0, intervals),
            )
            self.assertEqual(value(card, "capacity.utilization")[0], 1.0)

    def test_the_share_needs_no_scrapes_of_the_units_at_the_same_instants(self):
        """Four rank servers with requests waiting at every scrape, one of
        them scraped every 5 s beside three every 2 s: no two scrapes of all
        four lie one interval apart, and the pool is backlogged all the same."""

        def server(name: str, every: int, waits: int = 50) -> rundir.Target:
            waiting = exposition(gauges={VLLM["waiting"][0]: {"": waits}})
            return target(
                name,
                "prefill",
                VLLM,
                [
                    (
                        at,
                        exposition(counters={VLLM["prompt"]: {"": 100 * at}}) + waiting,
                    )
                    for at in range(0, 41, every)
                ],
            )

        engines = [server(f"prefill-{unit}", 2) for unit in range(3)]
        engines.append(server("prefill-3", 5))
        card = self.capacity(engines)
        # 21 scrapes of three units and 9 of the fourth.
        self.assertEqual(value(card, "capacity.backlogged_share"), (1.0, 72))
        self.assertEqual(value(card, "capacity.computed_tokens_per_s"), (400.0, 9))
        self.assertIn("at both ends of 0 scrape intervals", card.reasons[0])
        # A unit counts as one unit, however often it is scraped: with nothing
        # waiting on the fourth, three of four units are backlogged.
        engines[3] = server("prefill-3", 5, waits=0)
        self.assertEqual(
            value(self.capacity(engines), "capacity.backlogged_share"), (0.75, 72)
        )

    def test_the_share_is_of_a_units_ticks_which_hold_one_scrape_each(self):
        """A rank server scraped every 2 s whose loop jitters: at 0, 2, 4,
        4.8, 6 and 8 s. The scrapes at 4 and at 4.8 s fall into one tick,
        and the later one counts: 2 requests wait at every scrape but the
        one at 4 s."""
        scrapes = [
            (at, exposition(gauges={VLLM["waiting"][0]: {"": waits}}))
            for at, waits in ((0, 2), (2, 2), (4, 0), (4.8, 2), (6, 2), (8, 2))
        ]
        card = self.capacity([target("prefill-0", "prefill", VLLM, scrapes)])
        # Five ticks with a request waiting, not five of six scrapes.
        self.assertEqual(value(card, "capacity.backlogged_share"), (1.0, 5))
        self.assertIn(
            "share of a unit's ticks at which one or more requests wait on it "
            "(vllm:num_requests_waiting), the mean over the units; a tick is one scrape "
            "interval and holds one scrape of a unit, the later one where two fall into "
            "it; 1 units, 1 prefill scrape targets",
            card.data["capacity"]["backlogged_share"]["source"],
        )

    def test_the_tokens_are_over_the_seconds_between_a_targets_own_scrapes(self):
        """A rank server scraped at 0, 2, 4, 6 and 9 s, 100 tokens computed
        by each scrape: 400 tokens in 9 s, not in the 10 s that five scrape
        intervals of 2 s are."""

        def server(name: str, times: tuple) -> rundir.Target:
            scrapes = [
                (at, exposition(counters={VLLM["prompt"]: {"": 100 * index}}))
                for index, at in enumerate(times)
            ]
            return target(name, "prefill", VLLM, scrapes)

        late = server("prefill-0", (0, 2, 4, 6, 9))
        rate, _ = value(self.capacity([late]), "capacity.computed_tokens_per_s")
        self.assertAlmostEqual(rate, 400 / 9)
        # Beside a server whose 400 tokens come in 8 s: each over its own seconds.
        both = self.capacity([late, server("prefill-1", (0, 2, 4, 6, 8))])
        rate, _ = value(both, "capacity.computed_tokens_per_s")
        self.assertAlmostEqual(rate, 400 / 9 + 400 / 8)

    def test_half_a_request_waiting_is_none(self):
        """A gauge of a half is the mean of a slice in which a request
        waited for a part of it: the unit is not backlogged by it."""
        engines = [self.rank_server("prefill-0", range(10, 41), light=0.5)]
        card = self.capacity(engines)
        share, count = value(card, "capacity.backlogged_share")
        self.assertAlmostEqual(share, 31 / 49)
        self.assertEqual(count, 49)
        self.assertEqual(
            value(card, "capacity.backlogged_tokens_per_s_per_unit"), (50.0, 30)
        )

    def test_an_interval_is_between_two_scrapes_that_follow_each_other(self):
        """A unit backlogged at every scrape computes 100 tokens an interval,
        50 a second."""
        whole = self.capacity([self.rank_server("prefill-0", range(49))])
        self.assertEqual(
            value(whole, "capacity.backlogged_tokens_per_s_per_unit"), (50.0, 48)
        )
        # A scrape without the counters: the two intervals beside it are not
        # read, and the two scrapes around it are no interval.
        gap = self.capacity([self.rank_server("prefill-0", range(49), bare=(20,))])
        self.assertEqual(
            value(gap, "capacity.backlogged_tokens_per_s_per_unit"), (50.0, 46)
        )
        self.assertEqual(value(gap, "capacity.computed_tokens_per_s")[0], 50.0)
        # A scrape without the gauge of waiting requests: nothing says the
        # unit had work at that end of the two intervals beside it.
        blind = self.capacity([self.rank_server("prefill-0", range(49), blind=(20,))])
        self.assertEqual(
            value(blind, "capacity.backlogged_tokens_per_s_per_unit"), (50.0, 46)
        )
        self.assertEqual(value(blind, "capacity.backlogged_share"), (1.0, 48))

    def test_the_seconds_of_an_interval_are_between_its_two_scrapes(self):
        """A backlogged rank server that computes 50 tokens a second, scraped
        at 0, 2, 4 and 6.8 s: 340 tokens in 6.8 s, not in three scrape
        intervals of 2 s."""
        scrapes = [
            (
                at,
                exposition(
                    counters={VLLM["prompt"]: {"": tokens}},
                    gauges={VLLM["waiting"][0]: {"": 2}},
                ),
            )
            for at, tokens in ((0, 0), (2, 100), (4, 200), (6.8, 340))
        ]
        engines = [target("prefill-0", "prefill", VLLM, scrapes)]
        card = self.capacity(engines, MIN_BACKLOGGED_S=6.0)
        rate, intervals = value(card, "capacity.backlogged_tokens_per_s_per_unit")
        self.assertAlmostEqual(rate, 50.0, places=4)
        self.assertEqual(intervals, 3)
        self.assertAlmostEqual(value(card, "capacity.utilization")[0], 1.0, places=6)

    def test_a_unit_that_computes_nothing_with_work_waiting_has_no_rate(self):
        """34 intervals with a request waiting at both ends, no token
        computed in them; 40 tokens in each of the 14 others."""
        engines = [self.rank_server("prefill-0", range(35), working=0)]
        card = self.capacity(engines)
        self.assertEqual(
            value(card, "capacity.computed_tokens_per_s"), (14 * 40 / 96, 49)
        )
        self.assertNotIn("utilization", card.data["capacity"])
        self.assertEqual(
            card.reasons,
            [
                (
                    "capacity.backlogged_tokens_per_s_per_unit, capacity.utilization: every "
                    "unit of a scrape target had a request waiting at both ends of 34 scrape "
                    "intervals, 68 unit-seconds, and no prompt token was computed in them"
                )
            ],
        )

    def test_a_compute_time_of_zero_gives_no_ratio(self):
        card = scorecard.Card()
        card.put("load.queue_s", scorecard.number(3.0, 7, "test"))
        card.put("load.compute_s", scorecard.number(0.0, 7, "test"))
        engines = [self.rank_server("prefill-0", range(0))]
        system.capacity(card, VLLM, engines, "1 prefill scrape targets")
        self.assertNotIn("queue_over_compute", card.data["capacity"])
        self.assertIn("computed_tokens_per_s", card.data["capacity"])

    def test_without_the_counters_over_time_there_are_no_rates(self):
        idle = exposition(gauges={VLLM["waiting"][0]: {"": 0}})
        engine = target("prefill-0", "prefill", VLLM, [(0, idle), (2, idle)])
        card = self.capacity([engine])
        self.assertEqual(list(card.data["capacity"]), ["backlogged_share"])
        self.assertEqual(value(card, "capacity.backlogged_share"), (0.0, 2))
        self.assertEqual(
            card.reasons,
            [
                (
                    "capacity.computed_tokens_per_s, capacity.utilization: needs "
                    "vllm:prefix_cache_queries_total of the pool's engines at two scrapes "
                    "or more"
                )
            ],
        )

    def test_a_prompt_counter_without_its_type_line_is_named(self):
        """A rank server scraped every 2 s that computes 100 prompt tokens
        an interval. The increase of a counter over the window is read of
        the series a `# TYPE` line calls a counter: a file without that line
        has the counter at every scrape and no increase."""

        def server(name: str, typed: bool = True, tokens: int = 100) -> rundir.Target:
            scrapes = []
            for index in range(5):
                text = exposition(
                    counters={VLLM["prompt"]: {"": tokens * index}},
                    gauges={VLLM["waiting"][0]: {"": 0}},
                )
                if not typed:
                    text = text.replace(f"# TYPE {VLLM['prompt']} counter\n", "")
                scrapes.append((2 * index, text))
            return target(name, "prefill", VLLM, scrapes)

        card = self.capacity([server("prefill-0", typed=False)])
        self.assertEqual(list(card.data["capacity"]), ["backlogged_share"])
        why = (
            "capacity.computed_tokens_per_s, capacity.utilization: metrics/{}: no `# TYPE "
            "vllm:prefix_cache_queries_total counter` line in the first and in the last "
            "scrape of the window, without which vllm:prefix_cache_queries_total is not "
            "read as a counter and has no increase over the window: its tokens are not in "
            "what the pool's engines computed"
        )
        self.assertEqual(card.reasons, [why.format("prefill-0")])
        # The same server with the line computed 400 tokens in 8 s.
        typed = self.capacity([server("prefill-0")])
        self.assertEqual(value(typed, "capacity.computed_tokens_per_s"), (50.0, 5))
        self.assertFalse([reason for reason in typed.reasons if "TYPE" in reason])
        # Two servers without the line are named together.
        both = self.capacity(
            [server("prefill-0", typed=False), server("prefill-1", typed=False)]
        )
        self.assertEqual(both.reasons, [why.format("prefill-0, metrics/prefill-1")])
        # Beside a server that has the line the rate is of that server's
        # tokens alone, and the card says whose are not in it.
        mixed = self.capacity([server("prefill-0"), server("prefill-1", typed=False)])
        self.assertEqual(value(mixed, "capacity.computed_tokens_per_s"), (50.0, 5))
        self.assertEqual(mixed.reasons[0], why.format("prefill-1"))
        # A server that has the line and computed nothing is said to have, and
        # one beside it without the line leaves that open.
        idle = self.capacity([server("prefill-0", tokens=0)])
        self.assertEqual(
            idle.reasons,
            [
                (
                    "capacity.computed_tokens_per_s, capacity.utilization: the pool's "
                    "engines computed no prompt token"
                )
            ],
        )
        open_ = self.capacity(
            [server("prefill-0", tokens=0), server("prefill-1", typed=False)]
        )
        self.assertEqual(open_.reasons, [why.format("prefill-1")])
        self.assertEqual(list(open_.data["capacity"]), ["backlogged_share"])
        # A server whose last scrape of the window lacks the counter has no
        # increase either, and not for want of the line.
        late = self.capacity([self.rank_server("prefill-0", range(0), bare=(48,))])
        self.assertNotIn("computed_tokens_per_s", late.data["capacity"])
        self.assertFalse([reason for reason in late.reasons if "TYPE" in reason])

    def test_a_pool_without_the_gauge_of_waiting_requests_has_no_share(self):
        bare = exposition(counters={VLLM["prompt"]: {"": 5}})
        engine = target("prefill-0", "prefill", VLLM, [(0, bare), (2, bare)])
        card = self.capacity([engine])
        self.assertEqual(
            card.reasons[0],
            "capacity.backlogged_share: no vllm:num_requests_waiting of the pool's engines",
        )
        # One of two rank servers without it: the other is not the pool.
        waiting = exposition(gauges={VLLM["waiting"][0]: {"": 3}})
        engines = [
            engine,
            target("prefill-1", "prefill", VLLM, [(0, waiting), (2, waiting)]),
        ]
        card = self.capacity(engines)
        self.assertNotIn("backlogged_share", card.data.get("capacity", {}))
        self.assertEqual(
            card.reasons[0],
            "capacity.backlogged_share: metrics/prefill-0: no vllm:num_requests_waiting in "
            "the window's scrapes, and the share of a part of the pool is not the pool's",
        )

    def test_few_scrapes_of_a_unit_are_named_a_coarse_sample(self):
        engines = [self.rank_server("prefill-0", range(49))]
        card = scorecard.Card()
        system.capacity(card, VLLM, engines, "1 prefill scrape targets", 50)
        self.assertIn(
            "capacity.backlogged_share: 49 scrapes of a unit in the window: a coarse sample",
            card.reasons,
        )
        card = scorecard.Card()
        system.capacity(card, VLLM, engines, "1 prefill scrape targets", 49)
        self.assertEqual(card.reasons, [])


class MisplacedWaitTest(unittest.TestCase):
    def test_a_request_that_waits_beside_an_empty_unit(self):
        """The tiny run's ranks wait (2, 0), (0, 0), (1, 1), (0, 3), (0, 0),
        (4, 0) requests at its six scrapes. Rank 1 runs nothing at the first
        and the last: one of the 2 and one of the 4 waiting there could have
        gone to it at once, and no more than all 6 of them."""
        with tempfile.TemporaryDirectory() as root:
            run = make_run(Path(root))
            path = run / "metrics/prefill-0.prom.gz"
            with gzip.open(path, "rt") as handle:
                head, *scrapes = handle.read().split("# scrape_ts_ms ")
            runs = 'atom:scheduler_requests{dp_rank="1",state="running"} '
            for index in (0, 5):
                self.assertIn(runs + "4\n", scrapes[index])
                scrapes[index] = scrapes[index].replace(runs + "4\n", runs + "0\n")
            with gzip.open(path, "wt") as handle:
                handle.write(head + "".join("# scrape_ts_ms " + s for s in scrapes))
            card = scorecard.analyze(run, ladder=False)
        load = card["load"]
        # A request waits at four of the six scrapes, at two of them beside a
        # rank that runs nothing: both shares are of all six.
        self.assertAlmostEqual(load["queued"]["value"], 4 / 6)
        self.assertAlmostEqual(load["empty_while_waiting"]["value"], 2 / 6)
        # 2 + 2 + 3 + 4 requests wait at the four scrapes that show a queue.
        self.assertAlmostEqual(load["misplaced_wait"]["value"], 2 / 11)
        self.assertAlmostEqual(load["misplaced_wait_bound"]["value"], 6 / 11)
        self.assertEqual(load["misplaced_wait"]["n"], 11)
        self.assertIn("misplaced wait 18.2% to 54.5%", scorecard.render(card, run.name))

    def load(self, engines: list, **config) -> tuple:
        card = scorecard.Card()
        of = f"{len(engines)} prefill scrape targets"
        scorecard.engine_load(card, config, VLLM, engines, of)
        return card.data.get("load", {}), card.reasons

    def figures(self, engines: list, **config) -> tuple:
        """(value, n) of the least and of the most a placement could have spared."""
        load, _ = self.load(engines, **config)
        return tuple(
            (load[key]["value"], load[key]["n"])
            for key in ("misplaced_wait", "misplaced_wait_bound")
        )

    def test_no_more_requests_than_wait_one_for_each_empty_unit_and_no_queue_below_one(
        self,
    ):
        """Three rank servers; requests wait on the first alone, which runs 3."""
        engines = [
            # Half a request, the mean of a slice in which one waited for a
            # part of it, is no queue: the second scrape counts for nothing.
            rank_server(
                "prefill-0",
                [((1, 1, 1), 3), ((0.5, 0, 1), 3), ((2, 2, 2), 3), ((3, 3, 3), 3)],
            ),
            rank_server("prefill-1", [(0, 0), (0, 0), (0, 3), (0, 0)]),
            rank_server("prefill-2", [(0, 0), (0, 0), (0, 3), (0, 0)]),
        ]
        # 1 + 2 + 3 requests wait at the three scrapes with a queue. The one of
        # the first waits beside two empty units: one misplaced request, not two.
        # At the third scrape every unit runs. Of the 3 of the last, two could
        # have gone to the two empty units, and all 3 waited beside them.
        self.assertEqual(self.figures(engines), ((3 / 6, 6), (4 / 6, 6)))
        load, reasons = self.load(engines)
        self.assertEqual((load["queued"]["value"], load["queued"]["n"]), (3 / 4, 4))
        self.assertEqual(load["empty_while_waiting"]["value"], 2 / 4)
        self.assertFalse([r for r in reasons if r.startswith("load.misplaced")])

    def test_the_waiting_requests_of_a_slice_count_by_the_least_they_allow(self):
        """One unit is empty throughout. On the other none waits at two
        samples of a slice and three wait at the third: one request of three
        could have gone to the empty unit, and all three waited beside it.
        The slice's mean of one request beside one empty unit would read as
        all of the waiting lost."""
        sliced = [
            rank_server("prefill-0", [((1, 0, 3), 1)] * 2),
            rank_server("prefill-1", [(0, 0)] * 2),
        ]
        self.assertEqual(self.figures(sliced), ((1 / 3, 2), (1.0, 2)))
        # The same samples scraped as instants, two rounds of them.
        instants = [
            rank_server("prefill-0", [(0, 1), (0, 1), (3, 1)] * 2),
            rank_server("prefill-1", [(0, 0)] * 6),
        ]
        self.assertEqual(self.figures(instants), ((1 / 3, 6), (1.0, 6)))
        # A slice through which the same number waited loses that for certain.
        steady = [
            rank_server("prefill-0", [((2, 2, 2), 1)] * 2),
            rank_server("prefill-1", [(0, 0)] * 2),
        ]
        self.assertEqual(self.figures(steady), ((1 / 2, 4), (1.0, 4)))

    def test_a_unit_that_was_empty_at_an_instant_of_a_slice_counts_for_the_most(self):
        """The idle unit runs a request for a part of every slice: a mean of
        a third. It was not empty through the slice, so nothing is lost for
        certain; it may have been at an instant, so all of it may be."""
        busy = rank_server("prefill-0", [(4, 1)] * 3)
        engines = [busy, rank_server("prefill-1", [(0, (1 / 3, 0, 1))] * 3)]
        self.assertEqual(self.figures(engines), ((0.0, 12), (1.0, 12)))
        # A unit that ran a request through every slice could not have been.
        engines = [busy, rank_server("prefill-1", [(0, (4 / 3, 1, 2))] * 3)]
        self.assertEqual(self.figures(engines), ((0.0, 12), (0.0, 12)))
        # Means alone, as an earlier `doctor scrapes` wrote them: the figure is
        # an estimate, and there is no upper one.
        engines = [busy, rank_server("prefill-1", [(0, 1 / 3), (0, 0), (0, 0)])]
        load, reasons = self.load(engines)
        self.assertEqual(
            (load["misplaced_wait"]["value"], load["misplaced_wait"]["n"]), (2 / 12, 12)
        )
        self.assertIn("an estimate from means", load["misplaced_wait"]["source"])
        self.assertNotIn("misplaced_wait_bound", load)
        self.assertEqual(
            len([r for r in reasons if "the scrapes of prefill-1" in r]), 1
        )

    def test_requests_that_wait_for_a_slot_beside_a_unit_with_free_slots(self):
        """Two units of 128 slots. One runs 128 and has 20 requests waiting
        for a slot; the other has none waiting."""

        def pool(runs: int, other: int) -> list:
            return [
                rank_server("prefill-0", [(20, runs)] * 2),
                rank_server("prefill-1", [(0, other)] * 2),
            ]

        # 98 free slots take all 20; 8 take 8, and all 20 waited beside them.
        self.assertEqual(
            self.figures(pool(128, 30), max_num_seqs="128"), ((1.0, 40), (1.0, 40))
        )
        self.assertEqual(
            self.figures(pool(128, 120), max_num_seqs="128"), ((8 / 20, 40), (1.0, 40))
        )
        # A unit that has a slot free and keeps its requests waiting is in the
        # middle of a step: the other, which runs something, takes none sooner.
        self.assertEqual(
            self.figures(pool(100, 30), max_num_seqs="128"), ((0.0, 40), (0.0, 40))
        )
        # A full unit beside a full one has nowhere to send them.
        self.assertEqual(
            self.figures(pool(128, 128), max_num_seqs="128"), ((0.0, 40), (0.0, 40))
        )
        # Without max_num_seqs nothing says that a unit is full.
        self.assertEqual(self.figures(pool(128, 30)), ((0.0, 40), (0.0, 40)))
        load, _ = self.load(pool(128, 30), max_num_seqs="128")
        self.assertIn(
            "or the requests waiting on a unit that ran 128, one for each free slot of "
            "the units with none waiting, whichever is more",
            load["misplaced_wait"]["source"],
        )

    def test_slots_of_a_slice_count_by_what_held_through_it(self):
        """The full unit ran 128 through the slice and between 18 and 22
        waited on it; the other ran between 100 and 120."""
        engines = [
            rank_server("prefill-0", [((20, 18, 22), (128, 128, 128))] * 2),
            rank_server("prefill-1", [(0, (110, 100, 120))] * 2),
        ]
        # 8 slots were free through the slice, and 18 or more waited for one.
        self.assertEqual(
            self.figures(engines, max_num_seqs="128"), ((8 / 20, 40), (1.0, 40))
        )
        # A unit that was full for a part of the slice only: its requests may
        # have waited for a slot, which is not certain.
        engines[0] = rank_server("prefill-0", [((20, 18, 22), (127, 120, 128))] * 2)
        self.assertEqual(
            self.figures(engines, max_num_seqs="128"), ((0.0, 40), (1.0, 40))
        )

    def test_the_figures_of_slices_enclose_those_of_their_samples(self):
        """Random pools of 2 to 5 units whose scrapes are slices of 1 to 4
        samples. Worked out sample by sample, over the slices with a mean
        queue of one request or more: the least is one request for each
        empty unit, or the requests waiting on a full unit for each free
        slot; the most is all that waited beside an empty unit, else those
        waiting on a full unit beside a free slot. The figures made of the
        slices' mean, lowest and highest sample hold them between them."""
        rng = random.Random(4445)
        pools = equal = 0
        for case in range(400):
            limit = rng.choice([None, 4, 8])
            samples, top = rng.randint(1, 4), limit or 6
            units = [
                [
                    (
                        [rng.choice([0, 0, 0, 1, 2, 5]) for _ in range(samples)],
                        [rng.choice([0, 0, 1, top // 2, top]) for _ in range(samples)],
                    )
                    for _ in range(rng.randint(2, 6))
                ]
                for _ in range(rng.randint(2, 5))
            ]
            slices = min(map(len, units))
            waited = least = most = 0.0
            for at in range(slices):
                pool = [sum(unit[at][0][k] for unit in units) for k in range(samples)]
                if sum(pool) / samples < 1:
                    continue
                for k in range(samples):
                    held = [(unit[at][0][k], unit[at][1][k]) for unit in units]
                    empty = sum(wait == 0 and run == 0 for wait, run in held)
                    spared, beside = min(pool[k], empty), pool[k] if empty else 0
                    if limit:
                        slot = sum(wait for wait, run in held if run >= limit)
                        free = sum(
                            limit - run
                            for wait, run in held
                            if wait == 0 and run < limit
                        )
                        spared = max(spared, min(slot, free))
                        beside = beside if empty else slot if free else 0
                    waited += pool[k] / samples
                    least += spared / samples
                    most += beside / samples
            engines = [
                rank_server(
                    f"prefill-{index}",
                    [
                        tuple(
                            (sum(gauge) / samples, min(gauge), max(gauge))
                            for gauge in unit[at]
                        )
                        for at in range(slices)
                    ],
                )
                for index, unit in enumerate(units)
            ]
            config = {"max_num_seqs": str(limit)} if limit else {}
            load, _ = self.load(engines, **config)
            if not waited:
                self.assertNotIn("misplaced_wait", load, case)
                continue
            pools += 1
            low, high = (
                load[key]["value"] for key in ("misplaced_wait", "misplaced_wait_bound")
            )
            self.assertLessEqual(low, least / waited + 1e-9, case)
            self.assertGreaterEqual(high, most / waited - 1e-9, case)
            self.assertLessEqual(low, high + 1e-9, case)
            if samples == 1:
                # A slice of one sample is an instant: the figures are the samples'.
                self.assertAlmostEqual(low, least / waited, msg=case)
                self.assertAlmostEqual(high, most / waited, msg=case)
                equal += 1
        self.assertGreater(pools, 300)
        self.assertGreater(equal, 50)

    def test_no_queue_at_any_scrape_gives_no_figure(self):
        engines = [
            rank_server("prefill-0", [(0, 1)] * 2),
            rank_server("prefill-1", [(0, 0)] * 2),
        ]
        load, reasons = self.load(engines)
        self.assertEqual(load["queued"]["value"], 0.0)
        self.assertNotIn("misplaced_wait", load)
        self.assertIn(
            "load.misplaced_wait, load.misplaced_wait_bound: no scrape shows a queue, a "
            "request waiting in the pool",
            reasons,
        )

    def test_a_scrape_target_without_a_gauge_is_named_and_its_pool_not_read(self):
        """Three rank servers; the requests queue on the third."""
        queue = [(9, 4)] * 3
        whole = [
            rank_server("prefill-0", [(0, 0)] * 3),
            rank_server("prefill-1", [(0, 0)] * 3),
            rank_server("prefill-2", queue),
        ]
        self.assertEqual(self.figures(whole), ((2 / 9, 27), (1.0, 27)))
        # The third exports neither gauge: the two others are not the pool.
        bare = whole[:2] + [rank_server("prefill-2", [(None, None)] * 3)]
        load, reasons = self.load(bare)
        self.assertEqual(load, {})
        why = "metrics/prefill-2: no {} in the window's scrapes, and the gauge of a part of the pool is not the pool's"
        waiting = why.format("vllm:num_requests_waiting")
        self.assertEqual(
            reasons,
            [
                f"load.waiting_requests: {waiting}",
                f"load.running_requests: {why.format('vllm:num_requests_running')}",
                *(
                    f"load.{key}: {waiting}"
                    for key in (
                        "queued",
                        "idle_while_waiting",
                        "empty_while_waiting",
                        "misplaced_wait",
                        "misplaced_wait_bound",
                        "imbalance_p50",
                        "imbalance_p90",
                    )
                ),
            ],
        )

    def test_a_unit_without_the_running_gauge_is_not_read_as_running_none(self):
        """Three busy rank servers, 6 requests waiting on the first; the
        third does not export its running requests."""
        engines = [
            rank_server("prefill-0", [(6, 4)] * 3),
            rank_server("prefill-1", [(0, 4)] * 3),
            rank_server("prefill-2", [(0, None)] * 3),
        ]
        load, reasons = self.load(engines)
        # What needs the waiting requests alone is read.
        self.assertEqual(
            (load["waiting_requests"]["value"], load["queued"]["value"]), (6.0, 1.0)
        )
        self.assertEqual(load["imbalance_p90"]["value"], 3.0)
        why = (
            "metrics/prefill-2: no vllm:num_requests_running in the window's scrapes, "
            "and the gauge of a part of the pool is not the pool's"
        )
        placed = (
            "idle_while_waiting",
            "empty_while_waiting",
            "misplaced_wait",
            "misplaced_wait_bound",
        )
        for key in ("running_requests", *placed):
            self.assertNotIn(key, load)
            self.assertIn(f"load.{key}: {why}", reasons)
        # No engine of the pool exports it: the same, by the gauge's name.
        engines = [
            rank_server("prefill-0", [(4, None)] * 3),
            rank_server("prefill-1", [(0, None)] * 3),
        ]
        load, reasons = self.load(engines)
        self.assertEqual(load["imbalance_p90"]["value"], 2.0)
        self.assertNotIn("idle_while_waiting", load)
        self.assertIn(
            "load.misplaced_wait: metrics/prefill-0, metrics/prefill-1: no "
            "vllm:num_requests_running in the window's scrapes, and the gauge of a part "
            "of the pool is not the pool's",
            reasons,
        )

    def engine_of_ranks(
        self, ranks: dict, name: str = "prefill-0", label: str = "dp_rank"
    ) -> rundir.Target:
        """One ATOM engine scraped three times, 2 s apart: per DP rank its
        (waiting, running) requests, None for a gauge the rank does not
        report. A rank that is None stands for a series without the rank's
        label, the engine's own."""
        held = {}
        for rank, gauges in ranks.items():
            unit = "" if rank is None else f'{label}="{rank}",'
            for state, sample in zip(("waiting", "running"), gauges):
                if sample is not None:
                    held[f'{{{unit}state="{state}"}}'] = sample
        text = exposition(gauges={ATOM["waiting"][0]: held})
        return target(name, "prefill", ATOM, [(2 * index, text) for index in range(3)])

    def test_a_rank_without_the_running_gauge_is_named_and_not_read_as_running_none(
        self,
    ):
        """One engine of two DP ranks, a single scrape target. 4 requests
        wait on rank 0, which runs 3; rank 1 reports its waiting requests
        and not its running ones."""
        engine = self.engine_of_ranks({0: (4, 3), 1: (0, None)})
        card = scorecard.Card()
        scorecard.engine_load(card, {}, ATOM, [engine], "1 prefill scrape targets")
        load = card.data["load"]
        # What needs the waiting requests alone is read.
        self.assertEqual(
            (load["waiting_requests"]["value"], load["queued"]["value"]), (4.0, 1.0)
        )
        self.assertEqual(load["imbalance_p90"]["value"], 2.0)
        # Rank 1 read as running none would be an empty unit beside the queue:
        # one request of the 4 lost for certain, all 4 at the most. And the
        # running requests of rank 0 alone are not the engine's.
        why = (
            'metrics/prefill-0 (dp_rank 1): no atom:scheduler_requests{state="running"} '
            "in the window's scrapes, and the gauge of a part of the pool is not the "
            "pool's"
        )
        left_out = (
            "running_requests",
            "idle_while_waiting",
            "empty_while_waiting",
            "misplaced_wait",
            "misplaced_wait_bound",
        )
        for key in left_out:
            self.assertNotIn(key, load)
            self.assertIn(f"load.{key}: {why}", card.reasons)
        self.assertEqual(list(load["max_over_mean"]), ["waiting"])
        # The page's series pairs the two gauges tick by tick: no tick has
        # both of every rank, so no bucket has a share of idle scrapes.
        config = {"start": float(T0), "warmup_s": 0.0, "end": float(T0) + 4}
        scorecard.load_series(card, config, ATOM, [engine], [])
        self.assertEqual(card.data["series"]["idle_while_waiting"], [None] * 3)
        # With rank 1's running requests the same scrapes are read: it is empty.
        whole = scorecard.Card()
        engines = [self.engine_of_ranks({0: (4, 3), 1: (0, 0)})]
        scorecard.engine_load(whole, {}, ATOM, engines, "1 prefill scrape targets")
        self.assertFalse([reason for reason in whole.reasons if "running" in reason])
        self.assertEqual(whole.data["load"]["misplaced_wait"]["value"], 0.25)
        self.assertEqual(whole.data["load"]["running_requests"]["value"], 3.0)

    def test_ranks_without_the_running_gauge_are_named_by_the_label_of_their_series(
        self,
    ):
        """An engine of four DP ranks, of which ranks 1 and 3 report their
        waiting requests alone, and one whose series name its two ranks by
        the label `rank`, the first without its running requests."""
        engines = [
            self.engine_of_ranks({0: (4, 3), 1: (0, None), 2: (0, 2), 3: (1, None)}),
            self.engine_of_ranks({0: (0, None), 1: (0, 1)}, "prefill-1", label="rank"),
        ]
        card = scorecard.Card()
        scorecard.engine_load(card, {}, ATOM, engines, "2 prefill scrape targets")
        self.assertNotIn("running_requests", card.data["load"])
        self.assertIn(
            "load.misplaced_wait: metrics/prefill-0 (dp_rank 1, dp_rank 3), "
            'metrics/prefill-1 (rank 0): no atom:scheduler_requests{state="running"} in '
            "the window's scrapes, and the gauge of a part of the pool is not the pool's",
            card.reasons,
        )
        # A unit that no series names by a label is called by its value.
        self.assertEqual(
            scorecard.rank_of(engines[0], ATOM["waiting"], ATOM["unit"], ""),
            'unit ""',
        )
        # Beside an engine that reports no running requests at all, that
        # engine is what the card names.
        engines.append(self.engine_of_ranks({0: (0, None)}, "prefill-2"))
        card = scorecard.Card()
        scorecard.engine_load(card, {}, ATOM, engines, "3 prefill scrape targets")
        self.assertIn(
            "load.running_requests: metrics/prefill-2: no "
            'atom:scheduler_requests{state="running"} in the window\'s scrapes, and the '
            "gauge of a part of the pool is not the pool's",
            card.reasons,
        )

    def test_running_requests_of_an_engine_as_a_whole_are_not_a_rank_without_them(
        self,
    ):
        """An engine that reports the waiting requests of its two DP ranks
        and its running requests in one series without the rank's label:
        the running requests are the engine's, and no rank lacks them."""
        engine = self.engine_of_ranks({0: (4, None), 1: (0, None), None: (None, 5)})
        card = scorecard.Card()
        scorecard.engine_load(card, {}, ATOM, [engine], "1 prefill scrape targets")
        load = card.data["load"]
        self.assertEqual(load["running_requests"]["value"], 5.0)
        # Which rank runs them is not known: nothing is set beside the queue.
        self.assertNotIn("misplaced_wait", load)
        self.assertIn(
            'load.misplaced_wait: needs atom:scheduler_requests{state="running"} of the '
            "units at two or more of the scrapes that have their "
            'atom:scheduler_requests{state=~"waiting|waiting_kv"}',
            card.reasons,
        )

    def test_fewer_units_in_the_scrapes_than_config_names(self):
        engines = [
            rank_server("prefill-0", [(6, 4)] * 3),
            rank_server("prefill-1", [(0, 0)] * 3),
        ]
        named = "http://p:1 http://p:2"
        self.assertEqual(self.figures(engines, units=named), ((1 / 6, 18), (1.0, 18)))
        load, reasons = self.load(engines, units=named + ", http://p:3")
        self.assertEqual(load, {})
        self.assertIn(
            "load.misplaced_wait: the scrapes hold vllm:num_requests_waiting of 2 units "
            "and config.md names 3: the gauge of a part of the pool is not the pool's",
            reasons,
        )

    def test_one_unit_has_nothing_to_set_beside_it(self):
        load, reasons = self.load([rank_server("prefill-0", [(6, 4)] * 3)])
        self.assertEqual(sorted(load), ["running_requests", "waiting_requests"])
        self.assertEqual(
            reasons,
            [
                f"load.{key}: needs vllm:num_requests_waiting of two or more units over time"
                for key in (
                    "queued",
                    "idle_while_waiting",
                    "empty_while_waiting",
                    "misplaced_wait",
                    "misplaced_wait_bound",
                    "imbalance_p50",
                    "imbalance_p90",
                )
            ],
        )


class AtomWaitingTest(unittest.TestCase):
    """An ATOM engine counts a request that waits for KV from elsewhere (a
    load from a shared store, a prefill's hand-over) as `waiting_kv`, and not
    as `waiting`."""

    def engine(self, ranks: dict) -> rundir.Target:
        """One engine scraped 120 times, 2 s apart: per DP rank its requests
        in the states (waiting, waiting_kv, running)."""
        held = {
            f'{{dp_rank="{rank}",state="{state}"}}': sample
            for rank, states in ranks.items()
            for state, sample in zip(("waiting", "waiting_kv", "running"), states)
        }
        text = exposition(gauges={ATOM["waiting"][0]: held})
        scrapes = [(2 * index, text) for index in range(120)]
        return target("prefill-0", "prefill", ATOM, scrapes)

    def test_a_request_waiting_for_its_kv_waits(self):
        """Rank 0 has nothing in `waiting` and 6 requests in `waiting_kv`,
        rank 1 has one of each. Read by `waiting` alone, rank 0 would be a
        unit without a queue beside rank 1's."""
        engine = self.engine({0: (0, 6, 2), 1: (1, 1, 2)})
        card = scorecard.Card()
        scorecard.engine_load(card, {}, ATOM, [engine], "1 prefill scrape targets")
        load = card.data["load"]
        self.assertEqual(load["waiting_requests"]["value"], 8.0)
        self.assertEqual(load["running_requests"]["value"], 4.0)
        self.assertEqual(load["idle_while_waiting"]["value"], 0.0)
        self.assertEqual(load["misplaced_wait"]["value"], 0.0)
        self.assertIn("waiting|waiting_kv", scorecard.named(ATOM["waiting"]))

    def test_the_backlogged_share_counts_both_states(self):
        engine = self.engine({0: (0, 6, 2), 1: (0, 0, 2)})
        waiting = scorecard.ticks([engine], ATOM["waiting"], ATOM["unit"], keyed=True)
        row = next(iter(waiting.values()))
        self.assertEqual(sorted(row.values()), [0.0, 6.0])
        # The running requests are their own state, and none of the waiting.
        running = scorecard.ticks([engine], ATOM["running"], ATOM["unit"], keyed=True)
        self.assertEqual(sorted(next(iter(running.values())).values()), [2.0, 2.0])

    def test_a_label_matched_by_one_value_is_matched_as_before(self):
        from doctor import metrics

        labels = {"state": "waiting_kv", "dp_rank": "0"}
        self.assertTrue(metrics.fits(labels, {"state": ("waiting", "waiting_kv")}))
        self.assertFalse(metrics.fits(labels, {"state": "waiting"}))
        self.assertTrue(metrics.fits(labels, {"state": "waiting_kv", "dp_rank": "0"}))
        self.assertTrue(metrics.fits(labels, {}))


class UnitsInStepTest(unittest.TestCase):
    """The DP ranks of an ATOM engine run their batches in one step: what a
    scrape shows beside a rank without a queue is a number of that run."""

    def load(self, backend: str | None, engines: list) -> scorecard.Card:
        card = scorecard.Card()
        config = {"backend": backend} if backend else {}
        scorecard.engine_load(card, config, ATOM, engines, "prefill scrape targets")
        return card

    def ranks(self, name: str, ranks: dict) -> rundir.Target:
        held = {
            f'{{dp_rank="{rank}",state="{state}"}}': sample
            for rank, states in ranks.items()
            for state, sample in zip(("waiting", "running"), states)
        }
        text = exposition(gauges={ATOM["waiting"][0]: held})
        return target(name, "prefill", ATOM, [(2 * i, text) for i in range(3)])

    def test_ranks_of_one_atom_engine_are_named(self):
        card = self.load("atom", [self.ranks("prefill-0", {0: (4, 3), 1: (0, 0)})])
        load = card.data["load"]
        self.assertEqual(
            (load["units_in_step"]["value"], load["units_in_step"]["n"]), (2, 1)
        )
        # The numbers stay on the card, for the run they are of.
        self.assertEqual(load["empty_while_waiting"]["value"], 1.0)
        note = [r for r in card.reasons if r.endswith(scorecard.IN_STEP_NOTE)]
        self.assertEqual(len(note), 1)
        for key in scorecard.PLACED:
            self.assertIn(f"load.{key}", note[0])

    def test_engines_of_one_rank_each_and_other_backends_are_not(self):
        apart = [
            self.ranks("prefill-0", {0: (4, 3)}),
            self.ranks("prefill-1", {0: (0, 0)}),
        ]
        together = [self.ranks("prefill-0", {0: (4, 3), 1: (0, 0)})]
        for backend, engines in (
            ("atom", apart),
            ("mocker", together),
            (None, together),
        ):
            card = self.load(backend, engines)
            self.assertNotIn("units_in_step", card.data["load"], backend)
            self.assertFalse([r for r in card.reasons if "step" in r], backend)
            self.assertEqual(card.data["load"]["empty_while_waiting"]["value"], 1.0)


class PipelineComputeTest(unittest.TestCase):
    """The stages of a pipeline each record their time on a request, and
    work on its chunks at the same time."""

    def engine(self, stages: list, queue: float, ttft: float | None, requests=10):
        """Two scrapes between which `requests` requests passed: the mean
        compute time of each stage, the engine's mean queue time and its own
        mean time to first token (None: it records none)."""
        means = {
            (ATOM["compute"], f'{{pp_rank="{i}"}}'): m for i, m in enumerate(stages)
        }
        means[(ATOM["queue"], "")] = queue
        if ttft is not None:
            means[(ATOM["ttft"], "")] = ttft
        first, last = {}, {}
        for (name, labels), mean in means.items():
            first.setdefault(name, {})[labels] = (1.0, 5)
            last.setdefault(name, {})[labels] = (1.0 + requests * mean, 5 + requests)
        scrapes = [(0, exposition(histograms=first)), (2, exposition(histograms=last))]
        return target("prefill-0", "prefill", ATOM, scrapes)

    def times(self, engine, ttft: float) -> scorecard.Card:
        card = scorecard.Card()
        client = (ttft, 10, "bench/requests.jsonl")
        scorecard.engine_times(card, ATOM, [engine], client, "1 prefill scrape targets")
        return card

    def test_one_stage_is_its_mean(self):
        card = self.times(self.engine([0.7], 0.9, 2.0), 2.5)
        self.assertAlmostEqual(card.get("load.compute_s"), 0.7)
        self.assertAlmostEqual(card.get("controllable_share"), 0.64)
        self.assertEqual(card.reasons, [])

    def test_stages_that_overlap_take_the_engines_own_time_to_first_token(self):
        """Eight stages of 0.9 s each on a request add up to 7.2 s, more than
        the 4.5 s the engine itself takes to the first token: the compute is
        4.5 s less the 1.9 s of queue."""
        card = self.times(self.engine([0.9] * 8, 1.9, 4.5), 5.0)
        self.assertAlmostEqual(card.get("load.compute_s"), 2.6)
        self.assertAlmostEqual(card.get("controllable_share"), 0.9)
        source = card.data["load"]["compute_s"]["source"]
        self.assertIn("together (7.200 s) is the most", source)
        self.assertIn("longest stage's (0.900 s) the least", source)
        self.assertEqual(card.reasons, [])

    def test_the_time_is_kept_between_the_two_ends(self):
        # The engine's time to first token less its queue is under one stage's mean.
        low = self.times(self.engine([0.9, 0.5], 1.9, 2.0), 5.0)
        self.assertAlmostEqual(low.get("load.compute_s"), 0.9)
        # Stages that follow each other: no more than their means together.
        high = self.times(self.engine([0.9, 0.5], 0.1, 4.0), 5.0)
        self.assertAlmostEqual(high.get("load.compute_s"), 1.4)

    def test_without_the_engines_time_to_first_token_the_ends_are_named(self):
        card = self.times(self.engine([0.9] * 8, 1.9, None), 5.0)
        self.assertNotIn("compute_s", card.data["load"])
        self.assertNotIn("controllable_share", card.data)
        self.assertAlmostEqual(card.get("load.queue_share"), 0.38)
        self.assertEqual(len(card.reasons), 1)
        self.assertTrue(
            card.reasons[0].startswith("load.compute_s, controllable_share: ")
        )
        self.assertIn("with the queue that is 56% to 182%", card.reasons[0])
        self.assertTrue(card.ok)

    def test_a_time_to_first_token_of_other_requests_does_not_stand_in(self):
        """The engine records its time to first token for 4 of 10 requests."""
        engine = self.engine([0.9] * 8, 1.9, 4.5)
        few = self.engine([0.9] * 8, 1.9, 4.5, requests=4)
        for (metric, text), grown in few.increase.items():
            if metric.startswith(ATOM["ttft"]):
                engine.increase[(metric, text)] = grown
        card = self.times(engine, 5.0)
        self.assertNotIn("controllable_share", card.data)
        self.assertIn("4 samples of atom:time_to_first_token_seconds", card.reasons[0])

    def test_a_share_above_the_whole_is_left_out_and_named(self):
        """One stage: 3 s of queue and 4 s of compute against a time to first
        token of 5 s are not of the same requests."""
        card = self.times(self.engine([4.0], 3.0, 8.0), 5.0)
        self.assertAlmostEqual(card.get("load.compute_s"), 4.0)
        self.assertNotIn("controllable_share", card.data)
        self.assertEqual(len(card.reasons), 1)
        self.assertTrue(card.reasons[0].startswith("controllable_share: "))
        self.assertIn("are 140% of the mean time to first token", card.reasons[0])

    def test_the_path_of_a_pipeline_has_nothing_left_over(self):
        card = scorecard.Card()
        engine = self.engine([0.9] * 8, 1.9, 4.5)
        client = (5.0, 10, "bench/requests.jsonl")
        system.path(card, {"backend": "atom"}, ATOM, [engine], [], client)
        self.assertAlmostEqual(card.get("path.engine_ttft_s"), 4.5)
        self.assertNotIn("engine_other_s", card.data["path"])
        self.assertTrue(
            [r for r in card.reasons if r.startswith("path.engine_other_s: ")]
        )


class RegularPoolTest(unittest.TestCase):
    def test_a_pool_that_decodes_itself_is_its_own_decode_side(self):
        with tempfile.TemporaryDirectory() as root:
            run = make_run(Path(root), router=False, route=False)
            scraped = run / "metrics/prefill-0.prom.gz"
            scraped.rename(run / "metrics/regular-0.prom.gz")
            card = scorecard.analyze(run, ladder=False)
        self.assertEqual(card["run"]["pool"], "regular")
        # The two ranks run 3 and 4 requests at every scrape.
        self.assertEqual(card["decode"]["batch"]["value"], 3.5)
        self.assertAlmostEqual(card["decode"]["batch_max_over_min"]["value"], 4 / 3)
        self.assertNotIn("reused_in_place", card["decode"])
        # 20 s of forward over the ranks' 100 steps of the window.
        self.assertAlmostEqual(card["decode"]["step_ms"]["value"], 200.0)
        # The running requests of such a pool are in prefill too: nothing is
        # made of the batch as the requests a unit decodes at once.
        self.assertEqual(
            [r for r in card["validity"]["reasons"] if r.startswith("decode")],
            [
                (
                    "decode.token_interval_ms, decode.step_fit: the pool decodes itself: "
                    "atom:scheduler_requests counts its requests in prefill as well as in "
                    "decode, so the batch is not the requests a unit decodes at once"
                )
            ],
        )
        self.assertIn("in prefill or in decode", card["decode"]["batch"]["source"])
        self.assertIn("its prefill forwards too", card["decode"]["step_ms"]["source"])

    def test_a_regular_engine_whose_running_requests_are_half_in_prefill(self):
        """20 requests run on a vLLM engine, of which 10 decode at a token
        every 10 ms each: 1,000 tokens a second. The batch over the output
        would read 20 ms between two tokens of a request."""
        scrapes = [
            (
                2 * index,
                exposition(
                    counters={VLLM["output"]: {"": 2000 * index}},
                    gauges={VLLM["running"][0]: {"": 20}},
                    histograms={VLLM["step"]: {"": (20.0 * index, 2000 * index)}},
                ),
            )
            for index in range(31)
        ]
        engine = target("regular-0", "regular", VLLM, scrapes)
        card = scorecard.Card()
        system.decode(card, VLLM, [engine], "1 regular scrape targets", True)
        decode = card.data["decode"]
        self.assertEqual(
            {key: node["value"] for key, node in decode.items()},
            {"batch": 20.0, "output_tokens_per_s_per_unit": 1000.0, "step_ms": 10.0},
        )
        # As a decode engine of a P/D pool the same scrapes give the interval.
        card = scorecard.Card()
        system.decode(card, VLLM, [engine], "1 decode scrape targets", False)
        self.assertEqual(card.data["decode"]["token_interval_ms"]["value"], 20.0)


class PathTest(unittest.TestCase):
    def engine(self, name: str, role: str, names: dict, means: dict) -> rundir.Target:
        """Two scrapes between which ten requests passed, each stage with the
        given mean in seconds."""
        first = {
            names[key]: {'{pp_rank="0"}' if key == "compute" else "": (1.0, 5)}
            for key in means
        }
        last = {
            names[key]: {
                '{pp_rank="0"}' if key == "compute" else "": (1.0 + 10 * mean, 15)
            }
            for key, mean in means.items()
        }
        scrapes = [(0, exposition(histograms=first)), (2, exposition(histograms=last))]
        return target(name, role, names, scrapes)

    def path(self, backend: str, engines: list, decoders: list, **config) -> dict:
        card = scorecard.Card()
        names = scorecard.ENGINES[backend]
        ttft = (2.56, 10, "bench/requests.jsonl")
        system.path(card, {"backend": backend} | config, names, engines, decoders, ttft)
        found = {k: round(v["value"], 9) for k, v in card.data.get("path", {}).items()}
        return found | {"reasons": card.reasons}

    def vllm(self) -> tuple:
        prefill = {"ttft": 2.0, "render": 0.3, "queue": 0.9, "compute": 0.7}
        decode = {"ttft": 2.5, "render": 0.2, "queue": 2.1, "compute": 0.05}
        return (
            [self.engine("prefill-0", "prefill", VLLM, prefill)],
            [self.engine("decode-0", "decode", VLLM, decode)],
        )

    def test_a_decode_request_sent_with_the_prefill_request(self):
        """vLLM: the decode engine has the request while the prefill engine
        works, so its rendering and queue overlap the prefill engine's 2.0 s."""
        self.assertEqual(
            self.path("vllm", *self.vllm()),
            {
                "engine_ttft_s": 2.0,
                "render_s": 0.3,
                "engine_other_s": 0.1,
                "decode_ttft_s": 2.5,
                "decode_render_s": 0.2,
                "decode_queue_s": 2.1,
                "decode_compute_s": 0.05,
                "handover_s": 0.3,
                "decode_first_s": 0.2,
                "outside_engines_s": 0.06,
                "reasons": [],
            },
        )

    def test_stages_that_overlap_say_how_the_decode_request_is_sent(self):
        """The same run read as if the decode request were sent after the
        prefill engine's answer: the stages add up to more than the time to
        first token, and the two numbers that hang on the order are left out."""
        found = self.path("vllm", *self.vllm(), pd_dispatch="after_prefill")
        self.assertNotIn("handover_s", found)
        self.assertNotIn("outside_engines_s", found)
        self.assertEqual(found["engine_ttft_s"], 2.0)
        self.assertEqual(
            found["reasons"],
            [
                (
                    "path.handover_s, path.outside_engines_s: negative (2.300 s and -1.940 s): "
                    "the stages do not follow each other as pd_dispatch: after_prefill has it; "
                    "set pd_dispatch in config.md where the other order applies. A decode "
                    "request that is sent while the prefill engine computes is neither order, "
                    "and has no hand-over figure"
                )
            ],
        )
        found = self.path("vllm", *self.vllm(), pd_dispatch="sometimes")
        self.assertEqual(
            found["reasons"],
            [
                "path.handover_s: pd_dispatch is sometimes: neither together nor after_prefill"
            ],
        )

    def test_stages_may_overlap_by_a_twentieth_of_the_time_to_first_token(self):
        """Of 2.56 s that is 0.128 s. The decode engines admit the request
        0.12 s, then 0.13 s, before the prefill engine's 2.0 s are over."""
        prefill = {"ttft": 2.0, "render": 0.3, "queue": 0.9, "compute": 0.7}

        def found(queue: float) -> dict:
            decode = {"ttft": 2.5, "render": 0.2, "queue": queue, "compute": 0.05}
            return self.path(
                "vllm",
                [self.engine("prefill-0", "prefill", VLLM, prefill)],
                [self.engine("decode-0", "decode", VLLM, decode)],
            )

        within = found(1.68)
        self.assertEqual(within["reasons"], [])
        self.assertEqual(within["handover_s"], -0.12)
        self.assertEqual(within["decode_first_s"], 0.62)
        self.assertEqual(within["outside_engines_s"], 0.06)
        beyond = found(1.67)
        self.assertNotIn("handover_s", beyond)
        self.assertNotIn("outside_engines_s", beyond)
        self.assertIn("negative (-0.130 s and 0.060 s)", beyond["reasons"][0])

    def test_engines_without_their_own_time_to_first_token(self):
        means = {"queue": 0.9, "compute": 0.7}
        http = (
            ": an ATOM engine records it for the requests it answers over HTTP, not "
            "over the gRPC link, and not for a prefill that hands over early"
        )
        virtual = ": the mocker's virtual workers export none"
        for backend, names, why in (
            ("vllm", VLLM, ""),
            ("atom", ATOM, http),
            ("mocker", ATOM, virtual),
        ):
            found = self.path(
                backend, [self.engine("prefill-0", "prefill", names, means)], []
            )
            series = names["ttft"]
            self.assertEqual(
                found, {"reasons": [f"path: no {series} of the pool's engines{why}"]}
            )

    def test_a_decode_request_sent_after_the_prefill_engines_answer(self):
        """ATOM: the decode engine's time to first token starts when the
        prefill engine has answered; it renders nothing."""
        prefill = [
            self.engine(
                "prefill-0",
                "prefill",
                ATOM,
                {"ttft": 0.4, "queue": 0.15, "compute": 0.2},
            )
        ]
        decode = [self.engine("decode-0", "decode", ATOM, {"ttft": 0.2, "queue": 0.1})]
        # The mocker's virtual workers hand over as ATOM's engines do.
        for backend in ("atom", "mocker"):
            found = self.path(backend, prefill, decode)
            self.assertEqual(found["reasons"], [])
            self.assertEqual(found["engine_other_s"], 0.05)
            self.assertEqual(found["handover_s"], 0.1)
            self.assertEqual(found["decode_first_s"], 0.1)
            self.assertEqual(found["outside_engines_s"], 1.96)
            self.assertNotIn("render_s", found)

    def test_a_pool_that_decodes_itself_and_one_without_decode_scrapes(self):
        means = {"ttft": 2.0, "queue": 0.9, "compute": 0.7}
        found = self.path(
            "vllm", [self.engine("regular-0", "regular", VLLM, means)], []
        )
        self.assertEqual(found["outside_engines_s"], 0.56)
        self.assertEqual(found["engine_other_s"], 0.4)
        self.assertNotIn("handover_s", found)
        self.assertEqual(found["reasons"], [])
        found = self.path(
            "vllm", [self.engine("prefill-0", "prefill", VLLM, means)], []
        )
        self.assertNotIn("outside_engines_s", found)
        self.assertEqual(
            found["reasons"],
            [
                (
                    "path.handover_s: the decode engines' time to first token and queue time "
                    "are not in metrics/"
                )
            ],
        )


class DecodeTest(unittest.TestCase):
    def decoder(
        self, batch, count: int = 41, name: str = "decode-0", falls: int | None = None
    ) -> rundir.Target:
        """A vLLM decode server of two engines scraped every 2 s for 80 s
        (`count` scrapes). Engine 1 decodes two requests more than engine 0;
        a step takes 10 ms + 0.5 ms a request of the mean batch; each engine
        puts out 700 tokens an interval, and reuses 400 of every 1,000 prompt
        tokens. From the scrape `falls` on the step histogram's sum is 5 s
        lower, as after a sample of negative time."""
        spent, scrapes = 0.0, []
        for index in range(count):
            both = [f'{{engine="{engine}"}}' for engine in (0, 1)]
            held = batch(index)
            seen = spent - (5.0 if falls is not None and index >= falls else 0.0)
            scrapes.append(
                (
                    2 * index,
                    exposition(
                        counters={
                            VLLM["output"]: {e: 700 * index for e in both},
                            VLLM["prompt"]: {e: 1000 * index for e in both},
                            VLLM["gpu"]: {e: 400 * index for e in both},
                            VLLM["lower"]: {e: 600 * index for e in both},
                        },
                        gauges={VLLM["running"][0]: {both[0]: held, both[1]: held + 2}},
                        histograms={
                            VLLM["step"]: {e: (seen, 100 * index) for e in both}
                        },
                    ),
                )
            )
            spent += 100 * (0.010 + 0.0005 * (held + 1))
        return target(name, "decode", VLLM, scrapes)

    def fit(self, decoder: rundir.Target, names: dict = VLLM) -> tuple:
        """The fit's three numbers, how many buckets they are of, and what was left out."""
        card = scorecard.Card()
        system.decode(card, names, [decoder], "1 decode scrape targets", False)
        found = card.data["decode"].get("step_fit", {})
        return (
            {k: round(v["value"], 6) for k, v in found.items()},
            {v["n"] for v in found.values()},
            card.reasons,
        )

    def test_a_window_of_many_scrapes_is_fitted_over_buckets_of_several(self):
        """121 scrapes: three scrape intervals to a bucket, 40 buckets."""
        decoder = self.decoder(lambda index: 10 + 2 * (index % 5), count=121)
        fit, buckets, reasons = self.fit(decoder)
        self.assertEqual(fit, {"intercept_ms": 10.0, "per_request_ms": 0.5, "r2": 1.0})
        self.assertEqual((buckets, reasons), ({40}, []))
        card = scorecard.Card()
        system.decode(card, VLLM, [decoder], "1 decode scrape targets", False)
        self.assertIn(
            "over 40 buckets of 3 scrape intervals",
            card.data["decode"]["step_fit"]["r2"]["source"],
        )

    def test_the_stages_of_a_pipeline_add_up_in_the_fit_as_in_the_step(self):
        """An ATOM decode rank whose model runs in two pipeline stages, each
        forward 5 ms + 0.1 ms a request of the batch: a step of 10 ms + 0.2 ms
        a request. The batch goes 10, 20, 30, 40, 50 in turn."""
        spent, scrapes = 0.0, []
        stages = [f'{{dp_rank="0",pp_rank="{stage}",tp_rank="0"}}' for stage in (0, 1)]
        for index in range(41):
            batch = 10 + 10 * (index % 5)
            scrapes.append(
                (
                    2 * index,
                    exposition(
                        gauges={
                            ATOM["running"][0]: {'{dp_rank="0",state="running"}': batch}
                        },
                        histograms={
                            ATOM["step"]: {s: (spent, 100 * index) for s in stages}
                        },
                    ),
                )
            )
            spent += 100 * (0.005 + 0.0001 * batch)
        decoder = target("decode-0", "decode", ATOM, scrapes)
        fit, buckets, reasons = self.fit(decoder, ATOM)
        self.assertEqual(reasons, [])
        self.assertEqual(fit, {"intercept_ms": 10.0, "per_request_ms": 0.2, "r2": 1.0})
        self.assertEqual(buckets, {40})
        card = scorecard.Card()
        system.decode(card, ATOM, [decoder], "1 decode scrape targets", False)
        # The batch averages 30 over the 40 intervals: 8 ms a stage.
        self.assertAlmostEqual(card.data["decode"]["step_ms"]["value"], 16.0)

    def test_a_bucket_whose_step_time_falls_gives_no_point(self):
        decoder = self.decoder(lambda index: 10 + 2 * (index % 5), falls=20)
        fit, buckets, reasons = self.fit(decoder)
        self.assertEqual(fit, {"intercept_ms": 10.0, "per_request_ms": 0.5, "r2": 1.0})
        self.assertEqual((buckets, reasons), ({39}, []))

    def test_the_fit_asks_for_ten_buckets(self):
        def cut(scrapes: int) -> rundir.Target:
            decoder = self.decoder(lambda index: 10 + 2 * (index % 5))
            decoder.times, decoder.gauges = (
                decoder.times[:scrapes],
                decoder.gauges[:scrapes],
            )
            return decoder

        fit, buckets, reasons = self.fit(cut(11))
        self.assertEqual(fit, {"intercept_ms": 10.0, "per_request_ms": 0.5, "r2": 1.0})
        self.assertEqual((buckets, reasons), ({10}, []))
        fit, _, reasons = self.fit(cut(10))
        self.assertEqual(fit, {})
        self.assertEqual(
            reasons, ["decode.step_fit: 9 buckets of the window have a step time"]
        )

    def test_the_fit_asks_for_a_batch_that_varies_by_a_fifth_of_its_mean(self):
        """Twelve buckets whose batch is 9, 10 and 11 in turn vary by 2 of
        a mean of 10; 9.1, 10 and 10.9 vary by 1.8."""
        wide = self.decoder(lambda index: 8 + index % 3, count=13)
        fit, buckets, reasons = self.fit(wide)
        self.assertEqual(fit, {"intercept_ms": 10.0, "per_request_ms": 0.5, "r2": 1.0})
        self.assertEqual((buckets, reasons), ({12}, []))
        narrow = self.decoder(lambda index: (8.1, 9, 9.9)[index % 3], count=13)
        fit, _, reasons = self.fit(narrow)
        self.assertEqual(fit, {})
        self.assertEqual(
            reasons,
            [
                (
                    "decode.step_fit: the batch stays between 9.1 and 10.9 over the window: "
                    "too narrow to fit the step to it"
                )
            ],
        )

    def test_a_unit_that_decodes_nothing_gives_no_spread_of_the_batch(self):
        card = scorecard.Card()
        idle = self.decoder(lambda _: 0)
        system.decode(card, VLLM, [idle], "1 decode scrape targets", False)
        # One engine holds nothing, the other two requests.
        self.assertEqual(card.data["decode"]["batch"]["value"], 1.0)
        self.assertNotIn("batch_max_over_min", card.data["decode"])

    def test_the_output_is_over_each_targets_own_seconds(self):
        """Two decode servers, one scraped for 80 s and one for 40 s: 700
        tokens an engine and interval on both."""
        steady = self.decoder(lambda _: 10)
        short = self.decoder(lambda _: 10, count=21, name="decode-1")
        card = scorecard.Card()
        system.decode(card, VLLM, [steady, short], "2 decode scrape targets", False)
        # 2 x 700 x (40 + 20) tokens over the mean of 80 s and 40 s, on 4 units.
        rate = card.data["decode"]["output_tokens_per_s_per_unit"]
        self.assertEqual((rate["value"], rate["n"]), (350.0, 84000))

    def test_what_an_atom_decode_engine_loaded_is_not_in_its_counters(self):
        """ATOM counts the reuse from a lower tier, not what a prefill engine
        handed over: 400 of every 1,000 prompt tokens in place, none loaded
        from a lower tier, and the rest handed over, which nothing counts."""
        scrapes = [
            (
                2 * index,
                exposition(
                    counters={
                        ATOM["prompt"]: {"": 1000 * index},
                        ATOM["gpu"]: {"": 400 * index},
                        ATOM["lower"]: {"": 0},
                    },
                    gauges={ATOM["running"][0]: {'{dp_rank="0",state="running"}': 4}},
                ),
            )
            for index in range(5)
        ]
        decoder = target("decode-0", "decode", ATOM, scrapes)
        card = scorecard.Card()
        system.decode(card, ATOM, [decoder], "1 decode scrape targets", False)
        self.assertEqual(card.data["decode"]["reused_in_place"]["value"], 0.4)
        self.assertNotIn("loaded", card.data["decode"])
        self.assertEqual(
            card.reasons,
            [
                (
                    "decode.loaded: atom:prefix_cache_offload_tokens_total counts what the "
                    "engines reuse from a lower tier, not the KV the prefill engines hand "
                    "over: what the decode engines loaded is not known"
                )
            ],
        )

    def test_the_batch_the_output_and_the_step(self):
        card = scorecard.Card()
        decoder = self.decoder(lambda index: 10 + 2 * (index % 5))
        system.decode(card, VLLM, [decoder], "1 decode scrape targets", False)
        self.assertEqual(card.reasons, [])
        decode = {k: v for k, v in card.data["decode"].items() if k != "step_fit"}
        found = {k: round(v["value"], 6) for k, v in decode.items()}
        # Engine 0 holds 10, 12, 14, 16, 18 in turn over 41 scrapes, engine 1 two more.
        low = (8 * 70 + 10) / 41
        self.assertEqual(
            found,
            {
                "batch": round(low + 1, 6),
                "batch_max_over_min": round((low + 2) / low, 6),
                "output_tokens_per_s_per_unit": 350.0,
                "token_interval_ms": round(1000 * (low + 1) / 350, 6),
                "step_ms": 17.5,
                "reused_in_place": 0.4,
                "loaded": 0.6,
            },
        )
        fit = {
            k: round(v["value"], 6) for k, v in card.data["decode"]["step_fit"].items()
        }
        self.assertEqual(fit, {"intercept_ms": 10.0, "per_request_ms": 0.5, "r2": 1.0})
        self.assertEqual(card.data["decode"]["step_fit"]["r2"]["n"], 40)

    def test_a_batch_that_does_not_vary_gives_no_fit(self):
        card = scorecard.Card()
        system.decode(card, VLLM, [self.decoder(lambda _: 10)], "1 decode", False)
        self.assertNotIn("step_fit", card.data["decode"])
        self.assertEqual(
            card.reasons,
            [
                (
                    "decode.step_fit: the batch stays between 11.0 and 11.0 over the window: "
                    "too narrow to fit the step to it"
                )
            ],
        )

    def test_a_window_of_few_buckets_gives_no_fit(self):
        card = scorecard.Card()
        decoder = self.decoder(lambda index: 10 + 2 * (index % 5))
        decoder.times, decoder.gauges = decoder.times[:6], decoder.gauges[:6]
        system.decode(card, VLLM, [decoder], "1 decode scrape targets", False)
        self.assertNotIn("step_fit", card.data["decode"])
        self.assertEqual(
            card.reasons, ["decode.step_fit: 5 buckets of the window have a step time"]
        )

    def test_a_pool_that_decodes_itself_gives_its_reuse_once(self):
        """The reuse of a regular pool's engines is the card's L5."""
        card = scorecard.Card()
        decoder = self.decoder(lambda index: 10 + 2 * (index % 5))
        system.decode(card, VLLM, [decoder], "1 regular scrape targets", True)
        self.assertNotIn("reused_in_place", card.data["decode"])
        self.assertIn("batch", card.data["decode"])

    def test_no_gauge_of_running_requests(self):
        card = scorecard.Card()
        bare = exposition(counters={VLLM["output"]: {"": 1}})
        decoder = target("decode-0", "decode", VLLM, [(0, bare), (2, bare)])
        system.decode(card, VLLM, [decoder], "1 decode scrape targets", False)
        self.assertEqual(
            card.reasons,
            ["decode: no vllm:num_requests_running of the decode engines"],
        )


class SaturationTest(unittest.TestCase):
    def verdict(self, **numbers) -> str:
        card = scorecard.Card()
        base = {
            "controllable_share": 0.6,
            "cache.L0": 0.97,
            "cache.L1": 0.97,
            "cache.L2": 0.97,
            "cache.L3": 0.969,
            "cache.L5": 0.969,
            "load.idle_while_waiting": 0.5,
            "load.queued": 0.8,
            "load.misplaced_wait": 0.01,
            "load.misplaced_wait_bound": 0.04,
            "load.imbalance_p90": 1.3,
            "capacity.backlogged_share": 0.5,
        }
        changed = {k.replace("__", "."): v for k, v in numbers.items()}
        for path, number in (base | changed).items():
            if number is not None:
                card.put(path, scorecard.number(number, 1, "test"))
        return scorecard.verdict(card)

    def test_the_load_side_goes_by_what_a_unit_could_have_taken_at_once(self):
        gap = "L2 - L3 is 0.10 points"
        # Half the scrapes show a unit without waiting requests, yet no more
        # than 4% of the waiting could have been taken by a unit at once.
        self.assertEqual(
            self.verdict(),
            f"routing is close to the reference: {gap} and misplaced wait 1.0% to 4.0%, "
            "imbalance P90 1.30; the remaining margin is on the system side",
        )
        # 30% lost for certain.
        self.assertEqual(
            self.verdict(load__misplaced_wait=0.3, load__misplaced_wait_bound=0.5),
            f"affinity is too strong or the load view is stale: {gap}, but misplaced wait "
            "30.0% to 50.0%, imbalance P90 1.30; look at the load term, updates from engine "
            "progress and charging at selection",
        )
        # 4% lost for certain and up to 30% that may have been: neither.
        self.assertEqual(
            self.verdict(load__misplaced_wait_bound=0.3),
            f"no verdict on the load side: {gap}, but misplaced wait 1.0% to 30.0%, "
            "imbalance P90 1.30; what a placement could have spared lies on both sides of "
            "10% of the waiting",
        )
        # The line itself: lost above it, not gained at or below it.
        at = self.verdict(load__misplaced_wait=0.1, load__misplaced_wait_bound=0.1)
        self.assertTrue(at.startswith("routing is close to the reference"), at)
        over = self.verdict(load__misplaced_wait=0.1, load__misplaced_wait_bound=0.11)
        self.assertTrue(over.startswith("no verdict on the load side"), over)
        lost = self.verdict(load__misplaced_wait=0.101, load__misplaced_wait_bound=0.11)
        self.assertTrue(lost.startswith("affinity is too strong"), lost)

    def test_the_spread_of_the_queues_alone_calls_no_load_uneven(self):
        """Three requests waiting on three of eight busy units read 8 / 3."""
        self.assertEqual(
            self.verdict(
                load__misplaced_wait=0.0,
                load__misplaced_wait_bound=0.0,
                load__imbalance_p90=8 / 3,
            ),
            "routing is close to the reference: L2 - L3 is 0.10 points and misplaced wait "
            "0.0% to 0.0%, imbalance P90 2.67; the remaining margin is on the system side",
        )
        # A bound under half a point is not printed as none.
        self.assertIn(
            "misplaced wait 0.1% to 0.4%",
            self.verdict(
                load__misplaced_wait=0.0012, load__misplaced_wait_bound=0.0043
            ),
        )

    def test_a_load_side_that_is_not_known_gives_no_verdict_on_it(self):
        gap = "L2 - L3 is 0.10 points"
        # Scrape files of means alone: an estimate, and no upper figure.
        self.assertEqual(
            self.verdict(load__misplaced_wait_bound=None),
            f"no verdict on the load side: {gap}, but misplaced wait 1.0% by the means of "
            "the scrape intervals, with no upper figure, imbalance P90 1.30",
        )
        # Neither figure: one unit, a gauge that is missing. The share of scrapes
        # with an idle unit, which is 50% here, does not stand in.
        self.assertEqual(
            self.verdict(load__misplaced_wait=None, load__misplaced_wait_bound=None),
            f"no verdict on the load side: {gap}, but the misplaced wait is unknown, "
            "imbalance P90 1.30",
        )
        # No request waiting at any scrape is a load that has nothing to place.
        self.assertEqual(
            self.verdict(
                load__misplaced_wait=None,
                load__misplaced_wait_bound=None,
                load__imbalance_p90=None,
                load__queued=0.0,
            ),
            f"routing is close to the reference: {gap} and no request waits in the pool "
            "at any scrape; the remaining margin is on the system side",
        )

    def test_a_saturated_pool_is_said_to_be(self):
        full = "the pool is saturated: a request waits on its units at 98% of their scrapes, so the queue is capacity"
        self.assertIn("routing is close", self.verdict(capacity__backlogged_share=0.89))
        self.assertEqual(
            self.verdict(capacity__backlogged_share=0.98),
            f"{full}: L2 - L3 is 0.10 points and misplaced wait 1.0% to 4.0%, imbalance P90 "
            "1.30; add prefill capacity, or spare prefill work (cache.headroom is what the "
            "reference placement would spare, the replay's model gap included)",
        )
        # At the line a pool is saturated.
        at = self.verdict(capacity__backlogged_share=0.9)
        self.assertTrue(at.startswith("the pool is saturated: a request waits"), at)
        self.assertIn("at 90% of their scrapes", at)
        self.assertEqual(
            self.verdict(
                capacity__backlogged_share=0.98,
                load__misplaced_wait=0.2,
                load__misplaced_wait_bound=0.3,
            ),
            f"{full}, and its queues are uneven: L2 - L3 is 0.10 points, misplaced wait "
            "20.0% to 30.0%, imbalance P90 1.30; the load term moves who waits, more "
            "prefill capacity or less prefill work moves how long",
        )
        # A saturated pool whose load side is not settled is saturated first.
        self.assertTrue(
            self.verdict(
                capacity__backlogged_share=0.98, load__misplaced_wait_bound=0.3
            ).startswith(
                f"{full}: L2 - L3 is 0.10 points and misplaced wait 1.0% to 30.0%"
            )
        )
        # The cache side is asked first, and a saturated pool is named after it.
        weak = self.verdict(
            capacity__backlogged_share=0.98, cache__L3=0.95, cache__L5=0.95
        )
        self.assertTrue(weak.startswith("affinity is too weak"), weak)
        tiers = {"cache__L2_gpu": 0.967, "cache__L5_gpu": 0.67}
        loaded = self.verdict(capacity__backlogged_share=0.98, **tiers)
        self.assertTrue(loaded.startswith("the reading hangs on what a load costs"))
        self.assertTrue(
            loaded.endswith(f"affinity is too weak in the device tier; {full}"), loaded
        )
        self.assertTrue(
            self.verdict(**tiers).endswith("affinity is too weak in the device tier")
        )
        self.assertEqual(scorecard.thresholds()["saturated_backlogged_share"], 0.9)

    def test_a_pool_whose_backlog_is_not_known_is_not_read_as_unsaturated(self):
        unknown = (
            "; whether the pool is saturated is unknown (no capacity.backlogged_share)"
        )
        self.assertEqual(
            self.verdict(capacity__backlogged_share=None),
            "routing is close to the reference: L2 - L3 is 0.10 points and misplaced wait "
            f"1.0% to 4.0%, imbalance P90 1.30{unknown}",
        )
        lost = {"load__misplaced_wait": 0.3, "load__misplaced_wait_bound": 0.5}
        for numbers, start in (
            (lost, "affinity is too strong or the load view is stale: "),
            ({"load__misplaced_wait_bound": 0.3}, "no verdict on the load side: "),
            (
                {"cache__L2_gpu": 0.967, "cache__L5_gpu": 0.67},
                "the reading hangs on what a load costs: ",
            ),
        ):
            said = self.verdict(capacity__backlogged_share=None, **numbers)
            self.assertTrue(said.startswith(start), said)
            self.assertTrue(said.endswith(unknown), said)
            self.assertNotIn("unknown", self.verdict(**numbers))


class LoadVerdictTest(unittest.TestCase):
    """The load side of the verdict from run directories: rank servers whose
    requests share nothing, so that the cache side has no finding."""

    GAP = "L2 - L5 (routing loss and model gap together, no L3) is 0.00 points"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def card(self, name: str, servers: list, **config) -> dict:
        held = {f"prefill-{index}": scrapes for index, scrapes in enumerate(servers)}
        return scorecard.analyze(
            make_flat_run(self.root / name, held, **config), jobs=1
        )

    def test_three_requests_waiting_on_three_of_eight_busy_units(self):
        """As even as three requests can be, and no unit is empty: max /
        mean reads 8 / 3, and a placement has nothing to spare."""
        servers = [[(1 if unit < 3 else 0, 5)] * 61 for unit in range(8)]
        card = self.card("spread", servers)
        self.assertTrue(card["validity"]["ok"], card["validity"]["reasons"])
        self.assertAlmostEqual(card["load"]["imbalance_p90"]["value"], 8 / 3)
        self.assertEqual(
            card["verdict"],
            f"routing is close to the reference: {self.GAP} and misplaced wait 0.0% to "
            "0.0%, imbalance P90 2.67; the remaining margin is on the system side",
        )

    def test_a_unit_that_is_empty_two_scrapes_of_three_beside_a_queue(self):
        """Four requests wait on one server. The other runs a request at
        every third scrape and nothing between."""
        queue = [(4, 1)] * 61
        instants = [(0, 1 if scrape % 3 == 0 else 0) for scrape in range(61)]
        card = self.card("instants", [queue, instants])
        # Empty at 40 of the 61 scrapes: one request of the 4 for certain.
        self.assertAlmostEqual(card["load"]["misplaced_wait"]["value"], 40 / 244)
        self.assertAlmostEqual(card["load"]["misplaced_wait_bound"]["value"], 160 / 244)
        self.assertEqual(
            card["verdict"],
            f"affinity is too strong or the load view is stale: {self.GAP}, but misplaced "
            "wait 16.4% to 65.6%, imbalance P90 2.00; look at the load term, updates from "
            "engine progress and charging at selection",
        )
        # The two figures that give this verdict are of 61 scrapes, fewer than
        # the 100 below which the card calls the gauges a coarse sample.
        self.assertIn(
            "load.queued, load.idle_while_waiting, load.misplaced_wait, "
            "load.misplaced_wait_bound, load.imbalance: 61 scrapes of the gauges in the "
            "window: a coarse sample",
            card["validity"]["reasons"],
        )
        # The same server as slices of three such samples: not empty through
        # any slice, empty at an instant of every one.
        sliced = self.card("sliced", [queue, [(0, (1 / 3, 0, 1))] * 61])
        self.assertEqual(
            sliced["verdict"],
            f"no verdict on the load side: {self.GAP}, but misplaced wait 0.0% to 100.0%, "
            "imbalance P90 2.00; what a placement could have spared lies on both sides of "
            "10% of the waiting",
        )
        # And as the means of those slices alone.
        means = self.card("means", [queue, [(0, 1 / 3)] * 61])
        self.assertEqual(
            means["verdict"],
            f"no verdict on the load side: {self.GAP}, but misplaced wait 0.0% by the "
            "means of the scrape intervals, with no upper figure, imbalance P90 2.00",
        )

    def test_engines_that_do_not_export_their_running_requests(self):
        card = self.card("blind", [[(4, None)] * 61, [(0, None)] * 61])
        self.assertTrue(card["validity"]["ok"], card["validity"]["reasons"])
        self.assertEqual(
            card["verdict"],
            f"no verdict on the load side: {self.GAP}, but the misplaced wait is unknown, "
            "imbalance P90 2.00",
        )

    def test_a_pool_at_its_slots_beside_free_ones(self):
        servers = [[(20, 128)] * 61, [(0, 30)] * 61]
        card = self.card("slots", servers, max_num_seqs="128")
        self.assertEqual(
            card["verdict"],
            f"affinity is too strong or the load view is stale: {self.GAP}, but misplaced "
            "wait 100.0% to 100.0%, imbalance P90 2.00; look at the load term, updates from "
            "engine progress and charging at selection",
        )

    def test_a_pool_with_a_request_waiting_on_every_unit(self):
        card = self.card("full", [[(50, 8)] * 61] * 4)
        self.assertEqual(card["capacity"]["backlogged_share"]["value"], 1.0)
        self.assertEqual(
            card["verdict"],
            "the pool is saturated: a request waits on its units at 100% of their scrapes, "
            f"so the queue is capacity: {self.GAP} and misplaced wait 0.0% to 0.0%, "
            "imbalance P90 1.00; add prefill capacity, or spare prefill work "
            "(cache.headroom is what the reference placement would spare, the replay's "
            "model gap included)",
        )

    def test_the_scrapes_with_a_queue_are_of_those_that_have_both_gauges(self):
        """A server that exports its running requests at its first 30
        scrapes only: the load numbers are of those 30. Four requests wait
        on the other server at its scrapes 0 to 9 and 40 to 60: at 10 of the
        30, not at the 31 of all 61."""
        queue = [(4 if at < 10 or at >= 40 else 0, 1) for at in range(61)]
        other = [(0, 1 if at < 30 else None) for at in range(61)]
        load = self.card("half", [queue, other])["load"]
        self.assertEqual(load["queued"]["n"], 30)
        self.assertAlmostEqual(load["queued"]["value"], 10 / 30)
        # The 40 requests that waited at those 10 scrapes, beside a busy unit.
        self.assertEqual(load["misplaced_wait"]["n"], 40)
        self.assertEqual(load["misplaced_wait_bound"]["value"], 0.0)

    def test_a_server_without_its_gauges_leaves_both_sides_open(self):
        servers = [[(0, 0)] * 61, [(0, 0)] * 61, [(None, None)] * 61]
        card = self.card("part", servers)
        self.assertTrue(card["validity"]["ok"], card["validity"]["reasons"])
        self.assertEqual(
            card["verdict"],
            f"no verdict on the load side: {self.GAP}, but the misplaced wait is unknown; "
            "whether the pool is saturated is unknown (no capacity.backlogged_share)",
        )


if __name__ == "__main__":
    unittest.main()
