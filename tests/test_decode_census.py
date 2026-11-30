# SPDX-License-Identifier: MIT
"""The P/D decode census (log-only): per-second forwards, dummies, Running vs
scheduled; off on every other engine."""

import logging
from types import SimpleNamespace

from conftest import MockConfig

from atom.model_engine.scheduler import DecodeCensus, Scheduler


def test_census_logs_a_window(caplog):
    c = DecodeCensus()
    full = (SimpleNamespace(total_seqs_num=8), {})
    c.note(8, full)
    c.note(8, None)  # a dummy: nothing of this rank's
    c.note(9, full)  # one Running request left out
    c.t0 -= DecodeCensus.WINDOW_S
    with caplog.at_level(logging.INFO, logger="atom"):
        c.note(8, full)
    line = [r.getMessage() for r in caplog.records if "decode census" in r.getMessage()]
    assert line and "4 forwards" in line[0] and "1 dummy" in line[0]
    assert "2 forwards left a Running request out" in line[0]
    assert c.forwards == 0  # window reset


def test_census_is_off_without_a_pd_consumer():
    assert Scheduler(MockConfig())._decode_census is None
