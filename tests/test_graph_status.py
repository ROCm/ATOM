# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""An engine learns from its runners whether they serve with their graphs (after a
resume, which records them again) and says so in its metrics."""

import queue

from aiter_stub import stubbed_aiter
from conftest import MockConfig

from atom.model_engine.collective_rpc import UTILITY_MANAGED_RUNNER_METHODS, RpcResult
from atom.model_engine.engine_utility import EngineUtilityHandler
from atom.model_engine.scheduler import Scheduler

with stubbed_aiter():
    from atom.metrics.exporter import PrometheusExporter  # noqa: F401


class _Runners:
    def __init__(self, status):
        self.status, self.asked = status, []

    def utility_rpc(self, method, payload, timeout):
        self.asked.append(method)
        value = self.status if method == "graph_status" else True
        return [RpcResult(payload.request_id, 0, value=value)]


def _handler(status):
    runners = _Runners(status)
    handler = EngineUtilityHandler(
        runners,
        queue.Queue(),
        label="test",
        scheduler=Scheduler(MockConfig(num_kvcache_blocks=8)),
    )
    return handler, runners


def test_the_status_methods_are_ones_only_the_engine_may_drive():
    assert {"graph_status", "degrade_graphs"} <= UTILITY_MANAGED_RUNNER_METHODS


def test_a_resume_asks_the_runners_and_the_metrics_say_the_engine_is_degraded():
    handler, runners = _handler("RuntimeError('capture faulted')")

    handler._handle_resume_memory({"tags": ["kv_cache"]})

    assert runners.asked == ["resume_memory", "graph_status"]
    assert "capture faulted" in handler.graphs_failed
    assert handler.collect_metrics()["graphs_degraded"] == 1


def test_a_later_resume_that_recorded_them_clears_it():
    handler, runners = _handler(None)
    handler.graphs_failed = "RuntimeError('capture faulted')"

    handler._handle_resume_memory({"tags": ["kv_cache"]})

    assert handler.graphs_failed is None
    assert handler.collect_metrics()["graphs_degraded"] == 0


def test_a_resume_of_the_weights_alone_records_no_graphs_and_asks_nothing():
    handler, runners = _handler("x")

    handler._handle_resume_memory({"tags": ["weights"]})

    assert runners.asked == ["resume_memory"] and handler.graphs_failed is None


def test_a_runner_that_cannot_be_asked_counts_as_degraded():
    handler, _ = _handler(None)
    handler.runner_mgr = type(
        "Broken", (), {"utility_rpc": lambda *a, **k: (_ for _ in ()).throw(OSError("gone"))}
    )()

    handler.ask_graph_status()

    assert "gone" in handler.graphs_failed
