# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_PP_ADAPTIVE_BUDGET: what a pass of a pipeline may take follows the queue."""

import pytest
from conftest import MockConfig

from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import Sequence

CAP = 2048


@pytest.fixture
def make(monkeypatch):
    def make(spec="64,4", **overrides):
        monkeypatch.setenv("ATOM_PP_ADAPTIVE_BUDGET", spec)
        config = {
            "num_kvcache_blocks": 12000,
            "max_num_seqs": 64,
            "max_model_len": 4096,
            "max_num_batched_tokens": CAP,
            "pipeline_parallel_size": 2,
            "enable_chunked_prefill": True,
        }
        clock = [100.0]
        monkeypatch.setattr(
            "atom.model_engine.pp_budget.time.monotonic", lambda: clock[0]
        )
        return Scheduler(MockConfig(**{**config, **overrides})), clock

    return make


def ask(sched, tokens, count=1, **attrs):
    for _ in range(count):
        seq = Sequence(list(range(tokens)), 4)
        vars(seq).update(attrs)
        sched.add(seq)


def taken(sched):
    return sched.schedule()[0].total_tokens_num_prefill


def test_a_pass_takes_its_share_of_what_is_expected(make):
    """One request: a full pass expected before any admission, then its own 1,000; a
    quarter of that a pass, rounded up. Forty of them: full passes."""
    sched, _ = make()
    ask(sched, 1000)
    assert [taken(sched), taken(sched)] == [512, 256]
    ask(sched, 1000, count=40)
    assert CAP - 64 < taken(sched) <= CAP  # the last chunk ends on the grid


def test_only_what_is_left_to_prefill_counts(make):
    """Not the running decodes, and of a prompt with a prefix hit only the rest."""
    sched, clock = make(enable_prefix_caching=True)
    ask(sched, 1000)
    while not sched.running or sched.running[0].is_partial_prefill:
        sched.schedule()
    sched.block_manager.hash_blocks(sched.running[0], 1000, start_tokens=0)
    sched.running[0].append_token(7)
    clock[0] += 10
    ask(sched, 1000)
    assert taken(sched) < 64
    assert sched.pass_budget.new_tokens == pytest.approx(0.8 * 1000 + 0.2 * 4)
    assert sched.pass_budget.tokens(sched, CAP) == 256  # a quarter of one request's 801


def test_the_expected_need_falls_over_a_second_not_at_once(make):
    sched, clock = make()
    sched.pass_budget.new_tokens = 64
    ask(sched, 64, count=16)
    budgets = [sched.pass_budget.tokens(sched, CAP)]
    sched.waiting.clear()
    for passed in (0, 1, 10):  # 16 requests of 64, 16 / e, none: at least `lo`
        clock[0] += passed
        budgets.append(sched.pass_budget.tokens(sched, CAP))
    assert budgets == [256, 256, 128, sched.pass_budget.lo]


def test_a_request_that_prefills_whole_gets_a_full_pass(make):
    """Also behind another: a budget below its length would never let it in."""
    sched, _ = make("64,16")
    ask(sched, 1000)
    assert sched.pass_budget.tokens(sched, CAP) == 128
    ask(sched, 1000, multimodal_data={"pixel_values": 1})
    assert taken(sched) == 2000


def test_the_least_budget_moves_every_prompt_on(make):
    """DeepSeek-V4.1's last forward takes up to 128 rows below where it resumes."""
    sched, _ = make("1,1000", min_final_prefill_rows=128, pool_entries={"state": 8})
    ask(sched, 1000, has_per_req_cache=True)
    for _ in range(9):
        sched.schedule()
    assert sched.running and not sched.running[0].is_partial_prefill


@pytest.mark.parametrize(
    "config", [{"pipeline_parallel_size": 1}, {"enable_chunked_prefill": False}]
)
def test_it_is_off_without_a_pipeline_or_chunks(make, config):
    sched, _ = make("anything", **config)
    assert sched.pass_budget is None


@pytest.mark.parametrize("spec", ["8192", "8192,0", "a,b", "-1,8"])
def test_a_malformed_value_is_refused(make, spec):
    with pytest.raises(ValueError, match="ATOM_PP_ADAPTIVE_BUDGET"):
        make(spec)
