# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`--max-num-state-seqs`: the per-request state pools are sized apart from the
sequences the engine admits (`Config.state_pool_seqs`), never below them."""

import pytest

from atom.model_engine.arg_utils import EngineArgs
from atom.utils.arg_parser import FlexibleArgumentParser
from tests.test_draft_kv_dtype import _llama


@pytest.mark.parametrize("state_seqs, sized_for", [(None, 24), (24, 24), (512, 512)])
def test_the_state_pools_are_sized_for(monkeypatch, state_seqs, sized_for):
    config = _llama(monkeypatch, max_num_seqs=24, max_num_state_seqs=state_seqs)
    assert config.max_num_seqs == 24
    assert config.state_pool_seqs == sized_for


@pytest.mark.parametrize("state_seqs", [-1, 0, 23])
def test_fewer_state_slots_than_sequences_are_refused(monkeypatch, state_seqs):
    with pytest.raises(ValueError, match="at least the 24 sequences"):
        _llama(monkeypatch, max_num_seqs=24, max_num_state_seqs=state_seqs)


def test_a_prefill_process_that_admits_more_is_refused(monkeypatch):
    """RapidServe's prefill process allocates the pool and runs with
    `disagg_prefill_max_num_seqs` in place of `max_num_seqs`."""
    sizes = {"max_num_seqs": 24, "max_num_state_seqs": 32}
    _llama(monkeypatch, **sizes, disagg_prefill_max_num_seqs=32)
    with pytest.raises(ValueError, match="at least the 33 sequences"):
        _llama(monkeypatch, **sizes, disagg_prefill_max_num_seqs=33)


@pytest.mark.parametrize(
    "argv, expected",
    [([], (512, None)), (["--max-num-seqs=24", "--max-num-state-seqs=96"], (24, 96))],
)
def test_the_flag_reaches_the_engine(argv, expected):
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    kwargs = EngineArgs.from_cli_args(parser.parse_args(argv))._get_engine_kwargs()
    assert (kwargs["max_num_seqs"], kwargs["max_num_state_seqs"]) == expected
