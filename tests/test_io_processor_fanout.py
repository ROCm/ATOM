# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Unit tests for InputOutputProcessor.preprocess_fanout (SamplingParams.n>1).

These tests bypass ``__init__`` because the real processor needs a full
engine config, a loaded tokenizer, and mamba-detection helpers. We only
need to exercise ``preprocess_fanout`` / ``preprocess`` here — both of
those touch just ``self.tokenizer.encode``, ``self.block_size``, and a
handful of instance attributes, which we wire up by hand.
"""

from itertools import count
from unittest.mock import MagicMock

import pytest
from aiter_stub import stubbed_aiter

from atom.model_engine.segment_tokenizer import PrefixEncoding
from atom.model_engine.sequence import Sequence
from atom.sampling_params import SamplingParams

# ``atom.model_engine.llm_engine`` imports aiter through CoreManager on real
# installs. Stub aiter for the import only: a module left stubbed in
# ``sys.modules`` would be the one every later test file imports.
with stubbed_aiter():
    from atom.model_engine.llm_engine import InputOutputProcessor


@pytest.fixture(autouse=True)
def _reset_sequence_counter():
    Sequence.counter = count()
    yield
    Sequence.counter = count()


def _make_processor() -> InputOutputProcessor:
    proc = InputOutputProcessor.__new__(InputOutputProcessor)
    proc.config = MagicMock()
    proc.config.enable_rapidserve = False
    proc.config.kv_transfer_config = None
    proc.config.speculative_config = None
    tokenizer = MagicMock()
    tokenizer.encode = MagicMock(side_effect=lambda s, **_: list(range(len(s))))
    proc.tokenizer = tokenizer
    proc.block_size = 4
    proc.requests = {}
    proc.has_per_req_cache = False
    proc.num_speculative_tokens = 0
    proc.uses_mrope = False
    return proc


class TestPreprocessSingle:
    def test_returns_single_sequence(self):
        proc = _make_processor()
        seq = proc.preprocess("hello", SamplingParams(n=1))
        assert isinstance(seq, Sequence)
        assert seq.needs_independent_noise is False
        assert seq.sibling_index == 0
        assert seq.parent_request_id is None

    def test_rejects_n_greater_than_one(self):
        proc = _make_processor()
        with pytest.raises(ValueError, match="preprocess_fanout"):
            proc.preprocess("hello", SamplingParams(n=3, temperature=0.8))


class TestPreprocessFanout:
    def test_n_one_returns_list_of_one(self):
        proc = _make_processor()
        seqs = proc.preprocess_fanout("hello", SamplingParams(n=1))
        assert len(seqs) == 1
        assert seqs[0].needs_independent_noise is False

    def test_n_greater_than_one_fans_out(self):
        proc = _make_processor()
        sp = SamplingParams(n=4, temperature=0.8)
        seqs = proc.preprocess_fanout("hello", sp, parent_request_id="chatcmpl-abc")
        assert len(seqs) == 4
        assert [s.sibling_index for s in seqs] == [0, 1, 2, 3]
        # Every sibling must request independent noise so the sampler
        # produces diverse outputs across siblings.
        assert all(s.needs_independent_noise for s in seqs)
        assert all(s.parent_request_id == "chatcmpl-abc" for s in seqs)

    def test_fanout_seq_ids_are_unique(self):
        proc = _make_processor()
        seqs = proc.preprocess_fanout("hello", SamplingParams(n=3, temperature=0.8))
        assert len({s.id for s in seqs}) == 3

    def test_fanout_registers_every_sibling_in_requests(self):
        proc = _make_processor()
        seqs = proc.preprocess_fanout("hello", SamplingParams(n=3, temperature=0.8))
        for s in seqs:
            assert s.id in proc.requests

    def test_fanout_shares_prompt_tokens(self):
        proc = _make_processor()
        seqs = proc.preprocess_fanout("hello", SamplingParams(n=2, temperature=0.8))
        assert seqs[0].token_ids == seqs[1].token_ids
        # Mutations on one sibling must not leak to the others (Sequence
        # copies the input token list internally).
        seqs[0].append_token(999)
        assert seqs[1].token_ids != seqs[0].token_ids

    def test_fanout_routes_per_sibling_callbacks(self):
        proc = _make_processor()
        callbacks = [MagicMock() for _ in range(3)]
        seqs = proc.preprocess_fanout(
            "hello",
            SamplingParams(n=3, temperature=0.8),
            stream_callbacks=callbacks,
        )
        for i, seq in enumerate(seqs):
            assert seq.stream_callback is callbacks[i]

    def test_fanout_stream_callbacks_length_mismatch_raises(self):
        proc = _make_processor()
        with pytest.raises(ValueError, match="stream_callbacks length"):
            proc.preprocess_fanout(
                "hello",
                SamplingParams(n=3, temperature=0.8),
                stream_callbacks=[MagicMock(), MagicMock()],
            )

    def test_fanout_falls_back_to_scalar_callback(self):
        proc = _make_processor()
        cb = MagicMock()
        seqs = proc.preprocess_fanout(
            "hello",
            SamplingParams(n=2, temperature=0.8),
            stream_callback=cb,
        )
        assert all(s.stream_callback is cb for s in seqs)


class TestCallerAssignedIds:
    """The Session assigns its seqs' ids; 0 is one of them."""

    def test_preprocess_takes_the_caller_s_id(self):
        proc = _make_processor()
        for seq_id in (0, 7):
            seq = proc.preprocess("hello", SamplingParams(n=1), seq_id=seq_id)
            assert seq.id == seq_id and proc.requests[seq_id] is seq
        assert next(Sequence.counter) == 0  # no id was drawn

    def test_fanout_takes_one_caller_id_per_sibling(self):
        proc = _make_processor()
        sp = SamplingParams(n=2, temperature=0.8)
        seqs = proc.preprocess_fanout("hello", sp, seq_ids=[0, 5])
        assert [s.id for s in seqs] == [0, 5]
        with pytest.raises(ValueError, match="seq_ids length 1 does not match n=2"):
            proc.preprocess_fanout("hello", sp, seq_ids=[9])


class TestStopTokenSequences:
    """Stops given as ids (gRPC's Generate) reach the seq through `preprocess`."""

    def test_given_ids_are_the_stops_and_the_stop_strings_are_not_encoded(self):
        proc = _make_processor()
        sp = SamplingParams(stop_strings=["xy"])
        seq = proc.preprocess([1, 2, 3], sp, stop_token_sequences=[[7, 8], []])
        assert [list(s) for s in seq.stop_token_sequences] == [[7, 8]]
        proc.tokenizer.encode.assert_not_called()

    def test_without_ids_the_stop_strings_are_encoded(self):
        proc = _make_processor()
        seq = proc.preprocess([1, 2, 3], SamplingParams(stop_strings=["xy", "z"]))
        assert [list(s) for s in seq.stop_token_sequences] == [[0, 1], [0]]


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("rapidserve", [False, True])
@pytest.mark.parametrize("logprobs", [False, True])
def test_rapidserve_logprob_admission(n, rapidserve, logprobs):
    proc = _make_processor()
    proc.config.enable_rapidserve = rapidserve
    params = SamplingParams(n=n, logprobs=logprobs)
    if rapidserve and logprobs:
        with pytest.raises(ValueError, match="RapidServe"):
            proc.preprocess_fanout("hello", params)
        proc.tokenizer.encode.assert_not_called()
        assert not proc.requests
    else:
        seqs = proc.preprocess_fanout("hello", params)
        assert len(seqs) == n
        assert all(s.return_logprobs == logprobs for s in seqs)


@pytest.mark.parametrize("configured", [False, True])
def test_pd_logprobs_rejected_before_tokenization(configured):
    proc = _make_processor()
    if configured:
        proc.config.kv_transfer_config = object()
    kwargs = {} if configured else {"kv_transfer_params": {"remote": True}}
    with pytest.raises(ValueError, match="P/D"):
        proc.preprocess_fanout("hello", SamplingParams(logprobs=True), **kwargs)
    proc.tokenizer.encode.assert_not_called()
    assert not proc.requests


@pytest.mark.parametrize(
    "prompt",
    ["", [], PrefixEncoding([], None)],
    ids=["text", "token_ids", "prefix_encoding"],
)
@pytest.mark.parametrize("n", [1, 2])
def test_a_prompt_of_no_tokens_is_refused(prompt, n):
    proc = _make_processor()
    with pytest.raises(ValueError, match="The decoder prompt cannot be empty"):
        proc.preprocess_fanout(prompt, SamplingParams(n=n, temperature=0.8))
    assert not proc.requests


def test_an_empty_text_that_encodes_to_bos_runs():
    proc = _make_processor()
    proc.tokenizer.encode = MagicMock(return_value=[1])
    seq = proc.preprocess("", SamplingParams())
    assert list(seq.prompt_token_ids) == [1]
