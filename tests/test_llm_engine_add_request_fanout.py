# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""`add_request` and `SamplingParams.n > 1`.

`InputOutputProcessor.preprocess` returns one Sequence and rejects n > 1,
pointing the caller at `preprocess_fanout` -- its own guard says so.
`add_request` called `preprocess` anyway, so every offline n > 1 request
raised `ValueError` before a token was generated. Only the n == 1 path works
today, which is why nothing caught it.

The guard under test is the production method, attached unbound: a stand-in
that re-implemented "raise above n = 1" could not tell us whether the real one
still does.
"""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from atom.model_engine.llm_engine import InputOutputProcessor, LLMEngine
from atom.sampling_params import SamplingParams


class _IOProcessorDouble:
    """The real `preprocess`, over a `preprocess_fanout` that records calls."""

    preprocess = InputOutputProcessor.preprocess

    def __init__(self):
        self.fanout_calls = []
        self._next_id = 0

    def preprocess_fanout(self, prompt_or_tokens, sampling_params, **kwargs):
        self.fanout_calls.append((prompt_or_tokens, sampling_params, kwargs))
        n = max(1, int(getattr(sampling_params, "n", 1)))
        siblings = []
        for choice_index in range(n):
            # Ids ascend in creation order, as a real `Sequence`'s do: that is
            # the only reason `generate`'s sort comes out prompt-major.
            siblings.append(
                SimpleNamespace(
                    id=self._next_id,
                    prompt=prompt_or_tokens,
                    choice_index=choice_index,
                )
            )
            self._next_id += 1
        return siblings


def _engine():
    io = _IOProcessorDouble()
    submitted = []
    engine = SimpleNamespace(
        io_processor=io,
        core_mgr=SimpleNamespace(add_request=submitted.append),
        config=SimpleNamespace(speculative_config=None),
    )
    return engine, io, submitted


def test_n_greater_than_one_reaches_the_scheduler():
    engine, _io, submitted = _engine()

    LLMEngine.add_request(engine, ["hello"], SamplingParams(n=3))

    assert [seq.choice_index for seq in submitted[0]] == [0, 1, 2]


def test_n_equals_one_is_unchanged():
    engine, _io, submitted = _engine()

    LLMEngine.add_request(engine, ["hello"], SamplingParams(n=1))

    assert len(submitted[0]) == 1


def test_text_only_block_drafter_refuses_multimodal_in_input_processor():
    io = SimpleNamespace(
        speculative_config=SimpleNamespace(
            block_drafter_profile=SimpleNamespace(text_only=True)
        ),
    )
    io.config = io

    with pytest.raises(ValueError, match="text-only"):
        InputOutputProcessor.preprocess_fanout(
            io,
            [1, 2, 3],
            SamplingParams(),
            multimodal_data={"image": object()},
        )


def test_text_only_block_drafter_refuses_remote_prefill_media_handoff():
    io = SimpleNamespace(
        speculative_config=SimpleNamespace(
            block_drafter_profile=SimpleNamespace(text_only=True)
        ),
        enable_rapidserve=False,
    )
    io.config = io

    with pytest.raises(ValueError, match="text-only|media"):
        InputOutputProcessor.preprocess_fanout(
            io,
            [1, 2, 3],
            SamplingParams(),
            kv_transfer_params={"do_remote_prefill": True, "cache_seed": "seed"},
        )


def test_the_siblings_of_every_prompt_are_submitted_together():
    """One `core_mgr.add_request`, all prompts' siblings flattened into it."""
    engine, _io, submitted = _engine()

    LLMEngine.add_request(
        engine,
        ["a", "b"],
        [SamplingParams(n=2), SamplingParams(n=3)],
    )

    assert len(submitted) == 1
    assert [seq.prompt for seq in submitted[0]] == ["a", "a", "b", "b", "b"]


def test_the_request_id_is_passed_as_the_parent():
    """Siblings derive their ids from it, so it cannot go in as `request_id`."""
    engine, io, _submitted = _engine()

    LLMEngine.add_request(engine, ["hello"], SamplingParams(n=2), request_ids=["req-7"])

    assert io.fanout_calls[0][2]["parent_request_id"] == "req-7"


class _GeneratingEngine:
    """Enough of the engine for the real `generate` to run over the real
    `add_request`: one step, handing back everything that was submitted."""

    add_request = LLMEngine.add_request
    generate = LLMEngine.generate
    step = LLMEngine.step
    is_finished = LLMEngine.is_finished

    def __init__(self):
        self.io_processor = _IOProcessorDouble()
        self.io_processor.has_pending_requests = lambda: self._pending
        self.io_processor.postprocess = lambda seqs: {
            seq.id: f"{seq.prompt}#{seq.choice_index}" for seq in seqs
        }
        self._submitted: list = []
        self._pending = True
        self.core_mgr = SimpleNamespace(
            reset_dp_router=lambda: None,
            offline_backpressure_batch=lambda: nullcontext(),
            add_request=self._submitted.extend,
            get_output=self._get_output,
            is_alive=lambda: True,
            is_rest=lambda: False,
        )

    def _get_output(self):
        self._pending = False
        return list(self._submitted)


def test_generate_hands_back_the_siblings_prompt_major():
    """The contract a caller has to zip against.

    `generate` returns ONE flat list -- `n` entries per prompt, prompt-major --
    because it sorts by sequence id and those ascend in fan-out order. So a
    caller pairing prompts with outputs expands its own list by `n`; it does not
    get a list of lists, and nothing downstream regroups the siblings. Pinned
    because it is now the only statement of that ordering that a change can
    break: AtomRL's ATOM server groups equal prompts, sets `n` to the group
    size, and zips the result against the same expansion.
    """
    outputs = _GeneratingEngine().generate(
        ["a", "b"], [SamplingParams(n=2), SamplingParams(n=3)]
    )

    assert outputs == ["a#0", "a#1", "b#0", "b#1", "b#2"]


def test_generate_is_one_to_one_at_n_equals_one():
    """The usual case, and the one every existing caller is written against."""
    outputs = _GeneratingEngine().generate(["a", "b", "c"], SamplingParams(n=1))

    assert outputs == ["a#0", "b#0", "c#0"]


def test_preprocess_still_refuses_n_greater_than_one():
    """The contract `add_request` was breaking.

    If this ever stops raising, the fan-out in `add_request` is no longer load
    bearing -- and the reason for these tests has moved.
    """
    io = _IOProcessorDouble()

    with pytest.raises(ValueError, match="preprocess_fanout"):
        io.preprocess("hello", SamplingParams(n=2))

    assert io.preprocess("hello", SamplingParams(n=1)).choice_index == 0


def test_offline_add_turns_on_the_finished_outputs_queue_before_submitting():
    # `step` / `generate` read outputs_queue, so the offline entry point turns
    # it on (Config.keep_finished_outputs defaults to off for online servers)
    # before any of its sequences can finish.
    engine, _io, _submitted = _engine()
    seen = []
    engine.core_mgr.keep_finished_outputs = False
    engine.core_mgr.add_request = lambda seqs: seen.append(
        engine.core_mgr.keep_finished_outputs
    )

    LLMEngine.add_request(engine, ["hello"], SamplingParams())

    assert seen == [True]
