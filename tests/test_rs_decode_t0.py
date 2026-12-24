# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Decode samples T0 instead of prefill (ATOM_RS_DECODE_SAMPLES_T0).

The producer reports `sampled_token_id = -1` when it sampled nothing, and the
consumer promotes the sequence WITHOUT a T0 so that its first decode step
produces one from the last prompt position. Everything rests on one invariant:
the staging window must still land on `mtp_k + 1` entries, with the emitting
row first -- so these check the window itself, not just the field values.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from atom.model_engine.scheduler import DecodeScheduler
from atom.model_engine.sequence import SequenceStatus

_RUNNING = SequenceStatus.RUNNING

MTP_K = 6
EOS = 2
PROMPT = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20]


class _Seq:
    """Only what `_apply_prefill_result` touches."""

    def __init__(self):
        self.token_ids = list(PROMPT)
        self.num_tokens = len(PROMPT)
        self.num_prompt_tokens = len(PROMPT)
        self.is_partial_prefill = True
        self.is_first_decode = False
        self.spec_token_ids = np.array([], dtype=np.int32)
        self.num_placeholder_tokens = 0
        self.first_token_time = 0.0
        self.required_channel = None
        # Settled before promotion by `_apply_chunk_result`: it publishes the
        # chunk's hashes and marks the span cached. An empty block table skips
        # the hash publish, which is not what this test is about.
        self.block_table = []
        self.num_hashed_tokens = 0
        self.pending_hash_start = -1
        self.num_cached_tokens = 0
        self.status = _RUNNING

    def append_token(self, t):
        self.token_ids.append(int(t))
        self.num_tokens += 1


def _promote(sampled_token_id, drafts=()):
    """Drive `_apply_chunk_result` for one FINAL chunk.

    It looks the sequence up in `prefill_inflight` and cross-checks the span
    it dispatched, so the stub carries both rather than the method taking the
    sequence as an argument.
    """
    seq = _Seq()
    sched = SimpleNamespace(
        mtp_k=MTP_K,
        eos_token_id=EOS,
        prefill_done=[],
        prefill_partial=[],
        prefill_inflight={7: seq},
        _inflight_spans={7: (0, len(PROMPT), None)},
    )
    result = SimpleNamespace(
        seq_id=7,
        sampled_token_id=sampled_token_id,
        draft_token_ids=list(drafts),
        prefill_pos=len(PROMPT),
        is_final=True,
    )
    DecodeScheduler._apply_chunk_result(sched, result)
    return seq, sched


def _window(seq, num=MTP_K + 1, num_rejected=0):
    """The rows `ScheduledBatch` would stage for this seq (scheduler.py:566:
    `offset = seq.num_tokens - num_rejected - num`)."""
    offset = seq.num_tokens - num_rejected - num
    assert offset >= 0, "window reaches back past the start of the sequence"
    return seq.token_ids[offset : offset + num]


def test_producer_sampled_t0_is_unchanged():
    """Flag off: today's behaviour, byte for byte."""
    seq, sched = _promote(777, drafts=[31, 32, 33])
    assert seq.token_ids[len(PROMPT)] == 777, "T0 appended"
    assert seq._injected_t0 == 777, "and marked for injection"
    assert seq.num_placeholder_tokens == MTP_K
    assert seq.first_token_time > 0.0, "producer sampled, so TTFT starts now"
    # Window is [T0, drafts..., EOS padding...]
    assert _window(seq)[0] == 777
    assert sched.prefill_done == [seq]


def test_decode_samples_t0_appends_no_token():
    seq, _ = _promote(-1)
    assert len(seq.token_ids) == len(PROMPT) + MTP_K, "placeholders only, no T0"
    assert seq.token_ids[: len(PROMPT)] == PROMPT, "prompt untouched"
    assert not hasattr(
        seq, "_injected_t0"
    ), "T0 now arrives in a real fwd_output; injecting it as well emits it twice"


def test_the_staging_window_starts_at_the_last_prompt_token():
    """THE invariant. The first decode step must forward the prompt's final
    position -- that row's logits are what produce T0 -- followed by mtp_k
    placeholder rows for the rejection sampler to discard."""
    seq, _ = _promote(-1)
    window = _window(seq)
    assert len(window) == MTP_K + 1
    assert window[0] == PROMPT[-1], "row 0 is the last prompt token"
    assert window[1:] == [EOS] * MTP_K, "the rest are placeholders"


def test_placeholders_are_declared_so_context_lens_stays_the_prompt():
    """`context_lens` comes from `num_tokens - num_placeholder_tokens`. Left at
    0 the EOS run counts as real KV and every query row attends past the end
    of what prefill actually wrote."""
    seq, _ = _promote(-1)
    assert seq.num_placeholder_tokens == MTP_K
    assert seq.num_tokens - seq.num_placeholder_tokens == len(PROMPT)
    assert seq.spec_token_ids.tolist() == [EOS] * MTP_K


def test_ttft_is_not_stamped_before_the_token_exists():
    """Left at 0.0 so `postprocess` records it on the step that produces T0.
    Stamping it at promotion would flatter the very change being measured."""
    seq, _ = _promote(-1)
    assert seq.first_token_time == 0.0


@pytest.mark.parametrize("sent", ([], [41, 42]))
def test_window_width_is_mtp_k_plus_one_whatever_the_producer_sent(sent):
    """A short draft list is EOS-padded to the full width either way, so the
    graph bucket never changes."""
    seq, _ = _promote(-1 if not sent else 555, drafts=sent)
    assert len(_window(seq)) == MTP_K + 1
    assert seq.num_placeholder_tokens == MTP_K
