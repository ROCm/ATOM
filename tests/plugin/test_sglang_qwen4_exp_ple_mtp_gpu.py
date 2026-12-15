# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""GPU regression tests for SGLang Qwen4Exp PLE speculative verify state commit.

Under SGLang EAGLE MTP, PLE runs TARGET_VERIFY with `num_accepted_tokens=ones`
(always reading the committed live window at column 0) and writes
`width + num_spec` candidate columns. After verify resolves
`last_correct_step_indices`, `commit_ple_spec_state` shifts `[step : step + width)`
down to `[0 : width)` and snapshots any radix-tracked step before shifting.

These tests compare multi-step speculative verify (varying accept lengths 1..3,
pad slots `-1`, and radix track slots) against 1-token-at-a-time non-spec decode.
"""

from __future__ import annotations

import pytest
import torch

from atom.model_ops.qwen4_exp.ops.ple import (
    advance_ngram_state,
    commit_ple_spec_state,
    dilated_causal_conv1d,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="PLE Triton kernels require a GPU"
)


def _step_non_spec(
    tok_ids: torch.Tensor,
    x_norm: torch.Tensor,
    weight: torch.Tensor,
    ngram_state: torch.Tensor,
    conv_state: torch.Tensor,
    slots: torch.Tensor,
    has_initial: torch.Tensor,
    *,
    eos: int,
    ngram_width: int,
    dilation: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    bs = slots.numel()
    qsl = torch.arange(0, bs + 1, device=tok_ids.device, dtype=torch.int32)
    ctx = advance_ngram_state(
        tok_ids,
        qsl,
        ngram_state,
        slots,
        slots,
        has_initial,
        eos,
        history_width=ngram_width,
        num_accepted_tokens=None,
    )
    out = dilated_causal_conv1d(
        x_norm,
        weight,
        conv_state,
        qsl,
        slots,
        slots,
        has_initial,
        dilation,
        num_accepted_tokens=None,
    )
    return ctx, out


def test_ple_spec_verify_commit_matches_token_by_token_decode():
    """Multi-round verify with accept={3, 2, 1}, pad slots and track snapshots."""
    device = torch.device("cuda")
    dtype = torch.bfloat16
    eos = 248044
    ngram_size = 3
    ngram_width = ngram_size - 1  # 2
    kernel_size = 4
    dilation = ngram_size  # 3
    conv_hist = (kernel_size - 1) * dilation  # 9
    channels = 128
    num_spec = 2
    draft_width = num_spec + 1  # 3
    num_slots = 12

    gen = torch.Generator(device=device)
    gen.manual_seed(42)
    weight = (
        torch.randn(channels, kernel_size, device=device, dtype=dtype, generator=gen)
        * 0.1
    )

    # Prompt of 12 tokens + 9 generated tokens for 2 live requests (plus 1 pad row).
    prompt_len = 12
    total_gen = 9
    all_ids = torch.randint(
        10,
        50000,
        (2, prompt_len + total_gen),
        device=device,
        dtype=torch.int64,
        generator=gen,
    )
    all_x = torch.randn(
        2, prompt_len + total_gen, channels, device=device, dtype=dtype, generator=gen
    )

    live_slots = torch.tensor([3, 7], device=device, dtype=torch.int32)
    padded_slots = torch.tensor([3, 7, -1], device=device, dtype=torch.int32)
    track_slots = torch.tensor([9, 10], device=device, dtype=torch.int32)

    # Reference states (non-spec width).
    ref_ngram = torch.full(
        (num_slots, ngram_width), eos, device=device, dtype=torch.int64
    )
    ref_conv = torch.zeros((num_slots, channels, conv_hist), device=device, dtype=dtype)

    # Spec states (width + num_spec), mirroring `_ensure_ple_states`.
    spec_ngram = torch.full(
        (num_slots, ngram_width + num_spec), eos, device=device, dtype=torch.int64
    )
    spec_conv = torch.zeros(
        (num_slots, channels, conv_hist + num_spec), device=device, dtype=dtype
    )

    # 1. Identical prefill for both reference and spec.
    prefill_ids = all_ids[:, :prompt_len].reshape(-1)
    prefill_x = all_x[:, :prompt_len].reshape(-1, channels)
    prefill_qsl = torch.tensor(
        [0, prompt_len, 2 * prompt_len], device=device, dtype=torch.int32
    )
    no_init = torch.zeros(2, device=device, dtype=torch.bool)

    advance_ngram_state(
        prefill_ids,
        prefill_qsl,
        ref_ngram,
        live_slots,
        live_slots,
        no_init,
        eos,
        history_width=ngram_width,
        num_accepted_tokens=None,
    )
    dilated_causal_conv1d(
        prefill_x,
        weight,
        ref_conv,
        prefill_qsl,
        live_slots,
        live_slots,
        no_init,
        dilation,
        num_accepted_tokens=None,
    )
    advance_ngram_state(
        prefill_ids,
        prefill_qsl,
        spec_ngram,
        live_slots,
        live_slots,
        no_init,
        eos,
        history_width=ngram_width,
        num_accepted_tokens=None,
    )
    dilated_causal_conv1d(
        prefill_x,
        weight,
        spec_conv,
        prefill_qsl,
        live_slots,
        live_slots,
        no_init,
        dilation,
        num_accepted_tokens=None,
    )

    # 2. Run 4 verify rounds with different per-request accept counts (1, 2, 3),
    # including a padded 3rd row (-1) and a radix track snapshot on round 2.
    # Each round tuple: (accept_counts_per_req, track_steps_or_None)
    rounds = [
        ([3, 2], None),
        ([2, 3], [1, -1]),
        ([1, 2], None),
        ([3, 2], [2, 0]),
    ]
    cursors = [prompt_len, prompt_len]
    ones_padded = torch.ones(3, device=device, dtype=torch.int32)
    has_init_padded = torch.tensor([True, True, False], device=device, dtype=torch.bool)
    verify_qsl = torch.tensor([0, 3, 6, 9], device=device, dtype=torch.int32)

    for accepts, track_steps in rounds:
        # Build [3, 3] verify inputs (2 live reqs + 1 pad row with garbage tokens).
        v_ids_rows = []
        v_x_rows = []
        for r in range(2):
            pos = cursors[r]
            a = accepts[r]
            # Accepted tokens match all_ids/all_x; rejected trailing drafts are garbage.
            row_ids = torch.randint(
                60000,
                90000,
                (draft_width,),
                device=device,
                dtype=torch.int64,
                generator=gen,
            )
            row_x = torch.randn(
                draft_width, channels, device=device, dtype=dtype, generator=gen
            )
            row_ids[:a] = all_ids[r, pos : pos + a]
            row_x[:a] = all_x[r, pos : pos + a]
            v_ids_rows.append(row_ids)
            v_x_rows.append(row_x)
        # Pad row (slot = -1) must be ignored and never corrupt state.
        v_ids_rows.append(
            torch.full((draft_width,), 99999, device=device, dtype=torch.int64)
        )
        v_x_rows.append(
            torch.full((draft_width, channels), 7.0, device=device, dtype=dtype)
        )

        v_ids = torch.cat(v_ids_rows, dim=0)
        v_x = torch.cat(v_x_rows, dim=0)

        spec_ctx = advance_ngram_state(
            v_ids,
            verify_qsl,
            spec_ngram,
            padded_slots,
            padded_slots,
            has_init_padded,
            eos,
            history_width=ngram_width,
            num_accepted_tokens=ones_padded,
        )
        spec_out = dilated_causal_conv1d(
            v_x,
            weight,
            spec_conv,
            verify_qsl,
            padded_slots,
            padded_slots,
            has_init_padded,
            dilation,
            num_accepted_tokens=ones_padded,
        )

        # Advance reference token-by-token for each request's accepted tokens
        # and verify every accepted token's n-gram context & conv output match.
        saved_track_ref = {}
        for r in range(2):
            a = accepts[r]
            slot_t = live_slots[r : r + 1]
            has_t = torch.ones(1, device=device, dtype=torch.bool)
            for k in range(a):
                pos = cursors[r] + k
                ref_ctx, ref_out = _step_non_spec(
                    all_ids[r, pos : pos + 1],
                    all_x[r, pos : pos + 1],
                    weight,
                    ref_ngram,
                    ref_conv,
                    slot_t,
                    has_t,
                    eos=eos,
                    ngram_width=ngram_width,
                    dilation=dilation,
                )
                if k == 0:
                    assert torch.equal(spec_ctx[r], ref_ctx[0])
                torch.testing.assert_close(
                    spec_out[r * draft_width + k], ref_out[0], rtol=0, atol=0
                )
                if track_steps is not None and track_steps[r] == k:
                    saved_track_ref[r] = (
                        ref_ngram[live_slots[r]].clone(),
                        ref_conv[live_slots[r]].clone(),
                    )
            cursors[r] += a

        # Commit PLE state (track snapshot first, then live in-place shift).
        untouched_track_ngram = spec_ngram[track_slots[1], :ngram_width].clone()
        untouched_track_conv = spec_conv[track_slots[1], :, :conv_hist].clone()
        if track_steps is not None:
            commit_ple_spec_state(
                spec_ngram,
                spec_conv,
                live_slots,
                track_slots,
                torch.tensor(track_steps, device=device, dtype=torch.int64),
                history_width=ngram_width,
                conv_state_len=conv_hist,
            )
        commit_ple_spec_state(
            spec_ngram,
            spec_conv,
            live_slots,
            live_slots,
            torch.tensor([a - 1 for a in accepts], device=device, dtype=torch.int64),
            history_width=ngram_width,
            conv_state_len=conv_hist,
        )

        # Live slots `[0 : width)` must exactly match reference after commit.
        for r in range(2):
            slot = int(live_slots[r].item())
            assert torch.equal(spec_ngram[slot, :ngram_width], ref_ngram[slot])
            torch.testing.assert_close(
                spec_conv[slot, :, :conv_hist], ref_conv[slot], rtol=0, atol=0
            )
            if track_steps is not None and track_steps[r] >= 0:
                tslot = int(track_slots[r].item())
                ref_tn, ref_tc = saved_track_ref[r]
                assert torch.equal(spec_ngram[tslot, :ngram_width], ref_tn)
                torch.testing.assert_close(
                    spec_conv[tslot, :, :conv_hist], ref_tc, rtol=0, atol=0
                )
        if track_steps is not None and track_steps[1] < 0:
            assert torch.equal(
                spec_ngram[track_slots[1], :ngram_width], untouched_track_ngram
            )
            torch.testing.assert_close(
                spec_conv[track_slots[1], :, :conv_hist],
                untouched_track_conv,
                rtol=0,
                atol=0,
            )
