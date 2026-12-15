# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""GPU regression tests for SGLang Qwen4Exp PLE speculative verify state commit.

Under SGLang EAGLE MTP, PLE runs deferred-commit TARGET_VERIFY with
`num_accepted_tokens=zeros` (reading the committed live window at `[0, width)`
and writing `[0, width + draft_token_num)`: the untouched pre-verify window
followed by every candidate token). After verify resolves
`last_correct_step_indices` (`-1` for full reject, `0 .. draft_token_num - 1`
for `1 .. draft_token_num` accepts), `commit_ple_spec_state` shifts
`[step + 1 : step + 1 + width)` down to `[0 : width)` and snapshots any
radix-tracked step before shifting.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip(
        "exercises the PLE convolution and n-gram kernels; needs a real GPU",
        allow_module_level=True,
    )

from atom.model_ops.qwen4_exp.ops.ple import (
    advance_ngram_state,
    commit_ple_spec_state,
    dilated_causal_conv1d,
)
from atom.plugin.sglang.qwen4_exp_pd import register_ple_slot_state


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
    """Multi-round verify with accept={3, 2, 1, 0}, pad slots and track snapshots."""
    device = torch.device("cuda")
    dtype = torch.bfloat16
    eos = 248044
    ngram_size = 3
    ngram_width = ngram_size - 1  # 2
    kernel_size = 4
    dilation = ngram_size  # 3
    conv_hist = (kernel_size - 1) * dilation  # 9
    channels = 128
    draft_width = 3  # steps=2 -> 3 verify tokens
    num_slots = 12

    gen = torch.Generator(device=device)
    gen.manual_seed(42)
    weight = (
        torch.randn(channels, kernel_size, device=device, dtype=dtype, generator=gen)
        * 0.1
    )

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

    ref_ngram = torch.full(
        (num_slots, ngram_width), eos, device=device, dtype=torch.int64
    )
    ref_conv = torch.zeros((num_slots, channels, conv_hist), device=device, dtype=dtype)

    # Deferred-commit spec pools: `width + draft_width` columns.
    spec_ngram = torch.full(
        (num_slots, ngram_width + draft_width), eos, device=device, dtype=torch.int64
    )
    spec_conv = torch.zeros(
        (num_slots, channels, conv_hist + draft_width), device=device, dtype=dtype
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

    # 2. Verify rounds covering accept={3, 2, 1, 0 (full reject -> step=-1)},
    # a padded 3rd row (-1), and radix track snapshots.
    rounds = [
        ([3, 2], None),
        ([0, 0], None),  # full reject for both requests: pre-verify history kept
        ([2, 3], [1, -1]),
        ([1, 0], None),  # mixed accept=1 and full reject=0 in the same batch
        ([3, 2], [2, 0]),
    ]
    cursors = [prompt_len, prompt_len]
    zeros_padded = torch.zeros(3, device=device, dtype=torch.int32)
    has_init_padded = torch.tensor([True, True, False], device=device, dtype=torch.bool)
    verify_qsl = torch.tensor([0, 3, 6, 9], device=device, dtype=torch.int32)

    for accepts, track_steps in rounds:
        v_ids_rows = []
        v_x_rows = []
        for r in range(2):
            pos = cursors[r]
            a = accepts[r]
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
            if a > 0:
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
            num_accepted_tokens=zeros_padded,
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
            num_accepted_tokens=zeros_padded,
        )

        saved_track_ref = {}
        for r in range(2):
            a = accepts[r]
            slot_t = live_slots[r : r + 1]
            has_t = torch.ones(1, device=device, dtype=torch.bool)
            # Even on accept=0, the context read at token 0 must match ref state.
            assert torch.equal(spec_ctx[r], ref_ngram[int(live_slots[r].item())])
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
                allow_full_reject=False,
            )
        commit_ple_spec_state(
            spec_ngram,
            spec_conv,
            live_slots,
            live_slots,
            torch.tensor([a - 1 for a in accepts], device=device, dtype=torch.int64),
            history_width=ngram_width,
            conv_state_len=conv_hist,
            allow_full_reject=True,
        )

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


def test_ple_track_snapshot_pool_copy_and_resumed_verify():
    """Snapshot -> non-PD MambaPool copy_from -> resumed verify matches non-spec."""
    device = torch.device("cuda")
    dtype = torch.bfloat16
    eos = 248044
    ngram_size = 3
    ngram_width = ngram_size - 1
    kernel_size = 4
    dilation = ngram_size
    conv_hist = (kernel_size - 1) * dilation
    channels = 64
    draft_width = 3
    num_slots = 8

    gen = torch.Generator(device=device)
    gen.manual_seed(7)
    weight = (
        torch.randn(channels, kernel_size, device=device, dtype=dtype, generator=gen)
        * 0.1
    )

    prompt_len = 10
    seq_len = prompt_len + 5
    seq_ids = torch.randint(
        10, 50000, (seq_len,), device=device, dtype=torch.int64, generator=gen
    )
    seq_x = torch.randn(seq_len, channels, device=device, dtype=dtype, generator=gen)

    # Register PLE pools through the shared non-PD/PD lifecycle helper.
    siblings = []

    class _MockMambaPool:
        def register_slot_state(self, sibling):
            siblings.append(sibling)

        def copy_from(self, src, dst):
            for s in siblings:
                s.copy_slots(src, dst)

    req_pool = SimpleNamespace(mamba_pool=_MockMambaPool())
    spec_ngram = torch.full(
        (num_slots, ngram_width + draft_width), eos, device=device, dtype=torch.int64
    )
    spec_conv = torch.zeros(
        (num_slots, channels, conv_hist + draft_width), device=device, dtype=dtype
    )
    register_ple_slot_state(req_pool, spec_conv, spec_ngram, eos)

    ref_ngram = torch.full(
        (num_slots, ngram_width), eos, device=device, dtype=torch.int64
    )
    ref_conv = torch.zeros((num_slots, channels, conv_hist), device=device, dtype=dtype)

    src_slot = torch.tensor([1], device=device, dtype=torch.int32)
    track_slot = torch.tensor([4], device=device, dtype=torch.int32)
    resumed_slot = torch.tensor([6], device=device, dtype=torch.int32)

    # Prefill prompt_len tokens into src_slot.
    p_qsl = torch.tensor([0, prompt_len], device=device, dtype=torch.int32)
    no_init = torch.zeros(1, device=device, dtype=torch.bool)
    for ng, cv in ((ref_ngram, ref_conv), (spec_ngram, spec_conv)):
        advance_ngram_state(
            seq_ids[:prompt_len],
            p_qsl,
            ng,
            src_slot,
            src_slot,
            no_init,
            eos,
            history_width=ngram_width,
            num_accepted_tokens=None,
        )
        dilated_causal_conv1d(
            seq_x[:prompt_len],
            weight,
            cv,
            p_qsl,
            src_slot,
            src_slot,
            no_init,
            dilation,
            num_accepted_tokens=None,
        )

    # Verify round 1 on tokens [prompt_len : prompt_len + 3]; snapshot step 1
    # (after 2 tokens) into track_slot, commit all 3 tokens on src_slot.
    v_qsl = torch.tensor([0, draft_width], device=device, dtype=torch.int32)
    has_init = torch.ones(1, device=device, dtype=torch.bool)
    zeros = torch.zeros(1, device=device, dtype=torch.int32)
    advance_ngram_state(
        seq_ids[prompt_len : prompt_len + 3],
        v_qsl,
        spec_ngram,
        src_slot,
        src_slot,
        has_init,
        eos,
        history_width=ngram_width,
        num_accepted_tokens=zeros,
    )
    dilated_causal_conv1d(
        seq_x[prompt_len : prompt_len + 3],
        weight,
        spec_conv,
        v_qsl,
        src_slot,
        src_slot,
        has_init,
        dilation,
        num_accepted_tokens=zeros,
    )
    commit_ple_spec_state(
        spec_ngram,
        spec_conv,
        src_slot,
        track_slot,
        torch.tensor([1], device=device, dtype=torch.int64),
        history_width=ngram_width,
        conv_state_len=conv_hist,
        allow_full_reject=False,
    )
    commit_ple_spec_state(
        spec_ngram,
        spec_conv,
        src_slot,
        src_slot,
        torch.tensor([2], device=device, dtype=torch.int64),
        history_width=ngram_width,
        conv_state_len=conv_hist,
        allow_full_reject=True,
    )

    # Restore tracked prefix (after prompt_len + 2 tokens) into resumed_slot via
    # MambaPool.copy_from, then resume TARGET_VERIFY on tokens [prompt_len+2 : prompt_len+5].
    req_pool.mamba_pool.copy_from(track_slot.long(), resumed_slot.long())

    resumed_ctx = advance_ngram_state(
        seq_ids[prompt_len + 2 : prompt_len + 5],
        v_qsl,
        spec_ngram,
        resumed_slot,
        resumed_slot,
        has_init,
        eos,
        history_width=ngram_width,
        num_accepted_tokens=zeros,
    )
    resumed_out = dilated_causal_conv1d(
        seq_x[prompt_len + 2 : prompt_len + 5],
        weight,
        spec_conv,
        v_qsl,
        resumed_slot,
        resumed_slot,
        has_init,
        dilation,
        num_accepted_tokens=zeros,
    )

    # Advance reference token-by-token through prompt_len + 5 and check parity
    # for the resumed 3-token window.
    for k in range(5):
        pos = prompt_len + k
        r_ctx, r_out = _step_non_spec(
            seq_ids[pos : pos + 1],
            seq_x[pos : pos + 1],
            weight,
            ref_ngram,
            ref_conv,
            src_slot,
            has_init,
            eos=eos,
            ngram_width=ngram_width,
            dilation=dilation,
        )
        if k == 2:
            assert torch.equal(resumed_ctx[0], r_ctx[0])
        if k >= 2:
            torch.testing.assert_close(resumed_out[k - 2], r_out[0], rtol=0, atol=0)
