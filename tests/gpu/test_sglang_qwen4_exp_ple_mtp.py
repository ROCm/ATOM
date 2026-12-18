# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""GPU regression tests for SGLang Qwen4Exp PLE speculative verify state commit.

Under SGLang EAGLE MTP, PLE keeps fixed-width committed pools (`[slots, C, 9]`
and `[slots, 2]`, independent of local speculative width for PD transfer) and
runs deferred-commit TARGET_VERIFY writing `[0, width + draft_token_num)` into
dedicated speculative scratch pools. After verify resolves accepted counts,
`commit_ple_spec_state` copies `[step + 1, step + 1 + width)` into `[0, width)`
of the committed pools (for both tracked prefix slots and live slots).
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

from atom.model_ops.qwen4_exp.ops.ple import (
    advance_ngram_state,
    commit_ple_spec_state,
    copy_ple_state_slots,
    dilated_causal_conv1d,
    write_ple_checkpoint_windows,
)
from atom.plugin.sglang.qwen4_exp_pd import register_ple_slot_state

DEVICE = "cuda"
EOS_ID = 248046
CHANNELS = 64
KERNEL = 4
DILATION = 3  # Qwen4: history = (4 - 1) * 3 = 9
CONV_HISTORY = (KERNEL - 1) * DILATION
NGRAM_WIDTH = 2  # Qwen4: ngram_size = 3 -> history_width = 2
DRAFT_TOKEN_NUM = 3  # EAGLE num_steps=2, topk=1 -> 3 verify tokens/req


def _alloc_pools(num_slots: int = 64, spec_rows: int = 4):
    committed_conv = torch.zeros(
        (num_slots, CHANNELS, CONV_HISTORY), dtype=torch.bfloat16, device=DEVICE
    )
    committed_ngram = torch.full(
        (num_slots, NGRAM_WIDTH), EOS_ID, dtype=torch.int64, device=DEVICE
    )
    spec_conv = torch.zeros(
        (spec_rows, CHANNELS, CONV_HISTORY + DRAFT_TOKEN_NUM),
        dtype=torch.bfloat16,
        device=DEVICE,
    )
    spec_ngram = torch.full(
        (spec_rows, NGRAM_WIDTH + DRAFT_TOKEN_NUM),
        EOS_ID,
        dtype=torch.int64,
        device=DEVICE,
    )
    return committed_conv, committed_ngram, spec_conv, spec_ngram


def _run_ple_step(
    ids: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    qsl: torch.Tensor,
    ngram_state: torch.Tensor,
    conv_state: torch.Tensor,
    slots: torch.Tensor,
    has_initial: torch.Tensor,
    num_accepted: torch.Tensor | None = None,
    *,
    ngram_state_out: torch.Tensor | None = None,
    conv_state_out: torch.Tensor | None = None,
    slots_out: torch.Tensor | None = None,
):
    out_slots = slots if slots_out is None else slots_out
    ctx = advance_ngram_state(
        ids,
        qsl,
        ngram_state,
        slots,
        out_slots,
        has_initial,
        EOS_ID,
        history_width=NGRAM_WIDTH,
        num_accepted_tokens=num_accepted,
        state_out=ngram_state_out,
    )
    out = dilated_causal_conv1d(
        x,
        weight,
        conv_state,
        qsl,
        slots,
        out_slots,
        has_initial,
        DILATION,
        num_accepted_tokens=num_accepted,
        state_out=conv_state_out,
    )
    return ctx, out


def test_ple_spec_verify_commit_matches_token_by_token_decode():
    """Multi-round TARGET_VERIFY + commit matches non-spec decode bit-for-bit.

    Covers all acceptance counts across 2 concurrent requests:
    - partial accept (2 / 3 tokens)
    - full accept (3 / 3 tokens)
    - 1-token accept (1 / 3 tokens)
    - full reject (0 / 3 tokens, `last_correct_step_indices == -1`), both mixed
      with an accepting sibling and across the entire batch.
    Also verifies committed pools stay fixed-width while scratch carries the
    expanded speculative windows.
    """
    gen = torch.Generator(device=DEVICE).manual_seed(42)
    weight = torch.randn(
        (CHANNELS, KERNEL), dtype=torch.bfloat16, device=DEVICE, generator=gen
    )

    prefill_len = 16
    bs = 2
    p_ids = torch.randint(
        10, 1000, (bs, prefill_len), dtype=torch.int64, device=DEVICE, generator=gen
    )
    p_x = torch.randn(
        (bs, prefill_len, CHANNELS),
        dtype=torch.bfloat16,
        device=DEVICE,
        generator=gen,
    )

    ref_conv, ref_ngram, _, _ = _alloc_pools(num_slots=64, spec_rows=4)
    spec_conv_c, spec_ngram_c, spec_conv_s, spec_ngram_s = _alloc_pools(
        num_slots=64, spec_rows=4
    )

    # Physical Mamba slots (50, 61) far exceed batch-sized scratch rows (4).
    live_slots = torch.tensor([50, 61], dtype=torch.int32, device=DEVICE)
    scratch_rows = torch.tensor([0, 1], dtype=torch.int32, device=DEVICE)
    p_qsl = torch.tensor(
        [0, prefill_len, 2 * prefill_len], dtype=torch.int32, device=DEVICE
    )
    no_init = torch.zeros(bs, dtype=torch.bool, device=DEVICE)

    _run_ple_step(
        p_ids.reshape(-1),
        p_x.reshape(-1, CHANNELS),
        weight,
        p_qsl,
        ref_ngram,
        ref_conv,
        live_slots,
        no_init,
    )
    _run_ple_step(
        p_ids.reshape(-1),
        p_x.reshape(-1, CHANNELS),
        weight,
        p_qsl,
        spec_ngram_c,
        spec_conv_c,
        live_slots,
        no_init,
    )

    rounds = [
        [2, 3],
        [0, 0],  # full-batch reject (step == -1)
        [3, 1],
        [1, 0],  # mixed accept + full reject
        [2, 2],
        [3, 3],
    ]
    v_qsl = torch.tensor(
        [0, DRAFT_TOKEN_NUM, 2 * DRAFT_TOKEN_NUM], dtype=torch.int32, device=DEVICE
    )
    d_qsl = torch.tensor([0, 1], dtype=torch.int32, device=DEVICE)
    has_init = torch.ones(bs, dtype=torch.bool, device=DEVICE)
    zero_acc = torch.zeros(bs, dtype=torch.int32, device=DEVICE)

    for r_idx, accepts in enumerate(rounds):
        cand_ids = torch.randint(
            10,
            1000,
            (bs, DRAFT_TOKEN_NUM),
            dtype=torch.int64,
            device=DEVICE,
            generator=gen,
        )
        cand_x = torch.randn(
            (bs, DRAFT_TOKEN_NUM, CHANNELS),
            dtype=torch.bfloat16,
            device=DEVICE,
            generator=gen,
        )

        # Deferred-commit TARGET_VERIFY reads committed physical slots, writes
        # batch-row scratch slots [0, 1].
        s_ctx, s_out = _run_ple_step(
            cand_ids.reshape(-1),
            cand_x.reshape(-1, CHANNELS),
            weight,
            v_qsl,
            spec_ngram_c,
            spec_conv_c,
            live_slots,
            has_init,
            num_accepted=zero_acc,
            ngram_state_out=spec_ngram_s,
            conv_state_out=spec_conv_s,
            slots_out=scratch_rows,
        )
        s_out = s_out.view(bs, DRAFT_TOKEN_NUM, CHANNELS)

        # Reference: run accepted tokens one-by-one; on accept==0 verify the
        # candidate outputs against the pre-verify state without mutating ref.
        for b, acc in enumerate(accepts):
            slot_b = live_slots[b : b + 1]
            init_b = torch.ones(1, dtype=torch.bool, device=DEVICE)
            probe_conv = ref_conv.clone()
            probe_ngram = ref_ngram.clone()
            for t in range(DRAFT_TOKEN_NUM):
                r_ctx, r_out = _run_ple_step(
                    cand_ids[b, t : t + 1],
                    cand_x[b, t : t + 1],
                    weight,
                    d_qsl,
                    probe_ngram,
                    probe_conv,
                    slot_b,
                    init_b,
                )
                if t == 0:
                    assert torch.equal(s_ctx[b], r_ctx[0]), f"round {r_idx} req {b} ctx"
                torch.testing.assert_close(
                    s_out[b, t],
                    r_out[0],
                    rtol=0,
                    atol=0,
                    msg=f"round {r_idx} req {b} tok {t} conv output mismatch",
                )
                if t + 1 == acc:
                    ref_conv.copy_(probe_conv)
                    ref_ngram.copy_(probe_ngram)

        steps = torch.tensor([a - 1 for a in accepts], dtype=torch.int64, device=DEVICE)
        commit_ple_spec_state(
            spec_ngram_s,
            spec_conv_s,
            scratch_rows,
            live_slots,
            steps,
            history_width=NGRAM_WIDTH,
            conv_state_len=CONV_HISTORY,
            allow_full_reject=True,
            dst_ngram_state=spec_ngram_c,
            dst_conv_state=spec_conv_c,
        )

        for b in range(bs):
            sl = int(live_slots[b].item())
            assert torch.equal(
                spec_ngram_c[sl], ref_ngram[sl]
            ), f"round {r_idx} req {b} committed ngram mismatch"
            torch.testing.assert_close(
                spec_conv_c[sl],
                ref_conv[sl],
                rtol=0,
                atol=0,
                msg=f"round {r_idx} req {b} committed conv mismatch",
            )


def test_ple_track_snapshot_pool_copy_and_resumed_verify():
    """Verify track snapshot -> MambaPool.copy_from -> resumed verify matches
    token-by-token reference bit-for-bit."""
    gen = torch.Generator(device=DEVICE).manual_seed(7)
    weight = torch.randn(
        (CHANNELS, KERNEL), dtype=torch.bfloat16, device=DEVICE, generator=gen
    )

    prefill_len = 14
    p_ids = torch.randint(
        10, 1000, (prefill_len,), dtype=torch.int64, device=DEVICE, generator=gen
    )
    p_x = torch.randn(
        (prefill_len, CHANNELS), dtype=torch.bfloat16, device=DEVICE, generator=gen
    )

    ref_conv, ref_ngram, _, _ = _alloc_pools(num_slots=64, spec_rows=2)
    conv_c, ngram_c, conv_s, ngram_s = _alloc_pools(num_slots=64, spec_rows=2)

    class _FakeMambaPool:
        def __init__(self):
            self._slot_siblings = []

        def register_slot_state(self, state):
            self._slot_siblings.append(state)

        def copy_from(self, src_index, dst_index):
            for sib in self._slot_siblings:
                sib.copy_slots(src_index, dst_index)

    req_pool = SimpleNamespace(mamba_pool=_FakeMambaPool())
    register_ple_slot_state(req_pool, conv_c, ngram_c, EOS_ID)

    live_slot = torch.tensor([50], dtype=torch.int32, device=DEVICE)
    track_slot = torch.tensor([45], dtype=torch.int32, device=DEVICE)
    resumed_slot = torch.tensor([58], dtype=torch.int32, device=DEVICE)
    scratch_row = torch.tensor([0], dtype=torch.int32, device=DEVICE)
    p_qsl = torch.tensor([0, prefill_len], dtype=torch.int32, device=DEVICE)
    no_init = torch.zeros(1, dtype=torch.bool, device=DEVICE)
    has_init = torch.ones(1, dtype=torch.bool, device=DEVICE)

    _run_ple_step(p_ids, p_x, weight, p_qsl, ref_ngram, ref_conv, live_slot, no_init)
    _run_ple_step(p_ids, p_x, weight, p_qsl, ngram_c, conv_c, live_slot, no_init)

    cand_ids = torch.randint(
        10, 1000, (DRAFT_TOKEN_NUM,), dtype=torch.int64, device=DEVICE, generator=gen
    )
    cand_x = torch.randn(
        (DRAFT_TOKEN_NUM, CHANNELS), dtype=torch.bfloat16, device=DEVICE, generator=gen
    )
    v_qsl = torch.tensor([0, DRAFT_TOKEN_NUM], dtype=torch.int32, device=DEVICE)
    zero_acc = torch.zeros(1, dtype=torch.int32, device=DEVICE)
    _run_ple_step(
        cand_ids,
        cand_x,
        weight,
        v_qsl,
        ngram_c,
        conv_c,
        live_slot,
        has_init,
        num_accepted=zero_acc,
        ngram_state_out=ngram_s,
        conv_state_out=conv_s,
        slots_out=scratch_row,
    )

    commit_ple_spec_state(
        ngram_s,
        conv_s,
        scratch_row,
        track_slot,
        torch.tensor([1], dtype=torch.int64, device=DEVICE),
        history_width=NGRAM_WIDTH,
        conv_state_len=CONV_HISTORY,
        allow_full_reject=False,
        dst_ngram_state=ngram_c,
        dst_conv_state=conv_c,
    )
    commit_ple_spec_state(
        ngram_s,
        conv_s,
        scratch_row,
        live_slot,
        torch.tensor([2], dtype=torch.int64, device=DEVICE),
        history_width=NGRAM_WIDTH,
        conv_state_len=CONV_HISTORY,
        allow_full_reject=True,
        dst_ngram_state=ngram_c,
        dst_conv_state=conv_c,
    )

    req_pool.mamba_pool.copy_from(
        track_slot.to(torch.int64), resumed_slot.to(torch.int64)
    )

    d_qsl = torch.tensor([0, 1], dtype=torch.int32, device=DEVICE)
    next_ids = torch.randint(
        10, 1000, (DRAFT_TOKEN_NUM,), dtype=torch.int64, device=DEVICE, generator=gen
    )
    next_x = torch.randn(
        (DRAFT_TOKEN_NUM, CHANNELS), dtype=torch.bfloat16, device=DEVICE, generator=gen
    )
    resumed_ctx, resumed_out = _run_ple_step(
        next_ids,
        next_x,
        weight,
        v_qsl,
        ngram_c,
        conv_c,
        resumed_slot,
        has_init,
        num_accepted=zero_acc,
        ngram_state_out=ngram_s,
        conv_state_out=conv_s,
        slots_out=scratch_row,
    )
    ref_seq_ids = torch.cat([cand_ids[:2], next_ids])
    ref_seq_x = torch.cat([cand_x[:2], next_x], dim=0)
    for k in range(ref_seq_ids.shape[0]):
        r_ctx, r_out = _run_ple_step(
            ref_seq_ids[k : k + 1],
            ref_seq_x[k : k + 1],
            weight,
            d_qsl,
            ref_ngram,
            ref_conv,
            live_slot,
            has_init,
        )
        if k == 2:
            assert torch.equal(resumed_ctx[0], r_ctx[0])
        if k >= 2:
            torch.testing.assert_close(resumed_out[k - 2], r_out[0], rtol=0, atol=0)


def test_ple_prefill_checkpoint_radix_restore_and_verify_parity():
    """End-to-end radix lifecycle: prefill checkpoint -> MambaPool.copy_from ->
    resumed decode + decode track -> MambaPool.copy_from -> MTP verify matches
    one uninterrupted token-by-token reference bit-for-bit."""
    gen = torch.Generator(device=DEVICE).manual_seed(123)
    weight = torch.randn(
        (CHANNELS, KERNEL), dtype=torch.bfloat16, device=DEVICE, generator=gen
    )

    # Full 24-token prefill; SGLang tracks a chunk boundary at offset 16.
    prefill_len = 24
    track_off = 16
    full_ids = torch.randint(
        10,
        1000,
        (prefill_len + 1 + DRAFT_TOKEN_NUM,),
        dtype=torch.int64,
        device=DEVICE,
        generator=gen,
    )
    full_x = torch.randn(
        (prefill_len + 1 + DRAFT_TOKEN_NUM, CHANNELS),
        dtype=torch.bfloat16,
        device=DEVICE,
        generator=gen,
    )

    ref_conv, ref_ngram, _, _ = _alloc_pools(num_slots=32, spec_rows=2)
    conv_c, ngram_c, conv_s, ngram_s = _alloc_pools(num_slots=32, spec_rows=2)
    scratch_row = torch.tensor([0], dtype=torch.int32, device=DEVICE)

    class _FakeMambaPool:
        def __init__(self):
            self._slot_siblings = []

        def register_slot_state(self, state):
            self._slot_siblings.append(state)

        def copy_from(self, src_index, dst_index):
            for sib in self._slot_siblings:
                sib.copy_slots(src_index, dst_index)

    req_pool = SimpleNamespace(mamba_pool=_FakeMambaPool())
    register_ple_slot_state(req_pool, conv_c, ngram_c, EOS_ID)

    # 1. Prefill writes live slot 1 + mid-prefill radix checkpoint into slot 4.
    p_ids = full_ids[:prefill_len]
    p_x = full_x[:prefill_len]
    p_qsl = torch.tensor([0, prefill_len], dtype=torch.int32, device=DEVICE)
    live1 = torch.tensor([1], dtype=torch.int32, device=DEVICE)
    prefill_track = torch.tensor([4], dtype=torch.int32, device=DEVICE)
    no_init = torch.zeros(1, dtype=torch.bool, device=DEVICE)
    has_init = torch.ones(1, dtype=torch.bool, device=DEVICE)

    _run_ple_step(p_ids, p_x, weight, p_qsl, ngram_c, conv_c, live1, no_init)
    write_ple_checkpoint_windows(
        p_ids,
        p_x,
        ngram_c,
        conv_c,
        p_qsl,
        torch.tensor([0], dtype=torch.int32, device=DEVICE),
        prefill_track,
        torch.tensor([track_off], dtype=torch.int32, device=DEVICE),
        history_width=NGRAM_WIDTH,
        conv_state_len=CONV_HISTORY,
    )

    # 2. A second request hits the 16-token prefix: MambaPool.copy_from(4 -> 2),
    # then runs a 1-token decode step on token 16 and snapshots decode track 2 -> 7.
    resumed2 = torch.tensor([2], dtype=torch.int32, device=DEVICE)
    decode_track = torch.tensor([7], dtype=torch.int32, device=DEVICE)
    req_pool.mamba_pool.copy_from(
        prefill_track.to(torch.int64), resumed2.to(torch.int64)
    )

    d_qsl = torch.tensor([0, 1], dtype=torch.int32, device=DEVICE)
    dec_tok_id = full_ids[track_off : track_off + 1]
    dec_tok_x = full_x[track_off : track_off + 1]
    dec_ctx, dec_out = _run_ple_step(
        dec_tok_id, dec_tok_x, weight, d_qsl, ngram_c, conv_c, resumed2, has_init
    )
    copy_ple_state_slots(
        ngram_c,
        conv_c,
        torch.tensor([2, -1], dtype=torch.int32, device=DEVICE),
        torch.tensor([7, 8], dtype=torch.int32, device=DEVICE),
        torch.tensor([True, False], dtype=torch.bool, device=DEVICE),
        2,
    )
    # Masked-off / padded slot 8 must stay untouched.
    assert torch.all(conv_c[8] == 0)
    assert torch.all(ngram_c[8] == EOS_ID)

    # 3. Third request restores decode track (7 -> 3) and runs TARGET_VERIFY on
    # tokens [17, 18, 19].
    resumed3 = torch.tensor([3], dtype=torch.int32, device=DEVICE)
    req_pool.mamba_pool.copy_from(
        decode_track.to(torch.int64), resumed3.to(torch.int64)
    )
    v_ids = full_ids[track_off + 1 : track_off + 1 + DRAFT_TOKEN_NUM]
    v_x = full_x[track_off + 1 : track_off + 1 + DRAFT_TOKEN_NUM]
    v_qsl = torch.tensor([0, DRAFT_TOKEN_NUM], dtype=torch.int32, device=DEVICE)
    zero_acc = torch.zeros(1, dtype=torch.int32, device=DEVICE)
    v_ctx, v_out = _run_ple_step(
        v_ids,
        v_x,
        weight,
        v_qsl,
        ngram_c,
        conv_c,
        resumed3,
        has_init,
        num_accepted=zero_acc,
        ngram_state_out=ngram_s,
        conv_state_out=conv_s,
        slots_out=scratch_row,
    )
    # 4. Reference: uninterrupted token-by-token from token 0 through token 19.
    ref_slot = torch.tensor([0], dtype=torch.int32, device=DEVICE)
    for k in range(track_off + 1 + DRAFT_TOKEN_NUM):
        r_ctx, r_out = _run_ple_step(
            full_ids[k : k + 1],
            full_x[k : k + 1],
            weight,
            d_qsl,
            ref_ngram,
            ref_conv,
            ref_slot,
            no_init if k == 0 else has_init,
        )
        if k == track_off:
            assert torch.equal(dec_ctx[0], r_ctx[0])
            torch.testing.assert_close(dec_out[0], r_out[0], rtol=0, atol=0)
        elif k == track_off + 1:
            assert torch.equal(v_ctx[0], r_ctx[0])
        if k >= track_off + 1:
            torch.testing.assert_close(
                v_out[k - (track_off + 1)], r_out[0], rtol=0, atol=0
            )


def test_write_ple_checkpoint_windows_skips_masked_rows_and_slots():
    """Fixed-size masked prefill checkpoint launch (`row=-1` / `slot=-1`)
    writes only valid targets and leaves sentinel/other slots untouched."""
    gen = torch.Generator(device=DEVICE).manual_seed(99)
    ids = torch.randint(
        10, 1000, (32,), dtype=torch.int64, device=DEVICE, generator=gen
    )
    x = torch.randn((32, CHANNELS), dtype=torch.bfloat16, device=DEVICE, generator=gen)
    qsl = torch.tensor([0, 16, 32], dtype=torch.int32, device=DEVICE)
    conv_c, ngram_c, _, _ = _alloc_pools(num_slots=16, spec_rows=2)
    conv_c[5].fill_(1.25)
    ngram_c[5] = torch.tensor([77, 88], dtype=torch.int64, device=DEVICE)

    write_ple_checkpoint_windows(
        ids,
        x,
        ngram_c,
        conv_c,
        qsl,
        torch.tensor([0, -1], dtype=torch.int32, device=DEVICE),
        torch.tensor([4, -1], dtype=torch.int32, device=DEVICE),
        torch.tensor([16, 0], dtype=torch.int32, device=DEVICE),
        history_width=NGRAM_WIDTH,
        conv_state_len=CONV_HISTORY,
    )
    assert torch.equal(ngram_c[4], ids[16 - NGRAM_WIDTH : 16])
    torch.testing.assert_close(
        conv_c[4], x[16 - CONV_HISTORY : 16].transpose(0, 1), rtol=0, atol=0
    )
    # Untouched sibling slot must remain intact.
    assert torch.equal(
        ngram_c[5], torch.tensor([77, 88], dtype=torch.int64, device=DEVICE)
    )
    assert torch.all(conv_c[5] == 1.25)


@torch.inference_mode()
def test_real_ple_layer_writes_scratch_before_committing_accepted_history(monkeypatch):
    """The layer must pass both output pools to its real stateful kernels."""
    from atom.model_ops.attentions.qwen4_exp_attn import Qwen4ExpPLEMetadata
    from atom.model_ops.qwen4_exp import ple_layer

    class TinyEmbedding(torch.nn.Module):
        def __init__(self, config, *_args, **_kwargs):
            super().__init__()
            self.eos_token_id = config.eos_token_id
            self.ngram_size = config.ngram_size

        def forward(self, ids, _starts, _context):
            return torch.nn.functional.one_hot(ids % 8, 8).to(torch.bfloat16)

    class TorchProjection(torch.nn.Module):
        def __init__(self, inputs, outputs, *, bias=False, **_kwargs):
            super().__init__()
            self.linear = torch.nn.Linear(inputs, outputs, bias=bias)

        def forward(self, values, *, otype):
            return self.linear(values).to(otype)

    # Small weight backends avoid process-group/checkpoint setup. The PLE
    # constructor, forward, norms, gate, state writers and commit are real.
    monkeypatch.setattr(ple_layer, "Qwen4ExpNGramEmbedding", TinyEmbedding)
    monkeypatch.setattr(ple_layer, "ReplicatedLinear", TorchProjection)
    config = SimpleNamespace(
        hidden_size=8,
        hc_count=1,
        ple_embed_dim=8,
        ple_conv_kernel_size=4,
        ngram_size=3,
        eos_token_id=0,
        rms_norm_eps=1e-6,
    )
    torch.manual_seed(17)
    layer = ple_layer.Qwen4ExpPLELayer(config, max_total_tokens=6, max_num_reqs=2).to(
        device=DEVICE, dtype=torch.bfloat16
    )
    for parameter in layer.parameters():
        parameter.uniform_(-0.125, 0.125)
    rows, width, channels, history = 2, 3, 8, layer.conv_state_len
    ids = torch.arange(1, 7, device=DEVICE, dtype=torch.int64).reshape(rows, width)
    hidden = torch.randn(rows, width, channels, device=DEVICE, dtype=torch.bfloat16)
    slots = torch.tensor([3, 5], device=DEVICE, dtype=torch.int32)
    accepted = torch.tensor([1, 3], device=DEVICE, dtype=torch.int32)
    conv = torch.zeros(8, channels, history, device=DEVICE, dtype=torch.bfloat16)
    ngram = torch.zeros(8, 2, device=DEVICE, dtype=torch.int64)
    ref_conv, ref_ngram = conv.clone(), ngram.clone()
    scratch_conv = torch.full(
        (rows, channels, history + width), -77, device=DEVICE, dtype=torch.bfloat16
    )
    scratch_ngram = torch.full((rows, 2 + width), -77, device=DEVICE, dtype=torch.int64)
    metadata = Qwen4ExpPLEMetadata(
        query_start_loc=torch.arange(rows + 1, device=DEVICE, dtype=torch.int32)
        * width,
        ngram_state=ngram,
        conv_state=conv,
        state_indices_in=slots,
        state_indices_out=torch.arange(rows, device=DEVICE, dtype=torch.int32),
        has_initial_state=torch.zeros(rows, device=DEVICE, dtype=torch.bool),
        num_accepted_tokens=torch.zeros(rows, device=DEVICE, dtype=torch.int32),
        ngram_state_out=scratch_ngram,
        conv_state_out=scratch_conv,
    )
    speculative = layer.forward_with_state(
        hidden.flatten(0, 1), ids.flatten(), metadata
    ).reshape(rows, width, channels)
    assert torch.equal(conv, ref_conv) and torch.equal(ngram, ref_ngram)
    assert bool((scratch_conv != -77).all())
    assert bool((scratch_ngram != -77).all())

    for step in range(width):
        active_slots = slots.masked_fill(accepted <= step, -1)
        reference_metadata = Qwen4ExpPLEMetadata(
            query_start_loc=torch.arange(rows + 1, device=DEVICE, dtype=torch.int32),
            ngram_state=ref_ngram,
            conv_state=ref_conv,
            state_indices_in=active_slots,
            state_indices_out=active_slots,
            has_initial_state=torch.full(
                (rows,), step > 0, device=DEVICE, dtype=torch.bool
            ),
        )
        reference_output = layer.forward_with_state(
            hidden[:, step].contiguous(), ids[:, step].contiguous(), reference_metadata
        )
        active = accepted > step
        torch.testing.assert_close(
            speculative[active, step], reference_output[active], atol=0.016, rtol=0.016
        )
    commit_ple_spec_state(
        scratch_ngram,
        scratch_conv,
        metadata.state_indices_out,
        slots,
        accepted - 1,
        history_width=2,
        conv_state_len=history,
        dst_ngram_state=ngram,
        dst_conv_state=conv,
    )
    assert torch.equal(ngram, ref_ngram)
    torch.testing.assert_close(conv, ref_conv, atol=0, rtol=0)
