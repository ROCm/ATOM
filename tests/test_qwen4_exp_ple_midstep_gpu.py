# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A Qwen3.8 midstep checkpoint's PLE windows are the ones a forward ending
there leaves.

Under `ATOM_GDN_STATE_MIDSTEP=1` a prefill is not cut at its checkpoints: the
GDN layers copy conv and SSM state out of the full-length forward, and the PLE
layer writes its two windows for the same targets with
`write_ple_checkpoint_windows`, sliced out of the step's tokens. If those
windows differ from what `advance_ngram_state` and `dilated_causal_conv1d`
leave in a slot when the forward really ends at the target, a request resuming
from the checkpoint continues from a history its prefix never produced. Both
arms copy the same bf16 rows and int64 ids, so the bar is bit-exactness.
"""

import copy

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip(
        "exercises the PLE convolution and n-gram kernels; needs a real GPU",
        allow_module_level=True,
    )

from atom.model_ops.attentions.qwen4_exp_attn import Qwen4ExpPLEMetadata
from atom.model_ops.qwen4_exp.ops.ple import (
    advance_ngram_state,
    dilated_causal_conv1d,
    write_ple_checkpoint_windows,
)
from atom.model_ops.qwen4_exp.ple_layer import Qwen4ExpPLELayer

DEV = "cuda"
EOS = 7
CHANNELS = 48
KERNEL, DILATION = 4, 3  # Qwen3.8: ple_conv_kernel_size 4, ngram_size 3
HISTORY = (KERNEL - 1) * DILATION
NGRAM = DILATION - 1
NUM_SPEC = 3  # MTP widens both pools; a prefill reads and writes [0, width)
SLOTS = 8


def _pools():
    conv = torch.zeros(
        SLOTS, CHANNELS, HISTORY + NUM_SPEC, dtype=torch.bfloat16, device=DEV
    )
    ngram = torch.full((SLOTS, NGRAM + NUM_SPEC), EOS, dtype=torch.int64, device=DEV)
    return conv, ngram


def _i32(values):
    return torch.tensor(values, dtype=torch.int32, device=DEV)


def _step(ids, x, weight, conv, ngram, lens, src, dst, has):
    """One prefill step of the PLE windows: what `forward_with_state` runs."""
    starts = _i32([0] + torch.tensor(lens).cumsum(0).tolist())
    src, dst = _i32(src), _i32(dst)
    has = torch.tensor(has, dtype=torch.bool, device=DEV)
    context = advance_ngram_state(
        ids, starts, ngram, src, dst, has, EOS, history_width=NGRAM
    )
    out = dilated_causal_conv1d(x, weight, conv, starts, src, dst, has, DILATION)
    return starts, context, out


def _inputs(total, seed=0):
    torch.manual_seed(seed)
    ids = torch.randint(0, 1000, (total,), dtype=torch.int64, device=DEV)
    x = torch.randn(total, CHANNELS, dtype=torch.bfloat16, device=DEV)
    weight = torch.randn(CHANNELS, KERNEL, dtype=torch.bfloat16, device=DEV)
    return ids, x, weight


def _windows(conv, ngram, slot):
    return conv[slot, :, :HISTORY].clone(), ngram[slot, :NGRAM].clone()


def test_checkpoint_windows_match_a_forward_ending_there():
    """Two rows in one step, so a row's tokens start past another's: an
    interior target, one at the minimum offset and one at a row's end."""
    lens = [70, 50]
    ids, x, weight = _inputs(sum(lens))
    conv, ngram = _pools()
    starts, _, _ = _step(ids, x, weight, conv, ngram, lens, [0, 1], [0, 1], [0, 0])
    # (row, slot, offset): row 0 at 64, row 1 at HISTORY and at its end.
    targets = [(0, 4, 64), (1, 5, HISTORY), (1, 6, lens[1])]
    rows, slots, offs = (_i32(col) for col in zip(*targets))
    write_ple_checkpoint_windows(
        ids,
        x,
        ngram,
        conv,
        starts,
        rows,
        slots,
        offs,
        history_width=NGRAM,
        conv_state_len=HISTORY,
    )

    for row, slot, off in targets:
        begin = sum(lens[:row])
        ref_conv, ref_ngram = _pools()
        _step(
            ids[begin : begin + off],
            x[begin : begin + off],
            weight,
            ref_conv,
            ref_ngram,
            [off],
            [2],
            [2],
            [0],
        )
        got, want = _windows(conv, ngram, slot), _windows(ref_conv, ref_ngram, 2)
        assert torch.equal(got[0], want[0]), f"conv window of row {row} at {off}"
        assert torch.equal(got[1], want[1]), f"n-gram window of row {row} at {off}"

    # The end target equals the runtime slot the step itself left behind.
    got, want = _windows(conv, ngram, 6), _windows(conv, ngram, 1)
    assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])


def test_a_prefill_resumed_from_a_checkpoint_continues_bit_exactly():
    """What the checkpoint is for: resuming at 64 gives the tokens after it
    the outputs and the final windows of the uncut prefill."""
    total, cut = 70, 64
    ids, x, weight = _inputs(total, seed=1)
    conv, ngram = _pools()
    starts, _, full = _step(ids, x, weight, conv, ngram, [total], [0], [0], [0])
    write_ple_checkpoint_windows(
        ids,
        x,
        ngram,
        conv,
        starts,
        _i32([0]),
        _i32([3]),
        _i32([cut]),
        history_width=NGRAM,
        conv_state_len=HISTORY,
    )

    _, context, resumed = _step(
        ids[cut:], x[cut:], weight, conv, ngram, [total - cut], [3], [5], [1]
    )
    assert torch.equal(context[0], ids[cut - NGRAM : cut])
    assert torch.equal(resumed, full[cut:])
    got, want = _windows(conv, ngram, 5), _windows(conv, ngram, 0)
    assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])


def test_metadata_checkpoints_preserve_real_ple_forward_and_final_state():
    """Exercise the shared forward's writer call with production metadata.

    The checkpoint slot matches a prefix rerun, and enabling its write leaves
    the complete forward's output and final state unchanged.
    """

    class TinyEmbedding(torch.nn.Module):
        eos_token_id = 0
        ngram_size = 3

        def forward(self, ids, starts, context):
            return torch.nn.functional.one_hot(ids % 8, 8).to(torch.bfloat16)

    class IdentityProjection(torch.nn.Module):
        def forward(self, values, *, otype):
            return values.to(otype)

    # Keep the actual gate, n-gram and convolution kernels; only the weight
    # modules use tiny deterministic data.
    baseline = Qwen4ExpPLELayer.__new__(Qwen4ExpPLELayer)
    torch.nn.Module.__init__(baseline)
    baseline.hidden_size = 8
    baseline.hc_count = 1
    baseline.hc_hidden_size = 8
    baseline.short_conv_dilation = 3
    baseline.conv_state_len = 3
    baseline.ple_embedding = TinyEmbedding()
    baseline.key_proj = IdentityProjection()
    baseline.value_proj = IdentityProjection()
    baseline.norm_key = torch.nn.Identity()
    baseline.norm_query = torch.nn.Identity()
    baseline.norm_conv = torch.nn.Identity()
    baseline.conv1d = torch.nn.Conv1d(
        8, 8, 2, groups=8, dilation=3, padding=3, bias=False
    )
    with torch.no_grad():
        baseline.conv1d.weight.fill_(0.25)
    baseline = baseline.to(device=DEV, dtype=torch.bfloat16)
    checkpointed = copy.deepcopy(baseline)

    torch.manual_seed(2)
    hidden = torch.randn((70, 8), device=DEV, dtype=torch.bfloat16)
    ids = torch.arange(70, device=DEV, dtype=torch.int64)

    def make_metadata(checkpoint):
        return Qwen4ExpPLEMetadata(
            query_start_loc=_i32([0, 70]),
            ngram_state=torch.zeros((3, 2), device=DEV, dtype=torch.int64),
            conv_state=torch.zeros((3, 8, 3), device=DEV, dtype=torch.bfloat16),
            state_indices_in=_i32([0]),
            state_indices_out=_i32([2]),
            has_initial_state=torch.tensor([False], device=DEV),
            checkpoint_targets=(
                {"rows": _i32([0]), "slots": _i32([1]), "offs": _i32([64])}
                if checkpoint
                else None
            ),
        )

    plain_metadata, checkpoint_metadata = make_metadata(False), make_metadata(True)
    plain_output = baseline.forward_with_state(hidden, ids, plain_metadata)
    checkpoint_output = checkpointed.forward_with_state(
        hidden, ids, checkpoint_metadata
    )
    torch.testing.assert_close(checkpoint_output, plain_output, rtol=0, atol=0)
    torch.testing.assert_close(
        checkpoint_metadata.ngram_state[2],
        plain_metadata.ngram_state[2],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        checkpoint_metadata.conv_state[2], plain_metadata.conv_state[2], rtol=0, atol=0
    )
    torch.testing.assert_close(checkpoint_metadata.ngram_state[1], ids[62:64])
    prefix_metadata = make_metadata(False)
    prefix_metadata.query_start_loc = _i32([0, 64])
    baseline.forward_with_state(hidden[:64], ids[:64], prefix_metadata)
    torch.testing.assert_close(
        checkpoint_metadata.conv_state[1], prefix_metadata.conv_state[2], rtol=0, atol=0
    )


@pytest.mark.parametrize("reserve_maximum", [False, True])
def test_sglang_ple_verify_width_3_to_5_same_rows(reserve_maximum, monkeypatch):
    """Real PLE writers and commit after an eight-row width-3 graph capture.

    The normal adaptive path reserves width 5 up front. An older width-3
    binding must keep graph storage stable and use eager overflow at width 5.
    Both must match the histories of the complete accepted token stream.
    """
    from types import SimpleNamespace

    from atom.plugin.sglang import qwen4_exp_bridge as bridge

    model = torch.nn.Linear(1, 1, device=DEV)
    config = SimpleNamespace(
        hf_config=SimpleNamespace(
            hidden_size=CHANNELS,
            hc_count=1,
            ngram_size=DILATION,
            ple_conv_kernel_size=KERNEL,
            ple_layer_ids=[0],
            eos_token_id=EOS,
        ),
        torch_dtype=torch.bfloat16,
    )

    class VerifyMode:
        def is_decode_or_idle(self):
            return False

        def is_extend(self):
            return True

        def is_target_verify(self):
            return True

        def is_draft_extend_v2(self):
            return False

    monkeypatch.setattr(bridge, "_DECODE_GRAPH", bridge._Qwen4ExpDecodeGraphBuffers())
    monkeypatch.setattr(
        bridge, "_get_qsa_graph_max_tokens_per_req", lambda: 5 if reserve_maximum else 3
    )
    monkeypatch.setattr(bridge, "_get_cuda_graph_max_bs", lambda: 8)
    monkeypatch.setattr(bridge, "_server_args", lambda: None)
    monkeypatch.setattr(bridge, "_resolve_ple_req_pool", lambda fb: None)
    monkeypatch.setattr(bridge, "_ple_state_pool_slots", lambda fb, idx: 16)
    monkeypatch.setattr(bridge, "_pp_spec_stable_rows_enabled", lambda: False)
    monkeypatch.setattr(bridge, "_use_decode_graph_buffers", lambda fb: True)
    bridge._DECODE_GRAPH.allocate_once(
        max_bs=8, max_tokens=40, max_pages=1, device=torch.device(DEV)
    )
    slots = torch.arange(8, 16, dtype=torch.int32, device=DEV)
    starts = torch.arange(9, dtype=torch.int32, device=DEV)
    monkeypatch.setattr(
        bridge, "_linear_static_ple_slots", lambda fb, md: (starts, slots)
    )
    fb = SimpleNamespace(
        forward_mode=VerifyMode(),
        batch_size=8,
        spec_info=SimpleNamespace(draft_token_num=3),
    )
    weight = torch.ones(CHANNELS, KERNEL, dtype=torch.bfloat16, device=DEV)
    all_ids, all_x = [], []
    captured = None
    for width in (3, 5):
        fb.spec_info.draft_token_num = width
        starts.copy_(torch.arange(9, dtype=torch.int32, device=DEV) * width)
        ids = (
            torch.arange(8 * width, dtype=torch.int64, device=DEV).reshape(8, width)
            + width * 100
        )
        x = ids.to(torch.bfloat16).reshape(-1, 1).expand(-1, CHANNELS).contiguous()
        md = bridge.build_ple_metadata(
            config,
            fb,
            torch.arange(8 * width, device=DEV),
            model=model,
            gdn_metadata=None,
        )
        if captured is None:
            captured = (
                model._atom_ple_conv_spec_state,
                model._atom_ple_ngram_spec_state,
            )
        else:
            assert model._atom_ple_conv_spec_state is captured[0]
            assert model._atom_ple_ngram_spec_state is captured[1]
            assert (md.conv_state_out is captured[0]) == reserve_maximum
            assert (md.ngram_state_out is captured[1]) == reserve_maximum

        def verify(ids=ids, md=md, x=x):
            advance_ngram_state(
                ids.flatten(),
                md.query_start_loc,
                md.ngram_state,
                md.state_indices_in,
                md.state_indices_out,
                md.has_initial_state,
                EOS,
                history_width=NGRAM,
                num_accepted_tokens=md.num_accepted_tokens,
                state_out=md.ngram_state_out,
            )
            dilated_causal_conv1d(
                x,
                weight,
                md.conv_state,
                md.query_start_loc,
                md.state_indices_in,
                md.state_indices_out,
                md.has_initial_state,
                DILATION,
                num_accepted_tokens=md.num_accepted_tokens,
                state_out=md.conv_state_out,
            )

        # Width 3 is actually captured; width 5 either reuses the reserved
        # capacity in another capture or takes the non-capturing overflow path.
        if width == 3 or reserve_maximum:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                verify()  # compile/warm the real kernels before capture
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                verify()
            graph.replay()
        else:
            verify()
        bridge.commit_ple_state_after_mtp_verify(
            model, slots, torch.full((8,), width - 1, dtype=torch.int64, device=DEV)
        )
        all_ids.append(ids)
        all_x.append(x.reshape(8, width, CHANNELS))
        expected_ids = torch.cat(all_ids, dim=1)[:, -NGRAM:]
        tokens = torch.cat(all_x, dim=1)
        expected_conv = torch.cat(
            (torch.zeros(8, HISTORY, CHANNELS, dtype=x.dtype, device=DEV), tokens),
            dim=1,
        )[:, -HISTORY:].transpose(1, 2)
        assert torch.equal(model._atom_ple_ngram_state[8:], expected_ids)
        assert torch.equal(model._atom_ple_conv_state[8:], expected_conv)
