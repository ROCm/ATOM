# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The split-attention reduce kernels of the Muse FP8 stack (`muse_triton`,
`muse_balanced_attn`) and their small index helpers, run on the CPU interpreter
(`triton_cpu_emulator`) and checked against float64 references and brute-force
enumerations written apart from the kernel source.

Partial results of segments a sequence does not use are filled with NaN, so a read
of one -- a wrong segment count, a missing mask -- shows in the output.  The
attention kernels that produce the partials (gluon / aggregate based) need a GPU.
"""

import math
from types import SimpleNamespace

import pytest
import torch
import triton_cpu_emulator as emu
from muse_cpu_stack import e4m3_round, muse_stack, triton_config_helpers


@pytest.fixture(scope="module")
def stack():
    with muse_stack() as modules:
        yield modules


def attention_config(**override):
    with triton_config_helpers() as module:
        args = {
            "NUM_QUERY_HEADS": 32,
            "NUM_QUERIES_PER_KV": 8,
            "BLOCK_SIZE": 16,
            "TILE_SIZE": 64,
            "HEAD_SIZE_PADDED": 64,
            "V_HEAD_SIZE_PADDED": 64,
            "BLOCK_Q": 8,
            "BLOCK_M": 64,
            "USE_ALIBI_SLOPES": False,
            "USE_QQ_BIAS": False,
            "USE_SOFTCAP": False,
            "USE_SINKS": False,
            "SLIDING_WINDOW": 0,
            "BIDIRECTIONAL_QUERY_BLOCK": False,
            "ALL_DECODE": False,
            "SHUFFLED_KV_CACHE": True,
            "SPLIT_UNMASKED_LOOP": False,
            "K_WIDTH": 16,
            "NUM_SEGMENTS_PER_SEQ": 4,
            "stride_k_cache_3": 16,
            "stride_v_cache_3": 16,
        }
        args.update(override)
        return module.AttentionConfig(**args)


@pytest.mark.parametrize(
    "tile,block,slot_size,slots",
    [
        (64, 16, 16, 4),
        (64, 64, 64, 1),
        (64, 128, 64, 1),
        (128, 32, 32, 4),
        (16, 16, 16, 1),
    ],
)
def test_attention_config_splits_a_tile_into_slots_within_one_page(
    tile, block, slot_size, slots
):
    cfg = attention_config(TILE_SIZE=tile, BLOCK_SIZE=block)
    assert (cfg.SLOT_SIZE, cfg.NUM_SLOTS) == (slot_size, slots)
    assert cfg.SLOT_SIZE * cfg.NUM_SLOTS == tile


@pytest.mark.parametrize("all_decode,modifier", [(True, ".cg"), (False, "")])
def test_attention_config_caches_kv_only_for_decode_launches(all_decode, modifier):
    cfg = attention_config(ALL_DECODE=all_decode)
    assert cfg.KV_CACHE_MODIFIER == modifier
    assert cfg.RCP_LN2 == pytest.approx(1 / 0.6931471805599453, rel=1e-15)
    assert (cfg.stride_k_cache_3, cfg.stride_v_cache_3) == (16, 16)


@pytest.fixture
def mt(stack, monkeypatch):
    """`muse_triton` on the interpreter."""
    module = stack["muse_triton"]
    emu.emulate(
        monkeypatch,
        module,
        "reduce_segments",
        "attention_output_gate_rows",
        "attention_output_head_norm_gate",
        "unified_attention_3d_split_rebalance_kernel",
    )
    return module


@pytest.fixture
def balanced(stack, mt, monkeypatch):
    """`muse_balanced_attn` on the interpreter; ``_head_rms_gate`` -- AITER's, which
    a CPU host cannot import -- is the same epilogue `muse_triton` carries."""
    module = stack["muse_balanced_attn"]
    emu.emulate(monkeypatch, module, "_d1_reduce_kernel")
    monkeypatch.setattr(module, "_head_rms_gate", mt._head_rms_gate)
    return module


def _ceil_div(a, b):
    return -(-a // b)


def _visible_tiles(seq_len, query_len, tile, window):
    """(first tile, tile count) holding a key some row of the sequence's last
    ``query_len`` rows sees: row ``r`` is at position ``seq_len - query_len + r`` and
    sees the ``window`` keys up to and including its own."""
    keys = set()
    for row in range(query_len):
        position = seq_len - query_len + row
        keys.update(range(max(0, position - window + 1), position + 1))
    tiles = sorted({key // tile for key in keys})
    assert tiles == list(range(tiles[0], tiles[-1] + 1))
    return tiles[0], len(tiles)


# ---- index helpers -----------------------------------------------------------------


def test_split_window_tiles_covers_exactly_the_tiles_a_row_can_see(mt):
    for seq_len in (1, 7, 8, 15, 16, 17, 100, 2048, 2049, 5000):
        for query_len in (1, 8):
            if query_len > seq_len:
                continue
            for tile in (16, 64):
                for window in (1, 8, 64, 2048):
                    first, count = mt.split_window_tiles(
                        seq_len, query_len, tile, window
                    )
                    assert (int(first), int(count)) == _visible_tiles(
                        seq_len, query_len, tile, window
                    ), (seq_len, query_len, tile, window)


@pytest.mark.parametrize("q_block_mode", [False, True])
def test_find_seq_idx_finds_the_sequence_owning_a_token_or_query_block(
    mt, q_block_mode
):
    cu = torch.tensor([0, 3, 3, 10, 17, 17, 40], dtype=torch.int32)
    num_seqs, block_q = 6, 4
    ptr = emu.Pointer.of(cu)
    if q_block_mode:
        # sequence i owns the query blocks from cu[i] // block_q + i
        starts = [int(cu[i]) // block_q + i for i in range(num_seqs)]
        targets = range(starts[-1] + 8)
    else:
        starts = [int(cu[i]) for i in range(num_seqs)]
        targets = range(40)
    for target in targets:
        want = max(i for i in range(num_seqs) if starts[i] <= target)
        got = mt.find_seq_idx(ptr, target, num_seqs, block_q, q_block_mode)
        assert int(got) == want, (target, int(got), want)


def test_cdiv_fn_is_the_ceiling_of_the_quotient(mt):
    for x in range(70):
        for y in (1, 2, 3, 16, 64):
            assert int(mt.cdiv_fn(emu._wrap(torch.tensor(x)), y)) == math.ceil(x / y)


def test_fast_exp_is_e_to_the_x(mt):
    x = emu._wrap(torch.linspace(-30.0, 30.0, 121))
    torch.testing.assert_close(
        mt.fast_exp(x).double(), torch.exp(x.double()), rtol=1e-5, atol=0
    )


@pytest.mark.parametrize("cap", [1.0, 10.0, 30.0, 50.0])
def test_apply_softcap_is_cap_times_tanh_of_the_log2_scaled_score(mt, cap):
    # the scores are scaled by log2(e) -- the kernels exponentiate with exp2 -- so
    # the cap is cap * tanh(ln2 * score / cap), odd, and never past +-cap
    score = torch.linspace(-60.0, 60.0, 121)
    got = mt.apply_softcap(emu._wrap(score), cap)
    want = cap * torch.tanh(score.double() / cap * math.log(2))
    torch.testing.assert_close(got.double(), want, rtol=1e-5, atol=1e-5)
    assert bool((got.abs() <= cap).all())
    assert float(mt.apply_softcap(emu._wrap(torch.zeros(1)), cap)) == 0.0


def test_initial_row_max_starts_from_the_sink_only_in_the_first_segment(mt):
    sink = torch.tensor([0.5, -1.0, 2.0, 3.0], dtype=torch.bfloat16)
    rows = emu._wrap(torch.arange(4))
    live = emu._wrap(torch.tensor([True, True, False, True]))
    rcp_ln2 = 1 / math.log(2)
    cfg = SimpleNamespace(
        BLOCK_M=4, USE_SINKS=True, NUM_SEGMENTS_PER_SEQ=4, RCP_LN2=rcp_ln2
    )
    first = mt.initial_row_max(cfg, emu.Pointer.of(sink), rows, live, 0)
    # a sink is exponentiated by exp2 like the scores: prescaled by log2(e); rows
    # past the query mask have none
    want = [0.5 * rcp_ln2, -1.0 * rcp_ln2, -math.inf, 3.0 * rcp_ln2]
    torch.testing.assert_close(first.double(), torch.tensor(want, dtype=torch.float64))
    later = mt.initial_row_max(cfg, emu.Pointer.of(sink), rows, live, 1)
    assert later.tolist() == [-math.inf] * 4
    cfg.NUM_SEGMENTS_PER_SEQ = 2  # two segments: still only the first holds the sink
    two_first = mt.initial_row_max(cfg, emu.Pointer.of(sink), rows, live, 0)
    assert torch.equal(two_first, first)
    two_later = mt.initial_row_max(cfg, emu.Pointer.of(sink), rows, live, 1)
    assert two_later.tolist() == [-math.inf] * 4
    cfg.NUM_SEGMENTS_PER_SEQ = 1  # unsplit: the one segment holds the sink
    only = mt.initial_row_max(cfg, emu.Pointer.of(sink), rows, live, 0)
    assert torch.equal(only, first)
    cfg.USE_SINKS = False
    none = mt.initial_row_max(cfg, emu.Pointer.of(sink), rows, live, 0)
    assert none.tolist() == [-math.inf] * 4


def test_floor_div_pos_rounds_toward_minus_infinity_under_c_division(mt):
    a = emu._wrap(torch.arange(-40, 41, dtype=torch.int32))
    for b in (1, 3, 8, 64):
        got = mt._floor_div_pos(a, b)
        want = torch.tensor([x // b for x in range(-40, 41)], dtype=torch.int64)
        assert torch.equal(got.to(torch.int64), want), b


@pytest.mark.parametrize(
    "lengths,stride,tile,programs,min_tiles,max_tiles,kv_heads,block",
    [
        ([100, 17, 300], 1, 16, 64, 1, 1000, 4, 4),
        ([0, 0], 1, 16, 64, 3, 50, 2, 8),  # nothing to read: the floor
        ([335_000] * 5, 1, 64, 16, 1, 40, 4, 2),  # the ceiling
        (
            list(range(1, 40)),
            2,
            8,
            17,
            2,
            10_000,
            3,
            8,
        ),  # more sequences than BLOCK, strided
    ],
)
def test_rebalance_kernel_is_the_torch_expression_it_replaces(
    mt, lengths, stride, tile, programs, min_tiles, max_tiles, kv_heads, block
):
    seqused = torch.zeros(len(lengths) * stride, dtype=torch.int32)
    seqused[::stride] = torch.tensor(lengths, dtype=torch.int32)
    out = torch.full((1,), -7, dtype=torch.int32)
    mt.unified_attention_3d_split_rebalance_kernel[(1,)](
        seqused,
        out,
        len(lengths),
        stride,
        kv_heads,
        tile,
        programs,
        min_tiles,
        max_tiles,
        block,
    )
    values = torch.tensor(lengths, dtype=torch.int64)
    tiles = ((values + tile - 1) // tile).sum() * kv_heads
    want = torch.clamp((tiles + programs - 1) // programs, min_tiles, max_tiles)
    assert out.dtype == torch.int32 and int(out) == int(want)


def test_kernel_name_repr_keeps_the_2d_and_3d_kernel_names(mt, monkeypatch):
    monkeypatch.setattr(mt, "kernel_unified_attention_3d_repr", lambda spec: "3d name")
    monkeypatch.setattr(mt, "_kernel_unified_attention_2d_repr", lambda spec: "2d name")
    for constants, want in (
        ({"GRID_3D": True}, "3d name"),
        ({"GRID_3D": False}, "2d name"),
        ({}, "2d name"),
    ):
        assert (
            mt._kernel_unified_attention_repr(SimpleNamespace(constants=constants))
            == want
        )


def test_head_rms_gate_is_rms_norm_times_sigmoid(mt):
    generator = torch.Generator().manual_seed(4)
    o = (torch.randn(64, generator=generator) * 3).to(torch.bfloat16).float()
    g = torch.randn(64, generator=generator) * 2
    got = mt._head_rms_gate(emu._wrap(o), emu._wrap(g), 1e-6, 64)
    want = (
        o.double()
        * torch.rsqrt((o.double() ** 2).mean() + 1e-6)
        * torch.sigmoid(g.double())
    )
    torch.testing.assert_close(got.double(), want, rtol=1e-5, atol=1e-6)


# ---- reduce_segments ---------------------------------------------------------------

REDUCE_HEADS = 3
REDUCE_TILE = 16
REDUCE_SEGMENTS = 4
REDUCE_V = 64


def _reduce_case(
    seq_lens,
    q_lens,
    seed,
    v_size=REDUCE_V,
    v_padded=REDUCE_V,
    window=0,
    tiles_per_segment=None,
):
    """Random per-segment partials; the segments a sequence does not use are NaN."""
    generator = torch.Generator().manual_seed(seed)
    cu = torch.tensor([0] + list(torch.tensor(q_lens).cumsum(0)), dtype=torch.int32)
    tokens = int(cu[-1])
    shape = (tokens, REDUCE_HEADS, REDUCE_SEGMENTS)
    seg_max = torch.randn(shape, generator=generator) * 2
    seg_sum = torch.rand(shape, generator=generator) + 0.5
    seg_out = torch.randn(*shape, v_padded, generator=generator)
    seg_out[..., v_size:] = float("nan")  # padding columns
    active = []
    for seq, (seq_len, q_len) in enumerate(zip(seq_lens, q_lens)):
        if window > 0:
            _, tiles = _visible_tiles(seq_len, q_len, REDUCE_TILE, window)
        else:
            tiles = _ceil_div(seq_len, REDUCE_TILE)
        per_segment = tiles_per_segment or _ceil_div(tiles, REDUCE_SEGMENTS)
        count = _ceil_div(tiles, per_segment)
        active.append(count)
        rows = slice(int(cu[seq]), int(cu[seq + 1]))
        seg_max[rows, :, count:] = float("nan")
        seg_sum[rows, :, count:] = float("nan")
        seg_out[rows, :, count:, :] = float("nan")
    return (
        cu,
        torch.tensor(seq_lens, dtype=torch.int32),
        seg_max,
        seg_sum,
        seg_out,
        active,
    )


def _merge_reference(cu, seg_max, seg_sum, seg_out, active, v_size):
    """The softmax merge of a sequence's active segments, float64."""
    tokens = seg_max.shape[0]
    out = torch.zeros(tokens, REDUCE_HEADS, v_size, dtype=torch.float64)
    for seq, count in enumerate(active):
        for token in range(int(cu[seq]), int(cu[seq + 1])):
            for head in range(REDUCE_HEADS):
                m = seg_max[token, head, :count].double()
                weight = torch.exp2(m - m.max())
                denominator = (seg_sum[token, head, :count].double() * weight).sum()
                numerator = (
                    seg_out[token, head, :count, :v_size].double() * weight[:, None]
                ).sum(0)
                out[token, head] = numerator / denominator
    return out


def _launch_reduce(
    mt, cu, seq_lens, seg_max, seg_sum, seg_out, out, *, v_size, v_padded, **kwargs
):
    tokens = (
        seg_max.shape[0]
        if kwargs.get("rows_ptr") is None
        else kwargs["rows_ptr"].numel()
    )
    block_d = kwargs.get("BLOCK_D", 0)
    grid = (tokens, REDUCE_HEADS) + ((v_padded // block_d,) if block_d else ())
    launch = {
        "output_ptr": out,
        "segm_output_ptr": seg_out,
        "segm_max_ptr": seg_max,
        "segm_expsum_ptr": seg_sum,
        "seq_lens_ptr": seq_lens,
        "num_seqs": len(seq_lens),
        "num_query_heads": REDUCE_HEADS,
        "out_scale_ptr": None,
        "segm_tiles_ptr": None,
        "output_stride_0": out.stride(0),
        "output_stride_1": out.stride(1),
        "block_table_stride": 0,
        "TILE_SIZE": REDUCE_TILE,
        "HEAD_SIZE": v_size,
        "HEAD_SIZE_PADDED": v_padded,
        "V_HEAD_SIZE": v_size,
        "V_HEAD_SIZE_PADDED": v_padded,
        "query_start_len_ptr": cu,
        "BLOCK_Q": 1,
        "NUM_SEGMENTS_PER_SEQ": REDUCE_SEGMENTS,
    }
    launch.update(kwargs)
    mt.reduce_segments[grid](**launch)


SEQ_LENS, Q_LENS = [100, 17, 300], [2, 1, 4]  # active segments 4, 2, 4 at 16-key tiles


@pytest.mark.parametrize(
    "variant",
    [
        {},  # all segments in one step
        {"SEGMENT_BLOCK": 2},  # a loop of two-segment steps
        {"SEGMENT_BLOCK": 4},
        {"BLOCK_D": 32},  # the head dim split over grid axis 2
        {"SEGMENT_BLOCK": 2, "BLOCK_D": 16},
    ],
    ids=["single", "loop2", "loop4", "block_d32", "loop2-block_d16"],
)
def test_reduce_segments_merges_only_the_active_segments(mt, variant):
    cu, seq_lens, seg_max, seg_sum, seg_out, active = _reduce_case(
        SEQ_LENS, Q_LENS, seed=1
    )
    assert active == [4, 2, 4]
    out = torch.full((7, REDUCE_HEADS, REDUCE_V), -9.0)
    _launch_reduce(
        mt,
        cu,
        seq_lens,
        seg_max,
        seg_sum,
        seg_out,
        out,
        v_size=REDUCE_V,
        v_padded=REDUCE_V,
        **variant,
    )
    want = _merge_reference(cu, seg_max, seg_sum, seg_out, active, REDUCE_V)
    torch.testing.assert_close(out.double(), want, rtol=1e-5, atol=1e-6)


ODD_SEQ_LENS, ODD_Q_LENS = [10, 144, 80], [1, 2, 1]  # active segments 1, 3, 3


@pytest.mark.parametrize(
    "variant",
    [{}, {"SEGMENT_BLOCK": 2}, {"SEGMENT_BLOCK": 2, "BLOCK_D": 16}],
    ids=["single", "loop2", "loop2-block_d16"],
)
def test_reduce_segments_merges_a_last_step_that_is_only_partly_filled(mt, variant):
    # a sequence with one segment, and two with three: the two-segment loop's last
    # step holds one live segment (or, for the first sequence, is the only step)
    cu, seq_lens, seg_max, seg_sum, seg_out, active = _reduce_case(
        ODD_SEQ_LENS, ODD_Q_LENS, seed=5
    )
    assert active == [1, 3, 3]
    out = torch.full((4, REDUCE_HEADS, REDUCE_V), -9.0)
    _launch_reduce(
        mt,
        cu,
        seq_lens,
        seg_max,
        seg_sum,
        seg_out,
        out,
        v_size=REDUCE_V,
        v_padded=REDUCE_V,
        **variant,
    )
    want = _merge_reference(cu, seg_max, seg_sum, seg_out, active, REDUCE_V)
    torch.testing.assert_close(out.double(), want, rtol=1e-5, atol=1e-6)


def test_reduce_segments_with_a_given_tiles_per_segment(mt):
    # the rebalanced split: every segment holds the same number of tiles, read from a
    # one-element tensor; 100 / 17 / 300 keys are 7 / 2 / 19 tiles of 16
    cu, seq_lens, seg_max, seg_sum, seg_out, active = _reduce_case(
        SEQ_LENS, Q_LENS, seed=6, tiles_per_segment=5
    )
    assert active == [2, 1, 4]
    out = torch.full((7, REDUCE_HEADS, REDUCE_V), -9.0)
    _launch_reduce(
        mt,
        cu,
        seq_lens,
        seg_max,
        seg_sum,
        seg_out,
        out,
        v_size=REDUCE_V,
        v_padded=REDUCE_V,
        segm_tiles_ptr=torch.tensor([5], dtype=torch.int32),
    )
    want = _merge_reference(cu, seg_max, seg_sum, seg_out, active, REDUCE_V)
    torch.testing.assert_close(out.double(), want, rtol=1e-5, atol=1e-6)


def test_reduce_segments_leaves_padded_head_columns_alone(mt):
    v_size, v_padded = 48, 64
    cu, seq_lens, seg_max, seg_sum, seg_out, active = _reduce_case(
        SEQ_LENS, Q_LENS, seed=2, v_size=v_size, v_padded=v_padded
    )
    out = torch.full((7, REDUCE_HEADS, v_size), -9.0)
    _launch_reduce(
        mt,
        cu,
        seq_lens,
        seg_max,
        seg_sum,
        seg_out,
        out,
        v_size=v_size,
        v_padded=v_padded,
    )
    want = _merge_reference(cu, seg_max, seg_sum, seg_out, active, v_size)
    torch.testing.assert_close(out.double(), want, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("window", [24, 64, 1000])
def test_reduce_segments_carves_the_sliding_window_like_the_producer(mt, window):
    cu, seq_lens, seg_max, seg_sum, seg_out, active = _reduce_case(
        SEQ_LENS, Q_LENS, seed=3, window=window
    )
    out = torch.full((7, REDUCE_HEADS, REDUCE_V), -9.0)
    _launch_reduce(
        mt,
        cu,
        seq_lens,
        seg_max,
        seg_sum,
        seg_out,
        out,
        v_size=REDUCE_V,
        v_padded=REDUCE_V,
        SLIDING_WINDOW=window,
    )
    want = _merge_reference(cu, seg_max, seg_sum, seg_out, active, REDUCE_V)
    torch.testing.assert_close(out.double(), want, rtol=1e-5, atol=1e-6)


def test_reduce_segments_with_the_muse_gate_epilogue(mt):
    cu, seq_lens, seg_max, seg_sum, seg_out, active = _reduce_case(
        SEQ_LENS, Q_LENS, seed=4
    )
    generator = torch.Generator().manual_seed(40)
    gate_wide = (
        torch.randn(7, REDUCE_HEADS * REDUCE_V + 24, generator=generator) * 2
    ).to(torch.bfloat16)
    gate = gate_wide[
        :, : REDUCE_HEADS * REDUCE_V
    ]  # a view: a row stride beyond its width
    out = torch.full((7, REDUCE_HEADS, REDUCE_V), -9.0)
    _launch_reduce(
        mt,
        cu,
        seq_lens,
        seg_max,
        seg_sum,
        seg_out,
        out,
        v_size=REDUCE_V,
        v_padded=REDUCE_V,
        gate_ptr=gate,
        gate_stride_0=gate.stride(0),
        GATE_NORM_EPS=1e-6,
    )
    merged = _merge_reference(cu, seg_max, seg_sum, seg_out, active, REDUCE_V)
    g = gate.double().reshape(7, REDUCE_HEADS, REDUCE_V)
    want = (
        merged
        * torch.rsqrt((merged**2).mean(-1, keepdim=True) + 1e-6)
        * torch.sigmoid(g)
    )
    torch.testing.assert_close(out.double(), want, rtol=1e-4, atol=1e-5)


def test_reduce_segments_with_the_plain_sigmoid_gate(mt):
    cu, seq_lens, seg_max, seg_sum, seg_out, active = _reduce_case(
        SEQ_LENS, Q_LENS, seed=5
    )
    generator = torch.Generator().manual_seed(50)
    gate = (torch.randn(7, REDUCE_HEADS * REDUCE_V, generator=generator) * 2).to(
        torch.bfloat16
    )
    out = torch.full((7, REDUCE_HEADS, REDUCE_V), -9.0)
    _launch_reduce(
        mt,
        cu,
        seq_lens,
        seg_max,
        seg_sum,
        seg_out,
        out,
        v_size=REDUCE_V,
        v_padded=REDUCE_V,
        gate_ptr=gate,
        gate_stride_0=gate.stride(0),
    )
    merged = _merge_reference(cu, seg_max, seg_sum, seg_out, active, REDUCE_V)
    # the sigmoid rounded to the gate's dtype first, as the unfused ops do
    sig = torch.sigmoid(gate).float().double().reshape(7, REDUCE_HEADS, REDUCE_V)
    torch.testing.assert_close(out.double(), merged * sig, rtol=1e-5, atol=1e-6)


def test_reduce_segments_reduces_only_the_rows_it_is_given(mt):
    cu, seq_lens, seg_max, seg_sum, seg_out, active = _reduce_case(
        SEQ_LENS, Q_LENS, seed=6
    )
    rows = torch.tensor([6, 0, 3], dtype=torch.int32)
    out = torch.full((3, REDUCE_HEADS, REDUCE_V), -9.0)
    _launch_reduce(
        mt,
        cu,
        seq_lens,
        seg_max,
        seg_sum,
        seg_out,
        out,
        v_size=REDUCE_V,
        v_padded=REDUCE_V,
        rows_ptr=rows,
    )
    want = _merge_reference(cu, seg_max, seg_sum, seg_out, active, REDUCE_V)
    torch.testing.assert_close(out.double(), want[rows.long()], rtol=1e-5, atol=1e-6)


def test_reduce_segments_scales_and_clamps_into_an_fp8_output(mt):
    cu, seq_lens, seg_max, seg_sum, seg_out, active = _reduce_case(
        SEQ_LENS, Q_LENS, seed=7
    )
    seg_out = seg_out * 300  # past the E4M3 range after the 1 / 0.5 output scale
    out = torch.zeros(7, REDUCE_HEADS, REDUCE_V, dtype=torch.float8_e4m3fn)
    scale = torch.tensor([0.5])
    _launch_reduce(
        mt,
        cu,
        seq_lens,
        seg_max,
        seg_sum,
        seg_out,
        out,
        v_size=REDUCE_V,
        v_padded=REDUCE_V,
        out_scale_ptr=scale,
    )
    merged = _merge_reference(cu, seg_max, seg_sum, seg_out, active, REDUCE_V)
    want = e4m3_round(torch.clamp(merged * 2.0, -448.0, 448.0).float())
    assert torch.equal(out.view(torch.uint8), want)


# ---- the epilogue kernels for attention that ends without the split reduce -----------


def test_attention_output_gate_rows_is_x_times_the_rounded_sigmoid(mt):
    generator = torch.Generator().manual_seed(8)
    width, tokens = 200, 5
    x_wide = (torch.randn(tokens, width + 8, generator=generator) * 2).to(
        torch.bfloat16
    )
    gate_wide = (torch.randn(tokens, width + 16, generator=generator) * 2).to(
        torch.bfloat16
    )
    x, gate = x_wide[:, :width], gate_wide[:, :width]
    rows = torch.tensor([4, 0, 2], dtype=torch.int32)
    block = 64
    grid = (3, _ceil_div(width, block))
    out = torch.zeros(3, width, dtype=torch.bfloat16)
    mt.attention_output_gate_rows[grid](
        out, x, gate, rows, x.stride(0), gate.stride(0), out.stride(0), width, block
    )
    assert torch.equal(out, x[rows.long()] * torch.sigmoid(gate[rows.long()]))
    # no gate, every row in order: a copy
    plain = torch.zeros(tokens, width, dtype=torch.bfloat16)
    mt.attention_output_gate_rows[(tokens, _ceil_div(width, block))](
        plain, x, None, None, x.stride(0), 0, plain.stride(0), width, block
    )
    assert torch.equal(plain, x)


def test_attention_output_head_norm_gate_per_64_wide_head(mt):
    generator = torch.Generator().manual_seed(9)
    heads, tokens = 3, 4
    x = (torch.randn(tokens, heads * 64, generator=generator) * 3).to(torch.bfloat16)
    gate = (torch.randn(tokens, heads * 64, generator=generator) * 2).to(torch.bfloat16)
    out = torch.zeros(tokens, heads * 64)
    mt.attention_output_head_norm_gate[(tokens, heads)](
        out, x, gate, x.stride(0), gate.stride(0), out.stride(0), 1e-6
    )
    xh = x.double().reshape(tokens, heads, 64)
    want = xh * torch.rsqrt((xh**2).mean(-1, keepdim=True) + 1e-6)
    want = want * torch.sigmoid(gate.double().reshape(tokens, heads, 64))
    torch.testing.assert_close(
        out.double().reshape(tokens, heads, 64), want, rtol=1e-5, atol=1e-6
    )


# ---- the balanced verify reduce ----------------------------------------------------

BAL_KV_HEADS, BAL_NQ, BAL_BLOCK_M, BAL_HEAD, BAL_Q = 4, 8, 64, 64, 8
BAL_TARGET, BAL_MID, BAL_ONE, BAL_MID_MAX, BAL_MIN_TILES = 896, 1024, 512, 5, 8


def _balanced_plan(seq_lens, tile):
    """Tiles per slot and each sequence's slot count / first slot, as the plan kernel
    in the main kernel computes them: tiles per slot = ceil(all tiles * kv_heads /
    target programs) (the target by how many sequences are live), at least
    ``MIN_TILES``; a sequence of t tiles gets ceil(t / tiles per slot) slots."""
    tiles = [_ceil_div(n, tile) for n in seq_lens]
    live = sum(1 for n in seq_lens if n > 0)
    target = BAL_ONE if live <= 1 else BAL_MID if live <= BAL_MID_MAX else BAL_TARGET
    per_slot = max(_ceil_div(sum(tiles) * BAL_KV_HEADS, target), BAL_MIN_TILES)
    counts = [_ceil_div(t, per_slot) for t in tiles]
    firsts = [sum(counts[:i]) for i in range(len(counts))]
    return per_slot, counts, firsts


def _balanced_case(seq_lens, tile, seed):
    generator = torch.Generator().manual_seed(seed)
    _per_slot, counts, firsts = _balanced_plan(seq_lens, tile)
    slots_grid = max(BAL_TARGET, BAL_MID, BAL_ONE) // BAL_KV_HEADS + len(seq_lens)
    rows = slots_grid * BAL_KV_HEADS * BAL_BLOCK_M
    p_m = torch.full((rows,), float("nan"))
    p_l = torch.full((rows,), float("nan"))
    p_acc = torch.full((rows * BAL_HEAD,), float("nan"))
    for count, first in zip(counts, firsts):  # only the live slots hold data
        for slot in range(first, first + count):
            begin = slot * BAL_KV_HEADS * BAL_BLOCK_M
            end = begin + BAL_KV_HEADS * BAL_BLOCK_M
            p_m[begin:end] = torch.randn(end - begin, generator=generator) * 2
            p_l[begin:end] = torch.rand(end - begin, generator=generator) + 0.5
            p_acc[begin * BAL_HEAD : end * BAL_HEAD] = torch.randn(
                (end - begin) * BAL_HEAD, generator=generator
            )
    return p_acc, p_m, p_l, counts, firsts


def _balanced_reference(seq_lens, p_acc, p_m, p_l, counts, firsts):
    tokens = len(seq_lens) * BAL_Q
    out = torch.zeros(tokens, BAL_KV_HEADS * BAL_NQ, BAL_HEAD, dtype=torch.float64)
    for token in range(tokens):
        seq, qi = divmod(token, BAL_Q)
        for head in range(BAL_KV_HEADS * BAL_NQ):
            kv_head, within = divmod(head, BAL_NQ)
            m = qi * BAL_NQ + within  # the query row inside the 64-row block
            rows = [
                ((firsts[seq] + s) * BAL_KV_HEADS + kv_head) * BAL_BLOCK_M + m
                for s in range(counts[seq])
            ]
            if not rows:
                continue
            ms = torch.stack([p_m[r] for r in rows]).double()
            weight = torch.exp2(ms - ms.max())
            denominator = sum(float(p_l[r]) * float(w) for r, w in zip(rows, weight))
            numerator = sum(
                p_acc[r * BAL_HEAD : (r + 1) * BAL_HEAD].double() * w
                for r, w in zip(rows, weight)
            )
            out[token, head] = numerator / denominator
    return out


def _launch_balanced_reduce(
    balanced, seq_lens, tile, p_acc, p_m, p_l, out, gate=None, eps=0.0
):
    tokens = len(seq_lens) * BAL_Q
    balanced._d1_reduce_kernel[(tokens, BAL_KV_HEADS * BAL_NQ)](
        out,
        p_acc,
        p_m,
        p_l,
        torch.tensor(seq_lens, dtype=torch.int32),
        len(seq_lens),
        out.stride(0),
        out.stride(1),
        gate if gate is not None else out,
        gate.stride(0) if gate is not None else 0,
        Q_LEN=BAL_Q,
        NQ=BAL_NQ,
        KVH=BAL_KV_HEADS,
        BLOCK_M=BAL_BLOCK_M,
        HEAD=BAL_HEAD,
        SEG_BLOCK=balanced.D1_REDUCE_SEG_BLOCK,
        TILE=tile,
        TARGET=BAL_TARGET,
        TARGET_MID=BAL_MID,
        TARGET_ONE=BAL_ONE,
        MID_MAX_SEQS=BAL_MID_MAX,
        MIN_TILES=BAL_MIN_TILES,
        GATE_EPS=eps,
        num_warps=balanced.D1_REDUCE_WARPS,
    )


def test_balanced_constants_are_the_ones_these_references_assume(balanced):
    assert (
        balanced.D1_TARGET_PROGRAMS,
        balanced.D1_TARGET_MID,
        balanced.D1_TARGET_ONE,
    ) == (
        BAL_TARGET,
        BAL_MID,
        BAL_ONE,
    )
    assert (balanced.D1_MID_MAX_SEQS, balanced.D1_MIN_TILES, balanced.D1_Q_LEN) == (
        BAL_MID_MAX,
        BAL_MIN_TILES,
        BAL_Q,
    )


@pytest.mark.parametrize(
    "seq_lens,tile,per_slot",
    [
        # small contexts: the minimum slot of 8 tiles decides, whatever the target
        ([5000], 64, 8),
        ([5000, 130, 777], 64, 8),
        ([40_000, 0, 130, 9, 1, 20_000, 500, 64], 128, 8),  # one empty, > 32 slots
        ([3, 3, 3], 64, 8),  # every sequence shorter than the minimum slot
        # long contexts: the target decides.  2000 tiles x 4 KV heads = 8000 tile
        # programs; 8000 / 512 = 15.6 -> 16 for one live sequence (8000 / 1024 -> 8
        # and 8000 / 896 -> 9 would be the other tiers')
        ([128_000], 64, 16),
        ([128_000, 0, 0], 64, 16),  # empty sequences are not live ones
        # five live sequences of 1000 tiles: 20000 / 1024 = 19.5 -> 20 (the mid tier
        # reaches 5 sequences; 20000 / 896 would give 23)
        ([64_000] * 5, 64, 20),
        ([64_000] * 5 + [0], 64, 20),  # a sixth sequence that is empty
        ([64_000] * 6, 64, 27),  # six live: 24000 / 896 = 26.8 -> 27
    ],
)
def test_balanced_reduce_merges_the_live_slots_of_each_sequence(
    balanced, seq_lens, tile, per_slot
):
    assert _balanced_plan(seq_lens, tile)[0] == per_slot
    p_acc, p_m, p_l, counts, firsts = _balanced_case(seq_lens, tile, seed=len(seq_lens))
    assert max(counts) >= 1 and all(
        firsts[i] + counts[i] == (firsts[i + 1] if i + 1 < len(counts) else sum(counts))
        for i in range(len(counts))
    )
    out = torch.full((len(seq_lens) * BAL_Q, BAL_KV_HEADS * BAL_NQ, BAL_HEAD), -9.0)
    _launch_balanced_reduce(balanced, seq_lens, tile, p_acc, p_m, p_l, out)
    want = _balanced_reference(seq_lens, p_acc, p_m, p_l, counts, firsts)
    torch.testing.assert_close(out.double(), want, rtol=1e-5, atol=1e-6)


def test_balanced_reduce_with_the_muse_gate_epilogue(balanced):
    seq_lens, tile = [5000, 130, 777], 64
    p_acc, p_m, p_l, counts, firsts = _balanced_case(seq_lens, tile, seed=11)
    tokens = len(seq_lens) * BAL_Q
    width = BAL_KV_HEADS * BAL_NQ * BAL_HEAD
    generator = torch.Generator().manual_seed(12)
    gate = (torch.randn(tokens, width, generator=generator) * 2).to(torch.bfloat16)
    out = torch.full((tokens, BAL_KV_HEADS * BAL_NQ, BAL_HEAD), -9.0)
    _launch_balanced_reduce(
        balanced, seq_lens, tile, p_acc, p_m, p_l, out, gate=gate, eps=1e-6
    )
    merged = _balanced_reference(seq_lens, p_acc, p_m, p_l, counts, firsts)
    g = gate.double().reshape(tokens, BAL_KV_HEADS * BAL_NQ, BAL_HEAD)
    want = (
        merged
        * torch.rsqrt((merged**2).mean(-1, keepdim=True) + 1e-6)
        * torch.sigmoid(g)
    )
    torch.testing.assert_close(out.double(), want, rtol=1e-4, atol=1e-5)


# ---- the helpers' arithmetic the balanced launch builds on ------------------------------


def test_balanced_applicable_gate(balanced):
    ua = type("UA", (), {"DEVICE_ARCH": "gfx950"})
    fp8 = torch.float8_e4m3fn
    q = torch.zeros(16, 32, 64, dtype=fp8)
    k = torch.zeros(1, 4, 4, 64, 16, dtype=fp8)
    out = torch.zeros(16, 32, 64, dtype=torch.bfloat16)
    seqused = torch.tensor([100, 200], dtype=torch.int32)

    def applicable(**override):
        args = {
            "ua": ua,
            "q": q,
            "k": k,
            "v": k,
            "out": out,
            "seqused_k": seqused,
            "max_seqlen_q": 8,
            "window_size": (-1, -1),
        }
        args.update(override)
        return balanced._applicable(**args)

    assert applicable()
    assert not applicable(max_seqlen_q=4)
    assert not applicable(window_size=(2047, 0))  # a sliding-window layer
    assert not applicable(window_size=(0, 0))  # ... down to a one-key window
    assert not applicable(q=q[:8])  # one 8-row query block per sequence only
    assert not applicable(q=q[:, :16])
    assert not applicable(k=k[:, :2])
    assert not applicable(out=out.float())
    assert not applicable(q=q.view(torch.uint8).to(torch.bfloat16))
    assert not applicable(ua=type("UA", (), {"DEVICE_ARCH": "gfx942"}))
    many = torch.ones(129, dtype=torch.int32)
    assert not applicable(seqused_k=many, q=torch.zeros(129 * 8, 32, 64, dtype=fp8))
    assert applicable(seqused_k=many[:128], q=torch.zeros(128 * 8, 32, 64, dtype=fp8))
    assert not applicable(seqused_k=many[:0], q=q[:0])
