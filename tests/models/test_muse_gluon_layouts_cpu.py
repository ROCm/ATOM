# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The Python side of `muse_gluon`: the KV-cache load / shared-memory layouts and the
constants `AttentionConfig` derives, built here with layouts that record their
arguments (there is no Gluon on this host).

A layout is a linear map -- each bit of an index selects a basis vector, the
coordinate is the XOR of the chosen ones -- so these tests evaluate the bases that
come out and compare them with what the layout has to be: every element of the tile
reached exactly once, a thread's registers one 16-byte run along the contiguous axis,
and so on.  The attention kernels themselves need a GPU.
"""

import itertools

import pytest
from muse_cpu_stack import gluon_layout_helpers


@pytest.fixture(scope="module")
def mg():
    with gluon_layout_helpers() as module:
        yield module


def coordinate(bases, index):
    """The tile coordinate a linear layout puts at ``index``: the XOR of the bases of
    its set bits."""
    out = [0] * len(bases[0])
    for bit, basis in enumerate(bases):
        if index >> bit & 1:
            out = [a ^ b for a, b in zip(out, basis)]
    return tuple(out)


def reaches(bases, shape):
    """The set of tile coordinates the layout's 2**len(bases) indices land on."""
    return {coordinate(bases, index) for index in range(1 << len(bases))}


def whole_tile(shape):
    return {(i, j) for i in range(shape[0]) for j in range(shape[1])}


def covers_once(bases, shape):
    """Whether the bases map their 2**len(bases) indices one to one onto the tile."""
    return len(bases) == (shape[0] * shape[1]).bit_length() - 1 and reaches(
        bases, shape
    ) == whole_tile(shape)


# ---- _offset_bases_to_blocked ------------------------------------------------------


def labelled(count):
    """``count`` bases that name themselves: basis i is [i, 100 + i]."""
    return [[i, 100 + i] for i in range(count)]


@pytest.mark.parametrize(
    "count,contiguity,num_warps,warp_size,reg,lane,warp",
    [
        # 4 register bits, 6 lane bits, 2 warp bits, nothing left over
        (12, 16, 4, 64, [0, 1, 2, 3], [4, 5, 6, 7, 8, 9], [10, 11]),
        # bases left over after the warp bits join the register bits, in order
        (14, 16, 4, 64, [0, 1, 2, 3, 12, 13], [4, 5, 6, 7, 8, 9], [10, 11]),
        # a single warp has no warp bases
        (10, 16, 1, 64, [0, 1, 2, 3], [4, 5, 6, 7, 8, 9], []),
        # fewer bases than the warps need: the missing warp bits broadcast (zero bases)
        (10, 16, 4, 64, [0, 1, 2, 3], [4, 5, 6, 7, 8, 9], "zero2"),
        (11, 16, 4, 64, [0, 1, 2, 3], [4, 5, 6, 7, 8, 9], [10, "zero"]),
        # no vector: one element a register
        (8, 1, 2, 64, [7], [0, 1, 2, 3, 4, 5], [6]),
        # bf16: 8 elements a 16-byte load; 32-lane warps
        (9, 8, 2, 32, [0, 1, 2], [3, 4, 5, 6, 7], [8]),
    ],
)
def test_offset_bases_to_blocked_splits_registers_lanes_and_warps(
    mg, count, contiguity, num_warps, warp_size, reg, lane, warp
):
    bases = labelled(count)
    zero = [0, 0]

    def pick(names):
        if names == "zero2":
            return [zero, zero]
        return [zero if name == "zero" else bases[name] for name in names]

    layout = mg._offset_bases_to_blocked(
        bases, contiguity, num_warps, warp_size, [64, 64]
    )
    assert layout == type(layout)(
        reg_bases=pick(reg),
        lane_bases=pick(lane),
        warp_bases=pick(warp),
        block_bases=[],
        shape=[64, 64],
    )


# ---- padded K / V layouts of the plain cache -----------------------------------------

PADDED_GRID = [
    (head, tile, warps, fp8)
    for head, tile, warps, fp8 in itertools.product(
        (64, 128), (64, 128, 256), (1, 2, 4, 8), (True, False)
    )
]


@pytest.mark.parametrize("head,tile,warps,fp8", PADDED_GRID)
def test_padded_kv_layouts_reach_every_element_of_the_tile_once(
    mg, head, tile, warps, fp8
):
    c = 16 if fp8 else 8
    blocked_k, blocked_v, shared_k, shared_v = mg._padded_kv_layouts(
        head, tile, warps, c, 64, fp8
    )
    # the shared tiles: K is [head, tile] (head contiguous), V is [tile, head]
    for shared, shape in ((shared_k, (head, tile)), (shared_v, (tile, head))):
        assert shared.fields["shape"] == list(shape)
        assert covers_once(shared.fields["offset_bases"], shape), (
            head,
            tile,
            warps,
            fp8,
        )
    # the load layouts: every element is read; each by exactly one (register, lane,
    # warp) unless the tile is smaller than the threads' vectors (then warps repeat)
    for blocked, shape in ((blocked_k, (head, tile)), (blocked_v, (tile, head))):
        f = blocked.fields
        all_bases = f["reg_bases"] + f["lane_bases"] + f["warp_bases"]
        assert (
            len(f["lane_bases"]) == 6 and len(f["warp_bases"]) == warps.bit_length() - 1
        )
        assert reaches(all_bases, shape) == whole_tile(shape), (head, tile, warps, fp8)
        if head * tile >= c * 64 * warps:
            assert covers_once(all_bases, shape), (head, tile, warps, fp8)
    # a thread's first registers are c consecutive elements along the contiguous axis:
    # K along dim 0 (the head), V along dim 1
    assert [coordinate(blocked_k.fields["reg_bases"], r) for r in range(c)] == [
        (r, 0) for r in range(c)
    ]
    assert [coordinate(blocked_v.fields["reg_bases"], r) for r in range(c)] == [
        (0, r) for r in range(c)
    ]


@pytest.mark.parametrize(
    "fp8,pad_k,pad_v", [(True, [1024, 16], [1024, 32]), (False, [512, 8], [512, 32])]
)
def test_padded_kv_layouts_golden_64x64(mg, fp8, pad_k, pad_v):
    c = 16 if fp8 else 8
    blocked_k, blocked_v, shared_k, shared_v = mg._padded_kv_layouts(
        64, 64, 4, c, 64, fp8
    )
    assert shared_k.fields["interval_padding_pairs"] == [pad_k]
    assert shared_v.fields["interval_padding_pairs"] == [pad_v]
    # K, dim 0 the head: identity bits, then the tile bits rotated by the 2 (fp8) /
    # 3 (bf16) lane bits the head axis leaves over
    rotate = 2 if fp8 else 3
    assert shared_k.fields["offset_bases"] == [[1 << i, 0] for i in range(6)] + [
        [0, 1 << ((i + rotate) % 6)] for i in range(6)
    ]
    # V, dim 1 the head: identity bits, then the tile bits rotated inside a window
    v_window = 5 if fp8 else 4
    assert shared_v.fields["offset_bases"] == [[0, 1 << i] for i in range(6)] + [
        [1 << ((i + 1) % v_window), 0] if i < v_window else [1 << i, 0]
        for i in range(6)
    ]
    assert blocked_k.fields["shape"] == [64, 64] and blocked_v.fields["shape"] == [
        64,
        64,
    ]


@pytest.mark.parametrize(
    "head,tile,warps,fp8,rotation",
    [
        # fp8 (16 elements a lane): a 128-wide head takes 3 of the 6 lane bits, the
        # tile axis the other 3.  One warp leaves 6 - 3 - 0 = 3 register bits of the
        # 64-row tile, as many as lane bits: the tile bits rotate by those 3 (the
        # warp bits, none, plus the register bits) inside a window of 3 + 3 = 6 bits.
        (128, 64, 1, True, [3, 4, 5, 0, 1, 2]),
        # four warps take 2 of the tile's bits: 1 register bit is fewer than the 3 lane
        # bits, so the rotation is the 2 warp bits alone, inside a window of 2 + 3 = 5;
        # the sixth tile bit is above the window and stays where it is
        (128, 64, 4, True, [2, 3, 4, 0, 1, 5]),
        # bf16 (8 elements a lane): 4 lane bits on the head, 2 on the tile; one warp
        # leaves 6 - 2 = 4 register bits >= 2: rotate by 4 inside a window of 4 + 2
        (128, 64, 1, False, [4, 5, 0, 1, 2, 3]),
    ],
)
def test_padded_v_layout_rotates_the_tile_bits_when_the_head_is_wider_than_the_tile(
    mg, head, tile, warps, fp8, rotation
):
    c = 16 if fp8 else 8
    _, _, _, shared_v = mg._padded_kv_layouts(head, tile, warps, c, 64, fp8)
    bases = shared_v.fields["offset_bases"]
    assert bases[:7] == [[0, 1 << i] for i in range(7)]  # the head axis: identity
    assert bases[7:] == [[1 << e, 0] for e in rotation]
    assert covers_once(bases, (tile, head))


# ---- the pre-shuffled cache ----------------------------------------------------------


@pytest.mark.parametrize(
    "head,tile,warps", [(64, 64, 4), (64, 128, 4), (128, 64, 8), (64, 256, 2)]
)
def test_shuffled_layouts_without_gather_cover_the_tile_rows(mg, head, tile, warps):
    c = 16
    blocked_k, blocked_v, shared_k, shared_v = mg._shuffled_kv_layouts(
        head, tile, warps, c, 64, False
    )
    for blocked, cols in ((blocked_k, tile * c), (blocked_v, head * c)):
        f = blocked.fields
        assert f["size_per_thread"] == [1, c] and f["order"] == [1, 0]
        assert f["threads_per_warp"] == [1, 64]
        # the warps go along the row as far as the row is wide enough for them
        want_along = max(1, min(warps, cols // (64 * c)))
        assert f["warps_per_cta"] == [warps // want_along, want_along]
    assert shared_k == shared_v
    assert shared_k.fields == {
        "vec": 1,
        "per_phase": 1,
        "max_phase": 1,
        "order": [1, 0],
    }


@pytest.mark.parametrize(
    "head,tile,warps", [(64, 64, 4), (64, 16, 4), (128, 32, 8), (64, 256, 1)]
)
def test_shuffled_layouts_with_gather_keep_the_token_axis_off_the_lanes(
    mg, head, tile, warps
):
    c = 16
    blocked_k, blocked_v, shared_k, shared_v = mg._shuffled_kv_layouts(
        head, tile, warps, c, 64, True
    )
    for blocked, (outer, token) in (
        (blocked_k, (head // c, tile)),
        (blocked_v, (tile // c, head)),
    ):
        f = blocked.fields
        assert f["size_per_thread"] == [1, 1, c] and f["order"] == [2, 1, 0]
        t0, t1, last = f["threads_per_warp"]
        assert last == 1 and t0 * t1 == 64
        assert (
            t1 == min(64, token) and t0 == 64 // t1
        )  # lanes along the token axis first
        w0, w1, last_w = f["warps_per_cta"]
        assert last_w == 1 and w0 * w1 == warps
        assert w0 == max(1, min(warps, outer // t0))
    assert shared_k == shared_v
    assert shared_k.fields == {
        "vec": 1,
        "per_phase": 1,
        "max_phase": 1,
        "order": [2, 1, 0],
    }


# ---- the swizzled fallback and the dispatch --------------------------------------------


@pytest.mark.parametrize("fp8", [True, False])
def test_legacy_layouts_swizzle_k_and_v_by_head_width(mg, fp8):
    c = 16 if fp8 else 8
    blocked_k, blocked_v, shared_k, shared_v = mg._legacy_kv_layouts(128, 4, c, 64, fp8)
    per_row = 128 // c  # lanes along the head
    assert blocked_v.fields == {
        "size_per_thread": [1, c],
        "threads_per_warp": [64 // per_row, per_row],
        "warps_per_cta": [4, 1],
        "order": [1, 0],
    }
    assert blocked_k.fields == {
        "size_per_thread": [c, 1],
        "threads_per_warp": [per_row, 64 // per_row],
        "warps_per_cta": [1, 4],
        "order": [0, 1],
    }
    assert shared_k.fields == {
        "vec": c,
        "per_phase": 2,
        "max_phase": 8,
        "order": [0, 1],
    }
    assert shared_v.fields == {
        "vec": c,
        "per_phase": 1,
        "max_phase": 8 if fp8 else 1,
        "order": [1, 0],
    }


@pytest.mark.parametrize("fp8", [True, False])
@pytest.mark.parametrize("beyond_37", [True, False])
@pytest.mark.parametrize("distributed_async_copy", [True, False])
@pytest.mark.parametrize(
    "shuffled,gather", [(False, False), (True, False), (True, True)]
)
def test_load_layouts_dispatch_on_cache_format_and_triton_support(
    mg, monkeypatch, fp8, beyond_37, distributed_async_copy, shuffled, gather
):
    monkeypatch.setattr(mg, "TRITON_BEYOND_37", beyond_37)
    monkeypatch.setattr(mg, "ASYNC_COPY_SUPPORTS_DISTRIBUTED", distributed_async_copy)
    c = 16 if fp8 else 8  # elements in a 128-bit load
    got = mg._make_cdna4_kv_load_layouts(64, 128, 4, fp8, 64, shuffled, gather)
    if shuffled:
        want = mg._shuffled_kv_layouts(64, 128, 4, c, 64, gather)
    elif beyond_37 and distributed_async_copy:
        want = mg._padded_kv_layouts(64, 128, 4, c, 64, fp8)
    else:
        want = mg._legacy_kv_layouts(64, 4, c, 64, fp8)
    assert got == want
    # the three paths build different layouts, so the comparison tells them apart
    paths = [
        mg._shuffled_kv_layouts(64, 128, 4, c, 64, False),
        mg._padded_kv_layouts(64, 128, 4, c, 64, fp8),
        mg._legacy_kv_layouts(64, 4, c, 64, fp8),
    ]
    assert all(a != b for a, b in itertools.combinations(paths, 2))


def test_async_copy_support_is_read_off_the_source_of_the_op(mg, monkeypatch):
    import importlib

    gl = importlib.import_module("triton.experimental.gluon.language")
    monkeypatch.setattr(gl, "amd", gl.amd)  # importing the submodule rebinds it
    cdna4 = importlib.import_module("triton.experimental.gluon.language.amd.cdna4")

    def takes_a_distributed_layout(layout):  # accepts DistributedLayout offsets
        return layout

    def takes_blocked_only(layout):
        return layout

    class Op:
        pass

    op = Op()
    op.global_load_to_shared = takes_a_distributed_layout
    monkeypatch.setattr(cdna4, "async_copy", op)
    assert mg._async_copy_accepts_distributed_layout() is True
    op.global_load_to_shared = takes_blocked_only
    assert mg._async_copy_accepts_distributed_layout() is False
    op.global_load_to_shared = len  # a builtin has no source to read
    assert mg._async_copy_accepts_distributed_layout() is False


# ---- AttentionConfig ------------------------------------------------------------------


def attention_config(mg, **override):
    args = {
        "ARCH_NAME": "gfx950",
        "NUM_WARPS": 4,
        "HEAD_SIZE": 64,
        "BLOCK_SIZE": 16,
        "TILE_SIZE": 64,
        "BLOCK_M": 64,
        "BLOCK_Q": 8,
        "NUM_QUERY_HEADS": 32,
        "NUM_KV_HEADS": 4,
        "SLIDING_WINDOW": 0,
        "BIDIRECTIONAL_QUERY_BLOCK": 0,
        "USE_SINKS": False,
        "USE_LOAD_BUFFER_OP": True,
        "USE_STORE_BUFFER_OP": True,
        "ALL_DECODE": False,
        "Q_FP8": True,
        "KV_FP8": True,
        "CAUSAL": True,
        "NUM_BUFFERS": 2,
        "MFMA_DIM": 16,
        "SHUFFLED_KV_CACHE": True,
        "KV_SHUFFLE_WIDTH": 16,
        "USE_SOFTCAP": False,
        "stride_k_cache_0": 1,
        "stride_k_cache_1": 2,
        "stride_k_cache_2": 3,
        "stride_k_cache_3": 4,
        "stride_v_cache_0": 5,
        "stride_v_cache_1": 6,
        "stride_v_cache_2": 7,
        "stride_v_cache_3": 8,
    }
    args.update(override)
    return mg.AttentionConfig(**args)


def test_attention_config_derived_sizes(mg):
    cfg = attention_config(mg, TILE_SIZE=128, BLOCK_SIZE=16)
    assert cfg.NUM_QUERIES_PER_KV == 8 and cfg.NUM_KV_BLOCKS == 8
    assert cfg.WARP_SIZE == 64 and cfg.RCP_LN2 == pytest.approx(1 / 0.6931471805599453)
    assert (cfg.stride_k_cache_0, cfg.stride_k_cache_3) == (1, 4)
    assert (cfg.stride_v_cache_0, cfg.stride_v_cache_3) == (5, 8)
    assert cfg.DOT_FP8 == cfg.Q_FP8 is True


@pytest.mark.parametrize(
    "block_m,heads,kv_heads,tile,want",
    [
        (64, 8, 1, 64, 1),  # 8 queries per KV head: 8 positions fit one tile
        (64, 8, 8, 64, 1),  # 1 query per KV head: 64 positions fill one tile exactly
        (128, 8, 8, 64, 2),  # 128 positions span two
        (64, 8, 8, 16, 4),
        (16, 8, 1, 128, 1),  # never fewer than one masked tile
        (8, 8, 1, 128, 1),
        # 3 queries per KV head: the block's 64 rows are 22 positions (the last
        # row's position is 63 // 3 = 21), a second tile of 16 for the 6 past the first
        (64, 24, 8, 16, 2),
        (128, 24, 8, 16, 3),  # 43 positions: 16 + 16 + 11
        (96, 8, 8, 64, 2),  # 96 positions: 64 + 32
    ],
)
def test_attention_config_counts_the_tiles_a_query_block_can_mask(
    mg, block_m, heads, kv_heads, tile, want
):
    cfg = attention_config(
        mg,
        BLOCK_M=block_m,
        NUM_QUERY_HEADS=heads,
        NUM_KV_HEADS=kv_heads,
        TILE_SIZE=tile,
        MFMA_DIM=32,
        Q_FP8=False,
        KV_FP8=False,
        SHUFFLED_KV_CACHE=False,
    )
    assert cfg.NUM_QUERIES_PER_KV == heads // kv_heads
    assert cfg.NUM_MASKED_TILES == want


@pytest.mark.parametrize(
    "fp8,shuffled,all_decode,k_qk,k_pv",
    [
        (True, False, False, 16, 4),  # P is the QK accumulator, 4-wide
        (True, False, True, 16, 16),  # a decode reads P like K
        (False, False, False, 8, 4),
        (False, False, True, 8, 8),
        (True, True, False, 32, 32),  # a shuffled cache fixes both widths
        (False, True, True, 32, 32),
    ],
)
def test_attention_config_operand_widths(mg, fp8, shuffled, all_decode, k_qk, k_pv):
    cfg = attention_config(
        mg,
        Q_FP8=fp8,
        KV_FP8=fp8,
        SHUFFLED_KV_CACHE=shuffled,
        KV_SHUFFLE_WIDTH=32,
        ALL_DECODE=all_decode,
        TILE_SIZE=128,
    )
    assert (cfg.K_WIDTH_QK, cfg.K_WIDTH_PV) == (k_qk, k_pv)
    assert cfg.KV_CACHE_MODIFIER == (".cg" if all_decode else "")
    assert cfg.Q_CACHE_MODIFIER == ".cg"


@pytest.mark.parametrize(
    "fp8,mfma_dim,instr",
    [
        (False, 32, [32, 32, 16]),
        (False, 16, [16, 16, 32]),
        (True, 32, [32, 32, 64]),
        (True, 16, [16, 16, 128]),
    ],
)
def test_attention_config_mfma_instruction_per_dtype_and_dim(mg, fp8, mfma_dim, instr):
    cfg = attention_config(mg, Q_FP8=fp8, KV_FP8=fp8, MFMA_DIM=mfma_dim, TILE_SIZE=128)
    for layout in (cfg.qk_layout, cfg.pv_layout):
        assert layout.fields["instr_shape"] == instr
        assert layout.fields["warps_per_cta"] == [4, 1]
        assert layout.fields["version"] == 4 and layout.fields["transposed"] is True
    assert cfg.k_layout == ("DotOperandLayout", 1, cfg.qk_layout, cfg.K_WIDTH_QK)
    assert cfg.p_layout == ("DotOperandLayout", 0, cfg.pv_layout, cfg.K_WIDTH_PV)


@pytest.mark.parametrize(
    "fp8,mfma_dim,tile,accepted",
    [
        (False, 32, 16, True),
        (False, 32, 8, False),
        (False, 16, 32, True),
        (False, 16, 16, False),
        (True, 32, 64, True),
        (True, 32, 32, False),
        (True, 16, 128, True),
        (True, 16, 64, False),
    ],
)
def test_attention_config_refuses_a_tile_below_the_mfma_reduction(
    mg, fp8, mfma_dim, tile, accepted
):
    kwargs = {
        "Q_FP8": fp8,
        "KV_FP8": fp8,
        "MFMA_DIM": mfma_dim,
        "TILE_SIZE": tile,
        "BLOCK_SIZE": tile,
    }
    if accepted:
        assert attention_config(mg, **kwargs).TILE_SIZE == tile
    else:
        with pytest.raises(AssertionError, match="below the MFMA K"):
            attention_config(mg, **kwargs)


def test_async_kv_loader_config_asks_for_the_gather_layouts_when_a_tile_spans_pages(mg):
    one_page = attention_config(mg, TILE_SIZE=128, BLOCK_SIZE=128)
    two_pages = attention_config(mg, TILE_SIZE=128, BLOCK_SIZE=64)
    plain = mg.AsyncKVLoaderConfig(one_page, True)
    gathered = mg.AsyncKVLoaderConfig(two_pages, False)
    assert plain.blocked_k == mg._shuffled_kv_layouts(64, 128, 4, 16, 64, False)[0]
    assert gathered.blocked_k == mg._shuffled_kv_layouts(64, 128, 4, 16, 64, True)[0]
    assert plain.blocked_k != gathered.blocked_k
    assert (
        plain.REMOVE_INDIRECT_ACCESS is True
        and gathered.REMOVE_INDIRECT_ACCESS is False
    )
