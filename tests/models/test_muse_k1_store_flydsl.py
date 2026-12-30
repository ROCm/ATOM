# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU coverage for the FlyDSL prologue-store path (bound layout gate, base math, fallback)."""

import pytest
import torch
import triton_cpu_emulator as emu
from muse_cpu_stack import empty_kv_caches, muse_stack

HEADS, Q_HEADS, KV_HEADS, DIM, PAGE, LANES = 40, 32, 4, 64, 64, 16


@pytest.fixture(scope="module")
def stack():
    with muse_stack() as modules:
        yield modules


@pytest.fixture
def k1_store(stack, monkeypatch):
    emu.emulate(
        monkeypatch,
        stack["fixed_fp8"],
        "_encode_rows",
        "_encode_rows_packed",
        "_scatter_bytes",
        "_muse_verify_qkv_store",
    )
    module = stack["k1_store"]
    emu.emulate(monkeypatch, module, "_prologue_store_kernel")
    return module


def _good_inputs(rows=4, slots_dtype=torch.int64, pos_dtype=torch.int64):
    qkv = torch.zeros((rows, HEADS * DIM), dtype=torch.bfloat16)
    positions = torch.zeros(rows, dtype=pos_dtype)
    cos = torch.zeros((8, DIM // 2), dtype=torch.bfloat16)
    sin = torch.zeros((8, DIM // 2), dtype=torch.bfloat16)
    k_cache, v_cache, _, _ = empty_kv_caches(4, KV_HEADS, DIM, PAGE)
    slots = torch.zeros(rows, dtype=slots_dtype)
    return qkv, positions, cos, sin, k_cache, v_cache, slots


def _bind(mod, k_cache, v_cache, rope, uses_flydsl, qkv, cos, sin):
    return mod.bind_prologue_store(k_cache, v_cache, rope, uses_flydsl, qkv, cos, sin)


def _layout_ok(mod, qkv, positions, cos, sin, k_cache, v_cache, slots):
    plan = _bind(mod, k_cache, v_cache, cos is not None, False, qkv, cos, sin)
    return plan is not None and plan.accepts(qkv, positions, slots)


class _FakeCache:
    def __init__(self, shape, strides, ptr=256, dtype=torch.float8_e4m3fn):
        self.shape, self.ndim, self.dtype = tuple(shape), len(shape), dtype
        self._strides, self._ptr = tuple(strides), ptr
        self.device = torch.device("cpu")

    def stride(self, i=None):
        return self._strides if i is None else self._strides[i]

    def data_ptr(self):
        return self._ptr

    def numel(self):
        size = 1
        for dim in self.shape:
            size *= dim
        return size

    def element_size(self):
        return torch.empty(0, dtype=self.dtype).element_size()


def _big_caches(blocks=163_841, block_stride=16384):
    shape = (blocks, KV_HEADS, DIM // LANES, PAGE, LANES)
    strides = (block_stride, 4096, 1024, LANES, 1)
    return _FakeCache(shape, strides), _FakeCache(shape, strides)


def test_static_layout_accepts_over_2gib_and_64bit_block_stride(stack):
    mod = stack["k1_store"]
    qkv, pos, cos, sin, _, _, slots = _good_inputs()
    k_big, v_big = _big_caches()
    span = 163_840 * 16384 + 3 * 4096 + 3 * 1024 + 63 * 16 + 16
    assert span > (1 << 31)
    assert _bind(mod, k_big, v_big, True, True, qkv, cos, sin) is not None
    plan = _bind(mod, k_big, v_big, True, True, qkv, cos, sin)
    assert plan.uses_flydsl is True and plan.rope is True
    assert plan.accepts(qkv, pos, slots)
    _, pos32, _, _, _, _, slots32 = _good_inputs(
        slots_dtype=torch.int32, pos_dtype=torch.int32
    )
    assert _layout_ok(mod, qkv, pos32, cos, sin, k_big, v_big, slots32)
    # 4 GiB per-block stride accepted; single-block span >= 2 GiB rejected.
    k_huge, v_huge = _big_caches(4, 1 << 32)
    assert _layout_ok(mod, qkv, pos, cos, sin, k_huge, v_huge, slots)
    k1_bad = ((1 << 31) // 3 + 15) // 16 * 16
    k_bad, _ = _big_caches(blocks=4, block_stride=1 << 32)
    k_bad._strides = (1 << 32, k1_bad, 1024, 16, 1)
    assert _bind(mod, k_bad, v_big, True, True, qkv, cos, sin) is None
    k_unalign, _ = _big_caches(block_stride=16384 + 8)
    assert _bind(mod, k_unalign, v_big, True, True, qkv, cos, sin) is None


def test_static_layout_accepts_page64_and_rejects_cache_fallbacks(stack):
    mod = stack["k1_store"]
    qkv, pos, cos, sin, k_cache, v_cache, slots = _good_inputs()
    assert _layout_ok(mod, qkv, pos, cos, sin, k_cache, v_cache, slots)
    assert _layout_ok(mod, qkv, None, None, None, k_cache, v_cache, slots)
    k_big, v_big, _, _ = empty_kv_caches(8, KV_HEADS, DIM, PAGE)
    assert _layout_ok(mod, qkv, pos, cos, sin, k_big[::2], v_big[::2], slots)
    k16, v16, _, _ = empty_kv_caches(4, KV_HEADS, DIM, 16)
    assert _bind(mod, k16, v16, True, True, qkv, cos, sin) is None
    assert _bind(mod, k_cache.float(), v_cache, True, True, qkv, cos, sin) is None
    # the fixed rotary views and projection geometry are checked once at bind
    assert _bind(mod, k_cache, v_cache, True, True, qkv, cos.float(), sin) is None
    assert _bind(mod, k_cache, v_cache, True, True, qkv, cos, sin[:, :16]) is None
    assert _bind(mod, k_cache, v_cache, True, True, qkv.float(), cos, sin) is None
    assert _bind(mod, k_cache, v_cache, True, True, qkv[:, :2000], cos, sin) is None
    assert _bind(mod, k_cache, v_cache, True, True, qkv, None, None) is None
    assert _bind(mod, k_cache, v_cache, False, True, qkv, cos, sin) is None


def test_per_step_accepts_checks_only_the_step_tensors(stack):
    mod = stack["k1_store"]
    qkv, pos, cos, sin, k_cache, v_cache, slots = _good_inputs()
    plan_rope = _bind(mod, k_cache, v_cache, True, True, qkv, cos, sin)
    plan_nope = _bind(mod, k_cache, v_cache, False, True, qkv, None, None)
    assert plan_rope.accepts(qkv, pos, slots)
    assert plan_nope.accepts(qkv, None, slots)

    def bad(**kw):
        a = {
            "qkv": qkv,
            "positions": pos,
            "slots": slots,
        }
        a.update(kw)
        return not plan_rope.accepts(a["qkv"], a["positions"], a["slots"])

    assert bad(slots=slots.to(torch.int16)) and bad(slots=slots[:2])
    assert bad(positions=pos.to(torch.int16)) and bad(positions=pos[:2])
    assert not plan_rope.accepts(qkv, None, slots)
    # row-dependent span past 2 GiB is still rejected on every call
    huge = _FakeCache((1 << 30,), (1,), dtype=torch.int32)
    assert not plan_rope.accepts(qkv, huge, slots)
    assert not plan_rope.accepts(qkv, pos, huge)


def test_bound_plan_dispatches_once_and_warm_up_noop(stack, monkeypatch):
    mod = stack["k1_store"]
    qkv, pos, cos, sin, k_cache, v_cache, slots = _good_inputs()
    # The FlyDSL/Triton choice and the layout are fixed at bind, not re-probed per call.
    assert not hasattr(mod, "FLYDSL_STORE_ENABLED")
    assert not hasattr(mod, "_flydsl_eligible")
    assert not hasattr(mod, "_chip_is_gfx950")
    assert not hasattr(mod, "_flydsl_available")
    before = set(mod._WARMED)
    mod.warm_up(torch.device("cpu"))
    mod.warm_up(torch.device("cuda", 0))
    assert set(mod._WARMED) == before
    # 16-byte packed gather stays wave-wide (width 64) so lanes never wrap heads.
    assert mod.GATHER_WIDTH == 64

    seen = []
    monkeypatch.setattr(mod, "_prologue_store_flydsl", lambda *a: seen.append(a))
    plan = _bind(mod, k_cache, v_cache, True, True, qkv, cos, sin)
    q8 = plan(qkv, pos, cos, sin, 0.18, 1e-6, slots)
    assert q8.shape == (4, Q_HEADS, DIM)
    assert len(seen) == 1
    k_cache_arg, v_cache_arg, qkv_arg, pos_arg, cos_arg, sin_arg, scale, eps = seen[0][
        :8
    ]
    assert k_cache_arg is k_cache and v_cache_arg is v_cache
    assert qkv_arg is qkv and pos_arg is pos
    assert cos_arg is cos and sin_arg is sin and (scale, eps) == (0.18, 1e-6)
    assert seen[0][-1] is q8
    # A layer without the k1 decision keeps the Triton arm; the flag does not flip.
    assert _bind(mod, k_cache, v_cache, True, False, qkv, cos, sin).uses_flydsl is False
