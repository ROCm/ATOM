# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_K31_SMALL without a GPU: off by default, what is declined, and the byte layouts of the kernels."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

PATH = Path(__file__).parents[1] / "atom/model_ops/k31_small/__init__.py"


@pytest.fixture
def small(monkeypatch):
    guard = types.ModuleType("aiter.jit.utils.torch_guard")
    guard.torch_compile_guard = lambda **_: lambda fn: fn
    chip = types.ModuleType("aiter.jit.utils.chip_info")
    chip.get_gfx_runtime = lambda: "gfx950"
    stream = types.ModuleType("atom.model_ops.stream_gemm")
    stream._compile = stream._load = lambda *a: None
    stream._launch = lambda *a: pytest.fail("launched without a GPU")
    utils = types.ModuleType("atom.utils")
    utils.envs = types.SimpleNamespace(ATOM_K31_SMALL="")
    stubs = {m.__name__: m for m in (guard, chip, stream, utils)}
    for name in ("aiter", "aiter.jit", "aiter.jit.utils", "atom", "atom.model_ops"):
        stubs[name] = types.ModuleType(name)
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location("k31_small_under_test", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def declines(small) -> bool:
    x = torch.zeros(96, 256, 512, dtype=torch.bfloat16)
    w = torch.zeros(96, 128, 512, dtype=torch.float8_e4m3fn)
    out = torch.zeros(256, 96, 128, dtype=torch.bfloat16)
    scales = torch.zeros(256, 112, dtype=torch.uint8)
    ids = torch.zeros(512, dtype=torch.int32)
    sorted_scales = torch.zeros(512, 112, dtype=torch.uint8)
    return not (
        small.mla_v(x, w, torch.ones(1), out)
        or small.scale_sort(sorted_scales, scales, ids, ids[:2], 256, 7168)
    )


def test_off_by_default(small):
    small.install(torch.device("cpu"))
    assert small.ON == frozenset() and declines(small)
    assert (
        small.mla_q(
            types.SimpleNamespace(rotary_emb=None),
            *[torch.zeros(256, 1)] * 6,
            types.SimpleNamespace(slot_mapping=None),
        )
        is None
    )
    assert small.nope_program(16384, 32) == (4, 4)
    assert not small.situ_serves(
        torch.zeros(256, 12288, dtype=torch.bfloat16), 4.0, 25.0
    )


def test_declines_cpu_tensors_other_shapes_and_few_rows(small):
    small._situ_table = lambda *a: None
    small.install(torch.device("cpu"), "q,v,situ,nope")
    assert small.ON == {"q", "v", "situ", "nope"} and declines(small)
    assert small._declined == {"v"}  # said once; "sort" is off
    assert small.nope_program(small.MIN_ROWS - 1, 32) == (4, 4)
    assert small.nope_program(16384, 24) == (4, 4)
    assert small.nope_program(16384, 32) == (16, 2)
    x = torch.zeros(256, 12288, dtype=torch.bfloat16)
    assert small.situ_serves(x, 4.0, 25.0)
    assert not small.situ_serves(x, 4.0, None)
    assert not small.situ_serves(x[:, :12280], 4.0, 25.0)
    assert not small.situ_serves(x.float(), 4.0, 25.0)


def test_vg_declines_bf16_x_few_rows_and_no_gate(small):
    small.install(torch.device("cpu"), "vg")
    w = torch.zeros(96, 128, 512, dtype=torch.float8_e4m3fn)
    rows = small._VG_MIN_ROWS
    x = torch.zeros(rows, 96, 512, dtype=torch.float8_e4m3fn).transpose(0, 1)
    out = torch.zeros(rows, 96, 128, dtype=torch.bfloat16)
    scales = torch.zeros(rows, 96, 4)
    assert not small.mla_vg(
        x[:, :-1], w, torch.ones(1), out[:-1], scales[:-1], out[:-1]
    )
    assert not small.mla_vg(x.bfloat16(), w, torch.ones(1), out, scales, out)
    assert not small.mla_vg(x, w, torch.ones(1), out, scales, None)
    # cpu tensors / bf16 x / no gate; few rows decline silently
    assert small._declined == {"vg"}
    assert not small.mla_v(x.bfloat16(), w, torch.ones(1), out)  # "v" stays off


def test_unknown_name_and_other_chip(small):
    with pytest.raises(ValueError, match="gate"):
        small.install(torch.device("cpu"), "q,gate")
    sys.modules["aiter.jit.utils.chip_info"].get_gfx_runtime = lambda: "gfx942"
    small.install(torch.device("cpu"), "q,v")
    assert small.ON == frozenset()


def test_row_blocks_cover_every_row_with_whole_tiles(small):
    for rows in (*range(1, 3000, 7), 8191, 16383, 16384):
        block = small._rows_per_group(rows)
        assert block % (small._WAVES * 16) == 0 and 128 <= block <= 512
        assert rows <= 1024 or -(-rows // block) > 4


@pytest.mark.parametrize("s,groups", [(16, 1), (8, 4)])
def test_weight_layout(s, groups):
    """``load_weights`` puts row n = s c + j + 16 s H, K = 128 g + 32 kg + 16 half where ``operand`` reads it."""
    n_rows, seen = 65536 // 128 // groups, set()
    for b in range(4096):
        n, k = divmod(b, 8 * groups)
        frag = (k >> 3) * (n_rows // 16) + n // (16 * s) * s + n % s
        c = n // s % 16
        at = frag * 2048 + (k & 1) * 1024 + ((k >> 1 & 3) * 16 + c) * 16
        seen.add(at)
        group, fragment = divmod(frag, n_rows // 16)
        assert n == s * c + fragment % s + 16 * s * (fragment // s)
        assert k == 8 * group + 2 * (at % 1024 // 256) + (at % 2048 >= 1024)
    assert len(seen) == 4096 and max(seen) == 65536 - 16


def test_scale_sort_dwords_match_the_tile_formula():
    cols, rows = 112, torch.randint(0, 256, (32, 112))
    want = torch.zeros(32 * cols, dtype=torch.long)
    for x in range(32):
        for y in range(cols):
            at = y // 8 * 256 + y % 4 * 64 + x % 16 * 4 + y % 8 // 4 * 2 + x // 16
            want[at] = rows[x, y]
    got = torch.zeros_like(want)
    for lane in range(64):
        c, x = divmod(lane, 16)
        for y in range(cols // 8):
            four = (
                rows[x, 8 * y + c],
                rows[x + 16, 8 * y + c],
                rows[x, 8 * y + 4 + c],
                rows[x + 16, 8 * y + 4 + c],
            )
            got[y * 256 + lane * 4 : y * 256 + lane * 4 + 4] = torch.stack(four)
    assert torch.equal(got, want)


@pytest.mark.parametrize("s,k", [(16, 128), (8, 512)])
def test_bf16_weight_layout(s, k):
    """``load_weights_bf16`` puts row n = s c + j + 16 s H, K = 32 ks + 8 kc where ``mfma_bf16`` reads it."""
    n_rows, seen = 65536 // k, set()
    for b in range(8192):
        n, kb = divmod(b, k // 8)
        frag = (kb >> 2) * (n_rows // 16) + n // (16 * s) * s + n % s
        c = n // s % 16
        at = frag * 1024 + ((kb & 3) * 16 + c) * 16
        seen.add(at)
        ks, fragment = divmod(frag, n_rows // 16)
        lane = at % 1024 // 16
        assert n == s * (lane % 16) + fragment % s + 16 * s * (fragment // s)
        assert kb == 4 * ks + lane // 16
    assert len(seen) == 8192 and max(seen) == 131072 - 16


def test_v_takes_bf16_weights_gate_only_under_vg(small):
    small.install(torch.device("cpu"), "v")
    x = torch.zeros(96, 256, 512, dtype=torch.bfloat16)
    w = torch.zeros(96, 128, 512, dtype=torch.bfloat16)
    out = torch.zeros(256, 96, 128, dtype=torch.bfloat16)
    aligned, small._aligned = small._aligned, lambda t: True  # cpu tensors
    assert small._weight_ok(w, None, 128, 512)
    assert not small._weight_ok(w, torch.ones(1), 128, 512)  # a scale means FP8
    assert not small._weight_ok(w.to(torch.float8_e4m3fn), None, 128, 512)
    small._aligned = aligned
    assert not small.mla_v(x, w, None, out, out)  # gate without vg: silent
    assert small._declined == set()
    assert not small.mla_v(x, w, None, out)  # cpu tensors
    assert small._declined == {"v"}
