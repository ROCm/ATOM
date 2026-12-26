# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The input checks of the fused QSA prologue wrappers, `qsa_norm_rope`,
`qsa_norm_rope_store_rows` and `qsa_gqa_prologue_fp8`: each malformed input
is refused with its own ValueError before any launch. Runs on the CPU job
against the AITER and Triton stand-ins (the launch itself is never reached on
a refused input)."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

TOKENS, HEADS, KV_HEADS, DIM = 3, 4, 1, 32
PAGES, PAGE = 2, 16


@pytest.fixture(scope="module")
def modules():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            qsa=load("atom.model_ops.qwen4_exp.ops.qsa"),
            prologue=load("atom.model_ops.qwen4_exp.ops.qsa_prologue"),
        )


@pytest.fixture
def qsa(modules):
    """The module under test, `qsa_prologue`."""
    return modules.prologue


def _rope():
    return SimpleNamespace(
        mrope_section=[4, 2, 2],
        rotary_dim=16,
        cos_cache=torch.zeros(64, 8),
        sin_cache=torch.zeros(64, 8),
    )


def _positions(tokens=TOKENS):
    return torch.arange(tokens)[None].expand(3, -1).contiguous()


# ------------------------------------------------------------ qsa_norm_rope --


def _norm_rope_args(qsa):
    """A store into a BF16 cache that passes every check."""
    return {
        "x": torch.zeros(TOKENS, HEADS, DIM, dtype=torch.bfloat16),
        "weight": torch.zeros(DIM, dtype=torch.bfloat16),
        "eps": 1e-6,
        "rotary_emb": _rope(),
        "positions": _positions(),
        "cache": torch.zeros(PAGES, PAGE, HEADS, DIM, dtype=torch.bfloat16),
        "slots": torch.arange(TOKENS),
    }


NORM_ROPE_CASES = {
    "x-not-3d": (
        {"x": torch.zeros(TOKENS, HEADS * DIM, dtype=torch.bfloat16)},
        "x must be",
    ),
    "x-strided-dim": (
        {"x": torch.zeros(TOKENS, HEADS, 2 * DIM, dtype=torch.bfloat16)[..., ::2]},
        "unit inner stride",
    ),
    "weight-shape": (
        {"weight": torch.zeros(DIM + 1, dtype=torch.bfloat16)},
        "norm weight",
    ),
    "positions-rows": ({"positions": torch.zeros(2, TOKENS)}, "QSA positions must"),
    "positions-3d": ({"positions": _positions()[None]}, "QSA positions must"),
    "positions-short": (
        {"positions": _positions(TOKENS - 1)},
        "positions are shorter",
    ),
    "store-short-slots": ({"slots": torch.arange(TOKENS - 1)}, "slot for every row"),
    "cache-not-4d": (
        {"cache": torch.zeros(PAGES * PAGE, HEADS, DIM, dtype=torch.bfloat16)},
        "cache must be",
    ),
    "cache-heads": (
        {"cache": torch.zeros(PAGES, PAGE, HEADS + 1, DIM, dtype=torch.bfloat16)},
        "cache must be",
    ),
    "cache-dim": (
        {"cache": torch.zeros(PAGES, PAGE, HEADS, DIM + 1, dtype=torch.bfloat16)},
        "cache must be",
    ),
    "cache-strided-dim": (
        {
            "cache": torch.zeros(PAGES, PAGE, HEADS, 2 * DIM, dtype=torch.bfloat16)[
                ..., ::2
            ]
        },
        "cache must be",
    ),
    "cache-fp8": (
        {"cache": torch.zeros(PAGES, PAGE, HEADS, DIM).to(torch.float8_e4m3fn)},
        "cache must be BF16",
    ),
}


# The cases of the dense `qsa_norm_rope`, which takes no cache or slots.
DENSE_CASES = [
    "x-not-3d",
    "x-strided-dim",
    "weight-shape",
    "positions-rows",
    "positions-3d",
    "positions-short",
]


def test_norm_rope_accepts_the_reference_inputs(qsa, monkeypatch):
    launches = []
    monkeypatch.setattr(qsa, "_qsa_norm_rope", _Launcher(launches))
    assert qsa.qsa_norm_rope_store_rows(**_norm_rope_args(qsa)) is None
    args = _norm_rope_args(qsa)
    del args["cache"], args["slots"]
    assert qsa.qsa_norm_rope(**args).shape == (TOKENS, HEADS, DIM)
    assert launches == [(TOKENS, HEADS)] * 2


@pytest.mark.parametrize("case", list(NORM_ROPE_CASES))
def test_norm_rope_store_rows_refuses_before_launching(qsa, monkeypatch, case):
    override, message = NORM_ROPE_CASES[case]
    launches = []
    monkeypatch.setattr(qsa, "_qsa_norm_rope", _Launcher(launches))
    args = _norm_rope_args(qsa)
    args.update(override)
    with pytest.raises(ValueError, match=message):
        qsa.qsa_norm_rope_store_rows(**args)
    assert not launches


@pytest.mark.parametrize("case", DENSE_CASES)
def test_norm_rope_refuses_before_launching(qsa, monkeypatch, case):
    override, message = NORM_ROPE_CASES[case]
    launches = []
    monkeypatch.setattr(qsa, "_qsa_norm_rope", _Launcher(launches))
    args = _norm_rope_args(qsa)
    del args["cache"], args["slots"]
    args.update(override)
    with pytest.raises(ValueError, match=message):
        qsa.qsa_norm_rope(**args)
    assert not launches


# ----------------------------------------------------- qsa_gqa_prologue_fp8 --


class _Launcher:
    """`kernel[grid](...)` that records the launch."""

    def __init__(self, launches):
        self.launches = launches

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.launches.append(grid)


def _fp8(modules, *shape):
    return torch.zeros(*shape).to(modules.qsa.FP8_DTYPE)


def _prologue_args(modules):
    """An FP8 decode step that passes every check: q / k / v sliced from one
    packed projection output, as `forward` hands them over."""
    qkv = torch.zeros(TOKENS, 2 * HEADS * DIM + 2 * KV_HEADS * DIM)
    q_size, kv_size = HEADS * DIM, KV_HEADS * DIM
    _, q, k, v = qkv.to(torch.bfloat16).split([q_size, q_size, kv_size, kv_size], -1)
    return {
        "q": q,
        "k": k,
        "v": v.view(TOKENS, KV_HEADS, DIM),
        "q_weight": torch.zeros(DIM, dtype=torch.bfloat16),
        "k_weight": torch.zeros(DIM, dtype=torch.bfloat16),
        "eps": 1e-6,
        "rotary_emb": _rope(),
        "positions": _positions(),
        "slots": torch.arange(TOKENS),
        "k_cache": _fp8(modules, PAGES, PAGE, KV_HEADS, DIM),
        "k_scale": torch.zeros(PAGES, PAGE, KV_HEADS),
        "v_cache": _fp8(modules, PAGES, PAGE, KV_HEADS, DIM),
        "v_scale": torch.zeros(PAGES, PAGE, KV_HEADS),
    }


def _prologue_cases(modules):
    bf16 = torch.bfloat16
    return {
        "q-not-2d": (
            {"q": torch.zeros(TOKENS, HEADS, DIM, dtype=bf16)},
            "q / k must be",
        ),
        "k-not-2d": (
            {"k": torch.zeros(TOKENS, KV_HEADS, DIM, dtype=bf16)},
            "q / k must be",
        ),
        "v-not-3d": ({"v": torch.zeros(TOKENS, DIM, dtype=bf16)}, "q / k must be"),
        "q-not-heads-times-dim": (
            {"q": torch.zeros(TOKENS, HEADS * DIM + 1, dtype=bf16)},
            "disagree",
        ),
        "k-heads": (
            {"k": torch.zeros(TOKENS, 2 * KV_HEADS * DIM, dtype=bf16)},
            "disagree",
        ),
        "v-tokens": (
            {"v": torch.zeros(TOKENS + 1, KV_HEADS, DIM, dtype=bf16)},
            "disagree",
        ),
        "q-strided-dim": (
            {"q": torch.zeros(TOKENS, 2 * HEADS * DIM, dtype=bf16)[:, ::2]},
            "contiguous in the head dim",
        ),
        "k-strided-dim": (
            {"k": torch.zeros(TOKENS, 2 * KV_HEADS * DIM, dtype=bf16)[:, ::2]},
            "contiguous in the head dim",
        ),
        "v-strided-dim": (
            {"v": torch.zeros(TOKENS, KV_HEADS, 2 * DIM, dtype=bf16)[..., ::2]},
            "contiguous in the head dim",
        ),
        "q-weight": (
            {"q_weight": torch.zeros(DIM + 1, dtype=bf16)},
            "norm weights",
        ),
        "k-weight": (
            {"k_weight": torch.zeros(DIM + 1, dtype=bf16)},
            "norm weights",
        ),
        "bf16-cache": (
            {
                "k_cache": torch.zeros(PAGES, PAGE, KV_HEADS, DIM, dtype=bf16),
                "k_scale": None,
                "v_cache": torch.zeros(PAGES, PAGE, KV_HEADS, DIM, dtype=bf16),
                "v_scale": None,
            },
            "writes an FP8 K/V cache",
        ),
        # A BF16 K cache beside an FP8 V cache.
        "bf16-k-cache": (
            {
                "k_cache": torch.zeros(PAGES, PAGE, KV_HEADS, DIM, dtype=bf16),
                "k_scale": None,
            },
            "writes an FP8 K/V cache",
        ),
        # An FP8 K cache beside a BF16 V cache.
        "bf16-v-cache": (
            {
                "v_cache": torch.zeros(PAGES, PAGE, KV_HEADS, DIM, dtype=bf16),
                "v_scale": None,
            },
            "writes an FP8 K/V cache",
        ),
        "cache-not-4d": (
            {
                "k_cache": _fp8(modules, PAGES * PAGE, KV_HEADS, DIM),
                "v_cache": _fp8(modules, PAGES * PAGE, KV_HEADS, DIM),
            },
            "K/V caches must be",
        ),
        "cache-dim": (
            {
                "k_cache": _fp8(modules, PAGES, PAGE, KV_HEADS, DIM + 1),
                "v_cache": _fp8(modules, PAGES, PAGE, KV_HEADS, DIM + 1),
            },
            "K/V caches must be",
        ),
        "cache-strided-dim": (
            {"k_cache": _fp8(modules, PAGES, PAGE, KV_HEADS, 2 * DIM)[..., ::2]},
            "K/V caches must be",
        ),
        "v-cache-shape": (
            {"v_cache": _fp8(modules, PAGES + 1, PAGE, KV_HEADS, DIM)},
            "K/V caches must be",
        ),
        "k-scale-shape": (
            {"k_scale": torch.zeros(PAGES, PAGE, KV_HEADS + 1)},
            "K/V scales must be",
        ),
        "v-scale-shape": (
            {"v_scale": torch.zeros(PAGES, PAGE + 1, KV_HEADS)},
            "K/V scales must be",
        ),
        "positions-rows": (
            {"positions": torch.zeros(2, TOKENS)},
            "QSA positions must",
        ),
        "positions-3d": ({"positions": _positions()[None]}, "QSA positions must"),
        "positions-short": (
            {"positions": _positions(TOKENS - 1)},
            "positions are shorter",
        ),
        # Same shapes, another page stride: the kernel addresses V with K's.
        "v-cache-layout": (
            {"v_cache": _fp8(modules, PAGES, PAGE, KV_HEADS, 2 * DIM)[..., :DIM]},
            "share a layout",
        ),
        "v-scale-layout": (
            {"v_scale": torch.zeros(PAGES, PAGE, 2 * KV_HEADS)[..., :KV_HEADS]},
            "share a layout",
        ),
        "short-slots": ({"slots": torch.arange(TOKENS - 1)}, "slot mapping"),
    }


CASE_NAMES = [
    "q-not-2d",
    "k-not-2d",
    "v-not-3d",
    "q-not-heads-times-dim",
    "k-heads",
    "v-tokens",
    "q-strided-dim",
    "k-strided-dim",
    "v-strided-dim",
    "q-weight",
    "k-weight",
    "bf16-cache",
    "bf16-k-cache",
    "bf16-v-cache",
    "cache-not-4d",
    "cache-dim",
    "cache-strided-dim",
    "v-cache-shape",
    "k-scale-shape",
    "v-scale-shape",
    "positions-rows",
    "positions-3d",
    "positions-short",
    "v-cache-layout",
    "v-scale-layout",
    "short-slots",
]


def test_prologue_accepts_the_reference_inputs(modules, qsa, monkeypatch):
    launches = []
    monkeypatch.setattr(qsa, "_qsa_gqa_prologue_fp8", _Launcher(launches))
    out = qsa.qsa_gqa_prologue_fp8(**_prologue_args(modules))
    assert out.shape == (TOKENS, HEADS, DIM)
    assert launches == [(TOKENS, HEADS + KV_HEADS)]
    assert sorted(_prologue_cases(modules)) == sorted(CASE_NAMES)


@pytest.mark.parametrize("case", CASE_NAMES)
def test_prologue_refuses_before_launching(modules, qsa, monkeypatch, case):
    override, message = _prologue_cases(modules)[case]
    launches = []
    monkeypatch.setattr(qsa, "_qsa_gqa_prologue_fp8", _Launcher(launches))
    args = _prologue_args(modules)
    args.update(override)
    with pytest.raises(ValueError, match=message):
        qsa.qsa_gqa_prologue_fp8(**args)
    assert not launches
