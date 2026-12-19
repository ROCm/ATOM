# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The MiniMax-M3.1 DSpark draft layer as two launches (`dspark_draft_mono`, C4
decode round 1) without a GPU: which blocks and layers the launches serve (the
rest keep the production layers) and the k5 context they accept."""

import ctypes
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from atom.model_ops import dspark_draft_mono as mono
from atom.model_ops import ext_kernels


def _fake_module(monkeypatch, name, **attrs):
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, name, mod)


@pytest.fixture
def env(monkeypatch):
    """gfx1250 TP4 with a k5 context laid out as aiter lays it out."""
    e = SimpleNamespace(tp=4, gfx="gfx1250", rank=2, ctr_off=0, k5_rows=256)
    hidden = mono.HIDDEN
    inbox = [0x10000000 * (i + 1) for i in range(4)]

    def group():
        slot = e.k5_rows * (hidden // 8)
        ctr = inbox[e.rank] + 3 * 4 * slot * 16 + e.ctr_off
        e.raw = (ctypes.c_uint64 * 8)(e.rank, e.k5_rows, slot, *inbox, ctr)
        ca = SimpleNamespace(_k5_ctx=ctypes.addressof(e.raw))
        return SimpleNamespace(
            device_communicator=SimpleNamespace(ca_comm=ca), rank_in_group=e.rank
        )

    _fake_module(
        monkeypatch,
        "aiter.dist.parallel_state",
        get_tp_group=group,
        get_tensor_model_parallel_world_size=lambda: e.tp,
    )
    _fake_module(
        monkeypatch, "aiter.jit.utils.chip_info", get_gfx_runtime=lambda: e.gfx
    )
    monkeypatch.setattr(mono, "_info", None)
    monkeypatch.setattr(mono, "_max_rows", None)
    # an extension provides the three kernel modules
    monkeypatch.setattr(ext_kernels, "_MODULES", {name: name for name in mono._KERNELS})
    monkeypatch.setenv("ATOM_DSPARK_DRAFT_LAUNCHES", "1")
    return e


def _lin(n, k):
    return SimpleNamespace(
        native_a8_group_rows=1,
        weight=SimpleNamespace(
            is_shuffled=True, dtype=torch.float8_e4m3fn, shape=(n, k)
        ),
        weight_scale=SimpleNamespace(shape=(n, k // 32)),
        bias=None,
    )


def _layer(heads=16, kv_heads=1):
    attn = SimpleNamespace(
        num_heads=heads,
        num_kv_heads=kv_heads,
        head_dim=128,
        rotary_emb=SimpleNamespace(rotary_dim=64),
        qkv_proj=_lin(mono.QSIZE + 256, mono.HIDDEN),
        o_proj=_lin(mono.HIDDEN, mono.QSIZE),
    )
    mlp = SimpleNamespace(
        gate_up_proj=_lin(2 * mono.INTER, mono.HIDDEN),
        down_proj=_lin(mono.HIDDEN, mono.INTER),
        swiglu_limit=7.0,
    )
    return SimpleNamespace(self_attn=attn, mlp=mlp)


def _cache():
    k16 = torch.zeros(4, 1, 8, 16, 16).to(torch.float8_e4m3fn)
    v16 = torch.zeros(4, 1, 1, 128, 16).to(torch.float8_e4m3fn)
    return k16, v16, torch.zeros(4, 1, 16), torch.zeros(4, 1, 16)


def test_the_measured_block_is_served(env):
    assert mono.usable(_layer(), 8, _cache())
    assert mono.usable(_layer(), 1, _cache())


@pytest.mark.parametrize("rows", [0, 9, 16])
def test_other_row_counts_keep_production(env, rows):
    assert not mono.usable(_layer(), rows, _cache())


@pytest.mark.parametrize("field, value", [("tp", 8), ("tp", 2), ("gfx", "gfx950")])
def test_other_deployments_keep_production(env, field, value):
    setattr(env, field, value)
    assert not mono.usable(_layer(), 8, _cache())


def test_other_layer_shapes_or_no_cache_keep_production(env):
    assert not mono.usable(_layer(heads=32, kv_heads=2), 8, _cache())
    assert not mono.usable(_layer(), 8, None)
    bf16 = tuple(t.to(torch.bfloat16) if i < 2 else t for i, t in enumerate(_cache()))
    assert not mono.usable(_layer(), 8, bf16)


def test_the_flag_off_keeps_production(env, monkeypatch):
    monkeypatch.setenv("ATOM_DSPARK_DRAFT_LAUNCHES", "0")
    assert not mono.usable(_layer(), 8, _cache())


def test_no_extension_keeps_production(env, monkeypatch):
    monkeypatch.setattr(ext_kernels, "_MODULES", {})
    assert not mono.usable(_layer(), 8, _cache())
    assert not mono.pa_usable(64, 8, None, None)


def test_another_k5_layout_keeps_production(env):
    env.ctr_off = 64
    assert mono._k5_info() is None
    assert not mono.usable(_layer(), 8, _cache())


def test_the_k5_context_is_read_once(env):
    _inbox, _ctr, slot, rank, max_rows = mono._k5_info()
    assert (rank, max_rows, slot) == (2, 256, 256 * (mono.HIDDEN // 8))
    env.rank = 1  # a later change of the context is not re-read
    assert mono._k5_info()[3] == 2


def _kernels16(monkeypatch, pre_rows=(8, 16), post_blocks=((1, 8), (0, 8), (0, 16))):
    """The extension's pre / post modules, declaring the row bounds their builds take."""
    _fake_module(monkeypatch, "dspark_draft.pre", BLOCK_ROWS=pre_rows)
    _fake_module(
        monkeypatch, "dspark_draft.post", CTL_BLOCK=dict.fromkeys(post_blocks, 0)
    )


@pytest.mark.parametrize("rows", [9, 14, 16])
def test_rows16_serves_two_requests_with_the_flag(env, monkeypatch, rows):
    _kernels16(monkeypatch)
    monkeypatch.setenv("ATOM_DSPARK_DRAFT_ROWS", "16")
    assert mono.max_rows() == 16
    assert mono.usable(_layer(), rows, _cache())
    assert not mono.usable(_layer(), 17, _cache())


def test_rows16_off_or_older_kernels_keep_eight(env, monkeypatch):
    _kernels16(monkeypatch)
    assert mono.max_rows() == 8  # the flag unset
    assert not mono.usable(_layer(), 9, _cache())
    monkeypatch.setattr(mono, "_max_rows", None)
    monkeypatch.setenv("ATOM_DSPARK_DRAFT_ROWS", "16")
    _kernels16(monkeypatch, pre_rows=(8,))  # a pre kernel with no 16-row build
    assert mono.max_rows() == 8
    monkeypatch.setattr(mono, "_max_rows", None)
    # an MLP launch with no 16-row counter block
    _kernels16(monkeypatch, post_blocks=((1, 8), (0, 8)))
    assert mono.max_rows() == 8


def test_rows_past_the_k5_context_keep_production(env, monkeypatch):
    _kernels16(monkeypatch)
    monkeypatch.setenv("ATOM_DSPARK_DRAFT_ROWS", "16")
    env.k5_rows = 8
    assert mono.usable(_layer(), 8, _cache())
    assert not mono.usable(_layer(), 9, _cache())


def _kernels32(monkeypatch):
    _kernels16(
        monkeypatch,
        pre_rows=(8, 16, 32),
        post_blocks=((1, 8), (0, 8), (0, 16), (0, 32)),
    )


@pytest.mark.parametrize("rows", [17, 21, 28, 32])
def test_rows32_serves_four_requests(env, monkeypatch, rows):
    _kernels32(monkeypatch)
    monkeypatch.setenv("ATOM_DSPARK_DRAFT_ROWS", "32")
    assert mono.max_rows() == 32
    assert mono.usable(_layer(), rows, _cache())
    assert not mono.usable(_layer(), 33, _cache())


def test_rows_bound_is_the_smaller_of_the_env_and_the_kernels(env, monkeypatch):
    _kernels32(monkeypatch)
    monkeypatch.setenv("ATOM_DSPARK_DRAFT_ROWS", "16")
    assert mono.max_rows() == 16  # the env's bound
    monkeypatch.setattr(mono, "_max_rows", None)
    monkeypatch.setenv("ATOM_DSPARK_DRAFT_ROWS", "32")
    _kernels16(monkeypatch)  # kernels with no 32-row build
    assert mono.max_rows() == 16
    monkeypatch.setattr(mono, "_max_rows", None)
    # a 32-row build without the 16-row one: 16 first
    _kernels16(monkeypatch, pre_rows=(8, 32), post_blocks=((1, 8), (0, 8), (0, 32)))
    assert mono.max_rows() == 8


def test_block_rows_follow_the_block(env):
    assert [mono._block_rows(m) for m in (1, 8, 9, 14, 16, 17, 21, 28, 32)] == [
        (),
        (),
        (16,),
        (16,),
        (16,),
        (32,),
        (32,),
        (32,),
        (32,),
    ]


def test_poll_errors_reads_every_counter_block(env, monkeypatch):
    words, err = 256, 96
    _fake_module(monkeypatch, "dspark_draft.post", CTL_WORDS=words, ERR=err)
    _fake_module(monkeypatch, "dspark_draft.pa", ERR=4)
    ctl = torch.zeros(2 * words, dtype=torch.int32)
    ctl[words + err] = 3  # block 1: the MLP launch's (with_op 0)
    pa_ctl = torch.zeros(64, dtype=torch.uint8)
    monkeypatch.setattr(
        mono, "_state", {0: (None, ctl.view(torch.uint8), None, None, pa_ctl)}
    )
    monkeypatch.setattr(mono, "_calls", 0)
    counts = []
    monkeypatch.setattr(
        mono, "logger", SimpleNamespace(error=lambda _fmt, n, *_: counts.append(n))
    )
    mono.poll_errors(every=1)
    assert counts == [3]
    assert int(ctl[words + err]) == 0
