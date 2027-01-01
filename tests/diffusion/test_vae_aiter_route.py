# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_H3_VAE_AITER_ATTN: which calls of the bundled VAE's flash_attn reach
aiter, and that every other call reaches the checkpoint's own function with
its arguments unchanged."""

import logging
import sys
import types

import pytest
import torch

from atom.diffusion.models.minimax_h3.components import (
    _vae_attention_routes_to_aiter,
    route_vae_attention_to_aiter,
)


class _CudaLike:
    """The three attributes routing reads; a CPU run cannot make a CUDA tensor."""

    def __init__(self, shape, *, is_cuda=True, dtype=torch.bfloat16):
        self.shape = torch.Size(shape)
        self.is_cuda = is_cuda
        self.dtype = dtype


def _qkv(shape=(1, 1797, 32, 64), **kw):
    return tuple(_CudaLike(shape, **kw) for _ in range(3))


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"causal": False},
        {"mask_mod": None, "block_sparse": None, "aux_tensors": None},
    ],
)
def test_unmasked_bf16_cuda_calls_route_to_aiter(kwargs):
    assert _vae_attention_routes_to_aiter(_qkv(), kwargs)


@pytest.mark.parametrize(
    "args,kwargs",
    [
        (_qkv(), {"causal": True}),
        (_qkv(), {"mask_mod": object()}),
        (_qkv(), {"block_sparse": object()}),
        (_qkv(), {"aux_tensors": [object()]}),
        (_qkv(), {"softmax_scale": 0.5}),
        (_qkv() + (False,), {}),
        (_qkv()[:2], {}),
        (_qkv(is_cuda=False), {}),
        (_qkv(dtype=torch.float16), {}),
        (_qkv(shape=(1, 9, 2, 96)), {}),
        ((_CudaLike((1, 9, 2, 64)),) + _qkv(shape=(1, 8, 2, 64))[:2], {}),
    ],
)
def test_other_calls_keep_the_checkpoint_function(args, kwargs):
    assert not _vae_attention_routes_to_aiter(args, kwargs)


@pytest.fixture
def bundle(monkeypatch):
    """A checkpoint-like package whose attention module calls flash_attn."""
    calls = []

    def flash_attn(query, key, value, *extra, softmax_scale=None, **options):
        calls.append((query, key, value, extra, softmax_scale, options))
        return "original"

    package = types.ModuleType("fake_h3_vae")
    package.__path__ = []
    attention = types.ModuleType("fake_h3_vae.attention")
    attention.flash_attn = flash_attn
    model = types.ModuleType("fake_h3_vae.model")

    class VAE:
        pass

    VAE.__module__ = model.__name__

    def flash_attn_func(*args, **kwargs):
        raise AssertionError("a CPU call must not reach aiter")

    aiter = types.ModuleType("aiter")
    aiter.flash_attn_func = flash_attn_func
    for module in (package, attention, model, aiter):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return VAE(), attention, calls


def test_fallback_forwards_every_argument_unchanged(bundle):
    vae, attention, calls = bundle
    assert route_vae_attention_to_aiter(vae)
    q, k, v = (torch.zeros(1, 4, 2, 64, dtype=torch.bfloat16) for _ in range(3))
    mask = object()
    out = attention.flash_attn(q, k, v, "extra", softmax_scale=0.5, mask_mod=mask)
    assert out == "original"
    assert attention.flash_attn(q, k, v) == "original"  # CPU tensors stay off aiter
    (q1, k1, v1, extra1, scale1, opts1), (q2, k2, v2, extra2, scale2, opts2) = calls
    assert q1 is q and k1 is k and v1 is v
    assert (extra1, scale1, opts1) == (("extra",), 0.5, {"mask_mod": mask})
    assert q2 is q and k2 is k and v2 is v
    assert (extra2, scale2, opts2) == ((), None, {})


def test_routing_twice_wraps_once(bundle):
    vae, attention, _ = bundle
    assert route_vae_attention_to_aiter(vae)
    routed = attention.flash_attn
    assert route_vae_attention_to_aiter(vae)
    assert attention.flash_attn is routed


def test_without_an_attention_module_the_vae_keeps_its_own():
    class Lonely:
        pass

    Lonely.__module__ = "no_such_h3_vae.model"
    assert route_vae_attention_to_aiter(Lonely()) is False


def test_unimportable_aiter_keeps_sdpa_and_logs_the_traceback(bundle, monkeypatch):
    vae, attention, _ = bundle
    original = attention.flash_attn
    monkeypatch.setitem(sys.modules, "aiter", None)
    records = []
    handler = logging.Handler(logging.WARNING)
    handler.emit = records.append
    log = logging.getLogger(route_vae_attention_to_aiter.__module__)
    log.addHandler(handler)
    try:
        assert route_vae_attention_to_aiter(vae) is False
    finally:
        log.removeHandler(handler)
    assert attention.flash_attn is original
    assert [
        r
        for r in records
        if "flash_attn_func unavailable" in r.getMessage() and r.exc_info
    ]
