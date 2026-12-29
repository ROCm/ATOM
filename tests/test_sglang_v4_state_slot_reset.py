# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A fresh request's state slot under the SGLang DeepSeek-V4 bridge, on CPU.

The bridge's own pool, binding and geometry; SGLang and AITER are stand-ins.
"""

import importlib.abc
import importlib.util
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from aiter_stub import atom_under_stubs

RATIOS = {"target": [0, 4, 128, 4], "draft": [0]}
SPEC_STEPS = 3
RING = 128 + SPEC_STEPS
LIVE = 0
FRESH = 2
# Its row number as a flat plane index is in another slot's ring than slot 0's.
FRESH_PAST_ONE_RING = RING + 4
NUM_SLOTS = FRESH_PAST_ONE_RING + 2
FILL = 7


class _SGLangStandIns(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Serves any ``sglang`` module; each name imported from one is a MagicMock,
    but for the class the bridge's pool derives from."""

    def find_spec(self, fullname, path, target=None):
        if fullname.partition(".")[0] != "sglang":
            return None
        return importlib.util.spec_from_loader(fullname, self, is_package=True)

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        module.__file__ = f"<test stub for {module.__name__}>"
        module.BaseSWAKVPool = object
        module.__getattr__ = lambda name: MagicMock(name=name)


@pytest.fixture(scope="module")
def bridge():
    before = set(sys.modules)
    finder = _SGLangStandIns()
    sys.meta_path.insert(0, finder)
    try:
        with atom_under_stubs() as load:
            yield load("atom.plugin.sglang.deepseek_v4_bridge")
    finally:
        sys.meta_path.remove(finder)
        for name in set(sys.modules) - before:
            if name.partition(".")[0] == "sglang":
                del sys.modules[name]


def _compressor():
    return SimpleNamespace(
        kv_state=torch.zeros(1, 8, 16), score_state=torch.zeros(1, 8, 16)
    )


def _attn(ratio):
    indexer = SimpleNamespace(index_topk=512, compressor=_compressor())
    return SimpleNamespace(
        compress_ratio=ratio,
        swa_window=None,
        compressor=_compressor() if ratio else None,
        indexer=indexer if ratio == 4 else None,
    )


@pytest.fixture(params=["target", "draft"])
def role(request):
    return request.param


@pytest.fixture(params=["bf16", "fp8"])
def bound(request, role, bridge, monkeypatch):
    """The role's model bound to its pool, every byte of KV and state in use."""
    monkeypatch.setattr(bridge, "_get_gfx_name", lambda: "gfx950")
    monkeypatch.setattr(bridge, "_resolve_sglang_spec_steps", lambda: SPEC_STEPS)
    ratios = RATIOS[role]
    pool = bridge.ATOMDeepSeekV4ProxyKVPool(
        max_num_reqs=NUM_SLOTS,
        num_req_slots=NUM_SLOTS,
        swa_size=256,
        c4_size=96,
        c128_size=3,
        c4_state_pool_size=0,
        c128_state_pool_size=0,
        page_size=256,
        swa_page_size=256,
        dtype=torch.float8_e4m3fn if request.param == "fp8" else torch.bfloat16,
        qk_nope_head_dim=448,
        qk_rope_head_dim=64,
        indexer_head_dim=128,
        layer_num=len(ratios),
        compression_ratios=ratios,
        device="cpu",
    )
    assert pool.use_fp8_kv == (request.param == "fp8")
    assert pool.views["swa"][0].shape[:2] == (NUM_SLOTS, RING)
    blocks = [SimpleNamespace(attn=_attn(ratio)) for ratio in ratios]
    model = SimpleNamespace(
        args=SimpleNamespace(index_topk=512),
        model=SimpleNamespace(**{"layers" if role == "target" else "mtp": blocks}),
    )
    assert bridge.bind_deepseek_v4_proxy_cache_views(model, pool)
    pool.raw_arena.fill_(FILL)
    for state in _states(model):
        state.fill_(FILL)
    return model, pool


def _states(model):
    """Every compressor's ``kv_state``, then every ``score_state``."""
    inner = model.model
    attns = [b.attn for b in getattr(inner, "layers", None) or inner.mtp]
    compressors = [a.compressor for a in attns if a.compressor is not None]
    compressors += [a.indexer.compressor for a in attns if a.indexer is not None]
    return [c.kv_state for c in compressors] + [c.score_state for c in compressors]


def _rings(pool, slot):
    """The slot's window in every layer and plane, as the pool carved it."""
    planes = pool.views["swa"] + [p for p in pool.views["swa_rope"] if p is not None]
    assert len(planes) == len(pool.stage_ratios) * (1 + pool.use_fp8_kv)
    return [plane[slot].view(torch.uint8) for plane in planes]


@pytest.mark.parametrize("fresh", [FRESH, FRESH_PAST_ONE_RING])
def test_a_fresh_slot_is_cleared_and_no_other_byte_changes(bridge, bound, fresh):
    model, pool = bound
    bridge.reset_deepseek_v4_state_slots(model, {fresh})

    for ring in _rings(pool, LIVE):
        assert (ring == FILL).all(), "the reset wrote into a live request's window"
    for ring in _rings(pool, fresh):
        assert not ring.any(), "the fresh request's window was not cleared"
        ring.fill_(FILL)
    assert (pool.raw_arena == FILL).all()

    states = _states(model)
    cleared = [0.0] * (len(states) // 2) + [float("-inf")] * (len(states) // 2)
    for state, value in zip(states, cleared, strict=True):
        assert (state[fresh] == value).all()
        state[fresh] = FILL
        assert (state == FILL).all()


def test_an_unbound_model_is_left_alone(bridge):
    """The first batch's metadata is built before the pool is bound."""
    attn = _attn(4)
    model = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(attn=attn)]))
    bridge.reset_deepseek_v4_state_slots(model, {0})
    assert not attn.compressor.score_state.any()
