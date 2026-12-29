# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A fresh request's state slot under the plugins' DeepSeek-V4 bridges, on CPU.

Each bridge's own pool, binding and geometry; SGLang, vLLM and AITER are stand-ins.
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
# A compressor state may be carved from the filled bytes: what they read as.
FILL_FP32 = torch.full((4,), FILL, dtype=torch.uint8).view(torch.float32).item()


class _HostStandIns(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Serves any ``sglang`` or ``vllm`` module; a name imported from one is a
    MagicMock, or an empty class where a bridge derives from it."""

    ROOTS = ("sglang", "vllm")
    BASES = (
        "BaseSWAKVPool",
        "AttentionBackend",
        "AttentionLayerBase",
        "AttentionMetadataBuilder",
    )

    def find_spec(self, fullname, path, target=None):
        if fullname.partition(".")[0] not in self.ROOTS:
            return None
        return importlib.util.spec_from_loader(fullname, self, is_package=True)

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        module.__file__ = f"<test stub for {module.__name__}>"
        vars(module).update({name: type(name, (), {}) for name in self.BASES})
        module.__getattr__ = lambda name: MagicMock(name=name)


@pytest.fixture(scope="module")
def bridges():
    before = set(sys.modules)
    finder = _HostStandIns()
    sys.meta_path.insert(0, finder)
    try:
        with atom_under_stubs() as load:
            yield SimpleNamespace(
                sglang=load("atom.plugin.sglang.deepseek_v4_bridge"),
                vllm=load("atom.plugin.vllm.deepseek_v4_bridge"),
                vllm_checkpoint=load("atom.plugin.vllm.deepseek_v4_state_checkpoint"),
            )
    finally:
        sys.meta_path.remove(finder)
        for name in set(sys.modules) - before:
            if name.partition(".")[0] in finder.ROOTS:
                del sys.modules[name]


@pytest.fixture
def bridge(bridges):
    return bridges.sglang


def _compressor():
    return SimpleNamespace(
        kv_state=torch.zeros(1, 8, 16), score_state=torch.zeros(1, 8, 16)
    )


def _attn(ratio, layer_id=0):
    indexer = SimpleNamespace(index_topk=512, compressor=_compressor())
    return SimpleNamespace(
        layer_id=layer_id,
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
        state.fill_(FILL_FP32)
    return model, pool


def _states(*models):
    """Every compressor's ``kv_state``, then every ``score_state``."""
    inners = [model.model for model in models]
    attns = [b.attn for i in inners for b in getattr(i, "layers", None) or i.mtp]
    compressors = [a.compressor for a in attns if a.compressor is not None]
    compressors += [a.indexer.compressor for a in attns if a.indexer is not None]
    return [c.kv_state for c in compressors] + [c.score_state for c in compressors]


def _check_states(states, fresh):
    """Slot ``fresh`` reset in every state and no other; then filled again."""
    kv, score = states[: len(states) // 2], states[len(states) // 2 :]
    for state, value in [(t, 0.0) for t in kv] + [(t, float("-inf")) for t in score]:
        assert (state[fresh] == value).all()
        state[fresh] = FILL_FP32
        assert (state == FILL_FP32).all()


def _rings(pool, slot):
    """The slot's window in every layer and plane, as the pool carved it."""
    planes = pool.views["swa"] + [p for p in pool.views["swa_rope"] if p is not None]
    assert len(planes) == len(pool.stage_ratios) * (1 + pool.use_fp8_kv)
    return [plane[slot].view(torch.uint8) for plane in planes]


@pytest.mark.parametrize("fresh", [FRESH, FRESH_PAST_ONE_RING])
def test_a_fresh_sglang_slot_is_cleared_and_no_other_byte_changes(bridge, bound, fresh):
    model, pool = bound
    bridge.reset_deepseek_v4_state_slots(model, {fresh})

    for ring in _rings(pool, LIVE):
        assert (ring == FILL).all(), "the reset wrote into a live request's window"
    for ring in _rings(pool, fresh):
        assert not ring.any(), "the fresh request's window was not cleared"
        ring.fill_(FILL)
    assert (pool.raw_arena == FILL).all()

    _check_states(_states(model), fresh)


@pytest.fixture(params=[0, 4], ids=["dense-draft", "csa-draft"])
def vllm_bound(request, bridges, monkeypatch):
    """A target and the MTP draft sharing its slots, FP8, every byte in use. The
    released draft layer is dense; a CSA one has compressor state too."""
    B = bridges.vllm
    monkeypatch.setattr(B, "_v4_kv_fp8", lambda _config: True)
    # Pinned host and device staging of the decode metadata.
    monkeypatch.setattr(B, "_ensure_v4_decode_bufs", lambda *a, **k: None)
    ratios = [0, 4, 128, 4, request.param]
    dims = {"head_dim": 512, "index_head_dim": 128, "index_topk": 512}
    hf_config = SimpleNamespace(
        compress_ratios=ratios, qk_rope_head_dim=64, sliding_window=128, **dims
    )
    target_name, draft_name = B.ATOM_DEEPSEEK_V4_PROXY_LAYER_NAME, "draft"
    proxies = {
        target_name: B.AtomDeepseekV4ProxyAttention(target_name),
        draft_name: B.AtomDeepseekV4ProxyAttention(draft_name, target_name),
    }
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config, max_model_len=4096),
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        speculative_config=SimpleNamespace(num_speculative_tokens=SPEC_STEPS),
        compilation_config=SimpleNamespace(static_forward_context=proxies),
    )
    args = SimpleNamespace(compress_ratios=ratios, window_size=128, **dims)
    attns = [_attn(ratio, layer_id) for layer_id, ratio in enumerate(ratios)]
    blocks = [SimpleNamespace(attn=attn) for attn in attns]
    target = SimpleNamespace(args=args, model=SimpleNamespace(layers=blocks[:-1]))
    draft = SimpleNamespace(args=args, model=SimpleNamespace(mtp=blocks[-1:]))

    # vLLM's view of the pool covers the blocks; the slots lie after them.
    sizing = bridges.vllm_checkpoint.v4_state_checkpoint_sizing(config)
    num_blocks = 3
    pages = -(-sizing.carve_bytes(num_blocks) // sizing.page_bytes)
    raw = torch.empty(pages * sizing.page_bytes, dtype=torch.uint8)
    for proxy in proxies.values():
        proxy.kv_cache = raw[: num_blocks * sizing.page_bytes].view(num_blocks, -1)
    for model, name in ((target, target_name), (draft, draft_name)):
        assert B.bind_deepseek_v4_proxy_cache_views(model, config, name)
    raw.fill_(FILL)
    return B, target, draft, raw


def _vllm_windows(attn, geometry, slot):
    """The slot's window rows of the attention's layer, one index per plane."""
    rows = [geometry.window_index(attn.layer_id, slot, p) for p in range(RING)]
    planes = (attn.swa_plane, attn.swa_plane_rope)
    return [(plane.view(torch.uint8), rows) for plane in planes]


def test_a_fresh_vllm_slot_is_cleared_in_the_target_and_its_draft(vllm_bound):
    B, target, draft, raw = vllm_bound
    geometry = target._atom_v4_geometry
    fresh = geometry.physical_slot(1)
    B.reset_deepseek_v4_state_slots(target, {fresh})

    for block in target.model.layers + draft.model.mtp:
        for plane, rows in _vllm_windows(block.attn, geometry, fresh):
            assert not plane[rows].any(), f"layer {block.attn.layer_id} not cleared"
            plane[rows] = FILL
    _check_states(_states(target, draft), fresh)
    # The states are carved from the same bytes, so this covers every other slot,
    # the blocks and the index cache.
    assert (raw == FILL).all()


def test_an_unbound_model_is_left_alone(bridge):
    """The first batch's metadata is built before the pool is bound."""
    attn = _attn(4)
    model = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(attn=attn)]))
    bridge.reset_deepseek_v4_state_slots(model, {0})
    assert not attn.compressor.score_state.any()


@pytest.mark.parametrize("slots", [None, set()])
@pytest.mark.parametrize("host", ["sglang", "vllm"])
def test_no_slot_to_reset_returns_first(bridges, host, slots, monkeypatch):
    """SGLang's model wrappers ask on every forward, mostly with nothing to reset."""
    bridge = getattr(bridges, host)
    monkeypatch.setattr(bridge, "reset_state_slots", pytest.fail)
    bridge.reset_deepseek_v4_state_slots(SimpleNamespace(), slots)
