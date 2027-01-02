# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A fresh request's state slot under the plugins' DeepSeek-V4 bridges, on CPU.

Each bridge's own pool, binding and geometry; SGLang, vLLM and AITER are stand-ins.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from aiter_stub import atom_under_stubs, stubbed_external_modules

COMPRESS_RATIOS = {"target": [0, 4, 128, 4], "draft": [0]}
MAX_SPEC_STEPS = 3
RING_SLOTS = 128 + MAX_SPEC_STEPS
LIVE_SLOT = 0
FRESH_SLOT = 2
# Taken as a row of the flat window plane it is in another slot than LIVE_SLOT.
FRESH_SLOT_PAST_ONE_RING = RING_SLOTS + 4
NUM_SLOTS = FRESH_SLOT_PAST_ONE_RING + 2
FILL_BYTE = 7
# A compressor state may be carved from the filled bytes: what they read as.
FILL_FP32 = torch.full((4,), FILL_BYTE, dtype=torch.uint8).view(torch.float32).item()


@pytest.fixture(scope="module")
def bridges():
    with stubbed_external_modules(("sglang", "vllm")), atom_under_stubs() as load:
        yield SimpleNamespace(
            sglang=load("atom.plugin.sglang.deepseek_v4_bridge"),
            vllm=load("atom.plugin.vllm.deepseek_v4_bridge"),
            vllm_checkpoint=load("atom.plugin.vllm.deepseek_v4_state_checkpoint"),
        )


def _compressor():
    return SimpleNamespace(
        kv_state=torch.zeros(1, 8, 16), score_state=torch.zeros(1, 8, 16)
    )


def _attn(compress_ratio, layer_id=0):
    indexer = SimpleNamespace(index_topk=512, compressor=_compressor())
    return SimpleNamespace(
        layer_id=layer_id,
        compress_ratio=compress_ratio,
        swa_window=None,
        compressor=_compressor() if compress_ratio else None,
        indexer=indexer if compress_ratio == 4 else None,
    )


def _compressor_states(attns):
    """Every compressor's ``kv_state``, and every ``score_state``."""
    compressors = [attn.compressor for attn in attns if attn.compressor is not None]
    compressors += [attn.indexer.compressor for attn in attns if attn.indexer]
    return (
        [compressor.kv_state for compressor in compressors],
        [compressor.score_state for compressor in compressors],
    )


def _check_compressor_states(attns, fresh_slots):
    """``fresh_slots`` are reset in every state and no other slot is."""
    kv_states, score_states = _compressor_states(attns)
    for states, reset_value in ((kv_states, 0.0), (score_states, float("-inf"))):
        for state in states:
            for fresh_slot in fresh_slots:
                assert (state[fresh_slot] == reset_value).all()
                state[fresh_slot] = FILL_FP32
            assert (state == FILL_FP32).all()


@pytest.fixture(params=["target", "draft"])
def role(request):
    return request.param


@pytest.fixture(params=["bf16", "fp8"])
def sglang_bound(request, role, bridges, monkeypatch):
    """The role's model bound to its pool, every byte of KV and state in use."""
    sglang_bridge = bridges.sglang
    monkeypatch.setattr(sglang_bridge, "_get_gfx_name", lambda: "gfx950")
    monkeypatch.setattr(
        sglang_bridge, "_resolve_sglang_spec_steps", lambda: MAX_SPEC_STEPS
    )
    compress_ratios = COMPRESS_RATIOS[role]
    pool = sglang_bridge.ATOMDeepSeekV4ProxyKVPool(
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
        layer_num=len(compress_ratios),
        compression_ratios=compress_ratios,
        device="cpu",
    )
    assert pool.use_fp8_kv == (request.param == "fp8")
    assert pool.views["swa"][0].shape[:2] == (NUM_SLOTS, RING_SLOTS)
    attns = [_attn(compress_ratio) for compress_ratio in compress_ratios]
    blocks = [SimpleNamespace(attn=attn) for attn in attns]
    model = SimpleNamespace(
        args=SimpleNamespace(index_topk=512),
        model=SimpleNamespace(**{"layers" if role == "target" else "mtp": blocks}),
    )
    assert sglang_bridge.bind_deepseek_v4_proxy_cache_views(model, pool)
    pool.raw_arena.fill_(FILL_BYTE)
    kv_states, score_states = _compressor_states(attns)
    for state in kv_states + score_states:
        state.fill_(FILL_FP32)
    return model, attns, pool


def _sglang_windows(pool, slot):
    """The slot's window in every layer and plane, as the pool carved it."""
    planes = pool.views["swa"] + [
        plane for plane in pool.views["swa_rope"] if plane is not None
    ]
    assert len(planes) == len(pool.stage_ratios) * (1 + pool.use_fp8_kv)
    return [plane[slot].view(torch.uint8) for plane in planes]


@pytest.mark.parametrize(
    "fresh_slots",
    [
        {FRESH_SLOT},
        {FRESH_SLOT_PAST_ONE_RING},
        {FRESH_SLOT, FRESH_SLOT_PAST_ONE_RING},
    ],
    ids=["one", "one-past-a-ring", "two"],
)
def test_fresh_sglang_slots_are_cleared_and_no_other_byte_changes(
    bridges, sglang_bound, fresh_slots
):
    model, attns, pool = sglang_bound
    bridges.sglang.reset_deepseek_v4_state_slots(model, fresh_slots)

    for window in _sglang_windows(pool, LIVE_SLOT):
        assert (window == FILL_BYTE).all(), "wrote into a live request's window"
    for fresh_slot in fresh_slots:
        for window in _sglang_windows(pool, fresh_slot):
            assert not window.any(), "the fresh request's window was not cleared"
            window.fill_(FILL_BYTE)
    assert (pool.raw_arena == FILL_BYTE).all()
    _check_compressor_states(attns, fresh_slots)


@pytest.mark.parametrize("live_bs", [3, 0])
@pytest.mark.parametrize("kind", ["decode", "verify"])
def test_graph_padding_has_no_kv(bridges, sglang_bound, kind, live_bs, monkeypatch):
    """SGLang graphs of 4 for 3 requests or none. The draft's verify is draft-extend."""
    from atom import utils
    from atom.model_ops import v4_kernels
    from atom.plugin.sglang.attention_backend import deepseek_v4_backend as sgl
    from atom.plugin.sglang.models import deepseek_v4_nextn_wrapper as nextn

    monkeypatch.setitem(utils.CpuGpuBuffer.__init__.__kwdefaults__, "pin_memory", False)
    for name in ("write_v4_paged_decode_indices", "write_v4_paged_prefill_indices"):
        monkeypatch.setattr(v4_kernels, name, getattr(v4_kernels, f"{name}_reference"))
    hca_writer = "atom.plugin.vllm.deepseek_v4_ops.write_v4_decode_hca_compress_tail"
    monkeypatch.setattr(hca_writer, lambda **_: None)
    pool, live = sglang_bound[2], torch.arange(4 * 2) < live_bs * 2
    pool.num_slots = 4  # no more than the graph has requests
    extend = kind == "verify" and pool.stage_ratios == COMPRESS_RATIOS["draft"]
    mode = SimpleNamespace(is_idle=lambda: False, is_draft_extend=lambda **_: extend)
    view = SimpleNamespace(batch_size=4, forward_mode=mode, num_padding=int(not extend))
    view.req_pool_indices, view.seq_lens = torch.arange(4), torch.full((4,), 384)
    view.actual_forward_mode = SimpleNamespace(is_idle=lambda: not live_bs)
    view.out_cache_loc = torch.zeros(live_bs * 2)
    if extend:
        pad = sgl.ATOMDeepseekV4BackendForSgl._build_draft_extend_replay_metadata_view
        view = pad(None, view, SimpleNamespace(buffers=view, num_tokens_per_bs=2))
    build = getattr(bridges.sglang, f"build_atom_v4_{kind}_graph_metadata_from_sglang")
    positions = view.positions = torch.tensor([382, 383] * 4)  # 383 closes CSA and HCA
    blocks = SimpleNamespace(req_to_token=torch.arange(4 * 384).view(4, 384))
    md = build(view, positions, proxy_pool=pool, req_to_token_pool=blocks)
    if kind == "verify" and not extend:  # SGLang's plan stream has it built again
        b = object.__new__(sgl.ATOMDeepseekV4BackendForSgl)
        b.model_runner = SimpleNamespace(graph_runner=SimpleNamespace(buffers=view))
        b.forward_metadata, b.token_to_kv_pool, b.req_to_token_pool = view, pool, blocks
        view.num_tokens_per_req, mode.is_target_verify = 2, lambda: True
        b.update_verify_buffers_to_fill_after_draft(view, 4)
        md = b.atom_v4_graph_metadata
    assert torch.equal(md.batch_id_per_q_token >= 0, live)
    kv = [v.diff() for name, v in vars(md).items() if name.startswith("kv_indptr_")]
    assert not torch.stack([md.csa_n_committed_per_token, *kv])[:, ~live].any()
    assert kind == "decode" or not md.kv_indices_extend[md.kv_indptr_extend[-1] :].any()
    for p in md.compress_plans.values():
        assert set(p.write_plan_gpu[: p.num_write, 1].tolist()) == set(range(live_bs))
    if kind == "decode":  # the draft zeroes it, and passes an idle DP rank's one row
        fake, forward = MagicMock(), nextn.DeepseekV4ForCausalLMNextN.forward
        monkeypatch.setattr(nextn, "plugin_runtime_scope", fake)
        monkeypatch.setattr(nextn, "SGLangPluginRuntime", fake)
        monkeypatch.setattr(nextn, "SGLangForwardBatchMetadata", fake)
        monkeypatch.setattr(bridges.sglang, "bind_deepseek_v4_proxy_cache_views", fake)
        monkeypatch.setattr(utils.forward_context, "get_forward_context", lambda: fake)
        fake.attn_metadata, fake.pp_group.is_last_rank = md, False
        fake.spec_info.hidden_states = torch.ones(1, 1, 1)
        for zero in (~live, torch.tensor([False])):
            fake.model.return_value = torch.full((len(zero), 1, 1), torch.nan)
            assert torch.equal(forward(fake, None, None, fake).flatten() == 0, zero)


@pytest.fixture(params=[None, 0, 4], ids=["no-draft", "dense-draft", "csa-draft"])
def vllm_bound(request, bridges, monkeypatch):
    """A target, and an MTP draft sharing its slots, FP8, every byte in use. The
    released draft layer is dense; a CSA one has compressor state too."""
    vllm_bridge = bridges.vllm
    monkeypatch.setattr(vllm_bridge, "_v4_kv_fp8", lambda _config: True)
    # Pinned host and device staging of the decode metadata.
    monkeypatch.setattr(vllm_bridge, "_ensure_v4_decode_bufs", lambda *a, **k: None)
    has_draft = request.param is not None
    compress_ratios = [0, 4, 128, 4] + ([request.param] if has_draft else [])
    dims = {"head_dim": 512, "index_head_dim": 128, "index_topk": 512}
    hf_config = SimpleNamespace(
        compress_ratios=compress_ratios,
        qk_rope_head_dim=64,
        sliding_window=128,
        **dims,
    )
    target_name = vllm_bridge.ATOM_DEEPSEEK_V4_PROXY_LAYER_NAME
    proxies = {target_name: vllm_bridge.AtomDeepseekV4ProxyAttention(target_name)}
    if has_draft:
        proxies["draft"] = vllm_bridge.AtomDeepseekV4ProxyAttention(
            "draft", target_name
        )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config, max_model_len=4096),
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        speculative_config=SimpleNamespace(num_speculative_tokens=MAX_SPEC_STEPS),
        compilation_config=SimpleNamespace(static_forward_context=proxies),
    )
    args = SimpleNamespace(compress_ratios=compress_ratios, window_size=128, **dims)
    attns = [_attn(ratio, layer_id) for layer_id, ratio in enumerate(compress_ratios)]
    blocks = [SimpleNamespace(attn=attn) for attn in attns]
    num_target_layers = len(blocks) - has_draft
    target, draft = (
        SimpleNamespace(args=args, model=SimpleNamespace(**layers))
        for layers in (
            {"layers": blocks[:num_target_layers]},
            {"mtp": blocks[num_target_layers:]},
        )
    )

    # vLLM's view of the pool covers the blocks; the slots lie after them.
    sizing = bridges.vllm_checkpoint.v4_state_checkpoint_sizing(vllm_config)
    num_blocks = 3
    num_pages = -(-sizing.carve_bytes(num_blocks) // sizing.page_bytes)
    pool_bytes = torch.empty(num_pages * sizing.page_bytes, dtype=torch.uint8)
    kv_cache = pool_bytes[: num_blocks * sizing.page_bytes].view(num_blocks, -1)
    # The target binds first, then the draft into its slots.
    for (layer_name, proxy), model in zip(proxies.items(), (target, draft)):
        proxy.kv_cache = kv_cache
        assert vllm_bridge.bind_deepseek_v4_proxy_cache_views(
            model, vllm_config, layer_name
        )
    pool_bytes.fill_(FILL_BYTE)
    return target, attns, pool_bytes


@pytest.mark.parametrize("slot_groups", [(1,), (1, 3)], ids=["one", "two"])
def test_fresh_vllm_slots_are_cleared_in_the_target_and_its_draft(
    bridges, vllm_bound, slot_groups
):
    target, attns, pool_bytes = vllm_bound
    geometry = target._atom_v4_geometry
    fresh_slots = {geometry.physical_slot(group) for group in slot_groups}
    bridges.vllm.reset_deepseek_v4_state_slots(target, fresh_slots)

    for attn in attns:
        row_idx = [
            geometry.window_index(attn.layer_id, fresh_slot, ring_pos)
            for fresh_slot in fresh_slots
            for ring_pos in range(RING_SLOTS)
        ]
        for plane in (attn.swa_plane, attn.swa_plane_rope):
            plane_bytes = plane.view(torch.uint8)
            assert not plane_bytes[row_idx].any(), f"layer {attn.layer_id} not cleared"
            plane_bytes[row_idx] = FILL_BYTE
    _check_compressor_states(attns, fresh_slots)
    # The states are carved from the same bytes, so this covers every other slot,
    # the blocks and the index cache.
    assert (pool_bytes == FILL_BYTE).all()


def test_an_unbound_model_is_left_alone(bridges):
    """The first batch's metadata is built before the pool is bound."""
    attn = _attn(4)
    model = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(attn=attn)]))
    bridges.sglang.reset_deepseek_v4_state_slots(model, {0})
    assert not attn.compressor.score_state.any()


@pytest.mark.parametrize("slots", [None, set()])
@pytest.mark.parametrize("host", ["sglang", "vllm"])
def test_no_slot_to_reset_returns_first(bridges, host, slots, monkeypatch):
    """SGLang's model wrappers ask on every forward, mostly with nothing to reset."""
    bridge = getattr(bridges, host)
    monkeypatch.setattr(bridge, "reset_state_slots", pytest.fail)
    bridge.reset_deepseek_v4_state_slots(SimpleNamespace(), slots)
