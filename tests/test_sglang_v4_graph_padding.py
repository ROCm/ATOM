# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""SGLang's DeepSeek-V4 graphs: a replay's padding requests run on state slot 0,
which a live request may hold, and write nothing. On CPU, SGLang is a stand-in."""

from functools import partial
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs, stubbed_external_modules


@pytest.fixture
def load():
    with stubbed_external_modules(("sglang",)), atom_under_stubs() as load:
        yield load


@pytest.mark.parametrize(
    "graph, num_tokens",
    [("decode", 1), ("decode", 2), ("target_verify", 4), ("draft_extend", 4)],
)
def test_a_graph_s_padding_requests_write_nothing(monkeypatch, load, graph, num_tokens):
    """``num_tokens`` a request: a padding one's are -1 in the window write's map and
    in no compress plan, whichever field of the replay view tells the live ones."""
    bridge, utils = load("atom.plugin.sglang.deepseek_v4_bridge"), load("atom.utils")
    unpinned = partial(utils.CpuGpuBuffer, pin_memory=False)
    monkeypatch.setattr(utils, "CpuGpuBuffer", unpinned)
    for module in ("atom.model_ops.v4_kernels", "atom.plugin.vllm.deepseek_v4_ops"):
        for name in [n for n in vars(load(module)) if n.startswith("write_v4")]:
            monkeypatch.setattr(load(module), name, lambda **_: None)  # Triton's
    # Slots; the window's, CSA's and HCA's size; their state pools; page sizes.
    sizes = (8, 8, 64, 3, 0, 0, 256, 256, torch.bfloat16)
    heads = ("qk_nope_head_dim", "qk_rope_head_dim", "indexer_head_dim")
    layers = {"layer_num": 3, "compression_ratios": [0, 4, 128], "device": "cpu"}
    layers |= dict.fromkeys(heads, 8)
    pool = bridge.ATOMDeepSeekV4ProxyKVPool(*sizes, **layers)
    pool._atom_v4_index_topk = 4
    blocks = SimpleNamespace(req_to_token=torch.arange(8 * 128).view(8, 128))
    pools = {"proxy_pool": pool, "req_to_token_pool": blocks}
    # A decode's batch has one slot a request, and its padding length 1.
    kind, slots = ("decode", 1) if graph == "decode" else ("verify", num_tokens)
    build = getattr(bridge, f"build_atom_v4_{kind}_graph_metadata_from_sglang")
    is_extend = graph == "draft_extend"
    mode = SimpleNamespace(is_idle=lambda: False, is_draft_extend=lambda **_: is_extend)
    backend = load("atom.plugin.sglang.attention_backend.deepseek_v4_backend")
    pad = backend.ATOMDeepseekV4BackendForSgl._build_draft_extend_replay_metadata_view
    spec = SimpleNamespace(num_tokens_per_req=num_tokens)
    for batch_size, live_bs, told_by in (
        (4, 4, {}),
        (4, 3, {"num_padding": 1}),
        (8, 3, {"out_cache_loc": torch.zeros(3 * slots)}),
        (4, 0, {"actual_forward_mode": SimpleNamespace(is_idle=lambda: True)}),
    ):
        requests = torch.arange(batch_size)
        ids = requests.repeat_interleave(num_tokens)
        view = {"batch_size": batch_size, "forward_mode": mode, "out_cache_loc": None}
        seq_lens = torch.where(requests < live_bs, 1024, slots)
        view |= {"req_pool_indices": requests, "seq_lens": seq_lens, "spec_info": spec}
        positions = torch.arange(1024 - num_tokens, 1024).repeat(batch_size)
        positions *= ids < live_bs
        if is_extend:  # The live tokens' slots alone tell; the backend pads the rest.
            raw = SimpleNamespace(**view)
            raw.out_cache_loc = torch.zeros(live_bs * slots)
            buffers = SimpleNamespace(**view, positions=positions)
            told_by = vars(pad(None, raw, SimpleNamespace(buffers=buffers)))
        metadata = build(SimpleNamespace(**view | told_by), positions, **pools)
        assert torch.equal(metadata.swa_batch_ids < 0, ids >= live_bs), told_by
        assert torch.equal(metadata.batch_id_per_q_token, ids.int())  # it still reads
        for plan in metadata.compress_plans.values():
            tokens = plan.write_plan_gpu[:, 0]  # -1 for no row
            assert tokens.max() < live_bs * num_tokens
            assert (tokens >= 0).sum() >= live_bs
            assert (plan.compress_plan_gpu[:, 1] < live_bs).all()


def test_a_repeated_write_map_is_not_built(monkeypatch, load):
    bridge = load("atom.plugin.sglang.deepseek_v4_bridge")
    held = SimpleNamespace(gpu=torch.arange(4))
    bufs = SimpleNamespace(swa_batch_ids=held, staged_swa_batch_ids=None)
    bufs.stage = lambda *_: None
    bridge._stage_swa_batch_ids(bufs, 4, 3)
    monkeypatch.setattr(bridge, "np", None)
    assert bridge._stage_swa_batch_ids(bufs, 4, 3).data_ptr() == held.gpu.data_ptr()


def test_a_fused_draft_extend_write_reads_the_write_map(load):
    module = load("atom.plugin.sglang.models.deepseek_v4_attention")
    metadata = SimpleNamespace(swa_dest_rows={0: 1}, swa_batch_ids=torch.zeros(4))
    kwargs = module._draft_extend_fused_swa_kwargs(SimpleNamespace(), metadata)
    assert kwargs["batch_id_per_q_token"] is metadata.swa_batch_ids
