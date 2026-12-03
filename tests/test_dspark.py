# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Unit tests for DeepSeek-V4 DSpark drafter (Phase 1).

Covers the self-contained, GPU-free pieces: Markov head + Confidence head
numerics, and SpeculativeConfig DSpark detection/routing.
"""

import importlib
import inspect
import types
from contextlib import nullcontext

import numpy as np
import pytest

# Named on the module, not on "aiter": a test collected after one that stubs
# `sys.modules["aiter"]` (tests/test_pd_pp.py does) sees the name import fine
# and dies on a symbol, which is a collection error and takes the suite with
# it. `exc_type` is what turns that ImportError into a skip.
pytest.importorskip(
    "atom.spec_decode.drafter",
    reason="the compiled draft imports aiter at module load",
    exc_type=ImportError,
)

import torch

import atom.model_ops.spec_sampling.dspark_markov_sample as dspark_markov_sample_mod
import atom.spec_decode.drafter as mod_drafter
from atom.model_ops import layernorm, linear
from atom.model_ops.v4_kernels.dspark_fp8_indices import DSparkIndexBuffers
from atom.models.deepseek_v4_dspark import (
    DSparkConfidenceHead,
    DSparkMarkovHead,
    _dspark_block_sparse_attention,
    _dspark_block_topk_idxs,
)
from atom.spec_decode.draft_kv import draft_kv_builder
from atom.utils import CpuGpuBuffer
from atom.utils.block_tables import block_table_state
from atom.utils.forward_context import AttentionMetaData


def _block_attn(q, kv, attn_sink, valid_target, scale):
    """Block attention with the gather indices the block plan would supply.

    Production builds ``topk_idxs`` once per block in ``_build_block_plan`` and
    shares it across stages; these tests exercise a single call, so they derive
    it the same way here.
    """
    B, T = q.shape[0], q.shape[1]
    W = kv.shape[1] - T
    topk_idxs = _dspark_block_topk_idxs(B, T, W, valid_target, q.device)
    return _dspark_block_sparse_attention(
        q, kv, attn_sink, valid_target, topk_idxs, scale
    )


def test_markov_head_shapes_and_factorization():
    V, r = 64, 8
    head = DSparkMarkovHead(vocab_size=V, rank=r)
    tokens = torch.tensor([0, 3, 63, 17])
    bias, embed = head(tokens)
    assert bias.shape == (4, V)
    assert embed.shape == (4, r)
    # bias must equal W1[x] @ W2^T exactly (low-rank factorization, paper Eq.5).
    w1 = head.markov_w1.weight  # [V, r]
    w2 = head.markov_w2.weight  # [V, r]
    expected = w1[tokens].float() @ w2.float().t()
    torch.testing.assert_close(bias, expected, rtol=1e-5, atol=1e-5)


def test_markov_head_conditioning_is_token_specific():
    # Different previous tokens must yield different biases (the whole point of
    # injecting intra-block dependency to fix multi-modal collision).
    V, r = 32, 4
    head = DSparkMarkovHead(vocab_size=V, rank=r)
    b0, _ = head(torch.tensor([0]))
    b1, _ = head(torch.tensor([1]))
    assert not torch.allclose(b0, b1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="aiter GEMV on GPU")
def test_confidence_head_range_and_input_concat():
    hidden, r = 64, 32
    head = DSparkConfidenceHead(hidden_size=hidden, rank=r).cuda().bfloat16()
    h = torch.randn(5, hidden, device="cuda").bfloat16()
    m = torch.randn(5, r, device="cuda").bfloat16()
    c = head(h, m)
    assert c.shape == (5,) and c.dtype == torch.float32
    assert torch.all(c > 0) and torch.all(c < 1)
    # Matches sigmoid(proj([h; m])) in FP32.
    expected = torch.sigmoid(
        torch.nn.functional.linear(
            torch.cat([h, m], dim=-1).float(), head.proj.weight.float()
        ).squeeze(-1)
    )
    torch.testing.assert_close(c, expected, rtol=1e-5, atol=1e-5)


def test_semi_autoregressive_bias_changes_argmax():
    # The Markov bias should be able to flip the next-token argmax away from the
    # base-logit argmax (this is how it suppresses cross-mode collisions).
    V, r = 10, 4
    head = DSparkMarkovHead(vocab_size=V, rank=r)
    torch.nn.init.zeros_(head.markov_w1.weight)
    torch.nn.init.zeros_(head.markov_w2.weight)
    # Make token 7 -> strong bias toward vocab id 2.
    head.markov_w1.weight.data[7, 0] = 1.0
    head.markov_w2.weight.data[2, 0] = 5.0
    base = torch.zeros(1, V)
    base[0, 9] = 1.0  # base prefers id 9
    bias, _ = head(torch.tensor([7]))
    combined = base + bias
    assert int(base.argmax(-1)) == 9
    assert int(combined.argmax(-1)) == 2


def test_the_sampled_block_chains_positions_through_the_shared_head(monkeypatch):
    """`DSparkMarkovHead.sample_block`, the block loop Kimi-K3 samples
    through: position k draws from x_{k-1} into its own column, at store
    position k, with the noise counter strided by the buffers' max batch."""
    max_bs, bs, steps, V = 4, 3, 3, 10
    head = DSparkMarkovHead(vocab_size=V, rank=2)
    per_row = torch.zeros(max_bs)
    sampling = types.SimpleNamespace(
        q_store=(None, None, None),
        q_row_base=torch.zeros(max_bs, dtype=torch.int32),
        temperatures=per_row,
        top_k=per_row,
        top_p=per_row,
        seed=None,
        scratch=None,
    )
    calls = []
    # The op's own parameters, as its fake (which torch requires to match) has
    # them: the registered op itself is wrapped as (*args, **kwargs).
    signature = inspect.signature(dspark_markov_sample_mod._dspark_markov_sample_fake)

    def sample(*args, **kwargs):
        # By name, so a reordered signature cannot read the wrong inputs.
        a = signature.bind(*args, **kwargs).arguments
        calls.append((a["q_row_base"].shape[0], a["position"], a["noise_offset"]))
        assert torch.equal(a["base_logits"], base_logits[:, a["position"]])
        a["out"].copy_(a["prev_ids"] + 1)

    monkeypatch.setattr(dspark_markov_sample_mod, "dspark_markov_sample", sample)
    base_logits = torch.randn(bs, steps, V)
    anchors = torch.tensor([0, 3, 5])
    drafts = head.sample_block(base_logits, anchors, sampling)
    assert torch.equal(drafts, anchors[:, None] + torch.arange(1, steps + 1))
    assert calls == [(bs, k, k * max_bs * V) for k in range(steps)]


def test_a_sharded_sampled_block_keeps_the_whole_vocabs_counters(monkeypatch):
    """With a `VocabShard`, `sample_block` hands each position to the sharded
    op with the shard's start and group, and strides the noise counter by the
    whole vocab, not the shard: every rank draws the uniform a (position, row,
    id) would get from the whole-vocab op."""
    from atom.models.dspark_draft import VocabShard

    max_bs, bs, steps, V, world = 4, 3, 2, 12, 3
    head = DSparkMarkovHead(vocab_size=V, rank=2)
    per_row = torch.zeros(max_bs)
    sampling = types.SimpleNamespace(
        q_store=(None, None, None),
        q_row_base=torch.zeros(max_bs, dtype=torch.int32),
        temperatures=per_row,
        top_k=per_row,
        top_p=per_row,
        seed=None,
        scratch=None,
    )
    group = types.SimpleNamespace(world_size=world)
    shard = VocabShard(V // world, group, False)
    calls = []

    def sample_tp(*args):
        base, prev, *_, out = args[:5]
        position, noise_offset = args[9], args[14]
        calls.append((position, noise_offset, args[16:]))
        assert base.shape == (bs, V // world)
        out.copy_(prev + 1)

    def whole(*args, **kwargs):
        raise AssertionError("a sharded block must not take the whole-vocab op")

    monkeypatch.setattr(dspark_markov_sample_mod, "dspark_markov_sample_tp", sample_tp)
    monkeypatch.setattr(dspark_markov_sample_mod, "dspark_markov_sample", whole)
    anchors = torch.tensor([0, 3, 5])
    drafts = head.sample_block(
        torch.randn(bs, steps, V // world), anchors, sampling, shard
    )
    assert torch.equal(drafts, anchors[:, None] + torch.arange(1, steps + 1))
    assert calls == [(k, k * max_bs * V, tuple(shard)) for k in range(steps)]


def _real_hf_config_override():
    """Load the real SpeculativeConfig.hf_config_override despite conftest stubs.

    conftest stubs ``atom.config`` to dodge heavy imports, so we exec the real
    source by file path under a throwaway module name and restore the stub.
    Import and execution failures are test failures: these contracts must not
    silently disappear when the production config module regresses.
    """
    import importlib.util
    import os
    import sys

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "atom", "config.py")
    spec = importlib.util.spec_from_file_location("_atom_config_real", path)
    mod = importlib.util.module_from_spec(spec)
    saved = sys.modules.get("atom.config")
    try:
        spec.loader.exec_module(mod)
    finally:
        if saved is not None:
            sys.modules["atom.config"] = saved
    return mod.SpeculativeConfig


def test_real_config_loader_propagates_unexpected_execution_errors(monkeypatch):
    import importlib.util

    class BrokenLoader:
        @staticmethod
        def exec_module(_module):
            raise RuntimeError("injected config import failure")

    monkeypatch.setattr(
        importlib.util,
        "spec_from_file_location",
        lambda *_args, **_kwargs: types.SimpleNamespace(loader=BrokenLoader()),
    )
    monkeypatch.setattr(
        importlib.util,
        "module_from_spec",
        lambda _spec: types.ModuleType("_broken_atom_config"),
    )

    with pytest.raises(RuntimeError, match="injected config import failure"):
        _real_hf_config_override()


def test_speculative_config_detects_dspark():
    """A config with dspark_block_size routes to the DSpark draft arch and skips
    the serial-MTP n_predict=1 rewrite."""
    import types

    SpeculativeConfig = _real_hf_config_override()

    hf = types.SimpleNamespace(
        model_type="deepseek_v4",
        architectures=["DeepseekV4ForCausalLM"],
        dspark_block_size=5,
        dspark_markov_rank=512,
        dspark_target_layer_ids=[58, 59, 60],
        num_nextn_predict_layers=3,
    )
    hf.update = lambda d: [setattr(hf, k, v) for k, v in d.items()]
    SpeculativeConfig.hf_config_override(hf, model_path=None)
    assert hf.model_type == "deepseek_v4_dspark"
    assert hf.architectures == ["DeepseekV4DSparkModel"]


def test_speculative_config_detects_minimax_m31_standalone_dspark():
    """MiniMax-M3.1's standalone draft keeps the `dspark_*` names and a
    `dflash_config`, with an architecture outside the `*DSparkModel` pattern; it
    must still route to the separate-draft flavor, not the inline V4 one."""
    import types

    SpeculativeConfig = _real_hf_config_override()

    hf = types.SimpleNamespace(
        model_type="",
        architectures=["DSparkMiniMaxDraftModel"],
        dspark_block_size=7,
        dspark_markov_rank=256,
        dspark_noise_token_id=200058,
        dspark_target_layer_ids=[3, 17, 31, 45, 59],
        dflash_config={"target_layer_ids": [3, 17, 31, 45, 59], "mask_token_id": 1},
    )
    SpeculativeConfig.hf_config_override(hf, model_path=None)
    assert hf.architectures == ["DSparkMiniMaxDraftModel"]
    assert hf.dspark_with_draft is True
    assert hf.dspark_target_layer_ids == [3, 17, 31, 45, 59]
    assert hf.dspark_noise_token_id == 200058
    assert hf.dspark_markov_rank == 256


def test_speculative_config_preserves_native_dflash2_without_dspark_rewrite():
    SpeculativeConfig = _real_hf_config_override()

    dflash = {
        "block_size": 8,
        "target_layer_ids": [5, 19, 33, 47, 61],
        "mask_token_id": 248070,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 16,
    }
    hf = types.SimpleNamespace(
        model_type="dflash2",
        architectures=["DFlash2DraftModel"],
        dflash_config=dflash.copy(),
    )
    SpeculativeConfig.hf_config_override(hf, model_path=None)
    assert hf.architectures == ["DFlash2DraftModel"]
    assert hf.dflash_config == dflash
    assert hf.dflash_with_draft is True
    assert hf.dspark_target_layer_ids == dflash["target_layer_ids"]
    assert not getattr(hf, "dspark_with_draft", False)

    spec = SpeculativeConfig.__new__(SpeculativeConfig)
    spec.method = "dflash"
    spec.draft_model_hf_config = hf
    assert spec.use_dflash()
    assert spec.use_block_drafter()
    assert spec.use_block_drafter_with_draft()
    assert not spec.use_dspark()


@pytest.mark.parametrize(
    ("method", "architecture"),
    [
        ("dspark", "DFlash2DraftModel"),
        ("dflash", "K3DSparkGQAModel"),
    ],
)
def test_dflash2_architecture_and_public_method_must_match(method, architecture):
    SpeculativeConfig = _real_hf_config_override()
    hf = types.SimpleNamespace(
        model_type="dflash2",
        architectures=[architecture],
        dflash_config={
            "block_size": 8,
            "target_layer_ids": [5, 19, 33, 47, 61],
            "mask_token_id": 248070,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
        },
    )
    with pytest.raises(ValueError, match="method dflash|DFlash2DraftModel"):
        SpeculativeConfig(
            method=method,
            model="draft",
            num_speculative_tokens=7,
            draft_model_hf_config=hf,
        )


def test_dflash2_registry_factory_and_lossless_state_are_native(monkeypatch):
    from atom.spec_decode import factory
    from atom.spec_decode.drafter import support_draft_model_arch_dict
    from atom.spec_decode.dspark_proposer import DSparkProposer

    assert support_draft_model_arch_dict["DFlash2DraftModel"].endswith(
        ".qwen38.dflash2.Qwen38DFlash2"
    )
    spec = types.SimpleNamespace(
        use_block_drafter=lambda: True,
        use_dflash=lambda: True,
    )
    config = types.SimpleNamespace(speculative_config=spec)
    proposer_cls = factory.drafter_class(config)
    assert issubclass(proposer_cls, DSparkProposer)
    assert proposer_cls is not DSparkProposer

    calls = []
    monkeypatch.setattr(
        "atom.spec_decode.dspark_proposer.DSparkLossless.arm",
        lambda proposer: calls.append(("dspark", proposer)) or "dspark-state",
    )
    monkeypatch.setattr(
        "atom.spec_decode.dflash2_lossless.DFlash2Lossless.arm",
        lambda proposer: calls.append(("dflash", proposer)) or "dflash-state",
    )
    dspark = object.__new__(DSparkProposer)
    dflash = object.__new__(proposer_cls)
    assert dspark._arm_lossless_draft() == "dspark-state"
    assert dflash._arm_lossless_draft() == "dflash-state"
    assert calls == [("dspark", dspark), ("dflash", dflash)]


@pytest.mark.parametrize("top_k", [16, 32])
def test_dflash2_lossless_owns_profile_topk_q_and_stages_request_streams(top_k):
    from atom.spec_decode.dflash2_lossless import DFlash2Lossless

    proposer = types.SimpleNamespace(
        config=types.SimpleNamespace(max_num_seqs=2),
        draft_tokens_per_seq=7,
        model=types.SimpleNamespace(
            candidate_selector=types.SimpleNamespace(top_k=top_k)
        ),
        device=torch.device("cpu"),
        metadata_buffers={},
    )
    state = DFlash2Lossless(proposer)
    assert state.q_store.ids.shape == (42, top_k)
    assert state.q_store.probs.dtype == torch.float32
    assert state.block_verify is False

    temperatures = types.SimpleNamespace(gpu=torch.ones(2, dtype=torch.float32))
    bound = []
    state.bind_target(
        {"temperatures": temperatures},
        types.SimpleNamespace(bind_dflash2_sampling=bound.append),
    )
    assert bound == [state.binding]
    assert state.binding.q_store is state.q_store

    counts = {}
    batch = types.SimpleNamespace(
        req_ids=[11, 29],
        temperatures=np.asarray([0.8, 0.0], dtype=np.float32),
        is_final_chunk=None,
    )
    state.stage(
        batch,
        2,
        types.SimpleNamespace(set_counts=counts.update),
        drafts_verifiable=True,
        verifies=False,
    )
    assert counts["dflash_request_seeds"] == 2
    assert state.request_seeds.np[0] != state.request_seeds.np[1]
    assert state.q_row_base.np[0] >= 0
    assert state.q_row_base.np[1] == -1


def test_dflash2_q_slots_follow_request_identity_across_batch_churn():
    from atom.spec_decode.dflash2_lossless import DFlash2Lossless

    proposer = types.SimpleNamespace(
        config=types.SimpleNamespace(max_num_seqs=3),
        draft_tokens_per_seq=7,
        model=types.SimpleNamespace(candidate_selector=types.SimpleNamespace(top_k=16)),
        device=torch.device("cpu"),
        metadata_buffers={},
    )
    state = DFlash2Lossless(proposer)

    class Group:
        def set_counts(self, _counts):
            pass

    def stage(req_ids, *, verifies):
        batch = types.SimpleNamespace(
            req_ids=req_ids,
            temperatures=np.full(len(req_ids), 0.8, dtype=np.float32),
            is_final_chunk=None,
        )
        state.stage(
            batch,
            len(req_ids),
            Group(),
            drafts_verifiable=True,
            verifies=verifies,
        )
        return state.q_row_base.np[: len(req_ids)].copy(), (
            state.verify_q_row_base.np[: len(req_ids)].copy() if verifies else None
        )

    first, _ = stage([11, 29], verifies=False)
    reordered, previous = stage([29, 11], verifies=True)
    assert previous.tolist() == [int(first[1]), int(first[0])]
    assert reordered.tolist() == previous.tolist()

    churned, previous = stage([29, 41], verifies=True)
    assert int(previous[0]) == int(first[1])
    assert int(previous[1]) == -1
    assert int(churned[0]) == int(first[1])
    assert int(churned[1]) >= 0
    assert int(churned[1]) not in {int(first[0]), int(first[1])}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"pipeline_parallel_size": 2}, "pipeline parallel"),
        ({"prefill_context_parallel_size": 2}, "PCP|prefill context"),
        ({"enable_mixed_prefill_decode": True}, "mixed prefill"),
    ],
)
def test_dflash2_parallel_runtime_restrictions_fail_fast(change, message):
    SpeculativeConfig = _real_hf_config_override()
    draft = types.SimpleNamespace(
        architectures=["DFlash2DraftModel"],
        model_type="qwen3",
        hidden_size=5120,
        vocab_size=248320,
        num_hidden_layers=5,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=17408,
        num_target_layers=64,
        layer_types=["sliding_attention"] * 5,
        sliding_window=2048,
        max_position_embeddings=262144,
        rope_parameters={"rope_theta": 10000000, "rope_type": "default"},
        attention_bias=False,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        dflash_config={
            "block_size": 8,
            "target_layer_ids": [5, 19, 33, 47, 61],
            "mask_token_id": 248070,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
        },
    )
    target = types.SimpleNamespace(
        architectures=["Qwen3_5ForConditionalGeneration"],
        model_type="qwen3_5",
        hidden_size=5120,
        vocab_size=248320,
        num_hidden_layers=64,
    )
    runtime = {
        "pipeline_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "enable_mixed_prefill_decode": False,
    }
    runtime.update(change)
    with pytest.raises(ValueError, match=message):
        SpeculativeConfig.validate_dflash_admission(draft, target, 7, **runtime)


def test_speculative_config_mtp_not_misrouted_to_dspark():
    """A plain V4 MTP config (no dspark_block_size) still routes to MTP."""
    import types

    SpeculativeConfig = _real_hf_config_override()

    hf = types.SimpleNamespace(
        model_type="deepseek_v4",
        architectures=["DeepseekV4ForCausalLM"],
        num_nextn_predict_layers=1,
    )
    hf.update = lambda d: [setattr(hf, k, v) for k, v in d.items()]
    SpeculativeConfig.hf_config_override(hf, model_path=None)
    assert hf.model_type == "deepseek_v4_mtp"
    assert hf.architectures == ["DeepseekV4MTPModel"]


def test_the_stage_count_still_comes_off_a_checkpoint_directory(tmp_path):
    import json

    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {f"mtp.{i}.attn.wo.weight": "s" for i in (0, 1, 2)}})
    )
    from atom.models.deepseek_v4_dspark import _count_dspark_stages

    assert _count_dspark_stages(str(tmp_path), default=0) == 3


def test_an_unreachable_checkpoint_falls_back_instead_of_raising(tmp_path, monkeypatch):
    """The probe stays a probe: nothing on disk, nothing cached, no exception."""
    from huggingface_hub import constants

    from atom.models.deepseek_v4_dspark import _count_dspark_stages

    # Patched on the module, not in the environment: the env var is read once
    # at import, so setting it here would leave the probe reading whatever real
    # cache this machine has and reaching the hub for what it misses.
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)

    assert _count_dspark_stages("atom-test/nothing-cached-here", default=7) == 7
    assert _count_dspark_stages(None, default=7) == 7


def test_block_sparse_attention_is_bidirectional_within_block():
    # The block is decoded in one parallel pass, so every draft query position
    # sees every draft KV column, including ones after itself.
    B, T, H, D, W = 1, 4, 2, 8, 3
    torch.manual_seed(0)
    q = torch.randn(B, T, H, D)
    kv = torch.randn(B, W + T, D)
    sink = torch.zeros(H)
    valid_target = torch.ones(B, W, dtype=torch.bool)
    out_full = _block_attn(q, kv, sink, valid_target, D**-0.5)
    # Perturb the LAST draft KV row: every position, not just the last, must move.
    kv2 = kv.clone()
    kv2[:, -1] = 0.0
    out2 = _block_attn(q, kv2, sink, valid_target, D**-0.5)
    for t in range(T):
        assert not torch.allclose(
            out_full[:, t], out2[:, t]
        ), f"draft position {t} did not see the last draft column (causal leak)"
    # Symmetrically, perturbing the FIRST draft column must move every position.
    kv3 = kv.clone()
    kv3[:, W] = 0.0
    out3 = _block_attn(q, kv3, sink, valid_target, D**-0.5)
    for t in range(T):
        assert not torch.allclose(out_full[:, t], out3[:, t])


def test_block_topk_idxs_encode_the_same_mask_as_the_torch_path():
    # The torch fallback ignores topk_idxs and production honours only
    # topk_idxs, so nothing else pins the two encodings together. Assert the
    # gather indices directly — drift is invisible on CPU otherwise.
    B, T, W = 2, 4, 5
    valid_target = torch.ones(B, W, dtype=torch.bool)
    valid_target[0, :2] = False  # request 0 has two unpopulated window slots
    idxs = _dspark_block_topk_idxs(B, T, W, valid_target, torch.device("cpu"))
    assert idxs.shape == (B, T, W + T)
    assert idxs.dtype == torch.int32
    win, draft = idxs[..., :W], idxs[..., W:]
    for b in range(B):
        for m in range(T):
            # Window half: the slot's own index where valid, -1 where not.
            expected_win = torch.where(
                valid_target[b],
                torch.arange(W, dtype=torch.int32),
                torch.full((W,), -1, dtype=torch.int32),
            )
            torch.testing.assert_close(win[b, m], expected_win)
            # Draft half: the WHOLE block, every query row, never masked.
            torch.testing.assert_close(
                draft[b, m], W + torch.arange(T, dtype=torch.int32)
            )


def test_block_sparse_attention_respects_window_validity():
    # Invalid (future/empty) window slots must be masked out.
    B, T, H, D, W = 1, 2, 1, 4, 4
    torch.manual_seed(1)
    q = torch.randn(B, T, H, D)
    kv = torch.randn(B, W + T, D)
    sink = torch.zeros(H)
    all_valid = torch.ones(B, W, dtype=torch.bool)
    some_valid = all_valid.clone()
    some_valid[:, -2:] = False  # invalidate 2 window slots
    o_all = _block_attn(q, kv, sink, all_valid, D**-0.5)
    o_some = _block_attn(q, kv, sink, some_valid, D**-0.5)
    # Changing which window slots are valid must change the output.
    assert not torch.allclose(o_all, o_some)
    # But masking out slots that were already absent (none) is a no-op.
    o_again = _block_attn(q, kv, sink, some_valid, D**-0.5)
    torch.testing.assert_close(o_some, o_again, rtol=1e-5, atol=1e-5)


def test_block_sparse_attention_sink_absorbs_probability():
    # A large positive sink logit should pull probability mass off the real
    # keys, shrinking the output magnitude toward zero (sink has zero value).
    B, T, H, D, W = 1, 1, 1, 4, 2
    torch.manual_seed(2)
    q = torch.randn(B, T, H, D)
    kv = torch.randn(B, W + T, D)
    valid = torch.ones(B, W, dtype=torch.bool)
    o_no_sink = _block_attn(q, kv, torch.tensor([-30.0]), valid, 1.0)
    o_big_sink = _block_attn(q, kv, torch.tensor([30.0]), valid, 1.0)
    assert o_big_sink.abs().sum() < o_no_sink.abs().sum()


# NOTE: the draft RoPE norm-preservation test was removed with the hand-written
# `_apply_dspark_rope_hf` helper. The draft now applies RoPE via the shared aiter
# fused kernel (`attn.rotary_emb.forward`, GPT-J interleaved) — the same op the V4
# target uses and covers — so there is no DSpark-specific RoPE path left to unit
# test here (it needs a GPU + a real _V4RoPE, out of scope for these CPU tests).


# ---- Phase 2: confidence-scheduled verification (Hardware-Aware Scheduler) ----


def test_survival_probabilities_monotone_cumprod():
    from atom.spec_decode.dspark_scheduler import survival_probabilities

    c = torch.tensor([[0.9, 0.8, 0.5], [1.0, 0.5, 0.5]])
    a = survival_probabilities(c)
    # cumulative product
    torch.testing.assert_close(a, torch.tensor([[0.9, 0.72, 0.36], [1.0, 0.5, 0.25]]))
    # monotonically non-increasing along block axis
    assert torch.all(a[:, 1:] <= a[:, :-1] + 1e-6)


def test_sts_calibration_is_order_preserving():
    from atom.spec_decode.dspark_scheduler import calibrate_confidence

    c = torch.tensor([[0.6, 0.9, 0.3, 0.95]])
    T = torch.tensor([2.0, 2.0, 2.0, 2.0])
    cal = calibrate_confidence(c, T)
    # Temperature scaling on the logit preserves the ranking within a row.
    assert torch.argsort(c[0]).tolist() == torch.argsort(cal[0]).tolist()
    # T=None is a no-op.
    torch.testing.assert_close(calibrate_confidence(c, None), c.clamp(1e-6, 1 - 1e-6))


def test_scheduler_flat_sps_keeps_all_high_confidence():
    # With a FLAT sps (no batch penalty) and high confidence, throughput keeps
    # rising as we admit tokens, so the scheduler verifies the whole block.
    from atom.spec_decode.dspark_scheduler import schedule_prefix_lengths

    conf = torch.tensor([[0.99, 0.99, 0.99, 0.99, 0.99]])
    sps = torch.ones(64)  # flat → admitting always raises tau*SPS
    ell = schedule_prefix_lengths(conf, sps, early_stop=True)
    assert ell == [5]


def test_scheduler_prunes_low_confidence_suffix():
    # High prefix, collapsing suffix: cumulative survival of late positions ~0,
    # so admitting them past the SPS penalty stops helping → truncated.
    from atom.spec_decode.dspark_scheduler import schedule_prefix_lengths

    conf = torch.tensor([[0.95, 0.9, 0.05, 0.05, 0.05]])
    # Steeply decreasing SPS so each extra verified token costs throughput.
    sps = torch.linspace(1.0, 0.1, steps=16)
    ell = schedule_prefix_lengths(conf, sps, early_stop=True)
    assert 0 <= ell[0] <= 2  # keeps the confident prefix, drops the dead suffix


def test_scheduler_heavy_load_shrinks_budget():
    # Same confidence, but a sharper SPS dropoff (heavier load) must verify
    # fewer or equal tokens than a gentle dropoff (load-adaptive behavior).
    from atom.spec_decode.dspark_scheduler import schedule_prefix_lengths

    conf = torch.tensor([[0.9, 0.85, 0.8, 0.75, 0.7]])
    gentle = torch.linspace(1.0, 0.9, steps=16)
    sharp = torch.linspace(1.0, 0.2, steps=16)
    ell_gentle = schedule_prefix_lengths(conf, gentle, early_stop=True)
    ell_sharp = schedule_prefix_lengths(conf, sharp, early_stop=True)
    assert ell_sharp[0] <= ell_gentle[0]


def test_scheduler_multi_request_global_topk():
    # Two requests: one confident, one weak. Under a batch penalty the scheduler
    # should give the confident request more verify budget than the weak one.
    from atom.spec_decode.dspark_scheduler import schedule_prefix_lengths

    conf = torch.tensor(
        [
            [0.97, 0.95, 0.93, 0.9, 0.88],  # strong
            [0.4, 0.2, 0.1, 0.05, 0.02],  # weak
        ]
    )
    sps = torch.linspace(1.0, 0.3, steps=32)
    ell = schedule_prefix_lengths(conf, sps, early_stop=True)
    assert ell[0] >= ell[1]


def test_topk_cannot_reach_qr_when_the_projection_was_handed_in():
    # `_attn_pre` passes None for `qr`/`qr_scale` on the narrow path, which is
    # only safe because the attention's single use of them -- `Indexer.topk` -- never
    # reaches them once `pre_q_quant` is given. That short-circuit is the whole
    # justification, so assert it directly rather than trusting the read.
    import types

    import pytest

    try:
        from atom.models.deepseek_v4 import Indexer
    except ImportError as e:
        if "aiter" not in str(e) and "forward_context" not in str(e):
            raise
        pytest.skip(f"deepseek_v4 not importable here: {e}")

    def _explode(*a, **k):
        raise AssertionError("forward_batched ran -- qr would have been read")

    sentinel = object()
    stub = types.SimpleNamespace(
        score_topk_from=lambda q, w, s: (q, w, s),
        forward_batched=_explode,
    )
    out = Indexer.topk(
        stub,
        None,  # x_full
        _explode,  # qr_full: reading it at all is a failure
        None,  # positions
        _explode,  # qr_full_scale
        pre_q_quant=sentinel,
        pre_weights="w",
        pre_q_scale="s",
    )
    assert out == (sentinel, "w", "s")


# ----------------------------------------------------------------------------
# torch.compile boundary
#
# These guard the two SILENT failure modes of compiling the draft: a baked
# `is_dummy_run` (draft reads a zero KV window forever -> acceptance collapses,
# output stays correct) and a decorator that quietly does nothing at all.
# ----------------------------------------------------------------------------


def test_support_torch_compile_is_actually_applied():
    # Adding the decorator is a NO-OP unless dispatch reaches it: it replaces
    # __call__ -> forward, so the class must define `forward` (not the old
    # `forward_spec`) and the ctor must take `atom_config`.
    import inspect

    from atom.models.deepseek_v4_dspark import _DSparkInner
    from atom.utils.decorators import TorchCompileWrapperWithCustomDispatcher

    assert TorchCompileWrapperWithCustomDispatcher in _DSparkInner.__bases__
    assert hasattr(_DSparkInner, "forward")
    assert not hasattr(_DSparkInner, "forward_spec")

    # dynamic_arg_dims inference marks dim 0 of every param annotated exactly
    # torch.Tensor, and raises at import time if it finds none.
    params = inspect.signature(_DSparkInner.forward).parameters
    tensor_args = [n for n, p in params.items() if p.annotation is torch.Tensor]
    assert tensor_args == ["input_ids", "positions"]

    # The decorator's replacement __init__ is (self, atom_config, **kwargs), so
    # anything passed positionally after atom_config would fail to construct.
    init = inspect.signature(_DSparkInner.__init__).parameters
    assert list(init) == ["self", "atom_config", "kwargs"]


def test_block_plan_takes_no_is_dummy_run():
    # _build_block_plan is traced. Its old is_dummy_run branch guarded nothing
    # (the live branch is pure tensor arithmetic over `positions`), but it WOULD
    # bake from the warmup trace and zero the window permanently. Keep it gone.
    import inspect

    from atom.models.deepseek_v4_dspark import _build_block_plan

    assert "is_dummy_run" not in inspect.signature(_build_block_plan).parameters


def test_traced_region_reads_no_per_step_globals():
    # Under CompilationLevel >= DYNAMO_ONCE the custom dispatcher evaluates no
    # guards, so any per-step mutable global read in the traced region is frozen
    # at whatever the first call saw. Turn the invariant into a build failure
    # instead of a code-review hope.
    #
    # Scanned via AST, not text: identifiers only, so prose in docstrings and
    # comments (which necessarily discuss is_dummy_run) doesn't trip it.
    #
    # DSparkLayer.dspark_attention is deliberately absent: it sits behind the
    # opaque torch.ops.aiter.dspark_block_attention op, runs eagerly every step,
    # and its forward-context reads therefore cannot bake.
    import ast
    import inspect
    import textwrap

    from atom.models import deepseek_v4_dspark as m

    traced = [
        m._DSparkInner.forward,
        m._build_block_plan,
        m._dspark_block_topk_idxs,
        m.DSparkLayer.forward_block,
    ]
    banned = {"is_dummy_run", "get_forward_context", "environ"}
    for fn in traced:
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        used = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                used.add(node.id)
            elif isinstance(node, ast.Attribute):
                used.add(node.attr)
        leaked = used & banned
        assert not leaked, f"{fn.__qualname__} reads {sorted(leaked)}"


def test_num_draft_change_raises():
    # num_draft is a python int, so it is baked into the compiled graph. It is
    # constant in practice (min(mtp_k, window_size)); fail loudly rather than
    # replay a graph built for another width.
    from atom.models.deepseek_v4_dspark import DeepseekV4DSpark

    class _StubInner:
        def __init__(self):
            self.calls = []

        def forward(self, input_ids, positions, num_draft):
            # Mirrors the real contract: the compiled region returns hidden
            # state, not tokens.
            self.calls.append(num_draft)
            return "normed", "hc_hidden"

        __call__ = forward

        @staticmethod
        def head_and_sample(normed, hc_hidden, anchor_ids):
            return "draft", "conf"

    class _StubCtx:
        is_dummy_run = False

    stub = DeepseekV4DSpark.__new__(DeepseekV4DSpark)
    stub.model = _StubInner()
    stub.block_size = 5
    stub._compiled_num_draft = None

    import atom.utils.forward_context as fc

    ids = torch.zeros(2, dtype=torch.int32)
    pos = torch.zeros(2, dtype=torch.int64)
    saved = fc.get_forward_context
    fc.get_forward_context = lambda: type("_FC", (), {"context": _StubCtx()})()
    try:
        assert stub.forward_spec(ids, pos, num_draft=5) == ("draft", "conf")
        try:
            stub.forward_spec(ids, pos, num_draft=6)
            assert False, "expected ValueError on draft-width change"
        except ValueError as e:
            assert "5 -> 6" in str(e)
    finally:
        fc.get_forward_context = saved


def test_write_context_kv_stays_eager_and_still_writes():
    # write_context_kv is deliberately NOT compiled -- the decorator replaces
    # only __call__, so every other method is untouched. That is what keeps its
    # is_dummy_run early-return, its wildly dynamic num_tokens, and swa_write's
    # variable Triton grid out of the traced region.
    #
    # It lives on DSparkDraftModel (the wrapper's base) rather than on the inner
    # module: the inner is the compiled one, and nothing about absorbing the
    # target's context belongs inside the traced block forward. Assert it is
    # reachable as a plain method, is not the compiled entry point, and still
    # fans out to one write per stage.
    from atom.models.deepseek_v4_dspark import DeepseekV4DSpark, _DSparkInner
    from atom.models.dspark_draft import DSparkDraftModel

    assert callable(DeepseekV4DSpark.write_context_kv)
    assert DeepseekV4DSpark.write_context_kv is DSparkDraftModel.write_context_kv
    # The traced entry point is the inner's forward, and this is not it.
    assert DeepseekV4DSpark.write_context_kv is not _DSparkInner.forward

    calls = []

    class _StageStub:
        def write_context_kv(self, ctx_hidden, positions, slot_mapping=None):
            calls.append(ctx_hidden.shape[0])

    class _StubCtx:
        is_dummy_run = False

    stages = [_StageStub(), _StageStub(), _StageStub()]

    class _Wrapper(DSparkDraftModel):
        # project_context is stage 0's main_proj/main_norm; stub it so the test
        # covers the fan-out, not the projection.
        def project_context(self, taps):
            return self.concat_taps(taps)

        @property
        def context_layers(self):
            return stages

    import atom.utils.forward_context as fc

    saved = fc.get_forward_context
    fc.get_forward_context = lambda: type("_FC", (), {"context": _StubCtx()})()
    try:
        DSparkDraftModel.write_context_kv(
            _Wrapper(), [torch.zeros(4, 1), torch.zeros(4, 1)], None
        )
    finally:
        fc.get_forward_context = saved
    assert calls == [4, 4, 4], "one rolling-KV write per stage"


def test_concat_taps_joins_only_what_needs_joining():
    from atom.models.dspark_draft import DSparkDraftModel

    block = torch.randn(4, 6)
    assert DSparkDraftModel.concat_taps([block]) is block
    # Under PP a relayed pair can lead the list beside a tap captured here.
    taps = [torch.randn(4, 4), torch.randn(4, 2)]
    assert torch.equal(DSparkDraftModel.concat_taps(taps), torch.cat(taps, -1))


@pytest.mark.parametrize("flavor", ["v4", "kimi_k3", "kimi_k3_gqa", "minimax_m3"])
def test_concatenating_drafts_project_the_joined_taps(flavor):
    """The proposers hand every draft the taps; a draft whose projection
    takes the concatenation joins them itself, so it projects what the
    proposer used to join for it."""
    from torch import nn

    seen = []

    def proj(x):
        seen.append(x)
        return x

    if flavor == "v4":
        from atom.models.deepseek_v4_dspark import DeepseekV4DSpark

        draft = DeepseekV4DSpark.__new__(DeepseekV4DSpark)
        nn.Module.__init__(draft)
        stage0 = types.SimpleNamespace(main_proj=proj, main_norm=lambda x: x)
        draft.model = types.SimpleNamespace(mtp=[stage0])
    elif flavor == "kimi_k3":
        from atom.models.kimi_k3_dspark import KimiK3DSpark

        draft = KimiK3DSpark.__new__(KimiK3DSpark)
        nn.Module.__init__(draft)
        draft.context_proj, draft.context_norm = proj, lambda x: x
    elif flavor == "kimi_k3_gqa":
        from atom.models.kimi_k3_dspark_gqa import KimiK3DSparkGQA

        draft = KimiK3DSparkGQA.__new__(KimiK3DSparkGQA)
        nn.Module.__init__(draft)
        draft.fc, draft.hidden_norm = proj, lambda x: x
    else:
        from atom.models.minimax_m3.dspark import MiniMaxM3DSpark

        draft = MiniMaxM3DSpark.__new__(MiniMaxM3DSpark)
        nn.Module.__init__(draft)
        draft.fc, draft.hidden_norm = proj, lambda x: x
    taps = [torch.randn(5, 3) for _ in range(3)]
    assert torch.equal(draft.project_context(taps), torch.cat(taps, -1))
    joined = torch.randn(5, 9)
    assert draft.project_context([joined]) is joined
    assert len(seen) == 2


def test_attention_is_reached_only_through_the_opaque_op():
    # The fused qk_norm_rope_maybe_quant lazily JIT-builds a flydsl kernel, and
    # Dynamo cannot trace the builder (it hits function.__new__). Tracing into
    # dspark_attention graph-breaks, and the break splits the forward into two
    # Dynamo graphs -- the second trips "VllmBackend can only be called once".
    #
    # The V4 target calls the identical kernel safely because its call site is
    # behind torch.ops.aiter.v4_attn_compress_launch. Mirror that, and keep it
    # mirrored.
    import ast
    import inspect
    import textwrap

    import torch as _t

    from atom.models import deepseek_v4_dspark as m

    op = _t.ops.aiter.dspark_block_attention
    assert op is not None
    # Registered as a split point: backends._split_judge_func tests the
    # attribute, not compilation_config.splitting_ops.
    assert getattr(op, "spliting_op", False) is True

    # forward_block (traced) must go through the op, never call the method.
    tree = ast.parse(textwrap.dedent(inspect.getsource(m.DSparkLayer.forward_block)))
    calls = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute):
                calls.add(fn.attr)
    assert "dspark_block_attention" in calls
    assert "dspark_attention" not in calls, (
        "forward_block must reach attention through the opaque op; calling the "
        "method directly puts the flydsl JIT builder back inside the trace"
    )


def test_opaque_attention_fake_impl_matches_real_output_shape():
    # A wrong fake impl mis-sizes every downstream op in the compiled graph.
    # dspark_attention returns [B, T, dim] -- same shape as its input x.
    from torch._subclasses.fake_tensor import FakeTensorMode

    from atom.models.deepseek_v4_dspark import _dspark_block_attention_fake

    B, T, W, dim = 2, 5, 128, 64
    with FakeTensorMode():
        x = torch.empty(B, T, dim, dtype=torch.bfloat16)
        out = _dspark_block_attention_fake(
            x,
            torch.empty(B, dtype=torch.int64),
            torch.empty(B, T, dtype=torch.int64),
            torch.empty(B, W, dtype=torch.bool),
            torch.empty(B, T, W + T, dtype=torch.int32),
            "layer",
        )
    assert out.shape == (B, T, dim)
    assert out.dtype == torch.bfloat16


def test_lm_head_and_markov_sampler_are_outside_the_compiled_region():
    # Under TP, ParallelLMHead's aiter all_gather lazily JIT-loads an aiter
    # module on first call, and tracing that loader reaches
    # shutil.which() -> posix.stat, which Dynamo cannot trace. Same
    # graph-break-then-"VllmBackend can only be called once" failure as the
    # attention path. The V4 target draws the line in the same place: its LM
    # head lives in compute_logits, outside the decorated model's forward.
    import ast
    import inspect
    import textwrap

    from atom.models.deepseek_v4_dspark import _DSparkInner

    tree = ast.parse(textwrap.dedent(inspect.getsource(_DSparkInner.forward)))
    attrs = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            attrs.add(node.attr)
    assert "get_logits" not in attrs, "LM head must not be traced"
    assert "forward_head" not in attrs, "Markov sampler must not be traced"

    # That the wrapper actually runs them is asserted where it can be
    # observed -- `test_forward_spec_passes_the_batch_through_unpadded` records
    # `head_and_sample`'s arguments, which only happens if it was called.

    # head_and_sample is a plain method: the decorator replaces only __call__.
    assert callable(_DSparkInner.head_and_sample)


@pytest.mark.parametrize("is_dummy", [True, False], ids=["dummy", "real"])
@pytest.mark.parametrize("B", [1, 4])
def test_forward_spec_passes_the_batch_through_unpadded(is_dummy, B):
    """No pad, on any batch, dummy or not.

    `forward_spec` used to repeat a B==1 dummy run to B==2: warmup was the
    first traced call and `mark_dynamic` cannot make a size-1 dim dynamic.
    Under `--enable-dp-attention` that pad ran 2*T MoE rows against a
    `dp_metadata` sized for B==1 and tripped reduce_scatterv, so #1915 fixed
    it upstream instead -- `warmup_model` gives a block drafter >= 2 sequences,
    so the first trace is already B>=2 -- and dropped the pad entirely.

    The two tests that covered the pad were left behind asserting a `repeat(2)`
    that no longer happens and an `"is_dummy and" in src` that is no longer in
    the source. Both were red from the day #1915 landed and nobody was told,
    because this module `importorskip`s aiter and CI has none. This is the
    contract that replaced them, and it is read off the call rather than off
    the source: the pad would show up here as a batch the inner model did not
    ask for.

    `is_dummy` is still varied because "dummy runs are not special either" is
    half of what changed.

    Batch padding lives in the drafter now, not here: `propose` rounds the block
    up to the target's captured running_bs before calling this
    (`test_propose_drafts_at_the_captured_graph_bs`). This end stays pass-through.
    """
    from atom.models.deepseek_v4_dspark import DeepseekV4DSpark

    T = 5
    seen = {}

    class _StubInner:
        def __call__(self, input_ids, positions, num_draft):
            seen["B"] = input_ids.shape[0]
            seen["positions"] = positions.tolist()
            return torch.zeros(input_ids.shape[0] * num_draft, 4), torch.zeros(
                input_ids.shape[0], num_draft, 4
            )

        forward = __call__

        @staticmethod
        def head_and_sample(normed, hc_hidden, anchor_ids):
            seen["normed_rows"] = normed.shape[0]
            seen["hc_B"] = hc_hidden.shape[0]
            seen["anchor_B"] = anchor_ids.shape[0]
            return "draft", "conf"

    stub = DeepseekV4DSpark.__new__(DeepseekV4DSpark)
    stub.model = _StubInner()
    stub.block_size = T
    stub._compiled_num_draft = None

    import atom.utils.forward_context as fc

    saved = fc.get_forward_context
    fc.get_forward_context = lambda: type(
        "_FC", (), {"context": type("_C", (), {"is_dummy_run": is_dummy})()}
    )()
    try:
        stub.forward_spec(
            torch.full((B,), 7, dtype=torch.int32),
            torch.full((B,), 11, dtype=torch.int64),
            num_draft=T,
        )
    finally:
        fc.get_forward_context = saved

    assert seen["B"] == B
    # Outputs always come back sliced to the real batch.
    assert (seen["normed_rows"], seen["hc_B"], seen["anchor_B"]) == (B * T, B, B)


# --------------------------------------------------------------------------- #
# DSpark's wiring into the draft-graph machine. The machine's own invariants
# live in tests/test_draft_graph.py, which needs no aiter and so runs in CI.
# --------------------------------------------------------------------------- #

_GRAPH_BS = [1, 2, 4, 8, 16, 32, 48, 64, 128, 256]


def _stub_forward_context(*, scheduled_bs, target_bs):
    context = types.SimpleNamespace(
        scheduled_bs=scheduled_bs,
        running_bs=target_bs,
        # Rows, not sequences -- a DSpark ragged step leaves these wildly apart.
        # The drafter pads in SEQUENCES, so a stub that agreed would prove
        # nothing about which of the two it reads.
        running_tokens=target_bs * 337,
        is_dummy_run=False,
        is_draft=False,
        is_prefill=False,
        positions=None,
        forward_mode=None,
    )
    # `prepare_decode` publishes the ring slots at the PADDED batch, so the stub
    # does too -- the block slices to that length and nothing stages it.
    attn_metadata = types.SimpleNamespace(
        is_mixed=False,
        state_slot_out=torch.arange(max(target_bs, scheduled_bs), dtype=torch.int32)
        + 100,
    )
    return types.SimpleNamespace(context=context, attn_metadata=attn_metadata)


def _proposer_with_graph_bs(
    monkeypatch, *, eplb=False, mtp_k=5, window=128, captured=True
):
    """A DSparkProposer carrying only what the block pass reads.

    ``captured`` is the fixture keeping its own name's promise: the startup
    sweep records every capture size, and `propose` widens only for a batch
    that has a recording. Answered through `is_captured` rather than by
    recording into its request buckets, so `run` still reaches the backbone -- the only place these
    tests can watch the width. `captured=False` is the no-recording case, where
    widening would hand the variable-length MoE gather rows nothing replays.
    """
    from atom.spec_decode.draft_graph import DraftGraph
    from atom.spec_decode.dspark_proposer import DSparkProposer

    monkeypatch.setattr(
        DraftGraph,
        "is_captured",
        lambda self, running_bs: captured and running_bs in _GRAPH_BS,
    )

    monkeypatch.setattr(DSparkProposer, "_with_draft", False, raising=False)
    monkeypatch.setattr(DSparkProposer, "_captures_aux", True, raising=False)
    monkeypatch.setattr(DSparkProposer, "verify_scheduler", None, raising=False)

    p = DSparkProposer.__new__(DSparkProposer)

    p._fused_meta = False  # the generic block metadata path
    p.config = types.SimpleNamespace(
        max_num_seqs=256,
        eplb_enable=eplb,
        # What `set_forward_context` reads; the warm goes through it.
        parallel_config=types.SimpleNamespace(data_parallel_size=1),
        compilation_config=types.SimpleNamespace(static_forward_context={}),
    )
    p.device = torch.device("cpu")
    p.mtp_k = mtp_k
    p.lossless = None  # lossless sampling off: the greedy draft
    p.model = types.SimpleNamespace(
        vocab_size=1024,
        window_size=window,
        supports_block_graph=True,
        block_query_rows=lambda num_draft: num_draft,
    )
    p.runner = types.SimpleNamespace(
        capture_sizes=list(_GRAPH_BS),
        attn_metadata_builder=types.SimpleNamespace(
            row_ids=torch.arange(p.config.max_num_seqs + 1, dtype=torch.int32)
        ),
        running_tokens_per_dp_rank=np.zeros(1, dtype=np.int32),
        forward_vars={
            "batch_info": types.SimpleNamespace(gpu=torch.zeros(3, dtype=torch.int32))
        },
    )
    p._build_draft_graphs()
    return p


def _on_two_dp_ranks(p):
    p.config.parallel_config = types.SimpleNamespace(
        data_parallel_size=2, data_parallel_rank=0
    )
    p.runner.running_tokens_per_dp_rank = np.zeros(2, dtype=np.int32)


def _install_block_halves(p, inner):
    """Give a stub draft model the two halves ``DSparkDraftModel`` declares.

    V4 keeps its backbone and head on an inner compiled module and the real
    ``DeepseekV4DSpark`` forwards to them exactly like this, so the double
    stays on the surface the proposer actually uses.
    """
    from atom.models.deepseek_v4_dspark import DeepseekV4DSpark

    p.model.model = inner
    p.model.prepare_block = types.MethodType(DeepseekV4DSpark.prepare_block, p.model)
    p.model.block_backbone = lambda ids, pos, num_draft: inner(ids, pos, num_draft)
    # Which head each call asked for, `greedy` or the bound sampling.
    p.model.greedy_heads = []

    def head_and_sample(out, ids, _, *, greedy=False):
        p.model.greedy_heads.append(greedy)
        return inner.head_and_sample(*out, ids)

    p.model.head_and_sample = head_and_sample
    return p


def _run_propose(p, fc, scheduled_bs, monkeypatch, seen):
    import atom.spec_decode.dspark_proposer as mod

    def _backbone(ids, pos, num_draft):
        seen["B"] = ids.shape[0]
        seen["positions_B"] = pos.shape[0]
        seen["slots"] = fc.attn_metadata.state_slot_out.clone()
        return ("normed", ids.shape[0])

    class _Inner:
        # A real class, not SimpleNamespace: __call__ is looked up on the type.
        __call__ = staticmethod(_backbone)

        # The real bundle, not a stub: `mask_pad_tail` is what keeps a padded
        # block from scattering draft KV, and `seen["batch_ids"]` is the only
        # place these tests can watch it.
        bufs = DSparkIndexBuffers.allocate(
            p.config.max_num_seqs, p.mtp_k, int(p.model.window_size), p.device
        )

        @classmethod
        def index_buffers(cls, draft, window, device):
            return cls.bufs

        @staticmethod
        def head_and_sample(normed, hc_hidden, anchor_ids):
            seen["batch_ids"] = _Inner.bufs.batch_ids.clone()
            return (
                torch.zeros(hc_hidden, p.mtp_k, dtype=torch.int32),
                torch.zeros(hc_hidden, p.mtp_k),
            )

    _install_block_halves(p, _Inner())
    monkeypatch.setattr(mod, "get_forward_context", lambda: fc)
    return p.propose(
        target_token_ids=None,
        target_positions=torch.arange(scheduled_bs, dtype=torch.int64) * 7 + 3,
        target_hidden_states=torch.zeros(scheduled_bs, 4),
        num_reject_tokens=None,
        next_token_ids=torch.full((scheduled_bs,), 5, dtype=torch.int32),
        last_token_indices=torch.arange(scheduled_bs, dtype=torch.int64),
    )


@pytest.mark.parametrize(
    "scheduled_bs,expect_B", [(44, 48), (50, 64), (1, 1), (64, 64), (35, 48)]
)
def test_propose_drafts_at_the_captured_graph_bs(monkeypatch, scheduled_bs, expect_B):
    """The block runs at the target's running_bs, not the live batch size.

    Without this the drafter hands aiter a fresh width on every distinct decode
    batch and flydsl builds a new hgemm for each -- in-process, so the stall
    lands mid-serve and every restart pays it again.
    """
    seen = {}
    p = _proposer_with_graph_bs(monkeypatch)
    fc = _stub_forward_context(scheduled_bs=scheduled_bs, target_bs=expect_B)
    out = _run_propose(p, fc, scheduled_bs, monkeypatch, seen)

    assert seen["B"] == expect_B
    assert seen["positions_B"] == expect_B
    # The block does not touch the target's ring slots: they arrive already at
    # the padded length, so there is nothing to install and nothing to restore.
    assert seen["slots"].shape[0] >= expect_B
    assert seen["slots"][:scheduled_bs].tolist() == list(range(100, 100 + scheduled_bs))
    assert out.shape[0] == scheduled_bs

    # ...but the rows it fabricated must scatter no draft KV. Their ring slot is
    # the 0 `prepare_decode` fills that tail with, and 0 is a real position, so
    # an unmasked pad row writes into another request's window.
    t = p.mtp_k
    ids = seen["batch_ids"]
    assert ids[: scheduled_bs * t].tolist() == [i // t for i in range(scheduled_bs * t)]
    assert (
        ids[scheduled_bs * t : expect_B * t].tolist()
        == [-1] * (expect_B - scheduled_bs) * t
    )


def test_propose_states_both_units_of_its_own_pass(monkeypatch):
    """The draft's shape, and it is the pass's own, not the target's.

    `scheduled_tokens` is how many rows carry a real request, `running_tokens`
    how many the pass runs, and they DIFFER exactly when the batch was widened.
    Pinned 44 against 48 so a version that reports one number twice cannot pass.
    """
    seen = {}
    p = _proposer_with_graph_bs(monkeypatch, captured=False)
    fc = _stub_forward_context(scheduled_bs=44, target_bs=48)
    out = _run_propose(p, fc, 44, monkeypatch, seen)

    t = p.mtp_k
    assert seen["B"] == 48, "the pass runs the agreed batch, recording or not"
    assert fc.context.scheduled_tokens == 44 * t
    assert fc.context.running_tokens == 48 * t
    assert out.shape[0] == 44, "sliced back to the real requests on the way out"
    # ...and the fabricated rows still scatter no draft KV.
    ids = seen["batch_ids"]
    assert ids[44 * t : 48 * t].tolist() == [-1] * (4 * t)


def test_propose_sizes_the_draft_gather_without_asking_the_group(monkeypatch):
    """No collective here. The step already ran its one.

    Every rank's draft height is the same number by construction --
    `running_bs` came out of that reduction and the draft width is config -- so
    each can write the whole table itself. `DPMetadata.gather_running_tokens`
    all_reduces it, which would cost one CPU collective per draft pass:
    `mtp_k` of them per step for the serial drafters.

    Watched by making the ask itself fail, not by counting calls: a version
    that asks would otherwise pass here on a stub that answers.
    """
    seen = {}
    p = _proposer_with_graph_bs(monkeypatch)
    _on_two_dp_ranks(p)

    def _must_not_ask(*a, **k):
        raise AssertionError("draft asked the group for a height it already knows")

    monkeypatch.setattr(
        mod_drafter.DPMetadata, "gather_running_tokens", staticmethod(_must_not_ask)
    )
    fc = _stub_forward_context(scheduled_bs=44, target_bs=48)
    fc.dp_metadata = None
    fc.context.running_tokens_across_dp = (1, 19)  # preceding target pass
    _run_propose(p, fc, 44, monkeypatch, seen)

    t = p.mtp_k
    assert fc.dp_metadata.get_sizes_across_dp() == [48 * t, 48 * t]
    assert fc.context.running_tokens_across_dp == (48 * t, 48 * t)


def test_propose_puts_the_pass_on_the_path_its_own_shape_is_on(monkeypatch):
    """The block pass is uniform across DP and is not a prefill.

    Its height is `running_bs * draft width`, and both factors are the step's
    own reduction or config -- so every rank runs the same number of rows,
    whatever `decide` said about the TARGET's counts. That is what lets the
    table below be declared rather than asked for.

    `is_prefill` is a SEPARATE write by this same caller, not a consequence of
    publishing a shape -- the padded gather reads it to choose which of the two
    heights to check the rows against. Asserted here rather than one seam down
    because the drafter reusing the target's prefill layout needs the opposite.
    """
    seen = {}
    p = _proposer_with_graph_bs(monkeypatch)
    _on_two_dp_ranks(p)
    fc = _stub_forward_context(scheduled_bs=44, target_bs=48)
    fc.context.is_prefill = True
    fc.dp_metadata = None
    _run_propose(p, fc, 44, monkeypatch, seen)

    assert fc.context.running_tokens_are_unified is True
    assert fc.context.is_prefill is False
    assert fc.dp_metadata.get_sizes_across_dp() == [48 * p.mtp_k] * 2


class _BareFlavor(mod_drafter.Drafter):
    """The abstract methods, stubbed. `_publish_draft_shape` reads neither."""

    _resolve_mtp_k = _propose = staticmethod(lambda *a, **k: None)


def _bare_drafter(dp_size):
    """A Drafter carrying only what `_publish_draft_shape` reads.

    Not a DSparkProposer: the tests below are about the seam every flavor goes
    through, and the one that gets it wrong is the one with no fixture.
    """
    drafter = object.__new__(_BareFlavor)
    drafter.config = types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(
            data_parallel_size=dp_size, data_parallel_rank=0
        )
    )
    drafter.runner = types.SimpleNamespace(
        running_tokens_per_dp_rank=np.zeros(dp_size, dtype=np.int32)
    )
    return drafter


def test_a_height_the_group_did_not_agree_on_is_asked_for_not_declared(monkeypatch):
    """A draft pass sized off this rank alone still costs the collective.

    `running_bs * width` is the same number everywhere; a pass carrying this
    rank's own token stream is not, and declaring it uniform states an equality
    no reduction ever checked.

    How the ask reaches the group is tested in tests/test_dp_metadata.py. The
    two counts are pinned apart so forwarding the wrong one fails here.
    """
    asked = []

    def _gather(cfg, running_tokens):
        asked.append(running_tokens)
        return np.array([running_tokens, 5], dtype=np.int32)

    monkeypatch.setattr(
        mod_drafter.DPMetadata, "gather_running_tokens", staticmethod(_gather)
    )
    fc = _stub_forward_context(scheduled_bs=44, target_bs=48)

    _bare_drafter(2)._publish_draft_shape(
        fc,
        scheduled_tokens=308,
        running_tokens=336,
        running_tokens_are_unified=False,
        scheduled_tokens_gpu=torch.zeros(1, dtype=torch.int32),
    )
    assert fc.context.running_tokens_are_unified is False
    assert asked == [336], "a ragged height is discovered, and it is what RUNS"
    assert fc.context.running_tokens_across_dp == (336, 5)

    _bare_drafter(2)._publish_draft_shape(
        fc,
        scheduled_tokens=308,
        running_tokens=336,
        running_tokens_are_unified=True,
        scheduled_tokens_gpu=torch.zeros(1, dtype=torch.int32),
    )
    assert fc.context.running_tokens_are_unified is True
    assert asked == [336], "an agreed height is worth no ask"
    assert fc.dp_metadata.get_sizes_across_dp() == [336, 336]


def test_publishing_a_shape_does_not_decide_whether_it_is_a_prefill():
    """Two different questions, and one drafter answers them differently.

    A draft step that reuses the target's own prefill layout -- Eagle's first
    -- runs the target's ragged token stream through metadata that still
    describes a prefill, so clearing the flag here would send every MLA layer,
    the indexer and PCP down the decode branch on a pass that is not one.
    """
    fc = _stub_forward_context(scheduled_bs=44, target_bs=48)
    fc.context.is_prefill = True

    # dp_size 1: no metadata to build, so nothing but the flag is under test.
    scheduled_tokens_gpu = torch.zeros(1, dtype=torch.int32)
    _bare_drafter(1)._publish_draft_shape(
        fc,
        scheduled_tokens=337,
        running_tokens=337,
        running_tokens_are_unified=False,
        scheduled_tokens_gpu=scheduled_tokens_gpu,
    )

    assert fc.context.is_prefill is True
    assert fc.context.scheduled_tokens_gpu is scheduled_tokens_gpu


def test_propose_pads_under_eplb_exactly_as_it_does_without_it(monkeypatch):
    """EPLB is not a reason to decline the padding, though it used to be.

    The stated reason was the expert-load histogram: a pad row would route
    through the draft's MoE and be counted. But the TARGET pads on every
    cudagraph decode step, in far greater volume -- so declining here protected
    nothing and only cost the draft its warmed shape. (Pad rows now route to -1,
    which the recorder skips.)

    Asserting the two are EQUAL, not that either is 48: a future term that
    reads the config back into the width fails here whichever way it leans.
    """
    seen_on, seen_off = {}, {}
    _run_propose(
        _proposer_with_graph_bs(monkeypatch, eplb=True),
        _stub_forward_context(scheduled_bs=44, target_bs=48),
        44,
        monkeypatch,
        seen_on,
    )
    _run_propose(
        _proposer_with_graph_bs(monkeypatch, eplb=False),
        _stub_forward_context(scheduled_bs=44, target_bs=48),
        44,
        monkeypatch,
        seen_off,
    )
    assert seen_on["B"] == seen_off["B"] == 48


def test_propose_replays_at_the_agreed_batch_even_when_it_had_to_pad(
    monkeypatch, req_graph_recordings
):
    """The seam, end to end through `propose`.

    A step whose real batch is 44 runs the block at the agreed 48 and stands in
    for the recording there. Watched through the recording being returned and
    the backbone never running -- asserting the label alone would pass on a
    `run` that replays nothing.

    """
    seen = {}
    p = _proposer_with_graph_bs(monkeypatch)
    recorded = (
        torch.full((48, p.mtp_k), 9, dtype=torch.int32),
        torch.zeros(48, p.mtp_k),
    )
    replays = []
    req_graph_recordings.add(48, recorded, on_replay=lambda: replays.append(1))
    fc = _stub_forward_context(scheduled_bs=44, target_bs=48)
    out = _run_propose(p, fc, 44, monkeypatch, seen)
    assert replays == [1], "must replay the recording at the agreed batch"
    assert "B" not in seen, "the backbone must not run when the recording stands in"
    # Sliced back to the real batch: the 4 fabricated rows are the recording's
    # to compute and nobody's to return.
    assert out.tolist() == recorded[0][:44, : p.mtp_k].tolist()


def test_propose_pads_a_dp_sync_dummy_exactly_like_the_rank_with_work(monkeypatch):
    """`is_dummy_run` is per-rank, so the draft's width must not read it.

    One DP step runs the rank holding sequences for real while the others run
    dummies purely to reach the collectives. A width that shrank on the dummies
    would put two shapes into one MoE all_gather.
    """
    widths = []
    for dummy in (False, True):
        seen = {}
        p = _proposer_with_graph_bs(monkeypatch)
        fc = _stub_forward_context(scheduled_bs=44, target_bs=48)
        fc.context.is_dummy_run = dummy
        _run_propose(p, fc, 44, monkeypatch, seen)
        widths.append(seen["B"])
    assert widths == [48, 48]


def test_the_token_map_is_usable_before_any_step_has_padded():
    """The startup sweep runs the block before `propose` ever calls
    `mask_pad_tail`, so `allocate` may not leave this undefined: the scatter
    reads it as a liveness gate and would drop a random subset of the warm.
    """
    bufs = DSparkIndexBuffers.allocate(8, 2, 4, torch.device("cpu"))
    assert bufs.batch_ids.tolist() == [i // 2 for i in range(16)]


def test_the_warm_marks_its_context_as_a_draft(monkeypatch):
    """A capture bakes every Python branch taken while it is made.

    `is_draft` gates the aux-capture hook away from the draft's own forward
    (`Drafter._make_aux_hook`), and the draft shares the target's embedding --
    so a warm that leaves it False records that hook copying the draft's own
    embedding over the buffer it exists to protect, on every replay after.
    """
    seen = {}
    p = _proposer_with_graph_bs(monkeypatch)
    monkeypatch.setenv("ATOM_DRAFT_CUDAGRAPH", "0")  # capture needs a GPU
    fc = _stub_forward_context(scheduled_bs=8, target_bs=8)
    assert fc.context.is_draft is False, "the capture builder leaves it off"

    class _Inner:
        @staticmethod
        def __call__(ids, pos, num_draft):
            seen["is_draft"] = fc.context.is_draft
            return ("normed", ids.shape[0])

        @staticmethod
        def head_and_sample(normed, hc_hidden, anchor_ids):
            return None, None

    _install_block_halves(p, _Inner())
    import atom.spec_decode.dspark_proposer as mod

    monkeypatch.setattr(mod, "get_forward_context", lambda: fc)
    p.runner.rank = 0
    p.warmup_draft_graphs(lambda bs: (fc.attn_metadata, fc.context))
    assert seen["is_draft"] is True


@pytest.mark.parametrize("num_draft", [1, 3, 7])
@pytest.mark.parametrize("includes_anchor", [False, True])
def test_real_warmup_and_runtime_publish_model_query_rows(
    monkeypatch, num_draft, includes_anchor
):
    from atom.model_engine.model_runner import tokenIDProcessor
    from atom.utils import CpuGpuBuffer

    proposer = _proposer_with_graph_bs(monkeypatch, mtp_k=num_draft)
    query_rows = num_draft + int(includes_anchor)
    proposer.model.block_query_rows = lambda width: width + int(includes_anchor)

    processor = object.__new__(tokenIDProcessor)
    processor.runner = types.SimpleNamespace(h2d_groups=None)
    processor.batch_info = CpuGpuBuffer(
        3, dtype=torch.int32, device="cpu", pin_memory=False
    )
    processor.input_ids = types.SimpleNamespace(gpu=torch.zeros(8, dtype=torch.int32))
    processor._stage_input_ids = lambda batch, max_q, group: (
        processor.input_ids.gpu[: batch.total_tokens_num],
        None,
    )
    processor.recv_spec_status = lambda: (
        np.zeros(0, dtype=np.int32),
        np.zeros(0, dtype=np.int32),
    )
    processor.bind_drafter_widths(proposer)
    proposer.runner.forward_vars["batch_info"] = processor.batch_info

    seen = {}
    fc = _stub_forward_context(scheduled_bs=2, target_bs=2)

    class _Inner:
        @staticmethod
        def __call__(ids, positions, width):
            del positions, width
            seen["model_rows"] = fc.context.running_tokens
            seen["device_rows"] = int(fc.context.scheduled_tokens_gpu)
            return ("normed", ids.shape[0])

        @staticmethod
        def head_and_sample(normed, batch, anchor_ids):
            del normed, anchor_ids
            return torch.zeros(batch, num_draft, dtype=torch.int32), None

    _install_block_halves(proposer, _Inner())
    monkeypatch.setenv("ATOM_DRAFT_CUDAGRAPH", "0")
    monkeypatch.setattr(
        "atom.spec_decode.dspark_proposer.get_forward_context", lambda: fc
    )
    proposer.runner.rank = 0
    proposer.runner.capture_sizes = [2]

    def build_context(*, bs):
        batch = types.SimpleNamespace(
            total_seqs_num=bs,
            total_tokens_num=bs,
            produces_output=lambda: False,
        )
        tokenIDProcessor.prepare_input_ids(processor, batch, query_rows, None)
        processor.batch_info.copy_to_gpu(3)
        return fc.attn_metadata, fc.context

    proposer.warmup_draft_graphs(build_context)

    assert processor.batch_info.np.tolist() == [2, 2, 2 * query_rows]
    assert seen == {
        "model_rows": 2 * query_rows,
        "device_rows": 2 * query_rows,
    }


def test_the_pad_sentinel_lifts_off_a_row_that_becomes_real_again():
    """The half a single step cannot show: the batch shrinks, then grows.

    `batch_ids` outlives the step, so marking without restoring would leave the
    -1 on rows the next, larger batch fills with real requests -- and a -1 there
    drops that request's draft KV silently, which reads as lost acceptance
    rather than as a bug.
    """
    bufs = DSparkIndexBuffers.allocate(8, 2, 4, torch.device("cpu"))
    row_ids = torch.arange(9, dtype=torch.int32)

    bufs.mask_pad_tail(row_ids, 2, 6)
    assert bufs.batch_ids[:12].tolist() == [0, 0, 1, 1] + [-1] * 8

    bufs.mask_pad_tail(row_ids, 5, 6)
    assert bufs.batch_ids[:12].tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, -1, -1]


def test_confidence_is_sliced_back_before_the_verify_scheduler(monkeypatch):
    """compute_ell reads its batch size off confidence.shape and zips the ell it
    returns against batch.req_ids by position, so a pad row silently shifts every
    request's verify length."""
    from atom.spec_decode.dspark_proposer import DSparkProposer

    seen = {}
    p = _proposer_with_graph_bs(monkeypatch)
    sched = types.SimpleNamespace(
        compute_ell=lambda conf: seen.setdefault("ell_bs", conf.shape[0]),
        set_last_ell=lambda ell: None,
    )
    monkeypatch.setattr(DSparkProposer, "verify_scheduler", sched, raising=False)
    fc = _stub_forward_context(scheduled_bs=44, target_bs=48)
    _run_propose(p, fc, 44, monkeypatch, seen)
    assert seen["B"] == 48
    assert seen["ell_bs"] == 44


def test_the_block_wires_both_its_backbone_and_its_head_into_the_pass(monkeypatch):
    """DSpark's own wiring, not the machine's ordering (that is in
    tests/test_draft_graph.py): the head must be the pass's EPILOGUE, so warming
    reaches it. It has its own per-shape flydsl builder, and leaving it out is
    how `hipModuleLoadData` went 0 -> 4 on the reproducer once.
    """
    ran = []
    p = _proposer_with_graph_bs(monkeypatch)
    monkeypatch.setenv("ATOM_DRAFT_CUDAGRAPH", "0")  # capture needs a GPU

    class _Inner:
        @staticmethod
        def __call__(ids, pos, num_draft):
            ran.append("backbone")
            return ("normed", ids.shape[0])

        @staticmethod
        def head_and_sample(normed, hc_hidden, anchor_ids):
            ran.append("head")
            return None, None

    _install_block_halves(p, _Inner())
    fc = _stub_forward_context(scheduled_bs=8, target_bs=8)
    import atom.spec_decode.dspark_proposer as mod

    monkeypatch.setattr(mod, "get_forward_context", lambda: fc)
    p.block.warmup(8)
    assert ran == ["backbone", "head"]

    # ...and the forward really is only the backbone, so `capture_epilogue=False`
    # would keep the LM head's all-gather out of a capture.
    ran.clear()
    p.block.forward(
        8,
        anchor_ids=torch.zeros(8, dtype=torch.int32),
        anchor_positions=torch.zeros(8, dtype=torch.int64),
    )
    assert ran == ["backbone"]


@pytest.mark.parametrize("window", [128, 64, 7])
def test_the_block_warms_where_the_whole_rolling_window_is_valid(monkeypatch, window):
    """The seed decides which shape the warm compiles, not merely that it runs.

    An anchor at position 0 masks every window slot but the last, so the warm
    builds a near-empty-window variant and steady-state decode still meets its
    own shape fresh -- the same defect class as leaving the LM head out of the
    warm, and just as invisible: the pass runs, the graph captures, only the
    flydsl build moves back into serving.

    Asserted against the model's own ``window_size`` at three widths, so a seed
    that happened to write the literal 128 would not pass.
    """
    seen = {}
    p = _proposer_with_graph_bs(monkeypatch, window=window)
    monkeypatch.setenv("ATOM_DRAFT_CUDAGRAPH", "0")  # capture needs a GPU

    class _Inner:
        @staticmethod
        def __call__(ids, pos, num_draft):
            seen["pos"] = pos.clone()
            return ("normed", ids.shape[0])

        @staticmethod
        def head_and_sample(normed, hc_hidden, anchor_ids):
            return None, None

    _install_block_halves(p, _Inner())
    fc = _stub_forward_context(scheduled_bs=8, target_bs=8)
    import atom.spec_decode.dspark_proposer as mod

    monkeypatch.setattr(mod, "get_forward_context", lambda: fc)
    p.block.warmup(8)

    assert seen["pos"].shape[0] == 8
    assert (seen["pos"] >= window).all(), seen["pos"].tolist()


def test_warming_the_block_on_a_dummy_context_is_refused(monkeypatch):
    """A dummy context carries an all-zero rolling window, and the seed cannot
    tell: it writes positions and reads the ring slots off whatever context it
    is handed. Warming there compiles against zeros and shows up only as lost
    acceptance downstream, so the pass refuses instead.

    The armed half is the second call: the same warm on a real context reaches
    the backbone, so the raise below is the guard firing and not the stub
    failing to be reachable.
    """
    reached = []
    p = _proposer_with_graph_bs(monkeypatch)
    monkeypatch.setenv("ATOM_DRAFT_CUDAGRAPH", "0")

    class _Inner:
        @staticmethod
        def __call__(ids, pos, num_draft):
            reached.append("backbone")
            return ("normed", ids.shape[0])

        @staticmethod
        def head_and_sample(normed, hc_hidden, anchor_ids):
            return None, None

    _install_block_halves(p, _Inner())
    fc = _stub_forward_context(scheduled_bs=8, target_bs=8)
    import atom.spec_decode.dspark_proposer as mod

    monkeypatch.setattr(mod, "get_forward_context", lambda: fc)

    fc.context.is_dummy_run = True
    with pytest.raises(AssertionError, match="dummy"):
        p.block.warmup(8)
    assert reached == []

    fc.context.is_dummy_run = False
    p.block.warmup(8)
    assert reached == ["backbone"]


def test_both_flavors_declare_one_block_pass_bound_to_the_same_halves(monkeypatch):
    """One block pass with one set of bindings, whichever flavor this is.

    The bindings used to be chosen per flavor; the halves they name now live on
    the draft model, so the declaration no longer knows which drafter it serves.
    """
    from atom.spec_decode.dspark_proposer import DSparkProposer

    p = _proposer_with_graph_bs(monkeypatch)
    assert p.draft_graphs == (p.block,)
    assert p.block.forward == p._block_backbone
    assert p.block.epilogue == p._block_head

    monkeypatch.setattr(DSparkProposer, "_with_draft", True, raising=False)
    p._build_draft_graphs()
    assert p.draft_graphs == (p.block,)
    assert p.block.forward == p._block_backbone
    assert p.block.epilogue == p._block_head


def _armed(draws_q):
    """A lossless stand-in: only what `propose` and the declaration read."""
    return types.SimpleNamespace(
        staging=types.SimpleNamespace(draws_q=draws_q, consume=lambda: None)
    )


def test_an_armed_drafter_declares_a_greedy_block_beside_the_sampled_one(
    monkeypatch,
):
    """Armed without DP: two passes over one backbone, the sampled head in
    ``block`` and the greedy one in ``block_greedy``. With DP the choice
    would be per rank, so only ``block`` is declared."""
    p = _proposer_with_graph_bs(monkeypatch)
    assert p.block_greedy is None
    p.lossless = _armed(True)
    p._build_draft_graphs()
    assert p.draft_graphs == (p.block, p.block_greedy)
    assert p.block_greedy.forward == p.block.forward == p._block_backbone
    assert p.block.epilogue == p._block_head
    assert p.block_greedy.epilogue == p._block_head_greedy
    assert p.block_greedy.label(4, 8).endswith(" greedy")
    assert not p.block.label(4, 8).endswith(" greedy")

    p = _proposer_with_graph_bs(monkeypatch)
    _on_two_dp_ranks(p)
    p.lossless = _armed(True)
    p._build_draft_graphs()
    assert p.draft_graphs == (p.block,) and p.block_greedy is None


@pytest.mark.parametrize("draws_q", [True, False])
def test_a_step_that_draws_no_q_replays_the_greedy_block(monkeypatch, draws_q):
    """The pass is picked once per step and carries the anchors, the run and
    the profiler label; only the greedy one asks the head for ``greedy``."""
    import atom.spec_decode.dspark_proposer as mod

    seen, labels = {}, []
    p = _proposer_with_graph_bs(monkeypatch)
    p.lossless = _armed(draws_q)
    p._build_draft_graphs()
    monkeypatch.setattr(
        mod, "record_function", lambda name: labels.append(name) or nullcontext()
    )
    fc = _stub_forward_context(scheduled_bs=8, target_bs=8)
    _run_propose(p, fc, 8, monkeypatch, seen)

    ran, idle = (p.block, p.block_greedy) if draws_q else (p.block_greedy, p.block)
    assert p.model.greedy_heads == [not draws_q]
    assert ran.buffer("anchor_ids", 8).tolist() == [5] * 8
    assert idle.buffer("anchor_ids", 8).tolist() == [0] * 8
    (label,) = [name for name in labels if name.startswith("propose_dspark")]
    assert (" greedy" in label) is (not draws_q)


def test_the_backbone_gets_the_positions_the_slot_mapping_was_built_from(monkeypatch):
    """The paged flavor hands over `_blk_positions`, not the staged anchors.

    The slot mapping and the positions the layers see have to be one tensor.
    The window flavor has no such buffer and passes the anchors straight
    through -- the whole of the difference left after the halves moved onto
    the model.
    """
    from atom.spec_decode.dspark_proposer import DSparkProposer

    p = _proposer_with_graph_bs(monkeypatch)
    anchors = torch.arange(4, dtype=torch.int64)
    assert p._block_positions(4, anchors) is anchors

    t = p.draft_tokens_per_seq
    monkeypatch.setattr(DSparkProposer, "_with_draft", True, raising=False)
    p._blk_positions = torch.arange(8 * t, dtype=torch.int64).view(8, t)
    got = p._block_positions(4, anchors)
    assert got.data_ptr() == p._blk_positions.data_ptr()
    assert got.shape == (4 * t,)
    assert torch.equal(got, p._blk_positions[:4].reshape(-1))


def test_qk_norm_rope_short_circuits_dummy_run():
    # warmup_model runs BEFORE allocate_kv_cache, so the SWA plane this kernel
    # writes into is not bound yet. the attention has always guarded dummy_run;
    # called from `_attn_pre` this sits UPSTREAM of that guard and needs its
    # own. Getting that wrong died in `flydsl_hca_compress_attn` on a None
    # kv_cache, so the guard is asserted where it now has to live.
    import types

    import pytest

    try:
        from atom.models.deepseek_v4 import DeepseekV4Attention
    except ImportError as e:
        # `forward_context`: conftest stubs `atom.config` for the rest of the
        # suite and `module_dispatch_ops` then cannot resolve
        # `plugin_graph_is_piecewise`, which is why the sibling V4
        # tests here only pass when this file runs alone. Anything else is a
        # real import break and must not be skipped past.
        if "aiter" not in str(e) and "forward_context" not in str(e):
            raise
        pytest.skip(f"deepseek_v4 not importable here: {e}")

    import atom.models.deepseek_v4 as v4

    T, H, D, RD = 4, 2, 64, 16
    layer = types.SimpleNamespace(
        n_local_heads=H, head_dim=D, rope_head_dim=RD, kv_fp8=False
    )
    fc = types.SimpleNamespace(context=types.SimpleNamespace(is_dummy_run=True))
    saved = v4.get_forward_context
    v4.get_forward_context = lambda: fc
    try:
        # No attn_metadata, no kv_norm, no rotary_emb, no swa_plane on the stub:
        # reaching past the guard is an AttributeError, which is the assertion.
        qkn = DeepseekV4Attention._qk_norm_rope(
            layer,
            torch.zeros(T, H * D),
            torch.zeros(T, D),
            torch.zeros(T, dtype=torch.int32),
        )
    finally:
        v4.get_forward_context = saved

    # Shapes still have to be right -- warmup's output is consumed downstream,
    # and the op's fake impl promises exactly these.
    assert qkn.q_sa.shape == (T, H, D) and qkn.kv.shape == (T, D)
    assert torch.all(qkn.q_sa == 0) and torch.all(qkn.kv == 0)


def test_every_half_of_the_core_short_circuits_dummy_run():
    # warmup_model runs BEFORE allocate_kv_cache: the SWA plane and the
    # Compressor/Indexer caches are all unbound. The attention has always guarded
    # dummy_run, but BOTH halves of it now also run from `_attn_pre`, a graph
    # piece earlier -- outside that guard. Each needs its own, and guarding one
    # and not the other is exactly the bug that shipped twice: both times it
    # died in `flydsl_hca_compress_attn` on a None kv_cache.
    #
    # So this asserts the property over EVERY entry point `_attn_pre` can reach
    # under the narrow split, rather than over whichever one was most recently
    # added.
    import types

    import pytest

    try:
        from atom.models.deepseek_v4 import DeepseekV4Attention
    except ImportError as e:
        if "aiter" not in str(e) and "forward_context" not in str(e):
            raise
        pytest.skip(f"deepseek_v4 not importable here: {e}")

    import atom.models.deepseek_v4 as v4

    T, H, D, RD = 4, 2, 64, 16
    q, kv_pre = torch.zeros(T, H * D), torch.zeros(T, D)
    positions = torch.zeros(T, dtype=torch.int32)

    def _explode(*a, **k):
        raise AssertionError("a paged kernel ran: the KV caches are not bound yet")

    # Deliberately bare: anything that reaches past the guard touches an
    # attribute this stub does not have, or an exploding collaborator.
    layer = types.SimpleNamespace(
        n_local_heads=H,
        head_dim=D,
        rope_head_dim=RD,
        kv_fp8=False,
        compress_ratio=4,
        skip_topk=False,
        indexer=types.SimpleNamespace(topk=_explode, compressor=_explode),
        compressor=_explode,
        _fill_csa_paged_compress=_explode,
    )
    fc = types.SimpleNamespace(context=types.SimpleNamespace(is_dummy_run=True))
    saved = v4.get_forward_context
    v4.get_forward_context = lambda: fc
    try:
        qkn = DeepseekV4Attention._qk_norm_rope(layer, q, kv_pre, positions)
        x = torch.zeros(T, D)
        assert DeepseekV4Attention._launch_compressors(layer, x) is None
        o = DeepseekV4Attention._sparse_attention(layer, qkn, positions)
        assert o.shape == (T, H * D) and torch.all(o == 0)
    finally:
        v4.get_forward_context = saved

    # Shapes still have to be right: warmup's output is consumed downstream and
    # the op's fake impl promises exactly these.
    assert qkn.q_sa.shape == (T, H, D) and qkn.kv.shape == (T, D)
    assert torch.all(qkn.q_sa == 0) and torch.all(qkn.kv == 0)


def test_custom_op_bodies_only_call_methods_that_exist():
    # The custom ops resolve their layer out of `static_forward_context` and
    # then call methods on it, so a method the model no longer has is not a
    # NameError at import -- it is an AttributeError inside a compiled graph, on
    # the GPU, at capture time. That shipped: a op left behind by a reverted
    # design kept calling `self._paged_pre_ran_upstream()` after the method was
    # deleted, and every test here passed because none of them reach `_attn_pre`.
    #
    # So this reads the ops' own bodies and checks each `self.<name>` against
    # the class. Cheap, and it fails at the moment the method disappears.
    import ast
    import inspect

    import pytest

    try:
        import atom.models.deepseek_v4 as v4
    except ImportError as e:
        if "aiter" not in str(e) and "forward_context" not in str(e):
            raise
        pytest.skip(f"deepseek_v4 not importable here: {e}")

    tree = ast.parse(inspect.getsource(v4))
    # The module-level functions registered as custom ops: named in a
    # `direct_register_custom_op` call, or decorated with `mark_spliting_op`.
    registered = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = getattr(fn, "id", None) or getattr(fn, "attr", None)
        if name not in ("direct_register_custom_op", "mark_spliting_op"):
            continue
        for kw in node.keywords:
            if kw.arg in ("op_func", "gen_fake") and isinstance(kw.value, ast.Name):
                registered.add(kw.value.id)
    # `mark_spliting_op` is a decorator, so its op is the function it decorates.
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and any(
            getattr(getattr(d, "func", d), "id", None) == "mark_spliting_op"
            for d in node.decorator_list
        ):
            registered.add(node.name)

    assert registered, "found no custom ops to check -- the scan is broken"

    missing = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) or node.name not in registered:
            continue
        for sub in ast.walk(node):
            # CALLS only. Instance attributes (`self.kv_fp8`, set in __init__)
            # are not on the class and would all read as missing; methods are,
            # and a missing method is what this is for.
            if not isinstance(sub, ast.Call):
                continue
            fn = sub.func
            if (
                isinstance(fn, ast.Attribute)
                and isinstance(fn.value, ast.Name)
                and fn.value.id == "self"
                and not callable(getattr(v4.DeepseekV4Attention, fn.attr, None))
            ):
                missing.append(f"{node.name} -> self.{fn.attr}()")

    assert not missing, (
        "custom op bodies call methods DeepseekV4Attention does not have; these "
        "raise inside a compiled graph on the GPU, not at import:\n  "
        + "\n  ".join(sorted(set(missing)))
    )


def test_every_op_fake_agrees_with_its_body():
    # A fake impl that promises a different shape than the body returns does not
    # fail at the op -- it fails as `assert_size_stride` deep inside the compiled
    # graph, on the GPU, with a message about strides. That shipped: the core's
    # no-top-k stand-in returned [T, 1] while its fake promised [T, index_topk].
    #
    # Both are reachable here: the fakes are plain functions, and every body has
    # a dummy_run short-circuit that returns the same shape the real path does
    # (it has to -- warmup output feeds the layers downstream). So compare them.
    import types

    import pytest

    try:
        import atom.models.deepseek_v4 as v4
    except ImportError as e:
        if "aiter" not in str(e) and "forward_context" not in str(e):
            raise
        pytest.skip(f"deepseek_v4 not importable here: {e}")

    T, H, D, RD, TOPK = 4, 2, 64, 16, 32
    layer = types.SimpleNamespace(
        n_local_heads=H,
        head_dim=D,
        rope_head_dim=RD,
        kv_fp8=False,
        compress_ratio=4,
        skip_topk=False,
        indexer=types.SimpleNamespace(index_topk=TOPK),
    )
    q, kv_pre = torch.zeros(T, H * D), torch.zeros(T, D)
    x, positions = torch.zeros(T, D), torch.zeros(T, dtype=torch.int32)

    cfg = types.SimpleNamespace(
        compilation_config=types.SimpleNamespace(static_forward_context={"L": layer})
    )
    fc = types.SimpleNamespace(context=types.SimpleNamespace(is_dummy_run=True))
    saved_cfg, saved_fc = v4.get_current_atom_config, v4.get_forward_context
    v4.get_current_atom_config = lambda: cfg
    v4.get_forward_context = lambda: fc
    try:
        A = v4.DeepseekV4Attention
        cases = [
            (
                "v4_qk_norm_rope",
                [t.shape for t in v4._v4_qk_norm_rope_fake(q, kv_pre, positions, "L")],
                [
                    t.shape
                    for t in A._qk_norm_rope(
                        layer, q, kv_pre, positions
                    ).custom_op_return()
                ],
            ),
            (
                "v4_attn_compress_launch",
                [v4._v4_attn_compress_launch_fake(x, "L")],
                [A._launch_compressors(layer, x)],
            ),
            (
                "v4_sparse_attention",
                [
                    v4._v4_sparse_attention_fake(
                        # a real Q: the fake sizes on it, not on `positions`
                        torch.zeros(T, H, D),
                        None,
                        None,
                        None,
                        None,
                        None,
                        positions,
                        None,
                        None,
                        None,
                        "L",
                    ).shape
                ],
                [
                    A._sparse_attention(
                        layer,
                        # a real Q: the body sizes on it and asserts it is there
                        v4.QKNormRopeOut(q_sa=torch.zeros(T, H, D)),
                        positions,
                    ).shape
                ],
            ),
        ]
    finally:
        v4.get_current_atom_config, v4.get_forward_context = saved_cfg, saved_fc

    for name, fake_shapes, real_shapes in cases:
        assert fake_shapes == real_shapes, (
            f"{name}: fake promises {fake_shapes}, body returns {real_shapes}. "
            "These must match or the compiled graph fails on assert_size_stride."
        )


def test_paged_post_refuses_a_missing_q():
    # `forward()`'s narrow branch always calls `v4_sparse_attention`, so whatever
    # fills its Q must run on EVERY narrow path: one that skips
    # `v4_qk_norm_rope` sends a None Q into an aiter kernel -- a GPU-side
    # failure, and invisible to every test here because none of them reach
    # `_attn_pre`.
    #
    # So the shape of that mistake is asserted on the CPU side instead.
    import types

    import pytest

    try:
        from atom.models.deepseek_v4 import DeepseekV4Attention, QKNormRopeOut
    except ImportError as e:
        if "aiter" not in str(e) and "forward_context" not in str(e):
            raise
        pytest.skip(f"deepseek_v4 not importable here: {e}")

    import atom.models.deepseek_v4 as v4

    T, H, D = 4, 2, 64
    layer = types.SimpleNamespace(
        n_local_heads=H,
        head_dim=D,
        rope_head_dim=16,
        kv_fp8=False,
        compress_ratio=4,
        skip_topk=False,
        indexer=types.SimpleNamespace(index_topk=8),
    )
    # is_dummy_run False, or the short-circuit fires before the assertion.
    fc = types.SimpleNamespace(
        context=types.SimpleNamespace(is_dummy_run=False), attn_metadata=object()
    )
    saved = v4.get_forward_context
    v4.get_forward_context = lambda: fc
    try:
        with pytest.raises(AssertionError, match="did not run upstream"):
            DeepseekV4Attention._sparse_attention(
                layer,
                QKNormRopeOut(),  # every field None -- the broken-gate shape
                torch.zeros(T, dtype=torch.int32),
            )
    finally:
        v4.get_forward_context = saved


def test_qk_norm_rope_shapes_match_what_the_paged_kernel_asserts():
    # `_qkn_placeholder` feeds both the op's fake impl and the dummy_run
    # stand-in, so comparing those two to each other proves nothing -- they were
    # BOTH 448 wide while the real kernel produced 512, and it surfaced as
    # `assert_size_stride` inside a compiled graph on an fp8-KV run (the bf16
    # runs never touched that branch).
    #
    # So check against the CONSUMER's contract instead: the asm path of
    # `sparse_attn_v4_paged_decode` asserts its Q on these exact constants. The
    # 2buff packed width is NOT `head_dim - rope_head_dim` -- that is
    # `V4_DIM_NOPE`; the packed row adds the inline e8m0 scale and padding.
    import types

    import pytest

    try:
        import atom.models.deepseek_v4 as v4
        from atom.model_ops.v4_kernels.v4_quant import (
            V4_DIM_NOPE,
            V4_DIM_QK_PACKED,
            V4_DIM_ROPE,
        )
    except ImportError as e:
        if "aiter" not in str(e) and "forward_context" not in str(e):
            raise
        pytest.skip(f"deepseek_v4 not importable here: {e}")

    assert V4_DIM_QK_PACKED != V4_DIM_NOPE, (
        "the trap this pins is gone -- packed and nope now coincide, so "
        "deriving one from head_dim would no longer be wrong"
    )

    T, H, D, RD = 4, 2, 512, V4_DIM_ROPE
    q = torch.zeros(T, H * D)

    def layer(kv_fp8):
        return types.SimpleNamespace(
            n_local_heads=H, head_dim=D, rope_head_dim=RD, kv_fp8=kv_fp8
        )

    fp8 = v4._qkn_placeholder(layer(True), q, T, zeros=True)
    assert fp8.q_packed.shape == (T, H, V4_DIM_QK_PACKED)
    assert fp8.q_rope.shape == (T, H, V4_DIM_ROPE)
    assert fp8.k_packed.shape == (T, 1, V4_DIM_QK_PACKED)
    assert fp8.k_rope.shape == (T, 1, V4_DIM_ROPE)
    assert fp8.q_sa is None and fp8.kv is None

    bf16 = v4._qkn_placeholder(layer(False), q, T, zeros=True)
    assert bf16.q_sa.shape == (T, H, D) and bf16.kv.shape == (T, D)
    assert bf16.q_packed is None and bf16.q_rope is None

    # And the op's return list has to carry the active layout's four / two.
    assert len(fp8.custom_op_return()) == 4
    assert len(bf16.custom_op_return()) == 2


# ---------------------------------------------------------------------------
# `kv_indices_{swa,csa,hca}` carry no information in their own length
#
# `_attach_v4_paged_decode_meta` publishes them whole, not sliced to
# `indptr_np[T]`. That length is a cumsum of per-token KV spans, so it varies
# step to step at a FIXED num_tokens and no graph key pins it -- and a cudagraph
# bakes it. Neither consumer reads it: the paged kernel walks
# `kv_indices[indptr[t]:indptr[t+1]]`, `csa_translate_pack`'s grid comes from
# `topk_local.shape`. Both are exercised below against an exact and an oversized
# buffer and required to agree.
# ---------------------------------------------------------------------------

ENVELOPE_ROWS = 8
CSA_BLOCK_CAPACITY = 64
WINDOW_SIZE = 128
SLACK = 97  # deliberately not a round number, and not a multiple of index_topk


def _decode_batch(bs: int, tokens_per_seq: int, index_topk: int):
    """A ragged decode batch: per-token spans differ, and a CG pad tail follows.

    `positions` drives `skip = min(pos + 1, WINDOW_SIZE)` inline, so varying
    them across tokens is what makes `valid_k` -- and therefore the exact
    destination length -- data-dependent in the first place.
    """
    g = torch.Generator().manual_seed(bs * 1000 + tokens_per_seq)
    t_real = bs * tokens_per_seq
    t_pad = t_real + 3  # CG padding: batch_id -1, contributes nothing

    batch_id = torch.full((t_pad,), -1, dtype=torch.int32)
    batch_id[:t_real] = torch.repeat_interleave(
        torch.arange(bs, dtype=torch.int32), tokens_per_seq
    )
    positions = torch.zeros(t_pad, dtype=torch.int32)
    positions[:t_real] = torch.randint(
        WINDOW_SIZE, WINDOW_SIZE * 6, (t_real,), generator=g, dtype=torch.int32
    )

    # Slice length per token = skip + valid_k, with valid_k ragged across tokens.
    skip = torch.minimum(
        positions[:t_real].to(torch.int64) + 1, torch.tensor(WINDOW_SIZE)
    )
    valid_k = torch.randint(1, index_topk + 1, (t_real,), generator=g)
    spans = torch.zeros(t_pad, dtype=torch.int64)
    spans[:t_real] = skip + valid_k

    indptr = torch.zeros(t_pad + 1, dtype=torch.int32)
    indptr[1:] = torch.cumsum(spans, 0).to(torch.int32)

    topk_local = torch.randint(
        0, CSA_BLOCK_CAPACITY * 4, (t_pad, index_topk), generator=g, dtype=torch.int32
    )
    block_tables = torch.randint(
        1, 5000, (max(bs, 1), 16), generator=g, dtype=torch.int32
    )
    return topk_local, block_tables, positions, indptr, batch_id, int(indptr[t_pad])


def _run_writer(dest_len: int, batch) -> torch.Tensor:
    from atom.model_ops.v4_kernels.csa_translate_pack import (
        csa_translate_pack_reference,
    )

    topk_local, block_tables, positions, indptr, batch_id, _ = batch
    dest = torch.full((dest_len,), -7, dtype=torch.int32)
    csa_translate_pack_reference(
        topk_local,
        block_tables,
        positions,
        indptr,
        batch_id,
        None,
        dest,
        envelope_rows=ENVELOPE_ROWS,
        csa_block_capacity=CSA_BLOCK_CAPACITY,
        window_size=WINDOW_SIZE,
    )
    return dest


def test_writer_ignores_the_destination_length():
    batch = _decode_batch(bs=5, tokens_per_seq=6, index_topk=32)
    exact = batch[-1]

    tight = _run_writer(exact, batch)
    loose = _run_writer(exact + SLACK, batch)

    torch.testing.assert_close(loose[:exact], tight)
    assert torch.all(loose[exact:] == -7), (
        "an oversized destination must leave its tail untouched -- a writer that "
        "sized anything off `kv_indices.numel()` would have scribbled into it"
    )


def test_writer_is_length_invariant_across_shapes():
    """The same, over batch shapes whose exact lengths differ widely."""
    for bs, tokens_per_seq, index_topk in [
        (1, 1, 16),
        (3, 4, 32),
        (8, 6, 64),
        (17, 2, 128),
    ]:
        batch = _decode_batch(bs, tokens_per_seq, index_topk)
        exact = batch[-1]
        tight = _run_writer(exact, batch)
        loose = _run_writer(exact + SLACK, batch)
        torch.testing.assert_close(
            loose[:exact],
            tight,
            msg=f"bs={bs} tokens_per_seq={tokens_per_seq} topk={index_topk}",
        )


def test_reader_ignores_the_indices_length():
    """Attention output is identical over an exact vs an oversized `kv_indices`.

    The oversized tail is filled with in-range but WRONG slot ids, so a reader
    that walked past `indptr[T]` would change its answer rather than fault.
    """
    torch.manual_seed(0)
    t, heads, dim, pages = 6, 4, 32, 512

    spans = torch.tensor([3, 1, 7, 0, 4, 2])
    indptr = torch.zeros(t + 1, dtype=torch.int32)
    indptr[1:] = torch.cumsum(spans, 0).to(torch.int32)
    exact = int(indptr[t])

    q = torch.randn(t, heads, dim)
    unified_kv = torch.randn(pages, dim)
    attn_sink = torch.randn(heads)
    tight = torch.randint(0, pages, (exact,), dtype=torch.int32)
    loose = torch.cat([tight, torch.randint(0, pages, (SLACK,), dtype=torch.int32)])

    from atom.model_ops.v4_kernels.paged_decode import (
        sparse_attn_v4_paged_decode_reference,
    )

    out_tight = sparse_attn_v4_paged_decode_reference(
        q, unified_kv, tight, indptr, attn_sink, dim**-0.5
    )
    out_loose = sparse_attn_v4_paged_decode_reference(
        q, unified_kv, loose, indptr, attn_sink, dim**-0.5
    )
    torch.testing.assert_close(out_tight, out_loose)


def test_a_void_op_survives_only_because_split_ops_are_not_compiled():
    # `v4_attn_compress_launch` returns nothing. That is only safe because a split op's
    # submodule is the one piece the backend leaves uncompiled --
    # `submod_names_to_compile` excludes `is_splitting_graph` -- so it never
    # reaches AOT autograd, which is the layer that drops an effect-free call.
    #
    # Both halves of that are pinned here: the DCE layer, and the exclusion. Get
    # either wrong and the compressor silently stops running, with no error.
    import torch

    from atom.utils.custom_register import direct_register_custom_op

    calls = []

    def _op(x: torch.Tensor) -> None:
        calls.append(1)

    def _fake(x: torch.Tensor) -> None:
        return None

    direct_register_custom_op(
        op_name="_void_probe", op_func=_op, mutates_args=[], fake_impl=_fake
    )

    def f(x):
        torch.ops.aiter._void_probe(x)
        return x * 2

    if not torch.cuda.is_available():
        import pytest

        pytest.skip("the op registers a CUDA kernel")
    x = torch.randn(8, device="cuda")
    seen = {}
    for backend in ("eager", "aot_eager"):
        g = torch.compile(f, backend=backend, dynamic=False)
        g(x)
        calls.clear()
        g(x)
        seen[backend] = len(calls)
        torch._dynamo.reset()
    assert seen["eager"] == 1, "Dynamo alone keeps it; if not, the premise moved"
    assert seen["aot_eager"] == 0, (
        "AOT no longer drops an effect-free op -- then a void op would be safe "
        "anywhere and `v4_attn_compress_launch` need not stay a split op"
    )

    import inspect

    from atom.utils import backends

    src = inspect.getsource(backends)
    assert "if not item.is_splitting_graph" in src, (
        "the backend no longer excludes split-op submodules from compilation, "
        "so `v4_attn_compress_launch` would go through AOT and be DCE'd"
    )


def test_sparse_attention_sizes_on_the_q_not_positions():
    # The attention output feeds the mHC residual stream, which is sized by the
    # hidden state. The Q descends from the hidden state, `positions` does not
    # have to: under `--enable-dp-attention` a step where any rank is prefilling
    # takes the variable-length path and the two counts can differ. Sizing on
    # `positions` then surfaced as an aiter `residual_in shape mismatch` deep
    # inside a compiled piece -- expected 6, got 5 -- with nothing near the
    # cause. Both the body and the fake are pinned, since disagreeing is its own
    # class of failure.
    import types

    import pytest

    try:
        import atom.models.deepseek_v4 as v4
    except ImportError as e:
        if "aiter" not in str(e) and "forward_context" not in str(e):
            raise
        pytest.skip(f"deepseek_v4 not importable here: {e}")

    T_Q, T_POS, H, D = 5, 6, 2, 64  # deliberately different
    layer = types.SimpleNamespace(
        n_local_heads=H, head_dim=D, rope_head_dim=16, kv_fp8=False
    )
    qkn = v4.QKNormRopeOut(q_sa=torch.zeros(T_Q, H, D), kv=torch.zeros(T_Q, D))
    positions = torch.zeros(T_POS, dtype=torch.int32)

    cfg = types.SimpleNamespace(
        compilation_config=types.SimpleNamespace(static_forward_context={"L": layer})
    )
    fc = types.SimpleNamespace(context=types.SimpleNamespace(is_dummy_run=True))
    saved_cfg, saved_fc = v4.get_current_atom_config, v4.get_forward_context
    v4.get_current_atom_config, v4.get_forward_context = (lambda: cfg), (lambda: fc)
    try:
        body = v4.DeepseekV4Attention._sparse_attention(layer, qkn, positions)
        fake = v4._v4_sparse_attention_fake(
            qkn.q_sa, qkn.kv, None, None, None, None, positions, None, None, None, "L"
        )
    finally:
        v4.get_current_atom_config, v4.get_forward_context = saved_cfg, saved_fc

    assert body.shape == (T_Q, H * D), f"body followed positions: {body.shape}"
    assert fake.shape == (T_Q, H * D), f"fake followed positions: {fake.shape}"


# ---- the paged block's metadata build (Kimi-K3) ------------------------------


def test_first_attention_layer_num_follows_the_kv_binding():
    """The base reads ``layers[0].self_attn.kv.layer_num``, the
    ``KVCacheBinding`` the GQA drafts bind their pool on; the MLA draft binds
    on ``mla_attn`` and keeps its own lookup."""
    from atom.models.dspark_draft import DSparkDraftModel
    from atom.models.kimi_k3_dspark import KimiK3DSpark
    from atom.models.kimi_k3_dspark_gqa import KimiK3DSparkGQA
    from atom.models.minimax_m3.dspark import MiniMaxM3DSpark
    from atom.spec_decode.dspark_proposer import DSparkProposer

    attn = types.SimpleNamespace(layer_num=17)
    gqa_layer = types.SimpleNamespace(self_attn=types.SimpleNamespace(kv=attn))
    mla_layer = types.SimpleNamespace(self_attn=types.SimpleNamespace(mla_attn=attn))

    class _GqaDraft(DSparkDraftModel):
        def __init__(self):
            super().__init__()
            self.layers = [gqa_layer]

    draft = _GqaDraft()
    assert draft.first_attention_layer_num == 17
    cache = types.SimpleNamespace(k_cache=torch.zeros(2))
    proposer = DSparkProposer.__new__(DSparkProposer)
    proposer._fused_meta = False  # the generic block metadata path
    proposer.model = draft
    assert (
        proposer._bound_draft_k_cache(
            types.SimpleNamespace(kv_cache_data={"layer_17": cache})
        )
        is cache.k_cache
    )
    for draft_cls in (KimiK3DSparkGQA, MiniMaxM3DSpark):
        assert (
            draft_cls.first_attention_layer_num
            is DSparkDraftModel.first_attention_layer_num
        ), draft_cls.__name__
    mla = KimiK3DSpark.__new__(KimiK3DSpark)
    torch.nn.Module.__init__(mla)
    mla.layers = [mla_layer]
    assert mla.first_attention_layer_num == 17


# The non-MLA drafts' TP: one KV head per rank for MiniMax-M3.1's draft.
_DRAFT_TP = 4


def _non_mla_draft(monkeypatch, module, cls_name, *, dcp, max_model_len, block_size):
    """A non-MLA block draft at a toy width, built by its own constructor.

    Returns the draft and its config. The TP group is a stand-in, and
    `get_rope` returns a cache of `max_model_len` rows, which is all the
    constructors read off it.
    """
    mod = importlib.import_module(module)
    group = types.SimpleNamespace(rank_in_group=0, world_size=_DRAFT_TP)
    monkeypatch.setattr(linear, "get_tp_group", lambda: group)
    for owner in (layernorm, mod):
        monkeypatch.setattr(
            owner,
            "get_tensor_model_parallel_world_size",
            lambda: _DRAFT_TP,
            raising=False,
        )
    monkeypatch.setattr(
        mod,
        "get_rope",
        lambda *a, **k: types.SimpleNamespace(cos_cache=torch.zeros(max_model_len, 1)),
    )
    hf = types.SimpleNamespace(
        model_type="qwen3",
        hidden_size=64,
        intermediate_size=128,
        dspark_ffn_hidden_size=128,
        hidden_act="silu",
        num_attention_heads=8,
        num_key_value_heads=_DRAFT_TP,
        head_dim=16,
        num_hidden_layers=2,
        vocab_size=256,
        rms_norm_eps=1e-6,
        max_position_embeddings=max_model_len,
        rope_theta=10000.0,
        dspark_target_layer_ids=[1, 2],
        dspark_noise_token_id=255,
        dspark_markov_rank=8,
    )
    atom_config = types.SimpleNamespace(
        hf_config=hf,
        max_num_seqs=8,
        max_model_len=max_model_len,
        kv_cache_block_size=block_size,
        decode_context_parallel_size=dcp,
        kv_cache_dtype="bf16",
        kv_transfer_config={},
        speculative_config=types.SimpleNamespace(num_speculative_tokens=7),
        # M3.1's constructor reads `atom_config.dspark` unconditionally
        # (`MiniMaxM3DSpark.emits_confidence`); the K3 GQA draft ignores it.
        dspark=types.SimpleNamespace(confidence_schedule=False),
    )
    return getattr(mod, cls_name)(atom_config), hf


def test_the_built_gqa_draft_reads_through_one_read_built_for_its_pool(
    monkeypatch,
):
    """Every layer reads through one block read, built for the pool
    `draft_kv_builder` builds (`block_size * dcp` tokens an entry, the
    configured KV dtype) and the heads the layers project, and refuses to bind
    any other."""
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU: the draft's allocation cap pins its staging")
    draft, hf = _non_mla_draft(
        monkeypatch,
        "atom.models.kimi_k3_dspark_gqa",
        "KimiK3DSparkGQA",
        dcp=8,
        max_model_len=256,
        block_size=128,
    )
    attn = draft.layers[0].self_attn
    read = attn.block_attn
    assert all(layer.self_attn.block_attn is read for layer in draft.layers)
    assert (read.block_size, read.num_kv_heads, read.head_size) == (
        128 * 8,
        attn.num_kv_heads,
        hf.head_dim,
    )
    assert read.kv_dtype == torch.bfloat16 and not read.casts_q
    assert all(
        layer.self_attn.kv.check_cache == read.check_cache for layer in draft.layers
    )


def _paged_proposer(
    monkeypatch,
    *,
    max_model_len,
    block_size,
    bound_pool=True,
    model=None,
    draft_hf=None,
    dcp=1,
):
    """A DSparkProposer carrying only what `_build_paged_block_metadata` reads.

    The two calls in it that need a GPU are replaced: the Triton index
    generator by a recorder, and the aiter work planner by a no-op. Everything
    the tests below look at -- slots, context lengths, the borrowed column -- is
    decided before either runs.

    `model` is a built draft in place of the MLA stand-in, with `draft_hf` its
    config; its builder comes from `draft_kv_builder`, as in the proposer's
    `__init__`. `dcp` is the target's DCP size; this proposer is rank 0.
    """
    import atom.model_ops.attentions.aiter_mla as mod_mla
    import atom.spec_decode.dspark_proposer as mod
    from atom.spec_decode.dspark_proposer import DSparkProposer

    p = DSparkProposer.__new__(DSparkProposer)

    p._fused_meta = False  # the generic block metadata path
    p.device = torch.device("cpu")
    p.mtp_k = 7
    p.dcp_world_size = dcp
    p.dcp_rank = 0
    p.config = types.SimpleNamespace(
        max_num_seqs=8,
        max_model_len=max_model_len,
        kv_cache_dtype="auto",
    )
    p.dtype = torch.bfloat16
    p.model = model
    if model is None:
        p.model = types.SimpleNamespace(
            window_size=None,
            block_attention_is_mla=True,
            kv_pool_spec=None,
            block_query_rows=lambda num_draft: num_draft,
        )
    n_cols = max_model_len // block_size
    tables = CpuGpuBuffer(
        p.config.max_num_seqs,
        n_cols,
        dtype=torch.int32,
        device=p.device,
        pin_memory=False,
    )
    block_tables = tables.gpu
    p.runner = types.SimpleNamespace(
        block_size=block_size,
        world_size=_DRAFT_TP,
        config=types.SimpleNamespace(
            kv_cache_dtype="bf16",
            decode_context_parallel_size=dcp,
            kv_cache_block_size=block_size,
            # `draft_kv_builder` sizes the pool at the dtype `Config` settles.
            speculative_config=types.SimpleNamespace(draft_kv_dtype="bf16"),
        ),
        drafter=p,
        forward_vars={
            "block_tables": tables,
            "batch_info": types.SimpleNamespace(gpu=torch.zeros(3, dtype=torch.int32)),
        },
    )
    p._init_draft_block_buffers()
    if model is not None:
        p.runner.draft_kv_builder = draft_kv_builder(p.runner, draft_hf, model)

    # The pool predicate reads a bound k_cache off the draft's first layer.
    k_cache = torch.zeros(4) if bound_pool else torch.zeros(0)
    monkeypatch.setattr(
        DSparkProposer,
        "_bound_draft_k_cache",
        lambda self, fc: k_cache if k_cache.numel() else None,
        raising=False,
    )
    monkeypatch.setattr(
        DSparkProposer,
        "_init_block_persistent_buffers",
        lambda self, dq, dkv: {
            k: torch.zeros(64, dtype=torch.int32)
            for k in (
                "work_meta_data",
                "work_info_set",
                "work_indptr",
                "reduce_indptr",
                "reduce_final_map",
                "reduce_partial_map",
            )
        },
        raising=False,
    )
    p._blk_padded_heads = 16
    p._blk_split_kwargs = {}
    p._blk_dtype_q = torch.bfloat16

    calls = []
    monkeypatch.setattr(
        mod,
        "kv_indices_generate_triton",
        lambda tables, out, indptr, ratio, max_k: calls.append(
            {"col0": tables[:, 0].clone(), "indptr": indptr.clone()}
        ),
    )
    monkeypatch.setattr(mod_mla, "get_mla_metadata_v1", lambda *a, **k: None)
    return p, block_tables, calls


def _paged_fc(*, is_dummy_run=False, max_seqlen_k=64):
    return types.SimpleNamespace(
        context=types.SimpleNamespace(is_dummy_run=is_dummy_run),
        attn_metadata=types.SimpleNamespace(max_seqlen_k=max_seqlen_k),
    )


def test_a_block_position_past_the_block_table_is_dropped_not_clamped():
    """The clamp keeps the gather in bounds; it must not decide the WRITE.

    An anchor in its final page drafts T positions past the table's last
    column. Clamping names that last column -- an id this request may never
    have been given -- and the slot keeps the original position's in-page
    offset, so the block would scatter its KV into whatever request owns that
    page. These rows want the pad tail's `-1`.
    """
    from atom.spec_decode.dspark_proposer import DSparkProposer

    block_tables = torch.zeros(1, 4, dtype=torch.int32)
    # Columns 0..3 exist; positions 254..258 straddle the end at block_size=64.
    positions = torch.tensor([[254, 255, 256, 257, 258]])
    page_idx, in_table = DSparkProposer._block_page_idx(positions, 64, block_tables)

    assert page_idx.max().item() <= 3, "the gather index must stay in bounds"
    assert in_table.tolist() == [[True, True, False, False, False]]


def test_the_pad_row_and_an_unaddressable_row_are_dropped_the_same_way(monkeypatch):
    """Both kinds of "aimed at nowhere" have to reach the cache-store as -1."""
    p, block_tables, _ = _paged_proposer(monkeypatch, max_model_len=256, block_size=64)
    block_tables.fill_(9)  # every column holds a plausible page id
    T = p.draft_tokens_per_seq
    # Row 0's anchor sits in the final page, so anchor+1.. leave the table.
    anchor_positions = torch.tensor([255, 10], dtype=torch.int64)

    p._build_paged_block_metadata(
        _paged_fc(),
        types.SimpleNamespace(max_seqlen_k=256),
        anchor_positions,
        scheduled_bs=2,
        max_seqlen_k=256 + T,
    )

    slots = p._blk_slots[: 2 * T].view(2, T)
    assert (slots[0] == -1).all(), f"row 0 escaped the table: {slots[0].tolist()}"
    assert (slots[1] >= 0).all(), f"row 1 is addressable: {slots[1].tolist()}"


def test_the_kv_length_never_promises_indices_the_table_cannot_address(monkeypatch):
    """`kv_indptr` is a cumsum of `ctx_lens`, and the generator skips entries
    past `n_cols`. A length past the table's coverage would promise indices
    nobody wrote, and the decode would read the previous step's leftovers.
    """
    p, _, _ = _paged_proposer(monkeypatch, max_model_len=256, block_size=64)
    T = p.draft_tokens_per_seq

    p._build_paged_block_metadata(
        _paged_fc(),
        types.SimpleNamespace(max_seqlen_k=256),
        torch.tensor([255], dtype=torch.int64),
        scheduled_bs=1,
        max_seqlen_k=256 + T,
    )

    # Unclamped this would be 255 + 1 + T = 263, past the table's 4*64 = 256.
    assert p._blk_ctx_lens[0].item() == 256
    assert p._blk_kv_indptr[1].item() == 256


def test_the_borrowed_page_is_given_back_even_when_the_generator_raises(monkeypatch):
    """The borrowed column is the TARGET's live state.

    A raise between the borrow and the give-back would leave those rows
    pointing at page 0 for good, and the request that lands on one next step
    would read page 0 as its own first page -- cross-request KV, no error.
    """
    import atom.spec_decode.dspark_proposer as mod

    p, block_tables, _ = _paged_proposer(monkeypatch, max_model_len=256, block_size=64)
    block_tables.fill_(9)
    monkeypatch.setattr(
        mod,
        "kv_indices_generate_triton",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("grid failed to JIT")),
    )

    with pytest.raises(RuntimeError, match="grid failed to JIT"):
        p._build_paged_block_metadata(
            _paged_fc(),
            types.SimpleNamespace(max_seqlen_k=64),
            torch.tensor([10, 10, 10, 10], dtype=torch.int64),
            scheduled_bs=2,
            max_seqlen_k=64 + p.draft_tokens_per_seq,
        )

    assert block_tables[2:4, 0].tolist() == [9, 9], "the pad tail kept page 0"


def test_the_metadata_build_is_gated_on_the_pool_not_on_the_dummy_flag(monkeypatch):
    """`is_dummy_run` covers two passes and only one of them lacks a pool.

    `warmup_model()` runs before `allocate_kv_cache()`; a dynamic-chunking
    profile runs after it, its pool fully bound. Returning early on
    the flag leaves a replay writing through the last real step's slots.
    """
    T = 7
    for bound, expect_written in ((False, False), (True, True)):
        p, _, _ = _paged_proposer(
            monkeypatch, max_model_len=256, block_size=64, bound_pool=bound
        )
        p._blk_slots.fill_(1234)  # a previous step's mapping
        p._build_paged_block_metadata(
            _paged_fc(is_dummy_run=True),
            types.SimpleNamespace(max_seqlen_k=64),
            torch.tensor([10], dtype=torch.int64),
            scheduled_bs=1,
            max_seqlen_k=64 + T,
        )
        stale = bool((p._blk_slots[:T] == 1234).all())
        assert stale is not expect_written, f"pool bound={bound}: slots stale={stale}"


def test_rows_past_scheduled_bs_are_described_as_pad(monkeypatch):
    """Every row past `scheduled_bs` is described as pad, all of them for a
    step that schedules none (an idle DP rank's, which still runs for its
    peers' collectives), and the width does not shrink: `scheduled_bs` slices
    the caller's ids.
    """
    p, _, _ = _paged_proposer(monkeypatch, max_model_len=256, block_size=64)
    T = p.draft_tokens_per_seq
    seen = {}
    monkeypatch.setattr(
        type(p),
        "_build_paged_block_metadata",
        lambda self, fc, md, pos, *, scheduled_bs, max_seqlen_k, stage=None: seen.update(
            described_bs=scheduled_bs, rows=pos.shape[0]
        ),
        raising=False,
    )
    monkeypatch.setattr(
        type(p), "_publish_draft_shape", lambda self, *a, **k: None, raising=False
    )
    monkeypatch.setattr(type(p), "verify_scheduler", None, raising=False)
    block = types.SimpleNamespace(
        label=lambda s, r: f"bs={s}/{r}",
        run=lambda bs, **staged: (torch.zeros(bs, T, dtype=torch.int32), None),
    )

    for scheduled_bs in (1, 0):
        fc = _paged_fc()
        fc.context.running_bs = 4
        out = p._propose_with_draft(
            block,
            fc,
            fc.attn_metadata,
            {"anchor_positions": torch.zeros(4, dtype=torch.int64)},
            scheduled_bs,
        )
        assert seen["described_bs"] == scheduled_bs
        assert seen["rows"] == 4, "the width is the agreed batch either way"
        assert out.shape == (scheduled_bs, T), "the ids are sliced to real rows"


def _persistent_probe(monkeypatch, *, page_size, dcp_world_size, dcp_persistent):
    """Call the real `_init_block_persistent_buffers` with a stubbed draft impl.

    The buffer sizing itself is aiter's, and irrelevant here -- what is under
    test is the premise checked just before it.
    """
    import sys

    import atom.model_ops.attentions.aiter_mla as mod_mla
    from atom.spec_decode.dspark_proposer import DSparkProposer
    from atom.utils import envs

    # `aiter.dist` is aliased to `torch.distributed`, so `import
    # aiter.dist.parallel_state` does not resolve even though the module is
    # registered -- which is why the code under test uses a `from` import.
    mod_ps = sys.modules["aiter.dist.parallel_state"]

    p = DSparkProposer.__new__(DSparkProposer)

    p._fused_meta = False  # the generic block metadata path
    p.device = torch.device("cpu")
    p.mtp_k = 7
    p.dcp_world_size = dcp_world_size
    p.config = types.SimpleNamespace(max_num_seqs=8)
    p._blk_ps_bufs = None
    impl = types.SimpleNamespace(
        _dpa_persistent_supported=True,
        dcp_world_size=dcp_world_size,
        dcp_persistent_supported=dcp_persistent,
        padded_num_heads=16,
        dcp_kernel_num_heads=16,
    )
    p.model = types.SimpleNamespace(
        layers=[
            types.SimpleNamespace(
                self_attn=types.SimpleNamespace(
                    mla_attn=types.SimpleNamespace(impl=impl)
                )
            )
        ],
        block_query_rows=lambda num_draft: num_draft,
    )
    monkeypatch.setattr(envs, "ATOM_MLA_PAGE_SIZE", page_size, raising=False)
    monkeypatch.setattr(
        mod_ps, "get_dp_group", lambda: types.SimpleNamespace(world_size=1)
    )
    monkeypatch.setattr(
        mod_mla,
        "get_mla_metadata_info_v1",
        lambda *a, **k: tuple(((8, torch.int32),) * 6),
    )
    return p._init_block_persistent_buffers(torch.bfloat16, torch.bfloat16)


def test_the_capture_refuses_a_config_the_split_kv_fallback_would_serve(monkeypatch):
    """The warmup records at a `1 + T` context, which only the persistent
    kernel makes safe: it takes the length from descriptors re-planned every
    step, while the split-KV fallback decides its split count host-side, where
    a capture freezes it. The premise was documented but never checked.
    """
    for page_size, dcp, dcp_ps in (
        (64, 1, True),  # seg MLA
        (1, 2, False),  # DCP on anything but gfx950
    ):
        with pytest.raises(AssertionError, match="split-KV fallback"):
            _persistent_probe(
                monkeypatch,
                page_size=page_size,
                dcp_world_size=dcp,
                dcp_persistent=dcp_ps,
            )


def test_the_premise_check_passes_the_configuration_k3_actually_ships(monkeypatch):
    """`recipes/Kimi-K3.md`: gfx950, `-tp 8`, no DCP, default page size."""
    bufs = _persistent_probe(
        monkeypatch, page_size=1, dcp_world_size=1, dcp_persistent=True
    )
    assert set(bufs) == {
        "work_meta_data",
        "work_indptr",
        "work_info_set",
        "reduce_indptr",
        "reduce_final_map",
        "reduce_partial_map",
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ROCm GPU required")
@pytest.mark.parametrize("scheduled_bs", [4, 0])
def test_staged_anchors_clamp_the_id_and_zero_the_pad(scheduled_bs):
    """A row past `scheduled_bs` is token 0 at position 0, a step with no
    scheduled row included."""
    from atom.spec_decode.dspark_proposer import _stage_anchors_kernel

    running_bs, vocab_max = 6, 99
    next_ids = torch.tensor([5, -1, 140, 7], dtype=torch.int32, device="cuda")
    positions = torch.arange(20, dtype=torch.int64, device="cuda") * 3
    rows = torch.tensor([2, 5, 9, 13], dtype=torch.int32, device="cuda")
    ids = torch.full((running_bs,), -7, dtype=torch.int32, device="cuda")
    anchor_positions = torch.full((running_bs,), -7, dtype=torch.int64, device="cuda")
    _stage_anchors_kernel[(running_bs,)](
        ids,
        anchor_positions,
        next_ids[:scheduled_bs],
        positions,
        rows[:scheduled_bs],
        scheduled_bs,
        vocab_max,
    )
    pad = [0] * (running_bs - scheduled_bs)
    assert ids.tolist() == [5, 0, 99, 7][:scheduled_bs] + pad
    assert anchor_positions.tolist() == [6, 15, 27, 39][:scheduled_bs] + pad


def test_page16_table_expands_every_page_into_its_eight_sub_pages():
    """MiniMax-M3.1 DSpark block rows read a page-16 table built from the
    page-128 block table: page p -> 8p .. 8p+7, in column order."""
    import torch

    from atom.models.minimax_m3.dspark import _page16_table

    bt = torch.tensor([[0, 1, 0], [5, 7, 2]], dtype=torch.int32)
    out = torch.full((2, 24), -1, dtype=torch.int32)
    _page16_table(bt, out, torch.arange(8, dtype=torch.int32))
    expect = (bt.repeat_interleave(8, dim=1) * 8) + torch.arange(8).repeat(3)
    assert torch.equal(out, expect.to(torch.int32))


@pytest.mark.parametrize("window", [0, 35])
def test_window_rows_start_each_row_at_its_own_window(window):
    """Each MiniMax-M3.1 DSpark block row starts at the page-16 holding the
    first key of ITS window (position - window + 1), not one start shared by
    the block, and not moved by the allocation cap on the request's length.
    Pad rows repeat the last real anchor and read from their first page."""
    import torch

    from atom.models.minimax_m3.dspark import _window_rows

    P, T, rb = 32, 3, 2
    bt16_flat = torch.arange((rb + 1) * P, dtype=torch.int32)
    # Request 0 is capped at 98 of its 100 keys; request 1 is padding.
    ctx_eff = torch.tensor([98, 8], dtype=torch.int32)
    positions = torch.tensor([97, 98, 99, 99, 99, 99])
    row_req = torch.arange(rb).repeat_interleave(T)
    tables = torch.empty(rb * T, P, dtype=torch.int32)
    lens = torch.empty(rb * T, dtype=torch.int32)
    _window_rows(
        bt16_flat,
        ctx_eff,
        positions,
        row_req,
        window,
        T,
        torch.empty(rb * T, dtype=torch.int64),
        tables,
        lens,
    )
    # Window starts 63, 64, 65 -> page-16s 3, 4, 4.
    start16 = [3, 4, 4] if window else [0, 0, 0]
    expect_lens = [98 - 16 * s for s in start16] + [8, 8, 8]
    assert lens.tolist() == expect_lens
    for row, s in enumerate(start16 + [0, 0, 0]):
        first = row_req[row].item() * P + s
        assert tables[row].tolist() == list(range(first, first + P))


def test_standalone_draft_is_built_with_its_own_kv_dtype_target_untouched(monkeypatch):
    """The draft model reads its KV dtype off the config it is built with: the shallow
    copy carries the draft's (bf16 under a target fp4); the target's keeps its own."""
    from atom.config import CompilationConfig
    from atom.spec_decode import draft_kv
    from atom.spec_decode.dspark_proposer import DSparkProposer

    seen = {}
    monkeypatch.setattr(draft_kv, "draft_kv_builder", lambda runner, hf, model: None)
    p = DSparkProposer.__new__(DSparkProposer)
    p._fused_meta = False  # the generic block metadata path
    p.speculative_config = types.SimpleNamespace(
        draft_model_hf_config=types.SimpleNamespace(),
        draft_kv_dtype="bf16",  # as `Config` resolved it, under an fp4 target
        use_dspark_with_draft=lambda: True,
    )
    p.runner = types.SimpleNamespace()
    p.config = types.SimpleNamespace(
        kv_cache_dtype="fp4",
        hf_config=types.SimpleNamespace(num_hidden_layers=3),
        compilation_config=CompilationConfig(),
    )

    def model_class(cfg, layer_offset):
        seen["dtype"] = cfg.kv_cache_dtype
        return object()

    p._build_draft_model(model_class)

    assert seen == {"dtype": "bf16"} and p.config.kv_cache_dtype == "fp4"


def test_dtype_q_follows_the_drafts_dtype_not_the_targets():
    from atom.spec_decode.dspark_proposer import DSparkProposer

    p = DSparkProposer.__new__(DSparkProposer)

    p._fused_meta = False  # the generic block metadata path
    p.config = types.SimpleNamespace(kv_cache_dtype="fp4")
    p.dtype = torch.bfloat16
    p.speculative_config = types.SimpleNamespace(draft_kv_dtype="bf16")
    p._bound_draft_k_cache = lambda fc: None

    assert p._resolve_dtype_q(None) == (torch.bfloat16, False)


# ---- shared across the DSpark drafts: aux capture, slots, block plan ------
#
# `DSparkProposer` contracts every draft goes through, checked against the
# real draft classes (Kimi-K3 MLA, Kimi-K3 GQA, MiniMax-M3.1, V4.1).


def _dspark_proposer_config(**kwargs):
    """The config `DSparkProposer.aux_capture_spec` reads: a DSpark draft
    tapping target layers 7 and 11 of a 16-wide target."""
    return types.SimpleNamespace(
        hf_config=types.SimpleNamespace(hidden_size=16),
        speculative_config=types.SimpleNamespace(
            use_dspark=lambda: True,
            draft_model_hf_config=types.SimpleNamespace(
                dspark_target_layer_ids=[7, 11]
            ),
        ),
        **kwargs,
    )


def test_k3_dspark_mla_draft_resolves_to_the_generic_extractor():
    """(b) REGRESSION GUARD. The Inferact MLA draft must NOT get the aggregate.

    `Inferact/Kimi-K3-DSpark` was trained through vLLM/HF against the plain
    residual stream. Measured, the aggregate costs it ~2.6 pp acceptance -- and
    it is the draft `.github/benchmark/models_accuracy.json` tracks. It keeps
    the prefix by not implementing the hook at all.
    """
    dspark = importlib.import_module("atom.models.kimi_k3_dspark")
    proposer_mod = importlib.import_module("atom.spec_decode.dspark_proposer")
    DSparkProposer = proposer_mod.DSparkProposer

    assert not hasattr(dspark.KimiK3DSpark, "target_aux_capture_spec")

    # ...and that absence must actually route it to the generic extractor.
    proposer = DSparkProposer.__new__(DSparkProposer)
    proposer._fused_meta = False  # the generic block metadata path
    proposer.model = dspark.KimiK3DSpark.__new__(dspark.KimiK3DSpark)
    proposer.config = _dspark_proposer_config()
    spec = proposer._aux_capture_spec()
    assert spec.extract is DSparkProposer._extract_layer_hidden
    assert spec.capture == "output"
    assert spec.layer_ids == (7, 11)


def test_dsv41_dspark_still_owns_its_input_tap():
    """(c) The signature widening must not disturb the other implementor.

    V4.1 reads its feature off the tapped block's own input and needs nothing
    from the target's layer stack; it takes the argument and ignores it. Pinned
    because the call site passes it POSITIONALLY to every implementor -- there
    is no `inspect.signature` sniffing that could quietly skip it.
    """
    v41 = importlib.import_module("atom.models.deepseek_v41.dspark")
    model = v41.DeepseekV41DSpark.__new__(v41.DeepseekV41DSpark)
    model.config = types.SimpleNamespace(engram_layer_ids=[1, 2, 3])

    # V4.1 ignores the target's layers; any stack will do.
    layers = [types.SimpleNamespace(layer_idx=i) for i in range(16)]
    spec = model.target_aux_capture_spec((37, 38, 39), 7168, layers)
    assert spec.layer_ids == (37, 38, 39)
    assert spec.hidden_size == 7168
    assert spec.capture == "input"
    assert spec.extract is v41.DeepseekV41DSpark._target_layer_input
    # The tap writes the capture rows itself; dropping the flag would quietly
    # bring the hook's copy back.
    assert spec.writes_into

    # The Engram guard still fires, i.e. the extra argument did not shift the
    # ones it reads.
    with pytest.raises(ValueError, match="Engram"):
        model.target_aux_capture_spec((1, 37), 7168, layers)


def test_dspark_proposer_hands_the_target_layers_to_the_draft():
    """The call site passes the target's layer stack through, positionally.

    This is the plumbing the K3 aggregate needs: without it the draft cannot
    reach layer `lid + 1`'s scoring weights, and the feature silently degrades
    to the prefix.
    """
    proposer_mod = importlib.import_module("atom.spec_decode.dspark_proposer")
    from atom.spec_decode.drafter import AuxCaptureSpec

    seen = {}

    def own(layer_ids, hidden_size, target_layers):
        seen.update(
            layer_ids=layer_ids, hidden_size=hidden_size, target_layers=target_layers
        )
        return AuxCaptureSpec(layer_ids, hidden_size, lambda output, block: None)

    proposer = proposer_mod.DSparkProposer.__new__(proposer_mod.DSparkProposer)

    proposer._fused_meta = False  # the generic block metadata path
    proposer.model = types.SimpleNamespace(target_aux_capture_spec=own)
    proposer.config = _dspark_proposer_config()
    target = types.SimpleNamespace(
        layers=[types.SimpleNamespace(layer_idx=i) for i in range(16)]
    )
    proposer.runner = types.SimpleNamespace(model=target)

    proposer._aux_capture_spec()
    assert seen["layer_ids"] == (7, 11)
    assert seen["hidden_size"] == 16
    assert seen["target_layers"] is target.layers


def test_dspark_proposer_refuses_a_drafts_own_spec_under_pp_before_reading_layers():
    """Under PP a drafterless stage can only rebuild the default spec, so a
    draft with its own contract is refused -- before the target's layers are
    resolved, which a non-last stage may not even have."""
    proposer_mod = importlib.import_module("atom.spec_decode.dspark_proposer")
    calls = []

    proposer = proposer_mod.DSparkProposer.__new__(proposer_mod.DSparkProposer)

    proposer._fused_meta = False  # the generic block metadata path
    proposer.model = types.SimpleNamespace(
        target_aux_capture_spec=lambda *args: calls.append(args)
    )
    proposer.config = _dspark_proposer_config(pipeline_parallel_size=2)

    with pytest.raises(NotImplementedError, match="pipeline parallelism"):
        proposer._aux_capture_spec()
    assert calls == []


@pytest.mark.parametrize(
    "module,cls_name,sharded",
    [
        ("atom.models.kimi_k3_dspark", "KimiK3DSpark", True),
        ("atom.models.kimi_k3_dspark_gqa", "KimiK3DSparkGQA", False),
        ("atom.models.minimax_m3.dspark", "MiniMaxM3DSpark", True),
    ],
)
def test_dcp_sharding_is_read_from_the_pool_spec(module, cls_name, sharded):
    """Whether the draft addresses in per-rank terms comes from the same
    declaration that shapes its pool."""
    proposer = importlib.import_module("atom.spec_decode.dspark_proposer")
    draft_cls = getattr(importlib.import_module(module), cls_name)
    stub = types.SimpleNamespace(dcp_world_size=8, model=draft_cls)
    assert proposer.DSparkProposer._draft_is_dcp_sharded.fget(stub) is sharded
    stub.dcp_world_size = 1
    assert proposer.DSparkProposer._draft_is_dcp_sharded.fget(stub) is False


def _compute_draft_kv(
    kv_pool_spec,
    n_tok,
    n_rows=None,
    target_slots=True,
    publish_ctx_slots=True,
    dcp=8,
):
    """Drive the real `compute_draft_kv`; return what reached the model."""
    import torch

    proposer = importlib.import_module("atom.spec_decode.dspark_proposer")
    from atom.utils import CpuGpuBuffer
    from atom.utils.forward_context import RoundService

    slots = CpuGpuBuffer(16, dtype=torch.int64, device="cpu", pin_memory=False)
    slots.gpu.copy_(torch.arange(16) + 100)
    seen = {}
    stub = types.SimpleNamespace(
        config=types.SimpleNamespace(
            kv_cache_block_size=128, decode_context_parallel_size=dcp
        ),
        # Two taps, so the trim is checked on each; they reach the model unjoined.
        aux_for=lambda h: [h, h + 1],
        runner=types.SimpleNamespace(
            forward_vars={"draft_ctx_slots": slots} if publish_ctx_slots else {}
        ),
        model=types.SimpleNamespace(
            kv_pool_spec=kv_pool_spec,
            write_context_kv=lambda aux, pos, slot_mapping: seen.update(
                aux=aux, pos=pos.shape[0], slots=slot_mapping
            ),
        ),
    )
    fwd = types.SimpleNamespace(
        context=types.SimpleNamespace(scheduled_bs=1),
        attn_metadata=types.SimpleNamespace(
            slot_mapping=torch.arange(16) + 500 if target_slots else None,
            served_by_round=RoundService.NONE,
        ),
    )
    orig = proposer.get_forward_context
    proposer.get_forward_context = lambda: fwd
    try:
        proposer.DSparkProposer.compute_draft_kv(
            stub, torch.arange(n_tok), torch.zeros(n_rows or n_tok, 4), None
        )
    finally:
        proposer.get_forward_context = orig
    return seen


def test_the_proposer_hands_a_pooled_draft_its_own_slots():
    """Under DCP a draft with a declared pool gets the builder's slots, one
    per row."""
    from atom.spec_decode.draft_kv import DraftKvPoolSpec

    seen = _compute_draft_kv(DraftKvPoolSpec(), 5)
    assert [tuple(tap.shape) for tap in seen["aux"]] == [(5, 4), (5, 4)]
    assert seen["slots"].tolist() == [100, 101, 102, 103, 104]


def test_a_pooled_draft_at_dcp1_writes_through_the_target_slots():
    """At DCP 1 the target's slots address the draft's pool, so it is handed
    those, and the builder publishes none of its own."""
    from atom.spec_decode.draft_kv import DraftKvPoolSpec

    seen = _compute_draft_kv(DraftKvPoolSpec(), 5, dcp=1, publish_ctx_slots=False)
    assert seen["slots"].tolist() == [500, 501, 502, 503, 504]


def test_a_pooled_draft_on_a_builder_without_ctx_slots_is_named():
    """A draft that declares a pool needs the target's builder to publish
    `draft_ctx_slots`; a builder that does not is named, not a KeyError."""
    from atom.spec_decode.draft_kv import DraftKvPoolSpec

    with pytest.raises(RuntimeError, match="draft_ctx_slots"):
        _compute_draft_kv(DraftKvPoolSpec(), 5, publish_ctx_slots=False)


def test_the_proposer_hands_other_drafts_the_target_slots():
    """Every other draft writes at the target forward's slots, one per row;
    a target whose metadata has none (V4.1) hands its positional draft None."""
    assert _compute_draft_kv(None, 5)["slots"].tolist() == [500, 501, 502, 503, 504]
    assert _compute_draft_kv(None, 5, target_slots=False)["slots"] is None


@pytest.mark.parametrize("pooled", [True, False])
def test_the_proposer_drops_padded_target_rows(pooled):
    """Under TR_HYBRID the target runs `running_tokens` hidden rows but only
    the scheduled rows have positions; only those rows reach any draft."""
    import torch

    from atom.spec_decode.draft_kv import DraftKvPoolSpec

    spec = DraftKvPoolSpec() if pooled else None
    seen = _compute_draft_kv(spec, 9, n_rows=12)
    assert seen["pos"] == 9 and seen["slots"].numel() == 9
    zeros = torch.zeros(9, 4)
    first, second = seen["aux"]
    assert torch.equal(first, zeros) and torch.equal(second, zeros + 1)


# The two non-MLA block drafts: the K3 GQA draft under DCP 8, whose entry is
# `block_size * 8` and whose pool is outside the DCP group, and MiniMax-M3.1,
# which refuses DCP. `caps_in_place`: the GQA draft caps `ctx_lens` itself,
# M3.1 caps its per-row lengths and leaves `ctx_lens` as the proposer built it.
_NON_MLA_DRAFTS = [
    pytest.param(
        "atom.models.kimi_k3_dspark_gqa", "KimiK3DSparkGQA", 8, True, id="k3_gqa"
    ),
    pytest.param(
        "atom.models.minimax_m3.dspark", "MiniMaxM3DSpark", 1, False, id="minimax_m31"
    ),
]


@pytest.mark.parametrize("module,cls_name,dcp,caps_in_place", _NON_MLA_DRAFTS)
def test_non_mla_block_drafts_skip_the_csr_and_the_mla_plan(
    monkeypatch, module, cls_name, dcp, caps_in_place
):
    """The real `_build_paged_block_metadata` and `prepare_paged_block` of a
    built non-MLA block draft.

    The slots are at the draft's entry width, in global terms, and the pad row
    reads one block. The draft drops the writes past each request's allocation
    and caps the read to it. The path returns before the CSR generator and the
    MLA plan, which a non-MLA read never consumes, so the CSR fields stay None.
    """
    proposer = importlib.import_module("atom.spec_decode.dspark_proposer")
    mod_mla = importlib.import_module("atom.model_ops.attentions.aiter_mla")
    block_size = 128
    draft, hf = _non_mla_draft(
        monkeypatch,
        module,
        cls_name,
        dcp=dcp,
        max_model_len=2 * block_size,
        block_size=block_size,
    )
    p, _, _ = _paged_proposer(
        monkeypatch,
        max_model_len=2 * block_size,
        block_size=block_size,
        model=draft,
        draft_hf=hf,
        dcp=dcp,
    )

    def _no_csr(*a, **k):
        raise AssertionError("a non-MLA block draft built the CSR or the MLA plan")

    monkeypatch.setattr(proposer, "kv_indices_generate_triton", _no_csr)
    monkeypatch.setattr(mod_mla, "get_mla_metadata_v1", _no_csr)

    e = block_size * dcp
    T = p.draft_tokens_per_seq
    # Row 0 holds one entry and its block crosses into a second; row 1 stays
    # inside its two; row 2's block runs past the table; row 3 is a pad row.
    tables = p.runner.forward_vars["block_tables"]
    block_table_state(tables).prepare([[5], [8, 9], [3, 4]], pad_to=4)
    tables.copy_to_gpu()
    md = AttentionMetaData()
    p._build_paged_block_metadata(
        _paged_fc(),
        md,
        torch.tensor([e - 2, e + 3, 2 * e - 2, 0]),
        scheduled_bs=3,
        max_seqlen_k=4 * e,
    )

    assert md.slot_mapping.view(4, T).tolist() == [
        [6 * e - 1] + [-1] * (T - 1),
        [9 * e + 4 + i for i in range(T)],
        [5 * e - 1] + [-1] * (T - 1),
        [-1] * T,
    ]
    # Each row's KV is its anchor + 1 + T, and a pad row's one block.
    lens = [e - 1 + T, e + 4 + T, 2 * e - 1 + T, 1 + T]
    capped = [e, e + 4 + T, 2 * e, 1 + T]
    if caps_in_place:
        assert md.context_lens.tolist() == capped
    else:
        assert md.context_lens.tolist() == lens
        assert md.dspark_ctx_rows.tolist() == [n for n in capped for _ in range(T)]
    assert md.causal is False
    assert md.kv_indices is None and md.kv_indptr is None


def test_lossless_sampling_arms_on_the_built_gqa_draft(monkeypatch):
    """`DSparkLossless.arm` accepts the built `KimiK3DSparkGQA` under DCP 8:
    the flavor declares a sampled block, its block is as wide as the verify,
    and the fused sampled op runs its Markov tables."""
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU: the fused op's weight check wants CUDA tables")
    proposer = importlib.import_module("atom.spec_decode.dspark_proposer")
    dspark_lossless = importlib.import_module("atom.spec_decode.dspark_lossless")
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1")
    monkeypatch.delenv("ATOM_ENABLE_RELAXED_MTP", raising=False)
    # A unit test has no PCP group; PCP 1 is the deployment under test.
    monkeypatch.setattr(dspark_lossless, "get_pcp_world_size", lambda: 1)
    draft, _ = _non_mla_draft(
        monkeypatch,
        "atom.models.kimi_k3_dspark_gqa",
        "KimiK3DSparkGQA",
        dcp=8,
        max_model_len=256,
        block_size=128,
    )
    # The served Markov tables: bf16, on the GPU.
    draft.markov_head.to("cuda", torch.bfloat16)
    p = proposer.DSparkProposer.__new__(proposer.DSparkProposer)
    p._fused_meta = False  # the generic block metadata path
    p.config = types.SimpleNamespace(
        max_num_seqs=8,
        pipeline_parallel_size=1,
        tensor_parallel_size=1,
        kv_transfer_config={},
        enable_rapidserve=False,
        disagg_is_decode=False,
        enable_mixed_prefill_decode=False,
    )
    p.speculative_config = types.SimpleNamespace(synthetic_acceptance_rates=None)
    p.device = torch.device("cuda")
    p.runner = types.SimpleNamespace(rank=0)
    p.metadata_buffers = {}
    p.mtp_k = 7
    p.model = draft

    assert draft.supports_lossless_draft
    assert p.draft_tokens_per_seq == p.mtp_k
    assert dspark_lossless.lossless_unsupported_reason(p) is None
    assert dspark_lossless.DSparkLossless.arm(p) is not None


@pytest.mark.parametrize(
    "module,cls_name,is_mla",
    [
        ("atom.models.kimi_k3_dspark", "KimiK3DSpark", True),
        ("atom.models.kimi_k3_dspark_gqa", "KimiK3DSparkGQA", False),
        ("atom.models.minimax_m3.dspark", "MiniMaxM3DSpark", False),
    ],
)
def test_csr_buffers_are_allocated_only_for_mla_block_plans(module, cls_name, is_mla):
    """Only the MLA block plan builds a CSR (`_blk_kv_indices` is max_bs x
    max_model_len). A non-MLA draft returns from `_build_paged_block_metadata`
    before the CSR build, so it gets none of the CSR buffers."""
    torch = pytest.importorskip("torch")
    proposer = importlib.import_module("atom.spec_decode.dspark_proposer")
    draft_cls = getattr(importlib.import_module(module), cls_name)
    assert draft_cls.block_attention_is_mla is is_mla

    p = proposer.DSparkProposer.__new__(proposer.DSparkProposer)

    p._fused_meta = False  # the generic block metadata path
    p.config = types.SimpleNamespace(
        max_num_seqs=8, max_model_len=4096, max_num_batched_tokens=1024
    )
    p.device = torch.device("cpu")
    p.mtp_k = 7
    p.model = types.SimpleNamespace(
        block_attention_is_mla=draft_cls.block_attention_is_mla,
        kv_pool_spec=draft_cls.kv_pool_spec,
        block_query_rows=lambda num_draft: num_draft,
    )
    p._init_draft_block_buffers()

    csr = (
        "_blk_kv_indices",
        "_blk_kv_indptr",
        "_blk_last_page_lens",
        "_blk_saved_page0",
    )
    if is_mla:
        assert p._blk_kv_indices.numel() == 8 * (4096 + 7)
        assert all(hasattr(p, name) for name in csr)
    else:
        assert not any(hasattr(p, name) for name in csr)
