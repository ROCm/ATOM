# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""GPU e2e: native LLM.generate() routed-expert capture.

Covers tensor-parallel, CUDA-graph decode, a prefix-cache hit, concurrent
requests in one batch, chunked prefill, MTP verify on a GDN model, and a
prefill replayed from token graphs. Dummy weights keep the run small; tokenizer
comes from a real Qwen3 checkpoint so token ids stay in-vocab.

Usage (ATOM Docker image, 2+ GPUs)::

    ATOM_TEST_TOKENIZER=<Qwen3 checkpoint> \\
        bash .github/scripts/run_gpu_unit_tests.sh multi_gpu
"""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

import numpy as np
import pytest

_NUM_LAYERS = 2
_NUM_EXPERTS = 8
_TOP_K = 2
_MAX_NEW = 8

pytestmark = pytest.mark.multi_gpu(2)


def _tokenizer_path() -> str:
    path = os.environ.get("ATOM_TEST_TOKENIZER", "")
    if not (Path(path) / "tokenizer.json").is_file():
        pytest.skip("set ATOM_TEST_TOKENIZER to a Qwen3 checkpoint directory")
    return path


def _write_tiny_qwen3_moe(model_dir: Path, vocab_size: int) -> None:
    config = {
        "architectures": ["Qwen3MoeForCausalLM"],
        "attention_bias": False,
        "hidden_act": "silu",
        "hidden_size": 256,
        "initializer_range": 0.02,
        "intermediate_size": 512,
        "head_dim": 32,
        "max_position_embeddings": 2048,
        "model_type": "qwen3_moe",
        "moe_intermediate_size": 128,
        "num_attention_heads": 8,
        "num_experts": _NUM_EXPERTS,
        "num_experts_per_tok": _TOP_K,
        "num_hidden_layers": _NUM_LAYERS,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-06,
        "rope_theta": 1000000.0,
        "torch_dtype": "bfloat16",
        "vocab_size": vocab_size,
        "tie_word_embeddings": False,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "norm_topk_prob": True,
    }
    (model_dir / "config.json").write_text(json.dumps(config, indent=2))


_NEXT_NUM_LAYERS = 4


def _write_tiny_qwen3_next(model_dir: Path, vocab_size: int) -> None:
    """Three GDN layers then one full-attention layer, every layer MoE, plus
    the one MTP layer the drafter reuses."""
    config = {
        "architectures": ["Qwen3NextForCausalLM"],
        "model_type": "qwen3_next",
        "hidden_act": "silu",
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "partial_rotary_factor": 0.25,
        "attention_bias": False,
        "num_hidden_layers": _NEXT_NUM_LAYERS,
        "layer_types": ["linear_attention"] * 3 + ["full_attention"],
        "full_attention_interval": 4,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 8,
        "num_experts": _NUM_EXPERTS,
        "num_experts_per_tok": _TOP_K,
        "moe_intermediate_size": 128,
        "shared_expert_intermediate_size": 128,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "norm_topk_prob": True,
        "num_nextn_predict_layers": 1,
        "max_position_embeddings": 2048,
        "rms_norm_eps": 1e-06,
        "rope_theta": 10000000.0,
        "torch_dtype": "bfloat16",
        "vocab_size": vocab_size,
        "tie_word_embeddings": False,
    }
    (model_dir / "config.json").write_text(json.dumps(config, indent=2))


_M3_NUM_LAYERS = 3


def _write_tiny_minimax_m3(model_dir: Path, vocab_size: int) -> None:
    """One dense layer then two MoE layers with sparse attention, which has
    MiniMax-M3 record its prefill as token graphs. Transformers does not know
    the model type, so the checkpoint brings its config class."""
    config = {
        "architectures": ["MiniMaxM3SparseForCausalLM"],
        "auto_map": {"AutoConfig": "configuration_tiny_m3.TinyM3Config"},
        "model_type": "minimax_m3",
        "hidden_act": "swigluoai",
        "hidden_size": 512,
        "intermediate_size": 256,
        "dense_intermediate_size": 1024,
        "head_dim": 128,
        "num_attention_heads": 16,
        "num_key_value_heads": 1,
        "num_hidden_layers": _M3_NUM_LAYERS,
        "num_local_experts": _NUM_EXPERTS,
        "num_experts_per_tok": _TOP_K,
        "n_shared_experts": 1,
        "moe_layer_freq": [0, 1, 1],
        "scoring_func": "sigmoid",
        "sparse_attention_config": {
            "use_sparse_attention": True,
            "sparse_attention_freq": [0, 1, 1],
            "sparse_block_size": 128,
            "sparse_num_index_heads": 1,
            "sparse_index_dim": 128,
            "sparse_topk_blocks": 16,
            "sparse_init_block": 0,
            "sparse_local_block": 1,
            "sparse_score_type": "max",
        },
        "max_position_embeddings": 2048,
        "rms_norm_eps": 1e-06,
        "rope_theta": 1000000.0,
        "torch_dtype": "bfloat16",
        "vocab_size": vocab_size,
        "tie_word_embeddings": False,
    }
    (model_dir / "config.json").write_text(json.dumps(config, indent=2))
    (model_dir / "configuration_tiny_m3.py").write_text(
        "from transformers import PretrainedConfig\n\n\n"
        "class TinyM3Config(PretrainedConfig):\n"
        '    model_type = "minimax_m3"\n'
    )


def _generate_tracked(engine, prompts, sampling_params):
    """Like LLMEngine.generate, plus the largest prefix-cache hit seen."""
    engine.core_mgr.reset_dp_router()
    engine.add_request(prompts, sampling_params)
    outputs = {}
    max_cached = 0
    while not engine.is_finished() and (
        engine.core_mgr.is_alive() or engine.core_mgr.is_rest()
    ):
        seqs = engine.step()
        for seq in seqs:
            max_cached = max(
                max_cached,
                int(getattr(seq, "num_cached_tokens", 0) or 0),
                int(getattr(seq, "prefix_cache_hit_tokens", 0) or 0),
            )
        outputs.update(engine.io_processor.postprocess(seqs))
    ordered = [outputs[seq_id] for seq_id in sorted(outputs)]
    return ordered, max_cached


def _assert_routes(routes, seq_len: int, num_layers: int = _NUM_LAYERS) -> None:
    assert routes is not None
    arr = np.asarray(routes)
    assert arr.dtype == np.int16
    assert arr.shape == (seq_len - 1, num_layers, _TOP_K)
    assert arr.min() >= 0
    assert arr.max() < _NUM_EXPERTS


_PROMPT = "Count from 1 to 40: " + " ".join(str(i) for i in range(1, 41))


def _tp_engine(tmp_path, write_model=_write_tiny_qwen3_moe, **overrides):
    """A TP=2, FULL-cudagraph engine on a tiny dummy model."""
    from transformers import AutoTokenizer

    from atom.model_engine.arg_utils import EngineArgs

    tok_path = _tokenizer_path()
    tokenizer = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)
    vocab_size = int(getattr(tokenizer, "vocab_size", 0) or len(tokenizer))
    # VocabParallelEmbedding requires vocab % tp == 0.
    vocab_size = ((vocab_size + 63) // 64) * 64
    model_dir = tmp_path / "tiny_model"
    model_dir.mkdir()
    write_model(model_dir, vocab_size)

    engine_args = EngineArgs(
        model=str(model_dir),
        tensor_parallel_size=2,
        load_dummy="xavier",
        enable_return_routed_experts=True,
        enable_prefix_caching=True,
        enforce_eager=False,
        cudagraph_mode="FULL",
        cudagraph_capture_sizes="[1, 2]",
        level=0,
        max_model_len=256,
        max_num_seqs=4,
        max_num_batched_tokens=256,
        gpu_memory_utilization=0.08,
    )
    engine_args = dataclasses.replace(engine_args, **overrides)
    return engine_args.create_engine(tokenizer=tokenizer)


def _greedy():
    from atom.sampling_params import SamplingParams

    return SamplingParams(temperature=0.0, max_tokens=_MAX_NEW, ignore_eos=True)


def _assert_output_routes(out, num_layers: int = _NUM_LAYERS) -> None:
    assert out["num_tokens_output"] == _MAX_NEW
    _assert_routes(
        out["routed_experts"],
        out["num_tokens_input"] + out["num_tokens_output"],
        num_layers,
    )


def test_generate_tp_cudagraph_prefix_hit_routes(tmp_path):
    engine = _tp_engine(tmp_path)
    params = _greedy()
    try:
        first, cached_first = _generate_tracked(engine, [_PROMPT], params)
        assert cached_first == 0
        out0 = first[0]
        _assert_output_routes(out0)

        second, cached_second = _generate_tracked(engine, [_PROMPT], params)
        assert cached_second > 0, "second generate must prefix-hit the first prompt"
        out1 = second[0]
        assert out1["num_tokens_input"] == out0["num_tokens_input"]
        _assert_output_routes(out1)
        np.testing.assert_array_equal(out0["routed_experts"], out1["routed_experts"])
        assert out0["token_ids"] == out1["token_ids"]
    finally:
        engine.close()


def test_concurrent_requests_keep_their_own_routes(tmp_path):
    """[A, B, A] in one batch: each request gets rows for its own length, and
    the two copies of A route identically, so no request reads another's
    slots."""
    engine = _tp_engine(tmp_path)
    other = "Name the planets in order from the sun:"
    try:
        outs, _ = _generate_tracked(engine, [_PROMPT, other, _PROMPT], _greedy())
        assert len(outs) == 3
        for out in outs:
            _assert_output_routes(out)
        a0, b, a1 = outs
        assert b["num_tokens_input"] != a0["num_tokens_input"]
        np.testing.assert_array_equal(a0["routed_experts"], a1["routed_experts"])
        assert a0["token_ids"] == a1["token_ids"]
    finally:
        engine.close()


def test_chunked_prefill_then_prefix_hit_routes(tmp_path):
    """A prompt prefilled in several chunks, then re-run on a prefix hit whose
    cached rows come from the KV blocks: both runs export the same routes."""
    budget = 32
    engine = _tp_engine(tmp_path, max_num_batched_tokens=budget)
    params = _greedy()
    try:
        first, cached_first = _generate_tracked(engine, [_PROMPT], params)
        assert cached_first == 0
        out0 = first[0]
        assert out0["num_tokens_input"] > 2 * budget, "prompt must span chunks"
        _assert_output_routes(out0)

        second, cached_second = _generate_tracked(engine, [_PROMPT], params)
        assert cached_second > 0, "second generate must prefix-hit the first prompt"
        out1 = second[0]
        _assert_output_routes(out1)
        np.testing.assert_array_equal(out0["routed_experts"], out1["routed_experts"])
        assert out0["token_ids"] == out1["token_ids"]
    finally:
        engine.close()


def _route_disagreement(routes: np.ndarray, reference: np.ndarray) -> float:
    """Fraction of (token, layer) cells whose top-k expert sets differ."""
    return float(
        np.mean(np.any(np.sort(routes, -1) != np.sort(reference, -1), axis=-1))
    )


@pytest.mark.parametrize("num_speculative_tokens", [1, 3])
def test_mtp_verify_routes_align_with_a_prefill_of_the_same_tokens(
    tmp_path, num_speculative_tokens
):
    """GDN + MTP under FULL graphs. Dummy weights make the drafter mostly
    wrong, so most verify steps reject drafts. Re-prefilling prompt + output
    computes every token's route directly; the verify-built routes must line
    up with it row for row, where a misplaced verify start would shift them."""
    max_new = 32
    engine = _tp_engine(
        tmp_path,
        write_model=_write_tiny_qwen3_next,
        method="mtp",
        num_speculative_tokens=num_speculative_tokens,
        enable_prefix_caching=False,
    )
    from atom.sampling_params import SamplingParams

    try:
        prompt_ids = list(engine.tokenizer.encode(_PROMPT))
        n_in = len(prompt_ids)
        params = SamplingParams(temperature=0.0, max_tokens=max_new, ignore_eos=True)
        (out,), _ = _generate_tracked(engine, [prompt_ids], params)
        assert out["num_tokens_output"] == max_new
        verify = np.asarray(out["routed_experts"])
        _assert_routes(verify, n_in + max_new, _NEXT_NUM_LAYERS)

        replay = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
        (ref_out,), _ = _generate_tracked(
            engine, [prompt_ids + list(out["token_ids"])], replay
        )
        ref = np.asarray(ref_out["routed_experts"])[: len(verify)]

        decode = slice(n_in, len(verify))
        aligned = _route_disagreement(verify[decode], ref[decode])
        shifted = min(
            _route_disagreement(verify[n_in + 1 :], ref[n_in:-1]),
            _route_disagreement(verify[n_in:-1], ref[n_in + 1 :]),
        )
        assert _route_disagreement(verify[:n_in], ref[:n_in]) <= 0.05
        assert aligned <= 0.1
        assert shifted >= 0.4, "routes must be position-specific for this check"
    finally:
        engine.close()


def test_token_graph_prefill_routes_match_an_eager_prefill(tmp_path, monkeypatch):
    """MiniMax-M3 replays a prefill of up to the largest token-graph bucket and
    runs a longer one eagerly. Two prompts replayed in one padded step must
    export the routes the eager prefill computes for the same tokens."""
    monkeypatch.setenv("ATOM_TOKEN_GRAPH_SIZES", "256,512")
    # As the MiniMax-M3 recipe serves it: no asm kernel takes 128-token pages.
    monkeypatch.setenv("ATOM_FORCE_ATTN_TRITON", "1")
    engine = _tp_engine(
        tmp_path,
        write_model=_write_tiny_minimax_m3,
        tensor_parallel_size=1,
        trust_remote_code=True,
        block_size=128,
        kv_cache_dtype="fp8",
        enable_prefix_caching=False,
        cudagraph_mode="TR_HYBRID",
        level=3,
        max_model_len=1024,
        max_num_batched_tokens=1024,
    )
    try:
        rng = np.random.default_rng(0)
        long_a, long_b = rng.integers(100, 50000, (2, 700)).tolist()
        params = _greedy()
        short, _ = _generate_tracked(engine, [long_a[:300], long_b[:130]], params)
        for out, long in zip(short, (long_a, long_b)):
            n_in = out["num_tokens_input"]
            routes = np.asarray(out["routed_experts"])
            assert routes.shape == (n_in + _MAX_NEW - 1, _M3_NUM_LAYERS, _TOP_K)
            assert (routes[:, 0] == -1).all(), "the dense layer routes nothing"
            assert routes[:, 1:].min() >= 0 and routes[:, 1:].max() < _NUM_EXPERTS

            (eager,), _ = _generate_tracked(engine, [long], params)
            replayed = routes[:n_in, 1:]
            reference = np.asarray(eager["routed_experts"])[: n_in + 1, 1:]
            assert _route_disagreement(replayed, reference[:-1]) <= 0.05
            shifted = _route_disagreement(replayed, reference[1:])
            assert shifted >= 0.4, "routes must be position-specific for this check"
    finally:
        engine.close()
