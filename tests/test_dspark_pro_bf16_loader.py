# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Load a small BF16 causal MLA draft with the native DSpark weight loader."""

import json
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter
from safetensors.torch import save_file


def test_native_loader_loads_fused_bf16_draft_and_shares_target(monkeypatch, tmp_path):
    config = {
        "architectures": ["K3DSparkModel"],
        "model_type": "k3_dspark",
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 8,
        "num_key_value_heads": 8,
        "q_lora_rank": 4,
        "kv_lora_rank": 4,
        "qk_nope_head_dim": 2,
        "qk_rope_head_dim": 2,
        "v_head_dim": 2,
        "vocab_size": 16,
        "rms_norm_eps": 1e-5,
        "max_position_embeddings": 1048576,
        "rope_theta": 1000000.0,
        "num_target_layers": 5,
        "target_hidden_size": 8,
        "target_num_hidden_layers": 93,
        "target_layer_ids": [75, 79, 83, 87, 91],
        "mask_token_id": 15,
        "markov_rank": 2,
        "markov_head_type": "vanilla",
        "sample_from_anchor": True,
        "block_size": 7,
        "full_attention_causal": True,
        "quantize_with_target": False,
    }
    shapes = {
        "context_proj.weight": (8, 40),
        "context_norm.weight": (8,),
        "final_norm.weight": (8,),
        "markov_head.markov_w1.weight": (16, 2),
        "markov_head.markov_w2.weight": (16, 2),
        "confidence_head.weight": (1, 8),
        "layers.0.input_layernorm.weight": (8,),
        "layers.0.post_attention_layernorm.weight": (8,),
        "layers.0.self_attn.q_a_proj.weight": (4, 8),
        "layers.0.self_attn.q_a_layernorm.weight": (4,),
        "layers.0.self_attn.q_b_proj.weight": (32, 4),
        "layers.0.self_attn.kv_a_proj_with_mqa.weight": (6, 8),
        "layers.0.self_attn.kv_a_layernorm.weight": (4,),
        "layers.0.self_attn.kv_b_proj.weight": (32, 4),
        "layers.0.self_attn.o_proj.weight": (8, 16),
        "layers.0.mlp.gate_proj.weight": (16, 8),
        "layers.0.mlp.up_proj.weight": (16, 8),
        "layers.0.mlp.down_proj.weight": (8, 16),
    }
    state = {
        name: torch.full(shape, ordinal, dtype=torch.bfloat16)
        for ordinal, (name, shape) in enumerate(shapes.items(), 1)
    }
    yarn = {
        "rope_type": "yarn",
        "rope_theta": config["rope_theta"],
        "factor": 32.0,
        "original_max_position_embeddings": 32768,
        "beta_fast": 32,
        "beta_slow": 1,
        "mscale": 0.0,
        "mscale_all_dim": 0.0,
    }
    output, plain = tmp_path / "yarn", tmp_path / "plain"
    for directory, rope in ((output, yarn), (plain, {"rope_type": "default"})):
        directory.mkdir()
        (directory / "config.json").write_text(
            json.dumps({**config, "rope_parameters": rope}), encoding="utf-8"
        )
        save_file(state, directory / "model.safetensors")

    with atom_without_aiter() as load:
        config = load("atom.config")
        mod = load("atom.models.kimi_k3_dspark")
        layernorm = load("atom.model_ops.layernorm")
        linear = load("atom.model_ops.linear")
        forward_context = load("atom.utils.forward_context")
        drafter = load("atom.spec_decode.dspark_proposer")
        parallel = load("aiter.dist.parallel_state")
        rope_calls = []

        def fake_rope(*args, **kwargs):
            rope_calls.append(kwargs)
            rope = torch.nn.Identity()
            rope.cos_cache = torch.empty(1048576, 2, device="meta")
            return rope

        # Leave the actual draft, native linears (including their fused
        # weight loaders), native safetensors iterator and attachment intact.
        monkeypatch.setattr(mod, "get_rope", fake_rope)
        monkeypatch.setattr(mod, "Attention", lambda **kwargs: torch.nn.Identity())
        monkeypatch.setattr(mod, "qrep_tp_override", lambda _: {})
        monkeypatch.setattr(parallel, "get_tensor_model_parallel_world_size", lambda: 8)
        monkeypatch.setattr(
            layernorm, "get_tensor_model_parallel_world_size", lambda: 8
        )
        monkeypatch.setattr(
            linear,
            "get_tp_group",
            lambda: SimpleNamespace(rank_in_group=3, world_size=8),
        )

        for directory in (output, plain):
            hf = config.get_hf_config(str(directory))
            config._normalize_draft_dspark_config(hf)
            assert hf.dspark_target_layer_ids == [75, 79, 83, 87, 91]
            assert hf.full_attention_causal
            # The target's quantization reaches the draft through this shared
            # engine config; the export's quantize_with_target: false keeps
            # the draft BF16.
            target_quant = config.QuantizationConfig(
                SimpleNamespace(quantization_config={"quant_method": "fp8"})
            )
            atom_config = SimpleNamespace(
                hf_config=hf,
                quant_config=target_quant,
                torch_dtype=torch.bfloat16,
                kv_cache_dtype="bf16",
                speculative_config=None,
                max_model_len=1048576,
                load_dummy=None,
            )
            proposer = drafter.DSparkProposer.__new__(drafter.DSparkProposer)
            proposer.config = atom_config
            proposer.runner = SimpleNamespace(
                tokenID_processor=SimpleNamespace(is_pd_producer=False)
            )
            proposer.speculative_config = config.SpeculativeConfig(
                method="dspark",
                model=str(directory),
                num_speculative_tokens=7,
                draft_model_hf_config=hf,
            )
            # This is the runner's default dtype during draft construction.
            default_dtype = torch.get_default_dtype()
            torch.set_default_dtype(torch.bfloat16)
            try:
                with config.use_custom_atom_config(atom_config):
                    model = mod.KimiK3DSpark(atom_config, layer_offset=93)
                    proposer.model = model
                    loaded = proposer.load_weights()
            finally:
                torch.set_default_dtype(default_dtype)

            assert not any(name.startswith("confidence_head.") for name in loaded)
            assert loaded == set(dict(model.named_parameters()))
            assert all(p.dtype == torch.bfloat16 for p in model.parameters())
            torch.testing.assert_close(
                model.context_proj.weight, state["context_proj.weight"]
            )
            for idx, layer in enumerate(model.layers):
                p = f"layers.{idx}"
                q_a = state[f"{p}.self_attn.q_a_proj.weight"]
                kv_a = state[f"{p}.self_attn.kv_a_proj_with_mqa.weight"]
                torch.testing.assert_close(
                    layer.self_attn.fused_qkv_a_proj.weight,
                    torch.cat([q_a, kv_a]).bfloat16(),
                )
                gate = state[f"{p}.mlp.gate_proj.weight"].chunk(8)[3]
                up = state[f"{p}.mlp.up_proj.weight"].chunk(8)[3]
                torch.testing.assert_close(
                    layer.mlp.gate_up_proj.weight, torch.cat([gate, up]).bfloat16()
                )
                assert layer.self_attn.scaling == (2 + 2) ** -0.5

            assert model.embed_tokens is model.lm_head is None
            embed = torch.nn.Embedding(16, 8)
            head = torch.nn.Embedding(16, 8)
            target = SimpleNamespace(
                model=SimpleNamespace(embed_tokens=embed), lm_head=head
            )
            proposer.attach_to_target(SimpleNamespace(language_model=target), loaded)
            assert model.embed_tokens is embed
            assert model.lm_head is head
            assert atom_config.quant_config is target_quant

        positions = torch.tensor([1048574, 1048575, 1048576, 1048582])
        slots = torch.tensor([381, 382, 383, 512])
        roped = [1048574, 1048575, 1048575, 1048575]
        assert model.rope_positions(positions).tolist() == roped
        monkeypatch.setattr(
            forward_context,
            "get_forward_context",
            lambda: SimpleNamespace(context=SimpleNamespace(is_dummy_run=False)),
        )
        writes = []
        hidden = torch.zeros(4, 8, dtype=torch.bfloat16)
        monkeypatch.setattr(model, "project_context", lambda taps: hidden)
        monkeypatch.setattr(
            model.layers[0],
            "write_context_kv",
            lambda hidden, pos, slot: writes.append((pos.tolist(), slot)),
        )
        model.write_context_kv([hidden] * 5, positions, slots)
        ((written_positions, written_slots),) = writes
        assert written_positions == roped
        assert written_slots is slots
        assert positions.tolist() == [1048574, 1048575, 1048576, 1048582]

        # Only an explicit false keeps the draft on its own quantization; a
        # null, like a missing field, leaves the target's in place. Unquantized
        # here so both drafts build on the stubbed kernels.
        own_quant = []
        draft_quant_config = mod.draft_quant_config
        monkeypatch.setattr(
            mod,
            "draft_quant_config",
            lambda hf, **kw: own_quant.append(hf.quantize_with_target)
            or draft_quant_config(hf, **kw),
        )
        unquantized = SimpleNamespace(
            **{**vars(atom_config), "quant_config": config.QuantizationConfig(hf)}
        )
        for value in (False, None):
            hf.quantize_with_target = value
            with config.use_custom_atom_config(unquantized):
                mod.KimiK3DSpark(unquantized, layer_offset=93)
        assert own_quant == [False]
        hf.quantize_with_target = False

        atom_config.max_model_len += 1
        with (
            config.use_custom_atom_config(atom_config),
            pytest.raises(ValueError, match="lower --max-model-len"),
        ):
            mod.KimiK3DSpark(atom_config, layer_offset=93)

    yarn_call, plain_call = rope_calls[:2]
    assert yarn_call["rope_scaling"]["rope_type"] == "deepseek_yarn"
    assert yarn_call["rope_scaling"]["mscale_all_dim"] == 0.0
    assert plain_call["rope_scaling"] is None
    assert all(
        call["base"] == 1000000.0 and not call["is_neox_style"]
        for call in (yarn_call, plain_call)
    )
