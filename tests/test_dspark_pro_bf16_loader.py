# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Round-trip a small Pro checkpoint through the native ATOM model loader."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml
from aiter_stub import atom_without_aiter


def test_native_loader_loads_fused_bf16_draft_and_shares_target(monkeypatch, tmp_path):
    script = (
        Path(__file__).resolve().parents[1]
        / "atomrl/examples/SDDD/Kimi_K3_1_Pro_SDDD_MI350_ATOM/scripts/export_dspark_hf.py"
    )
    spec = importlib.util.spec_from_file_location("pro_bf16_export", script)
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    # Keep every Pro key and all five layers while using tiny CPU weights.
    monkeypatch.setattr(exporter, "HIDDEN_SIZE", 8)
    monkeypatch.setattr(exporter, "VOCAB_SIZE", 16)
    monkeypatch.setattr(
        exporter,
        "PRO_DRAFT",
        {
            **exporter.PRO_DRAFT,
            "num_heads": 8,
            "num_kv_heads": 8,
            "ffn_dim": 16,
            "q_lora_rank": 4,
            "kv_lora_rank": 4,
            "qk_nope_head_dim": 2,
            "qk_rope_head_dim": 2,
            "v_head_dim": 2,
            "markov_rank": 2,
            "mask_token_id": 15,
        },
    )
    draft = exporter.PRO_DRAFT
    distill = {
        "num_target_layers": 5,
        "aux_hidden_state_layer_ids": [75, 79, 83, 87, 91],
    }
    training = tmp_path / "training.yaml"
    training.write_text(
        yaml.safe_dump({"algorithm": {"draft": draft, "spec_distill": distill}}),
        encoding="utf-8",
    )
    state = {
        exporter.RENAMED.get(name, name): torch.full(shape, float(ordinal))
        for ordinal, (name, shape) in enumerate(
            exporter._expected_shapes(draft, distill).items(), 1
        )
    }
    ckpt, output, plain = (tmp_path / name for name in ("ckpt.pt", "yarn", "plain"))
    torch.save({"step": 42, "state_dict": {"model_state_dict": state}}, ckpt)
    assert (
        exporter.main(
            [
                "--ckpt",
                str(ckpt),
                "--train-config",
                str(training),
                "--output",
                str(output),
                "--plain-output",
                str(plain),
            ]
        )
        == 0
    )

    with atom_without_aiter() as load:
        config = load("atom.config")
        mod = load("atom.models.kimi_k3_dspark")
        layernorm = load("atom.model_ops.layernorm")
        linear = load("atom.model_ops.linear")
        drafter = load("atom.spec_decode.dspark_proposer")
        parallel = load("aiter.dist.parallel_state")
        rope_calls = []

        def fake_rope(*args, **kwargs):
            rope_calls.append(kwargs)
            return torch.nn.Identity()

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
            # A quantized target may also pass its online quantization through
            # this shared engine config; the standalone draft must ignore it.
            target_quant = config.QuantizationConfig(
                SimpleNamespace(quantization_config={"quant_method": "fp8"})
            )
            atom_config = SimpleNamespace(
                hf_config=hf,
                quant_config=target_quant,
                torch_dtype=torch.bfloat16,
                kv_cache_dtype="bf16",
                speculative_config=None,
                load_dummy=None,
            )
            proposer = drafter.DSparkProposer.__new__(drafter.DSparkProposer)
            proposer.config = atom_config
            proposer.runner = SimpleNamespace(
                tokenID_processor=SimpleNamespace(is_pd_producer=False)
            )
            proposer.speculative_config = SimpleNamespace(
                method="dspark",
                model=str(directory),
                use_dspark_with_draft=lambda: True,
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
                model.context_proj.weight, state["fc.weight"].bfloat16()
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

    assert len(rope_calls) == 10
    for call in rope_calls[:5]:
        assert call["rope_scaling"]["rope_type"] == "deepseek_yarn"
        assert call["rope_scaling"]["mscale_all_dim"] == 0.0
    for call in rope_calls[5:]:
        assert call["rope_scaling"] is None
    assert all(
        call["base"] == 1000000.0 and not call["is_neox_style"] for call in rope_calls
    )
