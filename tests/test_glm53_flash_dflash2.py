# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""GLM-5.3-Flash contracts for its public DFlash2 draft."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs
from torch import nn

from tests.dflash2_profile_fixtures import dflash2_profile_configs


def _profile(contract):
    return next(
        value
        for value in contract.DFLASH2_PROFILES
        if value.profile_id == "glm53_flash"
    )


def test_glm53_public_profile_and_near_misses_are_exact():
    from atom.models.qwen38.dflash2_contract import (
        resolve_dflash2_profile,
        validate_dflash2_admission,
    )

    draft, target = dflash2_profile_configs("glm53_flash")
    profile = resolve_dflash2_profile(draft, target)
    assert profile.hidden_size == 4096
    assert profile.num_target_layers == 45
    assert profile.num_hidden_layers == 5
    assert profile.num_attention_heads == 32
    assert profile.num_key_value_heads == 8
    assert profile.head_dim == 128
    assert profile.intermediate_size == 12288
    assert profile.target_layer_ids == (5, 14, 24, 33, 42)
    assert profile.mask_token_id == 154856
    assert profile.selector_top_k == 16
    assert profile.block_size == 8
    assert profile.tap_width == 20480

    geometry = validate_dflash2_admission(
        draft,
        target,
        7,
        tensor_parallel_size=4,
        enable_expert_parallel=False,
        decode_context_parallel_size=1,
    )
    assert geometry.profile is profile

    for field, value, message in (
        ("target_layer_ids", [5, 14, 24, 33, 41], "target_layer_ids"),
        ("hidden_size", 4097, "hidden_size"),
        ("num_hidden_layers", 6, "draft num_hidden_layers"),
    ):
        draft, target = dflash2_profile_configs("glm53_flash")
        if field == "target_layer_ids":
            draft.dflash_config[field] = value
        else:
            setattr(draft, field, value)
        with pytest.raises(ValueError, match=message):
            resolve_dflash2_profile(draft, target)


def test_glm53_profile_accepts_native_text_config():
    from atom.models.qwen38.dflash2_contract import resolve_dflash2_profile

    draft, target = dflash2_profile_configs("glm53_flash")
    text = target.text_config
    text.architectures = target.architectures
    text.text_config = text
    text.get_text_config = lambda: text
    assert resolve_dflash2_profile(draft, text).profile_id == "glm53_flash"


def test_glm53_dflash_is_tp4_only_without_ep_dcp_or_mono():
    from atom.models.qwen38.dflash2_contract import validate_dflash2_admission

    draft, target = dflash2_profile_configs("glm53_flash")
    for kwargs, message in (
        ({"tensor_parallel_size": 8}, "TP4"),
        ({"tensor_parallel_size": 1}, "TP4"),
        ({"pipeline_parallel_size": 2}, "pipeline parallelism"),
        ({"prefill_context_parallel_size": 2}, "prefill context parallelism"),
        ({"enable_expert_parallel": True}, "expert parallel"),
        ({"decode_context_parallel_size": 2}, "decode context parallel"),
        ({"enable_mixed_prefill_decode": True}, "mixed prefill/decode"),
        ({"enable_tbo": True}, "TBO"),
        ({"kv_transfer_config": {"kv_connector": "lmcache"}}, "KV transfer"),
        ({"mono_enabled": True}, "Mono"),
    ):
        with pytest.raises(ValueError, match=message):
            validate_dflash2_admission(draft, target, 7, **kwargs)


def test_glm53_tap_is_exact_unweighted_mhc_mean():
    with atom_under_stubs() as load:
        dflash = load("atom.models.qwen38.dflash2")

    adapter = dflash.dflash2_tap_adapter(_profile(dflash.dflash2_contract))
    residual = (
        torch.arange(2 * 4 * 4096, dtype=torch.float32).view(2, 4, 4096).bfloat16()
    )

    class Block(nn.Module):
        def __init__(self, *, hc_mult=4, device="cpu"):
            super().__init__()
            self.hc_mult = hc_mult
            self.probe = nn.Parameter(torch.empty(1, device=device))

    block = Block()
    actual = adapter(residual, block)
    expected = residual.mean(dim=-2)
    assert actual.shape == (2, 4096)
    assert actual.dtype is residual.dtype
    assert actual.device == residual.device
    torch.testing.assert_close(actual, expected)
    assert not torch.equal(actual, residual.sum(dim=-2))

    for invalid, invalid_block, message in (
        (residual.transpose(-1, -2), block, "mHC residual"),
        (residual[:, :3], Block(hc_mult=3), "mHC residual"),
        (residual[..., :4095], block, "mHC residual"),
        (residual.float(), block, "bfloat16"),
        ((residual, residual), block, "mHC residual"),
        (residual, Block(device="meta"), "device"),
    ):
        with pytest.raises(TypeError, match=message):
            adapter(invalid, invalid_block)


def test_glm53_native_capture_uses_five_zero_based_post_layer_taps():
    with atom_under_stubs() as load:
        dflash = load("atom.models.qwen38.dflash2")

    profile = _profile(dflash.dflash2_contract)
    model = dflash.DFlash2Model.__new__(dflash.DFlash2Model)
    nn.Module.__init__(model)
    model.profile = profile
    model._tap_adapter = dflash.dflash2_tap_adapter(profile)

    class NativeLayer(nn.Module):
        def __init__(self, index):
            super().__init__()
            self.layer_num = index
            self.hc_mult = 4
            self.is_linear_attn = index % 4 != 3
            self.probe = nn.Parameter(torch.empty(1))

    layers = [NativeLayer(index) for index in range(45)]
    spec = model.target_aux_capture_spec(profile.target_layer_ids, 4096, layers)
    assert spec.layer_ids == (5, 14, 24, 33, 42)
    assert [layers[index].is_linear_attn for index in spec.layer_ids] == [
        True,
        True,
        True,
        True,
        True,
    ]
    residual = torch.randn(3, 4, 4096, dtype=torch.bfloat16)
    torch.testing.assert_close(spec.extract(residual, layers[5]), residual.mean(-2))
    # The adapter consumes the common completed decoder boundary, not an
    # attention-specific intermediate.
    torch.testing.assert_close(spec.extract(residual, layers[7]), residual.mean(-2))
    with pytest.raises(ValueError, match="hidden size"):
        model.target_aux_capture_spec(profile.target_layer_ids, 4095, layers)


def test_glm53_plugin_one_based_capture_is_exact_and_disabled_is_plain(monkeypatch):
    with atom_under_stubs() as load:
        glm = load("atom.models.glm5_next")

    class Layer(nn.Module):
        def __init__(self, index, output_shape=(4, 4096)):
            super().__init__()
            self.layer_num = index
            self.is_linear_attn = index % 4 != 3
            self.hc_mult = output_shape[-2]
            self.output_shape = output_shape
            self.probe = nn.Parameter(torch.empty(1, dtype=torch.float32))

        def forward(self, residual, positions):
            del positions
            if tuple(residual.shape[1:]) != self.output_shape:
                return torch.zeros(
                    residual.shape[0],
                    *self.output_shape,
                    dtype=residual.dtype,
                    device=residual.device,
                )
            return residual + float(self.layer_num + 1)

    class FinalNorm(nn.Module):
        def forward(self, hidden):
            return hidden + 1000

    monkeypatch.setattr(
        glm,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    model = glm.Glm5NextModel.__new__(glm.Glm5NextModel)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(hidden_size=4096)
    model.hc_mult = 4
    model.start_layer = 0
    model.end_layer = 45
    model.layers = nn.ModuleList(Layer(index) for index in range(45))
    model.norm = FinalNorm()
    model.embed_input_ids = lambda _ids: torch.zeros(2, 4096, dtype=torch.bfloat16)
    model.aux_hidden_state_layers = ()
    shared = glm.glm53_flash_target_post_layer_hidden
    calls = []

    def record(output, block):
        calls.append((output, block))
        return shared(output, block)

    monkeypatch.setattr(glm, "glm53_flash_target_post_layer_hidden", record)

    ordinary = glm.Glm5NextModel.forward(
        model,
        input_ids=torch.zeros(2, dtype=torch.long),
        positions=torch.arange(2),
    )
    assert isinstance(ordinary, torch.Tensor)
    assert calls == []

    one_based = (6, 15, 25, 34, 43)
    model.set_aux_hidden_state_layers(one_based)
    final, taps = glm.Glm5NextModel.forward(
        model,
        input_ids=torch.zeros(2, dtype=torch.long),
        positions=torch.arange(2),
    )
    assert final.shape == (2, 4096)
    assert len(taps) == 5
    for tap, output_layer in zip(taps, (5, 14, 24, 33, 42), strict=True):
        assert tap.shape == (2, 4096)
        rounded = torch.zeros((), dtype=torch.bfloat16)
        for value in range(1, output_layer + 2):
            rounded += value
        assert torch.all(tap == rounded)
    assert len(calls) == 5
    assert [block.layer_num for _, block in calls] == [5, 14, 24, 33, 42]


@pytest.mark.parametrize(
    ("bad_shape", "message"),
    [
        ((4096, 4), "mHC residual"),
        ((3, 4096), "mHC residual"),
        ((4, 4095), "mHC residual"),
    ],
)
def test_glm53_plugin_capture_rejects_wrong_mhc_boundaries(
    monkeypatch, bad_shape, message
):
    with atom_under_stubs() as load:
        glm = load("atom.models.glm5_next")

    class Layer(nn.Module):
        def __init__(self, index):
            super().__init__()
            self.layer_num = index
            self.hc_mult = bad_shape[-2]
            self.probe = nn.Parameter(torch.empty(1))

        def forward(self, residual, positions):
            del positions
            if self.layer_num == 5:
                return torch.zeros(
                    residual.shape[0],
                    *bad_shape,
                    dtype=residual.dtype,
                    device=residual.device,
                )
            return residual

    monkeypatch.setattr(
        glm,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    model = glm.Glm5NextModel.__new__(glm.Glm5NextModel)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(hidden_size=4096)
    model.hc_mult = 4
    model.start_layer = 0
    model.end_layer = 45
    model.layers = nn.ModuleList(Layer(index) for index in range(45))
    model.norm = nn.Identity()
    model.embed_input_ids = lambda _ids: torch.zeros(1, 4096, dtype=torch.bfloat16)
    model.aux_hidden_state_layers = (6,)

    with pytest.raises(TypeError, match=message):
        glm.Glm5NextModel.forward(
            model,
            input_ids=torch.zeros(1, dtype=torch.long),
            positions=torch.zeros(1, dtype=torch.long),
        )


def test_glm53_native_and_plugin_materializers_are_identical(monkeypatch):
    with atom_under_stubs() as load:
        dflash = load("atom.models.qwen38.dflash2")
        glm = load("atom.models.glm5_next")

    block = nn.Module()
    block.layer_num = 5
    block.hc_mult = 4
    block.register_parameter("probe", nn.Parameter(torch.empty(1)))
    residual = torch.randn(3, 4, 4096, dtype=torch.bfloat16)
    native = dflash.dflash2_tap_adapter(_profile(dflash.dflash2_contract))(
        residual, block
    )
    plugin = glm.glm53_flash_target_post_layer_hidden(residual, block)
    assert plugin.data_ptr() != residual.data_ptr()
    torch.testing.assert_close(plugin, native, rtol=0, atol=0)


@pytest.mark.parametrize("proposals", [1, 3, 7])
def test_glm53_widths_fc_checkpoint_and_shared_global_head(proposals):
    with atom_under_stubs() as load:
        dflash = load("atom.models.qwen38.dflash2")

    profile = _profile(dflash.dflash2_contract)
    assert 1 <= proposals < profile.block_size
    model = dflash.DFlash2Model.__new__(dflash.DFlash2Model)
    nn.Module.__init__(model)
    model.profile = profile
    model.vocab_size = profile.vocab_size
    model.embed_tokens = model.lm_head = None
    model.candidate_selector = SimpleNamespace(top_k=16)
    names = set(model.checkpoint_weight_names())
    assert (
        len([name for name in names if name.endswith("attention_conv.base_kernel")])
        == 5
    )
    assert not any(name.startswith(("embed_tokens.", "lm_head.")) for name in names)
    assert profile.tap_width == 5 * 4096

    embedding = nn.Embedding(profile.vocab_size, 4)

    class Head(nn.Module):
        num_embeddings = profile.vocab_size

        def global_topk_candidates(self, hidden, top_k):
            ids = torch.arange(top_k - 1, -1, -1).expand(hidden.shape[0], -1)
            return ids, ids.float()

    head = Head()
    target = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=embedding),
        lm_head=head,
    )
    model.share_with_target(target, set())
    assert model.embed_tokens is embedding
    assert model.lm_head is head
    ids, logits = model.compute_candidates(torch.zeros(2, 4096))
    assert ids.shape == logits.shape == (2, 16)


@pytest.mark.parametrize(
    ("draft_dtype", "torch_dtype"),
    [
        ("bf16", torch.bfloat16),
        ("fp8", torch.float8_e4m3fn),
    ],
)
def test_glm53_draft_reader_uses_resolved_private_pool_dtype(
    monkeypatch, draft_dtype, torch_dtype
):
    with atom_under_stubs() as load:
        draft_kv = load("atom.spec_decode.draft_kv")

    monkeypatch.setattr(
        draft_kv,
        "kv_cache_torch_dtype",
        lambda value: {"bf16": torch.bfloat16, "fp8": torch.float8_e4m3fn}[value],
    )
    config = SimpleNamespace(
        kv_cache_dtype="fp8",
        speculative_config=SimpleNamespace(draft_kv_dtype=draft_dtype),
    )
    assert draft_kv.draft_kv_dtype(config) is torch_dtype


@pytest.mark.parametrize("requested", ["bf16", "fp8"])
def test_glm53_flash_bound_private_kv_matches_allocator_and_reader(
    monkeypatch, requested
):
    import atom.config as atom_config
    from atom.models.qwen38.dflash2_contract import (
        resolved_dflash2_kv_dtype,
        validate_bound_dflash2_kv,
    )

    dtype = torch.bfloat16 if requested == "bf16" else torch.float8_e4m3fn
    monkeypatch.setattr(
        atom_config,
        "kv_cache_torch_dtype",
        lambda name: {"bf16": torch.bfloat16, "fp8": torch.float8_e4m3fn}[name],
    )
    assert resolved_dflash2_kv_dtype(requested) == dtype
    caches = [[torch.zeros(2, 4, 8, dtype=dtype)] for _ in range(5)]
    assert validate_bound_dflash2_kv(caches, requested, expected_layers=5) == dtype

    wrong = [*caches]
    wrong[3] = [torch.zeros(2, 4, 8, dtype=torch.float32)]
    with pytest.raises(ValueError, match="layer 3.*dtype"):
        validate_bound_dflash2_kv(wrong, requested, expected_layers=5)
    with pytest.raises(ValueError, match="5.*layers"):
        validate_bound_dflash2_kv(caches[:4], requested, expected_layers=5)


@pytest.mark.parametrize(
    ("requested", "wrong_dtype"),
    [
        ("bf16", torch.float16),
        ("fp8", torch.int8),
        ("fp8", torch.uint8),
        ("fp8", torch.float8_e4m3fnuz),
    ],
)
def test_glm53_flash_private_kv_rejects_same_itemsize_wrong_dtype(
    monkeypatch, requested, wrong_dtype
):
    import atom.config as atom_config
    from atom.models.qwen38.dflash2_contract import validate_bound_dflash2_kv

    monkeypatch.setattr(
        atom_config,
        "kv_cache_torch_dtype",
        lambda name: {"bf16": torch.bfloat16, "fp8": torch.float8_e4m3fn}[name],
    )
    caches = [[torch.zeros(2, 4, 8, dtype=wrong_dtype)] for _ in range(5)]
    with pytest.raises(ValueError, match="dtype"):
        validate_bound_dflash2_kv(caches, requested, expected_layers=5)


@pytest.mark.parametrize("width", [1, 3, 7])
@pytest.mark.parametrize("draft_kv_dtype", ["bf16", "fp8"])
def test_glm53_flash_tp4_lifecycle_matrix_is_complete(width, draft_kv_dtype):
    from tests.plugin.test_vllm_glm53_dflash2_tp4_integration import (
        accepted_values,
        speculative_config,
    )

    assert accepted_values(width) == (*map(str, range(width + 1)), "real")
    for accepted in accepted_values(width):
        config = speculative_config(width, draft_kv_dtype, accepted, "draft")
        assert config["num_speculative_tokens"] == width
        assert config["kv_cache_dtype"] == (
            "bfloat16" if draft_kv_dtype == "bf16" else "fp8"
        )
        if accepted == "real":
            assert "synthetic_acceptance_length" not in config
        else:
            assert config["synthetic_acceptance_length"] == int(accepted) + 1


@pytest.mark.parametrize(
    ("tp", "ep", "dcp", "mono", "message"),
    [
        (2, False, 1, False, "TP4"),
        (4, True, 1, False, "expert parallel"),
        (4, False, 2, False, "decode context parallel"),
        (4, False, 1, True, "Mono"),
    ],
)
def test_glm53_flash_lifecycle_refuses_unsafe_modes(tp, ep, dcp, mono, message):
    from tests.plugin.test_vllm_glm53_dflash2_tp4_integration import (
        validate_deployment,
    )

    with pytest.raises(ValueError, match=message):
        validate_deployment(tp=tp, ep=ep, dcp=dcp, mono=mono)
    assert validate_deployment(tp=4, ep=False, dcp=1, mono=False) is None


def test_glm53_flash_lifecycle_uses_production_tp4_target_settings(monkeypatch):
    import tests.plugin.test_vllm_glm53_dflash2_tp4_integration as integration

    monkeypatch.setattr(integration, "_ACCEPTED", "real")
    command = integration._common_command(8123)

    def value(flag):
        return command[command.index(flag) + 1]

    assert value("--tensor-parallel-size") == "4"
    assert value("--kv-cache-dtype") == "fp8"
    assert value("--block-size") == "64"
    assert value("--max-model-len") == "16384"
    assert value("--max-num-batched-tokens") == "8192"
    assert value("--max-num-seqs") == "64"
    assert value("--gpu-memory-utilization") == "0.85"
    assert "--enable-prefix-caching" in command


def test_glm53_flash_forced_launcher_preserves_target_greedy_ids():
    from tests.plugin.dflash2_target_preserving_launcher import (
        target_preserving_rejection_sample,
    )

    seen = []

    def original(draft_token_ids, *args, **kwargs):
        seen.append(draft_token_ids.clone())
        return draft_token_ids

    draft = torch.tensor([9, 8, 7], dtype=torch.int32)
    target_logits = torch.tensor([[0.0, 4.0, 1.0], [5.0, 0.0, 1.0], [0.0, 2.0, 6.0]])
    actual = target_preserving_rejection_sample(
        original,
        draft,
        object(),
        object(),
        object(),
        object(),
        target_logits,
        object(),
        object(),
        synthetic_mode=True,
    )
    assert actual.tolist() == [1, 0, 2]
    assert draft.tolist() == [9, 8, 7]

    target_preserving_rejection_sample(
        original,
        draft,
        object(),
        object(),
        object(),
        object(),
        target_logits,
        object(),
        object(),
        synthetic_mode=False,
    )
    assert seen[-1].tolist() == [9, 8, 7]


def _glm53_flash_full_synthetic_model_and_weights():
    with atom_under_stubs() as load:
        dflash = load("atom.models.qwen38.dflash2")
    profile = _profile(dflash.dflash2_contract)
    model = dflash.DFlash2Model.__new__(dflash.DFlash2Model)
    nn.Module.__init__(model)
    model.profile = profile

    def parameter(owner, name, shape):
        value = nn.Parameter(torch.zeros(shape))
        setattr(owner, name, value)
        return value

    model.fc = nn.Linear(2, 2, bias=False)
    model.hidden_norm = nn.Module()
    parameter(model.hidden_norm, "weight", (2,))
    model.final_norm = nn.Module()
    parameter(model.final_norm, "weight", (2,))
    model.layers = nn.ModuleList()
    checkpoint = []
    serial = 1

    def direct(name, param):
        nonlocal serial
        checkpoint.append((name, torch.full_like(param, serial)))
        serial += 1

    def packed(names, param, shards):
        nonlocal serial
        width = param.shape[0] // len(shards)

        def load(target, value, shard_id):
            offset = shards.index(shard_id) * width
            target.data[offset : offset + width].copy_(value)

        param.weight_loader = load
        for shard_id, source in zip(shards, names, strict=True):
            checkpoint.append((source, torch.full_like(param[:width], serial)))
            serial += 1

    direct("fc.weight", model.fc.weight)
    direct("hidden_norm.weight", model.hidden_norm.weight)
    direct("norm.weight", model.final_norm.weight)

    for index in range(profile.num_hidden_layers):
        prefix = f"layers.{index}"
        layer = nn.Module()
        layer.attention_conv = nn.Module()
        parameter(layer.attention_conv, "base_kernel", (2, 2, 2))
        layer.attention_conv.kernel_projection = nn.Linear(2, 4, bias=False)
        layer.self_attn = nn.Module()
        layer.self_attn.qkv_proj = nn.Module()
        qkv = parameter(layer.self_attn.qkv_proj, "weight", (6, 2))
        layer.self_attn.o_proj = nn.Linear(2, 2, bias=False)
        layer.self_attn.q_norm = nn.Module()
        parameter(layer.self_attn.q_norm, "weight", (2,))
        layer.self_attn.k_norm = nn.Module()
        parameter(layer.self_attn.k_norm, "weight", (2,))
        layer.input_layernorm = nn.Module()
        parameter(layer.input_layernorm, "weight", (2,))
        layer.post_attention_layernorm = nn.Module()
        parameter(layer.post_attention_layernorm, "weight", (2,))
        layer.mlp = nn.Module()
        layer.mlp.gate_up_proj = nn.Module()
        gate_up = parameter(layer.mlp.gate_up_proj, "weight", (4, 2))
        layer.mlp.down_proj = nn.Linear(2, 2, bias=False)
        layer.mlp_conv = nn.Module()
        parameter(layer.mlp_conv, "base_kernel", (2, 2, 2))
        layer.mlp_conv.kernel_projection = nn.Linear(2, 4, bias=False)
        model.layers.append(layer)

        direct(
            f"{prefix}.attention_conv.base_kernel",
            layer.attention_conv.base_kernel,
        )
        direct(
            f"{prefix}.attention_conv.kernel_projection.weight",
            layer.attention_conv.kernel_projection.weight,
        )
        packed(
            (
                f"{prefix}.self_attn.q_proj.weight",
                f"{prefix}.self_attn.k_proj.weight",
                f"{prefix}.self_attn.v_proj.weight",
            ),
            qkv,
            ("q", "k", "v"),
        )
        direct(f"{prefix}.self_attn.o_proj.weight", layer.self_attn.o_proj.weight)
        direct(f"{prefix}.self_attn.q_norm.weight", layer.self_attn.q_norm.weight)
        direct(f"{prefix}.self_attn.k_norm.weight", layer.self_attn.k_norm.weight)
        direct(f"{prefix}.input_layernorm.weight", layer.input_layernorm.weight)
        direct(
            f"{prefix}.post_attention_layernorm.weight",
            layer.post_attention_layernorm.weight,
        )
        packed(
            (
                f"{prefix}.mlp.gate_proj.weight",
                f"{prefix}.mlp.up_proj.weight",
            ),
            gate_up,
            (0, 1),
        )
        direct(f"{prefix}.mlp.down_proj.weight", layer.mlp.down_proj.weight)
        direct(f"{prefix}.mlp_conv.base_kernel", layer.mlp_conv.base_kernel)
        direct(
            f"{prefix}.mlp_conv.kernel_projection.weight",
            layer.mlp_conv.kernel_projection.weight,
        )

    model.candidate_selector = nn.Module()
    parameter(model.candidate_selector, "predecessor_codebook", (3, 2))
    parameter(model.candidate_selector, "successor_codebook", (3, 2))
    model.candidate_selector.hidden_projection = nn.Linear(2, 2, bias=False)
    direct(
        "candidate_selector.predecessor_codebook",
        model.candidate_selector.predecessor_codebook,
    )
    direct(
        "candidate_selector.successor_codebook",
        model.candidate_selector.successor_codebook,
    )
    direct(
        "candidate_selector.hidden_projection.weight",
        model.candidate_selector.hidden_projection.weight,
    )
    return model, checkpoint


def test_glm53_flash_full_synthetic_checkpoint_loads_all_five_layers():
    model, checkpoint = _glm53_flash_full_synthetic_model_and_weights()
    checkpoint.extend(
        [
            ("embed_tokens.weight", torch.ones(3, 2)),
            ("lm_head.weight", torch.ones(3, 2)),
        ]
    )

    loaded = model.load_weights(iter(checkpoint))

    assert loaded == {name for name, _ in model.named_parameters()}
    assert len(model.layers) == 5
    assert all(
        torch.count_nonzero(param) == param.numel() for param in model.parameters()
    )
    assert not any(name.startswith(("embed_tokens.", "lm_head.")) for name in loaded)


def test_glm53_flash_full_synthetic_checkpoint_rejects_every_missing_group():
    _model, checkpoint = _glm53_flash_full_synthetic_model_and_weights()
    for missing_index in range(len(checkpoint)):
        model, fresh = _glm53_flash_full_synthetic_model_and_weights()
        without = fresh[:missing_index] + fresh[missing_index + 1 :]
        with pytest.raises(ValueError, match="missing|incomplete"):
            model.load_weights(iter(without))


@pytest.mark.parametrize(
    ("suffix", "message"),
    [
        ("self_attn.q_proj.weight", "qkv_proj.*missing packed shards.*q"),
        ("self_attn.k_proj.weight", "qkv_proj.*missing packed shards.*k"),
        ("self_attn.v_proj.weight", "qkv_proj.*missing packed shards.*v"),
        ("mlp.gate_proj.weight", "gate_up_proj.*missing packed shards.*0"),
        ("mlp.up_proj.weight", "gate_up_proj.*missing packed shards.*1"),
    ],
)
def test_glm53_flash_full_synthetic_checkpoint_rejects_incomplete_packed_groups(
    suffix, message
):
    model, checkpoint = _glm53_flash_full_synthetic_model_and_weights()
    checkpoint = [entry for entry in checkpoint if entry[0] != f"layers.0.{suffix}"]
    with pytest.raises(ValueError, match=message):
        model.load_weights(iter(checkpoint))


@pytest.mark.parametrize(
    "duplicate",
    [
        "fc.weight",
        "layers.0.self_attn.q_proj.weight",
        "layers.0.mlp.gate_proj.weight",
    ],
)
def test_glm53_flash_full_synthetic_checkpoint_rejects_duplicates(duplicate):
    model, checkpoint = _glm53_flash_full_synthetic_model_and_weights()
    repeated = next(entry for entry in checkpoint if entry[0] == duplicate)
    with pytest.raises(ValueError, match="duplicate"):
        model.load_weights(iter([*checkpoint, repeated]))


def test_glm53_flash_full_synthetic_checkpoint_rejects_unexpected_weights():
    model, checkpoint = _glm53_flash_full_synthetic_model_and_weights()
    checkpoint.append(("layers.5.not_a_parameter", torch.ones(2)))
    with pytest.raises(ValueError, match="unexpected.*layers.5.not_a_parameter"):
        model.load_weights(iter(checkpoint))
