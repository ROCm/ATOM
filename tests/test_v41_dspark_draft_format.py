# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The V4.1 DSpark draft takes its linears' format when it is built, on the
GPU-less CI (through `tests/aiter_stub.py`). A config read before the weights
were downloaded does not know it yet (`fp4ptpc_draft` None), so the draft asks
the checkpoint then; a known format asks nothing. A per-channel draft's
context projection quantizes its own input."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs
from safetensors.torch import save_file
from torch import nn


@pytest.fixture(scope="module")
def dspark():
    with atom_under_stubs() as load:
        yield load("atom.models.deepseek_v41.dspark")


@pytest.fixture(scope="module")
def layers(dspark):
    import sys

    return sys.modules["atom.models.deepseek_v41.layers"]


def _build(dspark, monkeypatch, fp4ptpc_draft, **engine):
    """Build the draft with its layers stubbed out; its config, and the
    config stage 0 (which builds `main_proj`) is given."""
    from atom.config import DSparkConfig

    args = SimpleNamespace(
        num_nextn_predict_layers=1,
        dspark_block_size=5,
        sliding_window=128,
        vocab_size=128,
        dspark_n_routed_experts=2,
        dspark_num_experts_per_tok=1,
        num_hidden_layers=0,
        max_position_embeddings=512,
        qk_rope_head_dim=64,
        rope_theta=10000,
        fp4ptpc=True,
        fp4ptpc_draft=fp4ptpc_draft,
    )
    seen = []
    monkeypatch.setattr(
        dspark, "make_v4_quant_config", lambda draft, *a, **kw: seen.append(draft)
    )
    monkeypatch.setattr(
        dspark, "build_attention_topology", lambda *a: [SimpleNamespace(layer_id=40)]
    )
    # An FP4PTPC draft is refused unless its routed experts are converted.
    monkeypatch.setattr(dspark, "routed_experts_are_ptpc", lambda *a: True)
    stages = {}

    def block(config, spec, stage, **kw):
        stages[stage] = config
        return nn.Identity()

    monkeypatch.setattr(dspark, "DraftBlock", block)
    monkeypatch.setattr(dspark, "RotaryEmbedding", lambda *a, **kw: nn.Identity())
    config = SimpleNamespace(
        hf_config=args, dspark=DSparkConfig(), max_num_seqs=4, **engine
    )
    dspark.DeepseekV41DSpark(config)
    assert stages[0] is seen[0]
    return args, stages[0]


@pytest.mark.parametrize("known", [False, True])
def test_a_known_format_asks_no_checkpoint(dspark, monkeypatch, known):
    # This engine config names no checkpoint (`model`), as test builds do.
    _, draft = _build(dspark, monkeypatch, known)
    assert draft.fp4ptpc is known


@pytest.mark.parametrize("scale, converted", [("scale", False), ("weight_scale", True)])
def test_a_deferred_format_is_read_from_the_downloaded_checkpoint(
    dspark, monkeypatch, tmp_path, scale, converted
):
    save_file(
        {f"mtp.0.attn.wkv.{scale}": torch.ones(1, 1)}, tmp_path / "shard0.safetensors"
    )
    args, draft = _build(dspark, monkeypatch, None, model=str(tmp_path))
    assert draft.fp4ptpc is converted
    # Recorded, so later readers of the config need not ask again.
    assert args.fp4ptpc_draft is converted


@pytest.mark.parametrize("converted", [False, True])
def test_main_proj_follows_the_drafts_format(dspark, layers, monkeypatch, converted):
    # Stage 0 builds `main_proj` with `converted_linear_config` of its config.
    _, draft = _build(dspark, monkeypatch, converted)
    spec = layers.converted_linear_spec(draft)
    native = layers.converted_linear_spec(SimpleNamespace(fp4ptpc=False))
    per_token = spec.quant_type == layers.QuantType.per_Token
    assert per_token is converted
    assert (spec == native) is not converted


class _Draft:
    """The part of `DeepseekV41DSpark` the context projection reads."""

    def __init__(self, dspark, main_proj):
        self.mtp = [SimpleNamespace(main_proj=main_proj)]
        self.concat_taps = dspark.DeepseekV41DSpark.concat_taps

    def project(self, dspark, taps):
        return dspark.DeepseekV41DSpark._project_taps(self, taps)


def _main_proj(calls, group_rows):
    def main_proj(x, **kw):
        calls.append((x, kw))
        return x

    main_proj.runs_bf16 = False
    main_proj.native_a8_group_rows = group_rows
    return main_proj


def test_a_per_channel_main_proj_takes_the_joined_taps(dspark, monkeypatch):
    def quantize_fp8_taps(taps):
        raise AssertionError("a per-channel main_proj quantizes its own input")

    monkeypatch.setattr(dspark, "quantize_fp8_taps", quantize_fp8_taps)
    calls = []
    taps = [torch.full((4, 8), float(i)) for i in range(3)]
    _Draft(dspark, _main_proj(calls, None)).project(dspark, taps)
    ((x, kw),) = calls
    assert kw == {}
    assert torch.equal(x, torch.cat(taps, dim=-1).unsqueeze(0))


def test_a_group_fp8_main_proj_takes_the_quantized_taps(dspark, monkeypatch):
    rows, scales = torch.zeros(4, 24), torch.ones(4, 1)
    monkeypatch.setattr(dspark, "quantize_fp8_taps", lambda taps: (rows, scales))
    calls = []
    taps = [torch.ones(4, 8) for _ in range(3)]
    _Draft(dspark, _main_proj(calls, 32)).project(dspark, taps)
    ((x, kw),) = calls
    assert torch.equal(x, rows.unsqueeze(0))
    assert torch.equal(kw["x_scale"], scales.unsqueeze(0))


def test_the_draft_loads_with_its_own_routed_experts(dspark):
    # `Drafter.load_weights` reads the draft's checkpoint with this config.
    config = SimpleNamespace(n_routed_experts=384, dspark_n_routed_experts=128)
    loaded = dspark.DeepseekV41DSpark.weight_load_config(None, config)
    assert loaded.n_routed_experts == 128
    assert config.n_routed_experts == 384


@pytest.mark.parametrize("draft_linears_converted", [False, True])
def test_draft_block_stage0_main_proj_uses_converted_linear_config(
    dspark, layers, monkeypatch, draft_linears_converted
):
    captured = []

    def fake_replicated_linear(input_size, output_size, *, quant_config=None, **kw):
        captured.append(quant_config)
        return nn.Identity()

    monkeypatch.setattr(
        dspark.Block, "__init__", lambda self, *a, **kw: nn.Module.__init__(self)
    )
    monkeypatch.setattr(dspark, "draft_eplb_slots", lambda *a, **kw: False)
    monkeypatch.setattr(dspark, "ReplicatedLinear", fake_replicated_linear)
    monkeypatch.setattr(dspark, "RMSNorm", lambda *a, **kw: nn.Identity())
    monkeypatch.setattr(dspark, "DSparkMarkovHead", lambda *a, **kw: nn.Identity())
    monkeypatch.setattr(dspark, "DSparkConfidenceHead", lambda *a, **kw: nn.Identity())

    config = SimpleNamespace(
        hidden_size=64,
        dspark_target_layer_ids=(37, 38, 39),
        rms_norm_eps=1e-6,
        num_nextn_predict_layers=3,
        vocab_size=128,
        dspark_markov_rank=16,
        fp4ptpc=draft_linears_converted,
    )
    spec = SimpleNamespace(layer_id=40)
    dspark.DraftBlock(config, spec, stage=0, prefix="mtp.0", moe_quant_config=None)

    assert len(captured) == 1
    quant_config = captured[0]
    spec_out = quant_config.global_spec
    expected = layers.converted_linear_spec(config)
    native = layers.native_quant_config().global_spec
    assert spec_out == expected
    if draft_linears_converted:
        assert spec_out.quant_type == layers.QuantType.per_Token
        assert spec_out.quant_dtype == layers.dtypes.fp8
        assert spec_out != native
    else:
        assert spec_out == native
        assert spec_out.quant_type == layers.QuantType.per_1x32
        assert spec_out.weight_block_size == (32, 32)


@pytest.mark.parametrize("fused", [True, False])
def test_draft_expert_mapping_covers_a_fused_shared_expert(dspark, fused):
    draft = SimpleNamespace(
        config=SimpleNamespace(dspark_n_routed_experts=128, n_shared_experts=1),
        disable_fused_shared_loading=not fused,
    )
    mapping = dspark.DeepseekV41DSpark.get_expert_mapping(draft)
    expert_ids = {expert_id for _, _, expert_id, _ in mapping}
    assert expert_ids == set(range(129 if fused else 128))
