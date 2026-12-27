# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs
from torch import nn

from tests.dflash2_profile_fixtures import dflash2_profile_configs


def _modules():
    with atom_under_stubs() as load:
        embed_head = load("atom.model_ops.embed_head")
        target = load("atom.plugin.vllm.dflash2_target")
    target._parallel_lm_head_type = lambda: embed_head.ParallelLMHead
    return embed_head, target


def _head(embed_head, rank: int, weights: torch.Tensor):
    head = embed_head.ParallelLMHead.__new__(embed_head.ParallelLMHead)
    nn.Module.__init__(head)
    head.tp_rank = rank
    head.tp_size = 2
    head.num_embeddings = 7
    head.num_embeddings_per_partition = 4
    head.vocab_start_idx = rank * 4
    head.vocab_end_idx = (rank + 1) * 4
    head.weight = nn.Parameter(weights, requires_grad=False)
    head.bias = None
    return head


@pytest.mark.parametrize(
    ("profile_id", "expected"),
    [
        ("qwen38", (5, 19, 33, 47, 61)),
        ("minimax_m31_flash", (5, 16, 26, 37, 47, 58)),
        ("glm53_flash", (5, 14, 24, 33, 42)),
        ("glm53", (5, 19, 33, 47, 61, 75)),
    ],
)
def test_target_profile_is_resolved_from_the_shared_contract(profile_id, expected):
    _, target = _modules()
    draft_config, target_config = dflash2_profile_configs(profile_id)
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=target_config.architectures,
            hf_config=target_config,
        ),
        speculative_config=SimpleNamespace(
            method="dflash",
            draft_model_config=SimpleNamespace(
                architectures=["DFlash2DraftModel"],
                hf_config=draft_config,
            ),
        ),
    )

    profile = target.resolve_dflash2_target_profile(config)

    assert profile.profile_id == profile_id
    assert profile.target_layer_ids == expected


def test_tp2_lm_head_adapter_uses_local_logits_and_rank1_can_win(monkeypatch):
    embed_head, target = _modules()
    monkeypatch.setattr(
        embed_head.tgemm,
        "mm",
        lambda x, weight, bias, out=None: torch.mm(x, weight.t()),
    )
    hidden = torch.tensor([[1.0, 0.0]])
    rank0 = _head(
        embed_head,
        0,
        torch.tensor([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]]),
    )
    rank1 = _head(
        embed_head,
        1,
        torch.tensor([[5.0, 0.0], [9.0, 0.0], [6.0, 0.0], [99.0, 0.0]]),
    )

    local0 = target.DFlash2LMHeadQuantMethod.apply(rank0, hidden)
    local1 = target.DFlash2LMHeadQuantMethod.apply(rank1, hidden)
    global_id = torch.cat((local0, local1[:, :3]), dim=-1).argmax(-1)

    assert global_id.item() == 5
    assert target.DFlash2LMHeadShardIndices(rank0).num_org_vocab_padding == 0
    assert target.DFlash2LMHeadShardIndices(rank1).num_org_vocab_padding == 1


def test_target_interface_rejects_non_parallel_lm_head():
    _, target = _modules()
    wrapper = SimpleNamespace(
        model_arch="Qwen3_5ForConditionalGeneration",
        model=nn.Module(),
        _inner_model_chain=lambda model: [model],
    )
    wrapper.model.lm_head = nn.Linear(2, 4, bias=False)

    with pytest.raises(TypeError, match="ParallelLMHead"):
        target.install_dflash2_lm_head_adapter(wrapper)


def test_target_interface_reuses_eagle3_setup_and_installs_lm_head_adapter(
    monkeypatch,
):
    embed_head, target = _modules()

    head = _head(embed_head, 0, torch.zeros(4, 2))
    model = nn.Module()
    model.lm_head = head
    model.set_aux_hidden_state_layers = lambda layers: None
    model.get_eagle3_aux_hidden_state_layers = lambda: (2, 5, 7)
    enabled = []

    def enable_eagle3(default_layers):
        enabled.append(default_layers)

    wrapper = SimpleNamespace(
        model_arch="Qwen3_5ForConditionalGeneration",
        model=model,
        _inner_model_chain=lambda inner: [inner],
        _enable_eagle3_target_interface=enable_eagle3,
        _expose_spec_decode_attrs=lambda: None,
    )
    profile = SimpleNamespace(target_layer_ids=(5, 19, 33, 47, 61))
    config = SimpleNamespace()
    calls = []
    monkeypatch.setattr(
        target,
        "resolve_dflash2_target_profile",
        lambda observed: calls.append(observed) or profile,
    )

    target.install_dflash2_target_interface(wrapper, config)

    assert calls == [config]
    assert enabled == [(6, 20, 34, 48, 62)]
    assert isinstance(head.quant_method, target.DFlash2LMHeadQuantMethod)
    assert isinstance(head.shard_indices, target.DFlash2LMHeadShardIndices)


def test_text_only_contract_rejects_remote_prefill_media():
    from atom.spec_decode.dflash2_contract import validate_text_only_request

    with pytest.raises(ValueError, match="remote-prefill.*media"):
        validate_text_only_request(
            multimodal_data=None,
            media_on_prefill=True,
        )


@pytest.mark.parametrize(
    ("method", "draft_architecture", "is_dflash2"),
    [
        ("dflash", "DFlash2DraftModel", True),
        ("dflash", "DFlashDraftModel", False),
        ("eagle3", "DFlash2DraftModel", False),
    ],
    ids=["dflash2", "vllm-dflash", "other-method"],
)
def test_the_matcher_claims_only_a_dflash2_draft_under_dflash(
    method, draft_architecture, is_dflash2
):
    """vLLM's own DFlash draft shares ``--method dflash``; the GLM-5.3-Flash
    plugin admits a ``dflash`` draft only through this matcher."""
    from atom.plugin.vllm.dflash2_target import is_dflash2_speculative_config

    speculative_config = SimpleNamespace(
        method=method,
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(architectures=[draft_architecture])
        ),
    )

    assert is_dflash2_speculative_config(speculative_config) is is_dflash2
