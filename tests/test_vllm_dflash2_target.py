# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs
from torch import nn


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


def test_target_interface_reuses_eagle3_setup_and_installs_lm_head_adapter():
    embed_head, target = _modules()

    head = _head(embed_head, 0, torch.zeros(4, 2))
    model = nn.Module()
    model.lm_head = head
    model.set_aux_hidden_state_layers = lambda layers: None
    model.get_eagle3_aux_hidden_state_layers = lambda: (2, 5, 7)
    enabled = []

    def enable_eagle3():
        enabled.append(True)

    wrapper = SimpleNamespace(
        model_arch="Qwen3_5ForConditionalGeneration",
        model=model,
        _inner_model_chain=lambda inner: [inner],
        _enable_eagle3_target_interface=enable_eagle3,
        _expose_spec_decode_attrs=lambda: None,
    )

    target.install_dflash2_target_interface(wrapper)

    # The shared EAGLE3 interface reads the profile's taps from the wrapper's
    # own `Config`, so the installer passes it none.
    assert enabled == [True]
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
def test_the_matcher_does_not_claim_a_config_without_a_draft_model():
    """vLLM's suffix decoding has no draft model (`draft_model_config` is
    None): the matcher, which every plugin run's input processor asks, says no."""
    from atom.plugin.vllm.dflash2_target import is_dflash2_speculative_config

    assert not is_dflash2_speculative_config(
        SimpleNamespace(method="suffix", draft_model_config=None)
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


@pytest.mark.parametrize(
    "method,architectures,expected",
    [
        ("dflash", ["DFlash2DraftModel"], True),
        ("dflash", ("DFlash2DraftModel",), True),
        ("dspark", ["DFlash2DraftModel"], False),
        ("dflash", ["DFlashDraftModel"], False),
        ("dflash", ["DFlash2DraftModel", "Other"], False),
        ("dflash", None, False),
    ],
)
def test_one_rule_names_the_native_dflash2_draft(method, architectures, expected):
    """`SpeculativeConfig` and the vLLM target matcher decide by this rule."""
    from atom.spec_decode.dflash2_contract import is_native_dflash2_draft

    assert is_native_dflash2_draft(method, architectures) is expected
