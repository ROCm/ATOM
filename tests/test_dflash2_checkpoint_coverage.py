# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A DFlash2 draft checkpoint must supply every draft-owned parameter.

The loader only warns about a parameter no checkpoint tensor wrote, or a
packed one it wrote only some shards of (`loading_core._report_coverage`);
`DFlash2Proposer.load_weights` refuses it
(`DFlash2Model.check_checkpoint_coverage`), for every shipped profile. Both
take the parameters from `loading_core.unloaded_param_names`.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs
from torch import nn

from atom.spec_decode.dflash2_contract import DFLASH2_PROFILES
from tests.dflash2_profile_fixtures import (
    checkpoint_weight_names,
    load_draft_checkpoint,
    synthetic_draft_checkpoint,
)

PROFILE_IDS = [profile.profile_id for profile in DFLASH2_PROFILES]


@pytest.fixture
def modules():
    with atom_under_stubs() as load:
        yield SimpleNamespace(
            proposer=load("atom.spec_decode.dspark_proposer"),
            dflash2=load("atom.models.dflash2.model"),
            kimi=load("atom.models.kimi_k3_dflash2"),
            loading_core=load("atom.model_loader.loading_core"),
        )


def _profile(profile_id):
    return next(p for p in DFLASH2_PROFILES if p.profile_id == profile_id)


def _model_class(modules, profile):
    module_name, class_name = profile.model_class.rsplit(".", 1)
    module = {
        "atom.models.dflash2.model": modules.dflash2,
        "atom.models.kimi_k3_dflash2": modules.kimi,
    }[module_name]
    return getattr(module, class_name)


def _load(modules, monkeypatch, model, checkpoint, load_dummy=None):
    """`DFlash2Proposer.load_weights` on `model`, its checkpoint `checkpoint`."""
    monkeypatch.setattr(
        modules.proposer.Drafter,
        "load_weights",
        lambda self: load_draft_checkpoint(
            self.model, checkpoint, self.config.load_dummy
        ),
    )
    proposer_class = modules.proposer.DFlash2Proposer
    proposer = proposer_class.__new__(proposer_class)
    proposer.model = model
    proposer.config = SimpleNamespace(load_dummy=load_dummy)
    return proposer.load_weights()


@pytest.mark.parametrize("profile_id", PROFILE_IDS)
def test_full_draft_checkpoint_loads(modules, monkeypatch, profile_id):
    profile = _profile(profile_id)
    model, checkpoint = synthetic_draft_checkpoint(
        _model_class(modules, profile), profile
    )
    # As the draft names them (`DFlash2Model.weights_mapper`).
    assert set(checkpoint_weight_names(profile)) <= {
        {"norm.weight": "final_norm.weight"}.get(name, name) for name, _ in checkpoint
    }
    # The target's embedding and head, which the draft shares, are skipped.
    checkpoint += [
        ("embed_tokens.weight", torch.ones(3, 2)),
        ("lm_head.weight", torch.ones(3, 2)),
    ]

    loaded = _load(modules, monkeypatch, model, checkpoint)

    assert loaded == {name for name, _ in model.named_parameters()}
    assert all(bool(param.all()) for param in model.parameters())


@pytest.mark.parametrize("profile_id", PROFILE_IDS)
def test_draft_checkpoint_missing_a_draft_owned_tensor_is_refused(
    modules, monkeypatch, profile_id
):
    profile = _profile(profile_id)
    model_class = _model_class(modules, profile)
    full_model, checkpoint = synthetic_draft_checkpoint(model_class, profile)
    packed = model_class.packed_modules_mapping
    refused = set()
    for missing_index, (missing_name, _tensor) in enumerate(checkpoint):
        model, fresh = synthetic_draft_checkpoint(model_class, profile)
        without = fresh[:missing_index] + fresh[missing_index + 1 :]
        # The first rule naming the tensor routes it, as the loader picks.
        source = next((key for key in packed if f".{key}." in missing_name), None)
        if source is None:
            parameter = {"norm.weight": "final_norm.weight"}.get(
                missing_name, missing_name
            )
            unloaded = parameter
        else:
            # A dropped shard: the packed parameter loaded its others.
            target, shard_id = packed[source]
            parameter = missing_name.replace(source, target)
            unloaded = f"{parameter} (shard {shard_id} missing)"
        with pytest.raises(ValueError, match=profile_id) as refusal:
            _load(modules, monkeypatch, model, without)
        assert f"first unloaded: {unloaded}" in str(refusal.value)
        refused.add(parameter)
    # Every draft parameter, a packed one for each of its shards.
    assert refused == {name for name, _ in full_model.named_parameters()}


@pytest.mark.parametrize("profile_id", PROFILE_IDS)
def test_draft_checkpoint_missing_only_k_proj_is_refused(
    modules, monkeypatch, profile_id
):
    """#4861: the loader counted a packed parameter loaded once any shard was,
    so a draft without one layer's ``k_proj`` (GQA) or ``kv_a_proj_with_mqa``
    (MLA) loaded and served from the uninitialized k rows."""
    profile = _profile(profile_id)
    model, checkpoint = synthetic_draft_checkpoint(
        _model_class(modules, profile), profile
    )
    if profile.mla_geometry is None:
        missing, parameter, shard = "k_proj", "qkv_proj", "k"
    else:
        missing, parameter, shard = "kv_a_proj_with_mqa", "fused_qkv_a_proj", 1
    dropped = f"layers.0.self_attn.{missing}.weight"
    without = [(name, tensor) for name, tensor in checkpoint if name != dropped]
    assert len(without) == len(checkpoint) - 1

    with pytest.raises(ValueError) as refusal:
        _load(modules, monkeypatch, model, without)

    assert str(refusal.value).endswith(
        f"first unloaded: layers.0.self_attn.{parameter}.weight "
        f"(shard {shard} missing)"
    )


def test_load_dummy_reads_no_checkpoint_and_is_not_refused(modules, monkeypatch):
    profile = _profile("qwen38")
    model, _checkpoint = synthetic_draft_checkpoint(
        _model_class(modules, profile), profile
    )

    assert _load(modules, monkeypatch, model, [], load_dummy="random") == set()


def test_shared_and_post_load_parameters_are_not_the_checkpoints(modules):
    profile = _profile("glm53")
    model, checkpoint = synthetic_draft_checkpoint(
        _model_class(modules, profile), profile
    )
    loaded = load_draft_checkpoint(model, checkpoint)
    # Bound from the target by `share_with_target`, or derived after the load.
    model.embed_tokens = nn.Embedding(3, 2)
    model.lm_head = nn.Linear(2, 3, bias=False)
    model.fc.weight_shuffled = nn.Parameter(torch.zeros(2))
    param_names = [name for name, _ in model.named_parameters()]

    model.check_checkpoint_coverage(param_names, loaded)

    del model.fc.weight_shuffled
    model.fc.weight_scale = nn.Parameter(torch.zeros(2))
    with pytest.raises(ValueError, match="fc.weight_scale"):
        model.check_checkpoint_coverage(
            [name for name, _ in model.named_parameters()], loaded
        )


@pytest.mark.parametrize("profile_id", PROFILE_IDS)
def test_refusal_names_the_parameters_the_loader_warns_about(
    modules, monkeypatch, profile_id
):
    """One coverage check: the names `_report_coverage` warns about during the
    load are `unloaded_param_names`'s, and those are what the DFlash2 draft
    refuses, the post-load exemption included."""
    profile = _profile(profile_id)
    model, checkpoint = synthetic_draft_checkpoint(
        _model_class(modules, profile), profile
    )
    # One draft-owned parameter goes unloaded; a post-load one is exempt.
    dropped = "hidden_norm.weight"
    model.fc.weight_shuffled = nn.Parameter(torch.zeros(2))
    param_names = [name for name, _ in model.named_parameters()]
    warnings = []
    monkeypatch.setattr(
        modules.loading_core.logger,
        "warning",
        lambda message, *args: warnings.append((message, args)),
    )

    loaded = load_draft_checkpoint(
        model, [(name, tensor) for name, tensor in checkpoint if name != dropped]
    )

    unloaded = modules.loading_core.unloaded_param_names(param_names, loaded)
    assert unloaded == [dropped]
    (coverage_args,) = [
        args
        for message, args in warnings
        if message.startswith("load_model: %d/%d model parameters")
    ]
    assert coverage_args[-1] == unloaded
    with pytest.raises(ValueError) as refusal:
        model.check_checkpoint_coverage(param_names, loaded)
    assert f"first unloaded: {', '.join(unloaded)}" in str(refusal.value)
