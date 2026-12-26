# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The co-trained Qwen3 DSpark draft round-trips into ATOM's serving model.

The trainable module (`atomrl.models.qwen3_dspark.Qwen3DSparkModel`) and the
serving one (`atom.models.qwen3_dspark.Qwen3DSpark`) are separate
implementations, so nothing but this test ties the trainer's export
(`DraftTrainer.iter_export_parameters`, the names and tensors the draft weight
sync sends) to what ATOM loads. Strict both ways: every exported tensor lands
in an ATOM parameter of its shape, every ATOM parameter is written, and the
values arrive (packed QKV / gate-up included). Run for each confidence-head
configuration the trainer can build, so the serving head follows the config.

CPU only: ATOM's model is built against the AITER / Triton stand-ins
(`tests/aiter_stub.py` at the repository root); its rope and block read, the
only GPU kernels its constructor builds, are stood in by shape.
"""

from __future__ import annotations

import importlib.util
import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from atomrl.draft_trainer import DraftTrainer
from atomrl.models import Qwen3DSparkModel

_REPO_TESTS = Path(__file__).resolve().parents[3] / "tests"

HIDDEN = 32
HEADS = 4
KV_HEADS = 2
HEAD_DIM = 8
FFN = 48
LAYERS = 2
VOCAB = 64
RANK = 4
TAPS = (1, 3)
MAX_MODEL_LEN = 64


def _aiter_stub():
    module = sys.modules.get("aiter_stub")
    if module is None:
        path = _REPO_TESTS / "aiter_stub.py"
        if not path.is_file():
            pytest.skip(f"needs the ATOM repository's {path}")
        spec = importlib.util.spec_from_file_location("aiter_stub", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules["aiter_stub"] = module
        spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def atom():
    try:
        with _aiter_stub().atom_under_stubs() as load:
            yield SimpleNamespace(
                qwen=load("atom.models.qwen3_dspark"),
                gqa=load("atom.models.dspark_gqa"),
                linear=load("atom.model_ops.linear"),
                layernorm=load("atom.model_ops.layernorm"),
                loading_core=load("atom.model_loader.loading_core"),
                staging=load("atom.model_loader.expert_staging"),
            )
    finally:
        # `inspect.getmodule` caches each module's file by name. A stand-in
        # cached while it was in `sys.modules` would be compared against the
        # real module restored after it (on a host with AITER installed, a
        # file-less namespace package), and a later `inspect` walk -- any
        # `torch.library` registration -- would raise on it.
        for name in list(inspect._filesbymodname):
            if name.split(".")[0] in ("aiter", "triton", "flydsl"):
                inspect._filesbymodname.pop(name, None)


def _trained(enable_confidence_head: bool, confidence_head_with_markov: bool):
    torch.manual_seed(0)
    model = Qwen3DSparkModel(
        hidden_dim=HIDDEN,
        vocab_size=VOCAB,
        num_heads=HEADS,
        num_kv_heads=KV_HEADS,
        num_layers=LAYERS,
        target_layer_ids=TAPS,
        block_size=4,
        ffn_dim=FFN,
        head_dim=HEAD_DIM,
        max_position_embeddings=MAX_MODEL_LEN,
        markov_rank=RANK,
        enable_confidence_head=enable_confidence_head,
        confidence_head_with_markov=confidence_head_with_markov,
        mask_token_id=VOCAB - 1,
    )
    # Away from any init value, so a tensor that did not land shows.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_()
    return model


def _hf_config(enable_confidence_head: bool, confidence_head_with_markov: bool):
    """The draft config as `atom.config` normalizes it for serving."""
    return SimpleNamespace(
        architectures=["Qwen3DSparkModel"],
        model_type="qwen3",
        hidden_size=HIDDEN,
        intermediate_size=FFN,
        hidden_act="silu",
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        num_hidden_layers=LAYERS,
        vocab_size=VOCAB,
        rms_norm_eps=1e-6,
        max_position_embeddings=MAX_MODEL_LEN,
        rope_theta=1_000_000.0,
        dspark_target_layer_ids=list(TAPS),
        dspark_noise_token_id=VOCAB - 1,
        dspark_markov_rank=RANK,
        enable_confidence_head=enable_confidence_head,
        confidence_head_with_markov=confidence_head_with_markov,
    )


def _serving(atom, monkeypatch, hf_config, *, confidence_schedule=False):
    group = SimpleNamespace(rank_in_group=0, world_size=1)
    monkeypatch.setattr(atom.linear, "get_tp_group", lambda: group)
    monkeypatch.setattr(
        atom.layernorm, "get_tensor_model_parallel_world_size", lambda: 1
    )
    monkeypatch.setattr(
        atom.gqa,
        "get_rope",
        lambda *a, **k: SimpleNamespace(cos_cache=torch.zeros(MAX_MODEL_LEN, 1)),
    )
    # Pinned host staging and a CUDA event: nothing the load touches.
    monkeypatch.setattr(atom.gqa, "AllocationCap", lambda *a: None)
    monkeypatch.setattr(
        atom.gqa.DSparkGQADraft,
        "_build_block_attn",
        lambda self, atom_config, attn: SimpleNamespace(check_cache=None),
    )
    atom_config = SimpleNamespace(
        hf_config=hf_config,
        max_num_seqs=2,
        max_model_len=MAX_MODEL_LEN,
        dspark=SimpleNamespace(confidence_schedule=confidence_schedule),
    )
    return atom.qwen.Qwen3DSpark(atom_config)


def _strict_copy(param, loaded):
    assert tuple(loaded.shape) == tuple(param.shape), (param.shape, loaded.shape)
    param.data.copy_(loaded)


def _load_export(atom, model, exported):
    """Write ``exported`` into ``model`` through the loader's own rewriter and
    dispatcher (`make_checkpoint_writer`, shared by the checkpoint load and the
    checkpoint-format weight sync). Returns (parameters written, tensors
    dropped)."""
    rewriter, dispatcher = atom.loading_core.make_checkpoint_writer(
        model,
        model.config,
        submit=lambda fn, *args: fn(*args),
        staging_pool=atom.staging.ExpertStagingPool(lambda name: None),
        batching_enabled=False,
        default_weight_loader=_strict_copy,
        fuse_shared_expert=lambda *a: False,
    )
    skipped = []
    for name, tensor in exported:
        target = rewriter.rewrite(name)
        if target is None:
            skipped.append(name)
            continue
        # The live draft sync resolves the trainer's names the same way.
        assert model.normalize_draft_weight_name(name) == target
        dispatcher.dispatch(name, target, tensor)
    assert not skipped, f"the loader skipped exported tensors: {skipped}"
    return dispatcher.loaded_weights_record, dispatcher.dropped_ckpt_keys


_PACKED = {
    ".q_proj.": ".qkv_proj.",
    ".k_proj.": ".qkv_proj.",
    ".v_proj.": ".qkv_proj.",
    ".gate_proj.": ".gate_up_proj.",
    ".up_proj.": ".gate_up_proj.",
}


def _expected(exported):
    """Each ATOM parameter's value from the export: renamed, packed shards
    concatenated in the order the packed linear lays them out."""
    parts: dict[str, list[torch.Tensor]] = {}
    for name, tensor in exported:
        name = (
            "final_norm." + name[len("norm.") :] if name.startswith("norm.") else name
        )
        for shard, packed in _PACKED.items():
            name = name.replace(shard, packed)
        parts.setdefault(name, []).append(tensor)
    return {name: torch.cat(tensors) for name, tensors in parts.items()}


@pytest.mark.parametrize(
    "enable, with_markov",
    [(True, True), (True, False), (False, False)],
    ids=["head_with_markov", "head_without_markov", "no_head"],
)
def test_trainer_export_loads_strictly_into_atom(
    atom, monkeypatch, enable, with_markov
):
    trained = _trained(enable, with_markov)
    exporter = SimpleNamespace(model=trained)
    exported = list(DraftTrainer.iter_export_parameters(exporter, world_size=1))
    assert [name for name, _ in exported] == list(
        DraftTrainer.export_parameter_names(exporter, world_size=1)
    )

    serving = _serving(atom, monkeypatch, _hf_config(enable, with_markov))
    params = dict(serving.named_parameters())
    loaded, dropped = _load_export(atom, serving, exported)

    assert not dropped, f"exported tensors with no ATOM parameter: {dropped}"
    assert loaded == set(
        params
    ), f"ATOM parameters never loaded: {sorted(set(params) - loaded)}"
    expected = _expected(exported)
    assert set(expected) == set(params)
    for name, param in params.items():
        torch.testing.assert_close(
            param.data, expected[name].to(param.dtype), msg=name, rtol=0, atol=0
        )

    # The serving confidence head is the trained one's shape, or absent.
    head = serving.confidence_head
    if not enable:
        assert head is None and trained.confidence_head is None
    else:
        width = HIDDEN + (RANK if with_markov else 0)
        assert tuple(head.proj.weight.shape) == (1, width)
        assert serving.confidence_uses_markov is with_markov


@pytest.mark.parametrize("schedule", [False, True])
@pytest.mark.parametrize("with_markov", [True, False])
def test_confidence_is_computed_only_for_a_confidence_schedule(
    atom, monkeypatch, schedule, with_markov
):
    """Without `confidence_schedule` the proposer drops the confidence, so the
    block does not compute it; with it, the head reads ``W1[x_{k-1}]`` only
    when it was trained with the Markov features."""
    serving = _serving(
        atom,
        monkeypatch,
        _hf_config(True, with_markov),
        confidence_schedule=schedule,
    )
    bs, T = 2, 3
    ids = torch.tensor([[5, 6, 7], [8, 9, 10]])
    serving.lm_head = lambda hidden: torch.zeros(hidden.shape[0], VOCAB)
    serving._sample_block = lambda logits, anchors, greedy: ids
    calls = []

    def confidence(hidden, markov):
        calls.append((tuple(hidden.shape), tuple(markov.shape)))
        return torch.full(hidden.shape[:-1], 0.5)

    serving.confidence_head.forward = confidence

    draft_ids, confidence = serving.head_and_sample(
        torch.zeros(bs * T, HIDDEN), torch.tensor([1, 2]), T
    )

    assert draft_ids is ids
    if not schedule:
        assert confidence is None and not calls
        return
    assert confidence.shape == (bs, T)
    rank = RANK if with_markov else 0
    assert calls == [((bs, T, HIDDEN), (bs, T, rank))]
