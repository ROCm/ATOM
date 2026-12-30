# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Draft weight reloads are strict, private, scoped, and in place."""

import contextlib
from multiprocessing import shared_memory
from types import SimpleNamespace
from typing import ClassVar
from unittest import mock

import pytest
import torch
from conftest import atom_config_double
from torch import nn

from atom.rollout.weight_updater import WeightUpdaterMixin
from atom.utils.selector import Family

HIDDEN = 4


def _param(*shape):
    return nn.Parameter(torch.zeros(*shape), requires_grad=False)


def _packed(rows):
    module = nn.Module()
    module.weight = _param(rows, HIDDEN)
    return module


class _ToyQwen3DSpark(nn.Module):
    supports_draft_weight_update = True
    packed_modules_mapping: ClassVar[dict] = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    @staticmethod
    def normalize_draft_weight_name(name: str) -> str:
        return "final_" + name if name.startswith("norm.") else name

    def __init__(self, shared_embed, shared_head):
        super().__init__()
        self.fc = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.hidden_norm = nn.Module()
        self.hidden_norm.weight = _param(HIDDEN)
        layer = nn.Module()
        layer.qkv_proj = _packed(8)
        layer.qkv_proj.weight_loader = self._qkv_loader
        layer.gate_up_proj = _packed(6)
        layer.gate_up_proj.weight_loader = self._gate_up_loader
        layer.down_proj = nn.Linear(3, HIDDEN, bias=False)
        self.layers = nn.ModuleList([layer])
        self.final_norm = nn.Module()
        self.final_norm.weight = _param(HIDDEN)
        self.markov_head = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.confidence_head = nn.Linear(HIDDEN, 1, bias=True)
        self.embed_tokens = shared_embed
        self.lm_head = shared_head

    @staticmethod
    def _qkv_loader(param, loaded, shard):
        rows = {"q": slice(0, 4), "k": slice(4, 6), "v": slice(6, 8)}[shard]
        param.data[rows].copy_(loaded)

    @staticmethod
    def _gate_up_loader(param, loaded, shard):
        param.data[3 * shard : 3 * (shard + 1)].copy_(loaded)


def _models():
    target = nn.Module()
    target.embed_tokens = nn.Embedding(7, HIDDEN)
    target.lm_head = nn.Linear(HIDDEN, 7, bias=False)
    draft = _ToyQwen3DSpark(target.embed_tokens, target.lm_head)
    private = {
        name
        for name, param in draft.named_parameters()
        if param is not target.embed_tokens.weight
        and param is not target.lm_head.weight
    }
    return target, draft, private


class _Runner(WeightUpdaterMixin):
    device = torch.device("cpu")
    label = "test"
    rank = 0
    world_size = 1
    config = atom_config_double()
    attn_family = Family.MHA

    def __init__(self):
        self._init_weight_updater()
        self.model, draft, private = _models()
        self.drafter = SimpleNamespace(
            model=draft, loaded_weight_names=frozenset(private)
        )
        self.kv_cleared = 0

    def clear_kv_cache(self):
        self.kv_cleared += 1


def _checkpoint(fill=2.0):
    return {
        "fc.weight": torch.full((HIDDEN, HIDDEN), fill),
        "hidden_norm.weight": torch.full((HIDDEN,), fill),
        "layers.0.q_proj.weight": torch.full((4, HIDDEN), fill),
        "layers.0.k_proj.weight": torch.full((2, HIDDEN), fill),
        "layers.0.v_proj.weight": torch.full((2, HIDDEN), fill),
        "layers.0.gate_proj.weight": torch.full((3, HIDDEN), fill),
        "layers.0.up_proj.weight": torch.full((3, HIDDEN), fill),
        "layers.0.down_proj.weight": torch.full((HIDDEN, 3), fill),
        "norm.weight": torch.full((HIDDEN,), fill),
        "markov_head.weight": torch.full((HIDDEN, HIDDEN), fill),
        "confidence_head.weight": torch.full((1, HIDDEN), fill),
        "confidence_head.bias": torch.full((1,), fill),
    }


def _staged(checkpoint):
    meta, chunks, offset = {}, [], 0
    for name, tensor in checkpoint.items():
        raw = tensor.contiguous().view(torch.uint8).reshape(-1)
        meta[name] = {
            "shape": tuple(tensor.shape),
            "dtype": str(tensor.dtype),
            "offset": offset,
            "nbytes": raw.numel(),
        }
        chunks.append(raw)
        offset += raw.numel()
    return torch.cat(chunks), meta


@contextlib.contextmanager
def _shm(flat):
    segment = shared_memory.SharedMemory(create=True, size=flat.numel())
    try:
        segment.buf[: flat.numel()] = flat.numpy().tobytes()
        yield segment.name
    finally:
        segment.close()
        segment.unlink()


def test_direct_draft_update_routes_packed_weights_and_preserves_aliases_and_addresses():
    runner = _Runner()
    draft = runner.drafter.model
    policy_before = [p.clone() for p in runner.model.parameters()]
    aliases = (draft.embed_tokens, draft.lm_head)
    addresses = {
        name: (id(param), param.data_ptr()) for name, param in draft.named_parameters()
    }

    assert runner.update_draft_weights(list(_checkpoint().items())) == 12

    assert draft.layers[0].qkv_proj.weight.eq(2).all()
    assert draft.layers[0].gate_up_proj.weight.eq(2).all()
    assert draft.final_norm.weight.eq(2).all()
    assert draft.confidence_head.bias.eq(2).all()
    assert all(a.equal(b) for a, b in zip(runner.model.parameters(), policy_before))
    assert aliases == (runner.model.embed_tokens, runner.model.lm_head)
    assert {
        name: (id(param), param.data_ptr()) for name, param in draft.named_parameters()
    } == addresses
    assert runner.kv_cleared == 1


@pytest.mark.parametrize("path", ["shm", "ipc"])
def test_draft_transport_entry_points_use_the_same_scoped_pipeline(path):
    runner = _Runner()
    flat, meta = _staged(_checkpoint())
    if path == "shm":
        with _shm(flat) as name:
            updated = runner.update_draft_weights_from_shm(
                name, meta, expected_names=list(meta)
            )
    else:
        runner._weight_scope_states["draft"]["ipc_buffer"] = flat
        with mock.patch.object(torch.cuda, "ipc_collect", lambda: None):
            updated = runner.update_draft_weights_from_ipc(
                None, meta, expected_names=list(meta)
            )

    assert updated == 12
    assert runner.drafter.model.final_norm.weight.eq(2).all()
    assert runner._active_sync_scope is None
    assert runner._weight_scope_states["draft"]["ipc_buffer"] is None


@pytest.mark.parametrize("path", ["shm", "ipc"])
def test_draft_transport_requires_a_complete_manifest_before_first_write(path):
    runner = _Runner()
    before = runner.drafter.model.fc.weight.clone()
    flat, meta = _staged({"fc.weight": _checkpoint()["fc.weight"]})
    if path == "shm":
        with _shm(flat) as name, pytest.raises(RuntimeError, match="expected_names"):
            runner.update_draft_weights_from_shm(name, meta, is_last=False)
    else:
        runner._weight_scope_states["draft"]["ipc_buffer"] = flat
        with (
            mock.patch.object(torch.cuda, "ipc_collect", lambda: None),
            pytest.raises(RuntimeError, match="expected_names"),
        ):
            runner.update_draft_weights_from_ipc(None, meta, is_last=False)
    assert runner.drafter.model.fc.weight.equal(before)


def test_packed_draft_shards_can_span_transport_buckets():
    runner = _Runner()
    checkpoint = _checkpoint()
    names = list(checkpoint)
    buckets = [
        {name: checkpoint[name] for name in names[:3]},
        {name: checkpoint[name] for name in names[3:]},
    ]
    for index, bucket in enumerate(buckets):
        flat, meta = _staged(bucket)
        with _shm(flat) as name:
            runner.update_draft_weights_from_shm(
                name,
                meta,
                is_last=index == 1,
                expected_names=names if index == 0 else None,
            )
    assert runner.drafter.model.layers[0].qkv_proj.weight.eq(2).all()
    assert runner.drafter.model.layers[0].gate_up_proj.weight.eq(2).all()


@pytest.mark.parametrize("bad_name", ["embed_tokens.weight", "surprise.weight"])
def test_expected_names_refuse_late_invalid_names_before_first_bucket_writes(bad_name):
    runner = _Runner()
    before = runner.drafter.model.fc.weight.clone()
    checkpoint = _checkpoint()
    first = {"fc.weight": checkpoint["fc.weight"]}
    flat, meta = _staged(first)
    with _shm(flat) as name, pytest.raises(RuntimeError, match="shared|unexpected"):
        runner.update_draft_weights_from_shm(
            name,
            meta,
            is_last=False,
            expected_names=[*checkpoint, bad_name],
        )
    assert runner.drafter.model.fc.weight.equal(before)


@pytest.mark.parametrize("name", ["embed_tokens.weight", "lm_head.weight"])
def test_shared_draft_names_are_refused_before_any_write(name):
    runner = _Runner()
    before = runner.drafter.model.fc.weight.clone()
    incoming = [
        (
            name,
            torch.ones_like(getattr(runner.drafter.model, name.split(".")[0]).weight),
        )
    ]
    incoming.append(("fc.weight", torch.ones_like(before)))

    with pytest.raises(RuntimeError, match="shared"):
        runner.update_draft_weights(incoming)

    assert runner.drafter.model.fc.weight.equal(before)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda weights: weights[:-1], "missing"),
        (lambda weights: weights + [("surprise.weight", torch.ones(1))], "unexpected"),
        (lambda weights: weights + [weights[0]], "sent twice"),
    ],
)
def test_draft_update_rejects_incomplete_unexpected_and_duplicate_names(
    mutate, message
):
    runner = _Runner()
    with pytest.raises(RuntimeError, match=message):
        runner.update_draft_weights(mutate(list(_checkpoint().items())))


def test_draft_update_rejects_overlapping_fused_destination_coverage():
    runner = _Runner()
    weights = list(_checkpoint().items())
    weights.append(("layers.0.qkv_proj.weight", torch.ones(8, HIDDEN)))
    with pytest.raises(RuntimeError, match="packed shard twice"):
        runner.update_draft_weights(weights)


def test_failed_partial_draft_sync_discards_scope_state_for_full_retry():
    runner = _Runner()
    runner._weight_scope_states["policy"]["packed_weight_accum"]["policy"] = object()
    broken = list(_checkpoint().items())
    broken[-1] = ("confidence_head.bias", torch.ones(2))

    with pytest.raises(RuntimeError, match="could not be written"):
        runner.update_draft_weights(broken)

    assert runner._active_sync_scope is None
    assert runner._weight_scope_states["draft"]["sync"] is None
    assert runner._weight_scope_states["draft"]["packed_weight_accum"] == {}
    assert "policy" in runner._weight_scope_states["policy"]["packed_weight_accum"]
    runner.update_draft_weights(list(_checkpoint(3).items()))


def test_draft_sync_cannot_overlap_an_open_policy_sync():
    runner = _Runner()
    runner._apply_named_tensors([])
    with pytest.raises(RuntimeError, match="policy.*in progress"):
        runner.update_draft_weights(list(_checkpoint().items()))


def test_policy_sync_cannot_overlap_an_open_draft_sync():
    runner = _Runner()
    checkpoint = _checkpoint()
    first = {"fc.weight": checkpoint["fc.weight"]}
    flat, meta = _staged(first)
    with _shm(flat) as name:
        runner.update_draft_weights_from_shm(
            name, meta, is_last=False, expected_names=list(checkpoint)
        )
    with pytest.raises(RuntimeError, match="draft.*in progress"):
        runner.update_weights([])


def test_loader_records_fused_destinations_for_the_private_manifest():
    from atom.model_loader.weight_dispatch import WeightDispatcher

    runner = _Runner()
    model = runner.drafter.model
    model.layers[0].qkv_proj.weight.weight_loader = model.layers[
        0
    ].qkv_proj.weight_loader
    model.layers[0].gate_up_proj.weight.weight_loader = model.layers[
        0
    ].gate_up_proj.weight_loader

    class _Staging:
        @staticmethod
        def decline(_):
            return None

    dispatcher = WeightDispatcher(
        model=model,
        params_dict=dict(model.named_parameters()),
        hf_config=SimpleNamespace(),
        prefix="",
        spec_decode=True,
        submit=lambda fn, *args: fn(*args),
        staging_pool=_Staging(),
        batching_enabled=False,
        batching_excluded=None,
        default_weight_loader=lambda param, tensor: param.data.copy_(tensor),
        packed_modules_mapping=model.packed_modules_mapping,
        expert_index={},
        expert_weight_prefixes=(),
        has_expert_mapping=False,
        detect_fused_expert_fn=None,
        get_fused_expert_mapping_fn=None,
        load_fused_expert_weights_fn=None,
    )
    dispatcher.dispatch(
        "layers.0.q_proj.weight",
        "layers.0.q_proj.weight",
        torch.ones(4, HIDDEN),
    )
    dispatcher.dispatch(
        "layers.0.gate_proj.weight",
        "layers.0.gate_proj.weight",
        torch.ones(3, HIDDEN),
    )
    assert dispatcher.loaded_weights_record == {
        "layers.0.qkv_proj.weight",
        "layers.0.gate_up_proj.weight",
    }
    runner.drafter.loaded_weight_names = frozenset(dispatcher.loaded_weights_record)
    assert set(runner._draft_private_manifest()) == dispatcher.loaded_weights_record


def test_wrong_drafter_architecture_is_refused():
    runner = _Runner()
    runner.drafter.model = nn.Linear(2, 2)
    with pytest.raises(RuntimeError, match="Qwen3 DSpark"):
        runner.update_draft_weights([])


def test_shared_unreloadable_embedding_and_head_do_not_block_private_draft_update():
    runner = _Runner()
    for module in (runner.model.embed_tokens, runner.model.lm_head):
        module.weight = nn.Parameter(
            torch.zeros_like(module.weight, dtype=torch.int8), requires_grad=False
        )
        module.quant_type = SimpleNamespace(name="GPTQ")
    runner.drafter.model.embed_tokens = runner.model.embed_tokens
    runner.drafter.model.lm_head = runner.model.lm_head

    runner.update_draft_weights(list(_checkpoint().items()))

    assert runner.drafter.model.fc.weight.eq(2).all()
    assert runner.drafter.model.embed_tokens is runner.model.embed_tokens
    assert runner.drafter.model.lm_head is runner.model.lm_head


def test_private_unreloadable_parameter_refuses_before_any_draft_write():
    runner = _Runner()
    draft = runner.drafter.model
    draft.confidence_head.bias = nn.Parameter(
        torch.zeros(1, dtype=torch.int8), requires_grad=False
    )
    before = draft.fc.weight.clone()

    with pytest.raises(RuntimeError, match="draft parameter.*confidence_head.bias"):
        runner.update_draft_weights(list(_checkpoint().items()))

    assert draft.fc.weight.equal(before)


def test_policy_names_already_in_the_runtime_namespace_are_not_remapped():
    """Checkpoint-to-runtime mappings substitute substrings and are not
    idempotent: a name the runtime already holds must reach its parameter
    as sent instead of being rewritten to ``language_model.language_model...``."""
    runner = _Runner()
    runner.model.weights_mapping = {"lm_head.": "language_model.lm_head."}
    fresh = torch.full_like(runner.model.lm_head.weight, 3.0)

    runner.update_weights([("lm_head.weight", fresh)])

    assert torch.equal(runner.model.lm_head.weight, fresh)
