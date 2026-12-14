# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A weight sync in the checkpoint's own format (`atom.rollout.checkpoint_sync`).

The property: a model loaded from checkpoint A and then synced with checkpoint
B holds, bit for bit, what a fresh load of B holds -- post-load processing
included. The toy model declares the kinds of rules DSV4 does (a prefix mapper,
a substring map for scale names, packed projections, per-expert MoE weights, a
parameter packed at load, an MTP block the target drops) and post-processes
like it (shuffles in place, rewraps parameters, packs), and both the load and
the sync go through the real rewriter and dispatcher, on CPU.
"""

import os
from types import SimpleNamespace
from typing import ClassVar

import pytest
import safetensors.torch
import torch
from torch import nn

from atom.model_loader.loading_core import load_weights_into_model
from atom.model_loader.weight_iterator import safetensors_weights_iterator
from atom.rollout.checkpoint_sync import (
    CheckpointFormatSync,
    CheckpointTensor,
    checkpoint_tensors,
    unsupported_layouts,
)
from atom.rollout.weight_updater import WeightUpdaterMixin

H, I, E = 4, 2, 2
FP8 = torch.float8_e4m3fn
HF_CONFIG = SimpleNamespace(num_hidden_layers=1, n_routed_experts=E)


def default_weight_loader(param, loaded_weight):
    param.data.copy_(loaded_weight)


def shuffle(w: torch.Tensor) -> torch.Tensor:
    """Stands in for aiter's preshuffle: a layout change, not a value change."""
    return w.view(torch.uint8).roll(1, dims=-1).view(w.dtype)


def pack(fn: torch.Tensor) -> torch.Tensor:
    """Stands in for `aiter.mhc_shuffle_fn`: a different dtype than stored."""
    return (fn * 16).round().to(torch.int32)


# ── the toy model ─────────────────────────────────────────────────────────


class _Layer(nn.Module):
    def __init__(self, log):
        super().__init__()
        self._log = log

    def finish_weight_sync(self):
        self._log.append(type(self).__name__)


class PackedLinear(_Layer):
    """`wq_a` and `wkv` stacked into one FP8 weight, like `wqkv_a`."""

    def __init__(self, log):
        super().__init__(log)
        self.weight = nn.Parameter(
            torch.zeros(2 * H, H, dtype=FP8), requires_grad=False
        )
        self.weight_scale = nn.Parameter(torch.zeros(2, 1), requires_grad=False)
        self.weight.weight_loader = self.weight_loader
        self.weight_scale.weight_loader = self.weight_loader

    def weight_loader(self, param, loaded, shard_id):
        rows = param.shape[0] // 2
        param.data[shard_id * rows : (shard_id + 1) * rows].copy_(loaded)

    def process_weights_after_loading(self):
        self.weight.data.copy_(shuffle(self.weight.data))

    def weight_sync_unsupported(self):
        return None

    def finish_weight_sync(self):
        super().finish_weight_sync()
        self.weight.data.copy_(shuffle(self.weight.data))


class Experts(_Layer):
    """Per-expert FP8 weights; post-processing rewraps them, like
    `Fp8MoEMethod`, so the rewrapped parameters lose their loader."""

    def __init__(self, log):
        super().__init__(log)
        self.w13_weight = nn.Parameter(
            torch.zeros(E, 2 * I, H, dtype=FP8), requires_grad=False
        )
        self.w2_weight = nn.Parameter(
            torch.zeros(E, H, I, dtype=FP8), requires_grad=False
        )
        self.w13_weight_scale = nn.Parameter(torch.zeros(E, 2, 1), requires_grad=False)
        self.w2_weight_scale = nn.Parameter(torch.zeros(E, 1, 1), requires_grad=False)
        for param in self.parameters(recurse=False):
            param.weight_loader = self.weight_loader
        self.prepared = 0

    def weight_loader(self, param, loaded, weight_name, shard_id, expert_id):
        if shard_id == "w2":
            param.data[expert_id].copy_(loaded)
            return
        rows = param.shape[1] // 2
        half = 0 if shard_id == "w1" else 1
        param.data[expert_id, half * rows : (half + 1) * rows].copy_(loaded)

    def process_weights_after_loading(self):
        self.w13_weight = nn.Parameter(
            shuffle(self.w13_weight.data), requires_grad=False
        )
        self.w2_weight = nn.Parameter(shuffle(self.w2_weight.data), requires_grad=False)

    def weight_sync_unsupported(self):
        return None

    def prepare_weight_sync(self):
        self.prepared += 1
        for param in self.parameters(recurse=False):
            if not hasattr(param, "weight_loader"):
                param.weight_loader = self.weight_loader

    def finish_weight_sync(self):
        super().finish_weight_sync()
        self.w13_weight.data.copy_(shuffle(self.w13_weight.data))
        self.w2_weight.data.copy_(shuffle(self.w2_weight.data))


class Block(nn.Module):
    """Holds `hc_attn_fn`, stored FP32 and packed to int32 at load."""

    def __init__(self, log):
        super().__init__()
        self.attn = nn.Module()
        self.attn.wqkv_a = PackedLinear(log)
        self.ffn = nn.Module()
        self.ffn.experts = Experts(log)
        self.hc_attn_fn = nn.Parameter(torch.zeros(H), requires_grad=False)

    def process_weights_after_loading(self):
        self.hc_attn_fn.data = pack(self.hc_attn_fn.data)

    def weight_sync_unsupported(self):
        return None

    def sync_weight(self, param_name, tensor, shard_id=None):
        if param_name != "hc_attn_fn" or self.hc_attn_fn.dtype != torch.int32:
            return False
        self.hc_attn_fn.data.copy_(pack(tensor))
        return True


class Toy(nn.Module):
    hf_to_atom_mapper: ClassVar = {"embed.": "model.embed.", "layers.": "model.layers."}
    weights_mapping: ClassVar = {".scale": ".weight_scale"}
    packed_modules_mapping: ClassVar = {"wq_a": ("wqkv_a", 0), "wkv": ("wqkv_a", 1)}

    def __init__(self):
        super().__init__()
        self.finished: list[str] = []
        self.model = nn.Module()
        self.model.embed = nn.Module()
        self.model.embed.weight = nn.Parameter(torch.zeros(8, H), requires_grad=False)
        self.model.layers = nn.ModuleList([Block(self.finished)])

    def get_expert_mapping(self):
        return [
            (
                "experts.w2_" if shard == "w2" else "experts.w13_",
                f"experts.{e}.{shard}.",
                e,
                shard,
            )
            for e in range(E)
            for shard in ("w1", "w2", "w3")
        ]


def checkpoint(seed: int) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)

    def fp8(*shape):
        return torch.randn(*shape, generator=g).to(FP8)

    def scale(*shape):
        # Powers of two, like the ue8m0 block scales.
        return torch.exp2(torch.randint(-4, 4, shape, generator=g).float())

    tensors = {
        "embed.weight": torch.randn(8, H, generator=g),
        "layers.0.hc_attn_fn": torch.randn(H, generator=g),
        "layers.0.attn.wq_a.weight": fp8(H, H),
        "layers.0.attn.wq_a.scale": scale(1, 1),
        "layers.0.attn.wkv.weight": fp8(H, H),
        "layers.0.attn.wkv.scale": scale(1, 1),
        # The target model drops it, so neither the load nor a sync needs it.
        "mtp.0.norm.weight": torch.randn(H, generator=g),
    }
    for e in range(E):
        for shard, shape in (("w1", (I, H)), ("w3", (I, H)), ("w2", (H, I))):
            tensors[f"layers.0.ffn.experts.{e}.{shard}.weight"] = fp8(*shape)
            tensors[f"layers.0.ffn.experts.{e}.{shard}.scale"] = scale(1, 1)
    return tensors


# ── harness ───────────────────────────────────────────────────────────────


def save(tensors, directory) -> str:
    os.makedirs(directory, exist_ok=True)
    safetensors.torch.save_file(tensors, os.path.join(directory, "model.safetensors"))
    return directory


def post_process(model):
    for module in list(model.modules()):
        process = getattr(module, "process_weights_after_loading", None)
        if callable(process):
            process()


def loaded(path, monkeypatch) -> Toy:
    """A model as the engine serves it: loaded from *path*, then post-processed."""
    monkeypatch.setenv("ATOM_LOADER_NUM_THREADS", "1")
    model = Toy()
    load_weights_into_model(
        model=model,
        model_name_or_path=path,
        hf_config=HF_CONFIG,
        default_weight_loader=default_weight_loader,
        fuse_shared_expert=lambda *_: False,
        is_rank0=lambda: True,
        weights_iterator=safetensors_weights_iterator,
    )
    post_process(model)
    return model


def sync_of(model, stored, fence=lambda param: None) -> CheckpointFormatSync:
    return CheckpointFormatSync(
        model,
        HF_CONFIG,
        stored,
        default_weight_loader=default_weight_loader,
        fuse_shared_expert=lambda *_: False,
        fence=fence,
        param_to_module={
            f"{mod_name}.{name}" if mod_name else name: (module, name, param)
            for mod_name, module in model.named_modules()
            for name, param in module.named_parameters(recurse=False)
        },
    )


def state(model) -> dict[str, torch.Tensor]:
    return {
        name: (p.detach().view(torch.uint8) if p.dtype == FP8 else p.detach()).clone()
        for name, p in model.named_parameters()
    }


def assert_same_state(actual, expected):
    a, b = state(actual), state(expected)
    assert a.keys() == b.keys()
    for name in a:
        assert a[name].dtype == b[name].dtype, name
        assert torch.equal(a[name], b[name]), name


@pytest.fixture
def two_checkpoints(tmp_path):
    a, b = checkpoint(0), checkpoint(1)
    return a, save(a, str(tmp_path / "a")), b, save(b, str(tmp_path / "b"))


# ── the property ──────────────────────────────────────────────────────────


def test_a_synced_model_is_bitwise_a_fresh_load_of_the_new_weights(
    two_checkpoints, monkeypatch
):
    _, path_a, b, path_b = two_checkpoints
    model = loaded(path_a, monkeypatch)
    assert not unsupported_layouts(model)

    sync = sync_of(model, checkpoint_tensors(path_a))
    for name, tensor in b.items():
        sync.apply(name, tensor)
    assert sync.finish() == 2  # the packed linear and the experts

    assert_same_state(model, loaded(path_b, monkeypatch))


def test_the_buckets_may_split_and_order_the_tensors_any_way(
    two_checkpoints, monkeypatch
):
    _, path_a, b, path_b = two_checkpoints
    model = loaded(path_a, monkeypatch)
    sync = sync_of(model, checkpoint_tensors(path_a))
    for name in sorted(b, reverse=True):
        sync.apply(name, b[name])
    sync.finish()
    assert_same_state(model, loaded(path_b, monkeypatch))


def test_resyncing_the_loaded_weights_changes_nothing(two_checkpoints, monkeypatch):
    """Step 0 of the plan's check: the trainer's first sync carries the
    checkpoint the rollout already serves."""
    a, path_a, _, _ = two_checkpoints
    model = loaded(path_a, monkeypatch)
    sync = sync_of(model, checkpoint_tensors(path_a))
    for name, tensor in a.items():
        sync.apply(name, tensor)
    sync.finish()
    assert_same_state(model, loaded(path_a, monkeypatch))


# ── what it refuses ───────────────────────────────────────────────────────


@pytest.fixture
def synced(two_checkpoints, monkeypatch):
    _, path_a, b, _ = two_checkpoints
    model = loaded(path_a, monkeypatch)
    return model, sync_of(model, checkpoint_tensors(path_a)), b


def test_a_name_the_checkpoint_does_not_store_is_refused(synced):
    _, sync, _ = synced
    with pytest.raises(KeyError, match="not a tensor of the checkpoint"):
        sync.apply("layers.0.attn.wq_a.weight_scale_inv", torch.ones(1, 1))


def test_a_tensor_sent_twice_is_refused(synced):
    _, sync, b = synced
    sync.apply("embed.weight", b["embed.weight"])
    with pytest.raises(ValueError, match="arrived twice"):
        sync.apply("embed.weight", b["embed.weight"])


@pytest.mark.parametrize(
    "name, tensor",
    [
        # BF16 where the checkpoint stores FP8: a copy would cast, not quantize.
        ("layers.0.attn.wq_a.weight", torch.zeros(H, H, dtype=torch.bfloat16)),
        ("layers.0.attn.wq_a.scale", torch.ones(1, 2)),
    ],
)
def test_a_dtype_or_shape_the_checkpoint_does_not_store_is_refused(
    synced, name, tensor
):
    model, sync, _ = synced
    before = state(model)
    with pytest.raises(ValueError, match="the checkpoint stores"):
        sync.apply(name, tensor)
    after = state(model)
    assert all(torch.equal(before[n], after[n]) for n in before)


def test_a_sync_missing_a_tensor_the_load_read_does_not_finish(synced):
    model, sync, b = synced
    for name, tensor in b.items():
        if name not in ("layers.0.ffn.experts.1.w2.scale", "mtp.0.norm.weight"):
            sync.apply(name, tensor)
    model.finished.clear()
    with pytest.raises(RuntimeError, match="layers.0.ffn.experts.1.w2.scale"):
        sync.finish()
    assert model.finished == []  # nothing re-derived from half-old weights


def test_a_name_that_maps_to_no_parameter_is_refused(two_checkpoints, monkeypatch):
    _, path_a, _, _ = two_checkpoints
    model = loaded(path_a, monkeypatch)
    stored = dict(checkpoint_tensors(path_a))
    stored["layers.0.attn.wo.weight"] = CheckpointTensor(FP8, (H, H))
    sync = sync_of(model, stored)
    with pytest.raises(KeyError, match="no parameter"):
        sync.apply("layers.0.attn.wo.weight", torch.zeros(H, H, dtype=FP8))


class _Unsaid(nn.Module):
    def process_weights_after_loading(self):
        pass


class _Refuses(nn.Module):
    def process_weights_after_loading(self):
        pass

    def weight_sync_unsupported(self):
        return "padded at load"


@pytest.mark.parametrize(
    "layer, reason",
    [(_Unsaid(), "does not say whether"), (_Refuses(), "padded at load")],
)
def test_a_layout_it_cannot_restore_is_refused_before_anything_is_written(
    two_checkpoints, monkeypatch, layer, reason
):
    _, path_a, _, _ = two_checkpoints
    model = loaded(path_a, monkeypatch)
    model.model.layers[0].extra = layer
    before = state(model)
    with pytest.raises(NotImplementedError, match=reason):
        sync_of(model, checkpoint_tensors(path_a))
    assert model.model.layers[0].ffn.experts.prepared == 0  # not even prepared
    after = state(model)
    assert all(torch.equal(before[n], after[n]) for n in before)


# ── order and fencing ─────────────────────────────────────────────────────


def test_children_finish_before_their_parents(synced):
    model, sync, b = synced
    # The Block re-derives nothing itself; give it a finish to see the order.
    model.model.layers[0].finish_weight_sync = lambda: model.finished.append("Block")
    for name, tensor in b.items():
        sync.apply(name, tensor)
    sync.finish()
    assert model.finished.index("PackedLinear") < model.finished.index("Block")
    assert model.finished.index("Experts") < model.finished.index("Block")


def test_a_layer_nothing_was_written_to_is_left_alone(two_checkpoints, monkeypatch):
    """Re-deriving from unwritten weights would shuffle them a second time."""
    _, path_a, b, _ = two_checkpoints
    model = loaded(path_a, monkeypatch)
    attn_only = {
        name: spec
        for name, spec in checkpoint_tensors(path_a).items()
        if ".attn." in name
    }
    experts = model.model.layers[0].ffn.experts
    before = experts.w13_weight.detach().view(torch.uint8).clone()
    sync = sync_of(model, attn_only)
    for name in attn_only:
        sync.apply(name, b[name])
    assert sync.finish() == 1
    assert model.finished == ["PackedLinear"]
    assert torch.equal(experts.w13_weight.detach().view(torch.uint8), before)


def test_every_write_waits_on_the_fence_first(two_checkpoints, monkeypatch):
    _, path_a, b, _ = two_checkpoints
    model = loaded(path_a, monkeypatch)
    hc = model.model.layers[0].hc_attn_fn
    fenced = []
    sync = sync_of(model, checkpoint_tensors(path_a), fence=fenced.append)
    sync.apply("layers.0.hc_attn_fn", b["layers.0.hc_attn_fn"])
    assert fenced == [hc]
    sync.apply(
        "layers.0.ffn.experts.0.w1.weight", b["layers.0.ffn.experts.0.w1.weight"]
    )
    assert fenced[-1] is model.model.layers[0].ffn.experts.w13_weight


def test_the_packed_param_is_repacked_not_cast(synced):
    model, sync, b = synced
    sync.apply("layers.0.hc_attn_fn", b["layers.0.hc_attn_fn"])
    hc = model.model.layers[0].hc_attn_fn
    assert hc.dtype == torch.int32
    assert torch.equal(hc.data, pack(b["layers.0.hc_attn_fn"]))


def test_prepare_gives_the_rewrapped_params_their_loader_back(synced):
    model, _, _ = synced
    experts = model.model.layers[0].ffn.experts
    assert experts.prepared == 1
    assert experts.w13_weight.weight_loader == experts.weight_loader


# ── the runner side ───────────────────────────────────────────────────────


class _Recorder:
    def __init__(self):
        self.applied = []
        self.finished = 0

    def apply(self, name, tensor):
        self.applied.append((name, tensor.dtype, tuple(tensor.shape), tensor.clone()))

    def finish(self):
        self.finished += 1
        return 1


class _Runner(WeightUpdaterMixin):
    device = torch.device("cpu")
    label = "test"
    rank = 0
    world_size = 1

    def __init__(self, buffer, recorder):
        self._ipc_buffer = buffer
        self._checkpoint_sync = recorder
        self.kv_cleared = 0

    def clear_kv_cache(self):
        self.kv_cleared += 1


def _bucket(tensors):
    """The sender's packing: raw bytes back to back, 4-byte aligned."""
    meta, chunks, offset = {}, [], 0
    for name, t in tensors.items():
        raw = t.contiguous().view(torch.uint8).flatten()
        pad = (-offset) % 4
        chunks.append(torch.zeros(pad, dtype=torch.uint8))
        offset += pad
        meta[name] = {
            "dtype": str(t.dtype),
            "shape": list(t.shape),
            "offset": offset,
            "nbytes": raw.numel(),
        }
        chunks.append(raw)
        offset += raw.numel()
    return torch.cat(chunks), meta


def test_the_runner_hands_each_bucket_tensor_to_the_sync_as_sent():
    tensors = {
        "a.weight": torch.randn(3, 5).to(FP8),
        "a.scale": torch.tensor([[0.5]]),
    }
    buffer, meta = _bucket(tensors)
    recorder = _Recorder()
    runner = _Runner(buffer, recorder)

    assert (
        runner.update_weights_from_ipc(
            None, meta, is_last=False, checkpoint_format=True
        )
        == 2
    )
    assert runner._ipc_buffer is buffer  # kept open across buckets
    assert recorder.finished == 0 and runner.kv_cleared == 0
    for (name, dtype, shape, value), (want_name, want) in zip(
        recorder.applied, tensors.items()
    ):
        assert (name, dtype, shape) == (want_name, want.dtype, tuple(want.shape))
        assert torch.equal(value.view(torch.uint8), want.view(torch.uint8))


def test_the_last_bucket_finishes_the_sync_and_releases_the_buffer():
    buffer, meta = _bucket({"a.scale": torch.tensor([[0.5]])})
    recorder = _Recorder()
    runner = _Runner(buffer, recorder)
    runner.update_weights_from_ipc(None, meta, is_last=True, checkpoint_format=True)
    assert recorder.finished == 1
    assert runner._checkpoint_sync is None
    assert runner._ipc_buffer is None
    assert runner.kv_cleared == 1


def test_a_failed_bucket_abandons_the_sync():
    class _Fails(_Recorder):
        def apply(self, name, tensor):
            raise KeyError(name)

    buffer, meta = _bucket({"a.scale": torch.tensor([[0.5]])})
    runner = _Runner(buffer, _Fails())
    runner._packed_weight_accum = {}
    runner._expert_relayout_pending = {}
    with pytest.raises(KeyError):
        runner.update_weights_from_ipc(
            None, meta, is_last=False, checkpoint_format=True
        )
    assert runner._checkpoint_sync is None
    assert runner._ipc_buffer is None


def test_prepare_leaves_a_shared_routing_bias_on_its_own_loader():
    """FusedMoE also holds the gate's e_score_correction_bias (assigning a
    Parameter to a module attribute registers it there): prepare must not hand
    it the expert loader, or the sync's loader(param, tensor) for gate.bias
    reaches the expert loader with no shard id (DSV4-Flash layer 3+)."""
    pytest.importorskip("aiter", reason="atom.model_ops.moe imports AITER")
    from atom.model_ops.moe import FusedMoE

    class _Stub(nn.Module):
        def weight_loader(self, *args):
            raise AssertionError("not for the routing bias")

    stub = _Stub()
    stub.w13_weight = nn.Parameter(torch.zeros(2, 2), requires_grad=False)
    stub.w2_weight_scale = nn.Parameter(torch.zeros(2), requires_grad=False)
    stub.e_score_correction_bias = nn.Parameter(torch.zeros(2), requires_grad=False)

    FusedMoE.prepare_weight_sync(stub)

    assert stub.w13_weight.weight_loader == stub.weight_loader
    assert stub.w2_weight_scale.weight_loader == stub.weight_loader
    assert not hasattr(stub.e_score_correction_bias, "weight_loader")
