# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Checkpoint sync must be bitwise equivalent to a fresh, post-processed load,
and refuse a layer whose load-time layout it cannot redo."""

from types import SimpleNamespace
from typing import ClassVar

import pytest
import safetensors.torch
import torch
from aiter_stub import atom_under_stubs, atom_without_aiter
from test_fp8_moe_subblock_tp import _layer as fp8_moe_layer
from torch import nn

from atom.model_engine.collective_rpc import WeightReloadRefused
from atom.model_loader.expert_staging import ExpertStagingPool
from atom.model_loader.loading_core import (
    load_weights_into_model,
    make_checkpoint_writer,
)
from atom.model_loader.weight_iterator import safetensors_weights_iterator, tensor_table
from atom.rollout.checkpoint_sync import CheckpointFormatSync, unsupported_layouts

FP8 = torch.float8_e4m3fn
HF = SimpleNamespace(num_hidden_layers=1, n_routed_experts=2)


def _copy(param, tensor):
    param.data.copy_(tensor)


def _pack(tensor):
    return (tensor * 16).round().int()


def _shuffle(tensor):
    return tensor.view(torch.uint8).roll(1, -1).view(tensor.dtype)


class Toy(nn.Module):
    hf_to_atom_mapper: ClassVar = {"layers.0.": "block."}
    weights_mapping: ClassVar = {".scale": ".weight_scale"}
    packed_modules_mapping: ClassVar = {"q_proj": ("qk", 0), "k_proj": ("qk", 1)}

    def __init__(self):
        super().__init__()
        self.events = []
        self.block = block = nn.Module()
        block.fn = nn.Parameter(torch.zeros(4), requires_grad=False)
        block.sync_weight = self._sync_fn
        block.finish_checkpoint_sync = lambda: self.events.append("parent")
        block.qk = qk = nn.Module()
        qk.weight = nn.Parameter(torch.zeros(8, 4, dtype=FP8), requires_grad=False)
        qk.weight_scale = nn.Parameter(torch.zeros(2, 1), requires_grad=False)
        for param in qk.parameters():
            param.weight_loader = lambda p, t, i: p.data.chunk(2)[i].copy_(t)
        qk.finish_checkpoint_sync = lambda: self._finish(qk.weight, "linear")
        block.experts = experts = nn.Module()
        experts.w13_weight = nn.Parameter(
            torch.zeros(2, 8, 4, dtype=FP8), requires_grad=False
        )
        experts.prepare_checkpoint_sync = self._prepare
        experts.finish_checkpoint_sync = lambda: self._finish(
            experts.w13_weight, "experts"
        )
        self._prepare()

    def get_expert_mapping(self):
        return [
            ("experts.w13_", f"experts.{e}.w{i}.", e, i)
            for e in range(2)
            for i in range(2)
        ]

    def _prepare(self):
        self.block.experts.w13_weight.weight_loader = (
            lambda p, t, name, i, e: p.data[e].chunk(2)[i].copy_(t)
        )

    def _sync_fn(self, name, tensor, shard):
        if name != "fn":
            return False
        self.events.append("pack")
        _copy(self.block.fn, _pack(tensor))
        return True

    def _finish(self, param, label):
        self.events.append(label)
        _copy(param, _shuffle(param.data))


def _load(path, seed):
    gen = torch.Generator().manual_seed(seed)
    tensors = {
        "layers.0.fn": torch.randn(4, generator=gen),
        "mtp.0.weight": torch.ones(1),
    }
    for name in ("q_proj", "k_proj"):
        tensors[f"layers.0.{name}.scale"] = torch.rand(1, 1, generator=gen)
    for name in ["q_proj", "k_proj"] + [
        f"experts.{e}.w{i}" for e in range(2) for i in range(2)
    ]:
        tensors[f"layers.0.{name}.weight"] = torch.randn(4, 4, generator=gen).to(FP8)
    path.mkdir()
    safetensors.torch.save_file(tensors, path / "model.safetensors")
    model = Toy()
    load_weights_into_model(
        model,
        str(path),
        HF,
        default_weight_loader=_copy,
        fuse_shared_expert=lambda *_: False,
        is_rank0=lambda: True,
        weights_iterator=safetensors_weights_iterator,
    )
    b = model.block
    b.fn.data = _pack(b.fn.data)
    b.qk.weight.data = _shuffle(b.qk.weight.data)
    # As in block FP8 MoE, a new Parameter loses the original loader.
    b.experts.w13_weight = nn.Parameter(
        _shuffle(b.experts.w13_weight.data), requires_grad=False
    )
    return model, tensors


def _sync(model, table):
    owners = {}
    for name, param in model.named_parameters():
        parent, _, leaf = name.rpartition(".")
        owners[name] = (model.get_submodule(parent), leaf, param)
    return CheckpointFormatSync(
        model,
        HF,
        table,
        default_weight_loader=_copy,
        fuse_shared_expert=lambda *_: False,
        fence=lambda p: model.events.append("fence"),
        param_to_module=owners,
    )


@pytest.mark.parametrize("seed, reverse", [(0, False), (1, False), (1, True)])
def test_sync_matches_fresh_load(tmp_path, monkeypatch, seed, reverse):
    monkeypatch.setenv("ATOM_LOADER_NUM_THREADS", "1")
    model, _ = _load(tmp_path / "a", 0)
    expected, tensors = _load(tmp_path / "b", seed)
    assert not unsupported_layouts(model)
    sync = _sync(model, tensor_table(str(tmp_path / "a")))
    for name in sorted(tensors, reverse=reverse):
        if not name.startswith("mtp"):
            sync.apply(name, tensors[name])
    assert model.events.count("fence") == len(tensors) - 1
    assert model.events[model.events.index("pack") - 1] == "fence"
    before_finish = len(model.events)
    assert sync.finish() == 3
    assert model.events[before_finish:] == ["fence", "experts", "linear", "parent"]
    for name, p in model.named_parameters():
        assert torch.equal(
            p.view(torch.uint8), expected.get_parameter(name).view(torch.uint8)
        ), name


@pytest.mark.parametrize("send", [False, True])
@pytest.mark.parametrize(
    "key",
    [
        "unused.output_scale",
        "q_proj.output_scale",
        "kv_scale",
        "inv_freq",
        "alias.output_scale",
    ],
)
def test_missing_metadata_is_optional(key, send):
    name = "layers.0." + key
    model = Toy()
    model.weights_mapping = {"alias.output_scale": "alias.unused_scale"}
    sync = _sync(model, {name: ("F32", (1,))})
    if send:
        sync.apply(name, torch.ones(1))
    assert sync.finish() == 0


def test_metadata_its_packed_rule_writes_nowhere_is_optional():
    """A parameter of the very name exists, but the packed rule claims the
    tensor and writes nothing; the dispatcher, not a copy of its routing,
    says where a tensor goes."""
    model = Toy()
    model.block.q_proj = nn.Module()
    model.block.q_proj.output_scale = nn.Parameter(torch.zeros(1), requires_grad=False)
    sync = _sync(model, {"layers.0.q_proj.output_scale": ("F32", (1,))})
    assert sync.finish() == 0


def test_metadata_a_merged_expert_loads_is_required_and_written():
    """`experts.<id>.w2_output_scale` fills one slot of a merged parameter at
    load, so the sync requires it and writes that slot."""
    model = Toy()
    model.hf_to_atom_mapper = {}
    layer = nn.Module()
    model.layers = nn.ModuleList([layer])
    layer.experts = nn.Module()
    scale = nn.Parameter(torch.zeros(2), requires_grad=False)
    scale.weight_loader = lambda p, t, _name, _shard, expert: p.data[expert].copy_(
        t.reshape(())
    )
    layer.experts.w2_output_scale = scale
    key = "layers.0.experts.1.w2_output_scale"
    sync = _sync(model, {key: ("F32", (1,))})
    with pytest.raises(RuntimeError, match="w2_output_scale"):
        sync.finish()
    sync.apply(key, torch.full((1,), 3.0))
    assert sync.finish() == 0 and scale.tolist() == [0.0, 3.0]


def test_a_real_scale_is_not_optional():
    model = Toy()
    model.output_scale = nn.Parameter(torch.zeros(1))
    sync = _sync(model, {"output_scale": ("F32", (1,))})
    with pytest.raises(RuntimeError, match="output_scale"):
        sync.finish()
    sync.apply("output_scale", torch.ones(1))
    assert sync.finish() == 0 and model.output_scale.item() == 1


def _stacked_experts(model):
    model.detect_fused_expert_format = lambda name: name.endswith("fused")
    model.get_fused_expert_mapping = lambda: [("w13_weight", "fused", "w1")]
    model.load_fused_expert_weights = lambda *args: True


def _packed_list_rule(model):
    # Its first shard, block.qk, exists; its second, block.vv, does not.
    model.packed_modules_mapping = {"qkv": ["qk", "vv"]}


def _expert_keeps_its_layer(model):
    # The merged-expert path reads the layer and expert ids from the name.
    model.hf_to_atom_mapper = {"layers.0.fn": "block.fn"}


@pytest.mark.parametrize(
    "name, setup",
    [
        ("layers.0.typo", None),
        ("layers.0.experts.fused", _stacked_experts),
        ("layers.0.q_proj.bias", None),
        ("layers.0.qkv.weight", _packed_list_rule),
        ("layers.0.experts.1.w9", _expert_keeps_its_layer),
    ],
    ids=["generic", "stacked-experts", "packed", "packed-list", "merged-expert"],
)
def test_a_tensor_routed_to_a_missing_parameter_is_refused_up_front(name, setup):
    """A tensor whose route names a parameter the model does not have, on
    each path that names one -- the generic path (a name the model has no
    parameter for, or the experts of a layer stacked into one tensor, which a
    sync offers to no fused-expert loader), a packed rule and one shard of a
    list rule, and a merged expert -- is refused before anything is prepared,
    not after the tensors sent ahead of it were written."""
    model = Toy()
    prepared = []
    model.block.experts.prepare_checkpoint_sync = lambda: prepared.append(True)
    if setup is not None:
        setup(model)
    table = {"layers.0.fn": ("F32", (4,)), name: ("F32", (1,))}
    with pytest.raises(WeightReloadRefused, match=name):
        _sync(model, table)
    assert not prepared and not model.events


def test_a_tensor_the_load_writes_nowhere_is_accepted_and_required():
    """An expert bias the layer does not have: the load writes it nowhere and
    names no parameter for it, so a sync accepts it, writes it nowhere too,
    and still requires it."""
    model = Toy()
    name = "layers.0.experts.0.w0.bias"
    sync = _sync(model, {name: ("F32", (4,))})
    with pytest.raises(RuntimeError, match=name):
        sync.finish()
    sync.apply(name, torch.ones(4))
    assert sync.finish() == 0 and not model.events


def test_route_is_refused_where_a_fused_expert_loader_decides():
    """Only running the model's fused-expert loader tells whether it takes a
    stacked tensor, so a dispatcher holding one does not answer `route`."""
    _, dispatcher = make_checkpoint_writer(
        Toy(),
        HF,
        submit=lambda *args: None,
        staging_pool=ExpertStagingPool(lambda _name: None),
        batching_enabled=False,
        default_weight_loader=_copy,
        fuse_shared_expert=lambda *_: False,
        load_fused_expert_weights_fn=lambda *args: True,
    )
    with pytest.raises(RuntimeError, match="fused-expert loader"):
        dispatcher.route("block.fn")


@pytest.mark.parametrize("shard", ["q_proj", "experts.0.w0"])
def test_output_scale_renamed_to_a_real_shard_scale_is_required(shard):
    model = Toy()
    model.weights_mapping = {".output_scale": ".weight_scale"}
    experts = model.block.experts
    experts.w13_weight_scale = nn.Parameter(torch.zeros(2, 2, 1))
    key = f"layers.0.{shard}.output_scale"
    sync = _sync(model, {key: ("F32", (1, 1))})
    experts.w13_weight_scale.weight_loader = experts.w13_weight.weight_loader
    with pytest.raises(RuntimeError, match="output_scale"):
        sync.finish()
    sync.apply(key, torch.ones(1, 1))
    scale = (
        model.block.qk.weight_scale if shard == "q_proj" else experts.w13_weight_scale
    )
    assert sync.finish() == 2 and scale.flatten()[0].item() == 1


def test_invalid_writes_and_incomplete_sync_cannot_rebuild_layouts():
    model = Toy()
    table = {"layers.0.fn": ("F32", (4,)), "layers.0.q_proj.scale": ("F32", (1, 1))}
    sync = _sync(model, table)
    with pytest.raises(KeyError, match="not a tensor"):
        sync.apply("extra", torch.ones(1))
    for bad in (torch.ones(4, dtype=torch.bfloat16), torch.ones(3)):
        with pytest.raises(ValueError, match="checkpoint stores"):
            sync.apply("layers.0.fn", bad)
    assert not model.events
    sync.apply("layers.0.fn", torch.ones(4))
    with pytest.raises(ValueError, match="twice"):
        sync.apply("layers.0.fn", torch.ones(4))
    with pytest.raises(RuntimeError, match="q_proj.scale"):
        sync.finish()
    assert model.events == ["fence", "pack"]
    sync.apply("layers.0.q_proj.scale", torch.ones(1, 1))
    assert sync.finish() == 2 and "experts" not in model.events


def test_a_finished_sync_takes_no_further_call():
    """A second finish would re-shuffle every layer the first one finished."""
    model = Toy()
    sync = _sync(model, {"layers.0.fn": ("F32", (4,))})
    sync.apply("layers.0.fn", torch.ones(4))
    assert sync.finish() == 1
    events = list(model.events)
    for call in (sync.finish, lambda: sync.apply("layers.0.fn", torch.ones(4))):
        with pytest.raises(RuntimeError, match="already run finish"):
            call()
    assert model.events == events


def test_a_finish_whose_hook_raised_is_not_run_again():
    """Retrying would re-derive the layers the first attempt already did."""
    model = Toy()
    calls = []

    def fail():
        calls.append("parent")
        raise ValueError("no e8m0 form")

    model.block.finish_checkpoint_sync = fail
    sync = _sync(model, {"layers.0.fn": ("F32", (4,))})
    sync.apply("layers.0.fn", torch.ones(4))
    with pytest.raises(ValueError, match="e8m0"):
        sync.finish()
    with pytest.raises(RuntimeError, match="already run finish"):
        sync.finish()
    assert calls == ["parent"]


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_a_write_that_raised_spends_the_sync(error):
    """A write may have landed in part, so the sync can neither go on nor
    count the tensor; an interrupt spends it like an ordinary error."""
    model = Toy()

    def broken(param, tensor, shard):
        raise error("copy failed")

    model.block.qk.weight_scale.weight_loader = broken
    table = {"layers.0.q_proj.scale": ("F32", (1, 1)), "layers.0.fn": ("F32", (4,))}
    sync = _sync(model, table)
    with pytest.raises(error, match="copy failed"):
        sync.apply("layers.0.q_proj.scale", torch.ones(1, 1))
    for call in (lambda: sync.apply("layers.0.fn", torch.ones(4)), sync.finish):
        with pytest.raises(RuntimeError, match="failed while writing"):
            call()
    assert "pack" not in model.events


def test_a_tensor_the_layers_sync_weight_declines_goes_to_the_loader():
    """`sync_weight` writes only what it repacks (DeepSeek-V4's mHC functions);
    a tensor of the same layer it declines (their base and scale) is written
    where the load wrote it."""
    model = Toy()
    model.block.base = nn.Parameter(torch.zeros(3), requires_grad=False)
    sync = _sync(model, {"layers.0.base": ("F32", (3,))})
    sync.apply("layers.0.base", torch.arange(3.0))
    assert model.block.base.tolist() == [0.0, 1.0, 2.0] and "pack" not in model.events


def test_a_dtype_safetensors_has_no_name_for_is_checked_by_shape_alone():
    model = Toy()
    sync = _sync(model, {"layers.0.fn": ("UNNAMED", (4,))})
    with pytest.raises(ValueError, match="checkpoint stores"):
        sync.apply("layers.0.fn", torch.ones(3))
    sync.apply("layers.0.fn", torch.ones(4, dtype=torch.bfloat16))
    assert model.events == ["fence", "pack"]


def test_dsv4_mhc_sync_matches_load_without_replacing_packed_storage(monkeypatch):
    with atom_under_stubs() as load:
        v4 = load("atom.models.deepseek_v4")
        monkeypatch.setenv("ATOM_MHC_USE_BF16", "1")

        def shuffle_fn(tensor):
            assert tensor.is_contiguous() and tensor.dtype == torch.float32
            return (tensor * 16).round().int()

        monkeypatch.setattr(v4.aiter, "mhc_shuffle_fn", shuffle_fn, raising=False)
        new = torch.arange(12, dtype=torch.bfloat16).view(3, 4).T
        for cls, names in (
            (v4.Block, ("hc_attn_fn", "hc_ffn_fn")),
            (v4.DeepseekV4Model, ("hc_head_fn",)),
        ):
            layer = nn.Module()
            # Both post-process at load: without accepting a sync, the default
            # deny would refuse every DeepSeek-V4 model.
            assert cls.checkpoint_sync_refusal(layer) is None
            layer.enable_hc_fn_pack_bf16 = True
            for name in names:
                setattr(
                    layer, name, nn.Parameter(torch.zeros(4, 3), requires_grad=False)
                )
                assert not cls.sync_weight(layer, name, new)
            cls.process_weights_after_loading(layer)
            assert not cls.sync_weight(layer, "other", new)
            for name in names:
                fn = getattr(layer, name)
                ptr = fn.data_ptr()
                assert cls.sync_weight(layer, name, new)
                assert getattr(layer, name).data_ptr() == ptr
                assert torch.equal(fn, shuffle_fn(new.contiguous().float()))


def test_a_layer_that_post_processes_without_saying_is_refused():
    """Default deny: post-processing at load, its own or its quant method's,
    that a layer does not declare a sync can redo. The sync itself refuses
    such a model, before any layer prepares for it."""

    class PostProcesses(nn.Module):
        def process_weights_after_loading(self):
            pass

    class QuantMethod:
        def process_weights_after_loading(self, layer):
            pass

    model = Toy()
    model.own = PostProcesses()
    model.by_method = nn.Module()
    model.by_method.quant_method = QuantMethod()
    reasons = unsupported_layouts(model)
    assert [r.split(":")[0] for r in reasons] == ["own", "by_method"]
    assert all("does not say whether a sync can redo" in r for r in reasons)

    prepared = []
    model.block.experts.prepare_checkpoint_sync = lambda: prepared.append(True)
    with pytest.raises(WeightReloadRefused, match="2 layer"):
        _sync(model, {})
    assert not prepared and not model.events


def test_an_rmsnorm_is_accepted(monkeypatch):
    """Its post-load hook realigns only the activation quant scheme; without
    saying so (`checkpoint_sync_refusal`), the default deny would refuse every
    model."""
    with atom_without_aiter() as load:
        layernorm = load("atom.model_ops.layernorm")
        monkeypatch.setattr(
            layernorm, "get_tensor_model_parallel_world_size", lambda: 1
        )
        assert unsupported_layouts(layernorm.RMSNorm(8)) == []


def _refused(layer, label, reason):
    """Whether `unsupported_layouts` names ``layer`` alone, for ``reason``
    (None: accepts it)."""
    reasons = unsupported_layouts(layer)
    if reason is None:
        return reasons == []
    return (
        len(reasons) == 1
        and reasons[0].startswith(f"{label}: ")
        and (reason in reasons[0])
    )


@pytest.fixture(scope="module")
def linear():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            module=load("atom.model_ops.linear"),
            config=load("atom.config"),
            quant_spec=load("atom.quant_spec"),
        )


def _linear(linear, quant_type=None, dtype=None, *, online=False, **kwargs):
    """A `ReplicatedLinear` built by its own constructor for a ``quant_type``
    ``dtype`` checkpoint weight (BF16 without one)."""
    quant_config = None
    if quant_type is not None:
        quant_config = linear.config.QuantizationConfig()
        quant_config.global_spec = linear.quant_spec.LayerQuantConfig(
            quant_type=getattr(linear.module.QuantType, quant_type),
            quant_dtype=dtype,
        )
        quant_config.online_quant = online
    return linear.module.ReplicatedLinear(
        256, 256, quant_config=quant_config, prefix="proj", **kwargs
    )


@pytest.mark.parametrize(
    "quant_type, dtype, online, reason",
    [
        ("per_1x128", FP8, False, None),
        (None, None, False, None),
        ("per_1x128", FP8, True, "quantized online at load"),
        ("per_Token", FP8, False, "per_Token weights are not restored"),
        ("per_1x128", torch.float8_e4m3fnuz, False, "converted to e4m3fnuz"),
    ],
    ids=["block-fp8", "bf16", "online", "per-token", "e4m3fnuz"],
)
def test_a_linear_is_refused_unless_finish_restores_its_layout(
    linear, quant_type, dtype, online, reason
):
    layer = _linear(linear, quant_type, dtype, online=online)
    assert _refused(layer, "ReplicatedLinear", reason)


def test_a_linear_padded_at_load_is_refused(linear):
    layer = _linear(linear, output_row_alignment=96)
    assert _refused(layer, "ReplicatedLinear", None)
    layer.process_weights_after_loading()
    assert layer.is_output_padded
    assert _refused(layer, "ReplicatedLinear", "output rows were padded at load")


def test_linear_finish_shuffles_only_what_the_load_shuffled(linear, monkeypatch):
    """As at load: a block-FP8 weight is shuffled again, an unquantized one and
    an empty one (a rank holding none of it) are not."""
    monkeypatch.setenv("ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE", "1")
    shuffled = []
    monkeypatch.setattr(
        linear.module, "shuffle_weights", lambda *params, **_: shuffled.extend(params)
    )
    layer = _linear(linear, "per_1x128", FP8)
    layer.finish_checkpoint_sync()
    assert len(shuffled) == 1 and shuffled[0] is layer.weight
    shuffled.clear()
    layer.weight.data = layer.weight.data[:0]
    layer.finish_checkpoint_sync()
    _linear(linear).finish_checkpoint_sync()
    assert not shuffled


def test_a_linear_with_its_own_post_processing_is_refused(linear, monkeypatch):
    group = SimpleNamespace(world_size=1, rank_in_group=0)
    monkeypatch.setattr(linear.module, "get_tp_group", lambda: group)
    layer = linear.module.BAParallelLinear(256, 2, 4, prefix="in_proj_ba")
    assert _refused(layer, "BAParallelLinear", "post-processes its weights its own")


@pytest.fixture
def moe(monkeypatch):
    """`atom.model_ops.moe` without AITER, its expert shuffle recorded."""
    with atom_without_aiter() as load:
        module = load("atom.model_ops.moe")
        shuffled = []
        monkeypatch.setattr(
            module, "shuffle_weights", lambda *params, **_: shuffled.extend(params)
        )
        yield SimpleNamespace(module=module, shuffled=shuffled)


def _experts(moe, monkeypatch, quant_type=None):
    """A block-FP8 FusedMoE on TP8 rank 0 (`test_fp8_moe_subblock_tp`)."""
    layer = fp8_moe_layer(
        moe.module, monkeypatch, "Fp8MoEMethod", 0, quant_type=quant_type
    )
    # Set by FusedMoE.__init__, which the builder bypasses.
    layer.online_quant = False
    return layer


@pytest.mark.parametrize(
    "case, reason",
    [
        ("block-fp8", None),
        ("expert-parallel", "expert-parallel"),
        ("redundant", "redundant expert replicas"),
        ("online", "quantized online"),
        ("no-hook", "UnquantizedFusedMoEMethod experts have no"),
        ("per-token", "per_Token FP8 experts are not"),
        ("e4m3fnuz", "converted to e4m3fnuz"),
    ],
)
def test_experts_a_sync_cannot_restore_are_refused(moe, monkeypatch, case, reason):
    m = moe.module
    quant_type = m.QuantType.per_Token if case == "per-token" else None
    layer = _experts(moe, monkeypatch, quant_type)
    if case == "expert-parallel":
        layer.expert_map = torch.tensor([0, -1], dtype=torch.int32)
    elif case == "redundant":
        layer.num_redundant_experts = 2
    elif case == "online":
        layer.online_quant = True
    elif case == "no-hook":
        layer.quant_method = m.UnquantizedFusedMoEMethod(layer.quant_method.moe)
    elif case == "e4m3fnuz":
        spec = m.LayerQuantConfig(
            quant_type=m.QuantType.per_1x128,
            quant_dtype=torch.float8_e4m3fnuz,
            weight_block_size=(128, 128),
            is_dynamic=True,
        )
        layer.quant_method = m.Fp8MoEMethod(spec, layer.quant_method.moe)
    assert _refused(layer, type(layer).__name__, reason)


def test_experts_get_their_loaders_back_and_are_shuffled_again(moe, monkeypatch):
    """The load rewraps the expert buffers, losing their loaders; prepare gives
    each of them the expert loader back, leaving the shared routing bias on its
    own, and finish shuffles the experts as the load did."""
    layer = _experts(moe, monkeypatch)
    layer.e_score_correction_bias = nn.Parameter(torch.zeros(2), requires_grad=False)
    layer.quant_method.process_weights_after_loading(layer)
    names = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
    assert not any(hasattr(getattr(layer, n), "weight_loader") for n in names)
    layer.prepare_checkpoint_sync()
    assert all(getattr(layer, n).weight_loader == layer.weight_loader for n in names)
    assert not hasattr(layer.e_score_correction_bias, "weight_loader")
    moe.shuffled.clear()
    layer.finish_checkpoint_sync()
    assert len(moe.shuffled) == 2
    assert moe.shuffled[0] is layer.w13_weight and moe.shuffled[1] is layer.w2_weight


_G, _N, _K = 2, 128, 128


@pytest.fixture
def v4(monkeypatch):
    with atom_without_aiter() as load:
        module = load("atom.models.deepseek_v4")
        # The gfx1250 preshuffle, which no sync redoes, as an in-place no-op.
        monkeypatch.setattr(module, "shuffle_weights", lambda *a, **k: None)
        yield module


def _wo_a(v4, scale, *, gfx="gfx950"):
    """A DeepseekV4Attention's wo_a, post-processed for ``gfx`` the way the
    load does it, from an FP8 weight and a block scale of ``scale`` (a BF16
    weight without one when ``scale`` is None)."""
    cls = v4.DeepseekV4Attention
    attention = cls.__new__(cls)
    nn.Module.__init__(attention)
    attention.layer_id = 0
    attention.n_local_groups, attention.o_lora_rank = _G, _N
    attention._is_gfx950 = gfx == "gfx950"
    attention._is_gfx1250 = attention._is_preshuffle = gfx == "gfx1250"
    attention._wo_a_mxscale = attention._is_wo_a_dequantized = False
    attention.wo_a = nn.Module()
    dtype = torch.bfloat16 if scale is None else FP8
    attention.wo_a.weight = nn.Parameter(
        torch.full((_G * _N, _K), 2.0).to(dtype), requires_grad=False
    )
    if scale is not None:
        attention.wo_a.weight_scale = nn.Parameter(
            torch.full((_G, 1), scale), requires_grad=False
        )
    attention.process_weights_after_loading()
    return attention


@pytest.mark.parametrize(
    "scale, gfx, reason",
    [
        (1.0, "gfx950", None),
        (3.0, "gfx950", "dequantized to BF16 at load"),
        (1.0, "gfx942", "dequantized to BF16 at load"),
        (1.0, "gfx1250", "preshuffled for the gfx1250 BMM"),
        (None, "gfx1250", None),
    ],
    ids=["mxscale", "not-e8m0", "no-bmm", "gfx1250", "bf16-gfx1250"],
)
def test_a_wo_a_the_sync_cannot_redo_is_refused(v4, scale, gfx, reason):
    assert _refused(_wo_a(v4, scale, gfx=gfx), "DeepseekV4Attention", reason)


def test_a_constructed_attention_is_accepted(v4, monkeypatch):
    """The refusal reads `_is_wo_a_dequantized` first, which on the gfx950
    mxscale path and for a BF16 wo_a only the constructor sets: an attention
    built by its constructor, its linears stubbed, is accepted."""
    config = SimpleNamespace(
        enable_mixed_prefill_decode=False,
        kv_cache_dtype="auto",
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    monkeypatch.setattr(v4, "get_current_atom_config", lambda: config)
    monkeypatch.setattr(v4, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(v4, "get_gfx_runtime", lambda: "gfx950")
    for name in (
        "MergedReplicatedLinear",
        "ColumnParallelLinear",
        "RowParallelLinear",
        "RMSNorm",
        "_V4RoPE",
    ):
        monkeypatch.setattr(v4, name, lambda *args, **kwargs: nn.Identity())
    args = SimpleNamespace(
        dim=4,
        n_heads=2,
        o_groups=1,
        q_lora_rank=4,
        o_lora_rank=2,
        head_dim=4,
        rope_head_dim=2,
        window_size=4,
        compress_ratios=[0],
        norm_eps=1e-6,
        scale_fmt=None,
        quant_config=None,
        rope_theta=10000,
        max_seq_len=8,
        rope_factor=1,
        beta_fast=32,
        beta_slow=1,
    )
    attention = v4.DeepseekV4Attention(0, args, prefix="layers.0.attn")
    assert attention.checkpoint_sync_refusal() is None


def test_wo_a_finish_rewrites_the_scale_the_bmm_reads(v4):
    """What a captured graph holds: the weight view and the e8m0 scale. The
    sync's in-place writes reach the first; finish rewrites the second. A BF16
    wo_a, which the BMM does not read, has nothing to rewrite."""
    _wo_a(v4, None).finish_checkpoint_sync()
    attention = _wo_a(v4, 1.0)
    weight, exponent = attention._wo_a_w_fp8, attention._wo_a_w_scale
    updated = torch.full((_G * _N, _K), 4.0).to(FP8)
    attention.wo_a.weight.copy_(updated)
    attention.wo_a.weight_scale.fill_(2.0)
    attention.finish_checkpoint_sync()

    expected_weight = updated.view(_G, _N, _K).view(torch.uint8)
    assert torch.equal(weight.view(torch.uint8), expected_weight)
    assert torch.equal(exponent, torch.full((_G, 1, 1), 128, dtype=torch.uint8))

    attention.wo_a.weight_scale.fill_(3.0)
    with pytest.raises(ValueError, match="not a power of two"):
        attention.finish_checkpoint_sync()
    assert torch.equal(exponent, torch.full((_G, 1, 1), 128, dtype=torch.uint8))
