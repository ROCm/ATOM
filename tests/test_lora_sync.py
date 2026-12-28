# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""LoRA adapters beside a model's base weights: what `Config.lora_config` takes,
where a factor holds a sent tensor, and a weight sync that writes the adapters
alone."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from aiter_stub import atom_without_aiter
from conftest import atom_config_double
from torch import nn

from atom.model_engine.collective_rpc import WeightReloadRefused
from atom.model_loader import loading_core
from atom.model_ops.lora import (
    AdapterSync,
    LoRAConfig,
    LoRAFactor,
    Placement,
    carries_adapters,
)
from atom.rollout import reload_policy
from atom.rollout.memory_manager import MemoryManagerMixin, weight_release_refusal
from atom.rollout.weight_updater import WeightUpdaterMixin

RANK, HIDDEN, Q_RANK, HEAD_DIM, HEADS = 4, 64, 32, 16, 64


def _ints(*shape, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(1, 5, shape, generator=g).to(torch.bfloat16)


# --- the configuration ------------------------------------------------------


def test_lora_config():
    config = LoRAConfig(rank="16", alpha=32)
    assert (config.rank, config.scale, config.targets) == (16, 2.0, None)
    assert LoRAConfig(8, 8, targets=["attn.wq_b"]).targets == ("attn.wq_b",)
    with pytest.raises(ValueError, match="positive"):
        LoRAConfig(rank=0, alpha=1)
    with pytest.raises(ValueError, match="at least one"):
        LoRAConfig(rank=4, alpha=1, targets=[])
    assert LoRAConfig(4, 4, layers=[21, 20, 20]).layers == (20, 21)
    with pytest.raises(ValueError, match="by index"):
        LoRAConfig(rank=4, alpha=1, layers=[])
    with pytest.raises(ValueError, match="by index"):
        LoRAConfig(rank=4, alpha=1, layers=[-1, 3])
    for one in ({"targets": "attn.wq_b"}, {"layers": "20"}):
        with pytest.raises(TypeError, match="must be a list"):
            LoRAConfig(rank=4, alpha=1, **one)


def test_config_takes_lora_config_as_a_dict_of_its_fields():
    fixture = Path(__file__).parent / "models" / "deepseek_v41" / "fixtures"
    with atom_without_aiter() as load:
        config = load("atom.config")
        lora_config = load("atom.model_ops.lora").LoRAConfig
        made = config.Config(
            str(fixture), enforce_eager=True, lora_config={"rank": 16, "alpha": 32}
        )
        assert made.lora_config == lora_config(rank=16, alpha=32)
        with pytest.raises(TypeError, match="lora_config must be"):
            config.Config(str(fixture), enforce_eager=True, lora_config=16)


# --- a model with adapters --------------------------------------------------


def _whole(rows, cols):
    return LoRAFactor(rows, cols, {None: Placement((rows, cols))})


class _Linear(nn.Module):
    """A base weight and, with ``factors``, the adapter beside it."""

    def __init__(self, in_features, out_features, factors=None):
        super().__init__()
        self.weight = nn.Parameter(
            torch.zeros(out_features, in_features, dtype=torch.bfloat16),
            requires_grad=False,
        )
        if factors is not None:
            self.lora_A, self.lora_B = factors


def _model(tp_rank=0, tp_size=2, *, adapters=True, fp8_base=False):
    """One layer of two projections a checkpoint sends as one (``wq_a`` and
    ``wkv``) and one that is column parallel, on rank ``tp_rank``."""
    heads = HEADS // tp_size
    fused = (
        LoRAFactor(
            2 * RANK,
            HIDDEN,
            {i: Placement((RANK, HIDDEN), row=i * RANK) for i in range(2)},
        ),
        LoRAFactor(
            Q_RANK + HEAD_DIM,
            2 * RANK,
            {
                0: Placement((Q_RANK, RANK)),
                1: Placement((HEAD_DIM, RANK), row=Q_RANK, col=RANK),
            },
        ),
    )
    by_rows = Placement((HEADS, RANK), split=0, rank=tp_rank, ranks=tp_size)
    split = (_whole(RANK, Q_RANK), LoRAFactor(heads, RANK, {None: by_rows}))
    attn = nn.Module()
    attn.wqkv_a = _Linear(HIDDEN, Q_RANK + HEAD_DIM, fused if adapters else None)
    attn.wq_b = _Linear(Q_RANK, heads, split if adapters else None)
    if fp8_base:
        # a native group32 FP8 weight, which no full-precision sync rewrites
        attn.wq_b.weight.data = attn.wq_b.weight.data.to(torch.float8_e4m3fn)
        attn.wq_b.weight_scale = nn.Parameter(torch.ones(1), requires_grad=False)
        attn.wq_b.quant_type = SimpleNamespace(name="per_1x32")
    layer, model = nn.Module(), nn.Module()
    layer.attn = attn
    model.layers = nn.ModuleList([layer])
    model.packed_modules_mapping = {
        "attn.wq_a": ("attn.wqkv_a", 0),
        "attn.wkv": ("attn.wqkv_a", 1),
    }
    if adapters:
        model.partial_sync = AdapterSync()
    return model


def _adapters():
    """What a trainer sends: every factor whole."""
    shapes = {
        "wq_a": (HIDDEN, Q_RANK),
        "wkv": (HIDDEN, HEAD_DIM),
        "wq_b": (Q_RANK, HEADS),
    }
    sent = {}
    for seed, (target, (fan_in, fan_out)) in enumerate(shapes.items()):
        name = f"layers.0.attn.{target}"
        sent[f"{name}.lora_A.weight"] = _ints(RANK, fan_in, seed=2 * seed)
        sent[f"{name}.lora_B.weight"] = _ints(fan_out, RANK, seed=2 * seed + 1)
    return sent


def _written(model):
    return [n for n, p in model.named_parameters() if ".lora_" in n and p.any()]


def test_a_factor_refuses_a_tensor_of_another_shape():
    factor = _whole(RANK, 8)
    with pytest.raises(ValueError, match=r"expected a \(4, 8\) adapter tensor"):
        factor.sync_weight("weight", torch.zeros(RANK, 9))
    with pytest.raises(ValueError, match="shard id"):
        factor.sync_weight("weight", torch.zeros(RANK, 8), 1)
    with pytest.raises(ValueError, match="overruns"):
        LoRAFactor(RANK, 8, {None: Placement((RANK, 8), col=1)})
    with pytest.raises(ValueError, match="does not split"):
        LoRAFactor(RANK, 4, {None: Placement((RANK, 9), split=1, ranks=2)})


def test_a_model_without_adapters_refuses_lora_config():
    with atom_without_aiter() as load:
        build_model = load("atom.model_engine.model_setup").build_model
    config = atom_config_double(lora_config=LoRAConfig(RANK, 1.0))
    cpu = torch.device("cpu")
    bare = type(
        "_Bare", (_Linear,), {"__init__": lambda s, c: _Linear.__init__(s, 8, 6)}
    )
    with pytest.raises(ValueError, match="_Bare takes no LoRA adapters"):
        build_model(config, bare, cpu)
    assert carries_adapters(build_model(config, lambda config: _model(), cpu))
    unguarded = _model()
    del unguarded.partial_sync
    with pytest.raises(ValueError, match="holds adapters but no partial_sync"):
        build_model(config, lambda config: unguarded, cpu)
    build_model(atom_config_double(), bare, cpu)


def test_no_load_writes_an_adapter_nor_reports_it_missing(monkeypatch):
    """A dummy load leaves adapters at zero, and a real one does not warn that
    the checkpoint has none."""
    with atom_without_aiter() as load:
        load("atom.model_loader.loader").initialize_dummy_weights(
            model := _model(), "xavier"
        )
    assert carries_adapters(model) and not _written(model)
    assert model.layers[0].attn.wq_b.weight.any()
    warned = Mock()
    monkeypatch.setattr(loading_core, "logger", warned)
    params = dict(model.named_parameters())
    base = {n for n in params if ".lora_" not in n}

    def report(loaded):
        loading_core._report_coverage(
            loaded_weights_record=loaded,
            params_dict=params,
            dropped_ckpt_keys=[],
            prefix="",
            is_rank0=lambda: True,
            kept=None,
        )

    report(base)
    warned.warning.assert_not_called()
    report(base - {"layers.0.attn.wq_b.weight"})
    warned.warning.assert_called_once()


# --- a weight sync of the adapters alone ------------------------------------


class _Runner(WeightUpdaterMixin, MemoryManagerMixin):
    device = torch.device("cpu")
    label = "test"
    enforce_eager = True

    def __init__(self, model, rank=0, world_size=2):
        self._init_weight_updater()
        self._init_memory_manager()
        self.model, self.rank, self.world_size = model, rank, world_size
        self.config = atom_config_double(hf_config=SimpleNamespace())
        self.attn_family = SimpleNamespace(is_mla=False)

    def clear_kv_cache(self):
        return True

    def _sync_target_model(self):
        return self.model


def _sync(runner, sent, **kwargs):
    return runner.update_weights(list(sent.items()), **kwargs)


@pytest.mark.parametrize("tp_rank", [0, 1])
def test_a_sync_writes_every_adapter_into_its_place(tp_rank):
    model, sent = _model(tp_rank), _adapters()
    assert _sync(_Runner(model, rank=tp_rank), sent) == len(sent)

    def factor(target, side):
        return sent[f"layers.0.attn.{target}.lora_{side}.weight"]

    attn = model.layers[0].attn
    a = torch.cat((factor("wq_a", "A"), factor("wkv", "A")))
    assert torch.equal(attn.wqkv_a.lora_A.weight, a)
    b = torch.block_diag(factor("wq_a", "B").float(), factor("wkv", "B").float())
    assert torch.equal(attn.wqkv_a.lora_B.weight.float(), b)
    assert torch.equal(attn.wq_b.lora_A.weight, factor("wq_b", "A"))
    rows = slice(tp_rank * HEADS // 2, (tp_rank + 1) * HEADS // 2)
    assert torch.equal(attn.wq_b.lora_B.weight, factor("wq_b", "B")[rows])
    # the base is as it was
    assert not attn.wqkv_a.weight.any() and not attn.wq_b.weight.any()


def test_a_full_sync_is_whole_only_with_every_adapter():
    runner = _Runner(_model())
    _sync(runner, _adapters(), require_full=True)
    partial = _adapters()
    del partial["layers.0.attn.wkv.lora_B.weight"]
    with pytest.raises(RuntimeError, match="wqkv_a.lora_B.weight"):
        _sync(runner, partial, require_full=True)


def test_an_adapter_on_one_of_two_packed_projections_is_whole_without_the_other():
    """``targets`` may name one projection of a fused pair: a full sync, which
    lifts the fence after a failed one, then has no other half to wait for."""
    model, sent = _model(), _adapters()
    fused = model.layers[0].attn.wqkv_a
    fused.lora_A = LoRAFactor(RANK, HIDDEN, {0: Placement((RANK, HIDDEN))})
    fused.lora_B = LoRAFactor(Q_RANK + HEAD_DIM, RANK, {0: Placement((Q_RANK, RANK))})
    ours = {name: tensor for name, tensor in sent.items() if ".wkv." not in name}
    runner = _Runner(model)
    assert _sync(runner, ours, require_full=True) == len(ours)
    with pytest.raises(WeightReloadRefused, match=r"takes a shard id in \[0\]"):
        _sync(runner, sent, require_full=True)
    del ours["layers.0.attn.wq_a.lora_B.weight"]
    with pytest.raises(RuntimeError, match="wqkv_a.lora_B.weight"):
        _sync(runner, ours, require_full=True)


def test_a_wrong_shape_is_refused_before_anything_is_written():
    """A rank the engine was not started with: named by the last tensor."""
    model, sent = _model(tp_size=1), _adapters()
    name = list(sent)[-1]
    sent[name] = sent[name][:, :-1]
    with pytest.raises(WeightReloadRefused, match="adapter tensor, got"):
        _sync(_Runner(model, world_size=1), sent)
    assert not _written(model)


@pytest.mark.parametrize(
    "name, shape",
    [
        ("layers.0.attn.wq_b.weight", (HEADS, Q_RANK)),
        # of a layer the engine holds no adapter of
        ("layers.7.attn.wq_b.lora_A.weight", (RANK, Q_RANK)),
        # not told to send the weights unquantised, which it refuses too
        ("layers.0.attn.wq_b.weight_scale_inv", (1,)),
    ],
)
def test_any_other_name_is_refused_before_anything_is_written(name, shape):
    model = _model()
    sent = {**_adapters(), name: torch.ones(shape)}
    with pytest.raises(WeightReloadRefused, match=f"{name} is no LoRA adapter"):
        _sync(_Runner(model), sent)
    assert not _written(model), "an adapter was written by a refused sync"


def test_an_adapter_sync_does_not_ask_what_the_base_holds():
    """A native FP8 base no full-precision sync can rewrite refuses a sync of
    the base; with adapters, the sync never touches it."""
    bare = _Runner(_model(adapters=False, fp8_base=True))
    assert "held in a format" in bare._reload_refusal()
    runner = _Runner(_model(fp8_base=True))
    assert runner._reload_refusal() is None
    assert _sync(runner, _adapters()) == len(_adapters())


def test_a_sync_under_pipeline_parallelism_is_refused_before_anything_is_written():
    """Every stage gets the whole update, the other stages' adapters with it."""
    model, sent = _model(), _adapters()
    runner = _Runner(model)
    runner.config.pipeline_parallel_size = 2
    assert "pipeline_parallel_size=2" in runner._reload_refusal()
    with pytest.raises(WeightReloadRefused, match="another stage's layers"):
        _sync(runner, sent)
    assert not _written(model)


def test_a_checkpoint_format_sync_is_refused_on_a_model_with_adapters(monkeypatch):
    """It would rewrite the base, which only stays as loaded: whatever the
    layers could restore after it."""
    monkeypatch.setattr(reload_policy, "layout_refusal", lambda model: None)
    runner = _Runner(_model())
    assert "LoRA adapters" in runner._checkpoint_format_refusal()
    with pytest.raises(WeightReloadRefused, match="LoRA adapters"):
        runner._open_checkpoint_format_sync()


def _sleeper(monkeypatch):
    runner = _Runner(_model())
    runner.config.kv_transfer_config = None
    runner.attn_metadata_builder = SimpleNamespace(kv_release_refusal=None)
    monkeypatch.setattr(runner, "_release_kv_cache", Mock(), raising=False)
    return runner


def test_sleep_refuses_weights_an_adapter_sync_leaves_as_loaded(monkeypatch):
    """Before anything is released: a joint sleep keeps its KV cache too."""
    runner = _sleeper(monkeypatch)
    with pytest.raises(RuntimeError, match="cannot release the weights"):
        runner.release_memory()
    runner._release_kv_cache.assert_not_called()
    assert all(p.numel() for p in runner.model.parameters())
    runner.model = _model(adapters=False)
    assert weight_release_refusal(runner) is None


def test_a_sleep_of_the_kv_cache_alone_takes_adapters(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    runner = _sleeper(monkeypatch)
    assert runner.release_memory(["kv_cache"]) == {"weights_discarded": False}
    runner._release_kv_cache.assert_called_once()
    assert all(p.numel() for p in runner.model.parameters())


def test_a_sleep_that_keeps_the_weights_resident_takes_adapters():
    """The remedy the refusal names."""
    runner = _Runner(_model())
    assert "sleep_keeps_memory_resident" in weight_release_refusal(runner)
    runner.enforce_eager = False
    runner.config.sleep_keeps_memory_resident = True
    assert weight_release_refusal(runner) is None
