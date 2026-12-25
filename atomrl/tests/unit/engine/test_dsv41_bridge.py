# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DeepSeek-V4.1 on the native engine: how it is recognised, built and exported.

The model itself is checked against the release in ``tests/unit/models/deepseek_v41``;
these pin the glue the engine relies on.
"""

import ast
import inspect
from pathlib import Path

import pytest
import torch
from atomrl.engine.training import model_specs
from atomrl.engine.training.bridges import dsv41
from atomrl.engine.training.model_registry import MODEL_REGISTRY

V41_RELEASE = {
    "model_type": "deepseek_v41",
    "architectures": ["DeepseekV41ForCausalLM"],
    "text_config": {
        "model_type": "deepseek_v41_text",
        "hidden_size": 5120,
        "num_attention_heads": 64,
        "num_hidden_layers": 40,
        "n_routed_experts": 384,
    },
    "vision_config": {},
}
DSV4 = {
    "model_type": "deepseek_v4",
    "architectures": ["DeepseekV4ForCausalLM"],
    "n_routed_experts": 256,
}


def test_v41_resolves_to_its_own_spec_although_dsv4_detection_matches_it_too():
    assert MODEL_REGISTRY.resolve(V41_RELEASE, {}).name == "deepseek_v41"
    assert MODEL_REGISTRY.resolve(V41_RELEASE["text_config"], {}).name == "deepseek_v41"
    assert MODEL_REGISTRY.resolve(DSV4, {}).name == "deepseek_v4"


def test_the_engine_sees_the_language_model_config():
    spec = MODEL_REGISTRY.resolve(V41_RELEASE, {})
    text = spec.language_config(V41_RELEASE)
    assert text is V41_RELEASE["text_config"]
    assert spec.resolve_has_experts(text, {}) is True


def test_v41_builds_its_own_model_and_batches_a_microbatch_by_padding():
    spec = MODEL_REGISTRY.resolve(V41_RELEASE, {})
    assert spec.build_model is dsv41.build_dsv41_model
    assert spec.caps.supports_dynamic_batch is True
    assert spec.caps.pads_packed_sequences is True
    assert spec.caps.packed_stream_is_single_sequence is True
    assert spec.caps.requires_pipeline_forward is True
    assert spec.caps.replays_routes_in_forward is True
    assert spec.build_layer_spec is None and spec.sequence_alignment is None


def test_the_engine_applies_language_config_and_build_model():
    from atomrl.engine.training import megatron_native_engine

    src = inspect.getsource(megatron_native_engine.MegatronNativeEngine.initialize)
    assert "self._spec.language_config(hf)" in src
    assert "self._spec.build_model(self, hf, tfcfg)" in src


def test_the_config_builder_takes_every_keyword_the_engine_passes():
    from atomrl.engine.training import megatron_native_engine

    tree = ast.parse(Path(megatron_native_engine.__file__).read_text())
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "build_config"
    ]
    params = inspect.signature(dsv41.build_dsv41_config).parameters
    assert calls
    for call in calls:
        assert [kw.arg for kw in call.keywords if kw.arg not in params] == []


@pytest.mark.parametrize("parallel", [{"tp": 2}, {"cp": 2}, {"etp": 2}])
def test_only_expert_and_pipeline_parallelism(parallel):
    sizes = {"tp": 1, "pp": 1, "cp": 1, "ep": 8, "etp": 1, "sp": False, **parallel}
    with pytest.raises(NotImplementedError, match="replicates its non-expert weights"):
        dsv41.build_dsv41_config(V41_RELEASE["text_config"], {}, **sizes)


def _stage_with_named_parts():
    stage = torch.nn.Module()
    names = [
        "layers.0.ffn.layer.experts.linear_fc1.weight0",
        "layers.0.ffn.layer.experts.linear_fc2.weight0",
        "layers.0.ffn.layer.router.weight",
        "layers.0.ffn.layer.shared_experts.linear_fc1.weight",
        "layers.0.attn.indexer.wq_b.weight",
        "layers.0.attn.wq_a.weight",
        "head.weight",
    ]
    for name in names:
        *path, leaf = name.split(".")
        module = stage
        for part in path:
            if not hasattr(module, part):
                module.add_module(part, torch.nn.Module())
            module = getattr(module, part)
        module.register_parameter(leaf, torch.nn.Parameter(torch.zeros(1)))
    return stage


@pytest.mark.parametrize("full", [False, True])
def test_the_routed_experts_train_only_when_asked(full):
    stage = _stage_with_named_parts()
    dsv41.freeze_untrained(stage, {"dsv41_train_routed_experts": True} if full else {})

    trained = {n for n, p in stage.named_parameters() if p.requires_grad}
    experts = {
        "layers.0.ffn.layer.experts.linear_fc1.weight0",
        "layers.0.ffn.layer.experts.linear_fc2.weight0",
    }
    rest = {
        "layers.0.ffn.layer.router.weight",
        "layers.0.ffn.layer.shared_experts.linear_fc1.weight",
        "layers.0.attn.wq_a.weight",
        "head.weight",
    }
    assert trained == (experts | rest if full else rest)


@pytest.mark.parametrize(
    "ec,lora,want",
    [
        ({}, False, "routed experts frozen, router trained"),
        (
            {"dsv41_train_routed_experts": True, "moe_router_freeze_gate": True},
            False,
            "routed experts trained, router frozen",
        ),
        (
            {"dsv41_train_routed_experts": True, "dsv41_sync_routed_experts": False},
            False,
            "routed experts trained and left out of the weight sync, router trained",
        ),
        ({}, True, "base frozen, adapters trained"),
    ],
)
def test_the_startup_line_says_what_trains(ec, lora, want):
    """With LoRA only the adapters train, whatever the config says of the routed experts and the
    router; without, the routed experts train only when asked."""
    from atomrl.models.deepseek_v41.lora import LoRASpec

    spec = LoRASpec.from_config({"rank": 4}) if lora else None
    assert dsv41.trained_note(ec, spec) == want


def test_freezing_never_thaws_what_megatron_froze():
    stage = _stage_with_named_parts()
    router = dict(stage.named_parameters())["layers.0.ffn.layer.router.weight"]
    router.requires_grad_(False)
    dsv41.freeze_untrained(stage, {"dsv41_train_routed_experts": True})
    assert not router.requires_grad


@pytest.mark.parametrize(
    "ec,want", [({}, False), ({"moe_router_freeze_gate": True}, True)]
)
def test_the_router_gate_freezes_through_megatrons_own_flag(monkeypatch, ec, want):
    from atomrl.engine.training.bridges import dsv4
    from atomrl.models.deepseek_v41 import config as v41_config
    from atomrl.models.deepseek_v41 import megatron_moe
    from tests.unit.models.deepseek_v41.test_model_vs_reference import _config
    from tests.unit.models.deepseek_v41.test_stage import _rows

    seen = {}
    monkeypatch.setattr(dsv4, "_require_dsv4_megatron", lambda: None)
    monkeypatch.setattr(
        v41_config.DSV41Config, "from_hf", staticmethod(lambda hf: _config(_rows()))
    )
    monkeypatch.setattr(megatron_moe, "moe_config", lambda cfg, **kw: seen.update(kw))
    dsv41.build_dsv41_config({}, ec, tp=1, pp=1, cp=1, ep=8, etp=1, sp=False)
    assert seen["moe_router_freeze_gate"] is want
    assert seen["freeze_e_score_correction_bias"] is True


def test_stages_split_the_layers_evenly():
    assert [dsv41.stage_layers(40, 2, r) for r in range(2)] == [(0, 20), (20, 40)]


def test_parameters_go_out_under_their_checkpoint_names():
    t = torch.arange(12.0).view(6, 2)
    assert dsv41.checkpoint_names("stage.layers.3.attn.wq_a.weight", t) == [
        ("layers.3.attn.wq_a.weight", t)
    ]
    assert dsv41.checkpoint_names("module.stage.head.weight", t) == [("head.weight", t)]
    ((name, got),) = dsv41.checkpoint_names("stage.layers.3.ffn.layer.router.weight", t)
    assert name == "layers.3.ffn.gate.weight" and got is t
    (n1, w1), (n3, w3) = dsv41.checkpoint_names(
        "stage.layers.3.ffn.layer.shared_experts.linear_fc1.weight", t
    )
    assert (n1, n3) == (
        "layers.3.ffn.shared_experts.w1.weight",
        "layers.3.ffn.shared_experts.w3.weight",
    )
    assert torch.equal(w1, t[:3]) and torch.equal(w3, t[3:])
    assert dsv41.checkpoint_names(
        "stage.layers.3.ffn.layer.shared_experts.linear_fc2.weight", t
    )[0][0] == ("layers.3.ffn.shared_experts.w2.weight")
    with pytest.raises(KeyError, match="no checkpoint name"):
        dsv41.checkpoint_names("stage.layers.3.ffn.layer.router.unknown", t)


def test_a_routed_expert_goes_out_under_the_models_expert_number():
    t = torch.arange(12.0).view(6, 2)
    (n1, w1), (n3, w3) = dsv41.checkpoint_names(
        "stage.layers.3.ffn.layer.experts.linear_fc1.weight2", t, first_expert=48
    )
    assert (n1, n3) == (
        "layers.3.ffn.experts.50.w1.weight",
        "layers.3.ffn.experts.50.w3.weight",
    )
    assert torch.equal(w1, t[:3]) and torch.equal(w3, t[3:])
    ((n2, w2),) = dsv41.checkpoint_names(
        "module.stage.layers.3.ffn.layer.experts.linear_fc2.weight0", t
    )
    assert n2 == "layers.3.ffn.experts.0.w2.weight" and w2 is t


def _expert_engine(monkeypatch, ep_rank, n_local=2):
    from megatron.core import parallel_state as mpu

    moe = torch.nn.Module()
    moe.ep_rank, moe.n_local = ep_rank, n_local
    moe.layer = torch.nn.Module()
    moe.layer.experts = torch.nn.Module()
    moe.layer.experts.linear_fc1 = torch.nn.Module()
    for k in range(n_local):
        moe.layer.experts.linear_fc1.register_parameter(
            f"weight{k}", torch.nn.Parameter(torch.full((4, 2), float(k)))
        )
    block = torch.nn.Module()
    block.ffn = moe
    module = torch.nn.Module()
    module.stage = torch.nn.Module()
    module.stage.layers = torch.nn.ModuleDict({"5": block})
    monkeypatch.setattr(mpu, "get_pipeline_model_parallel_world_size", lambda: 1)
    engine = type("Engine", (), {})()
    engine.module = module
    return engine


def test_a_rank_exports_its_own_experts_numbered_from_its_first(monkeypatch):
    names = [n for n, _ in dsv41.export_dsv41(_expert_engine(monkeypatch, ep_rank=3))]
    assert names == [
        f"layers.5.ffn.experts.{e}.{w}.weight" for e in (6, 7) for w in ("w1", "w3")
    ]


def test_a_local_export_is_views_of_the_live_parameters(monkeypatch):
    engine = _expert_engine(monkeypatch, ep_rank=1)
    local = dsv41.export_local_dsv41(engine)
    fc1 = dict(engine.module.named_parameters())[
        "stage.layers.5.ffn.layer.experts.linear_fc1.weight0"
    ]

    assert [n for n, _ in local] == [
        f"layers.5.ffn.experts.{e}.{w}.weight" for e in (2, 3) for w in ("w1", "w3")
    ]
    w1, w3 = local[0][1], local[1][1]
    assert w1.untyped_storage().data_ptr() == fc1.untyped_storage().data_ptr()
    assert (
        w1.is_contiguous()
        and w3.is_contiguous()
        and w3.storage_offset() == fc1.shape[0] // 2 * fc1.shape[1]
    )
    with torch.no_grad():
        fc1.add_(1.0)
    assert torch.equal(torch.cat([w1, w3]), fc1.detach())


def test_rounds_are_consecutive_buckets_and_a_large_tensor_goes_alone():
    f32 = torch.float32
    meta = [
        ("a", (2, 2), f32),
        ("b", (4,), f32),
        ("c", (10,), f32),
        ("d", (1,), torch.bfloat16),
    ]
    assert [[n for n, *_ in r] for r in dsv41.cut_rounds(meta, bucket_bytes=32)] == [
        ["a", "b"],
        ["c"],
        ["d"],
    ]
    assert dsv41.cut_rounds([], 32) == []


def test_the_peer_rounds_hand_each_stage_the_other_stages_tensors_in_lockstep(
    monkeypatch,
):
    """Two stages: while one sends a bucket the other receives it; both yield once a bucket."""
    from megatron.core import parallel_state as mpu

    stage_tensors = {
        0: [
            ("embed.weight", torch.zeros(4, 2)),
            ("layers.0.attn.wq_a.weight", torch.zeros(2, 2)),
        ],
        1: [
            ("layers.1.attn.wq_a.weight", torch.zeros(2, 2)),
            ("head.weight", torch.zeros(3, 2)),
        ],
    }
    meta = [[(n, tuple(t.shape), t.dtype) for n, t in stage_tensors[s]] for s in (0, 1)]
    rank = {"now": 0}
    monkeypatch.setattr(mpu, "get_pipeline_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(mpu, "get_pipeline_model_parallel_group", lambda: "pp")
    monkeypatch.setattr(mpu, "get_pipeline_model_parallel_rank", lambda: rank["now"])
    monkeypatch.setattr(
        dsv41, "_trained", lambda module, experts=True: stage_tensors[rank["now"]]
    )
    monkeypatch.setattr(
        dsv41.dist,
        "all_gather_object",
        lambda out, obj, group=None: out.__setitem__(slice(None), meta),
    )
    monkeypatch.setattr(dsv41.dist, "get_global_rank", lambda group, src: src)
    monkeypatch.setattr(
        dsv41.dist,
        "broadcast",
        lambda t, src, group=None: t.fill_(7.0) if src != rank["now"] else None,
    )

    rounds = {}
    engine = type("Engine", (), {"module": None})()
    for r in (0, 1):
        rank["now"] = r
        rounds[r] = [
            [(n, tuple(t.shape)) for n, t in got]
            for got in dsv41.export_peer_rounds_dsv41(engine, 32)
        ]
    assert rounds[0] == [
        [],
        [],
        [("layers.1.attn.wq_a.weight", (2, 2))],
        [("head.weight", (3, 2))],
    ]
    assert rounds[1] == [
        [("embed.weight", (4, 2))],
        [("layers.0.attn.wq_a.weight", (2, 2))],
        [],
        [],
    ]


def test_a_sync_can_leave_the_trained_experts_out_for_bring_up(monkeypatch):
    engine = _expert_engine(monkeypatch, ep_rank=0)
    engine.module.stage.norm = torch.nn.Linear(2, 2, bias=False)
    engine.engine_config = {"dsv41_sync_routed_experts": False}
    assert [n for n, _ in dsv41.export_dsv41(engine)] == ["norm.weight"]


def test_the_holdings_name_every_rank_that_holds_a_tensor(monkeypatch):
    engines = [_expert_engine(monkeypatch, ep_rank=r) for r in range(2)]
    local = [
        [(k, tuple(t.shape), t.dtype) for k, t in dsv41._trained(e.module)]
        for e in engines
    ]

    def all_gather_object(out, _obj):
        out[:] = local

    monkeypatch.setattr(dsv41.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dsv41.dist, "all_gather_object", all_gather_object)
    held = dsv41.export_holdings(engines[0])

    assert held["layers.5.ffn.experts.0.w1.weight"] == ((2, 2), torch.float32, [0])
    assert held["layers.5.ffn.experts.3.w3.weight"] == ((2, 2), torch.float32, [1])
    assert len(held) == 8


def test_only_trained_parameters_are_exported(monkeypatch):
    from megatron.core import parallel_state as mpu

    module = torch.nn.Module()
    module.stage = torch.nn.Module()
    module.stage.norm = torch.nn.Linear(2, 2, bias=False)
    module.stage.frozen = torch.nn.Linear(2, 2, bias=False)
    module.stage.frozen.weight.requires_grad_(False)
    monkeypatch.setattr(mpu, "get_pipeline_model_parallel_world_size", lambda: 1)

    class Engine:
        pass

    engine = Engine()
    engine.module = module
    assert [n for n, _ in dsv41.export_dsv41(engine)] == ["norm.weight"]


def _lora_engine(monkeypatch, merge):
    from atomrl.models.deepseek_v41 import lora
    from atomrl.models.deepseek_v41.model import DSV41Model
    from megatron.core import parallel_state as mpu
    from tests.unit.models.deepseek_v41.test_model_vs_reference import (
        _config,
        _init,
        _token_map,
    )
    from tests.unit.models.deepseek_v41.test_stage import _rows

    stage = DSV41Model(_config(_rows()), token_map=torch.tensor(_token_map()))
    with torch.no_grad():
        _init(stage, 0)
    lora.attach(
        stage,
        lora.LoRASpec(
            rank=4, alpha=4, targets=("attn.wq_a", "ffn.shared_experts.w3"), merge=merge
        ),
    )
    module = torch.nn.Module()
    module.stage = stage
    monkeypatch.setattr(mpu, "get_pipeline_model_parallel_world_size", lambda: 1)

    class Engine:
        pass

    engine = Engine()
    engine.module = module
    return engine


def test_with_lora_a_sync_sends_the_adapted_base_weights_merged(monkeypatch):
    names = [n for n, _ in dsv41.export_dsv41(_lora_engine(monkeypatch, merge=True))]
    assert names == [
        n
        for i in range(8)
        for n in (
            f"layers.{i}.attn.wq_a.weight",
            f"layers.{i}.ffn.shared_experts.w3.weight",
        )
    ]


def test_with_lora_unmerged_a_sync_sends_the_adapters(monkeypatch):
    names = [n for n, _ in dsv41.export_dsv41(_lora_engine(monkeypatch, merge=False))]
    assert names == [
        f"layers.{i}.{t}.lora_{ab}.weight"
        for i in range(8)
        for t in ("attn.wq_a", "ffn.shared_experts.w3")
        for ab in "AB"
    ]


def test_a_lora_model_checkpoints_its_adapters_alone(monkeypatch):
    """The base is the release, loaded again at start; with the routed experts it is ~1.1 TB."""
    from types import SimpleNamespace

    from megatron.core.transformer import utils as megatron_utils

    monkeypatch.setattr(
        megatron_utils,
        "make_sharded_tensors_for_checkpoint",
        lambda sd, prefix, sharded_offsets=(): {prefix + k: v for k, v in sd.items()},
    )
    cls = dsv41.megatron_model_class()
    saved = cls(SimpleNamespace(), _lora_engine(monkeypatch, merge=True).module.stage)
    restored = cls(
        SimpleNamespace(), _lora_engine(monkeypatch, merge=True).module.stage
    )
    with torch.no_grad():
        for name, p in saved.named_parameters():
            if name.endswith("lora_B.weight"):
                p.fill_(0.5)

    state = {k: v.detach().clone() for k, v in saved.sharded_state_dict().items()}
    assert state and all(".lora." in k for k in state)
    assert len(state) == sum(1 for n, p in saved.named_parameters() if p.requires_grad)
    restored.load_state_dict(state)
    for name, p in restored.named_parameters():
        if ".lora." in name:
            assert torch.equal(p, dict(saved.named_parameters())[name]), name
    with pytest.raises(RuntimeError, match="LoRA state mismatch"):
        restored.load_state_dict({**state, "stage.head.weight": torch.zeros(1)})


def _routed_lora_module(ep_rank, seed):
    """A stage whose one layer (5) has routed-expert LoRA on three local experts of EP rank
    `ep_rank`, its experts' factors drawn from `seed`."""
    from tests.unit.models.deepseek_v41.test_lora import ROUTED, _stage

    stage = _stage(ep_rank=ep_rank)
    stage.lora_spec = ROUTED
    stage.pre_process = stage.post_process = True
    g = torch.Generator().manual_seed(seed)
    ad = stage.ffn.layer.experts.lora
    with torch.no_grad():
        for p in (ad.fc1_lora_a, ad.fc2_lora_b, ad.fc1_lora_b, ad.fc2_lora_a):
            p.copy_(torch.randn(p.shape, generator=g, dtype=p.dtype))
    module = torch.nn.Module()
    module.stage = stage
    return module, ad


def test_a_sync_sends_every_routed_experts_adapters(monkeypatch):
    from types import SimpleNamespace

    from megatron.core import parallel_state as mpu

    monkeypatch.setattr(mpu, "get_pipeline_model_parallel_world_size", lambda: 1)
    module, ad = _routed_lora_module(ep_rank=1, seed=0)

    sent = dict(dsv41.export_dsv41(SimpleNamespace(module=module)))

    p = "layers.5.ffn.experts"
    assert list(sent) == [
        f"{p}.lora_gate_up_A.weight",
        f"{p}.lora_down_B.weight",
        *(
            f"{p}.{e}.lora_{w}.weight"
            for e in (3, 4, 5)
            for w in ("gate_up_B", "down_A")
        ),
    ]
    assert all(torch.equal(sent[name], t) for name, t in ad.factors())


def test_the_ep_ranks_routed_expert_adapters_go_round_in_one_buffer(monkeypatch):
    """Each EP rank packs its experts' own factors into one buffer; one all-gather over the EP
    group gives every rank every expert's, bit for bit, under the model's expert numbers.
    """
    from atomrl.models.deepseek_v41 import lora
    from megatron.core import parallel_state as mpu

    ranks = [_routed_lora_module(ep_rank=r, seed=10 + r) for r in range(2)]
    buffers = [lora.routed_expert_buffer(m)[0] for m, _ in ranks]
    calls = []

    def all_gather_into_tensor(out, buf, group=None):
        calls.append(buf.numel())
        out.copy_(torch.cat(buffers))

    monkeypatch.setattr(dsv41.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dsv41.dist, "all_gather_into_tensor", all_gather_into_tensor)
    monkeypatch.setattr(mpu, "get_expert_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(mpu, "get_expert_model_parallel_group", lambda: None)
    module, _ = ranks[1]
    buffer, mods = lora.routed_expert_buffer(module)

    got = dict(dsv41._routed_expert_factors(buffer, mods))

    want = {n: t for _, ad in ranks for n, t in ad.factors()[2:]}
    assert calls == [buffer.numel()] and list(got) == list(want)
    assert all(torch.equal(got[n], want[n]) for n in want)
    assert {tuple(t.shape) for t in got.values()} == {(16, 4), (4, 8)}


def test_a_checkpoint_takes_the_routed_experts_adapters_as_the_ep_ranks_shard(
    monkeypatch,
):
    """EP rank 1 of 2 holds experts 3-5 of 6: their own factors go in as that shard of every
    expert's, a replica per expert-data-parallel rank; the layer's shared factors as any other
    adapter. Loading puts each back, and adapters that start at another expert are refused.
    """
    from types import SimpleNamespace

    from megatron.core import parallel_state as mpu
    from megatron.core.dist_checkpointing import ShardedTensor
    from megatron.core.transformer import utils as megatron_utils

    monkeypatch.setattr(
        megatron_utils,
        "make_sharded_tensors_for_checkpoint",
        lambda sd, prefix, sharded_offsets=(): {prefix + k: v for k, v in sd.items()},
    )
    ranks = {
        "get_expert_model_parallel_world_size": 2,
        "get_expert_model_parallel_rank": 1,
        "get_expert_tensor_parallel_rank": 0,
        "get_expert_data_parallel_rank": 3,
    }
    for name, value in ranks.items():
        monkeypatch.setattr(mpu, name, lambda value=value: value)
    cls = dsv41.megatron_model_class()
    module, ad = _routed_lora_module(ep_rank=1, seed=0)

    state = cls(SimpleNamespace(), module.stage).sharded_state_dict()

    p = "stage.ffn.layer.experts.lora"
    experts = {k: v for k, v in state.items() if isinstance(v, ShardedTensor)}
    assert sorted(experts) == [f"{p}.fc1_lora_b", f"{p}.fc2_lora_a"]
    assert sorted(set(state) - set(experts)) == [f"{p}.fc1_lora_a", f"{p}.fc2_lora_b"]
    for key, t in experts.items():
        assert t.key == key and t.data is getattr(ad, key.rsplit(".", 1)[1])
        assert t.global_shape == (6, *t.data.shape[1:])
        assert t.global_offset == (3, 0, 0) and t.replica_id == (0, 0, 3)

    restored_module, restored = _routed_lora_module(ep_rank=1, seed=1)
    cls(SimpleNamespace(), restored_module.stage).load_state_dict(
        {k: getattr(v, "data", v).detach().clone() for k, v in state.items()}
    )
    for name in ("fc1_lora_a", "fc2_lora_b", "fc1_lora_b", "fc2_lora_a"):
        assert torch.equal(getattr(restored, name), getattr(ad, name)), name
    monkeypatch.setattr(mpu, "get_expert_model_parallel_rank", lambda: 0)
    with pytest.raises(ValueError, match="start at expert 3"):
        cls(SimpleNamespace(), module.stage).sharded_state_dict()


def _routed_lora_at(ep_rank, n_local):
    """A stage with routed-expert LoRA on `n_local` experts of EP rank `ep_rank`: the layer's
    shared factors alike on every rank, each expert's own drawn from its model number.
    """
    from types import SimpleNamespace

    from tests.unit.models.deepseek_v41.test_lora import ROUTED, _stage

    stage = _stage(n_local=n_local, ep_rank=ep_rank)
    stage.lora_spec = ROUTED
    stage.pre_process = stage.post_process = True
    ad = stage.ffn.layer.experts.lora
    with torch.no_grad():
        g = torch.Generator().manual_seed(0)
        for p in (ad.fc1_lora_a, ad.fc2_lora_b):
            p.copy_(torch.randn(p.shape, generator=g, dtype=p.dtype))
        for k in range(n_local):
            g = torch.Generator().manual_seed(100 + ad.offset + k)
            for p in (ad.fc1_lora_b, ad.fc2_lora_a):
                p[k].copy_(torch.randn(p.shape[1:], generator=g, dtype=p.dtype))
    return dsv41.megatron_model_class()(SimpleNamespace(), stage)


def _gloo_rank(rank, world, port, ep):
    """A CPU rank of a gloo group with Megatron's parallel state at expert parallelism `ep`.
    Megatron's dist-checkpointing syncs and reduces on the current CUDA device, which a CPU
    rank has not got."""
    import os

    from megatron.core import parallel_state as mpu

    torch.cuda.synchronize = lambda *a, **k: None
    torch.cuda.current_device = lambda: "cpu"
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.distributed.init_process_group("gloo", rank=rank, world_size=world)
    mpu.initialize_model_parallel(expert_model_parallel_size=ep)


def _save_at_ep2(rank, port, path):
    import megatron.core.dist_checkpointing as dc

    _gloo_rank(rank, 2, port, ep=2)
    dc.save(_routed_lora_at(rank, n_local=3).sharded_state_dict(), path)


def _load_at_ep1(rank, port, path, out):
    import megatron.core.dist_checkpointing as dc

    _gloo_rank(rank, 1, port, ep=1)
    model = _routed_lora_at(0, n_local=6)
    with torch.no_grad():
        for p in model._adapters().values():
            p.zero_()
    model.load_state_dict(dc.load(model.sharded_state_dict(), path))
    torch.save({n: t.detach() for n, t in model._adapters().items()}, out)


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_a_checkpoint_of_the_routed_experts_adapters_saved_at_ep2_loads_at_ep1(
    tmp_path,
):
    """Megatron's dist-checkpointing on two CPU ranks (gloo) saves each EP rank's half of the
    experts' adapters, and one rank loads all six experts' from it: bit for bit the adapters a
    rank holding all six has, the layer's shared factors among them."""
    pytest.importorskip("megatron.core.dist_checkpointing")
    import torch.multiprocessing as mp

    (tmp_path / "ckpt").mkdir()
    path, out = str(tmp_path / "ckpt"), str(tmp_path / "loaded.pt")
    mp.spawn(_save_at_ep2, args=(_free_port(), path), nprocs=2)
    mp.spawn(_load_at_ep1, args=(_free_port(), path, out), nprocs=1)

    loaded = torch.load(out)
    want = _routed_lora_at(0, n_local=6)._adapters()
    assert list(loaded) == list(want) and len(loaded) == 4
    for name, t in want.items():
        assert torch.equal(loaded[name], t), name


def test_the_spec_is_registered_from_the_bridge():
    assert model_specs.DSV41.export_weights is dsv41.export_dsv41


def test_two_wrapped_stages_hand_the_stream_over_as_the_schedule_does():
    """What Megatron's schedule does between stages: the first stage's output
    becomes the second's input through ``set_input_tensor``, and the forward is
    called with the engine's keywords (whose packing V4.1 ignores)."""
    from types import SimpleNamespace

    from atomrl.models.deepseek_v41.model import DSV41Model, DSV41Stage
    from tests.unit.models.deepseek_v41.test_model_vs_reference import (
        SEQLEN,
        TINY,
        _config,
        _init,
        _token_map,
    )
    from tests.unit.models.deepseek_v41.test_stage import _rows

    whole = DSV41Model(_config(_rows()), token_map=torch.tensor(_token_map()))
    with torch.no_grad():
        _init(whole, 0)
    cls, config = dsv41.megatron_model_class(), SimpleNamespace()
    first = cls(config, DSV41Stage(whole.cfg, 0, 4, token_map=whole.hasher.token_map))
    last = cls(config, DSV41Stage(whole.cfg, 4, 8))
    for m in (first, last):
        m.stage.load_state_dict(
            {k: v for k, v in whole.state_dict().items() if k in m.stage.state_dict()}
        )
    ids = torch.randint(
        0, TINY["vocab_size"], (1, SEQLEN), generator=torch.Generator().manual_seed(1)
    )
    kwargs = {
        "position_ids": None,
        "attention_mask": None,
        "packed_seq_params": object(),
    }

    with torch.no_grad():
        stream = first(input_ids=ids, **kwargs)
        last.set_input_tensor([stream])
        hidden = last(
            input_ids=ids, **kwargs
        )  # the engine applies the head (output_head)
        got = torch.nn.functional.linear(
            hidden, dsv41.output_head(SimpleNamespace(module=last))
        )
        want = whole(ids)

    assert (
        first.pre_process,
        first.post_process,
        last.pre_process,
        last.post_process,
    ) == (True, False, False, True)
    assert torch.equal(got, want)


def _wrapped_whole_model(lora_spec=None):
    from types import SimpleNamespace

    from atomrl.models.deepseek_v41 import lora
    from atomrl.models.deepseek_v41.model import DSV41Model
    from tests.unit.models.deepseek_v41.test_model_vs_reference import (
        _config,
        _init,
        _token_map,
    )
    from tests.unit.models.deepseek_v41.test_stage import _rows

    whole = DSV41Model(_config(_rows()), token_map=torch.tensor(_token_map()))
    with torch.no_grad():
        _init(whole, 0)
    if lora_spec is not None:
        lora.attach(whole, lora_spec)
        with torch.no_grad():
            for name, p in whole.named_parameters():
                if name.endswith("lora_B.weight"):
                    p.copy_(
                        0.1
                        * torch.randn(
                            p.shape, generator=torch.Generator().manual_seed(len(name))
                        )
                    )
    return dsv41.megatron_model_class()(SimpleNamespace(), whole)


def _packed(seqs):
    """What ``_pp_forward_model`` hands V4.1 for a microbatch: the sequences end to end, and
    their boundaries (CP=1, and V4.1 needs no alignment tail)."""
    from types import SimpleNamespace

    ends = torch.tensor([s.numel() for s in seqs]).cumsum(0)
    cu = torch.cat([torch.zeros(1, dtype=torch.long), ends]).to(torch.int32)
    return torch.cat(seqs).unsqueeze(0), SimpleNamespace(cu_seqlens_q=cu)


def _three_sequences():
    from tests.unit.models.deepseek_v41.test_model_vs_reference import SEQLEN, TINY

    g = torch.Generator().manual_seed(3)
    # 5 is shorter than the window (8) and holds fewer compressed positions than index_topk
    # (4), so padding it changes how many slots the window and the indexer pick
    return [
        torch.randint(0, TINY["vocab_size"], (n,), generator=g)
        for n in (SEQLEN, SEQLEN - 7, 5)
    ]


@pytest.fixture
def stable_topk(monkeypatch):
    from atomrl.models.deepseek_v41 import ops

    monkeypatch.setattr(
        ops, "STABLE_TOPK", True
    )  # what the engine sets (dsv41_stable_topk)


def test_several_sequences_in_a_microbatch_compute_what_each_computes_alone(
    stable_topk,
):
    m, seqs = _wrapped_whole_model(), _three_sequences()
    with torch.no_grad():
        got = m(input_ids=_packed(seqs)[0], packed_seq_params=_packed(seqs)[1])
        alone = torch.cat(
            [
                m(input_ids=s.unsqueeze(0), packed_seq_params=_packed([s])[1])
                for s in seqs
            ],
            dim=1,
        )
    assert (
        got.shape == alone.shape == (1, sum(s.numel() for s in seqs), m.stage.cfg.dim)
    )
    torch.testing.assert_close(got, alone)


def test_a_padded_microbatch_trains_the_adapters_as_its_sequences_do_alone(stable_topk):
    from atomrl.models.deepseek_v41 import lora

    spec = lora.LoRASpec(
        rank=4, alpha=4, targets=("attn.wq_a", "attn.wo_b", "ffn.shared_experts.w3")
    )
    seqs = _three_sequences()
    tokens = sum(s.numel() for s in seqs)
    weights = torch.randn(
        1,
        tokens,
        _wrapped_whole_model().stage.cfg.dim,
        generator=torch.Generator().manual_seed(5),
    )

    def grads(batched):
        m = _wrapped_whole_model(spec)
        if batched:
            hidden = m(input_ids=_packed(seqs)[0], packed_seq_params=_packed(seqs)[1])
        else:
            hidden = torch.cat(
                [
                    m(input_ids=s.unsqueeze(0), packed_seq_params=_packed([s])[1])
                    for s in seqs
                ],
                dim=1,
            )
        (hidden * weights).sum().backward()
        return {n: p.grad.float() for n, p in m.named_parameters() if ".lora_" in n}

    got, want = grads(True), grads(False)
    assert got.keys() == want.keys() and len(got) == 8 * 3 * 2
    for name, g in want.items():
        assert g.norm() > 0, name
        # bf16 parameters: one rounding of the summed gradient differs, nothing more
        assert (got[name] - g).norm() / g.norm() < 1e-2, name


def test_a_stage_that_hands_over_a_stream_takes_one_sequence_per_microbatch():
    from types import SimpleNamespace

    from atomrl.models.deepseek_v41.model import DSV41Stage

    whole = _wrapped_whole_model().stage
    first = dsv41.megatron_model_class()(
        SimpleNamespace(), DSV41Stage(whole.cfg, 0, 4, token_map=whole.hasher.token_map)
    )
    seqs = _three_sequences()
    with torch.no_grad(), pytest.raises(NotImplementedError, match="only at PP=1"):
        first(input_ids=_packed(seqs)[0], packed_seq_params=_packed(seqs)[1])


def test_a_padded_bin_costs_its_rows_times_its_longest():
    from atomrl.engine.training.megatron_native_engine import MegatronNativeEngine

    bins = MegatronNativeEngine._build_padded_bins(
        [100, 400, 390, 50, 380, 900], budget=800
    )
    assert bins == [[5], [1, 2], [4, 0], [3]]
    lengths = [100, 400, 390, 50, 380, 900]
    for b in bins[1:]:
        assert len(b) * max(lengths[i] for i in b) <= 800


@pytest.mark.parametrize(
    "update_budget,log_prob_budget,want_update,want_log_probs",
    [(10240, 0, 10240, 10240), (10240, 20480, 10240, 20480), (0, 0, 21504, 21504)],
)
def test_the_log_prob_forward_packs_to_its_own_budget(
    update_budget, log_prob_budget, want_update, want_log_probs
):
    from types import SimpleNamespace

    from atomrl.engine.training.megatron_native_engine import MegatronNativeEngine

    engine = SimpleNamespace(
        _max_tokens_per_gpu=update_budget, _log_prob_max_tokens_per_gpu=log_prob_budget
    )
    assert MegatronNativeEngine._microbatch_budget(engine) == want_update
    assert (
        MegatronNativeEngine._microbatch_budget(engine, log_probs=True)
        == want_log_probs
    )
    assert "_build_microbatches(seqs, rows, log_probs=True)" in inspect.getsource(
        MegatronNativeEngine._pp_compute_log_probs
    )
    assert '"log_prob_max_tokens_per_gpu"' in inspect.getsource(
        MegatronNativeEngine.initialize
    )


def test_the_engine_can_empty_the_cache_after_the_log_probs_and_before_the_optimizer_step():
    """What a sleeping colocated rollout wakes into is what the passes leave cached; the
    optimizer's first step must not place its states in the update's cached segments."""
    from atomrl.engine.training.megatron_native_engine import MegatronNativeEngine

    assert '"empty_cache_between_passes"' in inspect.getsource(
        MegatronNativeEngine.initialize
    )
    log_probs = inspect.getsource(MegatronNativeEngine._pp_compute_log_probs)
    update = inspect.getsource(MegatronNativeEngine._pp_update_policy)
    assert (
        "_empty_cache_between_passes" in log_probs
        and "torch.cuda.empty_cache()" in log_probs
    )
    assert "_empty_cache_between_passes" in update
    assert update.index("torch.cuda.empty_cache()") < update.index(
        "self._step_optimizer()"
    )


@pytest.mark.parametrize("training,taken", [(False, True), (True, False)])
def test_the_wrapped_model_in_eval_mode_runs_the_log_prob_attention(
    monkeypatch, stable_topk, training, taken
):
    """The engine's log-prob pass puts the model in eval mode; an update keeps it in train mode."""
    from atomrl.models.deepseek_v41 import ops
    from tests.unit.models.deepseek_v41.test_ops import _csr_kernel

    calls = []
    monkeypatch.setattr(ops, "LOGPROB_ATTENTION", "atom")
    monkeypatch.setattr(
        ops, "_atom_sparse_attention_kernel", lambda: _csr_kernel(calls)
    )
    m, seqs = _wrapped_whole_model(), _three_sequences()
    m.train(training)
    with torch.no_grad():
        got = m(input_ids=_packed(seqs)[0], packed_seq_params=_packed(seqs)[1])
    assert bool(calls) is taken
    if taken:
        monkeypatch.setattr(ops, "LOGPROB_ATTENTION", "reference")
        with torch.no_grad():
            want = m(input_ids=_packed(seqs)[0], packed_seq_params=_packed(seqs)[1])
        torch.testing.assert_close(got, want, rtol=5e-2, atol=5e-2)


def test_expert_replicas_need_lora_and_take_this_stages_layers(tmp_path):
    import json
    import types

    counts = {str(layer): [100] + [1] * 15 for layer in range(6)}
    path = tmp_path / "counts.json"
    path.write_text(json.dumps(counts))
    tfcfg = types.SimpleNamespace(expert_model_parallel_size=4)
    spec = {"slots": 1, "counts": str(path)}

    assert dsv41.expert_replica_plans(None, tfcfg, 0, 6, lora=True) == {}
    with pytest.raises(ValueError, match="needs dsv41_lora"):
        dsv41.expert_replica_plans(spec, tfcfg, 0, 6, lora=False)
    with pytest.raises(ValueError, match="trains the experts"):
        dsv41.expert_replica_plans(spec, tfcfg, 0, 6, lora=True, routed_lora=True)
    plans = dsv41.expert_replica_plans(spec, tfcfg, 2, 5, lora=True)
    assert sorted(plans) == [2, 3, 4]
    assert all(len(h) == 1 for h in plans[2].hosted)
