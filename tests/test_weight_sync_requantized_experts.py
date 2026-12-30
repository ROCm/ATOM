# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Full-precision experts into an MoE that holds them in FP8.

A trainer sends BF16. An online-quantized MoE keeps its routed experts in FP8
with a scale per block or per channel, and `weight_loader` would cast the
BF16 bytes into that buffer under the scale of the old weight. So a layer that
says it can (`requantizes_synced_experts`) is written through its
`requantize_expert_shard` on every route an expert takes, and one that cannot
is refused before the sync writes anything.

Most layers here are a stand-in that records what reaches it. The last
section drives the real `FusedMoE`, its load (`_online_quant`) and its sync
(`requantize_expert_shard`), with a CPU quantizer in place of AITER's, and
holds a sync to what a fresh load of the same weights writes; AITER's
quantizer and the relayout are covered on a GPU in
`test_rollout_expert_weight_sync.py`.
"""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter
from conftest import atom_config_double
from torch import nn

from atom.model_engine.collective_rpc import WeightReloadRefused
from atom.rollout.capabilities import CapabilityProviderMixin
from atom.rollout.weight_updater import WeightUpdaterMixin
from atom.utils.selector import Family

HIDDEN = 8
INTERMEDIATE = 4
EXPERTS = 2
FP8 = torch.float8_e4m3fn
E8M0 = torch.float8_e8m0fnu


class _Experts(nn.Module):
    """A FusedMoE's expert buffers and the two writers a sync can call."""

    def __init__(self, *, dtype=FP8, requantizes=True):
        super().__init__()
        self.w13_weight = nn.Parameter(
            torch.zeros(EXPERTS, 2 * INTERMEDIATE, HIDDEN, dtype=dtype),
            requires_grad=False,
        )
        self.w2_weight = nn.Parameter(
            torch.zeros(EXPERTS, HIDDEN, INTERMEDIATE, dtype=dtype),
            requires_grad=False,
        )
        self.w13_weight_scale = nn.Parameter(
            torch.ones(EXPERTS, 2 * INTERMEDIATE), requires_grad=False
        )
        self.w2_weight_scale = nn.Parameter(
            torch.ones(EXPERTS, HIDDEN), requires_grad=False
        )
        self.intermediate_size_per_partition = INTERMEDIATE
        self.expert_map = None
        self.num_redundant_experts = 0
        self._requantizes = requantizes
        self.loaded = []
        self.requantized = []

    def requantizes_synced_experts(self):
        return self._requantizes

    def _buffer_name(self, param):
        return "w13_weight" if param is self.w13_weight else "w2_weight"

    def weight_loader(self, param, tensor, weight_name="", shard_id="", expert_id=0):
        self.loaded.append((self._buffer_name(param), shard_id, expert_id))

    def requantize_expert_shard(
        self, param, tensor, shard_id, expert_id, *, rank_local=False
    ):
        self.requantized.append(
            (
                self._buffer_name(param),
                shard_id,
                expert_id,
                rank_local,
                tuple(tensor.shape),
                float(tensor.float().mean()),
            )
        )


class _MXFP8Experts(_Experts):
    """MXFP8 experts: one-byte E8M0 scales holding each expert as a block of
    rows, (experts * rows, padded K // 32), as the shuffled layout does."""

    def __init__(self):
        super().__init__()
        for name, rows in (
            ("w13_weight_scale", 2 * INTERMEDIATE),
            ("w2_weight_scale", HIDDEN),
        ):
            scale = torch.zeros(EXPERTS * rows, 8, dtype=torch.uint8).view(E8M0)
            setattr(self, name, nn.Parameter(scale, requires_grad=False))


def _model(experts):
    """One MoE layer, with the expert mapping `make_expert_params_mapping` builds."""
    mlp = nn.Module()
    mlp.experts = experts
    layer = nn.Module()
    layer.mlp = mlp
    model = nn.Module()
    model.layers = nn.ModuleList([layer])
    model.get_expert_mapping = lambda: [
        (
            "experts.w13_" if proj in ("gate_proj", "up_proj") else "experts.w2_",
            f"experts.{expert_id}.{proj}.",
            expert_id,
            shard_id,
        )
        for expert_id in range(EXPERTS)
        for shard_id, proj in (
            ("w1", "gate_proj"),
            ("w2", "down_proj"),
            ("w3", "up_proj"),
        )
    ]
    return model


def _updater(model):
    class _Updater(CapabilityProviderMixin, WeightUpdaterMixin):
        device = torch.device("cpu")
        label = "test"
        rank = 0
        world_size = 1
        config = atom_config_double()
        attn_family = Family.MHA
        attn_metadata_builder = SimpleNamespace(kv_release_refusal=None)

        def clear_kv_cache(self):
            pass

        def _rdma_receive_refusal(self):
            # RDMAWeightReceiverMixin's, for an engine without DP or PP.
            return self._reload_refusal()

    updater = _Updater()
    updater._init_weight_updater()
    updater.model = model
    return updater


@pytest.fixture
def relaid(monkeypatch):
    """The slices each sync handed to the relayout, in place of the aiter
    shuffle this runner cannot import."""
    seen = []

    def finalize(self):
        for (_module, param_name), arrived in self._expert_relayout_pending.items():
            seen.append(
                (param_name, {e: sorted(s) for e, s in sorted(arrived.items())})
            )
        self._expert_relayout_pending.clear()

    monkeypatch.setattr(WeightUpdaterMixin, "_finalize_expert_weight_sync", finalize)
    return seen


_PROJ_VALUE = {"gate_proj": 1.0, "up_proj": 2.0, "down_proj": 3.0}
_PROJ_SHARD = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}


def _trainer_tensors():
    """One BF16 tensor per (expert, projection), each holding its own value."""
    return [
        (
            f"layers.0.mlp.experts.{expert_id}.{proj}.weight",
            torch.full(
                (
                    (HIDDEN, INTERMEDIATE)
                    if proj == "down_proj"
                    else (INTERMEDIATE, HIDDEN)
                ),
                10.0 * expert_id + value,
                dtype=torch.bfloat16,
            ),
        )
        for expert_id in range(EXPERTS)
        for proj, value in _PROJ_VALUE.items()
    ]


def _every_expert(*shards):
    return {e: sorted(shards) for e in range(EXPERTS)}


# ── which layers a sync may write ─────────────────────────────────────────


def test_an_fp8_moe_that_requantizes_is_not_refused():
    assert _updater(_model(_Experts()))._reload_refusal() is None


def test_an_fp8_moe_that_cannot_is_refused_before_anything_is_written():
    experts = _Experts(requantizes=False)

    with pytest.raises(WeightReloadRefused, match="full-precision write cannot"):
        _updater(_model(experts)).update_weights(_trainer_tensors())

    assert experts.loaded == [] and experts.requantized == []


# ── every route an expert takes ───────────────────────────────────────────


def test_per_expert_tensors_are_requantized_not_cast(relaid):
    """The route a trainer that unfuses its experts takes, whole tensors."""
    experts = _Experts()

    updated = _updater(_model(experts)).update_weights(_trainer_tensors())

    assert updated == 3 * EXPERTS
    assert experts.loaded == [], "a BF16 tensor was cast into an FP8 buffer"
    assert sorted(experts.requantized) == sorted(
        (
            "w2_weight" if proj == "down_proj" else "w13_weight",
            _PROJ_SHARD[proj],
            expert_id,
            False,
            (HIDDEN, INTERMEDIATE) if proj == "down_proj" else (INTERMEDIATE, HIDDEN),
            10.0 * expert_id + value,
        )
        for expert_id in range(EXPERTS)
        for proj, value in _PROJ_VALUE.items()
    )
    assert relaid == [
        ("w13_weight", _every_expert("w1", "w3")),
        ("w2_weight", _every_expert("w2")),
    ]


def test_fused_trainer_tensors_are_requantized_per_expert(relaid):
    """(E, 2I, H) gate_up_proj and (E, H, I) down_proj hold this rank's slice
    already, and w13's first half is the gate."""
    experts = _Experts()
    gate_up = torch.cat(
        [
            torch.full((EXPERTS, INTERMEDIATE, HIDDEN), 1.0),
            torch.full((EXPERTS, INTERMEDIATE, HIDDEN), 2.0),
        ],
        dim=1,
    ).to(torch.bfloat16)
    down = torch.full((EXPERTS, HIDDEN, INTERMEDIATE), 3.0, dtype=torch.bfloat16)

    _updater(_model(experts)).update_weights(
        [
            ("layers.0.mlp.experts.gate_up_proj", gate_up),
            ("layers.0.mlp.experts.down_proj", down),
        ]
    )

    assert experts.loaded == []
    assert sorted(experts.requantized) == sorted(
        [
            ("w13_weight", "w1", e, True, (INTERMEDIATE, HIDDEN), 1.0)
            for e in range(EXPERTS)
        ]
        + [
            ("w13_weight", "w3", e, True, (INTERMEDIATE, HIDDEN), 2.0)
            for e in range(EXPERTS)
        ]
        + [
            ("w2_weight", "w2", e, True, (HIDDEN, INTERMEDIATE), 3.0)
            for e in range(EXPERTS)
        ]
    )
    assert relaid == [
        ("w13_weight", _every_expert("w1", "w3")),
        ("w2_weight", _every_expert("w2")),
    ]


def test_an_atom_named_buffer_is_requantized_per_expert(relaid):
    """A trainer mirroring ATOM's state dict sends the fused buffer under its
    own name, which used to be cast into it whole."""
    experts = _Experts()
    w13 = torch.cat(
        [
            torch.full((EXPERTS, INTERMEDIATE, HIDDEN), 1.0),
            torch.full((EXPERTS, INTERMEDIATE, HIDDEN), 2.0),
        ],
        dim=1,
    ).to(torch.bfloat16)

    _updater(_model(experts)).update_weights([("layers.0.mlp.experts.w13_weight", w13)])

    assert sorted(experts.requantized) == sorted(
        [
            ("w13_weight", "w1", e, True, (INTERMEDIATE, HIDDEN), 1.0)
            for e in range(EXPERTS)
        ]
        + [
            ("w13_weight", "w3", e, True, (INTERMEDIATE, HIDDEN), 2.0)
            for e in range(EXPERTS)
        ]
    )
    assert experts.w13_weight.float().eq(0).all(), "the BF16 bytes were copied in"
    assert relaid == [("w13_weight", _every_expert("w1", "w3"))]


@pytest.mark.parametrize(
    "leaf, shape",
    [
        ("gate_up_proj", (EXPERTS, 2 * 2 * INTERMEDIATE, HIDDEN)),
        ("down_proj", (EXPERTS, HIDDEN, 2 * INTERMEDIATE)),
    ],
)
def test_a_global_fused_tensor_is_refused_not_requantized_as_rank_0s(
    leaf, shape, relaid
):
    """This rank holds INTERMEDIATE of the 2 * INTERMEDIATE a TP2 layer has.
    `requantize_expert_shard` takes each expert's leading rows, so the global
    tensor was written as rank 0's shard on every rank, and nothing said so."""
    experts = _Experts()
    tensor = torch.ones(shape, dtype=torch.bfloat16)

    with pytest.raises(NotImplementedError, match="this rank's"):
        _updater(_model(experts)).update_weights(
            [(f"layers.0.mlp.experts.{leaf}", tensor)]
        )

    assert experts.requantized == [] and experts.loaded == []
    assert relaid == []


@pytest.mark.parametrize("dtype", [FP8, torch.float8_e5m2])
@pytest.mark.parametrize(
    "name, shape",
    [
        ("layers.0.mlp.experts.0.gate_proj.weight", (INTERMEDIATE, HIDDEN)),
        ("layers.0.mlp.experts.gate_up_proj", (EXPERTS, 2 * INTERMEDIATE, HIDDEN)),
        ("layers.0.mlp.experts.w13_weight", (EXPERTS, 2 * INTERMEDIATE, HIDDEN)),
    ],
    ids=["per_expert", "fused", "atom_named"],
)
def test_an_fp8_expert_is_refused_not_requantized(name, shape, dtype, relaid):
    """Requantizing FP8 values reads them as if they were the weight and drops
    the scale they were stored under, which no sync sends for experts."""
    experts = _Experts()
    tensor = torch.full(shape, 0.5).to(dtype)

    with pytest.raises(NotImplementedError, match="requantizes from full precision"):
        _updater(_model(experts)).update_weights([(name, tensor)])

    assert experts.requantized == [] and experts.loaded == []
    assert relaid == []


def test_a_bf16_moe_keeps_its_loader(relaid):
    """Requantizing is for FP8 buffers; a full-precision one takes what is sent."""
    experts = _Experts(dtype=torch.bfloat16)

    _updater(_model(experts)).update_weights(_trainer_tensors())

    assert experts.requantized == []
    assert len(experts.loaded) == 3 * EXPERTS


# ── what a sync counts as rewritten ───────────────────────────────────────


def test_a_full_sync_counts_the_scales_it_rewrote(relaid):
    """The load records an online-quantized MoE's scales as loaded, so a sync
    that has to rewrite every parameter needs them covered too. No trainer
    sends them; requantizing an expert rewrites its slice of both."""
    model = _model(_Experts())
    updater = _updater(model)
    updater._checkpoint_param_names = frozenset(n for n, _ in model.named_parameters())

    updater.update_weights(_trainer_tensors(), require_full=True)


def test_a_full_sync_still_misses_an_expert_nobody_sent(relaid):
    model = _model(_Experts())
    updater = _updater(model)
    updater._checkpoint_param_names = frozenset(n for n, _ in model.named_parameters())
    tensors = [(n, t) for n, t in _trainer_tensors() if ".experts.1." not in n]

    with pytest.raises(RuntimeError, match="w13_weight_scale"):
        updater.update_weights(tensors, require_full=True)


# ── MXFP8 experts: one-byte scales, a block of rows per expert ────────────


def test_an_mxfp8_full_sync_counts_each_experts_block_of_scale_rows(relaid):
    """A requantized expert rewrites its block of rows of the scale, so the
    scale is whole once every expert is, not once every row is."""
    model = _model(_MXFP8Experts())
    updater = _updater(model)
    updater._checkpoint_param_names = frozenset(n for n, _ in model.named_parameters())

    updater.update_weights(_trainer_tensors(), require_full=True)


def test_e8m0_expert_scales_leave_the_model_reloadable(tmp_path):
    """No sender sends the scales and a one-byte parameter is not written as
    sent: the MoE's requantizer rewrites them, so they do not refuse the sync."""
    import safetensors.torch

    updater = _updater(_model(_MXFP8Experts()))
    # A checkpoint directory, as a loaded model has: a checkpoint-format sync
    # checks every tensor against its safetensors.
    safetensors.torch.save_file({"x": torch.zeros(1)}, tmp_path / "model.safetensors")
    updater.config = atom_config_double(model=str(tmp_path))

    assert updater._unreloadable_params() == []
    report = updater.get_worker_capabilities()
    assert {"weight_reload", "fp8_weight_update"} <= set(report["features"])
    assert report["unavailable"] == {}


# ── the real FusedMoE: a sync writes what the load wrote ──────────────────

TP_SIZE, TP_RANK = 2, 1
REAL_HIDDEN = 128
# Whole intermediate size; a TP2 rank holds 128, the smallest a 128x128
# block-scaled layer accepts.
REAL_INTER = 256
REAL_LOCAL = REAL_INTER // TP_SIZE
OWN = slice(TP_RANK * REAL_LOCAL, (TP_RANK + 1) * REAL_LOCAL)


@pytest.fixture(scope="module")
def real():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            moe=load("atom.model_ops.moe"), config=load("atom.config")
        )


def _cpu_quant(weight, *, online_quant_type, online_quant_dtype):
    """AITER's online quantizer in torch: a scale per row, or per 128x128
    block, from the rows it is given."""
    w = weight.float()
    fmax = torch.finfo(online_quant_dtype).max
    if online_quant_type.name == "per_Token":
        scale = w.abs().amax(-1, keepdim=True).clamp_min(1e-6) / fmax
        return (w / scale).to(online_quant_dtype), scale
    rows, cols = w.shape
    blocks = w.reshape(rows // 128, 128, cols // 128, 128)
    scale = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-6) / fmax
    q = (blocks / scale[:, None, :, None]).reshape(rows, cols)
    return q.to(online_quant_dtype), scale


def _weights(seed):
    """Whole BF16 experts: gate and up (E, I, H), down (E, H, I)."""
    generator = torch.Generator().manual_seed(seed)

    def sample_normal(*shape):
        return torch.randn(*shape, generator=generator).to(torch.bfloat16)

    return (
        sample_normal(EXPERTS, REAL_INTER, REAL_HIDDEN),
        sample_normal(EXPERTS, REAL_INTER, REAL_HIDDEN),
        sample_normal(EXPERTS, REAL_HIDDEN, REAL_INTER),
    )


def _loaded(real, monkeypatch, quant_type, streaming, weights):
    """Rank TP_RANK of a TP2 FusedMoE whose BF16 checkpoint the load quantizes
    online, built as test_qwen4_exp_online_moe_padding builds one."""
    moe = real.moe
    config = real.config.QuantizationConfig()
    config.online_quant = True
    config.online_global_spec = moe.LayerQuantConfig(
        quant_dtype=moe.dtypes.fp8, quant_type=quant_type, quant_method="fp8"
    )
    prefix = "layers.0.mlp.experts"
    monkeypatch.setenv("ATOM_ONLINE_QUANT_STREAMING", str(int(streaming)))
    layer = object.__new__(moe.FusedMoE)
    nn.Module.__init__(layer)
    layer.prefix = prefix
    layer.quant_config = config
    layer.online_quant = True
    layer.layer_quant_config = config.get_layer_quant_config(prefix)
    layer.params_dtype = torch.bfloat16
    layer.source_is_nvfp4 = False
    layer.local_num_experts = EXPERTS
    layer.moe_parallel_config = SimpleNamespace(
        tp_size=TP_SIZE, tp_rank=TP_RANK, use_ep=False
    )
    layer.expert_map = None
    layer.expert_layout = SimpleNamespace(num_fused_shared_experts=0)
    layer.shared_expert_staging = None
    layer.intermediate_size_per_partition = REAL_LOCAL
    layer.hidden_size = REAL_HIDDEN
    layer.moe_config = SimpleNamespace(in_dtype=torch.bfloat16, hidden_dim=REAL_HIDDEN)
    layer.quant_method = moe.UnquantizedFusedMoEMethod(layer.moe_config)
    layer._stream_online_quant = moe.should_stream_online_quant(
        config, prefix, layer.layer_quant_config.quant_type, layer.params_dtype
    )
    assert layer._stream_online_quant is streaming
    layer._online_quant_gathered_w2 = None
    layer.moe_quant_params = {
        "num_experts": EXPERTS,
        "hidden_size": REAL_HIDDEN,
        "intermediate_size_per_partition": REAL_LOCAL,
        "params_dtype": torch.bfloat16,
        "weight_loader": layer.weight_loader,
    }
    layer.quant_method.create_weights(layer, **layer.moe_quant_params)
    layer.layer_name = prefix
    if streaming:
        # The stream loader's staging, materialized on the CPU.
        for name in ("w13_weight", "w2_weight"):
            replacement = nn.Parameter(
                torch.zeros_like(getattr(layer, name), device="cpu"),
                requires_grad=False,
            )
            replacement.weight_loader = layer.weight_loader
            setattr(layer, name, replacement)

    gate, up, down = weights
    for e in range(EXPERTS):
        layer._load_w13(layer.w13_weight.data[e], 0, "w1", gate[e], TP_RANK)
        layer._load_w13(layer.w13_weight.data[e], 0, "w3", up[e], TP_RANK)
        layer._load_w2(layer.w2_weight.data[e], 1, down[e], TP_RANK)
    gathered = []

    def all_gather(local, dim):
        gathered.append(dim)
        return down[len(gathered) - 1]

    monkeypatch.setattr(
        moe,
        "get_tp_group",
        lambda: SimpleNamespace(world_size=TP_SIZE, all_gather=all_gather),
    )
    monkeypatch.setattr(moe, "quant_weight_online", _cpu_quant)
    layer._online_quant()
    return layer


def _fp8_state(layer):
    return [
        t.detach().clone().view(torch.uint8) if t.element_size() == 1 else t.clone()
        for t in (
            layer.w13_weight,
            layer.w13_weight_scale,
            layer.w2_weight,
            layer.w2_weight_scale,
        )
    ]


def _sync_experts(layer, weights, route):
    """What each route hands `requantize_expert_shard`: the whole checkpoint
    tensors one per expert, or this rank's slices (the fused and ATOM-named
    routes)."""
    gate, up, down = weights
    rank_local = route == "rank_local"
    for e in range(EXPERTS):
        for shard_id, weight in (
            ("w1", gate[e][OWN] if rank_local else gate[e]),
            ("w3", up[e][OWN] if rank_local else up[e]),
        ):
            layer.requantize_expert_shard(
                layer.w13_weight, weight, shard_id, e, rank_local=rank_local
            )
        layer.requantize_expert_shard(
            layer.w2_weight,
            down[e][:, OWN] if rank_local else down[e],
            "w2",
            e,
            rank_local=rank_local,
        )


@pytest.mark.parametrize("route", ["per_expert", "rank_local"])
@pytest.mark.parametrize(
    "quant_name, streaming",
    [("per_1x128", False), ("per_Token", True)],
    ids=["per_1x128", "per_Token-streaming"],
)
def test_a_tp2_sync_writes_what_a_fresh_load_of_the_same_weights_writes(
    real, monkeypatch, quant_name, streaming, route
):
    """The TP slicing, the trim to intermediate_size_per_partition and both
    scale writes of the real requantizer, against the load's batched writer.
    A per-channel w2 is scaled over this rank's columns, as the streaming
    load scales it; before, a whole tensor was scaled over the whole row and
    a rank-local one refused mid-sync."""
    quant_type = getattr(real.moe.QuantType, quant_name)
    synced = _loaded(real, monkeypatch, quant_type, streaming, _weights(1))
    assert synced.requantizes_synced_experts()

    _sync_experts(synced, _weights(2), route)

    fresh = _loaded(real, monkeypatch, quant_type, streaming, _weights(2))
    for got, want in zip(_fp8_state(synced), _fp8_state(fresh)):
        assert torch.equal(got, want)


@pytest.mark.parametrize(
    "gathered", [True, None], ids=["gathered-at-load", "offline-checkpoint"]
)
def test_a_layer_whose_w2_scales_span_tp_is_refused_before_any_write(
    real, monkeypatch, gathered
):
    """Per-channel w2 scaled over whole rows across the TP ranks: by the load,
    which gathers w2 when it does not stream, or by offline quantization. A
    rank-local w2 cannot reproduce that, and the sender's form is not known
    before the first write, so the sync is refused before it, instead of
    failing at w2 after attention and w13 are written."""
    layer = _loaded(real, monkeypatch, real.moe.QuantType.per_Token, False, _weights(3))
    assert layer._online_quant_gathered_w2 is True
    layer._online_quant_gathered_w2 = gathered
    before = _fp8_state(layer)

    assert not layer.requantizes_synced_experts()
    with pytest.raises(WeightReloadRefused, match="ATOM_ONLINE_QUANT_STREAMING=1"):
        _updater(_model(layer)).update_weights(_trainer_tensors())

    for got, want in zip(_fp8_state(layer), before):
        assert torch.equal(got, want)


def _mxfp8_layer(real, *, intermediate, w13_scale, w2_scale, device="meta"):
    """A FusedMoE that holds its experts as MXFP8, with the scale shapes the
    arch's shuffle left."""
    moe = real.moe
    layer = object.__new__(moe.FusedMoE)
    nn.Module.__init__(layer)
    method = object.__new__(moe.Fp8MoEMethod)
    method.quant_type = moe.QuantType.per_1x32
    method.need_normalize_e4m3fn_to_e4m3fnuz = False
    layer.quant_method = method
    layer.intermediate_size_per_partition = intermediate
    layer.expert_layout = SimpleNamespace(num_fused_shared_experts=0)
    layer.shared_expert_staging = None
    layer.moe_parallel_config = SimpleNamespace(tp_size=2, tp_rank=0, use_ep=False)
    layer.expert_map = None
    layer.num_redundant_experts = 0
    layer._online_quant_gathered_w2 = False
    for name, shape in (
        ("w13_weight", (EXPERTS, 2 * intermediate, REAL_HIDDEN)),
        ("w2_weight", (EXPERTS, REAL_HIDDEN, intermediate)),
        ("w13_weight_scale", w13_scale),
        ("w2_weight_scale", w2_scale),
    ):
        if name.endswith("_scale"):
            tensor = torch.zeros(shape, dtype=torch.uint8, device=device).view(E8M0)
        else:
            tensor = torch.zeros(shape, dtype=torch.uint8, device=device).view(FP8)
        setattr(layer, name, nn.Parameter(tensor, requires_grad=False))
    method.quant_dtype = FP8
    return layer


# gfx950's shuffle: (experts * rows, K // 32 padded to 8).
_W13_ROWS, _W2_ROWS = EXPERTS * 2 * 64, EXPERTS * REAL_HIDDEN


@pytest.mark.parametrize(
    "intermediate, w13_scale, w2_scale, syncable",
    [
        (64, (_W13_ROWS, 8), (_W2_ROWS, 8), True),
        (64, (EXPERTS, 4, 256), (EXPERTS, 8, 64), False),
        (64, (_W13_ROWS, 4), (_W2_ROWS, 2), False),
        (48, (EXPERTS * 96, 8), (_W2_ROWS, 8), False),
    ],
    ids=["rows-per-expert", "n32k4-3d", "unpadded", "w2-columns-straddle-blocks"],
)
def test_mxfp8_experts_sync_only_where_each_expert_is_a_block_of_scale_rows(
    real, intermediate, w13_scale, w2_scale, syncable
):
    """The relayout rewrites one expert's block of scale rows; a scale laid out
    otherwise, or a w2 whose rank-local columns end mid-block, is refused
    before the sync writes anything."""
    layer = _mxfp8_layer(
        real, intermediate=intermediate, w13_scale=w13_scale, w2_scale=w2_scale
    )
    refusal = _updater(_model(layer))._reload_refusal()

    assert layer.requantizes_synced_experts() is syncable
    if syncable:
        assert refusal is None
    else:
        assert "full-precision write cannot" in refusal


def _coded_mxfp8_quant(weight, *, online_quant_type, online_quant_dtype):
    """MXFP8 quantization in torch whose E8M0 codes name the shard: every
    1x32 block of a shard filled with v gets the code v."""
    rows, cols = weight.shape
    code = int(weight.float().mean())
    q = torch.zeros(rows, cols, dtype=torch.uint8).view(online_quant_dtype)
    return q, torch.full((rows, cols // 32), code, dtype=torch.uint8)


_LOCAL = 64
_SHARDS = {"w1": 10, "w3": 20, "w2": 30}


def _shard(name, expert_id):
    shape = (REAL_HIDDEN, _LOCAL) if name == "w2" else (_LOCAL, REAL_HIDDEN)
    return torch.full(shape, float(_SHARDS[name] + expert_id), dtype=torch.bfloat16)


def _codes(scale):
    return scale.detach().view(torch.uint8)


def test_a_synced_mxfp8_expert_scale_lands_in_its_block_of_rows(real, monkeypatch):
    """The shuffled MXFP8 scale holds each expert as a block of rows,
    (experts * rows, K // 32 padded to 8); a sync writes an expert's row-major
    scale there, which its relayout then shuffles in place. Written at
    `scale[expert_id]`, a row of another expert's block, it corrupts both."""
    layer = _mxfp8_layer(
        real,
        intermediate=_LOCAL,
        w13_scale=(EXPERTS * 2 * _LOCAL, 8),
        w2_scale=(EXPERTS * REAL_HIDDEN, 8),
        device="cpu",
    )
    monkeypatch.setattr(real.moe, "quant_weight_online", _coded_mxfp8_quant)

    for e in range(EXPERTS):
        for name in ("w1", "w3"):
            layer.requantize_expert_shard(
                layer.w13_weight, _shard(name, e), name, e, rank_local=True
            )
        layer.requantize_expert_shard(
            layer.w2_weight, _shard("w2", e), "w2", e, rank_local=True
        )

    w13, w2 = _codes(layer.w13_weight_scale), _codes(layer.w2_weight_scale)
    k13, k2 = REAL_HIDDEN // 32, _LOCAL // 32
    for e in range(EXPERTS):
        gate = slice(e * 2 * _LOCAL, e * 2 * _LOCAL + _LOCAL)
        up = slice(gate.stop, gate.stop + _LOCAL)
        down = slice(e * REAL_HIDDEN, (e + 1) * REAL_HIDDEN)
        assert w13[gate, :k13].eq(10 + e).all() and w13[up, :k13].eq(20 + e).all()
        assert w2[down, :k2].eq(30 + e).all()
    assert w13[:, k13:].eq(0).all() and w2[:, k2:].eq(0).all(), "the padding moved"


def test_the_load_writes_an_mxfp8_expert_scale_into_the_experts_own_slice(
    real, monkeypatch
):
    """Before the layout the load's scale is per expert, (experts, rows,
    K // 32), and the load writes each shard's scale into its expert's slice."""
    layer = _mxfp8_layer(
        real,
        intermediate=_LOCAL,
        w13_scale=(EXPERTS, 2 * _LOCAL, REAL_HIDDEN // 32),
        w2_scale=(EXPERTS, REAL_HIDDEN, _LOCAL // 32),
        device="cpu",
    )
    monkeypatch.setattr(real.moe, "quant_weight_online", _coded_mxfp8_quant)
    per_1x32 = real.moe.QuantType.per_1x32

    for e in range(EXPERTS):
        for name in ("w1", "w3", "w2"):
            real.moe.FusedMoE._write_online_quant_shard(
                layer, e, name, _shard(name, e), per_1x32, FP8
            )

    w13, w2 = _codes(layer.w13_weight_scale), _codes(layer.w2_weight_scale)
    for e in range(EXPERTS):
        assert w13[e, :_LOCAL].eq(10 + e).all() and w13[e, _LOCAL:].eq(20 + e).all()
        assert w2[e].eq(30 + e).all()
