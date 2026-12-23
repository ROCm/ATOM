# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Which GDN batches of the SGLang plugin reach aiter's fused decode / verify, on CPU.

aiter's entry points are faked, so these tests cover the layer's decision, what the
kernels are handed, and that a decode still snapshots SGLang's radix cache. The
kernels themselves run in tests/gpu/test_gdn_fused_decode.py.
"""

import logging
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

FLAG = "ATOM_ENABLE_GDN_FUSED_DECODE"
# One TP2 rank of a layer with 4 key and 12 value heads of dim 8, width-4 conv.
TP, HK, HV, DIM, WIDTH, SLOTS, LAYER = 2, 4, 12, 8, 4, 7, 5
K_DIM, V_DIM = HK // TP * DIM, HV // TP * DIM
CONV_DIM = 2 * K_DIM + V_DIM
BF16 = torch.bfloat16


@pytest.fixture(scope="module")
def mods():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            fused=load("atom.model_ops.fla_ops.gdn_fused_decode"),
            native=load("atom.model_ops.attention_gdn"),
            model=load("atom.models.qwen4_exp"),
            plugin=load("atom.plugin.sglang.attention_backend.attention_gdn"),
        )


@pytest.fixture
def build(mods, monkeypatch):
    monkeypatch.setattr(
        mods.native, "get_tp_group", lambda: SimpleNamespace(world_size=TP)
    )

    def layer(flag="1", bias=None, activation="silu", **kwargs):
        monkeypatch.setenv(FLAG, flag)
        kwargs.setdefault("flat_in_proj_rows", True)
        built = mods.plugin.SGLangGatedDeltaNet(
            hidden_size=16,
            num_k_heads=HK,
            num_v_heads=HV,
            head_k_dim=DIM,
            head_v_dim=DIM,
            key_dim=HK * DIM,
            value_dim=HV * DIM,
            dt_bias=torch.nn.Parameter(torch.zeros(HV // TP, dtype=BF16), False),
            A_log=torch.nn.Parameter(torch.zeros(HV // TP, dtype=BF16), False),
            conv1d=SimpleNamespace(
                weight=torch.zeros(CONV_DIM, 1, WIDTH, dtype=BF16), bias=bias
            ),
            activation=activation,
            layer_num=LAYER,
            **kwargs,
        )
        built.gdn_flydsl_policy = SimpleNamespace(decode=True)
        return built

    return layer


@pytest.fixture
def aiter_ops(mods, monkeypatch):
    """aiter's three entry points; `supported` is what its query answers."""
    ops = SimpleNamespace(supported=True, decode=[], verify=[], records=[], error=None)

    def record(kind):
        def launch(*args, qkvz_layout, **kwargs):
            assert qkvz_layout == "flat"
            assert kwargs.keys() <= ({"replay_records"} if kind == "verify" else set())
            getattr(ops, kind).append(args)
            ops.records.extend(kwargs.values())
            if ops.error is not None:
                raise ops.error

        return launch

    fused = mods.fused
    fused._warn_once.cache_clear()
    monkeypatch.setattr(
        fused, "gdn_fused_decode_supported", lambda *a, **kw: ops.supported
    )
    for kind in ("decode", "verify"):
        name = f"fused_qkvzba_conv1d_gated_delta_rule_{kind}_flydsl"
        monkeypatch.setattr(fused, name, record(kind))
    return ops


@pytest.fixture
def current(monkeypatch):
    """The plugin runtime imports SGLang; only its current-batch lookup is used."""
    holder = SimpleNamespace(batch=None)
    runtime = ModuleType("atom.plugin.sglang.runtime")
    runtime.get_current_forward_batch = lambda: holder.batch
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
    return holder


def _projections(tokens):
    qkvz = torch.randn(tokens, CONV_DIM + V_DIM).to(BF16)
    ba = torch.randn(tokens, 2 * HV // TP).to(BF16)
    b, a = ba.chunk(2, dim=-1)
    return SimpleNamespace(
        qkvz=qkvz,
        ba=ba,
        inputs=(qkvz[:, :CONV_DIM], b, a, torch.zeros(tokens, HV // TP, DIM)),
    )


def _same_view(actual, expected):
    return (
        actual.data_ptr() == expected.data_ptr()
        and actual.shape == expected.shape
        and actual.stride() == expected.stride()
    )


def _mode(kind):
    return SimpleNamespace(
        is_target_verify=lambda: kind == "verify",
        is_decode_or_idle=lambda: kind == "decode",
        is_extend=lambda: kind != "decode",
    )


@pytest.fixture
def decode(mods, monkeypatch, current):
    """Run one non-verify batch; record the unfused forward and the radix track."""
    pool = SimpleNamespace(
        conv=torch.zeros(SLOTS, CONV_DIM, WIDTH - 1),
        ssm=torch.zeros(SLOTS, HV // TP, DIM, DIM),
    )
    events = []
    monkeypatch.setattr(
        mods.native.GatedDeltaNet,
        "forward",
        lambda self, *args: events.append("unfused") or args[3],
    )
    monkeypatch.setattr(
        mods.plugin,
        "_track_mamba_radix_slots",
        lambda fb, layer: events.append(("track", layer)),
    )

    def run(layer, num_decodes=3):
        slots = torch.tensor([4, 0, 6], dtype=torch.int32)
        context = SimpleNamespace(
            attn_metadata=SimpleNamespace(
                gdn_metadata=SimpleNamespace(
                    num_decodes=num_decodes, non_spec_state_indices_tensor=slots
                )
            ),
            kv_cache_data={
                f"layer_{LAYER}": SimpleNamespace(
                    k_cache=pool.conv, v_cache=pool.ssm.transpose(-1, -2)
                )
            },
        )
        monkeypatch.setattr(mods.plugin, "get_forward_context", lambda: context)
        current.batch = SimpleNamespace(
            forward_mode=_mode("decode"), mamba_track_mask=torch.tensor([True])
        )
        rows = _projections(3)
        out = layer.forward(*rows.inputs, "layer")
        assert out is rows.inputs[3]
        return SimpleNamespace(rows=rows, slots=slots, out=out, pool=pool)

    run.events = events
    return run


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        ({}, True),
        ({"flag": "0"}, False),
        ({"flat_in_proj_rows": False}, False),
        ({"bias": torch.zeros(CONV_DIM)}, False),
        ({"activation": "gelu"}, False),
    ],
    ids=["on", "flag-off", "other-layout", "conv-bias", "not-silu"],
)
def test_layer_decides_when_built(build, kwargs, expected):
    layer = build(**kwargs)
    for hook in (layer.fused_decode, layer.fused_verify):
        assert (hook is not None) is expected
    assert layer.A_log.dtype == (torch.float32 if expected else BF16)


def test_a_bf16_checkpoint_loads_into_the_fp32_A_log(build):
    layer = build()
    address = layer.A_log.data_ptr()
    for value in (1.5, -2.25):  # the first load, then a weight update
        layer.A_log.data.copy_(torch.full((HV // TP,), value, dtype=BF16))
        assert layer.A_log.data_ptr() == address  # what a captured graph reads
        assert layer.A_log.tolist() == [value] * (HV // TP)


def test_decode_runs_one_fused_launch_then_tracks_the_radix_slots(
    build, aiter_ops, decode
):
    layer = build()
    run = decode(layer)
    assert decode.events == [("track", LAYER)]
    ((qkvz, ba, conv, weight, a_log, dt_bias, ssm, out, slots, heads),) = (
        aiter_ops.decode
    )
    assert _same_view(qkvz, run.rows.qkvz) and _same_view(ba, run.rows.ba)
    assert conv is run.pool.conv and _same_view(ssm, run.pool.ssm)
    assert weight.shape == (CONV_DIM, WIDTH)
    assert a_log is layer.A_log and dt_bias is layer.dt_bias
    assert out is run.out and slots is run.slots and heads == HK // TP


@pytest.mark.parametrize("case", ["flag-off", "rejected", "kv-pool", "not-decode"])
def test_other_batches_keep_the_unfused_forward(build, aiter_ops, decode, case):
    layer = build(flag="0" if case == "flag-off" else "1")
    aiter_ops.supported = case != "rejected"
    layer.gdn_flydsl_policy = SimpleNamespace(decode=case != "kv-pool")
    decode(layer, num_decodes=0 if case == "not-decode" else 3)
    assert not aiter_ops.decode
    assert decode.events == ["unfused", ("track", LAYER)]


def test_a_failed_launch_is_not_retried_unfused(build, aiter_ops, decode):
    aiter_ops.error = RuntimeError("launch failed")
    with pytest.raises(RuntimeError, match="launch failed"):
        decode(build())
    assert decode.events == []


@pytest.mark.parametrize(
    "case,route",
    [
        ("fused", "fused"),
        ("replay-fused", "fused"),
        # Admitted when the pool was laid out: aiter raises, no other verify reads VK.
        ("replay-rejected", "fused"),
        ("replay-kv-pool", "replayssm"),
        ("replay-flag-off", "replayssm"),
        ("flag-off", "batched"),
        ("rejected", "batched"),
        ("kv-pool", "batched"),
    ],
)
def test_verify_route(mods, monkeypatch, build, aiter_ops, current, case, route):
    draft = 4
    replay = case.startswith("replay")
    layer = build(flag="0" if case.endswith("flag-off") else "1")
    aiter_ops.supported = not case.endswith("rejected")
    # aiter's fused verify can replay only a VK checkpoint, the Triton one only KV.
    vk_pool = not case.endswith("kv-pool") and case != "replay-flag-off"
    layer.gdn_flydsl_policy = SimpleNamespace(decode=vk_pool)
    monkeypatch.setattr(mods.plugin, "replayssm_enabled", lambda: replay)
    ring = [object() for _ in range(6)]
    prepared = []
    monkeypatch.setattr(
        mods.plugin,
        "prepare_layer",
        lambda layer_num, pool, **kw: prepared.append((layer_num, pool, kw)) or ring,
    )
    unfused = []
    monkeypatch.setattr(
        layer, "_verify_replayssm", lambda **kw: unfused.append("replayssm")
    )
    monkeypatch.setattr(
        layer, "_verify_batched_ssm", lambda **kw: unfused.append("batched")
    )
    cache = SimpleNamespace(
        conv=[torch.zeros(SLOTS, CONV_DIM, WIDTH - 1)],
        temporal=torch.zeros(SLOTS, HV // TP, DIM, DIM),
        intermediate_ssm=object(),
        intermediate_conv_window=[object()],
    )
    slots = torch.tensor([3, 1, 2], dtype=torch.int32)
    current.batch = SimpleNamespace(
        forward_mode=_mode("verify"),
        mamba_track_mask=None,
        batch_size=2,
        spec_info=SimpleNamespace(draft_token_num=draft),
        attn_backend=SimpleNamespace(
            forward_metadata=SimpleNamespace(mamba_cache_indices=slots),
            req_to_token_pool=SimpleNamespace(mamba2_layer_cache=lambda _: cache),
        ),
    )
    rows = _projections(2 * draft)
    layer.forward(*rows.inputs, "layer")
    if route != "fused":
        assert unfused == [route] and not aiter_ops.verify
        return
    ((qkvz, ba, conv, _, _, _, ssm, out, used, *steps, z_out),) = aiter_ops.verify
    assert not unfused
    assert _same_view(qkvz, rows.qkvz) and _same_view(ba, rows.ba)
    assert conv is cache.conv[0] and ssm is cache.temporal
    assert out is rows.inputs[3] and used.tolist() == [3, 1]
    states, step_rows, windows, heads, num_draft_tokens = steps
    if replay:
        k, u, g, _, write_pos, _ = ring
        assert states is None and aiter_ops.records == [(k, u, g, write_pos)]
        ((layer_num, pool, kwargs),) = prepared
        assert layer_num == LAYER
        assert pool is current.batch.attn_backend.req_to_token_pool
        assert kwargs["vk_checkpoint"] and kwargs["max_query_len"] == draft
    else:
        assert states is cache.intermediate_ssm and not aiter_ops.records
    assert windows is cache.intermediate_conv_window[0]
    assert step_rows.tolist() == [0, 1] and step_rows.dtype == torch.int32
    assert (heads, num_draft_tokens) == (HK // TP, draft)
    assert z_out.shape == out.shape and z_out.data_ptr() != out.data_ptr()


@pytest.mark.parametrize(
    "case,vk",
    [
        ("admitted", True),
        ("flag-off", False),
        ("explicit-route", False),
        ("no-draft-window", False),
        ("rejected", False),
    ],
)
def test_replayssm_pool_is_vk_only_for_an_admitted_fused_verify(
    mods, monkeypatch, build, aiter_ops, case, vk
):
    """The Triton ReplaySSM verify reads the same bytes as KV: layout and verify are
    chosen together."""
    layer = build(flag="0" if case == "flag-off" else "1")
    layer.gdn_flydsl_policy = None
    if case == "explicit-route":
        monkeypatch.setenv("ATOM_REPLAYSSM_ROUTE", "serial")
    monkeypatch.setenv("ATOM_REPLAYSSM_CACHE_LEN", "16")
    plugin = mods.plugin
    # What SGLang resolved: the launch command may leave the draft tokens out.
    context = ModuleType("sglang.srt.runtime_context")
    window = None if case == "no-draft-window" else 4
    context.max_speculative_num_draft_tokens = lambda: window
    for name in ("sglang", "sglang.srt"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, context.__name__, context)
    monkeypatch.setattr(plugin, "replayssm_enabled", lambda: True)
    monkeypatch.setattr(plugin, "_flydsl_linear_impls", lambda: [layer])
    asked, seen = [], []

    def supported(*inputs, qkvz_layout, replay_records, num_draft_tokens):
        asked.append((inputs, replay_records, num_draft_tokens))
        return case != "rejected"

    def select(**kwargs):
        seen.append(kwargs["replayssm"])
        return SimpleNamespace(prefill=False, decode=not kwargs["replayssm"])

    monkeypatch.setattr(mods.fused, "gdn_fused_decode_supported", supported)
    monkeypatch.setattr("atom.model_ops.fla_ops.gdn_flydsl.select_policy", select)
    state = torch.zeros(1, SLOTS, HV // TP, DIM, DIM)
    conv = torch.zeros(1, SLOTS, CONV_DIM, WIDTH - 1, dtype=BF16)
    pool = SimpleNamespace(
        mamba_map={LAYER: 0},
        get_mamba_indices=None,
        mamba2_layer_index=lambda _: 0,
        mamba_pool=SimpleNamespace(
            mamba_cache=SimpleNamespace(conv=[conv], temporal=state)
        ),
    )
    batch = SimpleNamespace(req_to_token_pool=pool)
    plugin.SGLangGDNForwardContext._build_kv_cache_tensors(batch, batch)
    assert layer.gdn_flydsl_policy.decode is vk
    assert seen == [not vk]
    if case not in ("admitted", "rejected"):
        assert not asked
        return
    (((qkvz, ba, *_, heads), records, draft),) = asked
    assert qkvz.shape == (0, CONV_DIM + V_DIM) and ba.shape == (0, 2 * HV // TP)
    assert [tuple(r.shape) for r in records] == [
        (1, HV // TP, 16, DIM),
        (1, HV // TP, 16, DIM),
        (1, HV // TP, 16),
        (1,),
    ]
    assert (heads, draft) == (HK // TP, 4)


class _Projection(torch.nn.Module):
    """A column-parallel projection of one rank: a fresh row per token."""

    def __init__(self, _hidden_size, sizes, **_kwargs):
        super().__init__()
        self.width = sum(sizes) // TP

    def forward(self, x):
        self.rows = torch.randn(x.shape[0], self.width)
        return self.rows


class _Attention(torch.nn.Module):
    def __init__(self, *_args, **kwargs):
        super().__init__()
        self.kwargs = kwargs

    def forward(self, *inputs):
        self.inputs = inputs
        return inputs[3]


@pytest.mark.parametrize("quantized", [False, True], ids=["packed", "ptpc-fp8"])
def test_the_model_declares_and_passes_its_projection_rows(
    mods, monkeypatch, quantized
):
    """Without the declaration a set flag would do nothing, and say nothing."""
    model = mods.model
    for name, value in {
        "MergedColumnParallelLinear": _Projection,
        "LinearAttention": _Attention,
        "ColumnParallelLinear": lambda **kw: SimpleNamespace(
            weight=SimpleNamespace(data=torch.zeros(1, 1), weight_loader=None)
        ),
        "RowParallelLinear": lambda *a, **kw: torch.nn.Identity(),
        "Qwen4ExpRMSNormGated": lambda *a, **kw: lambda out, z: z,
        "is_per_token_fp8_linear": lambda linear: False,
        "_is_dynamic_ptpc_fp8": lambda policy: policy.is_quantized,
        "get_tensor_model_parallel_world_size": lambda: TP,
        "get_tensor_model_parallel_rank": lambda: 0,
    }.items():
        monkeypatch.setattr(model, name, value)
    fp8, bf16 = SimpleNamespace(is_quantized=True), SimpleNamespace(is_quantized=False)
    policies = SimpleNamespace(
        online_quant=False,
        get_layer_quant_config=lambda name: (
            fp8 if name[-3:] in ("qkv", "j_z") else bf16
        ),
    )
    layer = model.Qwen4ExpLinearAttention(
        SimpleNamespace(torch_dtype=torch.float32),
        SimpleNamespace(
            hidden_size=16,
            linear_num_key_heads=HK,
            linear_num_value_heads=HV,
            linear_key_head_dim=DIM,
            linear_value_head_dim=DIM,
            linear_conv_kernel_dim=WIDTH,
            hidden_act="silu",
            rms_norm_eps=1e-6,
        ),
        policies if quantized else None,
        prefix="model.layers.5.linear_attn",
    )
    assert layer.quantized_inputs is quantized
    assert layer.attn.kwargs["flat_in_proj_rows"] is True
    layer(torch.zeros(3, 16))
    mixed_qkv, b, _, _ = layer.attn.inputs
    qkvz, ba = mods.fused.in_proj_rows(mixed_qkv, b, V_DIM)
    if quantized:
        expected = layer.in_proj_qkvz.rows, layer.in_proj_ba.rows
    else:
        expected = layer.in_proj_qkvzba.rows.split([CONV_DIM + V_DIM, 2 * HV // TP], -1)
    assert _same_view(qkvz, expected[0]) and _same_view(ba, expected[1])


@pytest.mark.parametrize("copied", ["mixed_qkv", "b"])
def test_copied_projections_are_refused(mods, copied):
    mixed_qkv, b, _, _ = _projections(3).inputs
    if copied == "b":
        b = b.contiguous()
    else:
        mixed_qkv = mixed_qkv.contiguous()
    with pytest.raises(RuntimeError, match="out of bounds"):
        mods.fused.in_proj_rows(mixed_qkv, b, V_DIM)


@pytest.mark.parametrize(
    "replayssm,reason", [(True, "ATOM_REPLAYSSM_CACHE_LEN"), (False, "is off for")]
)
def test_an_enabled_flag_without_effect_is_reported_once(
    mods, monkeypatch, caplog, build, aiter_ops, decode, replayssm, reason
):
    layer = build()
    layer.gdn_flydsl_policy = SimpleNamespace(decode=False)
    monkeypatch.setattr(mods.plugin, "replayssm_enabled", lambda: replayssm)
    with caplog.at_level(logging.WARNING):
        # Under ReplaySSM a server only reaches this forward with its prefills.
        decode(layer, num_decodes=0)
        decode(layer, num_decodes=0)
    (record,) = [r for r in caplog.records if FLAG in r.getMessage()]
    assert reason in record.getMessage()
