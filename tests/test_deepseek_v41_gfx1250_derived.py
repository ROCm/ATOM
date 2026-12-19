# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The gfx1250 single-launch step's derived weights on the CPU: every copy it binds is made through
``gfx1250.derived.Derived`` and rebuilt in place after a weight sync to the bytes a cold bind of the new
weights gives; a weight pointer that is neither a parameter / buffer nor a registered derivation is refused at bind;
a deployment that takes rollout weight updates is refused.
"""

from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

from atom.models.deepseek_v41.mono.gfx1250 import config
from atom.models.deepseek_v41.mono.gfx1250.derived import Derived, StorageIndex
from atom.models.deepseek_v41.mono.kernels.dims import Dims
from atom.mono.runtime import deployment
from atom.mono.runtime.consensus import MonoUnsupported

try:  # weights.planes imports atom.model_ops.linear (aiter)
    from atom.models.deepseek_v41.mono.gfx1250 import tables
    from atom.models.deepseek_v41.mono.gfx1250.weights import layer as LW
    from atom.models.deepseek_v41.mono.gfx1250.weights import planes
except Exception:  # noqa: BLE001
    tables = LW = planes = None

needs_weights = pytest.mark.skipif(
    tables is None, reason="gfx1250 weights need atom.model_ops.linear (aiter)"
)
FP8 = torch.float8_e4m3fn


def _p(t):
    return nn.Parameter(t, requires_grad=False)


def _mod(**kw):
    m = nn.Module()
    for k, v in kw.items():
        setattr(m, k, v)
    return m


def _fp8(g, rows, k):
    r = torch.randint(0, 64, (rows, k), generator=g, dtype=torch.int32)
    s = torch.randint(0, 2, (rows, k), generator=g, dtype=torch.int32) << 7
    return _p((r | s).to(torch.uint8).view(FP8))


def _linear(g, rows, k):
    return _mod(
        weight=_fp8(g, rows, k),
        weight_scale=_p(
            torch.randint(
                118, 125, (rows // 32, k // 32), generator=g, dtype=torch.uint8
            )
        ),
    )


def _block(seed):
    """A V4.1 Block's parameters the layer row reads (the rank shard's shapes)."""
    g = torch.Generator().manual_seed(seed)
    rnd = lambda *s, dt=torch.float32: _p(torch.randn(*s, generator=g).to(dt))
    attn = _mod(
        wqkv_a=_linear(g, 1792, 5120),
        wq_b=_linear(g, 8192, 1280),
        wo_a=_linear(g, 2048, 4096),
        wo_b=_linear(g, 5120, 2048),
        q_norm=_mod(weight=rnd(1280, dt=torch.bfloat16)),
        kv_norm=_mod(weight=rnd(512, dt=torch.bfloat16)),
        attn_sink=rnd(16),
    )
    gate = _mod(
        weight=rnd(384, 5120, dt=torch.bfloat16), e_score_correction_bias=rnd(384)
    )
    return _mod(
        attn=attn,
        hc_ffn_fn=rnd(24, 20480),
        hc_ffn_scale=rnd(3),
        hc_ffn_base=rnd(24),
        ffn_norm=_mod(weight=rnd(5120, dt=torch.bfloat16)),
        ffn=_mod(gate=gate),
        hc_attn_fn=rnd(24, 20480),
        hc_attn_scale=rnd(3),
        hc_attn_base=rnd(24),
        attn_norm=_mod(weight=rnd(5120, dt=torch.bfloat16)),
    )


@needs_weights
def test_an_in_place_weight_is_not_copied():
    blk = _block(4)
    reg = Derived()
    front = LW.ffn_front(blk, reg, "L0")
    # f32 / bf16 already: the parameters themselves
    for k, src in (
        ("hsc", blk.hc_ffn_scale),
        ("gate", blk.ffn.gate.weight),
        ("gbias", blk.ffn.gate.e_score_correction_bias),
    ):
        assert front[k].data_ptr() == src.data_ptr()
    assert [it["name"] for it in reg.items] == ["L0.fn"]


def _fake_tables(mod, reg, **over):
    """A StepTables stand-in for ``_check_weights`` / ``refresh``: one WEIGHT key of each table."""
    t = NS(
        M=NS(FPTRS=["fnh", "R"], ATAB=["wqkv"], LKEYS=["iqw", "lflags", "engw", "wqb"]),
        ST=NS(TPTRS=["hw"]),
        CX=NS(CTPTRS=["mpw"]),
        zero_keys={"engw"},
        reg=reg,
        _modules=(mod,),
        dev=torch.device("cpu"),
        keep=[],
        _fill=lambda: None,
    )
    t.__dict__.update(over)
    t._weight_ptrs = lambda: tables.StepTables._weight_ptrs(t)
    t._check_weights = lambda: tables.StepTables._check_weights(t)
    return t


def _bound():
    mod = _mod(w=_p(torch.arange(64, dtype=torch.uint8)), v=_p(torch.ones(16)))
    reg = Derived()
    d = reg.derive(
        "d",
        lambda s, out: out.copy_(s.flip(0)),
        mod.w,
        out=torch.empty(64, dtype=torch.uint8),
    )
    c = reg.const("z", torch.zeros(8))
    src = {"fnh": mod.w.data[8:], "R": torch.zeros(4), "wqkv": d}
    rows = [[mod.w.data_ptr() + 16, 0, 0, d.data_ptr() + 4]]
    return mod, reg, d, c, src, rows


@needs_weights
def test_every_weight_pointer_is_a_parameter_a_derivation_or_a_constant():
    mod, reg, d, c, src, rows = _bound()
    t = _fake_tables(
        mod, reg, src=src, tsrc={"hw": c}, ctx_src={"mpw": d[4:]}, rows=rows
    )
    slots = t._check_weights()
    kinds = {w: k[0] for w, k in slots}
    assert kinds == {
        ("src", "fnh"): "param",
        ("src", "wqkv"): "derived",
        ("tsrc", "hw"): "const",
        ("ctx_src", "mpw"): "derived",
        ("row", 0, "iqw"): "param",
        ("row", 0, "wqb"): "derived",
    }


@needs_weights
@pytest.mark.parametrize("where", ["src", "row", "source"])
def test_a_copy_made_outside_the_registry_is_refused(where):
    mod, reg, d, c, src, rows = _bound()
    stray = mod.w.data.clone()  # (a copy nobody rebuilds after a sync)
    if where == "src":
        src["fnh"] = stray
    elif where == "row":
        rows[0][3] = stray.data_ptr()
    else:
        reg.derive(
            "e",
            lambda s, out: out.copy_(s),
            stray,
            out=torch.empty(64, dtype=torch.uint8),
        )
    t = _fake_tables(mod, reg, src=src, tsrc={"hw": c}, ctx_src={"mpw": d}, rows=rows)
    with pytest.raises(MonoUnsupported, match="neither a parameter"):
        t._check_weights()


def test_the_storage_index_classifies_views_of_products_and_parameters():
    mod = _mod(w=_p(torch.zeros(32)))
    reg = Derived()
    d = reg.derive("d", lambda s, out: out.copy_(s), mod.w, out=torch.empty(32))
    idx = StorageIndex([mod], reg)
    assert idx.classify(mod.w.data[3:].data_ptr()) == ("param", "w", 12)
    assert idx.classify(d[5:].data_ptr()) == ("derived", 0, 20)
    assert idx.classify(torch.zeros(4).data_ptr()) is None


@pytest.fixture
def cpu(monkeypatch):
    monkeypatch.setattr(deployment, "_gfx", lambda: "gfx1250")
    monkeypatch.setattr(deployment, "is_vllm", lambda: False)
    monkeypatch.setattr(deployment, "is_sglang", lambda: False)
    monkeypatch.setattr(deployment, "_uses_tr_hybrid", lambda c: False)
    monkeypatch.setattr(deployment, "pcp_group_size_of", lambda c: 1)
    monkeypatch.setattr(
        deployment, "_takes_weight_updates", lambda c: True
    )  # an RLHF runner


def _cfg():
    return NS(
        tensor_parallel_size=4,
        enable_expert_parallel=False,
        enable_dp_attention=False,
        parallel_config=NS(data_parallel_size=1),
        pipeline_parallel_size=1,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
        enable_tbo=False,
        enable_tbo_decode=False,
        compilation_config=NS(level=0),
        kv_cache_dtype="bf16",
        index_cache_dtype="fp8",
        speculative_config=NS(method="dspark", num_speculative_tokens=5),
        dspark=NS(confidence_schedule=False, ragged=False),
    )


def test_weight_updates_stay_refused(cpu):
    assert "rollout weight updates" in config.config_refusal(_cfg(), Dims)

