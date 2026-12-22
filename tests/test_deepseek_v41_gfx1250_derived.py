# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The gfx1250 single-launch step's derived weights on the CPU: every copy it binds is made through
``gfx1250.derived.Derived`` and rebuilt in place after a weight sync to the bytes a cold bind of the new
weights gives; a weight pointer that is neither a parameter / buffer nor a registered derivation is refused at bind;
the weight updater calls the hook; the deployment no longer refuses rollout weight updates."""

from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

from atom.models.deepseek_v41.mono.gfx1250 import config
from atom.models.deepseek_v41.mono.kernels.dims import Dims
from atom.mono.runtime import deployment
from atom.models.deepseek_v41.mono.gfx1250 import derived
from atom.mono.runtime.consensus import MonoUnsupported
from atom.models.deepseek_v41.mono.gfx1250.derived import Derived, StorageIndex

try:  # weights.planes imports atom.model_ops.linear (aiter)
    from atom.models.deepseek_v41.mono.gfx1250 import tables
    from atom.models.deepseek_v41.mono.gfx1250.weights import layer as LW
    from atom.models.deepseek_v41.mono.gfx1250.weights import planes
except Exception:  # noqa: BLE001
    tables = LW = planes = None

needs_weights = pytest.mark.skipif(tables is None, reason="gfx1250 weights need atom.model_ops.linear (aiter)")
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
        weight_scale=_p(torch.randint(118, 125, (rows // 32, k // 32), generator=g, dtype=torch.uint8)),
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
    gate = _mod(weight=rnd(384, 5120, dt=torch.bfloat16), e_score_correction_bias=rnd(384))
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


@torch.no_grad()
def _to_w1(model, inverse=False):
    """An element-wise change of every parameter that keeps its layout (so it commutes with every relayout): FP8 bytes
    xor 0x81 (sign and the mantissa's last bit), E8M0 codes xor 1, floats x -2 (inverse x -0.5: exact)."""
    for name, p in model.named_parameters():
        if p.element_size() == 1:
            p.data.view(torch.uint8).bitwise_xor_(1 if "scale" in name else 0x81)
        else:
            p.data.mul_(-0.5 if inverse else -2.0)


def _bytes(t):
    return t.detach().contiguous().view(-1).view(torch.uint8).clone()


@needs_weights
def test_a_rebuild_gives_the_cold_bind_of_the_new_weights(monkeypatch):
    monkeypatch.setattr(planes, "stored_preshuffled", lambda linear: True)  # (the gfx1250 loader's FP8 layout)
    blk, nxt = _block(1), _block(2)
    model = _mod(a=blk, b=nxt)
    reg = Derived()
    row = LW.layer_row(blk, reg, "L0", nxt)
    w0 = {k: _bytes(v) for k, v in row.items()}
    ptrs = {k: v.data_ptr() for k, v in row.items()}
    # the copies: the four FP8 matrices, qnw, kvnw, the two hi / lo pairs
    assert [it["name"] for it in reg.items] == [
        "L0.wqkv", "L0.wqb", "L0.woa", "L0.wob", "L0.qnw", "L0.kvnw", "L0.fn", "L0.afn"
    ]
    _to_w1(model)
    cold = LW.layer_row(blk, Derived(), "L0", nxt)
    # (no rebuild yet: every copy is stale -- the bug a sync without the hook has)
    stale = [k for k in row if not torch.equal(_bytes(row[k]), _bytes(cold[k]))]
    assert set(stale) == {"wqkv", "wqb", "woa", "wob", "qnw", "kvnw", "fnh", "fnl", "afnh", "afnl"}
    reg.rebuild()
    for k in row:
        assert torch.equal(_bytes(row[k]), _bytes(cold[k])), k
        assert row[k].data_ptr() == ptrs[k], k
    _to_w1(model, inverse=True)
    reg.rebuild()
    for k in row:
        assert torch.equal(_bytes(row[k]), w0[k]), k


@needs_weights
def test_the_shared_plane_rebuilds_into_its_own_storage(monkeypatch):
    monkeypatch.setattr(planes, "stored_preshuffled", lambda linear: True)
    g = torch.Generator().manual_seed(3)
    shared = _mod(gate_up_proj=_linear(g, 2 * planes.I, planes.H), w2=_linear(g, planes.H, planes.I))
    reg = Derived()
    plane = planes.pack_shared(shared, reg, "L0.shplane")
    ptr = plane.data_ptr()
    _to_w1(shared)
    cold = planes.pack_shared(shared, Derived(), "L0.shplane")
    assert not torch.equal(plane, cold)
    reg.rebuild()
    assert torch.equal(plane, cold) and plane.data_ptr() == ptr


@needs_weights
def test_an_in_place_weight_is_not_copied():
    blk = _block(4)
    reg = Derived()
    front = LW.ffn_front(blk, reg, "L0")
    # f32 / bf16 already: the parameters themselves
    for k, src in (("hsc", blk.hc_ffn_scale), ("gate", blk.ffn.gate.weight), ("gbias", blk.ffn.gate.e_score_correction_bias)):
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
    d = reg.derive("d", lambda s, out: out.copy_(s.flip(0)), mod.w, out=torch.empty(64, dtype=torch.uint8))
    c = reg.const("z", torch.zeros(8))
    src = {"fnh": mod.w.data[8:], "R": torch.zeros(4), "wqkv": d}
    rows = [[mod.w.data_ptr() + 16, 0, 0, d.data_ptr() + 4]]
    return mod, reg, d, c, src, rows


@needs_weights
def test_every_weight_pointer_is_a_parameter_a_derivation_or_a_constant():
    mod, reg, d, c, src, rows = _bound()
    t = _fake_tables(mod, reg, src=src, tsrc={"hw": c}, ctx_src={"mpw": d[4:]}, rows=rows)
    slots = t._check_weights()
    kinds = {w: k[0] for w, k in slots}
    assert kinds == {
        ("src", "fnh"): "param", ("src", "wqkv"): "derived", ("tsrc", "hw"): "const",
        ("ctx_src", "mpw"): "derived", ("row", 0, "iqw"): "param", ("row", 0, "wqb"): "derived",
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
        reg.derive("e", lambda s, out: out.copy_(s), stray, out=torch.empty(64, dtype=torch.uint8))
    t = _fake_tables(mod, reg, src=src, tsrc={"hw": c}, ctx_src={"mpw": d}, rows=rows)
    with pytest.raises(MonoUnsupported, match="neither a parameter"):
        t._check_weights()


@needs_weights
def test_a_refresh_follows_a_weight_that_moved():
    mod, reg, d, c, src, rows = _bound()
    t = _fake_tables(mod, reg, src=src, tsrc={"hw": c}, ctx_src={"mpw": d}, rows=rows, tp=torch.zeros(1, dtype=torch.int64))
    t._weight_slots = t._check_weights()
    mod.w.data = torch.arange(64, dtype=torch.uint8) * 3  # (a sync that rebinds .data: another storage)
    st = tables.StepTables.refresh(t)
    assert st["moved"] == 1
    assert torch.equal(d, (torch.arange(64, dtype=torch.uint8) * 3).flip(0))  # rebuilt from the new storage, in place
    assert t.rows[0][0] == mod.w.data_ptr() + 16
    assert t.src["fnh"].data_ptr() == mod.w.data_ptr() + 8
    assert t.tp.tolist() == [c.data_ptr()]


def test_the_storage_index_classifies_views_of_products_and_parameters():
    mod = _mod(w=_p(torch.zeros(32)))
    reg = Derived()
    d = reg.derive("d", lambda s, out: out.copy_(s), mod.w, out=torch.empty(32))
    idx = StorageIndex([mod], reg)
    assert idx.classify(mod.w.data[3:].data_ptr()) == ("param", "w", 12)
    assert idx.classify(d[5:].data_ptr()) == ("derived", 0, 20)
    assert idx.classify(torch.zeros(4).data_ptr()) is None


def test_the_refresh_hook_reaches_live_runners_only():
    class R:
        n = 0

        def refresh(self):
            R.n += 1

    derived._REFRESHERS.clear()
    r = R()
    derived.register_refresher(r.refresh)
    assert derived.refresh_derived_weights() == 1 and R.n == 1
    del r
    assert derived.refresh_derived_weights() == 0


def test_the_installed_hook_rebuilds_after_a_sync(monkeypatch):
    from atom.rollout.weight_updater import WeightUpdaterMixin

    calls = []
    monkeypatch.setattr(derived, "refresh_derived_weights", lambda: calls.append(1) or 0)

    class U(WeightUpdaterMixin):
        device, label, rank, world_size = torch.device("cpu"), "test", 0, 1

        def clear_kv_cache(self):
            calls.append("kv")

    from atom.models.deepseek_v41.mono.gfx1250 import rollout

    u = U()
    u.model = nn.Module()
    u.update_weights([])
    assert calls == ["kv"]  # not installed: nothing rebuilt
    calls.clear()
    assert rollout.install_rollout_hooks(NS(model_runner=u, cache=None))
    u.clear_kv_cache = lambda: calls.append("kv")  # (the hook's KV clear is tested in attentions/deepseek_v41/test_gfx1250_rollout_hooks)
    u.update_weights([])
    assert calls == [1, "kv"]  # the rebuild before the KV clear, once a sync


@pytest.fixture
def cpu(monkeypatch):
    monkeypatch.setattr(deployment, "_gfx", lambda: "gfx1250")
    monkeypatch.setattr(deployment, "is_vllm", lambda: False)
    monkeypatch.setattr(deployment, "is_sglang", lambda: False)
    monkeypatch.setattr(deployment, "_uses_tr_hybrid", lambda c: False)
    monkeypatch.setattr(deployment, "pcp_group_size_of", lambda c: 1)
    monkeypatch.setattr(deployment, "_takes_weight_updates", lambda c: True)  # an RLHF runner


def _cfg():
    return NS(
        tensor_parallel_size=4, enable_expert_parallel=False, enable_dp_attention=False,
        parallel_config=NS(data_parallel_size=1), pipeline_parallel_size=1, decode_context_parallel_size=1,
        prefill_context_parallel_size=1, enable_tbo=False, enable_tbo_decode=False, compilation_config=NS(level=0),
        kv_cache_dtype="bf16", index_cache_dtype="fp8", speculative_config=NS(method="dspark", num_speculative_tokens=5),
        dspark=NS(confidence_schedule=False, ragged=False),
    )


def test_a_runner_that_takes_weight_updates_is_served(cpu):
    assert config.config_refusal(_cfg(), Dims) is None
    # (the shared refusal itself stays: the other mono models' copies are not rebuilt)
    assert any("rollout weight updates" in str(c[1]) and not c[0] for c in deployment.common_refusals(_cfg(), Dims, (4,)))


def test_without_the_hook_weight_updates_stay_refused(cpu, monkeypatch):
    monkeypatch.setattr(config, "_rebuilds_after_sync", lambda: False)
    assert "rollout weight updates" in config.config_refusal(_cfg(), Dims)


def test_products_made_in_inference_mode_rebuild_outside_it():
    """The runner is built in a forward (ModelRunner.forward runs in torch.inference_mode), so its products are
    inference tensors; the rollout hook runs outside any forward (the 11-28 TP4 failure: "Inplace update to inference
    tensor outside InferenceMode is not allowed")."""
    mod = _mod(w=_p(torch.arange(16, dtype=torch.float32)))
    with torch.inference_mode():
        reg = Derived()
        d = reg.derive("d", lambda s, out: out.copy_(s * 2), mod.w, out=torch.empty(16))
    assert d.is_inference()
    mod.w.data.mul_(-1.0)
    reg.rebuild()
    assert torch.equal(d, mod.w.data * 2)
