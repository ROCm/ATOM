# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The matrix-product ReplaySSM verify (route "mm", `_replayssm_mm3_fwd_kernel`)
against the serial kernel it replaces, on both measured targets (gfx950 and
MI308X/gfx942).

On the same step the checkpoint (fp32 or BF16, flushing slots included) and the g
records match the serial kernel bit for bit, the k records to one BF16 ulp, and outputs and u records
agree at BF16 rounding. Every arm spies both kernels' launches, so each asserts which
kernel ran. The route choice itself (`resolve_replayssm_route`) is pinned clause by
clause on CPU in tests/model_ops/test_replayssm_launch_config.py."""

from types import SimpleNamespace

import pytest
import torch

from atom.model_ops.fla_ops import replayssm as replay

H, HV, D, CAP = 16, 48, 128, 16  # Qwen3.8-Flash-Next GDN, TP1
WINDOW = 4  # MTP 3


def _step(
    n,
    cursors,
    seed=0,
    window=WINDOW,
    *,
    h=H,
    hv=HV,
    cap=CAP,
    lens=None,
    use_qk_l2norm=True,
):
    g = torch.Generator(device="cuda").manual_seed(seed)
    slots = n + 2
    if lens is None:
        lens = [window - (i % 2) for i in range(n)]  # varlen: full and short windows
    t = sum(lens)
    write_pos = torch.zeros(slots, dtype=torch.int32, device="cuda")
    write_pos[1 : n + 1] = torch.tensor(cursors, dtype=torch.int32, device="cuda")
    state = {
        "ckpt": torch.randn(slots, hv, D, D, device="cuda", generator=g) * 0.05,
        "buf_k": (torch.randn(slots, hv, cap, D, device="cuda", generator=g) * 0.1).to(
            torch.bfloat16
        ),
        "buf_u": (torch.randn(slots, hv, cap, D, device="cuda", generator=g) * 0.1).to(
            torch.bfloat16
        ),
        "buf_g": -torch.rand(slots, hv, cap, device="cuda", generator=g) * 0.1,
    }
    inputs = {
        "q": torch.randn(1, t, h, D, device="cuda", generator=g).to(torch.bfloat16),
        "k": torch.randn(1, t, h, D, device="cuda", generator=g).to(torch.bfloat16),
        "v": (torch.randn(1, t, hv, D, device="cuda", generator=g) * 0.1).to(
            torch.bfloat16
        ),
        "g": -torch.rand(1, t, hv, device="cuda", generator=g) * 0.1,
        "beta": (torch.rand(1, t, hv, device="cuda", generator=g) * 0.5).to(
            torch.bfloat16
        ),
        "write_pos": write_pos,
        "slot_idx": torch.arange(1, n + 1, dtype=torch.int32, device="cuda"),
        "cu_seqlens": torch.tensor([0] + lens, device="cuda").cumsum(0).int(),
        "max_query_len": window,
        "use_qk_l2norm_in_kernel": use_qk_l2norm,
        "flush_arrivals": torch.zeros(slots, hv, dtype=torch.int32, device="cuda"),
        "flush_wait": replay.replayssm_flush_wait(),
    }
    return state, inputs


@pytest.fixture
def launches(monkeypatch):
    """Grids launched per kernel: {"mm": [...], "serial": [...]}."""
    calls = {"mm": [], "serial": []}
    for key, name in (
        ("mm", "_replayssm_mm3_fwd_kernel"),
        ("serial", "_replayssm_fwd_kernel"),
    ):
        kernel = getattr(replay, name)

        class Spy:
            def __getitem__(self, grid, key=key, kernel=kernel):
                calls[key].append(grid)
                return kernel[grid]

        monkeypatch.setattr(replay, name, Spy())
    return calls


def _run(state, inputs, route):
    state = {k: v.clone() for k, v in state.items()}
    out = replay.replayssm_gated_delta_rule(**inputs, **state, route=route)
    return out.float(), state


def _ran(launches, kernel):
    """Assert exactly one launch, of ``kernel``, since the last check."""
    other = "serial" if kernel == "mm" else "mm"
    assert len(launches[kernel]) == 1 and not launches[other], launches
    launches["mm"].clear()
    launches["serial"].clear()


@pytest.mark.arch("gfx950")
@pytest.mark.parametrize("ckpt_dtype", [torch.float32, torch.bfloat16])
def test_auto_resolves_to_mm_on_the_measured_shape(ckpt_dtype):
    state, _ = _step(2, [0, 5])
    route = replay.resolve_replayssm_route(
        "auto",
        max_query_len=WINDOW,
        num_v_heads=HV,
        head_k_dim=D,
        head_v_dim=D,
        ckpt_dtype=ckpt_dtype,
        record_dtype=state["buf_k"].dtype,
        cache_len=CAP,
    )
    assert route == "mm"


@pytest.mark.arch("gfx950")
@pytest.mark.parametrize(
    "n,cursors",
    [
        (3, [0, 5, 9]),
        (4, [0, 3, 8, 9]),  # 9: flushes (h + 2T > CAP)
        (17, [i % 12 for i in range(17)]),
        (34, [(3 * i) % 12 for i in range(34)]),
    ],
)
@pytest.mark.parametrize("ckpt_dtype", [torch.float32, torch.bfloat16])
def test_mm_verify_matches_serial(n, cursors, ckpt_dtype, launches):
    state, inputs = _step(n, cursors)
    # BF16: the state pool under mamba_ssm_dtype=bfloat16
    state["ckpt"] = state["ckpt"].to(ckpt_dtype)
    o_ref, ref = _run(state, inputs, "serial")
    _ran(launches, "serial")
    o_mm, mm = _run(state, inputs, "mm")
    _ran(launches, "mm")
    assert torch.equal(mm["ckpt"], ref["ckpt"])
    # k records: the l2 norm's fp32 sum runs in another order; at most one BF16 ulp.
    k_ref, k_mm = ref["buf_k"].float(), mm["buf_k"].float()
    assert ((k_mm - k_ref).abs() <= k_ref.abs() * 2.0**-7).all()
    assert torch.equal(mm["buf_g"], ref["buf_g"])
    scale = o_ref.abs().max()
    assert (o_mm - o_ref).abs().max() <= 1e-2 * scale
    u_ref, u_mm = ref["buf_u"].float(), mm["buf_u"].float()
    assert (u_mm - u_ref).abs().max() <= 1e-2 * u_ref.abs().max()


@pytest.mark.arch("gfx950")
@pytest.mark.parametrize("n,cursors", [(1, [3]), (2, [3, 9])])
def test_mm_route_runs_one_or_two_sequences_on_the_serial_kernel(n, cursors, launches):
    # MM_MIN_SEQS: at 1-2 sequences the serial kernel is as fast
    state, inputs = _step(n, cursors)
    o_ref, ref = _run(state, inputs, "serial")
    _ran(launches, "serial")
    o_mm, mm = _run(state, inputs, "mm")
    _ran(launches, "serial")
    assert torch.equal(o_mm, o_ref)
    for name in ref:
        assert torch.equal(mm[name], ref[name])


@pytest.mark.arch("gfx950")
@pytest.mark.parametrize(
    "change",
    ["window5", "fp16_ckpt", "fp16_records", "fp32_records"],
)
def test_unmeasured_shapes_resolve_off_mm_and_run_serial(change, launches):
    # the shapes valar-cop asked about, through the resolver into the real entry
    state, inputs = _step(4, [0, 1, 2, 3], window=5 if change == "window5" else 4)
    if change == "fp16_ckpt":
        state["ckpt"] = state["ckpt"].to(torch.float16)
    if change.endswith("_records"):
        dtype = torch.float16 if change == "fp16_records" else torch.float32
        state["buf_k"], state["buf_u"] = (
            state["buf_k"].to(dtype),
            state["buf_u"].to(dtype),
        )
    route = replay.resolve_replayssm_route(
        "auto",
        max_query_len=inputs["max_query_len"],
        num_v_heads=HV,
        head_k_dim=D,
        head_v_dim=D,
        ckpt_dtype=state["ckpt"].dtype,
        record_dtype=state["buf_k"].dtype,
        cache_len=CAP,
    )
    assert route == "auto"
    _run(state, inputs, route)
    _ran(launches, "serial")


@pytest.mark.arch("gfx950")
def test_sglang_ring_resolves_mm_and_matches_serial(monkeypatch, launches):
    # The SGLang plugin's path, with ATOM_REPLAYSSM_ROUTE=mm (its `auto` does
    # not take mm on gfx950 yet): the layer-major ring resolves the route when
    # it is allocated, and the verify runs on that ring's views with that route.
    from atom.plugin.sglang.attention_backend import gdn_replayssm as plugin

    monkeypatch.setattr(plugin, "install_sglang_replayssm_commit", lambda: None)
    monkeypatch.setenv("ATOM_REPLAYSSM_CACHE_LEN", str(CAP))
    monkeypatch.setenv("ATOM_REPLAYSSM_ROUTE", "mm")
    n = 34
    state, inputs = _step(n, [(3 * i) % 12 for i in range(n)])
    slots = state["ckpt"].shape[0]
    temporal = torch.zeros(2, slots, HV, D, D, device="cuda")
    pool = SimpleNamespace(
        mamba_map={5: 1},
        mamba_pool=SimpleNamespace(mamba_cache=SimpleNamespace(temporal=temporal)),
    )
    plugin.reset_replay_runtime_for_tests()
    try:
        bk, bu, bg, arrivals, cursor, wait = plugin.prepare_layer(
            5,
            pool,
            num_v_heads=HV,
            head_k_dim=D,
            head_v_dim=D,
            max_query_len=WINDOW,
            activation=inputs["q"],
        )
        route = plugin.replay_runtime().route
        assert route == "mm"
        ring = {"ckpt": temporal[1], "buf_k": bk, "buf_u": bu, "buf_g": bg}
        for name, view in ring.items():
            view.copy_(state[name])
        cursor.copy_(inputs["write_pos"])
        o_ref, ref = _run(state, inputs, "serial")
        _ran(launches, "serial")
        ring_inputs = {
            **inputs,
            "write_pos": cursor,
            "flush_arrivals": arrivals,
            "flush_wait": wait,
        }
        o_mm = replay.replayssm_gated_delta_rule(**ring_inputs, **ring, route=route)
        _ran(launches, "mm")
    finally:
        plugin.reset_replay_runtime_for_tests()
    assert torch.equal(ring["ckpt"], ref["ckpt"])
    assert torch.equal(ring["buf_g"], ref["buf_g"])
    k_ref, k_mm = ref["buf_k"].float(), ring["buf_k"].float()
    assert ((k_mm - k_ref).abs() <= k_ref.abs() * 2.0**-7).all()
    o_mm = o_mm.float()
    assert (o_mm - o_ref).abs().max() <= 1e-2 * o_ref.abs().max()
    u_ref, u_mm = ref["buf_u"].float(), ring["buf_u"].float()
    assert (u_mm - u_ref).abs().max() <= 1e-2 * u_ref.abs().max()


@pytest.mark.arch("gfx950")
@pytest.mark.parametrize("route", ["serial", "mm"])
def test_padded_rows_come_out_zero(route, launches):
    # a padded CUDA-graph batch: entry 1 is idle (PAD_SLOT_ID) and its rows must
    # come out zero whatever the destination held, as the serial kernel writes them
    state, inputs = _step(4, [0, 3, 8, 9])
    inputs["slot_idx"][1] = -1
    t = inputs["q"].shape[1]
    inputs["o"] = torch.full((t, HV, D), float("nan"), device="cuda").to(torch.bfloat16)
    o, _ = _run(state, inputs, route)
    _ran(launches, route)
    o = o.reshape(t, HV, D)
    bos, eos = inputs["cu_seqlens"][1].item(), inputs["cu_seqlens"][2].item()
    assert torch.equal(o[bos:eos], torch.zeros_like(o[bos:eos]))
    assert not o.isnan().any()


@pytest.mark.arch("gfx942")
@pytest.mark.parametrize("hv", [8, 16, 32], ids=["hv8", "hv16", "hv32"])
@pytest.mark.parametrize(
    "ckpt_dtype", [torch.float32, torch.bfloat16], ids=["fp32-ckpt", "bf16-ckpt"]
)
@pytest.mark.parametrize("use_qk_l2norm", [False, True], ids=["nonorm", "norm"])
def test_mi308x_mm_matches_serial_with_varlen_pad_and_mixed_flush(
    monkeypatch, hv, ckpt_dtype, use_qk_l2norm, launches
):
    """MI308X cache-32 parity: variable T in 1..4, PAD_SLOT_ID, mixed flush, custom scale."""
    lens = [1, 2, 3, 4, 4, 2, 3, 4]
    cursors = [0, 5, 10, 24, 25, 26, 12, 25]
    state, inputs = _step(
        len(lens),
        cursors,
        seed=4573 + hv,
        h=hv // 2,
        hv=hv,
        cap=32,
        lens=lens,
        use_qk_l2norm=use_qk_l2norm,
    )
    state["ckpt"] = state["ckpt"].to(ckpt_dtype)
    inputs["slot_idx"][2] = replay.PAD_SLOT_ID
    inputs["scale"] = 0.17

    monkeypatch.setattr(replay, "is_mi308x", lambda: True)
    route = replay.resolve_replayssm_route(
        "auto",
        max_query_len=WINDOW,
        num_v_heads=hv,
        head_k_dim=D,
        head_v_dim=D,
        ckpt_dtype=ckpt_dtype,
        record_dtype=torch.bfloat16,
        cache_len=32,
        auto_mm=("mi308x",),
    )
    assert route == "mm"

    o_ref, ref = _run(state, inputs, "serial")
    _ran(launches, "serial")
    o_mm, mm = _run(state, inputs, route)
    _ran(launches, "mm")

    assert torch.equal(mm["ckpt"], ref["ckpt"])
    assert torch.equal(mm["buf_g"], ref["buf_g"])
    k_ref, k_mm = ref["buf_k"].float(), mm["buf_k"].float()
    assert ((k_mm - k_ref).abs() <= k_ref.abs() * 2.0**-7).all()
    assert (o_mm - o_ref).abs().max() <= 1e-2 * o_ref.abs().max()
    u_ref, u_mm = ref["buf_u"].float(), mm["buf_u"].float()
    assert (u_mm - u_ref).abs().max() <= 1e-2 * u_ref.abs().max()
    bos, eos = inputs["cu_seqlens"][2].item(), inputs["cu_seqlens"][3].item()
    assert bool((o_mm[:, bos:eos] == 0).all())
