# SPDX-License-Identifier: MIT
"""The gfx942 rows seam (mhc_rows_gfx942.py): when it applies and that
v41_mhc_pre_delayed hands it the seam, on CPU with the kernels stubbed; and its
outputs against the Triton seam on a gfx942 GPU."""

import pytest
import torch
from aiter_stub import atom_without_aiter

ROWS_MIN, HC, MIX = 1024, 4, 24


@pytest.fixture(scope="module")
def mhc():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.deepseek_v41.mhc_pre_delayed")


def _common():
    return {
        "rms_eps": 1e-6,
        "hc_eps": 1e-6,
        "sinkhorn_iters": 20,
        "post_mult": 2.0,
        "norm_eps": 1e-6,
    }


def _applies_case(rows, hidden):
    return {
        "residual": torch.zeros(rows, HC, hidden, dtype=torch.bfloat16),
        "hc_fn": torch.zeros(MIX, HC * hidden),
        "norm_weight": torch.ones(hidden, dtype=torch.bfloat16),
        "sublayer_output": torch.zeros(rows, hidden, dtype=torch.bfloat16),
        "w_preshuffle_bf16": False,
        "fuse_quant": False,
    }


@pytest.mark.parametrize(
    "change, expected",
    [
        ({}, True),
        ({"env": "0"}, False),  # ATOM_DSV41_MHC_ROWS=0 keeps the backend
        ({"backend": "triton"}, False),  # forces Triton, gfx942 included
        ({"rows": ROWS_MIN - 1}, False),  # decode and short chunks
        ({"hidden": 768}, False),  # hidden not a multiple of 512
        ({"w_preshuffle_bf16": True}, False),  # packed BF16 fn: HIP backend
        ({"fuse_quant": True}, False),
        ({"fn_dtype": torch.bfloat16}, False),  # the GEMM splits an FP32 fn
        ({"sublayer_output": None}, True),  # a seam without a post
        ({"kernels": None}, False),  # hipcc failed: the backend decides
    ],
)
def test_rows_seam_applies(change, expected, monkeypatch, mhc):
    """applies() with the arch probe and the hipcc build stubbed."""
    rows_mod = mhc.mhc_rows_gfx942
    monkeypatch.setenv("ATOM_DSV41_MHC_ROWS", change.get("env", "1"))
    monkeypatch.setenv("ATOM_DSV41_MHC_BACKEND", change.get("backend", "auto"))
    monkeypatch.setattr(rows_mod, "_arch_ok", lambda: True)
    kernels = change.get("kernels", (object(), {}))
    monkeypatch.setattr(rows_mod, "_kernels", lambda device: kernels)
    case = _applies_case(change.get("rows", ROWS_MIN), change.get("hidden", 512))
    for key in ("w_preshuffle_bf16", "fuse_quant", "sublayer_output"):
        if key in change:
            case[key] = change[key]
    if "fn_dtype" in change:
        case["hc_fn"] = case["hc_fn"].to(change["fn_dtype"])
    assert rows_mod.applies(**case) is expected


def test_hilo_follows_in_place_weight_update(mhc):
    """The weight loader and WeightUpdater write hc_fn through .data.copy_(),
    which bumps no version: the next hi/lo split still uses the new values."""
    rows_mod = mhc.mhc_rows_gfx942
    fn = torch.nn.Parameter(torch.randn(MIX, HC * 512), requires_grad=False)
    rows_mod._hilo(fn)
    new = torch.randn_like(fn)
    fn.data.copy_(new)
    hilo = rows_mod._hilo(fn).float()
    torch.testing.assert_close(
        hilo[:MIX] + hilo[MIX : 2 * MIX], new, rtol=2**-14, atol=1e-6
    )
    assert not hilo[2 * MIX :].any()


@pytest.mark.parametrize("with_post", [True, False])
def test_seam_takes_rows_path_when_it_applies(with_post, monkeypatch, request, mhc):
    """v41_mhc_pre_delayed calls the rows seam ahead of the ASM and Triton
    seams, and returns its outputs in the seam's shapes."""
    rows, hidden = ROWS_MIN, 512
    calls = []

    def rows_seam(residual, *args, sublayer_output=None, **kwargs):
        calls.append("rows")
        return (
            residual.clone(),
            torch.zeros(rows, hidden),
            torch.zeros(rows, HC),
            torch.zeros(rows, HC),
            torch.zeros(rows, HC, HC),
        )

    def other(name):
        def kernel(*args, **kwargs):
            calls.append(name)
            raise AssertionError(f"{name} seam called")

        return kernel

    monkeypatch.setattr(mhc.mhc_rows_gfx942, "applies", lambda *a: True)
    monkeypatch.setattr(mhc.mhc_rows_gfx942, "pre_delayed_rows", rows_seam)
    monkeypatch.setattr(mhc, "mega_mhc", other("mega"))
    monkeypatch.setattr(mhc, "mhc_fused_post_pre_delayed_rmsnorm", other("triton"))
    monkeypatch.setattr(
        mhc, "mhc_fused_post_pre_delayed_asm_supported", lambda *a: True
    )
    mhc.use_asm_seam.cache_clear()
    request.addfinalizer(mhc.use_asm_seam.cache_clear)

    residual = torch.randn(1, rows, HC, hidden).bfloat16()
    pre = torch.full((1, rows, HC), 1 / HC)
    post_kw = (
        {
            "sublayer_output": torch.randn(1, rows, hidden).bfloat16(),
            "post_mix": torch.ones_like(pre),
            "combination": torch.eye(HC).expand(1, rows, HC, HC).contiguous(),
        }
        if with_post
        else {}
    )
    seam = getattr(mhc.v41_mhc_pre_delayed, "__wrapped__", mhc.v41_mhc_pre_delayed)
    out = seam(
        residual,
        pre,
        torch.randn(MIX, HC * hidden),
        torch.ones(3),
        torch.zeros(MIX),
        torch.ones(hidden),
        **_common(),
        **post_kw,
    )
    assert calls == ["rows"]
    shapes = [(1, rows, hidden), (1, rows, HC), (1, rows, HC), (1, rows, HC, HC)]
    if with_post:
        shapes.insert(0, tuple(residual.shape))
    assert [tuple(t.shape) for t in out] == shapes


def _gfx942_rows_ready():
    if not torch.cuda.is_available():
        return False
    try:
        from atom.model_ops.deepseek_v41 import mhc_rows_gfx942 as rows_mod

        return (
            rows_mod._arch_ok()
            and rows_mod._kernels(torch.cuda.current_device()) is not None
        )
    except ImportError:
        return False


@pytest.mark.skipif(not _gfx942_rows_ready(), reason="gfx942 rows seam kernels")
@pytest.mark.parametrize("with_post", [True, False])
@pytest.mark.parametrize("rows", [ROWS_MIN, 12288])  # both GEMM orientations
def test_rows_seam_matches_triton_seam(rows, with_post, monkeypatch, request):
    """The rows seam against the Triton seam at the model's hidden size. Same
    math in another order, so BF16 outputs may differ by an ULP, the gates
    barely."""
    from atom.model_ops.deepseek_v41 import mhc_pre_delayed as mhc

    request.addfinalizer(mhc.use_asm_seam.cache_clear)
    args, post_kw = _gpu_case(rows, with_post, "cuda")
    residual, fn, norm_weight = args[0], args[2], args[5]

    monkeypatch.setenv("ATOM_DSV41_MHC_ROWS", "1")
    monkeypatch.setenv("ATOM_DSV41_MHC_BACKEND", "auto")
    assert mhc.mhc_rows_gfx942.applies(
        residual, fn, norm_weight, post_kw.get("sublayer_output"), False, False
    )
    got = mhc.v41_mhc_pre_delayed(*args, **_common(), **post_kw)
    monkeypatch.setenv("ATOM_DSV41_MHC_BACKEND", "triton")
    mhc.use_asm_seam.cache_clear()
    assert not mhc.mhc_rows_gfx942.applies(
        residual, fn, norm_weight, post_kw.get("sublayer_output"), False, False
    )
    want = mhc.v41_mhc_pre_delayed(*args, **_common(), **post_kw)
    _assert_seams_close(got, want, with_post)


@pytest.mark.skipif(not _gfx942_rows_ready(), reason="gfx942 rows seam kernels")
@pytest.mark.parametrize("graph", [False, True])
def test_rows_seam_follows_in_place_weight_update(graph, monkeypatch, request):
    """hc_fn rewritten through .data.copy_(), as the weight loader and
    WeightUpdater do: the next call, or the next replay of a graph captured
    before the update, uses the new weights."""
    from atom.model_ops.deepseek_v41 import mhc_pre_delayed as mhc

    request.addfinalizer(mhc.use_asm_seam.cache_clear)
    args, post_kw = _gpu_case(ROWS_MIN, True, "cuda")
    fn = torch.nn.Parameter(args[2], requires_grad=False)
    args = (*args[:2], fn, *args[3:])
    monkeypatch.setenv("ATOM_DSV41_MHC_ROWS", "1")
    monkeypatch.setenv("ATOM_DSV41_MHC_BACKEND", "auto")
    mhc.use_asm_seam.cache_clear()
    assert mhc.mhc_rows_gfx942.applies(
        args[0], fn, args[5], post_kw["sublayer_output"], False, False
    )

    def seam():
        return mhc.v41_mhc_pre_delayed(*args, **_common(), **post_kw)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        got = seam()  # warm-up, and the old weights' result
    torch.cuda.current_stream().wait_stream(stream)
    if graph:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            got = seam()
    fn.data.copy_(torch.randn_like(fn) * 0.01)
    if graph:
        g.replay()
    else:
        got = seam()
    torch.cuda.synchronize()

    monkeypatch.setenv("ATOM_DSV41_MHC_BACKEND", "triton")
    mhc.use_asm_seam.cache_clear()
    _assert_seams_close(got, seam(), True)


@pytest.mark.skipif(
    not _gfx942_rows_ready() or torch.cuda.device_count() < 2,
    reason="two gfx942 GPUs",
)
def test_rows_seam_on_two_devices_in_one_process(monkeypatch, request):
    """Each device launches its own module handles, whichever device is
    current: the seam on cuda:1 runs while cuda:0 is current."""
    from atom.model_ops.deepseek_v41 import mhc_pre_delayed as mhc

    request.addfinalizer(mhc.use_asm_seam.cache_clear)
    monkeypatch.setenv("ATOM_DSV41_MHC_ROWS", "1")
    torch.cuda.set_device(0)
    for dev in ("cuda:0", "cuda:1"):
        args, post_kw = _gpu_case(ROWS_MIN, True, dev)
        monkeypatch.setenv("ATOM_DSV41_MHC_BACKEND", "auto")
        mhc.use_asm_seam.cache_clear()
        assert mhc.mhc_rows_gfx942.applies(
            args[0], args[2], args[5], post_kw["sublayer_output"], False, False
        )
        got = mhc.v41_mhc_pre_delayed(*args, **_common(), **post_kw)
        monkeypatch.setenv("ATOM_DSV41_MHC_BACKEND", "triton")
        mhc.use_asm_seam.cache_clear()
        with torch.cuda.device(dev):
            want = mhc.v41_mhc_pre_delayed(*args, **_common(), **post_kw)
        _assert_seams_close(got, want, True)


def _gpu_case(rows, with_post, dev):
    """Seam inputs at the model's hidden size: (args, post keyword args)."""
    torch.manual_seed(7)
    hidden = 5120
    residual = torch.randn(1, rows, HC, hidden, device=dev).bfloat16()
    pre = torch.softmax(torch.randn(1, rows, HC, device=dev), -1)
    fn = torch.randn(MIX, HC * hidden, device=dev) * 0.01
    scale = torch.rand(3, device=dev) + 0.5
    base = torch.randn(MIX, device=dev) * 0.2
    norm_weight = (1 + 0.1 * torch.randn(hidden, device=dev)).bfloat16()
    post_kw = (
        {
            "sublayer_output": torch.randn(1, rows, hidden, device=dev).bfloat16(),
            "post_mix": torch.rand(1, rows, HC, device=dev) * 2,
            "combination": torch.softmax(torch.randn(1, rows, HC, HC, device=dev), -1),
        }
        if with_post
        else {}
    )
    return (residual, pre, fn, scale, base, norm_weight), post_kw


def _assert_seams_close(got, want, with_post):
    """Same math in another order, so BF16 outputs may differ by an ULP, the
    gates barely."""
    n_bf16 = 2 if with_post else 1  # new residual (with a post) and normed
    for g, w in zip(got[:n_bf16], want[:n_bf16]):
        torch.testing.assert_close(g, w, rtol=2**-7, atol=2**-7)
    for g, w in zip(got[n_bf16:], want[n_bf16:]):
        torch.testing.assert_close(g, w, rtol=1e-3, atol=1e-4)
