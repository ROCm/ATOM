# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""SimWAM's Wan2.2 VAE (WanVideoVAE38) at NAVSIM GRPO's shapes with LumenConfig(aiter_conv=True).

The GRPO rollout (and the navtest action-only eval) encodes one 384x672 frame per
sample and never decodes, so that 1-frame encode is what is tested.

    SIMWAM_DIR=... WAN22_VAE=... HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0 python -m pytest -q test_wan22_vae.py

CPU: the model's structure and shapes, and which modules the patch binds. GPU
(aiter with Triton conv3d): the patch against the stock model at rtol = atol =
1e-5, with every call counted as aiter or torch so that a silent fallback cannot
pass. Everything here skips without a SimWAM checkout.
"""

import copy
import importlib.util
import logging
import os
import sys
import types

import pytest
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_vae as VV
import wan22_vae as W

_CONV_PY = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__), "..", "..", "..", "atomrl", "lumen", "ops", "conv.py"
    )
)
RTOL = ATOL = 1e-5
logger = logging.getLogger(__name__)


def _simwam():
    pytest.importorskip("einops")
    try:
        return W.wan_video_vae()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))


def _lumen_gpu():
    """``atomrl.lumen.ops.conv`` with aiter's Triton conv behind it, or skip."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    return pytest.importorskip("atomrl.lumen.ops.conv")


def _weights():
    path = os.environ.get("WAN22_VAE", "/work/models/Wan2.2-TI2V-5B/Wan2.2_VAE.pth")
    if not os.path.isfile(path):
        pytest.skip(f"{path} not found (Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth)")
    return path


# --- CPU -------------------------------------------------------------------------


def test_conv_py_is_lumens_conv_module():
    """The examples sit beside the package (atomrl/lumen/examples, atomrl/atomrl/lumen),
    so the path climbs to atomrl/ and back down into the package."""
    assert os.path.isfile(_CONV_PY)
    assert _CONV_PY.endswith(
        os.path.join("atomrl", "atomrl", "lumen", "ops", "conv.py")
    )


class _DilatedGroupedVAE(nn.Module):
    """conv_signatures' interface (``.model.encode(x, scale)``, ``.scale``) over four
    Conv2d: two alike but for dilation, one grouped."""

    def __init__(self):
        super().__init__()
        self.model = self
        self.scale = None
        self.stem = nn.Conv2d(3, 4, 1)
        self.plain = nn.Conv2d(4, 4, 3, padding=1)
        self.dilated = nn.Conv2d(4, 4, 3, padding=1, dilation=2)
        self.grouped = nn.Conv2d(4, 4, 3, padding=1, groups=2)

    def encode(self, x, scale):
        h = self.stem(x[:, :, 0])
        return self.plain(h), self.dilated(h), self.grouped(h)


def test_conv_signatures_key_dilation_and_groups():
    sigs = W.conv_signatures(_DilatedGroupedVAE())
    assert len(sigs) == 4
    assert {sig[5:] for sig in sigs} == {((1, 1), 1), ((2, 2), 1), ((1, 1), 2)}


def test_ternary_case_rebuilds_dilation_and_groups():
    x_shape = (1, 4, 9, 11)
    for sig in [
        (2, x_shape, (4, 4, 3, 3), (1, 1), (1, 1), (2, 2), 1),
        (2, x_shape, (4, 2, 3, 3), (1, 1), (1, 1), (1, 1), 2),
        (3, (1, 4, 3, 9, 11), (6, 2, 1, 3, 3), (1, 2, 2), (0, 1, 1), (1, 2, 1), 2),
    ]:
        conv, x, ref = W.ternary_conv_case(sig, torch.Generator().manual_seed(0))
        assert (tuple(conv.dilation), conv.groups) == sig[5:]
        assert tuple(conv.weight.shape) == sig[2]
        with torch.no_grad():
            assert torch.equal(conv(x.float()).bfloat16(), ref)


def test_verify_counts_non_finite_as_failure():
    want = torch.zeros(2, 4)
    for bad in (float("nan"), float("inf"), float("-inf")):
        got = want.clone()
        got[0, 1] = bad
        assert VV.compare(got, want)[1] == 1
        assert VV.compare(want, got)[1] == 1
        assert not VV.encode_ok({"aiter": 30, "torch": 0}, got)
    assert VV.compare(want, want)[1] == 0
    assert VV.encode_ok({"aiter": 30, "torch": 0}, want)
    assert not VV.encode_ok({"aiter": 29, "torch": 1}, want)


def test_structure_and_shapes_match_navsim():
    """Full width on the meta device: SimWAM NAVSIM's VAE and its shapes."""
    V = _simwam()
    with torch.device("meta"):
        vae = V.WanVideoVAE38()
    m = vae.model
    assert sum(p.numel() for p in vae.parameters()) == 704_688_668  # 0.70B
    assert (vae.z_dim, vae.upsampling_factor, vae.temporal_downsample_factor) == (
        48,
        16,
        4,
    )
    # 16x spatial = patchify 2 (12 input channels) and three 2x downsamples.
    assert m.encoder.conv1.in_channels == 12
    assert (
        sum(
            isinstance(r, V.Resample) and r.mode.startswith("downsample")
            for r in m.encoder.modules()
        )
        == 3
    )
    assert sum(type(c) is V.CausalConv3d for c in vae.modules()) == 62
    assert sum(type(c) is nn.Conv2d for c in vae.modules()) == 10

    flops = []
    for c in W.convs(vae):

        def _conv_forward(self, x, w, b, _orig=c._conv_forward):
            y = _orig(x, w, b)
            flops.append(y.numel() * w[0].numel() * 2)
            return y

        c._conv_forward = types.MethodType(_conv_forward, c)

    def run(fn, shape):
        flops.clear()
        with torch.no_grad():
            out = fn(torch.empty(shape, device="meta"), vae.scale)
        return tuple(out.shape), len(flops), sum(flops)

    # Convolution calls and FLOPs of one GRPO (1-frame) encode.
    assert run(m.encode, W.NAVSIM_FRAME) == (W.NAVSIM_LATENT, 30, 1_198_310_916_096)
    assert W.dit_tokens(W.NAVSIM_LATENT) == (12 * 21, 252)
    sigs = W.conv_signatures(vae)
    assert len(sigs) == 16
    assert (
        sum(rank == 3 for rank, *_ in sigs) == 11
        and sum(rank == 2 for rank, *_ in sigs) == 5
    )


def _patch_conv_without_aiter(monkeypatch):
    """``atomrl.lumen.ops.conv`` -- what ``LumenConfig(aiter_conv=...)`` patches with --
    on a machine without aiter. The module imports aiter, so the file is loaded on its
    own over stand-ins of aiter's conv modules (Triton and FlyDSL) that raise if called:
    on CPU tensors Lumen never calls them. It stands in for ``atomrl.lumen.ops.conv``
    for the duration of the test."""

    def unavailable(*args, **kwargs):
        raise RuntimeError("aiter stand-in")

    for name in (
        "aiter",
        "aiter.ops",
        "aiter.ops.triton",
        "aiter.ops.triton.conv",
        "aiter.ops.flydsl",
    ):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    for name in ("conv2d", "conv3d"):
        mod = types.ModuleType(f"aiter.ops.triton.conv.{name}")
        setattr(mod, name, unavailable)
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
    mod = types.ModuleType("aiter.ops.flydsl.conv_kernels")
    mod.flydsl_conv_implicit = unavailable
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    spec = importlib.util.spec_from_file_location("atomrl.lumen.ops.conv", _CONV_PY)
    lc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lc)
    monkeypatch.setitem(sys.modules, "atomrl.lumen.ops.conv", lc)
    return lc


def test_patch_binds_every_conv_and_keeps_causal_forward(monkeypatch):
    """Which modules the patch takes, on CPU. Numerics are the GPU tests' job: on
    CPU every call is torch either way."""
    V = _simwam()
    lc = _patch_conv_without_aiter(monkeypatch)
    torch.manual_seed(0)
    vae = V.VideoVAE38_(dim=16, dec_dim=16).eval()
    assert lc.patch_conv(vae) == (10, 62)
    assert all(getattr(c._conv_forward, "_lumen_conv", False) for c in W.convs(vae))
    assert all(
        type(c).forward is V.CausalConv3d.forward
        for c in vae.modules()
        if type(c) is V.CausalConv3d
    )
    with W.ConvCalls(vae, lc) as calls, torch.no_grad():
        vae.encode(
            torch.rand(1, 3, 1, 64, 96) * 2 - 1, [torch.zeros(48), torch.ones(48)]
        )
    assert calls.as_dict() == {"aiter": 0, "torch": 30}


def test_flydsl_patch_binds_every_conv_and_t1_rewrite_is_exact(monkeypatch):
    """flydsl_conv.patch_vae on CPU: LumenConfig(aiter_conv="flydsl") binds all 72
    convolutions and the 60 T=1 Conv2d, 60 CausalConv3d take the T=1 -> conv2d rewrite
    (the two stride-2 temporal downsamplers cannot), the state_dict is unchanged, and a
    1-frame encode -- every call on torch here -- matches the stock model at 1e-5."""
    V = _simwam()
    lc = _patch_conv_without_aiter(monkeypatch)
    import flydsl_conv as FC

    # enable() also sets up quantization, which needs aiter; with scaling="none" the
    # convolution patch is all it applies here.
    monkeypatch.setattr(
        FC.LumenConfig, "enable", lambda self, model, **kw: self._patch_conv(model)
    )

    with torch.device("meta"):
        assert FC.patch_vae(V.WanVideoVAE38()) == (62, 10, 60)
    torch.manual_seed(0)
    stock = V.VideoVAE38_(dim=16, dec_dim=16).eval()
    patched = copy.deepcopy(stock)
    assert FC.patch_vae(patched) == (62, 10, 60)
    assert patched.state_dict().keys() == stock.state_dict().keys()
    assert len(W.convs(patched)) == 72 + 60
    assert all(getattr(c._conv_forward, "_lumen_conv", False) for c in W.convs(patched))
    x, scale = torch.rand(1, 3, 1, 64, 96) * 2 - 1, [torch.zeros(48), torch.ones(48)]
    with torch.no_grad():
        want = stock.encode(x, scale)
        with W.ConvCalls(patched, lc) as calls, FC.Trace() as trace:
            got = patched.encode(x, scale)
    assert calls.as_dict() == {"aiter": 0, "torch": 30}
    assert (len(trace.calls), trace.rejected) == (16, 0)
    torch.testing.assert_close(got, want, rtol=RTOL, atol=ATOL)


# --- GPU: the aiter path in BF16 against the stock model, rtol = atol = 1e-5 -----


@pytest.fixture(scope="module")
def navsim_bf16():
    """Stock and patched BF16 VAE with the real weights, and the stock outputs."""
    lc = _lumen_gpu()
    _simwam()
    from atomrl.lumen.config import LumenConfig

    base = W.load(_weights(), dtype=torch.bfloat16, device="cpu")
    stock = copy.deepcopy(base).cuda()
    patched = copy.deepcopy(base).cuda()
    LumenConfig(aiter_conv=True).enable(patched)
    torch.manual_seed(0)
    x = (torch.rand(W.NAVSIM_FRAME, device="cuda") * 2 - 1).bfloat16()
    z = W.encode(stock, x)
    assert tuple(z.shape) == W.NAVSIM_LATENT
    with W.ConvCalls(patched, lc) as calls:
        got = W.encode(patched, x)
    return calls.as_dict(), got, z


def test_bf16_encode_runs_on_aiter(navsim_bf16):
    calls, _, _ = navsim_bf16
    assert calls == {"aiter": 30, "torch": 0}


# Each layer rounds its fp32 accumulator to BF16, so a different summation order moves
# elements by a BF16 ulp and later layers carry it: on MI350X about 59% (Triton) and 56%
# (FlyDSL) of the latent elements end up outside 1e-5. The comparison still runs.
_BF16_DRIFT = (
    "end-to-end BF16 encodes differ by BF16 ulps from a different summation order"
)


@pytest.mark.xfail(reason=_BF16_DRIFT, strict=False)
def test_bf16_encode_matches_stock(navsim_bf16):
    _, got, z = navsim_bf16
    torch.testing.assert_close(got, z, rtol=RTOL, atol=ATOL)


def _flydsl():
    """flydsl_conv.py over LumenConfig(aiter_conv="flydsl") with aiter's kernel behind it,
    or skip."""
    _lumen_gpu()
    pytest.importorskip("aiter.ops.flydsl.conv_kernels")
    import flydsl_conv as FC

    return FC


@pytest.fixture(scope="module")
def navsim_flydsl():
    """Stock BF16 VAE and the same VAE on this example's FlyDSL conv, and the stock latent."""
    FC = _flydsl()
    _simwam()
    base = W.load(_weights(), dtype=torch.bfloat16, device="cpu")
    stock = copy.deepcopy(base).cuda()
    patched = copy.deepcopy(base).cuda()
    assert FC.patch_vae(patched) == (62, 10, 60)  # CausalConv3d, Conv2d, T=1 rewrites
    torch.manual_seed(0)
    x = (torch.rand(W.NAVSIM_FRAME, device="cuda") * 2 - 1).bfloat16()
    z = W.encode(stock, x)
    return FC, patched, x, z


def _flydsl_encode(navsim_flydsl):
    FC, patched, x, z = navsim_flydsl
    with W.ConvCalls(patched) as calls, FC.Trace() as trace:
        got = W.encode(patched, x)
    return calls.as_dict(), len(trace.calls), trace.rejected, got, z


def test_flydsl_encode_runs_on_the_kernel(navsim_flydsl):
    """The 1-frame encode on FlyDSL: 30 calls all on aiter (every one BF16 without grad,
    so on the FlyDSL kernel), none rejected, 16 distinct convolutions."""
    calls, distinct, rejected, _, _ = _flydsl_encode(navsim_flydsl)
    assert calls == {"aiter": 30, "torch": 0}
    assert (distinct, rejected) == (16, 0)


@pytest.mark.xfail(reason=_BF16_DRIFT, strict=False)
def test_flydsl_encode_matches_stock(navsim_flydsl):
    *_, got, z = _flydsl_encode(navsim_flydsl)
    torch.testing.assert_close(got, z, rtol=RTOL, atol=ATOL)


def test_flydsl_kernels_exact_on_grpo_conv_shapes(navsim_flydsl):
    """Each of the 16 distinct convolutions the FlyDSL path runs in a 1-frame encode (after
    the T=1 rewrite) on {-1, 0, 1} BF16 data: bit-exact against a CPU fp32 reference."""
    FC, patched, x, _ = navsim_flydsl
    with FC.Trace() as trace:
        W.encode(patched, x)
    assert len(trace.calls) == 16
    gen = torch.Generator().manual_seed(0)
    failed = []
    for call in trace.calls:
        with FC.Trace() as guard:
            n, d, got, ref = FC.ternary_check(call, gen)
        assert (n, guard.rejected) == (1, 0), (call, "not on the FlyDSL kernel")
        try:
            torch.testing.assert_close(got, ref, rtol=RTOL, atol=ATOL)
        except AssertionError:
            failed.append((call, d))
    assert not failed, failed


def test_aiter_kernels_exact_on_navsim_conv_shapes():
    """Each of the 16 distinct GRPO-encode convolutions on {-1, 0, 1} BF16 data, where the
    exact answer is known (wan22_vae.ternary_conv_check). Non-Winograd routes must
    match the CPU fp32 reference at rtol = atol = 1e-5; Winograd routes are not
    exact by construction and are not asserted on."""
    _lumen_gpu()
    V = _simwam()
    with torch.device("meta"):
        sigs = W.conv_signatures(V.WanVideoVAE38())
    gen = torch.Generator().manual_seed(0)
    failed, winograd = [], []
    for sig in sigs:
        route = W.aiter_route(sig)
        aiter_calls, d, got, ref = W.ternary_conv_check(sig, gen)
        assert aiter_calls == 1, (sig, route, "fell back to torch")
        if W.is_winograd(route):
            winograd.append((sig, route, d))
            continue
        try:
            torch.testing.assert_close(got, ref, rtol=RTOL, atol=ATOL)
        except AssertionError:
            failed.append((sig, route, d))
    for sig, route, d in winograd:
        logger.warning("not asserted (Winograd): %s %s max|d| %.3e", route, sig, d)
    assert not failed, failed
