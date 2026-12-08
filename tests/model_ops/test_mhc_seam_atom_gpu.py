# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM's gfx942 delayed mHC seam (`mhc_seam_gfx942.seam_gates_norm`: aiter's
ASM seam kernel, then one ATOM launch for the gates and the RMSNorm) against
the three launches it replaces -- aiter `mega_mhc` with the raw FP32 fn:
the ASM seam kernel, mhc_seam_gates_b40 and rms_norm / rmsnorm_quant -- bit
for bit on every output: the new residual, post, comb, pre and the BF16 norm
(or the per-token FP8 codes and scales).

Row counts cover the DSpark DRAFT steps (1..6 rows a request) and
TARGET_VERIFY (6 rows a request: 6 .. 384 at c1 .. c64, the 384-row
limit), both ASM seam kernels (mhc_seam_v4s below 17 rows, mhc_seam_v3_b2
from 17), the carried and the identity pre gate, a CUDA-graph replay on new
inputs, and the `pre_delayed` dispatch with ATOM_DSV41_MHC_ATOM_SEAM on and
off."""

import pytest
import torch

if not torch.cuda.is_available() or torch.version.hip is None:
    pytest.skip("requires a real ROCm GPU", allow_module_level=True)

aiter = pytest.importorskip("aiter")
from aiter.jit.utils.chip_info import get_gfx_runtime  # noqa: E402
from aiter.ops.mega_mhc import mega_mhc  # noqa: E402

from atom.model_ops.deepseek_v41 import mhc_pre_delayed as seam  # noqa: E402
from atom.model_ops.deepseek_v41.mhc_seam_gfx942 import seam_gates_norm  # noqa: E402

if get_gfx_runtime() != "gfx942":
    pytest.skip("ATOM's seam replaces gfx942's ASM seam", allow_module_level=True)

H, HC = 5120, 4
# V4.1: rms_eps, hc_pre_eps, hc_sinkhorn_eps, post mult, Sinkhorn repeats
ARGS = (1e-20, 1e-6, 1e-6, 2.0, 20)
NORM_EPS = 1e-20
ROWS = [1, 2, 3, 4, 5, 6, 8, 12, 16, 17, 24, 48, 96, 192, 384]


def _inputs(rows, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape, s=1.0):
        return torch.randn(*shape, device="cuda", generator=g) * s

    residual = randn(rows, HC, H, s=1.5).to(torch.bfloat16)
    sublayer = randn(rows, H).to(torch.bfloat16)
    fn = randn(HC * (HC + 2), HC * H, s=0.01)
    scale = torch.tensor([0.7, 1.3, 0.9], device="cuda")
    base = randn(HC * (HC + 2), s=0.5)
    post = torch.rand(rows, HC, 1, device="cuda", generator=g) * 2
    comb = torch.softmax(randn(rows, HC, HC), -1)
    pre = torch.sigmoid(randn(rows, HC)) + 1e-6
    weight = (1 + 0.2 * randn(H)).to(torch.bfloat16)
    return residual, sublayer, fn, scale, base, post, comb, pre, weight


def _call(kernel, inputs, identity_pre, out_dtype):
    residual, sublayer, fn, scale, base, post, comb, pre, weight = inputs
    return kernel(
        residual,
        fn,
        scale,
        base,
        *ARGS,
        None if identity_pre else pre,
        sublayer_out=sublayer,
        post_layer_mix=post,
        comb_res_mix=comb,
        norm_weight=weight,
        norm_eps=NORM_EPS,
        out_dtype=out_dtype,
    )


def _flat(out):
    flat = []
    for x in out:
        flat.extend(x if isinstance(x, tuple) else (x,))
    return [x.clone() for x in flat if x is not None]


def _assert_bitwise(ref, out):
    assert len(ref) == len(out)
    for i, (a, b) in enumerate(zip(ref, out)):
        assert a.shape == b.shape and a.dtype == b.dtype, i
        assert torch.equal(
            a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
        ), f"output {i}: max |diff| {(a.float() - b.float()).abs().max().item()}"


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("out_dtype", ["bf16", "fp8_per_token"])
@pytest.mark.parametrize("identity_pre", [False, True])
def test_matches_mega_mhc_bitwise(rows, out_dtype, identity_pre):
    if out_dtype == "fp8_per_token" and not seam.token_quant_supported(HC, H):
        pytest.skip("installed aiter lacks per-token FP8 output")
    for seed in range(3):
        inputs = _inputs(rows, 100 * rows + seed)
        ref = _flat(_call(mega_mhc, inputs, identity_pre, out_dtype))
        out = _flat(_call(seam_gates_norm, inputs, identity_pre, out_dtype))
        _assert_bitwise(ref, out)


@pytest.mark.parametrize("rows", [1, 6, 48])
def test_graph_replays_bitwise(rows):
    """Captured once, replayed on new inputs: equal to eager mega_mhc."""
    inputs = _inputs(rows, rows)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        _call(seam_gates_norm, inputs, False, "bf16")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = _call(seam_gates_norm, inputs, False, "bf16")
    torch.cuda.synchronize()
    for seed in range(3):
        for dst, src in zip(inputs, _inputs(rows, 1000 + seed)):
            dst.copy_(src)
        graph.replay()
        torch.cuda.synchronize()
        ref = _flat(_call(mega_mhc, inputs, False, "bf16"))
        _assert_bitwise(ref, _flat(captured))


@pytest.mark.parametrize("rows", [6, 48])
@pytest.mark.parametrize("token_quant", [False, True])
def test_pre_delayed_dispatch_bitwise(rows, token_quant, monkeypatch, request):
    """`pre_delayed` with ATOM's seam on equals it off (mega_mhc), output for
    output, on the model's (1, T, ...) shapes."""
    residual, sublayer, fn, scale, base, post, comb, pre, weight = _inputs(rows, 5)
    kwargs = dict(
        rms_eps=1e-20,
        hc_eps=1e-6,
        sinkhorn_iters=20,
        post_mult=2.0,
        norm_eps=NORM_EPS,
        token_quant=token_quant,
        sublayer_output=sublayer[None],
        post_mix=post.view(1, rows, HC),
        combination=comb[None],
    )
    request.addfinalizer(seam.use_atom_seam.cache_clear)
    outs = []
    for flag in ("0", "1"):
        monkeypatch.setenv("ATOM_DSV41_MHC_ATOM_SEAM", flag)
        seam.use_atom_seam.cache_clear()
        assert seam.use_atom_seam(HC, H) == (flag == "1")
        outs.append(
            _flat(
                [
                    x
                    for x in seam.pre_delayed(
                        residual[None], pre[None], fn, scale, base, weight, **kwargs
                    )
                    if x is not None
                ]
            )
        )
    _assert_bitwise(outs[0], outs[1])
