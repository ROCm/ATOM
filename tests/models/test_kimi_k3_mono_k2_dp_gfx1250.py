# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K2-DP's launches on a gfx1250 GPU against an f32 matmul rounded to bf16 once,
at every row count the step-row groups split differently (one row to the
buffers' 512), and with the rows past the step's left untouched: each build
forced at every width, and the width policy's builds at the widths they
serve."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a gfx1250 GPU"
)

HIDDEN, LATENT, EXPERTS = 7168, 3584, 896
ROWS = [1, 7, 8, 16, 40, 63, 64, 65, 120, 128, 152, 160, 177, 200, 256, 511, 512]
BF16 = torch.bfloat16


@pytest.fixture(
    scope="module",
    params=[64, 80, 96, 112, 128],
    ids=["groups64", "groups80", "groups96", "groups112", "groups128"],
)
def kernels(request):
    chip_info = pytest.importorskip("aiter.jit.utils.chip_info")
    if chip_info.get_gfx() != "gfx1250":
        pytest.skip("K2-DP's kernels are gfx1250's")
    from atom.models.kimi_k3.mono.k2_dp import K2DpKernels

    return K2DpKernels(request.param)


def _weights(rows, cols, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return (
        torch.randn(rows, cols, device="cuda", generator=generator) * cols**-0.5
    ).to(BF16)


def _reference(x, w):
    return (x.float() @ w.float().T).to(BF16)


def _close(got, want):
    # The kernels sum K in another order than one f32 matmul: a bf16 result
    # may round to the neighbouring value.
    torch.testing.assert_close(got.float(), want.float(), rtol=2**-6, atol=2**-6)


@pytest.mark.parametrize("rows", ROWS)
def test_front_is_router_and_latent_down(kernels, rows):
    x = _weights(rows, HIDDEN, rows)
    router = _weights(EXPERTS, HIDDEN, 1)
    down = _weights(LATENT, HIDDEN, 2)
    # one row past the step's, which the launch must not write
    logits = torch.full((rows + 1, EXPERTS), float("nan"), device="cuda", dtype=BF16)
    latent = torch.full((rows + 1, LATENT), float("nan"), device="cuda", dtype=BF16)
    kernels.front_for(rows).launcher(
        x.data_ptr(),
        router.data_ptr(),
        down.data_ptr(),
        logits.data_ptr(),
        latent.data_ptr(),
        rows,
        stream=torch.cuda.current_stream(),
    )
    torch.cuda.synchronize()
    _close(logits[:rows], _reference(x, router))
    _close(latent[:rows], _reference(x, down))
    assert torch.isnan(logits[rows]).all() and torch.isnan(latent[rows]).all()


@pytest.mark.parametrize("rows", ROWS)
def test_up_is_latent_up(kernels, rows):
    x = _weights(rows, LATENT, rows)
    up = _weights(HIDDEN, LATENT, 3)
    routed = torch.full((rows + 1, HIDDEN), float("nan"), device="cuda", dtype=BF16)
    kernels.up_for(rows).launcher(
        x.data_ptr(),
        up.data_ptr(),
        routed.data_ptr(),
        rows,
        stream=torch.cuda.current_stream(),
    )
    torch.cuda.synchronize()
    _close(routed[:rows], _reference(x, up))
    assert torch.isnan(routed[rows]).all()


def test_front_replays_in_a_graph(kernels):
    """One capture of a 160-row step, replayed on new rows: the row count is
    baked into the launch, the pointers too, and nothing else."""
    rows = 160
    x = _weights(rows, HIDDEN, 7)
    router = _weights(EXPERTS, HIDDEN, 1)
    down = _weights(LATENT, HIDDEN, 2)
    logits = torch.empty(rows, EXPERTS, device="cuda", dtype=BF16)
    latent = torch.empty(rows, LATENT, device="cuda", dtype=BF16)

    def launch():
        kernels.front_for(rows).launcher(
            x.data_ptr(),
            router.data_ptr(),
            down.data_ptr(),
            logits.data_ptr(),
            latent.data_ptr(),
            rows,
            stream=torch.cuda.current_stream(),
        )

    launch()  # loads the module outside the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    x.copy_(_weights(rows, HIDDEN, 8))
    graph.replay()
    torch.cuda.synchronize()
    _close(logits, _reference(x, router))
    _close(latent, _reference(x, down))


@pytest.fixture(scope="module")
def policy_kernels():
    chip_info = pytest.importorskip("aiter.jit.utils.chip_info")
    if chip_info.get_gfx() != "gfx1250":
        pytest.skip("K2-DP's kernels are gfx1250's")
    from atom.models.kimi_k3.mono.k2_dp import K2DpKernels

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("ATOM_KIMI_MONO_DP_GROUP_ROWS", "0")
        return K2DpKernels()


@pytest.mark.parametrize(
    "rows", [1, 32, 33, 64, 65, 80, 81, 96, 97, 112, 113, 128, 129, 144, 160, 161]
)
def test_policy_builds_serve_their_widths(policy_kernels, rows):
    from atom.models.kimi_k3.mono.k2_dp import width_plan

    front, up = width_plan(rows)
    assert (policy_kernels.front_for(rows) is None) == (front is None)
    assert (policy_kernels.up_for(rows) is None) == (up is None)
    if front is not None:
        test_front_is_router_and_latent_down(policy_kernels, rows)
    if up is not None:
        test_up_is_latent_up(policy_kernels, rows)
