# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K1-DP's gate on a gfx1250 GPU: aiter's fused conv + ReplaySSM verify kernel
making the gate of f_a and a bf16 f_b_proj weight itself (its HAS_FB path, which
aiter's own tests do not reach) against the same kernel handed that gate, at
K3's D shapes: 96 heads of 128, k = 7 (a verify window of 8), an fp16
checkpoint and 16 record slots.

What does not read the gate (the conv state, the k records) must match exactly;
what does (the output, the u and g records, the flushed checkpoint) only up to
the gate's own rounding: the kernel sums f_a @ W^T in another order than one
f32 matmul, so a gate value may round to its bf16 neighbour."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a gfx1250 GPU"
)

HEADS, DIM, CAP, WINDOW = 96, 128, 16, 8
BF16 = torch.bfloat16


@pytest.fixture(scope="module")
def conv_op():
    chip_info = pytest.importorskip("aiter.jit.utils.chip_info")
    if chip_info.get_gfx() != "gfx1250":
        pytest.skip("the fused verify kernel is gfx1250's")
    module = pytest.importorskip("aiter.ops.triton.attention.kda_replayssm_conv")
    import inspect

    if (
        "f_b_weight"
        not in inspect.signature(module.replayssm_kda_conv_gluon).parameters
    ):
        pytest.skip("this aiter's fused verify kernel takes no f_b")
    return module


def _step(requests, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape, dtype=torch.float32, scale=1.0):
        return (torch.randn(*shape, device="cuda", generator=g) * scale).to(dtype)

    rows, width, slots = requests * WINDOW, 3 * HEADS * DIM, requests + 5
    perm = torch.randperm(slots, device="cuda", generator=g)
    step = {
        "x": randn(rows, width, dtype=BF16),
        # the model's view: [slots, channels, window lines], channels contiguous
        "conv_state": randn(slots, 2 + WINDOW, width, dtype=BF16).transpose(1, 2),
        "conv_weight": randn(width, 4, scale=0.5),
        "slots": perm[:requests].to(torch.int32),
        "accepted": torch.randint(
            1, WINDOW + 1, (requests,), device="cuda", generator=g, dtype=torch.int32
        ),
        # beta a column slice of the projection, as the model hands it
        "beta": randn(rows, 2 * HEADS, dtype=BF16)[:, :HEADS].unsqueeze(0),
        "A_log": randn(HEADS, scale=0.5),
        "dt_bias": randn(HEADS * DIM, scale=0.1),
        "ckpt": randn(slots, HEADS, DIM, DIM, dtype=torch.float16, scale=0.1),
        "buf_k": randn(slots, HEADS, CAP, DIM, dtype=BF16, scale=0.1),
        "buf_u": randn(slots, HEADS, CAP, DIM, dtype=BF16, scale=0.1),
        "buf_g": -randn(slots, HEADS, CAP, DIM, scale=0.05).abs(),
        # cursors past a flush, short of one, and just prefilled (-1)
        "write_pos": torch.randint(
            -1, WINDOW + 1, (slots,), device="cuda", generator=g, dtype=torch.int32
        ),
        "cu_seqlens": torch.arange(
            0, rows + 1, WINDOW, device="cuda", dtype=torch.int32
        ),
        # f_a a column view of the projection (rows dense, row stride past 128)
        "f_a": randn(rows, 3 * DIM, dtype=BF16)[:, DIM : 2 * DIM],
        "f_b": randn(HEADS * DIM, DIM, dtype=BF16, scale=DIM**-0.5),
    }
    return step


def _run(conv_op, step, fused: bool):
    # clone() copies whatever the layout (the conv state's [slots, width, lines]
    # view keeps its lines-major storage); every run starts from the step's state
    mutated = {
        name: step[name].clone()
        for name in ("conv_state", "ckpt", "buf_k", "buf_u", "buf_g")
    }
    assert mutated["conv_state"].stride() == step["conv_state"].stride()
    rows = step["x"].shape[0]
    out = step["x"].new_empty(rows, HEADS, DIM)
    gate = (step["f_a"].float() @ step["f_b"].float().T).to(BF16)
    extra = {"f_a": step["f_a"], "f_b_weight": step["f_b"]} if fused else {}
    conv_op.replayssm_kda_conv_gluon(
        step["x"],
        mutated["conv_state"],
        step["conv_weight"],
        step["slots"],
        step["accepted"],
        None if fused else gate.view(1, rows, HEADS, DIM),
        step["beta"],
        step["A_log"],
        step["dt_bias"],
        mutated["ckpt"],
        mutated["buf_k"],
        mutated["buf_u"],
        mutated["buf_g"],
        step["write_pos"],
        step["slots"],
        step["cu_seqlens"],
        WINDOW,
        HEADS,
        conv_state_indices_in=step["slots"],
        o=out,
        use_qk_l2norm_in_kernel=True,
        lower_bound=-5.0,
        **extra,
    )
    torch.cuda.synchronize()
    return out, mutated


@pytest.mark.parametrize("requests", [1, 7, 18, 24])
def test_fused_gate_is_the_handed_gate(conv_op, requests):
    step = _step(requests, requests)
    want_out, want = _run(conv_op, step, fused=False)
    got_out, got = _run(conv_op, step, fused=True)
    assert torch.equal(got["conv_state"], want["conv_state"])
    assert torch.equal(got["buf_k"], want["buf_k"])
    torch.testing.assert_close(
        got_out.float(), want_out.float(), rtol=2**-5, atol=2**-6
    )
    for name in ("buf_u", "buf_g", "ckpt"):
        torch.testing.assert_close(
            got[name].float(), want[name].float(), rtol=2**-5, atol=2**-6
        )
