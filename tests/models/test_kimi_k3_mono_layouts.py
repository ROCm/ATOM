# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``atom.models.kimi_k3.mono.layouts`` and the K3 mono weight bind.

The inverses exist so the K3 mono bind can dequantize the latent MoE
projections ATOM stores shuffled; their round trips against the AITER
functions they invert are in
tests/compile_only/models/test_kimi_k3_mono_layouts.py.
Here: their refusals, and the bind's handling of unshuffled and BF16 planes.
"""

import types

import pytest
import torch
from kimi_k3_mono_mxfp4_planes import (
    GATE_COLS,
    GATE_ROWS,
    dequant_reference,
    mxfp4_module,
)

from atom.models.kimi_k3.mono.config import EXPERTS, HEAD_DIM, HIDDEN, LATENT, Dims
from atom.models.kimi_k3.mono.layouts import unshuffle_scale, unshuffle_weight
from atom.mono.runtime.consensus import MonoUnsupported


def test_unshuffle_weight_refuses_an_untiled_shape():
    with pytest.raises(ValueError, match="tiled"):
        unshuffle_weight(torch.zeros(17, 32, dtype=torch.uint8))


def test_unshuffle_scale_refuses_a_wrong_sized_plane():
    with pytest.raises(ValueError, match="bytes"):
        unshuffle_scale(torch.zeros(32 * 7, dtype=torch.uint8), 32, 8)


def test_unshuffled_scale_is_not_inverse_permuted():
    """`ATOM_USE_FP4_NON_SHUFFLE_TRITON_GEMM=1` leaves BOTH the weight and its
    E8M0 scale row-major (`linear.py` gates each on the same predicate), so the
    bind must undo neither. Un-gating the scale alone mis-scales every group of
    `w_ld` / `w_up`, which no shape check catches and no output flags.
    """
    from atom.models.kimi_k3.mono.weights import _mxfp4_to_bf16

    torch.manual_seed(0)
    groups = GATE_COLS // 32
    packed = torch.randint(0, 256, (GATE_ROWS, GATE_COLS // 2), dtype=torch.uint8)
    # a spread of E8M0 exponents, so a permuted plane cannot coincide with this one
    scale = torch.randint(120, 136, (GATE_ROWS, groups), dtype=torch.uint8)

    got = _mxfp4_to_bf16(
        mxfp4_module(packed, scale, shuffled=False), "w_up", (GATE_ROWS, GATE_COLS)
    )
    assert torch.equal(got, dequant_reference(packed, scale))
    # the permuted reading really is a different answer, not an equal one
    assert not torch.equal(
        got, dequant_reference(packed, unshuffle_scale(scale, GATE_ROWS, groups))
    )


def _bf16(*shape):
    return torch.zeros(*shape, dtype=torch.bfloat16)


def _norm(n):
    return types.SimpleNamespace(weight=_bf16(n), eps=1e-5)


def _lin(*shape):
    return types.SimpleNamespace(weight=_bf16(*shape), bias=None)


def _moe_layer(dims, plane):
    """A decoder layer stubbed down to exactly what `bind_moe` reads."""
    seam = types.SimpleNamespace(
        norm=_norm(HIDDEN), proj=_norm(HIDDEN), out_norm=_norm(HIDDEN)
    )
    gate = types.SimpleNamespace(
        weight=_bf16(EXPERTS, HIDDEN),
        e_score_correction_bias=torch.zeros(EXPERTS, dtype=torch.bfloat16),
    )
    moe = types.SimpleNamespace(
        use_latent_moe=True,
        gate=gate,
        routed_expert_norm=_norm(LATENT),
        shared_experts=types.SimpleNamespace(
            gate_up_proj=_lin(2 * dims.sh_inter, HIDDEN),
            down_proj=_lin(HIDDEN, dims.sh_inter),
        ),
        routed_expert_up_proj=plane,
        routed_expert_down_proj=None,
    )
    return types.SimpleNamespace(
        block_sparse_moe=moe,
        mlp_attn_res=seam,
        self_attn=types.SimpleNamespace(o_proj=_lin(HIDDEN, dims.proj)),
    )


def test_the_bound_up_projection_band_owns_its_storage(monkeypatch):
    """`bind_moe` must COPY this rank's band out of the dequantized plane.

    A row `narrow` of a row-major tensor is already contiguous, so
    `.contiguous()` hands back the same view and the whole 7168x3584 bf16
    plane stays alive behind the band: 49 MiB held per mono layer per rank to
    carry 6.1 MiB. That is memory the lazy bind does not have, and running out
    of it drops the deployment back to the production path.

    Driven through `bind_moe` with a mock dequantizer rather than asserted on a
    bare tensor: the storage assertion below only means something if it is the
    production call site producing the tensor. Checking `narrow().clone()` on a
    tensor built in the test would restate torch's semantics and stay green
    with production reverted.
    """
    from atom.models.kimi_k3.mono import weights as w

    dims = Dims(8)
    rank = 1
    torch.manual_seed(0)
    plane = torch.randn(HIDDEN, LATENT, dtype=torch.bfloat16)

    # the real one needs preshuffled MXFP4 bytes; `bind_moe` only cares that it
    # returns the dequantized plane. The down-projection is passed straight
    # through, so a stand-in keeps the fixture off a second 49 MiB allocation.
    def _dequant(module, name, shape):
        return plane if module is plane else _bf16(*shape)

    monkeypatch.setattr(w, "_mxfp4_to_bf16", _dequant)
    # the expert planes are 1.2 GB and 616 MB a layer; `_experts` validates
    # them and `bind_moe` passes them through untouched
    stub = torch.zeros(1, dtype=torch.uint8)
    monkeypatch.setattr(w, "_experts", lambda *a: (stub, stub, stub, stub))

    bound = w.bind_moe(_moe_layer(dims, plane), 1, dims, rank)

    expected = plane[rank * dims.up_n : (rank + 1) * dims.up_n]
    assert torch.equal(bound.w_up, expected)
    assert bound.w_up.is_contiguous()
    # the whole claim: the band carries its own 6.1 MiB, not the plane's 49
    assert bound.w_up.untyped_storage().nbytes() == dims.up_n * LATENT * 2
    assert bound.w_up.untyped_storage().nbytes() < plane.untyped_storage().nbytes()


def _kda_layer(dims, o_norm_dtype):
    """A decoder layer stubbed down to exactly what `bind_kda` reads."""
    seam = types.SimpleNamespace(
        norm=_norm(HIDDEN), proj=_norm(HIDDEN), out_norm=_norm(HIDDEN)
    )
    attn = types.SimpleNamespace(
        _in_proj_fused=True,
        num_local_heads=dims.heads,
        head_dim=HEAD_DIM,
        conv_kernel_size=4,
        _kda_gate_lower_bound=-5.0,
        in_proj=_lin(dims.fused, HIDDEN),
        f_b_proj=_lin(dims.proj, HEAD_DIM),
        conv_weight=torch.zeros(dims.qkv, 1, 4),
        A_log=torch.zeros(dims.heads),
        dt_bias=torch.zeros(dims.proj),
        o_norm=types.SimpleNamespace(
            weight=torch.ones(HEAD_DIM, dtype=o_norm_dtype), eps=1e-5
        ),
    )
    return types.SimpleNamespace(
        is_linear_attn=True,
        self_attn=attn,
        self_attention_attn_res=seam,
    )


def test_o_norm_binds_native_fp32_and_refuses_bf16():
    """K1 reads `o_norm` with `ld_f32`; the model holds it in fp32
    (`control_dtype`), so it is bound as the same tensor, not a converted copy,
    and the old bf16 layout is refused rather than read as fp32 garbage."""
    from atom.models.kimi_k3.mono import weights as w

    dims = Dims(8)
    layer = _kda_layer(dims, torch.float32)
    bound = w.bind_kda(layer, 0, dims)
    assert bound.on_w.dtype == torch.float32
    assert bound.on_w.data_ptr() == layer.self_attn.o_norm.weight.data_ptr()

    with pytest.raises(MonoUnsupported, match="o_norm"):
        w.bind_kda(_kda_layer(dims, torch.bfloat16), 0, dims)


def test_bf16_latent_projection_without_a_scale_binds_plain():
    """A bf16 checkpoint's latent projections carry no `weight_scale`: they are
    what the kernels read, so they pass through, never dequantized."""
    from atom.models.kimi_k3.mono.weights import _mxfp4_to_bf16

    module = _lin(HIDDEN, LATENT)
    got = _mxfp4_to_bf16(module, "w_up", (HIDDEN, LATENT))
    assert got.data_ptr() == module.weight.data_ptr()


def test_bf16_latent_projection_refuses_a_malformed_layout():
    from atom.models.kimi_k3.mono.weights import _mxfp4_to_bf16

    with pytest.raises(MonoUnsupported, match="expected"):
        _mxfp4_to_bf16(_lin(HIDDEN, LATENT + 8), "w_up", (HIDDEN, LATENT))

    shuffled = _lin(HIDDEN, LATENT)
    shuffled.weight = torch.nn.Parameter(shuffled.weight, requires_grad=False)
    shuffled.weight.is_shuffled = True
    with pytest.raises(MonoUnsupported, match="preshuffled"):
        _mxfp4_to_bf16(shuffled, "w_up", (HIDDEN, LATENT))

    # no scale and not bf16 is neither plain nor MXFP4 + scale: still refused
    fp8 = types.SimpleNamespace(weight=torch.zeros(HIDDEN, LATENT, dtype=torch.int8))
    with pytest.raises(MonoUnsupported, match="no weight_scale"):
        _mxfp4_to_bf16(fp8, "w_up", (HIDDEN, LATENT))


def test_bind_moe_binds_a_bf16_latent_checkpoint_without_dequantizing(monkeypatch):
    """A bf16 checkpoint has no `weight_scale` on either latent projection. The
    real `_mxfp4_to_bf16` runs here (only `_experts` is stubbed): the down
    projection is bound as is and the up band is a copy that owns its storage."""
    from atom.models.kimi_k3.mono import weights as w

    dims = Dims(8)
    rank = 1
    torch.manual_seed(0)
    up = _lin(HIDDEN, LATENT)
    up.weight = torch.randn(HIDDEN, LATENT, dtype=torch.bfloat16)
    down = _lin(LATENT, HIDDEN)
    down.weight = torch.randn(LATENT, HIDDEN, dtype=torch.bfloat16)
    stub = torch.zeros(1, dtype=torch.uint8)
    monkeypatch.setattr(w, "_experts", lambda *a: (stub, stub, stub, stub))
    layer = _moe_layer(dims, up)
    layer.block_sparse_moe.routed_expert_down_proj = down

    bound = w.bind_moe(layer, 1, dims, rank)

    assert bound.w_ld.data_ptr() == down.weight.data_ptr()
    assert torch.equal(bound.w_ld, down.weight)
    band = up.weight[rank * dims.up_n : (rank + 1) * dims.up_n]
    assert torch.equal(bound.w_up, band)
    assert bound.w_up.data_ptr() != band.data_ptr()
    assert bound.w_up.untyped_storage().nbytes() == dims.up_n * LATENT * 2
