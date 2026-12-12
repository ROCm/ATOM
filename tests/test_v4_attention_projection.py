# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""wo_b's input quant fused into wo_a: `_attn_post`'s dispatch, and its bytes."""

import ast
import subprocess
import sys
import textwrap
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

SOURCE = Path(__file__).resolve().parents[1] / "atom/models/deepseek_v4/__init__.py"
ENTRY = "batched_gemm_a8w8_mxscale_bpreshuffle_quant"
METHODS = {
    "_attn_post",
    "_fuse_wo_b_quant_into_wo_a",
    "_wo_a_quant_input",
    "_wo_a_grouped_lora",
}
# 3 tokens; 4 heads of 64 in 2 groups, so wo_a's K is 128; o_lora_rank 128.
M, H, HEAD_DIM, G, N = 3, 4, 64, 2, 128
K = H * HEAD_DIM // G


class QuantType(Enum):
    """Stand-in for aiter's QuantType: the code compares `.value`."""

    per_1x32 = 1
    per_1x128 = 2


def _projection(transpose_scale=True, entry=True, wo_b=None, **attrs):
    """`_attn_post` and its helpers, executed from the source with mocked kernels
    and wo_b, on a model whose wo_a and wo_b qualify for the fused entry unless
    `entry`, `wo_b` or `attrs` say otherwise."""
    cls = next(
        n
        for n in ast.parse(SOURCE.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == "DeepseekV4Attention"
    )
    methods = [
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in METHODS
    ]
    assert {m.name for m in methods} == METHODS
    for m in methods:
        m.decorator_list = []  # @mark_trace
    y = torch.randn(M, G, N).bfloat16()
    y8 = torch.randn(M, G * N).to(torch.float8_e4m3fn)
    y_scale = torch.full((M, G * N // 128), 127, dtype=torch.uint8)
    k = SimpleNamespace(
        inverse=Mock(),
        plain=Mock(return_value=y),
        plain_unshuffled=Mock(return_value=y),
        fused=Mock(return_value=(y8, y_scale)),
        y=y,
        y8=y8,
        y_scale=y_scale,
    )
    scope = {
        "torch": torch,
        "envs": SimpleNamespace(ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE=transpose_scale),
        "QuantType": QuantType,
        "inverse_rope_group_quant": k.inverse,
        "batched_gemm_a8w8_mxscale_bpreshuffle": k.plain,
        "batched_gemm_a8w8_mxscale": k.plain_unshuffled,
        ENTRY: k.fused if entry else None,
    }
    exec(  # noqa: S102 - execute production methods without GPU-only imports.
        compile(ast.Module(body=methods, type_ignores=[]), str(SOURCE), "exec"),
        scope,
    )
    wo_b_attrs = {
        "native_a8_group_rows": None,
        "quant_type": QuantType.per_1x128,
        "blockscale_e8m0_scale": True,
        "params_dtype": torch.float8_e4m3fn,
        "input_scale": None,
        **(wo_b or {}),
    }
    cos_sin = (torch.empty(8, 32), torch.empty(8, 32))
    k.model = SimpleNamespace(
        n_local_heads=H,
        n_local_groups=G,
        head_dim=HEAD_DIM,
        layer_name="layers.0.attn",
        _wo_a_mxscale=True,
        _is_preshuffle=True,
        _wo_a_fp8_dtype=torch.float8_e4m3fn,
        _wo_a_w_fp8=torch.empty(G, N, K, dtype=torch.float8_e4m3fn),
        _wo_a_w_scale=torch.empty(G, N // 128, K // 128, dtype=torch.uint8),
        rotary_emb=SimpleNamespace(cos_sin_2d=lambda: cos_sin),
        wo_b=Mock(return_value=object(), **wo_b_attrs),
    )
    for name, value in attrs.items():
        setattr(k.model, name, value)
    for name in METHODS:
        setattr(k.model, name, scope[name].__get__(k.model))
    return k


@pytest.mark.parametrize("transpose_scale", [False, True])
def test_fused_branch_hands_the_entry_output_to_wo_b(transpose_scale):
    k = _projection(transpose_scale=transpose_scale)
    o = torch.randn(M, H * HEAD_DIM).bfloat16()
    positions = torch.arange(M)
    result = k.model._attn_post(o, positions)

    # wo_a's fp8 input: the inverse RoPE fused into the row-major group quant.
    k.inverse.assert_called_once()
    args, kwargs = k.inverse.call_args
    assert args[0].shape == (M, H, HEAD_DIM)
    assert torch.equal(args[1], positions)
    assert kwargs["num_groups"] == G
    assert kwargs["quant_group_size"] == 128
    assert kwargs["scale_layout"] == "row"
    x_fp8, x_scale = kwargs["x_fp8"], kwargs["x_scale"]

    # The entry gets that input, wo_a's cached weight and scale, and wo_b's
    # scale order; the bf16 GEMMs do not run.
    k.fused.assert_called_once()
    args, kwargs = k.fused.call_args
    assert args[0] is x_fp8 and args[2] is x_scale
    assert args[1] is k.model._wo_a_w_fp8 and args[3] is k.model._wo_a_w_scale
    assert kwargs == {"transpose_scale": transpose_scale}
    k.plain.assert_not_called()
    k.plain_unshuffled.assert_not_called()

    # wo_b gets the entry's fp8 output and scales unchanged.
    k.model.wo_b.assert_called_once()
    args, kwargs = k.model.wo_b.call_args
    assert len(args) == 1 and args[0] is k.y8
    assert kwargs.keys() == {"x_scale"} and kwargs["x_scale"] is k.y_scale
    assert result is k.model.wo_b.return_value


INELIGIBLE = {
    "aiter_without_the_entry": {"entry": False},
    "wo_a_not_preshuffled": {"_is_preshuffle": False},
    "wo_b_native_group32": {"wo_b": {"native_a8_group_rows": 32}},
    "wo_b_per_1x32": {"wo_b": {"quant_type": QuantType.per_1x32}},
    "wo_b_fp32_block_scales": {"wo_b": {"blockscale_e8m0_scale": False}},
    "wo_b_bf16_weight": {"wo_b": {"params_dtype": torch.bfloat16}},
    "wo_b_static_input_scale": {"wo_b": {"input_scale": torch.ones(1)}},
}


@pytest.mark.parametrize("case", INELIGIBLE)
def test_fallback_leaves_the_quant_to_wo_b(case):
    k = _projection(**INELIGIBLE[case])
    result = k.model._attn_post(
        torch.randn(M, H * HEAD_DIM).bfloat16(), torch.arange(M)
    )

    k.fused.assert_not_called()
    bmm, other = (k.plain, k.plain_unshuffled)
    if case == "wo_a_not_preshuffled":
        bmm, other = other, bmm
    bmm.assert_called_once()
    other.assert_not_called()
    assert bmm.call_args.kwargs == {"dtype": torch.bfloat16}

    # wo_b gets the bf16 wo_a output as [M, G * N] and no scales, so it
    # quantizes its own input.
    k.model.wo_b.assert_called_once()
    args, kwargs = k.model.wo_b.call_args
    assert not kwargs
    assert len(args) == 1 and torch.equal(args[0], k.y.flatten(1))
    assert result is k.model.wo_b.return_value


def test_the_entry_import_is_optional():
    """An aiter without the entry must still import the model: the import sits
    in a try whose ImportError branch binds the name to None."""
    tree = ast.parse(SOURCE.read_text())

    def imports_entry(node):
        return isinstance(node, ast.ImportFrom) and any(
            alias.name == ENTRY for alias in node.names
        )

    assert not any(imports_entry(n) for n in tree.body), "unguarded import"
    guard = next(
        n
        for n in tree.body
        if isinstance(n, ast.Try) and any(imports_entry(s) for s in n.body)
    )
    (handler,) = guard.handlers
    assert isinstance(handler.type, ast.Name) and handler.type.id == "ImportError"
    assert any(
        isinstance(s, ast.Assign)
        and [t.id for t in s.targets] == [ENTRY]
        and isinstance(s.value, ast.Constant)
        and s.value.value is None
        for s in handler.body
    )


_SKIP = 77
# Runs in a fresh process: importing aiter's GEMM module loads FlyDSL's compiled
# MLIR extension, whose `ir`, `passmanager` and `rewrite` submodules have no
# `__spec__`, so conftest's leftover guard would count them as stand-ins.
_BYTES_CHECK = textwrap.dedent("""
    import sys

    import torch

    entry, skip = sys.argv[1], int(sys.argv[2])
    if not torch.cuda.is_available():
        print("needs a GPU")
        sys.exit(skip)
    try:
        from aiter import dtypes
        from aiter.jit.utils.chip_info import get_gfx_runtime
        from aiter.ops import batched_gemm_op_a8w8 as bmm
        from aiter.ops.quant import per_group_quant_hip
        from aiter.ops.shuffle import shuffle_weight
    except ImportError as e:
        print(f"no aiter GPU stack: {e}")
        sys.exit(skip)
    fused = getattr(bmm, entry, None)
    if fused is None:
        print(f"aiter without {entry}")
        sys.exit(skip)
    if get_gfx_runtime() != "gfx1250":
        print("wo_a's preshuffled fp8 path is gfx1250-only")
        sys.exit(skip)
    g, n, k = 16, 1024, 4096
    for m in (256, 512):
        for transpose_scale in (False, True):
            gen = torch.Generator(device="cuda").manual_seed(0)
            x = torch.randn(m, g, k, device="cuda", generator=gen).to(dtypes.fp8)
            x_scale = torch.randint(
                120, 131, (m, g, k // 128), device="cuda", generator=gen,
                dtype=torch.uint8,
            )
            w = torch.randn(g, n, k, device="cuda", generator=gen).to(dtypes.fp8)
            w = shuffle_weight(w, layout=(16, 16))
            w_scale = torch.randint(
                120, 131, (g, n // 128, k // 128), device="cuda", generator=gen,
                dtype=torch.uint8,
            )
            y8, y_scale = fused(x, w, x_scale, w_scale, transpose_scale=transpose_scale)
            y = bmm.batched_gemm_a8w8_mxscale_bpreshuffle(
                x, w, x_scale, w_scale, dtype=torch.bfloat16
            )
            ref8, ref_scale = per_group_quant_hip(
                y.flatten(1),
                quant_dtype=dtypes.fp8,
                group_size=128,
                transpose_scale=transpose_scale,
                scale_type=dtypes.fp8_e8m0,
            )
            case = f"M={m} transpose_scale={transpose_scale}"
            assert y8.shape == ref8.shape, case
            assert y_scale.shape == ref_scale.shape, case
            assert torch.equal(y8.view(torch.uint8), ref8.view(torch.uint8)), case
            assert torch.equal(
                y_scale.view(torch.uint8), ref_scale.view(torch.uint8)
            ), case
            print(case, "byte-exact")
    """)


def test_fused_bytes_match_wo_b_own_quant():
    """For both scale orders, the fp8 values and e8m0 scales the entry hands wo_b
    equal what wo_b's own quant (`per_1x128_e8m0_quant`, i.e.
    `per_group_quant_hip` with 1x128 e8m0 groups) makes of the unfused bf16
    wo_a output, at DeepSeek-V4-Pro's per-rank wo_a shape. M=512 has a gluon row
    in the tuned table, so the GEMM epilogue quantizes; M=256 does not, so the
    entry runs the bf16 GEMM and then that quant."""
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    proc = subprocess.run(
        [sys.executable, "-c", _BYTES_CHECK, ENTRY, str(_SKIP)],
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    if proc.returncode == _SKIP:
        pytest.skip((proc.stdout.strip().splitlines() or ["skipped"])[-1])
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-4000:]


@pytest.mark.parametrize("case", ["fused", "wo_b_quantizes"])
def test_attention_pair_goes_to_wo_a_as_is(case):
    """With `_attn_quant_out`, the attention kernel has already applied the
    inverse RoPE and the quant, and hands `_attn_post` wo_a's fp8 input and
    scales as a pair. wo_a's GEMM gets those tensors unchanged, and the inverse
    RoPE + quant does not run again. (A bf16 attention output, such as the OPUS
    fallback's, still gets them: the tests above.)"""
    k = _projection(**({} if case == "fused" else INELIGIBLE["wo_b_per_1x32"]))
    x_fp8 = torch.randn(M, G, K).to(torch.float8_e4m3fn)
    x_scale = torch.full((M, G, K // 128), 127, dtype=torch.uint8)
    result = k.model._attn_post((x_fp8, x_scale), torch.arange(M))

    k.inverse.assert_not_called()
    gemm, other = (k.fused, k.plain) if case == "fused" else (k.plain, k.fused)
    gemm.assert_called_once()
    other.assert_not_called()
    args = gemm.call_args.args
    assert args[0] is x_fp8 and args[2] is x_scale
    assert args[1] is k.model._wo_a_w_fp8 and args[3] is k.model._wo_a_w_scale

    k.model.wo_b.assert_called_once()
    args, kwargs = k.model.wo_b.call_args
    if case == "fused":
        assert len(args) == 1 and args[0] is k.y8
        assert kwargs.keys() == {"x_scale"} and kwargs["x_scale"] is k.y_scale
    else:
        assert not kwargs
        assert len(args) == 1 and torch.equal(args[0], k.y.flatten(1))
    assert result is k.model.wo_b.return_value
