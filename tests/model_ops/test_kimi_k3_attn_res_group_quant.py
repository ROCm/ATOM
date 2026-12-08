# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_KIMI_ATTN_RES_GROUP_QUANT: an AttnRes site folds its consumer's
per-1x128 FP8 quant (E8M0 scales) into the mix's store.

On the CPU: which sites fold it and what they hand the kernel, the ops' fake
shapes, the gfx1250 dispatch (ATOM's Gluon kernel or the unfused pair), the
row slice of a transposed scale, and -- where a real Triton is installed --
the inline Triton kernel under TRITON_INTERPRET against the unfused pair's
bytes. On a gfx1250 GPU: both kernels against aiter's mix followed by
``per_1x128_e8m0_quant``, byte for byte."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from aiter_stub import atom_without_aiter, importable

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def modules():
    from torch._dynamo.backends.registry import lookup_backend

    lookup_backend("eager")
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            ops=load("atom.model_ops.kimi_k3.attention_residual"),
            site=load("atom.model_ops.attention_residual"),
            kimi=load("atom.models.kimi_k3.model"),
            quant_spec=load("atom.quant_spec"),
        )


def _norm(quant_type, *, e8m0=True, col_major=True, dtype=torch.float8_e4m3fn):
    return SimpleNamespace(
        use_fused_quant=True,
        quant_type=quant_type,
        params_dtype=dtype,
        _aiter_e8m0_scale=e8m0,
        _aiter_transpose_scale=col_major,
        weight=torch.ones(256),
        variance_epsilon=1e-5,
    )


def _qt(modules, name):
    return getattr(modules.site.QuantType, name)


@pytest.mark.parametrize("col_major", [True, False])
def test_site_folds_the_block_quant_only_when_asked(modules, col_major):
    norm = _norm(_qt(modules, "per_1x128"), col_major=col_major)
    fold = modules.site._fused_quant
    assert fold(norm) == (None, 0, False)  # flag off: a bf16 row, as before
    assert fold(norm, group_quant=True) == (torch.float8_e4m3fn, 128, col_major)
    # FP32 1x128 scales, per_1x32 and an unfused norm stay on the standalone path
    assert fold(_norm(_qt(modules, "per_1x128"), e8m0=False), True)[0] is None
    assert fold(_norm(_qt(modules, "per_1x32")), True)[0] is None
    plain = _norm(_qt(modules, "per_1x128"))
    plain.use_fused_quant = False
    assert fold(plain, True)[0] is None
    # per-token keeps its fold either way
    per_token = _norm(_qt(modules, "per_Token"))
    assert fold(per_token) == (torch.float8_e4m3fn, 0, False)
    assert fold(per_token, True) == (torch.float8_e4m3fn, 0, False)


def _site(modules, monkeypatch, out_norm, flag):
    monkeypatch.setenv("ATOM_KIMI_ATTN_RES_GROUP_QUANT", "1" if flag else "0")
    proj = SimpleNamespace(weight=torch.ones(1, 256))
    norm = SimpleNamespace(weight=torch.ones(256), variance_epsilon=1e-6)
    return modules.site.AttnRes(
        proj, norm, out_norm=out_norm, enabled=True, block_size=12, layer_idx=24
    )


@pytest.mark.parametrize("flag", [False, True])
def test_forward_hands_the_kernel_the_fold(modules, monkeypatch, flag):
    site = _site(modules, monkeypatch, _norm(_qt(modules, "per_1x128")), flag)
    assert site.group_quant is flag
    calls = []

    def apply_attn_res(*args, **kwargs):
        calls.append((args, kwargs))
        return (torch.zeros(1), torch.zeros(1)), torch.zeros(1)

    monkeypatch.setattr(modules.ops, "apply_attn_res", apply_attn_res)
    kimi_k3 = sys.modules["atom.model_ops.kimi_k3"]
    monkeypatch.setattr(kimi_k3, "apply_attn_res", apply_attn_res)
    bank = torch.zeros(2, 8, 256)
    site(torch.zeros(2, 256), bank, torch.zeros(2, 256))
    ((args, kwargs),) = calls
    if flag:
        assert args[8] is torch.float8_e4m3fn
        assert kwargs == {
            "close_block": False,
            "quant_group": 128,
            "scale_col_major": True,
        }
    else:
        # exactly the call the site made before the flag existed
        assert args[8] is None
        assert kwargs == {"close_block": False}
    assert site.out_quant_dtype is (torch.float8_e4m3fn if flag else None)


def test_fake_shapes(modules):
    ops = modules.ops
    prefix = torch.empty(5, 1024, dtype=torch.bfloat16, device="meta")
    bank = torch.empty(5, 3, 1024, dtype=torch.bfloat16, device="meta")
    fp8 = torch.float8_e4m3fn
    y, s = ops._apply_attn_res_quant_op_fake(
        prefix, bank, None, 1e-6, None, 1e-6, fp8, 2, 128, True
    )
    assert (y.dtype, y.shape) == (fp8, (5, 1024))
    assert (s.dtype, s.shape) == (torch.float8_e8m0fnu, (5, 8))
    y, s, p = ops._apply_attn_res_add_quant_op_fake(
        prefix, bank, None, 1e-6, prefix, None, 1e-6, fp8, None, 2, 128, False
    )
    assert (s.dtype, s.shape, p.shape) == (torch.float8_e8m0fnu, (5, 8), (5, 1024))
    y, s = ops._apply_attn_res_close_op_fake(
        prefix, bank, None, 1e-6, 2, None, None, 1e-6, None, fp8, 128, True
    )
    assert (y.dtype, s.dtype, s.shape) == (fp8, torch.float8_e8m0fnu, (5, 8))
    # per-token and unquantized unchanged
    _, s = ops._apply_attn_res_quant_op_fake(prefix, bank, None, 1e-6, None, 1e-6, fp8)
    assert (s.dtype, s.shape) == (torch.float32, (5, 1))
    y, s = ops._apply_attn_res_close_op_fake(prefix, bank, None, 1e-6, 2)
    assert (y.dtype, s.shape) == (torch.bfloat16, (1,))


@pytest.mark.parametrize("served", [True, False])
def test_gfx1250_dispatch(modules, monkeypatch, served):
    """A non-closing group-quant mix on gfx1250: ATOM's Gluon kernel where it
    serves, else aiter's bf16 mix followed by per_1x128_e8m0_quant."""
    ops = modules.ops
    monkeypatch.setattr(ops, "_USE_AITER_ATTN_RES", True)
    gluon = MagicMock()
    gluon.serves.return_value = served
    gluon.attn_res_gate_e8m0.return_value = ("y", "s", "p")
    monkeypatch.setitem(
        sys.modules, "atom.model_ops.kimi_k3.attention_residual_gluon", gluon
    )
    monkeypatch.setattr(
        sys.modules["atom.model_ops.kimi_k3"],
        "attention_residual_gluon",
        gluon,
        raising=False,
    )
    gate = MagicMock(return_value=("y16", "p16"))
    monkeypatch.setattr(ops, "attn_res_gate", gate)
    quant = MagicMock(return_value=("yq", "sq"))
    linear = SimpleNamespace(per_1x128_e8m0_quant=quant)
    monkeypatch.setitem(sys.modules, "atom.model_ops.linear", linear)

    prefix = torch.zeros(4, 1024, dtype=torch.bfloat16)
    bank = torch.zeros(4, 8, 1024, dtype=torch.bfloat16)
    add = torch.zeros_like(prefix)
    ow = torch.ones(1024)
    out = ops._apply_attn_res_impl(
        prefix,
        bank,
        torch.ones(1024),
        1e-6,
        add,
        ow,
        1e-5,
        add,
        torch.float8_e4m3fn,
        3,
        quant_group=128,
        scale_col_major=True,
    )
    active = gluon.serves.call_args.args[1]
    assert active.shape == (4, 3, 1024)  # the active prefix of the bank
    if served:
        assert out == ("y", "s", "p")
        gate.assert_not_called()
        quant.assert_not_called()
    else:
        assert out == ("yq", "sq", "p16")
        gluon.attn_res_gate_e8m0.assert_not_called()
        # the bf16 mix: no per-token quant folded into aiter's kernel
        assert "out_quant_dtype" not in gate.call_args.kwargs
        quant.assert_called_once_with("y16", torch.float8_e4m3fn, True)


def test_group_quant_needs_a_quantized_normed_row(modules):
    ops = modules.ops
    prefix = torch.zeros(2, 1000)
    bank = torch.zeros(2, 2, 1000)
    with pytest.raises(ValueError, match="quant_group"):
        ops._apply_attn_res_impl(
            prefix,
            bank,
            torch.ones(1000),
            1e-6,
            None,
            torch.ones(1000),
            quant_dtype=torch.float8_e4m3fn,
            quant_group=128,
        )
    with pytest.raises(ValueError, match="quant_group"):
        ops._apply_attn_res_impl(
            torch.zeros(2, 1024),
            torch.zeros(2, 2, 1024),
            torch.ones(1024),
            1e-6,
            None,
            torch.ones(1024),
            quant_group=128,
        )


@pytest.mark.parametrize("col_major", [True, False])
def test_kda_takes_the_rows_of_a_transposed_scale(modules, monkeypatch, col_major):
    """A DP-padded step slices the attention input to its tokens; a transposed
    per-1x128 scale's rows are its buffer's columns."""
    monkeypatch.setenv(
        "ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE", "1" if col_major else "0"
    )
    tokens, groups, rows = 6, 4, 4
    per_row = torch.arange(tokens * groups, dtype=torch.uint8).view(tokens, groups)
    stored = per_row.t().contiguous().view(tokens, groups) if col_major else per_row
    linear = SimpleNamespace(quant_type=_qt(modules, "per_1x128"))
    got = modules.kimi._x_scale_rows(stored, rows, linear)
    want = per_row[:rows]
    if col_major:
        want = want.t().contiguous().view(rows, groups)
    assert torch.equal(got, want)
    assert modules.kimi._x_scale_rows(stored, tokens, linear) is stored
    per_token = torch.arange(tokens, dtype=torch.float32)[:, None]
    linear = SimpleNamespace(quant_type=_qt(modules, "per_Token"))
    assert torch.equal(
        modules.kimi._x_scale_rows(per_token, rows, linear), per_token[:rows]
    )


# --------------------------------------------------------------------------
# The inline Triton kernel's bytes under TRITON_INTERPRET (a real Triton only;
# AITER stubbed). A child process, so TRITON_INTERPRET precedes the import.
# --------------------------------------------------------------------------

_INTERPRET_PROBE = r"""
import importlib, importlib.abc, importlib.util, sys
import torch
sys.path.insert(0, {tests!r})
from aiter_stub import _ExternalModuleLoader

class AiterOnly(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "aiter" or fullname.startswith("aiter."):
            return importlib.util.spec_from_loader(
                fullname, _ExternalModuleLoader(), is_package=True
            )
        return None

sys.meta_path.insert(0, AiterOnly())
ops = importlib.import_module("atom.model_ops.kimi_k3.attention_residual")
assert not ops._USE_AITER_ATTN_RES


def e8m0_quant(y, col_major):
    # per_1x128_e8m0_quant: RoundUp E8M0 of amax / 448, the power-of-two
    # multiply, the FP8 cast (triton_e8m0_quant.fp8_e8m0_group_scale)
    t, h = y.shape
    g = y.float().view(t, h // 128, 128)
    amax = g.abs().amax(-1).clamp(min=1e-10, max=448.0 * 2.0**119)
    bits = (amax * (1.0 / 448.0)).view(torch.int32)
    code = (bits >> 23) & 0xFF
    code = code + ((code < 0xFF) & ((bits & 0x7FFFFF) != 0)).to(torch.int32)
    mult = ((254 - code) << 23).view(torch.float32)
    q = (g * mult[..., None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    code = code.to(torch.uint8)
    if col_major:
        code = code.t().contiguous().view(t, h // 128)
    return q.view(t, h), code


cases = 0
for hidden in (1024, 7168):
    gen = torch.Generator().manual_seed(hidden)
    def rand(*shape, scale=1.0):
        return (torch.randn(*shape, generator=gen) * scale).bfloat16()
    tokens, slots = 3, 4
    bank0 = rand(tokens, slots, hidden)
    prefix = rand(tokens, hidden)
    adds = [rand(tokens, hidden), rand(tokens, hidden, scale=4.0)]
    sw = torch.randn(hidden, generator=gen) * 0.02
    ow = (torch.rand(hidden, generator=gen) + 0.5).bfloat16()
    for blocks in (1, 3):
        for n_add in (0, 1, 2):
            for close in (False, True):
                for col_major in (True, False):
                    args = (prefix, None, sw, 1e-6, adds[0] if n_add else None, ow,
                            1e-5, adds[1] if n_add == 2 else None)
                    bank = bank0.clone()
                    ref = ops._apply_attn_res_impl(
                        prefix, bank, *args[2:], None, blocks, close_block=close)
                    bank_q = bank0.clone()
                    got = ops._apply_attn_res_impl(
                        prefix, bank_q, *args[2:], torch.float8_e4m3fn, blocks,
                        close_block=close, quant_group=128,
                        scale_col_major=col_major)
                    want_q, want_s = e8m0_quant(ref[0], col_major)
                    assert got[0].dtype == torch.float8_e4m3fn
                    assert got[1].dtype == torch.float8_e8m0fnu
                    assert torch.equal(got[0].view(torch.uint8),
                                       want_q.view(torch.uint8)), (hidden, blocks, n_add, close, col_major)
                    assert torch.equal(got[1].view(torch.uint8), want_s), (hidden, blocks, n_add, close, col_major)
                    # the prefix and the banked block are the unquantized call's
                    ref_prefix, got_prefix = ref[-1], got[-1]
                    assert (ref_prefix is None) == (got_prefix is None)
                    if ref_prefix is not None:
                        assert torch.equal(ref_prefix, got_prefix)
                    assert torch.equal(bank, bank_q)
                    cases += 1
print("cases", cases)
"""


@pytest.mark.skipif(not importable("triton"), reason="needs a real Triton")
def test_inline_triton_kernel_bytes_under_the_interpreter():
    out = subprocess.run(
        [sys.executable, "-c", _INTERPRET_PROBE.format(tests=str(ROOT / "tests"))],
        env={**os.environ, "TRITON_INTERPRET": "1", "HIP_VISIBLE_DEVICES": ""},
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert out.returncode == 0, out.stdout + out.stderr[-4000:]
    assert "cases 48" in out.stdout


# --------------------------------------------------------------------------
# gfx1250: both kernels against aiter's mix + per_1x128_e8m0_quant.
# --------------------------------------------------------------------------


def _gpu_inputs(tokens, blocks, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape, scale=1.0):
        return (torch.randn(*shape, generator=gen, device="cuda") * scale).bfloat16()

    return {
        "prefix": randn(tokens, 7168),
        "bank": randn(tokens, 8, 7168),
        "adds": [randn(tokens, 7168), randn(tokens, 7168, scale=3.0)],
        "score_weight": randn(7168, scale=0.01).float(),
        "out_norm": randn(7168),
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ROCm GPU required")
@pytest.mark.parametrize("tokens", [1, 5, 90, 255, 600])
@pytest.mark.parametrize("blocks", [1, 3, 7])
@pytest.mark.parametrize("n_add", [0, 1, 2])
@pytest.mark.parametrize("close", [False, True])
@pytest.mark.parametrize("col_major", [True, False])
@torch.inference_mode()
def test_kernels_match_the_unfused_pair(tokens, blocks, n_add, close, col_major):
    pytest.importorskip("aiter")
    from aiter import dtypes

    from atom.model_ops.kimi_k3 import attention_residual as ops
    from atom.model_ops.linear import per_1x128_e8m0_quant

    x = _gpu_inputs(tokens, blocks, 20261208 + tokens + 10 * blocks + 100 * n_add)
    adds = [x["adds"][0] if n_add else None, x["adds"][1] if n_add == 2 else None]
    common = (x["prefix"], None, x["score_weight"], 1e-6, adds[0], x["out_norm"], 1e-5)
    bank = x["bank"].clone()
    ref = ops._apply_attn_res_impl(
        x["prefix"], bank, *common[2:], adds[1], None, blocks, close_block=close
    )
    want_q, want_s = per_1x128_e8m0_quant(ref[0], dtypes.fp8, col_major)
    bank_q = x["bank"].clone()
    got = ops._apply_attn_res_impl(
        x["prefix"],
        bank_q,
        *common[2:],
        adds[1],
        dtypes.fp8,
        blocks,
        close_block=close,
        quant_group=128,
        scale_col_major=col_major,
    )
    assert torch.equal(got[0].view(torch.uint8), want_q.view(torch.uint8))
    assert torch.equal(got[1].view(torch.uint8), want_s.view(torch.uint8))
    if ref[-1] is not None:
        assert torch.equal(got[-1], ref[-1])
    assert torch.equal(bank_q, bank)
