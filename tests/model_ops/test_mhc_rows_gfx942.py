# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The gfx942 rows seam (mhc_rows_gfx942.py) on CPU with the kernels stubbed:
when it applies, that v41_mhc_pre_delayed hands it the seam, the hi/lo split
after an in-place weight update, and the private code-object cache. Its outputs
against the Triton seam on a gfx942 GPU: tests/gpu/model_ops/."""

import pytest
import torch
from aiter_stub import atom_without_aiter

ROWS_MIN, HC, MIX, HIDDEN = 1024, 4, 24, 5120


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


def _applies_case(rows=ROWS_MIN, hidden=HIDDEN, hc=HC):
    return {
        "residual": torch.zeros(rows, hc, hidden, dtype=torch.bfloat16),
        "hc_fn": torch.zeros(MIX, hc * hidden),
        "norm_weight": torch.ones(hidden, dtype=torch.bfloat16),
        "sublayer_output": torch.zeros(rows, hidden, dtype=torch.bfloat16),
        "w_preshuffle_bf16": False,
        "fuse_quant": False,
    }


def _misaligned(shape, dtype):
    """Contiguous, but one element past a 16-byte boundary."""
    n = 1
    for d in shape:
        n *= d
    return torch.zeros(n + 8, dtype=dtype)[1 : n + 1].view(shape)


def _with(**changes):
    def change(case):
        case.update(changes)
        return case

    return change


def _sized(**size):
    return lambda case: _applies_case(**size)


# name -> (change to the default case, expected)
_APPLIES = {
    "default": (_with(), True),
    "no post": (_with(sublayer_output=None), True),  # a seam without a post
    "fp32 norm": (_with(norm_weight=torch.ones(HIDDEN)), True),
    "decode rows": (_sized(rows=ROWS_MIN - 1), False),
    "hc_mult 3": (_sized(hc=3), False),
    # only H=5120 is measured and checked; other sizes keep the backend
    "hidden 4096": (_sized(hidden=4096), False),
    "hidden 7168": (_sized(hidden=7168), False),
    "packed bf16 fn": (_with(w_preshuffle_bf16=True), False),  # HIP backend
    "fuse_quant": (_with(fuse_quant=True), False),
    "fp32 residual": (_with(residual=torch.zeros(ROWS_MIN, HC, HIDDEN)), False),
    "strided residual": (
        _with(
            residual=torch.zeros(HC, ROWS_MIN, HIDDEN, dtype=torch.bfloat16).transpose(
                0, 1
            )
        ),
        False,
    ),
    "misaligned residual": (
        _with(residual=_misaligned((ROWS_MIN, HC, HIDDEN), torch.bfloat16)),
        False,
    ),
    "bf16 fn": (_with(hc_fn=torch.zeros(MIX, HC * HIDDEN).bfloat16()), False),
    "fn shape": (_with(hc_fn=torch.zeros(MIX + 1, HC * HIDDEN)), False),
    "strided fn": (_with(hc_fn=torch.zeros(HC * HIDDEN, MIX).t()), False),
    "fp16 norm": (_with(norm_weight=torch.ones(HIDDEN).half()), False),
    "strided norm": (
        _with(norm_weight=torch.ones(2 * HIDDEN, dtype=torch.bfloat16)[::2]),
        False,
    ),
    "misaligned norm": (
        _with(norm_weight=_misaligned((HIDDEN,), torch.bfloat16)),
        False,
    ),
    "strided sublayer": (
        _with(
            sublayer_output=torch.zeros(ROWS_MIN, HIDDEN, 2, dtype=torch.bfloat16)[
                ..., 0
            ]
        ),
        False,
    ),
    "misaligned sublayer": (
        _with(sublayer_output=_misaligned((ROWS_MIN, HIDDEN), torch.bfloat16)),
        False,
    ),
}


@pytest.mark.parametrize("name", list(_APPLIES))
def test_rows_seam_applies(name, monkeypatch, mhc):
    """applies() for each input it accepts or refuses, with the arch probe and
    the hipcc build stubbed."""
    rows_mod = mhc.mhc_rows_gfx942
    monkeypatch.setenv("ATOM_DSV41_MHC_ROWS", "1")
    monkeypatch.setenv("ATOM_DSV41_MHC_BACKEND", "auto")
    monkeypatch.setattr(rows_mod, "_arch_ok", lambda: True)
    monkeypatch.setattr(rows_mod, "_kernels", lambda device: (object(), {}))
    change, expected = _APPLIES[name]
    assert rows_mod.applies(**change(_applies_case())) is expected


@pytest.mark.parametrize(
    "env, backend, arch_ok, kernels",
    [
        ("0", "auto", True, (object(), {})),  # ATOM_DSV41_MHC_ROWS=0
        ("1", "triton", True, (object(), {})),  # forces Triton, gfx942 included
        ("1", "auto", False, (object(), {})),  # not gfx942
        ("1", "auto", True, None),  # hipcc failed: the backend decides
    ],
)
def test_rows_seam_off(env, backend, arch_ok, kernels, monkeypatch, mhc):
    """The switches, the arch and a failed build each keep the backend."""
    rows_mod = mhc.mhc_rows_gfx942
    monkeypatch.setenv("ATOM_DSV41_MHC_ROWS", env)
    monkeypatch.setenv("ATOM_DSV41_MHC_BACKEND", backend)
    monkeypatch.setattr(rows_mod, "_arch_ok", lambda: arch_ok)
    monkeypatch.setattr(rows_mod, "_kernels", lambda device: kernels)
    assert rows_mod.applies(**_applies_case()) is False


def test_decode_rows_read_no_env(monkeypatch, mhc):
    """A decode-size seam is refused on its shape, before any env read."""
    rows_mod = mhc.mhc_rows_gfx942

    class NoEnv:
        def __getattr__(self, name):
            raise AssertionError(f"read {name}")

    monkeypatch.setattr(rows_mod, "envs", NoEnv())
    assert rows_mod.applies(**_applies_case(rows=1)) is False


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


def test_code_object_cache_is_private(tmp_path, monkeypatch):
    """The code-object cache is a per-user directory under the temp dir, made
    0700; one that others can write to is refused rather than loaded from."""
    import os
    import stat

    from atom.model_ops import hip_gfx942

    monkeypatch.setattr(hip_gfx942.tempfile, "gettempdir", lambda: str(tmp_path))
    path = hip_gfx942._cache_dir()
    assert path == str(tmp_path / f"atom_hip_cache_{os.getuid()}")
    assert stat.S_IMODE(os.stat(path).st_mode) & 0o077 == 0
    os.chmod(path, 0o777)
    with pytest.raises(OSError):
        hip_gfx942._cache_dir()
