# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The gfx942 rows seam (mhc_rows_gfx942.py) on CPU with the kernels stubbed:
where its pack is built at load, which seam calls take it, that
v41_mhc_pre_delayed hands it the seam, and that Block's hooks build the pack
once and rewrite it in place after a weight update. Its outputs against the
Triton seam on a gfx942 GPU: tests/gpu/model_ops/."""

import pytest
import torch
from aiter_stub import atom_without_aiter

ROWS_MIN, HC, MIX, HIDDEN = 1024, 4, 24, 5120


@pytest.fixture(scope="module")
def loaded():
    # one load, so the model's rows seam module is the one the tests patch
    with atom_without_aiter() as load:
        yield (
            load("atom.model_ops.deepseek_v41.mhc_pre_delayed"),
            load("atom.models.deepseek_v41.model"),
        )


@pytest.fixture(scope="module")
def mhc(loaded):
    return loaded[0]


@pytest.fixture(scope="module")
def model(loaded):
    assert loaded[1].mhc_rows_gfx942 is loaded[0].mhc_rows_gfx942
    return loaded[1]


@pytest.fixture
def rows_mod(mhc, monkeypatch):
    """The rows seam module on a stubbed gfx942 whose kernels build."""
    rows_mod = mhc.mhc_rows_gfx942
    monkeypatch.setenv("ATOM_DSV41_MHC_ROWS", "1")
    monkeypatch.setenv("ATOM_DSV41_MHC_BACKEND", "auto")
    monkeypatch.setattr(rows_mod, "_on_gfx942", lambda device: True)
    monkeypatch.setattr(rows_mod, "_kernels", lambda device: (object(), {}))
    return rows_mod


def _common():
    return {
        "rms_eps": 1e-6,
        "hc_eps": 1e-6,
        "sinkhorn_iters": 20,
        "post_mult": 2.0,
        "norm_eps": 1e-6,
    }


def _misaligned(shape, dtype):
    """Contiguous, but one element past a 16-byte boundary."""
    n = 1
    for d in shape:
        n *= d
    return torch.zeros(n + 8, dtype=dtype)[1 : n + 1].view(shape)


def _fn(hidden=HIDDEN):
    return torch.zeros(MIX, HC * hidden)


def _norm():
    return torch.ones(HIDDEN, dtype=torch.bfloat16)


# name -> (fn, norm weight, built)
_PACK = {
    "default": (_fn, _norm, True),
    "fp32 norm": (_fn, lambda: torch.ones(HIDDEN), True),
    # only H=5120 is measured and checked; other sizes keep the backend
    "hidden 4096": (lambda: _fn(4096), _norm, False),
    "hidden 7168": (lambda: _fn(7168), _norm, False),
    "bf16 fn": (lambda: _fn().bfloat16(), _norm, False),
    "fn shape": (lambda: torch.zeros(MIX + 1, HC * HIDDEN), _norm, False),
    "strided fn": (lambda: torch.zeros(HC * HIDDEN, MIX).t(), _norm, False),
    "fp16 norm": (_fn, lambda: torch.ones(HIDDEN).half(), False),
    "strided norm": (
        _fn,
        lambda: torch.ones(2 * HIDDEN, dtype=torch.bfloat16)[::2],
        False,
    ),
    "misaligned norm": (
        _fn,
        lambda: _misaligned((HIDDEN,), torch.bfloat16),
        False,
    ),
}


@pytest.mark.parametrize("name", list(_PACK))
def test_pack_is_built_for_the_weights_it_was_checked_at(name, rows_mod):
    """pack() for each weight it accepts or refuses: a [64, 4H] BF16 hi/lo
    split, or None."""
    make_fn, make_norm, built = _PACK[name]
    got = rows_mod.pack(make_fn(), make_norm())
    if built:
        assert got.dtype == torch.bfloat16 and tuple(got.shape) == (64, HC * HIDDEN)
    else:
        assert got is None


@pytest.mark.parametrize(
    "env, backend, on_gfx942, kernels",
    [
        ("0", "auto", True, (object(), {})),  # ATOM_DSV41_MHC_ROWS=0
        ("1", "triton", True, (object(), {})),  # forces Triton, gfx942 included
        ("1", "auto", False, (object(), {})),  # not gfx942
        ("1", "auto", True, None),  # hipcc failed: the backend decides
    ],
)
def test_no_pack_where_the_seam_is_off(
    env, backend, on_gfx942, kernels, monkeypatch, rows_mod
):
    """The switches, the arch and a failed build each leave no pack."""
    monkeypatch.setenv("ATOM_DSV41_MHC_ROWS", env)
    monkeypatch.setenv("ATOM_DSV41_MHC_BACKEND", backend)
    monkeypatch.setattr(rows_mod, "_on_gfx942", lambda device: on_gfx942)
    monkeypatch.setattr(rows_mod, "_kernels", lambda device: kernels)
    assert rows_mod.pack(_fn(), _norm()) is None


class _NoEnv:
    def __getattr__(self, name):
        raise AssertionError(f"read {name}")


def _no_probe():
    raise AssertionError("probed the arch")


def test_no_pack_off_the_gpu_without_an_env_read(mhc, monkeypatch):
    """A CPU weight (a CPU model's post_load) gets no pack, before any env
    read or arch probe."""
    rows_mod = mhc.mhc_rows_gfx942
    monkeypatch.setattr(rows_mod, "envs", _NoEnv())
    monkeypatch.setattr(rows_mod, "_arch_ok", _no_probe)
    assert rows_mod.pack(_fn(), _norm()) is None


def _applies_case(rows=ROWS_MIN):
    return {
        "rows": rows,
        "rows_pack": torch.zeros(64, HC * HIDDEN, dtype=torch.bfloat16),
        "residual": torch.zeros(rows, HC, HIDDEN, dtype=torch.bfloat16),
        "sublayer_output": torch.zeros(rows, HIDDEN, dtype=torch.bfloat16),
    }


def _with(**changes):
    def change(case):
        case.update(changes)
        return case

    return change


# name -> (change to the default case, expected)
_APPLIES = {
    "default": (_with(), True),
    "no post": (_with(sublayer_output=None), True),  # a seam without a post
    "no pack": (_with(rows_pack=None), False),
    "decode rows": (lambda case: _applies_case(rows=ROWS_MIN - 1), False),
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
    """applies() for each seam call it takes or leaves, without reading the
    env or probing the arch: the pack decided those at load."""
    rows_mod = mhc.mhc_rows_gfx942
    monkeypatch.setattr(rows_mod, "envs", _NoEnv())
    monkeypatch.setattr(rows_mod, "_arch_ok", _no_probe)
    change, expected = _APPLIES[name]
    assert rows_mod.applies(**change(_applies_case())) is expected


def _seams(model, fn_packed=None):
    """The parts of a V4.1 Block its rows-pack hooks read, with Block's own
    hooks (a whole Block needs a model config)."""

    class Seams(torch.nn.Module):
        post_load_in_place = model.Block.post_load_in_place
        post_load = model.Block.post_load
        after_weight_update = model.Block.after_weight_update

    seams = Seams()
    for sublayer in ("attn", "ffn"):
        seams.register_parameter(
            f"hc_{sublayer}_fn",
            torch.nn.Parameter(torch.randn(MIX, HC * HIDDEN), requires_grad=False),
        )
        seams.register_buffer(f"hc_{sublayer}_fn_packed", fn_packed)
        seams.register_buffer(f"hc_{sublayer}_rows_pack", None)
        norm = torch.nn.Module()
        norm.weight = _norm()
        setattr(seams, f"{sublayer}_norm", norm)
    return seams


def test_block_packs_at_load_and_rewrites_in_place_after_an_update(model, rows_mod):
    """Block.post_load builds each pack once; after a write through
    .data.copy_() (the weight loader, WeightUpdater), which bumps no version,
    after_weight_update rewrites it where it is, so a graph captured before
    the update reads the new weight."""
    seams = _seams(model)
    seams.post_load()
    packs = [seams.hc_attn_rows_pack, seams.hc_ffn_rows_pack]
    addresses = [p.data_ptr() for p in packs]
    for sublayer in ("attn", "ffn"):
        getattr(seams, f"hc_{sublayer}_fn").data.copy_(torch.randn(MIX, HC * HIDDEN))
    seams.after_weight_update()
    assert seams.hc_attn_rows_pack is packs[0] and seams.hc_ffn_rows_pack is packs[1]
    assert [p.data_ptr() for p in packs] == addresses
    for sublayer, rows_pack in zip(("attn", "ffn"), packs):
        hilo = rows_pack.float()
        torch.testing.assert_close(
            hilo[:MIX] + hilo[MIX : 2 * MIX],
            getattr(seams, f"hc_{sublayer}_fn"),
            rtol=2**-14,
            atol=1e-6,
        )
        assert not hilo[2 * MIX :].any()


def test_block_says_its_post_load_runs_again_in_place(model):
    """A weight cache `load` may run Block.post_load again, since it rewrites
    the packs where they are (`post_load_refusal`)."""
    assert model.Block.post_load_in_place is True


def test_block_builds_no_rows_pack_beside_a_hip_pack(model, rows_mod):
    """Where HIP Mega-MHC packed fn (its own archs), that pack serves it."""
    seams = _seams(model, fn_packed=torch.zeros(1))
    seams.post_load()
    assert seams.hc_attn_rows_pack is None and seams.hc_ffn_rows_pack is None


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
