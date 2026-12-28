# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_KIMI_K3_RES_BANKS without a GPU: the arithmetic, who reads which banks, and
when a site may use what a close made."""

import importlib
import importlib.util
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

PATH = Path(__file__).parents[1] / "atom/model_ops/stream_gemm/__init__.py"
LAYERS, BLOCK, H = 93, 12, 7168


@pytest.fixture(scope="module")
def rb():
    guard = types.ModuleType("aiter.jit.utils.torch_guard")
    guard.torch_compile_guard = lambda **_: lambda fn: fn
    names = ["aiter", "aiter.jit", "aiter.jit.utils", guard.__name__]
    saved = {n: sys.modules.get(n) for n in names}
    sys.modules.update({n: types.ModuleType(n) for n in names[:3]})
    sys.modules[guard.__name__] = guard
    spec = importlib.util.spec_from_file_location("stream_gemm_res_banks", PATH)
    package = importlib.util.module_from_spec(spec)
    package.__path__ = [str(PATH.parent)]
    sys.modules[package.__name__] = package
    try:
        spec.loader.exec_module(package)
        yield importlib.import_module(f"{package.__name__}.res_banks")
    finally:
        for name in (package.__name__, f"{package.__name__}.res_banks"):
            sys.modules.pop(name, None)
        for name, old in saved.items():
            sys.modules.pop(name) if old is None else sys.modules.update({name: old})


def _site(num_blocks, eps=1e-6):
    weight = torch.randn(H)
    return SimpleNamespace(
        num_blocks=num_blocks, eps=eps, score_weight=weight, first=weight.clone()
    )


def _model(layers=LAYERS, block=BLOCK, start=0, last=True):
    """The sites of a pipeline stage in the order they run, as `KimiLinearModel`
    hands them to `link`."""
    sites = []
    for layer in range(start, layers):
        sites.append((_site(-(-layer // block)), layer % block == 0))
        sites.append((_site(-(-(layer + 1) // block)), False))
    if last:
        sites.append((SimpleNamespace(num_blocks=None, eps=1e-6), False))
        sites[-1][0].score_weight = torch.randn(H)
    return sites


def test_the_mixture_splits_into_banks_and_prefix():
    """In fp64: a site's result from the banks' factors, their sum and the four sums
    over the prefix equals the residual over all candidates, epsilon and all."""
    g = torch.Generator().manual_seed(3)
    for banks in range(1, 9):
        v = torch.randn(banks, H, dtype=torch.float64, generator=g)
        v *= torch.rand(banks, 1, dtype=torch.float64, generator=g).mul(4).exp()
        x = torch.randn(H, dtype=torch.float64, generator=g) * 3
        w = torch.randn(H, dtype=torch.float64, generator=g) / 30
        for eps, out_eps in ((1e-6, 1e-6), (0.5, 0.25)):
            score = (
                lambda t, w=w, eps=eps: (t @ w) * (t.square().mean(-1) + eps).rsqrt()
            )
            every = torch.cat([v, x[None]])
            y = torch.softmax(score(every), 0) @ every
            want = y * (y.square().mean() + out_eps).rsqrt()

            s = score(v)
            m = s.max()
            factors = (s - m).exp()
            z, u = factors.sum(), factors @ v  # made at the close
            top = torch.maximum(score(x), m)
            cx, cb = (score(x) - top).exp(), (m - top).exp()
            kx, kb = cx / (cx + cb * z), cb / (cx + cb * z)
            square = kx**2 * (x @ x) + 2 * kx * kb * (x @ u) + kb**2 * (u @ u)
            got = (kx * x + kb * u) * (square / H + out_eps).rsqrt()
            assert torch.allclose(got, want, rtol=1e-12, atol=1e-13)


def test_every_site_past_the_first_block_has_one_closer(rb):
    sites = _model()
    groups = rb.link(sites, H)
    assert [g.banks for g in groups] == list(range(2, 9))
    assert [len(g.sites) for g in groups] == [24] * 6 + [18]
    for group in groups:
        assert group.closer.num_blocks == group.banks - 1
        assert all(s.num_blocks in (group.banks, None) for s in group.sites)
        assert all(s.readers is group for s in group.sites)
    linked = {id(s) for g in groups for s in g.sites}
    others = [s for s, _ in sites if id(s) not in linked]
    assert len(others) == 25 and all(s.num_blocks <= 1 for s in others)


def test_a_stage_starting_inside_a_block_links_from_its_first_close(rb):
    groups = rb.link(_model(layers=40, start=20, last=False), H)
    assert [(g.banks, len(g.sites)) for g in groups] == [(3, 24), (4, 7)]


def test_score_weights_become_rows_of_one_tensor(rb):
    groups = rb.link(_model(layers=26, last=False), H)
    group = groups[0]
    late = group.sites[-1]
    weight, late.score_weight = late.score_weight, None
    group.collect()
    assert not hasattr(group.closer, "reader_weights")  # one is still missing
    late.score_weight = weight
    group.collect()
    stack = group.closer.reader_weights
    assert stack.shape == (len(group.sites), H)
    for i, site in enumerate(group.sites):
        assert torch.equal(site.score_weight, site.first)
        assert site.score_weight.data_ptr() == stack.data_ptr() + i * H * 4
    before = [s.score_weight.clone() for s in group.sites]
    group.collect()  # a reload calls it again
    assert all(torch.equal(a, s.score_weight) for a, s in zip(before, group.sites))


class _Cuda:
    """A tensor that says it is on a GPU; only its address and shape are read."""

    def __init__(self, tensor):
        self.tensor = tensor

    is_cuda = True
    device = torch.device("cuda", 0)

    def __getattr__(self, name):
        return getattr(self.tensor, name)

    def __getitem__(self, i):
        return _Cuda(self.tensor[i])

    def view(self, *shape):
        return _Cuda(self.tensor.view(*shape))


@pytest.fixture
def launches(rb, monkeypatch):
    """What would run: (kernel, workgroups) of each launch."""
    log = []
    monkeypatch.setattr(rb, "_gfx950_256", lambda: True)
    monkeypatch.setattr(rb, "_stream", lambda device: (0, 0))
    monkeypatch.setattr(
        rb,
        "_workspace",
        lambda stream, device, sites, h: [
            _Cuda(torch.empty(sites * rb.MAX_ROWS * n)) for n in (h, 2)
        ],
    )
    monkeypatch.setattr(rb, "_sums_function", lambda device, *key: ("sums", *key))
    monkeypatch.setattr(rb, "_residual_function", lambda device, *key: ("site", *key))
    monkeypatch.setattr(
        rb,
        "_launch",
        lambda f, device, groups, threads, values: log.append((f, groups)),
    )
    rb._made.clear()
    rb.refuse.cache_clear()
    yield log
    rb._made.clear()


def _bank(rows, h=H):
    return _Cuda(torch.empty(rows, 8, h, dtype=torch.bfloat16))


def _run(rb, bank, banks, weight, adds=1):
    row = torch.empty(bank.size(0), H, dtype=torch.bfloat16)
    args = (row, None, bank, _Cuda(row), [row] * adds, weight, row[0], banks)
    return rb.residual(*args, 1e-6, 1e-6)


def test_every_reader_finds_its_own_sum(rb, launches):
    bank, weights = _bank(63), _Cuda(torch.empty(24, H))
    rb.close(bank, 5, weights, 1e-6)
    assert launches == [(("sums", H, 5, 6), (63, 4))]
    for k in range(24):
        sums, scores = rb.find(bank, 5, weights[k])
        assert sums.shape == (63, H) and scores.shape == (63, 2)
        made = rb._made[(0, 0)]
        assert sums.data_ptr() == made.sums.data_ptr() + k * H * 4
        assert sums.stride() == (24 * H, 1)
        assert scores.data_ptr() == made.scores.data_ptr() + k * 63 * 8
        assert _run(rb, bank, 5, weights[k], adds=k % 3)
        assert launches[-1] == (("site", H, k % 3, 0), 64 + 63)


def test_a_site_uses_nothing_made_for_another(rb, launches):
    bank, weights = _bank(9), _Cuda(torch.empty(24, H))
    assert not _run(rb, bank, 3, weights[0])  # no close yet
    rb.close(bank, 3, weights, 1e-6)
    del launches[:]
    assert _run(rb, bank, 3, weights[0])
    assert not _run(rb, bank, 2, weights[0])
    assert not _run(rb, bank, 3, _Cuda(torch.empty(H)))
    assert not _run(rb, _bank(9), 3, weights[0])  # another step's bank
    assert not _run(rb, bank, 3, _Cuda(weights.tensor.view(-1)[4 : H + 4]))
    rb.close(bank, 4, None, 1e-6)  # a close that makes nothing forgets the last one
    assert not _run(rb, bank, 3, weights[0])
    assert len(launches) == 1


def test_one_bank_needs_no_close(rb, launches):
    assert _run(rb, _bank(9), 1, _Cuda(torch.empty(H)), adds=2)
    assert launches == [(("site", H, 2, 1), 16 + 9)]


def test_a_second_workgroup_a_row_on_the_same_xcd(rb, launches):
    for rows in (1, 8, 63, rb.HELPED_ROWS, rb.HELPED_ROWS + 1, rb.MAX_ROWS):
        assert _run(rb, _bank(rows), 1, _Cuda(torch.empty(H)))
        groups = launches[-1][1]
        assert groups <= rb.CUS
        assert groups == rows or ((groups - rows) % 8 == 0 and groups >= 2 * rows)


def test_what_a_close_declines(rb, launches):
    weights = _Cuda(torch.empty(24, H))
    rb.close(_bank(1), 1, weights, 1e-6)
    rb.close(_bank(rb.MAX_ROWS + 1), 3, weights, 1e-6)
    rb.close(_bank(9, 512), 3, _Cuda(torch.empty(24, 512)), 1e-6)
    rb.close(_Cuda(torch.empty(9, 8, H)), 3, weights, 1e-6)  # an fp32 bank
    assert not launches and not rb._made


def test_workgroups_fill_the_cus(rb):
    for rows in range(1, rb.MAX_ROWS + 1):
        for banks in range(2, 9):
            for sites in (4, 18, 24):
                each = rb.sites_a_group(rows, sites, banks)
                groups = rows * -(-sites // each)
                assert each in rb.SITES
                # At most two on a CU at a time, or as many as 4 sites each make.
                assert groups <= 2 * rb.CUS or each == 4
    assert [rb.sites_a_group(r, 24, 8) for r in (7, 21, 28, 63, 126)] == [1, 2, 3, 6, 4]


def test_the_kernel_takes_what_the_host_passes(rb):
    """The parameters of both kernels, in number and order of kinds."""
    text = (PATH.parent / "res_banks.hip").read_text()
    kinds = lambda name: [
        "p" if "*" in a else a.split()[0]
        for a in re.search(rf"KERNEL {name}\((.*?)\)", text, re.DOTALL)[1].split(",")
    ]
    assert kinds("bank_sums") == ["p"] * 4 + ["uint64_t"] * 2 + ["uint32_t"] * 2 + [
        "float"
    ]
    want = ["p"] * 9 + ["uint64_t"] * 5 + ["float"] * 2 + ["uint32_t"]
    assert kinds("attn_res_sums") == want
