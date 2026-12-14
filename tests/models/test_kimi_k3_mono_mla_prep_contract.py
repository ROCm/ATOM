# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K2's MLA prep build (``ATOM_MONO_MLA_PREP``, P0 .. P5), traced compile-only:
no GPU, but FlyDSL and ``ARCH`` (``compile.trace``).

The prep build hands off exactly what the default build does before its tail;
the tail (``k2.mlaprep``) reads layer M-1's output from FING, which ``k2.up``
filled, exchanges its own seam's pairs and hands each stage's output to the
next through its pairs.
"""

import os

import pytest

pytest.importorskip("flydsl", reason="K2 is a FlyDSL kernel")
if not os.environ.get("ARCH"):
    pytest.skip("compile-only tracing needs ARCH", allow_module_level=True)

from atom.models.kimi_k3.mono.kernels import layer as k2
from atom.models.kimi_k3.mono.kernels.stages import mla_prep as pr
from atom.mono.plan.trace import Space
from atom.mono.runtime.compile import trace


@pytest.fixture(autouse=True)
def _no_disk_cache(monkeypatch):
    # a build served from FlyDSL's disk cache is not traced (``k2.build``
    # itself builds anew: only ``kernels.launcher`` holds a key's launcher)
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")


@pytest.mark.parametrize("w8", [False, True])
def test_prep_build_adds_only_its_tail(w8):
    """With o_proj / the shared experts bf16 or FP8 (``w8``)."""
    base_key = k2.K2Build(tokens=1, nblocks=2, w8=w8)
    key = k2.K2Build(tokens=1, nblocks=2, w8=w8, mla_prep=True, prep_nblocks=2)
    base = trace(k2.build(base_key), k2.abi_for(base_key))
    rec = trace(k2.build(key), k2.abi_for(key))
    assert not rec.unnamed
    assert rec.stages[-1] == "k2.mlaprep" and "k2.mlaprep" not in base.stages
    before = [(a.region, a.kind) for a in rec.accesses if a.stage != "k2.mlaprep"]
    assert before == [(a.region, a.kind) for a in base.accesses]
    tail = [a for a in rec.accesses if a.stage == "k2.mlaprep"]
    assert {a.region for a in tail} == set(pr.REGIONS) | {"fing"}
    for a in tail:
        if a.region == "fing":
            assert a.kind == "poll" and a.space is Space.PEER
        else:
            assert a.space is Space.SCRATCH
    # FING is put by the up stage, before the tail polls it
    assert {
        a.stage for a in base.accesses if a.region == "fing" and a.kind == "put"
    } == {"k2.up"}
    # each hand-off is put by its stage, then polled by the next: PXRDY (P0 ->
    # P1), P1DONE (P1 -> P2), P2DONE (P2 -> P3), P3DONE (P3 -> P4)
    for r in ("pxrdy", "p1done", "p2done", "p3done"):
        assert [a.kind for a in tail if a.region == r] == ["put", "poll"], r
    # every other region of the tail is put before it is polled
    for r in ("ppart", "pwgt", "pmsq", "pamx"):
        kinds = [a.kind for a in tail if a.region == r]
        assert kinds[0] == "put" and "poll" in kinds, (r, kinds)


def test_prep_symbol_and_abi():
    key = k2.K2Build(tokens=1, nblocks=2, mla_prep=True, prep_nblocks=2)
    assert k2.abi_for(key).names[-len(pr.ARGS) :] == pr.ARGS
    assert k2.abi_for(k2.K2Build(tokens=1, nblocks=2)) is k2.ABI
    with pytest.raises(AssertionError):
        k2.build(k2.K2Build(tokens=17, nblocks=2, mla_prep=True, prep_nblocks=2))
    with pytest.raises(AssertionError):
        k2.build(k2.K2Build(tokens=1, nblocks=2, mla_prep=True, prep_nblocks=3))
