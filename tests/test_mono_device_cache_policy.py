# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A buffer access's cache-policy word by target
(``atom.mono.device.target.cache_policy``): every target the mono kernels
size for has one family's encoding, the words are LLVM's CPol bits (checked
against ``llc``'s assembly of each), ``ops.CM_*`` are the gfx940 family's,
and a target of no family is refused."""

import pytest

pytest.importorskip("aiter")
pytest.importorskip("flydsl")

from atom.mono.device import ops, target
from atom.mono.device.target import CachePolicy


@pytest.mark.parametrize("gfx", sorted(target.LDS_PER_CU))
def test_every_sized_target_has_an_encoding(gfx):
    assert set(target.cache_policy_words(gfx)) == set(CachePolicy)


def test_no_target_is_in_two_families():
    families = [archs for archs, _ in target.CACHE_POLICY_FAMILIES]
    assert not families[0] & families[1]


@pytest.mark.parametrize(
    "gfx, words",
    [
        # llc: sc1 (16), sc0 sc1 (17), nt (2).
        ("gfx950", {"DEFAULT": 0, "DEVICE": 16, "SYSTEM": 17, "NONTEMPORAL": 2}),
        # llc: scope:SCOPE_DEV (16), scope:SCOPE_SYS (24), th:TH_LOAD_NT (1).
        ("gfx1250", {"DEFAULT": 0, "DEVICE": 16, "SYSTEM": 24, "NONTEMPORAL": 1}),
    ],
)
def test_words_are_llvm_cpol_bits(gfx, words):
    assert {
        policy.name: word for policy, word in target.cache_policy_words(gfx).items()
    } == words


def test_ops_words_are_the_gfx940_familys():
    words = target.cache_policy_words("gfx950")
    assert (ops.CM_DEV, ops.CM_SYS, ops.CM_NT) == (
        words[CachePolicy.DEVICE],
        words[CachePolicy.SYSTEM],
        words[CachePolicy.NONTEMPORAL],
    )


@pytest.mark.parametrize("gfx", ["gfx90a", "gfx1100"])
def test_a_target_of_no_family_is_refused(gfx):
    with pytest.raises(ValueError, match=gfx):
        target.cache_policy_words(gfx)
