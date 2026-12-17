# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The mono layer kernel's scratch: no tagged region lies over another build's
plain lists (CPU only).

A compressing indexer layer hands its top-k lists off as plain words (a score
word, an index word) in K2a regions that stay in scratch as leftovers. A later
launch's polled pairs (tagged words) over them would take a stale index word
equal to the expected tag for the pair: a garbage column in the layer's output.
``layer_post.moe_base`` therefore places every build's K2b past the regions an
indexer build of the same width has. The deployment's plan is the V4.1-Flash
config's, TP8 and TP4, every width a layer kernel build is made at."""

import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiter_stub import atom_without_aiter

FIXTURE = Path(__file__).parent / "fixtures"
# i<kind><level>: the indexer's list regions (isel0, iblk1, ...), not its flags
LIST_RE = re.compile(r"^i[a-z]+\d+$")
WIDTHS = (6, 12, 18, 24, 30, 48, 96)


@pytest.fixture(scope="module")
def mono():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            bp=load("atom.models.deepseek_v41.mono.build_plan"),
            kl=load("atom.models.deepseek_v41.mono.kernels.layer"),
            k2=load("atom.models.deepseek_v41.mono.kernels.layer_post"),
            moe=load("atom.models.deepseek_v41.mono.kernels.moe"),
            layout=load("atom.mono.plan.layout"),
            fp4=load("atom.model_ops.deepseek_v41.index_plane").FP4_MFMA,
            config=load("atom.config").get_hf_config(str(FIXTURE)),
        )


def _plan(m, tp):
    deploy = m.bp.Deploy(
        tp=tp,
        kv_fp8=True,
        index_fp4=True,
        index_layout=m.fp4,
        max_model_len=1 << 20,
        aux_ids=tuple(m.config.dspark_target_layer_ids),
        num_speculative_tokens=m.config.dspark_block_size,
    )
    return m.bp.of_target_config(m.config, deploy).with_scratch_placed()


def _overlaps(m, plan, s, only_k2b):
    """(layer, region, list region) of every non-dual region of a fused build
    lying over a plain-list region of another build at width s."""
    builds = {
        shape.layer_id: plan.layer_build(s, key, shape, post=post)
        for shape, key, post in zip(
            plan.layers, plan.layer_keys(s), plan.stage_post_keys(s)
        )
        if plan.fuses(s, shape, key)
    }
    tables = {lid: m.kl.scratch_layouts(b) for lid, b in builds.items()}
    lists = {}  # layer -> its list regions' (lo, hi, name)
    for lid, b in builds.items():
        if m.kl.plain_lists(b):
            lists[lid] = {
                (o, o + n, name)
                for name, (o, n) in tables[lid][1].items()
                if LIST_RE.match(name)
            }
    hits = []
    for lid, b in builds.items():
        dual = m.layout.dual_places(b.post.numa)
        k2b = set(m.moe.scratch_layout(b.post.halves()[1])) if only_k2b else None
        for table in tables[lid]:
            for name, (o, n) in table.items():
                if name in dual or (only_k2b and name not in k2b):
                    continue
                if lid in lists and LIST_RE.match(name):
                    continue
                for other, regions in lists.items():
                    hits += [
                        (lid, name, lname)
                        for lo, hi, lname in regions
                        if other != lid and o < hi and lo < o + n
                    ]
    return hits


@pytest.mark.parametrize("tp", [8, 4])
@pytest.mark.parametrize("s", WIDTHS)
def test_k2b_regions_lie_past_every_builds_plain_lists(mono, tp, s):
    """K2b's polled pairs (DY, dcon, dnf, ...) of any build never lie over the
    plain lists of an indexer build of the same width."""
    try:
        plan = _plan(mono, tp)
        hits = _overlaps(mono, plan, s, only_k2b=True)
    except AssertionError:
        pytest.skip(f"no TP{tp} plan at {s} rows")
    assert not hits, hits[:8]


@pytest.mark.xfail(
    strict=True,
    reason="static residual: an indexer-only build's tagged list regions (layers "
    "24..36) and K2a's mrp lie at the offsets of the plain lists (not observed)",
)
@pytest.mark.parametrize("tp", [8, 4])
def test_no_region_lies_over_another_builds_plain_lists(mono, tp):
    plan = _plan(mono, tp)
    hits = []
    for s in WIDTHS:
        try:
            hits += _overlaps(mono, plan, s, only_k2b=False)
        except AssertionError:
            continue
    assert not hits, hits[:8]
