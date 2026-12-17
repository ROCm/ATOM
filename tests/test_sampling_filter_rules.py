# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`sampling_filter`'s one reading of a request's top-k / top-p, and the
ratio verify's FlyDSL kernels' reading of it only through `sampling_request`.

The tile statistics write a slot's window counts where
`sampling_filter.writes_window_counts` holds, and the renorm reads them
where `sampling_filter.reads_window_counts` does, each kernel calling its
own: every cell read is a cell written, over a grid of temperatures and
bounds whose edges (a top-k of 0 read as on, a vocab-wide top-k as on) part
a drifting reading from the other.
"""

import ast
import itertools
from pathlib import Path

import numpy as np
import pytest

from atom.model_ops.spec_sampling import sampling_filter
from atom.model_ops.spec_sampling.sampling_filter import (
    TOP_K_DISABLED,
    any_filter_enabled,
    reads_window_counts,
    top_k_enabled,
    top_p_enabled,
    writes_window_counts,
)
from atom.sampling_params import SAMPLER_EPS

VOCAB_SIZE = 129280
TOP_KS = (-1, 0, 1, 3000, VOCAB_SIZE - 1, VOCAB_SIZE, VOCAB_SIZE + 1)
TOP_PS = (0.0, 0.5, 0.9999999, 1.0, 1.5)
#: Greedy, the greedy temperature itself (greedy too), and a sampled one.
TEMPERATURES = (0.0, SAMPLER_EPS, 0.6)
SPEC_DIR = Path(sampling_filter.__file__).parent
READER = "sampling_request.py"


def bounds(top_k, top_p):
    """A request's bounds as `sampling_request.request_filter` maps them."""
    return (
        top_k if top_k_enabled(top_k) else TOP_K_DISABLED,
        top_p if top_p_enabled(top_p) else float("inf"),
    )


def expected_filters(top_k, top_p):
    """`SamplingParams`: a top-k of 1 to below the vocab cuts, as does a
    top-p below 1; -1, 0 and a vocab-wide top-k do not."""
    return (1 <= top_k < VOCAB_SIZE) or top_p < 1.0


@pytest.mark.parametrize("top_k", TOP_KS)
@pytest.mark.parametrize("top_p", TOP_PS)
def test_a_request_filters_by_the_one_reading(top_k, top_p):
    assert any_filter_enabled(*bounds(top_k, top_p), VOCAB_SIZE) == expected_filters(
        top_k, top_p
    )


def _assigned_from(tree, function, target):
    """The function names called in ``function``'s assignments to
    ``target``."""
    called = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == function:
            for a in ast.walk(node):
                if isinstance(a, ast.Assign) and target in _names(a.targets[0]):
                    called |= {
                        c.func.id
                        for c in ast.walk(a.value)
                        if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
                    }
    assert called, f"no call assigned to {target} in {function}"
    return called


def _module(name):
    return ast.parse((SPEC_DIR / name).read_text())


def test_each_kernel_takes_its_window_counts_condition_from_sampling_filter():
    """The stats decide a slot's counts by `writes_window_counts` over its
    request's filters (`request_filter`); the renorm its read by
    `reads_window_counts` (`renorm_slot` the request's filters,
    `_renorm_filtered_slot` the read; a pending slot's finish reads them
    only where it queued it)."""
    stats = _module("verify/softmax_tile_stats_from_logits.py")
    renorm = _module("verify/renorm/top_k_top_p_renorm_from_tile_stats.py")
    assert {"writes_window_counts", "request_filter"} <= _assigned_from(
        stats, "_build_stats", "counted"
    )
    assert {"reads_window_counts"} <= _assigned_from(
        renorm, "_renorm_filtered_slot", "is_read"
    )
    assert {"request_filter"} <= _assigned_from(renorm, "renorm_slot", "top_k")


def test_every_window_count_the_renorm_reads_the_stats_wrote():
    """Over every temperature (greedy, the greedy one itself, sampled; fp32,
    as the kernels hold it), bound and soundness: wherever
    `reads_window_counts` holds, `writes_window_counts` does, and the grid
    reaches a read."""
    reads = 0
    for top_k, top_p, temperature, is_sound in itertools.product(
        TOP_KS, TOP_PS, TEMPERATURES, (False, True)
    ):
        cell = (np.float32(temperature), *bounds(top_k, top_p), VOCAB_SIZE)
        read = reads_window_counts(cell[0], is_sound, *cell[1:])
        assert writes_window_counts(*cell) or not read, (top_k, top_p, temperature)
        reads += bool(read)
    assert reads


def test_an_off_top_k_bounds_nothing():
    for top_k in (-1, 0):
        assert bounds(top_k, 1.0)[0] == TOP_K_DISABLED > VOCAB_SIZE


def _flydsl_modules():
    for path in sorted(SPEC_DIR.rglob("*.py")):
        text = path.read_text()
        if "flydsl" in text and path.name != READER:
            yield path, ast.parse(text)


def _names(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def test_no_kernel_reads_a_raw_span_nor_a_verify_kernel_a_raw_filter():
    """Only `sampling_request` reads ``cu_num_draft_tokens`` and, for the
    verify's kernels, maps a raw top-k / top-p: a comparison of either to a
    literal or to the vocab there is a second reading. The sampled draft's
    kernels read their per-token top-k / top-p rows themselves
    (`sampling_filter.top_k_enabled`)."""
    found = []
    for path, tree in _flydsl_modules():
        is_verify = "verify" in path.relative_to(SPEC_DIR).parts
        for node in ast.walk(tree):
            if is_verify and isinstance(node, ast.Compare):
                names = _names(node)
                literal = any(
                    isinstance(n, ast.Constant) for n in [node.left, *node.comparators]
                )
                if names & {"top_k", "top_p"} and (literal or "vocab_size" in names):
                    found.append(f"{path.name}:{node.lineno}")
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id.startswith("ld_")
                and node.args
                and "cu_num_draft_tokens" in _names(node.args[0])
            ):
                found.append(f"{path.name}:{node.lineno}")
    assert not found, found
