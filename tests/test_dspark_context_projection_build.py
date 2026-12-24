# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The start line of a DSpark draft's bf16 context projection: the GEMM build
aiter's tuned table gives each captured size's rows, which is where a table from
AITER_CONFIG_GEMM_BF16 shows. CPU, the table stood in by a dict."""

import logging
import types

import pytest
import torch
from aiter_stub import atom_without_aiter

LINE = "DSpark context projection [rows, 40] x [8, 40]: "


@pytest.fixture
def said(monkeypatch, caplog):
    """The lines a proposer of 7 drafts logs at the end of its warmup, for an
    ``fc`` of ``dtype`` and a table of ``builds`` by rows."""
    with atom_without_aiter() as load:
        proposer = load("atom.spec_decode.dspark_proposer")
        tuned_gemm = load("aiter.tuned_gemm")

        def run(builds, sizes=(2, 1), dtype=torch.bfloat16, model=None):
            asked = []

            def lookup(M, N, K, bias, dtype, otype):
                asked.append((M, N, K, bias, dtype, otype))
                return builds.get(M)

            monkeypatch.setattr(tuned_gemm, "get_GEMM_A16W16_tuned_config", lookup)
            warmed = []
            monkeypatch.setattr(
                proposer.Drafter, "_warmup_draft_graphs", lambda *a: warmed.append(a)
            )
            p = object.__new__(proposer.DSparkProposer)
            fc = types.SimpleNamespace(weight=torch.empty(8, 40, dtype=dtype))
            p.model = types.SimpleNamespace(fc=fc) if model is None else model
            p.runner = types.SimpleNamespace(capture_sizes=list(sizes))
            p.mtp_k = 7
            caplog.clear()
            with caplog.at_level(logging.INFO, logger="atom"):
                p._warmup_draft_graphs("build", "trace")
            assert warmed == [(p, "build", "trace")]
            return [r.getMessage() for r in caplog.records], asked

        yield run


def _build(name, lib="flydsl"):
    return {"libtype": lib, "kernelName": name}


def test_each_captured_sizes_build_rows_of_one_build_together(said, monkeypatch):
    monkeypatch.setenv("ATOM_DSPARK_LATE_CTX_KV_JOIN", "1")  # the line is its own
    builds = {8: _build("a"), 16: _build("b"), 24: _build("b"), 32: None}
    lines, asked = said(builds, sizes=(4, 3, 2, 1))
    assert lines == [
        LINE + "8 rows flydsl a; 16,24 rows flydsl b; 32 rows no tuned build"
    ]
    bf16 = str(torch.bfloat16)
    assert asked == [(m, 8, 40, False, bf16, bf16) for m in (8, 16, 24, 32)]


@pytest.mark.parametrize("model", [None, types.SimpleNamespace(fc=None)])
def test_a_draft_without_a_bf16_projection_says_nothing(said, model):
    lines, asked = said({}, dtype=torch.float8_e4m3fn, model=model)
    assert lines == [] and asked == []
