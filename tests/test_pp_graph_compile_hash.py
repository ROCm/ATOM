# SPDX-License-Identifier: MIT
"""Resident PP graph aux hooks cannot reuse the eager allocation trace."""

from tests.test_config_compile_hash import _hash


def test_pp_graph_hooks_have_a_separate_compile_key(monkeypatch):
    monkeypatch.delenv("ATOM_PP_CUDAGRAPH", raising=False)
    before = _hash(pipeline_parallel_size=2, enforce_eager=False)
    eager = _hash(pipeline_parallel_size=2, enforce_eager=True)
    monkeypatch.setenv("ATOM_PP_CUDAGRAPH", "1")
    assert _hash(pipeline_parallel_size=2, enforce_eager=False) != before
    assert _hash(pipeline_parallel_size=2, enforce_eager=True) == eager


def test_non_pp_compile_key_ignores_graph_opt_in(monkeypatch):
    monkeypatch.delenv("ATOM_PP_CUDAGRAPH", raising=False)
    before = _hash(pipeline_parallel_size=1)
    monkeypatch.setenv("ATOM_PP_CUDAGRAPH", "1")
    assert _hash(pipeline_parallel_size=1) == before
