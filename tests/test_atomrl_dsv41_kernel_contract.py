# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""AtomRL's DeepSeek-V4.1 log-prob forward calls ATOM's kernels by name and argument
(``atomrl/atomrl/models/deepseek_v41``). AtomRL's CI does not start on a change of ``atom/``,
so this reads the source of both sides, importing neither.
"""

import ast
import inspect
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
MODEL = REPO / "atomrl/atomrl/models/deepseek_v41"
SEAM = REPO / "atom/model_ops/deepseek_v41/mhc_pre_delayed.py"
ATOM_MODEL = REPO / "atom/models/deepseek_v41/model.py"
ATTENTION = REPO / "atom/model_ops/v4_kernels/paged_2src.py"


def _function(path, name):
    found = [
        n
        for n in ast.walk(ast.parse(path.read_text()))
        if isinstance(n, ast.FunctionDef) and n.name == name
    ]
    assert len(found) == 1, f"{path}: {name} is defined {len(found)} times"
    return found[0]


def _signature(function):
    a, P = function.args, inspect.Parameter
    positional = [*a.posonlyargs, *a.args]
    required = len(positional) - len(a.defaults)
    params = [
        P(p.arg, P.POSITIONAL_OR_KEYWORD, default=P.empty if i < required else None)
        for i, p in enumerate(positional)
    ]
    params += [
        P(p.arg, P.KEYWORD_ONLY, default=P.empty if d is None else None)
        for p, d in zip(a.kwonlyargs, a.kw_defaults)
    ]
    return inspect.Signature(params)


def _calls(function, callee):
    """``(number of positional arguments, keywords)`` of each call of ``callee``."""
    return [
        (len(n.args), [k.arg for k in n.keywords if k.arg])
        for n in ast.walk(function)
        if isinstance(n, ast.Call) and ast.unparse(n.func) == callee
    ]


def _unpacked(tree, callee):
    """The names each ``a, b, ... = callee(...)`` unpacks into, without AtomRL's side prefix."""
    return [
        [
            ast.unparse(t).removeprefix("attn_").removeprefix("ffn_")
            for t in n.targets[0].elts
        ]
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign)
        and isinstance(n.value, ast.Call)
        and ast.unparse(n.value.func) == callee
    ]


def test_the_names_atomrl_imports_from_atom_are_defined():
    imported = {
        (n.module, name.name)
        for path in MODEL.rglob("*.py")
        for n in ast.walk(ast.parse(path.read_text()))
        if isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] == "atom"
        for name in n.names
    }
    assert {name for _, name in imported} == {
        "pack_mhc_fn",
        "pre_delayed",
        "sparse_attn_v4_paged_2src",
    }
    for module, name in imported:
        _function(REPO / f"{module.replace('.', '/')}.py", name)


def test_the_hyper_connection_seam_takes_atomrls_calls():
    seam = _signature(_function(SEAM, "pre_delayed"))
    ((n, keywords),) = _calls(_function(MODEL / "model.py", "_seam"), "seam")
    # what the callers of `_seam` pass on through its **owed
    owed = [
        k
        for _, k in _calls(
            _function(MODEL / "model.py", "_forward_seams"), "self._seam"
        )
    ]
    assert sorted(map(len, owed)) == [0, 3]
    for extra in owed:
        bound = seam.bind(*range(n), **dict.fromkeys(keywords + extra))
        assert list(bound.arguments)[:n] == [
            "residual",
            "pre_mix",
            "hc_fn",
            "hc_scale",
            "hc_base",
            "norm_weight",
        ]

    ((n, keywords),) = _calls(_function(MODEL / "model.py", "_seam"), "pack")
    _signature(_function(SEAM, "pack_mhc_fn")).bind(
        *range(n), **dict.fromkeys(keywords)
    )


def test_atomrl_unpacks_the_seam_as_atoms_model_does():
    # pre and post have one dtype and shape, so nothing else shows them swapped
    atom = _unpacked(ast.parse(ATOM_MODEL.read_text()), "pre_delayed")
    atomrl = _unpacked(_function(MODEL / "model.py", "_forward_seams"), "self._seam")

    assert len(atom) == 2
    assert atomrl == atom


def test_the_sparse_attention_takes_atomrls_call():
    ((n, keywords),) = _calls(
        _function(MODEL / "ops.py", "sparse_attention_csr"), "kernel"
    )
    kernel = _signature(_function(ATTENTION, "sparse_attn_v4_paged_2src"))

    bound = kernel.bind(*range(n), **dict.fromkeys(keywords))

    assert list(bound.arguments) == [
        "q",
        "unified_kv",
        "kv_indices_prefix",
        "kv_indptr_prefix",
        "kv",
        "kv_indices_extend",
        "kv_indptr_extend",
        "attn_sink",
        "softmax_scale",
    ]


def test_a_moved_argument_does_not_bind():
    seam = _signature(ast.parse("def f(a, b, *, c, d=None): pass").body[0])
    assert list(seam.bind(0, 1, c=2).arguments) == ["a", "b", "c"]
    # two swapped arguments still bind, so the names are what shows it
    swapped = _signature(ast.parse("def f(b, a, *, c, d=None): pass").body[0])
    assert list(swapped.bind(0, 1, c=2).arguments) == ["b", "a", "c"]
    for args, kwargs in (((0,), {"c": 2}), ((0, 1), {}), ((0, 1), {"c": 2, "e": 3})):
        with pytest.raises(TypeError):
            seam.bind(*args, **kwargs)
