# SPDX-License-Identifier: MIT
"""Exercise host dispatch predicates without importing Triton or a GPU model."""

import ast
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1] / "atom"


def _nodes(path):
    return ast.parse((ROOT / path).read_text()).body


def _load(nodes, scope):
    exec(compile(ast.Module(nodes, []), "<dispatch>", "exec"), scope)  # noqa: S102
    return scope


@pytest.mark.parametrize(
    "case",
    [
        "decode",
        "eager",
        "draft",
        "layer",
        "prefill",
        "mixed",
        "no_routes",
        "untracked",
        "unphased",
    ],
)
def test_deferred_shared_requires_target_decode(case):
    predicate = next(
        n
        for n in _nodes("utils/region_graph.py")
        if isinstance(n, ast.FunctionDef) and n.name == "decode_token_graph_capturing"
    )
    ctx = NS(
        is_draft=case == "draft",
        is_prefill=case == "prefill",
        forward_mode=NS(sync=NS(any_rank_has_prefill=case == "mixed")),
    )
    scope = _load(
        [predicate],
        {
            "torch": NS(
                compiler=NS(is_compiling=lambda: False),
                cuda=NS(is_current_stream_capturing=lambda: case != "eager"),
            ),
            "forward_context": NS(get_forward_context=lambda: NS(context=ctx)),
            "_local": NS(
                whole_side_streams=None if case == "untracked" else [],
                recording_phase=None,
            ),
            "_recorder": lambda: object() if case == "unphased" else None,
            "self": NS(_is_draft_layer=case == "layer"),
            "had_pre_routes": case != "no_routes",
        },
    )
    module = ast.Module(_nodes("models/deepseek_v41/moe.py"), [])
    (guard,) = [
        n.test
        for n in ast.walk(module)
        if isinstance(n, ast.If)
        and any(
            isinstance(c, ast.FunctionDef) and c.name == "produce_shared"
            for c in n.body
        )
    ]
    assert eval(compile(ast.Expression(guard), "<guard>", "eval"), scope) is (  # noqa: S307
        case == "decode"
    )
