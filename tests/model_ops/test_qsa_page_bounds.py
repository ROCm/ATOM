# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ATOM Project Contributors
"""Check that the QSA scorers mask page-table loads outside the score width."""

import ast
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[2] / "atom/model_ops/qwen4_exp/ops/qsa.py"


@pytest.mark.parametrize(
    ("scorer", "tile_width"), [("mfma", 128), ("stacked", 32), ("stacked", 64)]
)
@pytest.mark.parametrize(
    ("page_size", "table_width", "max_columns"),
    [(4, 16, None), (16, 17, None), (4, 19, None), (16, 32, 211)],
)
def test_qsa_scorer_page_load_bounds(
    scorer, tile_width, page_size, table_width, max_columns
):
    # Read the actual Triton load predicate without importing the GPU stack.
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    kernel = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == f"_qsa_paged_mqa_logits_{scorer}_kernel"
    )
    assignments = {
        node.targets[0].id: node.value
        for node in ast.walk(kernel)
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
    }
    load = assignments["physical"]
    mask = next(keyword.value for keyword in load.keywords if keyword.arg == "mask")
    assert isinstance(mask, ast.Name)
    predicate = compile(ast.Expression(assignments[mask.id]), str(SOURCE), "eval")

    num_columns = table_width * page_size
    if max_columns is not None:
        num_columns = min(num_columns, max_columns)
    bounds = {
        "PAGE_TABLE_WIDTH": 1 << (table_width - 1).bit_length(),
        "num_columns": num_columns,
    }
    for start in range(0, num_columns, tile_width):
        loaded = [
            column
            for column in range(start, start + tile_width)
            if eval(
                predicate,
                {"__builtins__": {}},
                dict(bounds, columns=column, logical_page=column // page_size),
            )
        ]
        assert loaded == list(range(start, min(start + tile_width, num_columns)))
