# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""A token id outside the table reads a zero row; it never reaches a raw gather.

A speculative decode can leave the -1 truncation sentinel in `input_ids`.
`F.embedding` hands it to index_select, whose bounds assert takes the rank
down: a Kimi-K3 DP8EP8 decode (attention TP1) with DSpark died that way, where
the TP>1 path, which masks, could not. Every lookup goes through the masked
kernel instead, which is bit-identical for every id inside the table. The
kernel's own zero-row check is tests/gpu/test_embedding_out_of_range_ids.py.
"""

import pathlib
import re

ATOM = pathlib.Path(__file__).resolve().parents[1] / "atom"
RAW_GATHER = re.compile(r"\b(F|functional|torch)\.embedding\(")


def test_no_lookup_is_a_raw_gather():
    sources = sorted(ATOM.rglob("*.py"))
    assert sources, f"no sources under {ATOM}"
    offenders = [
        f"{path.relative_to(ATOM)}:{number}"
        for path in sources
        for number, line in enumerate(path.read_text().splitlines(), 1)
        if RAW_GATHER.search(line.split("#", 1)[0])
    ]
    assert offenders == [], f"route these through the masked kernel: {offenders}"
