# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The query tile of the DSV4.1 packed-cache prefill, without a GPU."""

import pytest

from atom.model_ops.attentions.deepseek_v41 import prefill_tile


@pytest.mark.parametrize(
    "arch,running_bs,tile",
    [
        ("gfx1250", 1, 384),
        ("gfx1250", 16, 384),
        ("gfx1250", 17, 32),
        ("gfx950", 1, 32),
        ("gfx942", 16, 32),
    ],
)
def test_prefill_query_tile_by_arch_and_requests(monkeypatch, arch, running_bs, tile):
    monkeypatch.setattr(prefill_tile, "_is_gfx1250", lambda: arch == "gfx1250")
    assert prefill_tile._prefill_query_tile(running_bs) == tile
