# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""V4 Mono shares native FP4 pages across both scale layouts.

The kernel's scale reads and writes, and the real indexer stages compiled in
each layout, are in tests/gpu/model_ops/test_v4_mono_index_layout.py.
"""

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from atom.model_ops.attentions.pool_layout.v4_pool_fields import (
    FP4_GFX950_OPUS,
    FP4_GFX950_PRESHUFFLE,
    FP4_GFX1250_NATURAL,
)


@pytest.fixture(scope="module")
def config_module():
    # Load the real, host-only config without importing the V4 model's kernels.
    path = (
        Path(__file__).resolve().parents[2] / "atom/models/deepseek_v4/mono/config.py"
    )
    name = "_v4_mono_layout_test_config"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(name, None)


def test_layout_selects_a_distinct_compiled_variant(config_module):
    m = config_module
    old = m.V4Config(compress_ratio=4, max_seq=8192)
    new = replace(old, indexer_layout=FP4_GFX950_OPUS)
    old.validate()
    new.validate()

    def key(cfg):
        return m._variant_key(cfg, 4, 8, m.MoeMode.A8W4, False, None, 4, "two")

    assert old.indexer_layout == FP4_GFX950_PRESHUFFLE
    assert key(old) != key(new)
    # Storage sizes stay the same; only the byte interpretation differs.
    before, after = m.shape_dims(old), m.shape_dims(new)
    assert not before.pop("indexer_mfma_scales")
    assert after.pop("indexer_mfma_scales")
    assert before == after
    assert (
        m.shape_dims(replace(new, compress_ratio=128))["indexer_mfma_scales"] is False
    )


def test_other_arch_layout_is_refused(config_module):
    cfg = config_module.V4Config(indexer_layout=FP4_GFX1250_NATURAL)
    with pytest.raises(ValueError, match="unsupported Mono FP4 index layout"):
        cfg.validate()
