# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# Tests for the shuffled MLA KV layout's startup check
# (`check_kv_shuffled_supported`). attention_mla defines @triton.jit kernels and
# binds AITER's at import, which needs a GPU: it is imported where it is called.
# The flag mapping is in tests/test_mla_kv_shuffled.py.

from types import SimpleNamespace

import pytest


def _config(enable_tbo=False, prefix=False, chunked=False, spec=None):
    return SimpleNamespace(
        enable_tbo=enable_tbo,
        enable_prefix_caching=prefix,
        enable_chunked_prefill=chunked,
        speculative_config=spec,
    )


_SPEC = SimpleNamespace(num_speculative_tokens=1)


def _check(config, triton=False, sparse=False, dcp=1, page=1):
    from atom.model_ops.attention_mla import check_kv_shuffled_supported

    check_kv_shuffled_supported(
        config,
        use_triton_mla=triton,
        is_sparse_mla=sparse,
        dcp_world_size=dcp,
        mla_page_size=page,
    )


@pytest.mark.parametrize(
    "config, triton",
    [
        (_config(), False),
        (_config(enable_tbo=True), False),
        (_config(prefix=True, chunked=True), False),
        (_config(spec=_SPEC), True),
    ],
)
def test_kv_shuffled_supported(config, triton):
    _check(config, triton=triton)


@pytest.mark.parametrize(
    "kwargs, config, item",
    [
        ({"sparse": True}, _config(), "sparse MLA"),
        ({"dcp": 2}, _config(), "DCP>1"),
        ({"page": 64}, _config(), "ATOM_MLA_PAGE_SIZE>1"),
        ({}, _config(enable_tbo=True, prefix=True), "TBO with prefix caching"),
        ({}, _config(enable_tbo=True, chunked=True), "TBO with prefix caching"),
        ({}, _config(spec=_SPEC), "speculative decoding"),
    ],
)
def test_kv_shuffled_rejects(kwargs, config, item):
    with pytest.raises(ValueError, match=item):
        _check(config, **kwargs)


def test_kv_shuffled_rejects_lists_every_item():
    with pytest.raises(ValueError) as err:
        _check(
            _config(enable_tbo=True, prefix=True, spec=_SPEC),
            sparse=True,
            dcp=2,
            page=64,
        )
    for item in (
        "sparse MLA",
        "DCP>1",
        "ATOM_MLA_PAGE_SIZE>1",
        "TBO with prefix caching or chunked prefill",
        "speculative decoding without ATOM_USE_TRITON_MLA",
    ):
        assert item in str(err.value)
