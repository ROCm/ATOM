# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The draft KV builder's backend refusal, which imports the aiter stack but
needs no GPU. The builder's cases that need one (the MiniMax-M3.1 DSpark draft's
attention, the Eagle3 proposer) are tests/gpu/test_draft_kv_builder.py; the rest
of its tests are tests/test_draft_kv_builder.py."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from atom.spec_decode.draft_kv import DraftKvPoolSpec, draft_kv_builder
from atom.utils import selector


@pytest.mark.parametrize("declared", [True, False])
def test_a_declared_pool_on_a_backend_that_cannot_own_one_is_refused(
    monkeypatch, declared
):
    """A draft that declares a pool of its own on a backend that owns none is
    refused here, not dropped: the target would still stage its slots and
    fail later without a builder. A draft that declares none gets None."""

    class _Backend:
        pass

    class _Draft:
        kv_pool_spec = DraftKvPoolSpec() if declared else None

    monkeypatch.setattr(selector, "get_attn_backend", lambda _family: _Backend)
    monkeypatch.setattr(selector, "attn_family", lambda _cfg: selector.Family.MLA)
    runner = SimpleNamespace(config=SimpleNamespace(kv_cache_dtype="bf16"))
    if declared:
        with pytest.raises(ValueError, match="cannot own a draft pool"):
            draft_kv_builder(runner, None, _Draft())
    else:
        assert draft_kv_builder(runner, None, _Draft()) is None
