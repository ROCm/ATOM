# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""ModelRunner.exit runs once (`still_running` is cleared first), so a MegaMoE
close error must not cut the rest of the teardown short: it is raised only
after the dist env, the CUDA graphs, the KV cache and the model are released."""

from types import SimpleNamespace

import pytest
from aiter_stub import atom_without_aiter


def _failing(calls, name):
    def close():
        calls.append(name)
        raise RuntimeError(f"{name} failed")

    return close


def test_a_failed_megamoe_close_still_releases_everything(monkeypatch):
    calls = []
    runner = SimpleNamespace(
        still_running=True,
        config=SimpleNamespace(moe_backend="mega", sequence_parallel_size=1),
        vision_embeddings=SimpleNamespace(clear=lambda: None),
        structured_compile_executor=None,
        req_graph=object(),
        kv_cache=object(),
        model=object(),
        sp_mega_moe=SimpleNamespace(close=lambda: calls.append("sp_close")),
    )
    with atom_without_aiter() as load:
        mr = load("atom.model_engine.model_runner")
        mega_cco = load("atom.model_ops.fused_moe.mega_cco")
        monkeypatch.setattr(
            mega_cco, "close_mega_operators", _failing(calls, "close_mega_operators")
        )
        monkeypatch.setattr(mr, "get_kvconnector", lambda: None)
        monkeypatch.setattr(mr, "destroy_dist_env", lambda: calls.append("destroy"))
        monkeypatch.setattr(mr.torch.cuda, "empty_cache", lambda: calls.append("empty"))
        with pytest.raises(RuntimeError, match="failed"):
            mr.ModelRunner.exit(runner)
    assert calls == ["sp_close", "close_mega_operators", "destroy", "empty"]
    assert runner.req_graph is None
    assert not hasattr(runner, "kv_cache") and not hasattr(runner, "model")
