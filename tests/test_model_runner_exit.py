# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""ModelRunner.exit runs once (`still_running` is cleared first), so a MegaMoE
close error must not cut the rest of the teardown short: it is raised only
after the dist env, the CUDA graphs, the KV cache and the model are released."""

import sys
from types import SimpleNamespace

import pytest
from aiter_stub import atom_without_aiter


def _failing(calls, name):
    def close():
        calls.append(name)
        raise RuntimeError(f"{name} failed")

    return close


@pytest.mark.parametrize("two_node", [False, True])
def test_a_failed_megamoe_close_still_releases_everything(monkeypatch, two_node):
    calls = []
    monkeypatch.setenv("ATOM_MORI_V2", "1")
    # The close `exit` imports; the operator module itself needs AITER.
    monkeypatch.setitem(
        sys.modules,
        "atom.model_ops.fused_moe.megamoe_internode_experts",
        SimpleNamespace(
            close_internode_instances=_failing(calls, "close_internode_instances")
        ),
    )
    runner = SimpleNamespace(
        still_running=True,
        config=SimpleNamespace(
            moe_backend="mega",
            sequence_parallel_size=1,
            parallel_config=SimpleNamespace(is_multinode_dp=two_node),
        ),
        vision_embeddings=SimpleNamespace(clear=lambda: None),
        structured_compile_executor=None,
        req_graph=object(),
        kv_cache=object(),
        model=object(),
        sp_mega_moe=SimpleNamespace(close=lambda: calls.append("sp_close")),
    )
    with atom_without_aiter() as load:
        mr = load("atom.model_engine.model_runner")
        mv2 = load("atom.model_ops.fused_moe.mori_v2_prepare_finalize")
        monkeypatch.setattr(
            mv2, "close_mega_transports", _failing(calls, "close_mega_transports")
        )
        monkeypatch.setattr(mr, "get_kvconnector", lambda: None)
        monkeypatch.setattr(mr, "destroy_dist_env", lambda: calls.append("destroy"))
        monkeypatch.setattr(mr.torch.cuda, "empty_cache", lambda: calls.append("empty"))
        with pytest.raises(RuntimeError, match="failed"):
            mr.ModelRunner.exit(runner)
    internode = ["close_internode_instances"] if two_node else []
    assert calls == [
        "sp_close",
        *internode,
        "close_mega_transports",
        "destroy",
        "empty",
    ]
    assert runner.req_graph is None
    assert not hasattr(runner, "kv_cache") and not hasattr(runner, "model")
