# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ModelRunner.exit runs once (`still_running` is cleared first), so a MegaMoE
close error must not cut the rest of the teardown short: every close is
attempted, and the error is raised only after the dist env, the CUDA graphs,
the KV cache and the model are released."""

import contextlib
import sys
from types import SimpleNamespace

import pytest
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def modules():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            runner=load("atom.model_engine.model_runner"),
            mega_cco=load("atom.model_ops.fused_moe.mega_cco"),
        )


@pytest.mark.parametrize(
    "sp,failing",
    [
        (True, "sp_close"),
        (True, "close_mega_operators"),
        (False, None),
    ],
)
def test_a_failed_megamoe_close_still_releases_everything(
    modules, monkeypatch, sp, failing
):
    mr, mega_cco = modules.runner, modules.mega_cco
    calls = []

    def close(name):
        def run():
            calls.append(name)
            if name == failing:
                raise RuntimeError("close failed")

        return run

    # exit() imports close_mega_operators when it runs.
    monkeypatch.setitem(sys.modules, mega_cco.__name__, mega_cco)
    monkeypatch.setattr(mega_cco, "close_mega_operators", close("close_mega_operators"))
    monkeypatch.setattr(mr, "get_kvconnector", lambda: None)
    monkeypatch.setattr(mr, "destroy_dist_env", lambda: calls.append("destroy"))
    monkeypatch.setattr(mr.torch.cuda, "empty_cache", lambda: calls.append("empty"))
    runner = SimpleNamespace(
        still_running=True,
        vision_embeddings=SimpleNamespace(clear=lambda: None),
        structured_compile_executor=None,
        req_graph=object(),
        kv_cache=object(),
        model=object(),
        sp_mega_moe=SimpleNamespace(close=close("sp_close")) if sp else None,
    )

    expected = (
        pytest.raises(RuntimeError, match="close failed")
        if failing
        else contextlib.nullcontext()
    )
    with expected:
        mr.ModelRunner.exit(runner)
    closes = ["sp_close"] if sp else []
    assert calls == closes + ["close_mega_operators", "destroy", "empty"]
    assert runner.req_graph is None
    assert not hasattr(runner, "kv_cache") and not hasattr(runner, "model")
