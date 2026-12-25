# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""What each colocated ATOM replica's actor gets in its environment."""

import json
import types

import pytest
import ray
from atomrl.engine.inference.atom_ray_server import ATOMReplicaManager
from atomrl.trainer.rl_trainer import _atomrl_model_runner


class _Group:
    num_workers = 4

    def execute_all_sync(self, method):
        assert method == "get_colocation_info"
        return [{"node_id": "ab" * 28, "gpu_ids": [i]} for i in range(self.num_workers)]


def _launch(monkeypatch, **kwargs):
    envs, engine_kwargs = [], []

    class _Remote:
        def options(self, **opts):
            envs.append(opts["runtime_env"]["env_vars"])
            return self

        def remote(self, **kw):
            engine_kwargs.append(kw["engine_kwargs"])
            return types.SimpleNamespace(
                launch=types.SimpleNamespace(remote=lambda: None)
            )

    monkeypatch.setattr(ray, "remote", lambda cls: _Remote())
    monkeypatch.setattr(ray, "get", lambda ref: ref)
    monkeypatch.setattr(
        ray,
        "get_runtime_context",
        lambda: types.SimpleNamespace(
            get_job_id=lambda: "01", get_node_id=lambda: "ab" * 28
        ),
    )
    monkeypatch.delenv("ATOMRL_ATOM_SLEEP_KEEPS_WEIGHTS", raising=False)
    mgr = ATOMReplicaManager(_Group(), "model", {"tensor_parallel_size": 2}, **kwargs)
    monkeypatch.setattr(mgr, "_get_true_vocab_size", lambda: None)
    mgr.create()
    return envs, engine_kwargs


@pytest.mark.parametrize("keep, want", [(True, "1"), (False, None)])
def test_sleep_keeps_weights_reaches_every_replica(monkeypatch, keep, want):
    """The runner reads it in ATOM's own processes, which inherit the replica actor's
    environment; set in the config only, it must not depend on the raylets'."""
    envs, _ = _launch(monkeypatch, sleep_keeps_weights=keep, atomrl_model_runner=True)

    assert len(envs) == 2
    assert [env.get("ATOMRL_ATOM_SLEEP_KEEPS_WEIGHTS") for env in envs] == [want, want]


@pytest.mark.parametrize("asked", [True, False])
def test_the_replicas_run_atomrls_runner_only_when_asked(monkeypatch, asked):
    """Any other model keeps ATOM's own runner, as before V4.1 needed AtomRL's."""
    _, engine_kwargs = _launch(monkeypatch, atomrl_model_runner=asked)

    assert len(engine_kwargs) == 2
    for kw in engine_kwargs:
        assert ("runner_qualname" in kw) is asked


def test_keeping_the_weights_through_a_sleep_needs_atomrls_runner():
    with pytest.raises(ValueError, match="atomrl_model_runner"):
        ATOMReplicaManager(_Group(), "model", {}, sleep_keeps_weights=True)


@pytest.mark.parametrize(
    "config, asked, want",
    [
        ({"model_type": "deepseek_v41", "text_config": {}}, None, True),
        ({"text_config": {"model_type": "deepseek_v41"}}, None, True),
        ({"model_type": "qwen3_moe"}, None, False),
        ({"model_type": "qwen3_moe"}, True, True),
        ({"model_type": "deepseek_v41"}, False, False),
        (None, None, False),
    ],
)
def test_atomrls_runner_is_on_by_default_for_deepseek_v41_only(
    tmp_path, config, asked, want
):
    if config is not None:
        (tmp_path / "config.json").write_text(json.dumps(config))
    atom_cfg = types.SimpleNamespace(atomrl_model_runner=asked)

    assert _atomrl_model_runner(atom_cfg, str(tmp_path)) is want
