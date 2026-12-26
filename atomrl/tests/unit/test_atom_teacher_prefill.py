# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from __future__ import annotations

import dataclasses
import importlib
import inspect
import json
import os
import re
import socket
import subprocess
import sys

import pytest
import torch
from atomrl.core.config import MooncakeTransferConfig
from atomrl.engine.inference import atom_teacher_engine
from atomrl.engine.inference.atom_teacher_engine import (
    _TEACHER_WORKER_SCRIPT,
    AtomTeacherEngine,
    _detect_local_ip,
    _reject_unknown_engine_settings,
    _require_single_step_prefill,
    _validate_aux_layer_ids,
)
from atomrl.transfer.eagle_mooncake_store import build_teacher_store
from atomrl.transfer.mooncake_config import MooncakeConfig


@pytest.mark.parametrize(
    "layout, error",
    [
        ("native-indexed", None),
        ("stale-index", "Native V4 shard extra.safetensors is missing norm.weight"),
        ("native-unindexed", None),
        ("native-missing-embed", "missing embed.weight"),
        ("native-missing-norm", "missing norm.weight"),
        ("hf", "missing head.weight"),
        ("hf-qwen3", None),
        ("hf-missing-norm", "missing head.weight"),
        ("nested-norm", "does not load checkpoint shard shards/extra.safetensors"),
        ("nested-layer", "does not load checkpoint shard shards/extra.safetensors"),
    ],
)
def test_worker_exports_checkpoint_weights(tmp_path, layout, error):
    from safetensors.torch import save_file

    model_type = "qwen3" if layout == "hf-qwen3" else "deepseek_v4"
    config = {
        "model_type": model_type,
        "num_hidden_layers": 4,
        "hidden_size": 3,
        "rms_norm_eps": 1e-6,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    native = ("head.weight", "embed.weight", "norm.weight")
    hf = ("lm_head.weight", "model.embed_tokens.weight", "model.norm.weight")
    expected = [
        torch.full((2, 3), 1.125, dtype=torch.float16),
        torch.full((2, 3), -2.25, dtype=torch.float16),
        torch.full((3,), 1.234567, dtype=torch.float32),
    ]
    names = hf if layout.startswith("hf") else native
    tensors = dict(zip(names, expected))
    if names == native:
        tensors.update(
            {"mtp.0." + key: torch.zeros_like(v) for key, v in zip(hf, expected)}
        )
    if layout.startswith("native-missing"):
        key = "embed.weight" if layout == "native-missing-embed" else "norm.weight"
        del tensors[key]
    elif layout == "hf-missing-norm":
        del tensors["model.norm.weight"]
    first = "weights.safetensors"
    if layout in ("native-indexed", "stale-index") or layout.startswith("nested-"):
        second = "extra.safetensors"
        if layout.startswith("nested-"):
            (tmp_path / "shards").mkdir()
            second = "shards/" + second
        moved = (
            {"layers.0.attn_norm.weight": torch.ones(3)}
            if layout == "nested-layer"
            else {"norm.weight": tensors.pop("norm.weight")}
        )
        weight_map = dict.fromkeys(tensors, first) | dict.fromkeys(moved, second)
        if layout == "stale-index":
            moved = {"other.weight": torch.ones(1)}
        save_file(moved, tmp_path / second)
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": weight_map})
        )
    save_file(tensors, tmp_path / first)

    out = tmp_path / "teacher"
    startup, marker, _ = _TEACHER_WORKER_SCRIPT.partition(
        "# ---- Create AsyncLLMEngine"
    )
    assert marker
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            startup,
            "-",
            "-",
            str(tmp_path),
            "1",
            str(out),
            "1",
            "8",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if error:
        assert proc.returncode != 0 and error in proc.stderr
        assert not list(out.glob("*.pt"))
        return
    assert proc.returncode == 0, proc.stderr
    head = torch.load(out / "lm_head_weight.pt", weights_only=True)
    embed = torch.load(out / "embed_weight.pt", weights_only=True)
    norm = torch.load(out / "norm_weight.pt", weights_only=True)
    assert norm["eps"] == 1e-6
    for actual, reference in zip((head, embed, norm["weight"]), expected):
        target = reference if model_type == "qwen3" else reference.bfloat16()
        torch.testing.assert_close(actual, target)
    if model_type == "qwen3":
        return
    # Check what the native model loader actually reads on a cold start.
    from atom.model_loader.weight_iterator import safetensors_weights_iterator

    engine_weights = dict(
        safetensors_weights_iterator(str(tmp_path), wants=native.__contains__)
    )
    for name, exported in zip(native, (head, embed, norm["weight"])):
        torch.testing.assert_close(exported, engine_weights[name].bfloat16())
    if layout == "native-indexed":
        torch.multiprocessing.spawn(
            _check_colocated_v4_weights,
            args=((tmp_path / "gloo").as_uri(), str(out)),
            nprocs=2,
        )


def _check_colocated_v4_weights(rank, rendezvous, weights_dir):
    from datetime import timedelta
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import patch

    from atomrl.trainer.spec_distill_trainer import SpecDistillTrainer

    dist = torch.distributed
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=30),
    )
    try:
        path = Path(weights_dir)
        head = torch.load(path / "lm_head_weight.pt", weights_only=True)
        embed = torch.load(path / "embed_weight.pt", weights_only=True)
        packed_norm = torch.load(path / "norm_weight.pt", weights_only=True)
        norm = packed_norm["weight"]
        with patch.object(atom_teacher_engine, "AtomTeacherEngine") as engine:
            teacher = engine.return_value
            teacher.get_lm_head_weight.return_value = head
            teacher.get_embed_weight.return_value = embed
            teacher.get_norm_weight.return_value = norm, packed_norm["eps"]
            trainer = SpecDistillTrainer.__new__(SpecDistillTrainer)
            trainer._device = torch.device("cpu")
            trainer._rank = rank
            trainer._is_distributed = True
            trainer.config = SimpleNamespace(
                policy=SimpleNamespace(
                    train_global_batch_size=1, max_total_sequence_length=4
                )
            )
            trainer._setup_teacher_atom(
                SimpleNamespace(gpu_ids=[0], tensor_parallel_size=1), "teacher"
            )
            for actual, expected in zip(
                (trainer._lm_head_weight, trainer._embed_weight, trainer._norm_weight),
                (head, embed, norm),
            ):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert trainer._norm_eps == packed_norm["eps"]
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "settings, requested_len, error",
    [
        ({}, 8, None),
        ({"max_model_len": None}, 8, None),
        ({"hf_overrides": {"rms_norm_eps": 1e-3}}, 8, None),
        (
            {"hf_overrides": {"max_position_embeddings": 6}},
            8,
            "exceeds engine context 6",
        ),
        ({"max_num_batched_tokens": 0}, 8, "max_num_batched_tokens=0 is below"),
        ({"max_model_len": 8, "max_num_batched_tokens": 8}, 8, None),
        ({"max_model_len": 12, "max_num_batched_tokens": 10}, 8, None),
        ({"max_model_len": 12, "max_num_batched_tokens": 7}, 8, "below max_seq_len=8"),
        ({"max_model_len": 6}, 8, "max_seq_len=8 exceeds engine context 6"),
        ({"max_model_len": 32}, 17, "max_seq_len=17 exceeds engine context 16"),
        ({"max_model_len": None}, 17, "max_seq_len=17 exceeds engine context 16"),
        (
            {"enable_chunked_prefill": True},
            8,
            "enable_chunked_prefill must be false",
        ),
        ({"enable_prefix_caching": True}, 8, "enable_prefix_caching must be false"),
    ],
)
def test_native_v4_hub_worker_pins_engine_to_exported_weights(
    tmp_path, settings, requested_len, error
):
    from safetensors.torch import save_file

    cache = tmp_path / "hub"
    model = cache / "models--fixture--teacher"
    a, b = "a" * 40, "b" * 40
    for rev, value in [(a, 1.0), (b, 2.0)]:
        snapshot = model / "snapshots" / rev
        snapshot.mkdir(parents=True)
        config = {
            "model_type": "deepseek_v4",
            "architectures": ["DeepseekV4ForCausalLM"],
            "num_hidden_layers": 6,
            "hidden_size": 1,
            "max_position_embeddings": 16,
            "rms_norm_eps": 1e-6,
        }
        (snapshot / "config.json").write_text(json.dumps(config))
        save_file(
            {
                name: torch.tensor([value])
                for name in ("head.weight", "embed.weight", "norm.weight")
            },
            snapshot / "model.safetensors",
        )
    ref = model / "refs" / "main"
    ref.parent.mkdir()
    ref.write_text(a)
    out = tmp_path / "weights"
    # Move the default branch after the real config read, before resolving
    # shards. Check the engine path and the transfer config it receives.
    startup, marker, _ = _TEACHER_WORKER_SCRIPT.partition("# ---- Signal ready ----")
    assert marker
    stub = """
import json, os, sys, types
from pathlib import Path
from transformers import PretrainedConfig
read = PretrainedConfig.get_config_dict
def move(*args, **kw):
    result = read(*args, **kw)
    Path(os.environ["TEST_REF"]).write_text("b"*40)
    return result
PretrainedConfig.get_config_dict = move
def engine(path, **kw):
    assert Path(path).name == "a"*40 and not kw["enable_chunked_prefill"] and not kw["enable_prefix_caching"]
    expected = json.loads(sys.argv[8])
    assert ("max_model_len" in kw) == ("max_model_len" in expected)
    assert kw.get("max_model_len") == expected.get("max_model_len")
    assert kw["enforce_eager"]
    def configure(taps, transfer):
        assert transfer["max_seq_len"] == int(os.environ["TEST_TRANSFER_LEN"])
    return types.SimpleNamespace(configure_hidden_states=configure)
sys.modules["atom.rollout.async_engine"] = types.SimpleNamespace(AsyncLLMEngine=engine)
"""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            stub + startup,
            "-",
            "-",
            "fixture/teacher",
            "1",
            str(out),
            "1",
            str(requested_len),
            json.dumps(settings),
        ],
        env=dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            HF_HUB_CACHE=str(cache),
            TRANSFORMERS_CACHE=str(cache),
            TEST_REF=str(ref),
            TEST_TRANSFER_LEN=str(requested_len),
        ),
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if error:
        assert proc.returncode != 0 and error in proc.stderr
        return
    assert proc.returncode == 0, proc.stderr
    assert ref.read_text() == b
    assert torch.load(out / "lm_head_weight.pt", weights_only=True).item() == 1.0
    exported_norm = torch.load(out / "norm_weight.pt", weights_only=True)
    assert exported_norm["eps"] == settings.get("hf_overrides", {}).get(
        "rms_norm_eps", 1e-6
    )


@pytest.mark.parametrize(
    "config",
    [
        {"model_type": "deepseek_v41"},
        {"model_type": "wrapper", "text_config": {"model_type": "deepseek_v41_text"}},
    ],
)
def test_v41_teacher_refuses_before_loading_weights(tmp_path, config):
    (tmp_path / "config.json").write_text(json.dumps(config))
    startup, marker, _ = _TEACHER_WORKER_SCRIPT.partition(
        "# ---- Create AsyncLLMEngine"
    )
    assert marker
    output = tmp_path / "weights"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            startup,
            "-",
            "-",
            str(tmp_path),
            "1",
            str(output),
            "1",
            "8",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode != 0 and "hc_head-reduced [T, D]" in proc.stderr
    assert not list(output.glob("*.pt"))


_SINGLE_STEP = {
    "max_num_batched_tokens": 8192,
    "enable_chunked_prefill": False,
    "enable_prefix_caching": False,
}
_UNSET = object()


# ---- settings under which the captured hidden states would be wrong ----


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("max_num_batched_tokens", 8191, "max_num_batched_tokens=8191"),
        ("enable_chunked_prefill", True, "enable_chunked_prefill must be false"),
        ("enable_prefix_caching", True, "enable_prefix_caching must be false"),
        ("enable_tbo", True, "enable_tbo must be false"),
        ("enforce_eager", False, "enforce_eager must be true"),
        ("prefill_context_parallel_size", 2, "prefill_context_parallel_size must"),
        ("pipeline_parallel_size", 2, "pipeline_parallel_size must be 1"),
        # ATOM turns both on unless told otherwise, so silence is not consent.
        ("enable_chunked_prefill", _UNSET, "enable_chunked_prefill must be false"),
        ("enable_prefix_caching", _UNSET, "enable_prefix_caching must be false"),
    ],
)
def test_only_a_whole_eager_prefill_per_step_is_accepted(name, value, message):
    _require_single_step_prefill(_SINGLE_STEP, max_seq_len=8192)

    settings = {**_SINGLE_STEP, name: value}
    if value is _UNSET:
        del settings[name]
    with pytest.raises(ValueError, match=message):
        _require_single_step_prefill(settings, max_seq_len=8192)


def test_settings_atom_would_ignore_are_rejected():
    known = {"max_model_len", "enable_prefix_caching"}

    _reject_unknown_engine_settings({"max_model_len": 8192}, known)
    with pytest.raises(ValueError, match=r"\['enable_prefix_cache', 'kv_dtype'\]"):
        _reject_unknown_engine_settings(
            {"max_model_len": 8192, "kv_dtype": "fp8", "enable_prefix_cache": False},
            known,
        )


def test_aux_layer_ids_are_sorted_and_checked_against_the_teacher_depth():
    assert _validate_aux_layer_ids([9, 1, "5"], num_layers=10) == [1, 5, 9]
    with pytest.raises(ValueError, match=r"\[-1, 10\] are outside the teacher's 10"):
        _validate_aux_layer_ids([1, 10, -1], num_layers=10)


def test_worker_script_delegates_the_strict_checks_and_stays_prefill_only():
    compile(_TEACHER_WORKER_SCRIPT, "atom_teacher_worker", "exec")
    script = _TEACHER_WORKER_SCRIPT
    # Refused before the engine spends minutes loading the model.
    assert (
        0
        < script.index("_require_single_step_prefill(")
        < script.index("AsyncLLMEngine(model_path")
    )
    assert "_reject_unknown_engine_settings(" in _TEACHER_WORKER_SCRIPT
    assert (
        "_validate_aux_layer_ids(aux_layer_ids_arg, num_layers)"
        in _TEACHER_WORKER_SCRIPT
    )
    # The worker picks no runner, so every path runs ATOM's.
    assert "runner_qualname" not in _TEACHER_WORKER_SCRIPT
    assert "torchspec" not in _TEACHER_WORKER_SCRIPT.lower()
    assert "generate_tokens" not in _TEACHER_WORKER_SCRIPT
    # Keys keep the layout they have always had: prefix, request, row.
    assert 'f"{key_prefix}_{req_counter}_{i}"' in script
    # Only explicit tap counts need AtomRL's buffer-sizing helper. Other
    # worker paths may import AtomRL conditionally during setup.
    assert '"host_buffer_size":' not in script
    unconditional = [
        line
        for line in script.splitlines()
        if line.startswith(("import atomrl", "from atomrl"))
    ]
    assert unconditional == []
    configured_only = script[
        script.index("\nif aux_layer_ids_arg:\n    from atomrl.transfer") :
    ]
    assert 'mooncake_config["host_buffer_size"] = calculate_eagle3_buffer_size(' in (
        configured_only[: configured_only.index("\nengine.configure_hidden_states(")]
    )


def test_worker_names_atomrls_store_and_passes_what_it_takes():
    """ATOM's runner imports the callable the worker names and calls it with
    the rest of the dict, after the model has loaded: a path that does not
    resolve, or a key the store's config does not have, fails minutes in."""
    script = _TEACHER_WORKER_SCRIPT
    config = script[
        script.index("\nmooncake_config = {") : script.index(
            "\nengine.configure_hidden_states("
        )
    ]
    (qualname,) = re.findall(r'"store_qualname": "([\w.]+)"', config)
    module_name, _, name = qualname.rpartition(".")
    assert getattr(importlib.import_module(module_name), name) is build_teacher_store

    keys = set(re.findall(r'^    "(\w+)":', config, flags=re.MULTILINE))
    keys |= set(re.findall(r'^    mooncake_config\["(\w+)"\] =', config, re.MULTILINE))
    assert {"store_qualname", "hidden_dim", "host_buffer_size"} <= keys
    fields = {field.name for field in dataclasses.fields(MooncakeConfig)}
    assert keys - {"store_qualname"} <= fields


# ---- which local address other nodes can reach ----


class _RouteSocket:
    """UDP socket stand-in: ``routes`` maps a probe host to the local address."""

    routes: dict = {}  # noqa: RUF012 -- set per test
    probed: list = []  # noqa: RUF012 -- set per test

    def __init__(self, *args):
        self._local = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def connect(self, address):
        _RouteSocket.probed.append(address)
        if address[0] not in _RouteSocket.routes:
            raise OSError("unreachable")
        self._local = _RouteSocket.routes[address[0]]

    def getsockname(self):
        return (self._local, 0)


@pytest.fixture
def routes(monkeypatch):
    _RouteSocket.routes = {"8.8.8.8": "10.0.0.5"}
    _RouteSocket.probed = []
    monkeypatch.setattr(atom_teacher_engine.socket, "socket", _RouteSocket)
    return _RouteSocket


def test_local_ip_follows_the_route_to_the_mooncake_master(routes):
    routes.routes["192.168.7.1"] = "192.168.7.20"

    assert _detect_local_ip("192.168.7.1") == "192.168.7.20"
    assert routes.probed == [("192.168.7.1", 1)]


@pytest.mark.parametrize("peer", ["", "localhost", "127.0.0.1", "::1"])
def test_local_ip_uses_the_default_route_without_a_remote_master(routes, peer):
    assert _detect_local_ip(peer) == "10.0.0.5"
    assert routes.probed == [("8.8.8.8", 80)]


def test_local_ip_falls_back_when_the_master_is_unroutable(routes):
    assert _detect_local_ip("192.168.7.1") == "10.0.0.5"
    assert routes.probed == [("192.168.7.1", 1), ("8.8.8.8", 80)]


def test_local_ip_falls_back_to_a_hostname_lookup(routes, monkeypatch):
    routes.routes = {}
    monkeypatch.setattr(socket, "gethostbyname", lambda host: "172.16.0.9")

    assert _detect_local_ip("192.168.7.1") == "172.16.0.9"


# ---- the Mooncake settings handed to the worker process ----


class _Spawned(Exception):
    """Raised in place of starting the worker; carries its environment."""


@pytest.fixture
def worker_env(tmp_path, monkeypatch, routes):
    """Return the environment ``start()`` would give the worker process."""
    monkeypatch.setattr(atom_teacher_engine, "_HIDDEN_XFER_DIR", str(tmp_path))

    def spawn(*args, **kwargs):
        raise _Spawned(kwargs["env"])

    monkeypatch.setattr(atom_teacher_engine.subprocess, "Popen", spawn)

    def start(mooncake, **engine_kwargs):
        engine = AtomTeacherEngine(
            "/models/teacher",
            tensor_parallel_size=1,
            mooncake_config=mooncake,
            **engine_kwargs,
        )
        with pytest.raises(_Spawned) as spawned:
            engine.start()
        return spawned.value.args[0]

    return start


@pytest.mark.parametrize(
    "mooncake",
    [
        # AtomRL's defaults: nothing set under ``mooncake:`` in the YAML.
        MooncakeTransferConfig(),
        MooncakeTransferConfig(
            protocol="tcp",
            global_segment_size="64GB",
            local_buffer_size="8GB",
            enable_hard_pin=True,
        ),
    ],
    ids=["defaults", "sized"],
)
def test_same_node_teacher_keeps_its_fixed_mooncake_settings(worker_env, mooncake):
    """An Eagle3 teacher on the trainer's node starts as it did before DSpark."""
    env = worker_env(mooncake)

    assert env["MOONCAKE_PROTOCOL"] == mooncake.protocol
    assert env["MOONCAKE_GLOBAL_SEGMENT_SIZE"] == str(16 * 1024**3)
    assert env["MOONCAKE_LOCAL_BUFFER_SIZE"] == str(4 * 1024**3)
    assert env["MOONCAKE_ENABLE_HARD_PIN"] == "0"


def test_same_node_teacher_ignores_a_key_prefix_left_in_the_environment(
    worker_env, monkeypatch
):
    """Its keys carry the worker's pid; an inherited prefix would repeat keys."""
    monkeypatch.setenv("ATOMRL_ATOM_KEY_PREFIX", "leftover")

    assert "ATOMRL_ATOM_KEY_PREFIX" not in worker_env(MooncakeTransferConfig())
    assert (
        worker_env(MooncakeTransferConfig(protocol="tcp"), key_prefix="atom_ray_t3")[
            "ATOMRL_ATOM_KEY_PREFIX"
        ]
        == "atom_ray_t3"
    )


_REMOTE_MASTER = "192.168.7.1:50051"


def test_same_node_teacher_advertises_the_default_route_address(worker_env, routes):
    """Where the Mooncake master is does not change what an Eagle3 teacher advertises."""
    routes.routes["192.168.7.1"] = "192.168.7.20"

    env = worker_env(MooncakeTransferConfig(master_server_address=_REMOTE_MASTER))

    assert env["MOONCAKE_LOCAL_HOSTNAME"] == "10.0.0.5"
    assert routes.probed == [("8.8.8.8", 80)]


def test_teacher_actor_worker_advertises_the_address_that_reaches_the_master(
    worker_env, routes
):
    routes.routes["192.168.7.1"] = "192.168.7.20"

    env = worker_env(
        MooncakeTransferConfig(protocol="tcp", master_server_address=_REMOTE_MASTER),
        worker_mooncake_from_config=True,
    )

    assert env["MOONCAKE_LOCAL_HOSTNAME"] == "192.168.7.20"
    assert routes.probed == [("192.168.7.1", 1)]
    # The trainer-side client is set up in start() too, after the worker is
    # ready, which no test reaches: it has to take its address the same way.
    start = inspect.getsource(AtomTeacherEngine.start)
    assert start.count("self._advertised_local_ip()") == 2
    assert "_detect_local_ip(" not in start


def test_teacher_actor_worker_follows_the_mooncake_config(worker_env):
    env = worker_env(
        MooncakeTransferConfig(
            protocol="tcp",
            global_segment_size="64GB",
            local_buffer_size="8GB",
            enable_hard_pin=True,
        ),
        worker_mooncake_from_config=True,
    )

    assert env["MOONCAKE_GLOBAL_SEGMENT_SIZE"] == str(64 * 1024**3)
    assert env["MOONCAKE_LOCAL_BUFFER_SIZE"] == str(8 * 1024**3)
    assert env["MOONCAKE_ENABLE_HARD_PIN"] == "1"


def test_teacher_actor_worker_refuses_rdma_without_a_device(
    tmp_path, monkeypatch, routes
):
    monkeypatch.setattr(atom_teacher_engine, "_HIDDEN_XFER_DIR", str(tmp_path))
    engine = AtomTeacherEngine(
        "/models/teacher",
        tensor_parallel_size=1,
        mooncake_config=MooncakeTransferConfig(protocol="rdma", device_name=""),
        worker_mooncake_from_config=True,
    )

    with pytest.raises(ValueError, match="device_name"):
        engine.start()


# ---- the manifest API, against a worker that never starts ----


class _RecordingWorker:
    """Replaces the command channel: records what the worker would be sent."""

    def __init__(self, response):
        self.response = response
        self.commands = []
        self.payloads = []

    def __call__(self, cmd, **kwargs):
        self.commands.append(cmd)
        self.payloads.append(torch.load(cmd["input_path"], weights_only=True))
        return self.response


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.setattr(atom_teacher_engine, "_HIDDEN_XFER_DIR", str(tmp_path))
    engine = AtomTeacherEngine(
        "/models/teacher",
        tensor_parallel_size=1,
        aux_layer_ids=[1, 3, 5, 7, 9],
        consume_hidden_states=False,
    )
    monkeypatch.setattr(AtomTeacherEngine, "is_alive", property(lambda self: True))
    engine._aux_layer_indices = [1, 3, 5, 7, 9]
    return engine


def test_manifest_sends_row_lengths_and_returns_only_metadata(engine, tmp_path):
    worker = _RecordingWorker(
        {
            "status": "ok",
            "B": 2,
            "T": 4,
            "D": 16,
            "mooncake_keys": ["k_0", "k_1"],
            "seq_lens": {"k_0": 4, "k_1": 2},
        }
    )
    engine._send_cmd_unlocked = worker
    input_ids = torch.tensor([[5, 6, 7, 8], [9, 10, 0, 0]])
    attention_mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])

    manifest = engine.extract_hidden_state_manifest(input_ids, attention_mask)

    assert manifest == {
        "mooncake_keys": ["k_0", "k_1"],
        "sequence_lengths": [4, 2],
        "sequence_width": 4,
        "hidden_dim": 16,
        "num_aux_layers": 5,
    }
    (command,) = worker.commands
    assert command["cmd"] == "extract_hidden"
    (payload,) = worker.payloads
    assert torch.equal(payload["input_ids"], input_ids)
    assert payload["lengths"].tolist() == [4, 2]
    # The request file is scratch space in shared memory; it must not pile up.
    assert list(tmp_path.iterdir()) == []


def test_manifest_removes_the_request_file_when_the_worker_fails(engine, tmp_path):
    def failing_worker(cmd, **kwargs):
        raise RuntimeError("worker died")

    engine._send_cmd_unlocked = failing_worker

    with pytest.raises(RuntimeError, match="worker died"):
        engine.extract_hidden_state_manifest(
            torch.tensor([[1, 2]]), torch.tensor([[1, 1]])
        )

    assert list(tmp_path.iterdir()) == []


def test_manifest_reports_a_worker_side_error(engine):
    engine._send_cmd_unlocked = _RecordingWorker({"status": "error", "error": "oom"})

    with pytest.raises(RuntimeError, match="extract_hidden failed"):
        engine.extract_hidden_state_manifest(
            torch.tensor([[1, 2]]), torch.tensor([[1, 1]])
        )


def test_buffers_are_sized_for_the_configured_aux_layers():
    assert AtomTeacherEngine("/m", aux_layer_ids=[1, 2, 3, 4, 5])._num_aux_layers == 5
    assert AtomTeacherEngine("/m")._num_aux_layers == 3


def test_worker_log_tail_returns_the_last_lines(tmp_path):
    engine = AtomTeacherEngine("/m")
    assert engine.worker_log_tail() == ""

    log = tmp_path / "worker.log"
    log.write_text("".join(f"line {i}\n" for i in range(100)))
    engine._worker_log_path = str(log)

    assert engine.worker_log_tail(num_lines=2) == "line 98\nline 99\n"


def test_command_failure_carries_the_worker_log(tmp_path):
    engine = AtomTeacherEngine("/m")
    log = tmp_path / "worker.log"
    log.write_text("CUDA out of memory\n")
    engine._worker_log_path = str(log)

    with pytest.raises(RuntimeError) as excinfo:
        engine._send_cmd_unlocked({"cmd": "extract_hidden"})

    message = str(excinfo.value)
    assert "'extract_hidden' failed: Teacher worker is not running" in message
    assert "CUDA out of memory" in message
