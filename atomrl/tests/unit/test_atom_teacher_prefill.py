# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from __future__ import annotations

import dataclasses
import importlib
import inspect
import json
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


def _read_worker_weights(path, model_type):
    # Run the worker's actual checkpoint prelude in its own interpreter; the
    # engine and transport are unnecessary to exercise the exported files.
    script, marker, _ = _TEACHER_WORKER_SCRIPT.partition("# ---- Create AsyncLLMEngine")
    assert marker
    stub_config = (
        "from transformers import AutoConfig\n"
        "from types import SimpleNamespace\n"
        "AutoConfig.from_pretrained = lambda *args, **kwargs: "
        f"SimpleNamespace(model_type={model_type!r}, num_hidden_layers=2, hidden_size=2)\n"
    )
    output = path / "weights"
    subprocess.run(
        [
            sys.executable,
            "-c",
            stub_config + script,
            "-",
            "-",
            str(path),
            "1",
            str(output),
            "1",
            "8",
        ],
        check=True,
        stderr=subprocess.PIPE,
        text=True,
    )
    head = torch.load(output / "lm_head_weight.pt", weights_only=True)
    embed = torch.load(output / "embed_weight.pt", weights_only=True)
    norm_file = output / "norm_weight.pt"
    norm = (
        torch.load(norm_file, weights_only=True)["weight"]
        if norm_file.exists()
        else None
    )
    return head, embed, norm


@pytest.mark.parametrize("indexed", [False, True])
def test_native_v4_teacher_weights(tmp_path, indexed):
    from safetensors.torch import save_file

    wanted = {
        "head.weight": torch.full((3, 2), 1.0),
        "embed.weight": torch.full((3, 2), 2.0),
        "norm.weight": torch.full((2,), 3.0),
    }
    decoys = {
        "mtp.0.lm_head.weight": torch.zeros(3, 2),
        "mtp.0.embed_tokens.weight": torch.zeros(3, 2),
        "layers.0.attn_norm.weight": torch.zeros(2),
        "lm_head.weight": torch.zeros(3, 2),
        "model.embed_tokens.weight": torch.zeros(3, 2),
        "model.norm.weight": torch.zeros(2),
    }
    if indexed:
        shards = tmp_path / "shards"
        shards.mkdir()
        save_file(decoys, tmp_path / "part1.safetensors")
        save_file(wanted, shards / "part2.safetensors")
        weight_map = {k: "part1.safetensors" for k in decoys}
        weight_map.update({k: "shards/part2.safetensors" for k in wanted})
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": weight_map})
        )
    else:
        save_file({**decoys, **wanted}, tmp_path / "model.safetensors")
    head, embed, norm = _read_worker_weights(tmp_path, "deepseek_v4")
    for actual, expected in zip((head, embed, norm), wanted.values()):
        torch.testing.assert_close(actual, expected)


def test_teacher_weights_preserve_wrapped_hf_names_and_optional_norm(tmp_path):
    from safetensors.torch import save_file

    head = torch.ones(3, 2)
    embed = torch.full((3, 2), 2.0)
    save_file(
        {
            "language_model.lm_head.weight": head,
            "language_model.model.embed_tokens.weight": embed,
            "norm.weight": torch.zeros(2),
        },
        tmp_path / "model.safetensors",
    )
    actual, embeddings, norm = _read_worker_weights(tmp_path, "qwen3")
    torch.testing.assert_close(actual, head)
    torch.testing.assert_close(embeddings, embed)
    assert norm is None


@pytest.mark.parametrize("decoy_first", [True, False])
@pytest.mark.parametrize("model_type", ["qwen3", "deepseek_v4"])
def test_teacher_weight_selection_is_independent_of_index_order(
    tmp_path, model_type, decoy_first
):
    from safetensors.torch import save_file

    head = torch.full((3, 2), 1.0)
    embed = torch.full((3, 2), 2.0)
    norm = torch.full((2,), 3.0)
    target = {
        "language_model.lm_head.weight": head,
        "model.embed_tokens.weight": embed,
        "model.norm.weight": norm,
    }
    if model_type == "deepseek_v4":
        # Only the head is native; the other two weights need the HF fallback.
        target["head.weight"] = head
        target["language_model.lm_head.weight"] = torch.zeros_like(head)
    decoys = {
        "mtp.0.lm_head.weight": torch.zeros_like(head),
        "mtp.0.embed_tokens.weight": torch.zeros_like(embed),
        "mtp.0.model.norm.weight": torch.zeros_like(norm),
        "auxiliary.lm_head.weight": torch.zeros_like(head),
        "auxiliary.embed_tokens.weight": torch.zeros_like(embed),
        "auxiliary.model.norm.weight": torch.zeros_like(norm),
    }
    save_file(target, tmp_path / "first.safetensors")
    save_file(decoys, tmp_path / "last.safetensors")
    targets = dict.fromkeys(target, "first.safetensors")
    others = dict.fromkeys(decoys, "last.safetensors")
    weight_map = others | targets if decoy_first else targets | others
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    actual_weights = _read_worker_weights(tmp_path, model_type)
    for actual, expected in zip(actual_weights, (head, embed, norm)):
        torch.testing.assert_close(actual, expected)


def test_teacher_refuses_ambiguous_nonstandard_heads(tmp_path):
    from safetensors.torch import save_file

    save_file(
        {
            "first.lm_head.weight": torch.ones(3, 2),
            "second.lm_head.weight": torch.zeros(3, 2),
            "model.embed_tokens.weight": torch.ones(3, 2),
        },
        tmp_path / "model.safetensors",
    )
    with pytest.raises(subprocess.CalledProcessError) as exc:
        _read_worker_weights(tmp_path, "qwen3")
    assert "Ambiguous teacher weight lm_head.weight" in exc.value.stderr


def test_teacher_loads_unique_wrapped_weights_among_mtp_weights(tmp_path):
    from safetensors.torch import save_file

    head = torch.ones(3, 2)
    embed = torch.full((3, 2), 2.0)
    norm = torch.full((2,), 3.0)
    target = {
        "wrapper.lm_head.weight": head,
        "wrapper.embed_tokens.weight": embed,
        "wrapper.model.norm.weight": norm,
    }
    tensors = {
        f"mtp.0.{name}": torch.zeros_like(value) for name, value in target.items()
    }
    tensors["wrapper.lm_head.weight_scale"] = torch.ones(1)
    tensors["wrapper.embed_tokens.weight_scale"] = torch.ones(1)
    save_file({**tensors, **target}, tmp_path / "model.safetensors")
    actual_weights = _read_worker_weights(tmp_path, "qwen3")
    for actual, expected in zip(actual_weights, (head, embed, norm)):
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    ("model_type", "head_key", "embed_key", "norm_key"),
    [
        pytest.param(
            "qwen3_5_text",
            "lm_head.weight",
            "model.language_model.embed_tokens.weight",
            "model.language_model.norm.weight",
            id="qwen35-text",
        ),
        pytest.param(
            "qwen3",
            "language_model.lm_head.weight",
            "language_model.model.embed_tokens.weight",
            "language_model.model.norm.weight",
            id="wrapped-hf",
        ),
        pytest.param(
            "qwen3",
            "model.lm_head.weight",
            "embed_tokens.weight",
            "model.norm.weight",
            id="bare-embedding",
        ),
    ],
)
def test_teacher_prefers_hf_weights_over_auxiliary(
    tmp_path, model_type, head_key, embed_key, norm_key
):
    from safetensors.torch import save_file

    head = torch.ones(3, 2)
    embed = torch.full((3, 2), 2.0)
    norm = torch.full((2,), 3.0)
    save_file(
        {
            head_key: head,
            embed_key: embed,
            norm_key: norm,
            "auxiliary.lm_head.weight": torch.zeros_like(head),
            "auxiliary.embed_tokens.weight": torch.zeros_like(embed),
            "auxiliary.model.norm.weight": torch.zeros_like(norm),
        },
        tmp_path / "model.safetensors",
    )
    actual_weights = _read_worker_weights(tmp_path, model_type)
    for actual, expected in zip(actual_weights, (head, embed, norm)):
        torch.testing.assert_close(actual, expected)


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
    # Without configured layers the store sizes its own host buffer, as it
    # always has for Eagle3, and the worker imports nothing from AtomRL.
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
