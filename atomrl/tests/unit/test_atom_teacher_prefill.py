# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from __future__ import annotations

import inspect
import json
import logging
import os
import socket
import sys
from dataclasses import make_dataclass
from enum import Enum
from io import StringIO
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from atomrl.core.config import MooncakeTransferConfig
from atomrl.engine.inference import atom_teacher_engine
from atomrl.engine.inference.atom_teacher_engine import (
    _TEACHER_WORKER_SCRIPT,
    AtomTeacherEngine,
    _detect_local_ip,
    _prepare_atom_teacher_settings,
    _reject_unknown_engine_settings,
    _require_single_step_prefill,
    _validate_aux_layer_ids,
)
from atomrl.transfer.eagle_mooncake_store import calculate_eagle3_buffer_size

_SINGLE_STEP = {
    "max_num_batched_tokens": 8192,
    "enable_chunked_prefill": False,
    "enable_prefix_caching": False,
}
_PRO_TAPS = [75, 79, 83, 87, 91]
_PRO_ATOM = {
    **_SINGLE_STEP,
    "model_variant": "kimi_k3_1_pro",
    "max_model_len": 8192,
    "max_num_seqs": 4,
    "decode_context_parallel_size": 8,
    "kv_cache_block_size": 128,
    "kv_cache_dtype": "bf16",
    "index_cache_dtype": "fp8",
    "enforce_eager": False,
    "compilation_config": {"level": 0, "cudagraph_mode": "FULL"},
}


# ---- settings that would silently truncate captured hidden states ----


def test_single_step_prefill_settings_are_accepted():
    _require_single_step_prefill(_SINGLE_STEP, max_seq_len=8192)


def test_token_budget_below_the_sequence_length_is_rejected():
    settings = {**_SINGLE_STEP, "max_num_batched_tokens": 8191}

    with pytest.raises(ValueError, match="max_num_batched_tokens=8191"):
        _require_single_step_prefill(settings, max_seq_len=8192)


@pytest.mark.parametrize("name", ["enable_chunked_prefill", "enable_prefix_caching"])
def test_chunked_prefill_and_prefix_caching_are_rejected(name):
    with pytest.raises(ValueError, match=f"{name} must be false"):
        _require_single_step_prefill({**_SINGLE_STEP, name: True}, max_seq_len=8192)


@pytest.mark.parametrize("name", ["enable_chunked_prefill", "enable_prefix_caching"])
def test_leaving_an_atom_default_unset_is_rejected(name):
    # ATOM turns both on unless told otherwise, so silence is not consent.
    settings = {k: v for k, v in _SINGLE_STEP.items() if k != name}

    with pytest.raises(ValueError, match=f"{name} must be false"):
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
    # The runner is the caller's choice; the existing Eagle3 path keeps ATOM's.
    assert "AtomRLModelRunner" not in _TEACHER_WORKER_SCRIPT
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
        script.index(
            "\nif aux_layer_ids_arg:\n    from atomrl.transfer"
        ) : script.index("\n# ---- Signal ready ----")
    ]
    assert (
        'mooncake_config["host_buffer_size"] = calculate_eagle3_buffer_size('
        in configured_only
    )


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
        engine_kwargs.setdefault("tensor_parallel_size", 1)
        engine = AtomTeacherEngine(
            "/models/teacher",
            mooncake_config=mooncake,
            **engine_kwargs,
        )
        with pytest.raises(_Spawned) as spawned:
            engine.start()
        return spawned.value.args[0]

    return start


@pytest.mark.parametrize(
    ("allocator", "utilization"),
    [
        (None, 0.86),
        ("expandable_segments:False", 0.86),
        ("expandable_segments:True", 0.89),
    ],
)
def test_pro_worker_uses_its_own_allocator_and_leaves_aiter_defaults(
    worker_env, monkeypatch, allocator, utilization
):
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:32")
    monkeypatch.setenv("PYTORCH_HIP_ALLOC_CONF", "garbage_collection_threshold:0.8")
    monkeypatch.delenv("AITER_CONFIG_GEMM_BF16", raising=False)
    options = {**_PRO_ATOM, "pytorch_alloc_conf": allocator}
    settings, alloc_conf, variant = _prepare_atom_teacher_settings(
        options, 8, _PRO_TAPS
    )
    assert variant == "kimi_k3_1_pro"
    assert alloc_conf == allocator
    assert settings["gpu_memory_utilization"] == utilization
    assert settings["runner_qualname"].endswith(".KimiK31ProTeacherRunner")
    assert not settings.keys() & {"pytorch_alloc_conf", "model_variant"}
    assert options["model_variant"] == "kimi_k3_1_pro"

    env = worker_env(
        None, atom_config=options, tensor_parallel_size=8, aux_layer_ids=_PRO_TAPS
    )
    assert env.get("PYTORCH_CUDA_ALLOC_CONF") == allocator
    assert "PYTORCH_ALLOC_CONF" not in env
    assert "PYTORCH_HIP_ALLOC_CONF" not in env
    assert "AITER_CONFIG_GEMM_BF16" not in env
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "max_split_size_mb:32"
    assert os.environ["PYTORCH_ALLOC_CONF"] == "expandable_segments:True"


def test_pro_preserves_explicit_aiter_and_budget_overrides(worker_env, monkeypatch):
    monkeypatch.setenv("AITER_CONFIG_GEMM_BF16", "/configs/custom.csv")
    options = {
        **_PRO_ATOM,
        "pytorch_alloc_conf": "expandable_segments:True",
        "gpu_memory_utilization": 0.91,
    }
    settings, _, _ = _prepare_atom_teacher_settings(options, 8, _PRO_TAPS)
    assert settings["gpu_memory_utilization"] == 0.91
    env = worker_env(
        None, atom_config=options, tensor_parallel_size=8, aux_layer_ids=_PRO_TAPS
    )
    assert env["AITER_CONFIG_GEMM_BF16"] == "/configs/custom.csv"


def test_legacy_teacher_keeps_its_k2_aiter_default(worker_env, monkeypatch):
    monkeypatch.delenv("AITER_CONFIG_GEMM_BF16", raising=False)
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:32")
    settings, alloc_conf, variant = _prepare_atom_teacher_settings(_SINGLE_STEP, 1, [])
    assert settings == _SINGLE_STEP
    assert alloc_conf is variant is None
    env = worker_env(None)
    assert env["AITER_CONFIG_GEMM_BF16"].endswith("/kimik2_bf16_tuned_gemm.csv")
    assert "PYTORCH_CUDA_ALLOC_CONF" not in env


@pytest.mark.parametrize(
    ("overrides", "tp", "taps", "field"),
    [
        ({}, 4, _PRO_TAPS, "tensor_parallel_size"),
        ({}, 8, [75, 79, 83, 91], "aux_hidden_state_layer_ids"),
        ({}, 8, _PRO_TAPS[::-1], "aux_hidden_state_layer_ids"),
        ({"kv_cache_dtype": "fp8"}, 8, _PRO_TAPS, "kv_cache_dtype"),
        ({"index_cache_dtype": "bf16"}, 8, _PRO_TAPS, "index_cache_dtype"),
        ({"enable_chunked_prefill": True}, 8, _PRO_TAPS, "enable_chunked_prefill"),
        ({"enable_prefix_caching": True}, 8, _PRO_TAPS, "enable_prefix_caching"),
        (
            {"compilation_config": {"level": 0, "cudagraph_mode": "TR_HYBRID"}},
            8,
            _PRO_TAPS,
            "compilation_config",
        ),
        (
            {"pytorch_alloc_conf": "backend:cudaMallocAsync"},
            8,
            _PRO_TAPS,
            "pytorch_alloc_conf",
        ),
        ({"model_variant": "kimi_k3_1_typo"}, 8, _PRO_TAPS, "model_variant"),
    ],
)
def test_pro_refuses_settings_that_break_its_contract(overrides, tp, taps, field):
    with pytest.raises(ValueError, match=field):
        _prepare_atom_teacher_settings({**_PRO_ATOM, **overrides}, tp, taps)


@pytest.mark.parametrize(
    ("drift", "rpc_failure", "error"),
    [
        ({}, None, None),
        ({"decode_context_parallel_size": 1}, None, "decode_context_parallel_size"),
        ({"kv_cache_block_size": 64}, None, "kv_cache_block_size"),
        ({"gpu_memory_utilization": 0.86}, None, "gpu_memory_utilization"),
        ({"graph_mode": "FULL"}, None, "compilation_config"),
        ({}, "missing-rank", "per TP rank"),
        ({}, "missing-tap", "did not initialize"),
    ],
)
def test_pro_worker_checks_normalized_engine_and_all_hooks_before_ready(
    tmp_path, monkeypatch, caplog, drift, rpc_failure, error
):
    class CUDAGraphMode(Enum):
        FULL = 2

    settings, _, _ = _prepare_atom_teacher_settings(
        {**_PRO_ATOM, "pytorch_alloc_conf": "expandable_segments:True"}, 8, _PRO_TAPS
    )
    trace = []

    class Engine:
        def __init__(self, path, **kwargs):
            trace.append("start")
            assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
            assert kwargs["compilation_config"]["cudagraph_mode"] is CUDAGraphMode.FULL
            assert kwargs["gpu_memory_utilization"] == 0.89
            assert not kwargs.keys() & {"model_variant", "pytorch_alloc_conf"}
            self.config = SimpleNamespace(**(kwargs | drift))
            self.config.compilation_config = SimpleNamespace(
                level=0,
                cudagraph_mode=drift.get("graph_mode", CUDAGraphMode.FULL),
                use_cudagraph=True,
            )

        def collective_rpc(self, method, *, args):
            trace.append("hooks")
            assert method == "configure_hidden_states"
            assert args[0] == _PRO_TAPS
            assert args[1]["hidden_dim"] == 2
            return [
                SimpleNamespace(
                    tp_rank=i,
                    ok=True,
                    error=None,
                    value=(
                        _PRO_TAPS[:-1]
                        if rpc_failure == "missing-tap" and i == 7
                        else _PRO_TAPS
                    ),
                )
                for i in range(7 if rpc_failure == "missing-rank" else 8)
            ]

        def shutdown(self):
            trace.append("shutdown")

    def stub(name, **attrs):
        module = ModuleType(name)
        vars(module).update(attrs)
        monkeypatch.setitem(sys.modules, name, module)

    stub(
        "atom.config",
        Config=make_dataclass(
            "Config", list(settings) + ["tensor_parallel_size", "trust_remote_code"]
        ),
        CUDAGraphMode=CUDAGraphMode,
    )
    stub("atom.rollout.async_engine", AsyncLLMEngine=Engine)
    stub(
        "transformers",
        AutoConfig=SimpleNamespace(
            from_pretrained=lambda *args, **kwargs: SimpleNamespace(
                num_hidden_layers=92, hidden_size=2
            )
        ),
    )
    stub(
        "safetensors.torch",
        load_file=lambda *args, **kwargs: {
            "lm_head.weight": torch.ones(3, 2),
            "model.embed_tokens.weight": torch.zeros(3, 2),
            "model.norm.weight": torch.ones(2),
        },
    )
    (tmp_path / "weights.safetensors").touch()
    cmd = StringIO('{"cmd": "shutdown"}\n')
    writes = []

    class Response(StringIO):
        def write(self, text):
            writes.append(json.loads(text))
            return super().write(text)

    response = Response()
    argv = [
        "-c",
        "command",
        "response",
        str(tmp_path),
        "8",
        str(tmp_path),
        "4",
        "8192",
        json.dumps(settings),
        json.dumps(_PRO_TAPS),
        "1",
        "1",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    atom_logger = logging.getLogger("atom")
    monkeypatch.setattr(atom_logger, "level", atom_logger.level)
    caplog.set_level(logging.INFO, logger="atom_teacher")
    script = compile(_TEACHER_WORKER_SCRIPT, "atom_teacher_worker", "exec")
    scope = {"open": lambda path, mode: {"command": cmd, "response": response}[path]}

    def run_worker():
        # This is the checked-in worker script, with stubbed dependencies.
        exec(script, scope)  # noqa: S102

    with patch.dict(
        os.environ, {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    ):
        if error:
            with pytest.raises(RuntimeError, match=error):
                run_worker()
        else:
            run_worker()

    assert "selected gpu_memory_utilization=0.89" in caplog.text
    assert trace[0] == "start" and trace[-1] == "shutdown"
    assert ("hooks" in trace) == (not drift)
    if error:
        assert writes == []
    else:
        assert "Pro teacher effective engine settings" in caplog.text
        assert writes[0]["status"] == "ready"
        assert writes[0]["aux_layer_indices"] == _PRO_TAPS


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
    # Batch-sized for Eagle3's three layers: the engine's defaults are a batch
    # of 32 rows of 4096 tokens, and an unreadable model path means width 4096.
    assert env["MOONCAKE_HOST_BUFFER_SIZE"] == str(
        calculate_eagle3_buffer_size(
            max_seq_len=4096, batch_size=32, hidden_dim=4096, safety_margin=2.0
        )
    )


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


@pytest.mark.parametrize(
    ("from_config", "expected"), [(False, "10.0.0.5"), (True, "192.168.7.20")]
)
def test_both_mooncake_clients_of_an_engine_advertise_the_same_address(
    routes, from_config, expected
):
    """The worker's client and the trainer-side one are set up in ``start()``."""
    routes.routes["192.168.7.1"] = "192.168.7.20"
    engine = AtomTeacherEngine(
        "/models/teacher",
        mooncake_config=MooncakeTransferConfig(master_server_address=_REMOTE_MASTER),
        worker_mooncake_from_config=from_config,
    )

    assert engine._advertised_local_ip() == expected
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
        aux_layer_ids=[1, 3, 5, 7, 9],
    )

    assert env["MOONCAKE_GLOBAL_SEGMENT_SIZE"] == str(64 * 1024**3)
    assert env["MOONCAKE_LOCAL_BUFFER_SIZE"] == str(8 * 1024**3)
    assert env["MOONCAKE_ENABLE_HARD_PIN"] == "1"
    # One sequence at a time, for the five layers this teacher captures.
    assert env["MOONCAKE_HOST_BUFFER_SIZE"] == str(
        calculate_eagle3_buffer_size(
            max_seq_len=4096,
            batch_size=1,
            hidden_dim=4096,
            num_aux_layers=5,
            safety_margin=2.0,
        )
    )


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
        "aux_layer_ids": [1, 3, 5, 7, 9],
        "kv_cache_dtype": None,
        "index_cache_dtype": None,
    }
    (command,) = worker.commands
    assert command["cmd"] == "extract_hidden"
    (payload,) = worker.payloads
    assert torch.equal(payload["input_ids"], input_ids)
    assert payload["lengths"].tolist() == [4, 2]
    # The request file is scratch space in shared memory; it must not pile up.
    assert list(tmp_path.iterdir()) == []


def test_manifest_reports_the_cache_dtypes_the_teacher_runs_with(engine):
    engine._atom_config = {"kv_cache_dtype": "fp8", "index_cache_dtype": "fp8"}
    engine._send_cmd_unlocked = _RecordingWorker(
        {"status": "ok", "B": 1, "T": 2, "D": 16, "mooncake_keys": ["k_0"]}
    )

    manifest = engine.extract_hidden_state_manifest(
        torch.tensor([[1, 2]]), torch.tensor([[1, 1]])
    )

    assert manifest["kv_cache_dtype"] == "fp8"
    assert manifest["index_cache_dtype"] == "fp8"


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
