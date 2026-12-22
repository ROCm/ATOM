# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`_generate_atom_config_from_sglang_config` sets `PluginConfig.ple_host_table`.

The helpers behind it are tested apart in test_plugin_ple_host_table_config.py;
this goes through the SGLang entry point that wires them, with SGLang and the
parts of ATOM's `Config` that need a model stubbed. CPU only. The SGLang-shaped
mocks of tests/plugin/test_sglang_plugin.py run in no CI suite.
"""

import sys
import types
from types import SimpleNamespace

import pytest
import torch

import atom.config as atom_config
import atom.plugin.config as plugin_config


class _Recorder:
    """Stands in for ATOM's `Config`, `CompilationConfig` and `ParallelConfig`
    and for SGLang's config classes: keeps the keyword arguments it is built
    with."""

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def _module(name, **attrs):
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    return module


def _server_args(**overrides):
    args = SimpleNamespace(
        model_path="/model",
        trust_remote_code=False,
        tp_size=1,
        dp_size=1,
        ep_size=1,
        context_length=8192,
        max_running_requests=64,
        mem_fraction_static=0.85,
        kv_cache_dtype="bf16",
        modelopt_quant=None,
        modelopt_checkpoint_restore_path=None,
        modelopt_checkpoint_save_path=None,
        modelopt_export_path=None,
        dist_init_addr="127.0.0.1:29500",
        load_format="auto",
        download_dir=None,
        model_loader_extra_config=None,
        remote_instance_weight_loader_seed_instance_ip=None,
        remote_instance_weight_loader_seed_instance_service_port=None,
        remote_instance_weight_loader_send_weights_group_ports=None,
        remote_instance_weight_loader_backend=None,
        rl_quant_profile=None,
        enable_torch_compile=False,
        disable_cuda_graph=False,
        enable_dp_attention=False,
        enable_two_batch_overlap=False,
        nnodes=1,
        port=30000,
    )
    vars(args).update(overrides)
    return args


_NO_LOAD_FORMAT = object()


def _sglang_modules(resolved, weight_cache_mode="off"):
    """The SGLang and ATOM-plugin modules the entry point imports, with
    `get_model().load_format` the `resolved` value (an exception makes
    `get_model()` raise; `_NO_LOAD_FORMAT` makes it return an object without a
    `load_format` field) and `get_model().weight_cache_mode` the given one."""

    def get_model():
        if isinstance(resolved, Exception):
            raise resolved
        if resolved is _NO_LOAD_FORMAT:
            return SimpleNamespace()
        return SimpleNamespace(
            load_format=resolved, weight_cache_mode=weight_cache_mode
        )

    def zero():
        return 0

    def one():
        return 1

    return {
        "sglang": _module("sglang"),
        "sglang.srt": _module("sglang.srt"),
        "sglang.srt.runtime_context": _module(
            "sglang.srt.runtime_context", get_model=get_model
        ),
        "sglang.srt.server_args": _module(
            "sglang.srt.server_args", ZMQ_TCP_PORT_DELTA=0, PortArgs=_Recorder
        ),
        "sglang.srt.configs": _module("sglang.srt.configs"),
        "sglang.srt.configs.load_config": _module(
            "sglang.srt.configs.load_config", LoadConfig=_Recorder
        ),
        "sglang.srt.configs.modelopt_config": _module(
            "sglang.srt.configs.modelopt_config", ModelOptConfig=_Recorder
        ),
        "sglang.srt.configs.model_config": _module(
            "sglang.srt.configs.model_config",
            ModelConfig=SimpleNamespace(
                from_server_args=lambda args: SimpleNamespace(hf_config=None)
            ),
        ),
        "sglang.srt.distributed": _module("sglang.srt.distributed"),
        "sglang.srt.distributed.parallel_state": _module(
            "sglang.srt.distributed.parallel_state",
            get_attn_context_model_parallel_rank=zero,
            get_attn_context_model_parallel_world_size=one,
            get_attn_tensor_model_parallel_rank=zero,
            get_attn_tensor_model_parallel_world_size=one,
            get_tensor_model_parallel_rank=zero,
        ),
        "atom.plugin.sglang": _module("atom.plugin.sglang", __path__=[]),
        "atom.plugin.sglang.deepseek_v41_bridge": _module(
            "atom.plugin.sglang.deepseek_v41_bridge",
            is_deepseek_v41_config=lambda hf_config: False,
            sglang_v41_kv_cache_dtype=lambda dtype: dtype,
        ),
    }


@pytest.fixture
def generate(monkeypatch):
    """`generate(server_args, resolved, weight_cache_mode)`: the `PluginConfig`
    the SGLang entry point builds when `get_model().load_format` is `resolved`."""
    for name in ("Config", "CompilationConfig", "ParallelConfig"):
        monkeypatch.setattr(atom_config, name, _Recorder, raising=False)
    monkeypatch.setattr(
        plugin_config, "_build_atom_speculative_config_from_sglang", lambda *_: None
    )
    monkeypatch.setattr(torch.distributed, "get_rank", lambda *_: 0)

    def run(server_args, resolved, weight_cache_mode="off"):
        monkeypatch.setattr(
            plugin_config, "get_sglang_server_args", lambda: server_args
        )
        for name, module in _sglang_modules(resolved, weight_cache_mode).items():
            monkeypatch.setitem(sys.modules, name, module)
        config = plugin_config._generate_atom_config_from_sglang_config(None)
        return config.plugin_config

    return run


def test_an_auto_load_with_offload_asks_for_the_host_table(generate):
    args = _server_args(ple_offload_embedding=True)
    assert generate(args, "auto").ple_host_table is True


def test_the_resolved_load_format_decides_not_the_raw_one(generate):
    """A remote-URL model path leaves server_args.load_format at `auto` while
    SGLang loads it with a loader that never reaches ATOM's."""
    args = _server_args(load_format="auto", ple_offload_embedding=True)
    assert generate(args, "remote").ple_host_table is False


def test_a_resolved_loader_atom_runs_asks_whatever_the_raw_format(generate):
    args = _server_args(load_format="dummy", ple_offload_embedding=True)
    assert generate(args, "auto").ple_host_table is True


def test_an_unreadable_resolved_load_format_does_not_fall_back_to_the_raw_one(
    generate,
):
    args = _server_args(load_format="auto", ple_offload_embedding=True)
    error = ValueError("config namespace 'model' not published")
    assert generate(args, error).ple_host_table is False


def test_a_model_config_without_a_load_format_leaves_the_table_off(generate):
    """An SGLang whose `get_model()` has no `load_format` leaf: the opted-in
    TP1 startup keeps the table in HBM instead of raising."""
    args = _server_args(load_format="auto", ple_offload_embedding=True)
    assert generate(args, _NO_LOAD_FORMAT).ple_host_table is False


@pytest.mark.parametrize("weight_cache_mode", ["daemon", "client"])
def test_a_weight_cache_that_is_not_off_leaves_the_table_off(
    generate, weight_cache_mode
):
    """The IPC cache loader skips load_weights; `get_model().load_format`
    stays `auto`."""
    args = _server_args(load_format="auto", ple_offload_embedding=True)
    assert generate(args, "auto", weight_cache_mode).ple_host_table is False


@pytest.mark.parametrize("flag", [None, False])
def test_offload_not_asked_for_leaves_the_table_off(generate, flag):
    args = _server_args(ple_offload_embedding=flag)
    assert generate(args, "auto").ple_host_table is False


def test_an_sglang_without_the_offload_flag_leaves_the_table_off(generate):
    args = _server_args()
    assert not hasattr(args, "ple_offload_embedding")
    assert generate(args, "auto").ple_host_table is False


def test_more_than_one_tp_rank_leaves_the_table_off(generate):
    args = _server_args(tp_size=2, ple_offload_embedding=True)
    assert generate(args, "auto").ple_host_table is False
