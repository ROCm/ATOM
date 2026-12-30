# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU pin: SGLang 1.0.0 attention DP is read from ``attn_dp_size``."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import atom.plugin.config as plugin_config


def test_sglang_enable_dp_attention_reads_attn_dp_size():
    """1.0.0 dropped ``enable_dp_attention``; width lives on ``attn_dp_size``."""
    assert (
        plugin_config._sglang_enable_dp_attention(SimpleNamespace(attn_dp_size=2))
        is True
    )
    assert (
        plugin_config._sglang_enable_dp_attention(SimpleNamespace(attn_dp_size=1))
        is False
    )
    # Legacy field still wins when present.
    legacy = SimpleNamespace(enable_dp_attention=True, attn_dp_size=1)
    assert plugin_config._sglang_enable_dp_attention(legacy) is True
    # Scale joiner: attn_dp_enabled with attn_dp_size still 1.
    assert (
        plugin_config._sglang_enable_dp_attention(
            SimpleNamespace(attn_dp_enabled=True, attn_dp_size=1)
        )
        is True
    )


def test_sglang_attn_dp_width_prefers_attn_dp_size():
    """Parallel layout must use attn_dp_size, not the scheduling dp_size."""
    assert (
        plugin_config._sglang_attn_dp_width(SimpleNamespace(attn_dp_size=8, dp_size=1))
        == 8
    )
    assert plugin_config._sglang_attn_dp_width(SimpleNamespace(dp_size=4)) == 4


def test_sglang_disable_cuda_graph_reads_decode_backend():
    """1.0.0 eager launches use --disable-decode-cuda-graph, not the legacy flag."""
    assert (
        plugin_config._sglang_disable_cuda_graph(
            SimpleNamespace(
                disable_cuda_graph=False,
                disable_decode_cuda_graph=True,
            )
        )
        is True
    )
    assert (
        plugin_config._sglang_disable_cuda_graph(
            SimpleNamespace(
                disable_cuda_graph=False,
                disable_decode_cuda_graph=False,
                cuda_graph_config={"decode": {"backend": "disabled"}},
            )
        )
        is True
    )
    assert (
        plugin_config._sglang_disable_cuda_graph(
            SimpleNamespace(disable_cuda_graph=True, disable_decode_cuda_graph=False)
        )
        is True
    )
    assert (
        plugin_config._sglang_disable_cuda_graph(
            SimpleNamespace(disable_cuda_graph=False, disable_decode_cuda_graph=False)
        )
        is False
    )


def test_generate_atom_config_passes_attn_dp_width_not_dp_size(monkeypatch):
    """``_generate_atom_config_from_sglang_config`` must feed attn_dp_size.

    With attn_dp_size=2 and scheduling dp_size=1, a regression that reads
    ``server_args.dp_size`` at the normalize call would pass dp_size=1.
    """
    import atom.config as atom_config_module

    class _Obj:
        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)

    class _FakeConfig:
        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)

    class _FakeParallelConfig:
        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)

    class _FakeCompilationConfig:
        def __init__(self, level, use_cudagraph, cudagraph_mode):
            self.level = level
            self.use_cudagraph = use_cudagraph
            self.cudagraph_mode = cudagraph_mode

    monkeypatch.setattr(atom_config_module, "Config", _FakeConfig, raising=False)
    monkeypatch.setattr(
        atom_config_module, "ParallelConfig", _FakeParallelConfig, raising=False
    )
    monkeypatch.setattr(
        atom_config_module, "CompilationConfig", _FakeCompilationConfig, raising=False
    )

    server_args = _Obj(
        model_path="/fake/model",
        tp_size=2,
        dp_size=1,
        attn_dp_size=2,
        ep_size=1,
        nnodes=1,
        port=30000,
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
        disable_decode_cuda_graph=False,
        trust_remote_code=False,
        enable_two_batch_overlap=False,
        json_model_override_args=None,
        max_prefill_tokens=0,
        chunked_prefill_size=0,
    )

    view = SimpleNamespace(attn_dp_size=2, attn_dp_enabled=True)
    runtime_context = MagicMock()
    runtime_context.get_server_args = MagicMock(return_value=server_args)
    runtime_context.resolving_view = MagicMock(return_value=view)
    runtime_context.attn_dp_enabled_of = MagicMock(return_value=True)

    server_args_mod = MagicMock()
    server_args_mod.get_global_server_args.return_value = server_args
    server_args_mod.ZMQ_TCP_PORT_DELTA = 100
    port_args_cls = MagicMock()
    port_args_cls.init_new.return_value = _Obj()
    server_args_mod.PortArgs = port_args_cls

    distributed = MagicMock()
    distributed.get_tensor_model_parallel_rank.return_value = 0
    parallel_state = MagicMock()
    parallel_state.get_tensor_model_parallel_rank.return_value = 0
    parallel_state.get_attn_context_model_parallel_world_size.return_value = 1
    parallel_state.get_attn_context_model_parallel_rank.return_value = 0
    parallel_state.get_attn_tensor_model_parallel_world_size.return_value = 1
    parallel_state.get_attn_tensor_model_parallel_rank.return_value = 0

    model_config_mod = MagicMock()
    model_config_mod.ModelConfig.from_server_args.return_value = _Obj(hf_config=_Obj())
    modelopt_mod = MagicMock()
    modelopt_mod.ModelOptConfig.return_value = _Obj()
    load_config_mod = MagicMock()
    load_config_mod.LoadConfig.return_value = _Obj()

    # Avoid the V4.1 bridge import pulling real SGLang.
    v41 = MagicMock()
    v41.is_deepseek_v41_config.return_value = False

    seen = {}
    real_normalize = plugin_config._normalize_sglang_parallel_config

    def _capture_normalize(**kwargs):
        seen.clear()
        seen.update(kwargs)
        return real_normalize(**kwargs)

    monkeypatch.setattr(
        plugin_config, "_normalize_sglang_parallel_config", _capture_normalize
    )
    monkeypatch.setattr(plugin_config, "get_sglang_server_args", lambda: server_args)

    sgl_mods = {
        "sglang": MagicMock(),
        "sglang.srt": MagicMock(),
        "sglang.srt.server_args": server_args_mod,
        "sglang.srt.runtime_context": runtime_context,
        "sglang.srt.distributed": distributed,
        "sglang.srt.distributed.parallel_state": parallel_state,
        "sglang.srt.configs": MagicMock(),
        "sglang.srt.configs.model_config": model_config_mod,
        "sglang.srt.configs.modelopt_config": modelopt_mod,
        "sglang.srt.configs.load_config": load_config_mod,
        "atom.plugin.sglang.deepseek_v41_bridge": v41,
    }

    with (
        patch.dict(sys.modules, sgl_mods),
        patch("torch.distributed.get_rank", return_value=0),
    ):
        plugin_config._generate_atom_config_from_sglang_config(
            config=_Obj(architectures=["DeepseekV3ForCausalLM"])
        )

    assert (
        seen.get("dp_size") == 2
    ), f"expected attn_dp_size=2 at normalize, got {seen.get('dp_size')!r}"
    assert seen.get("enable_dp_attention") is True
    runtime_context.resolving_view.assert_called()
    runtime_context.attn_dp_enabled_of.assert_called()
