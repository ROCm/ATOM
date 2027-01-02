# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Routed-expert replay under vLLM and SGLang: the host's flag, and the hand-over
of ATOM's expert ids to the host's collector. The hosts themselves are stood in."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from atom.model_ops.fused_moe import routed_experts_capturer as capturer_module
from atom.plugin import routed_experts as host


class _Method:
    """Routes token ``t`` to experts ``10 * t + column``, one shared column last."""

    use_flydsl_herd = True

    def select_experts(self, layer, x, router_logits):
        num_tokens = x.shape[0]
        ids = 10 * torch.arange(num_tokens)[:, None] + torch.arange(layer.top_k + 1)
        return ids.float(), ids.int()


def _moe(layer_id, top_k=2, fused_route=None):
    moe = torch.nn.Module()
    moe.prefix = f"model.layers.{layer_id}.mlp.experts"
    moe.top_k = top_k
    moe.fused_route = fused_route
    moe.quant_method = _Method()
    return moe


@pytest.fixture
def model(monkeypatch):
    """Dense layer 0, MoE layers 1 and 2."""
    layers = [_moe(1), _moe(2)]
    monkeypatch.setattr(host, "fused_moe_modules", lambda root: list(root.moes))
    root = torch.nn.Module()
    root.moes = torch.nn.ModuleList(layers)
    return root


def _route(moe, num_tokens=3):
    return moe.quant_method.select_experts(moe, torch.zeros(num_tokens, 4), None)[1]


@pytest.mark.parametrize(
    "framework, config, enabled",
    [
        ("vllm", {"aux": True, "model": None}, True),
        ("vllm", {"aux": False, "model": None}, False),
        ("vllm", {"aux": None, "model": True}, True),
        ("vllm", {"aux": None, "model": None}, False),
        ("sglang", True, True),
        ("sglang", False, False),
    ],
)
def test_the_hosts_flag_is_read_where_the_host_keeps_it(framework, config, enabled):
    def holder(value):
        return SimpleNamespace(
            **({} if value is None else {"enable_return_routed_experts": value})
        )

    if framework == "vllm":
        given = SimpleNamespace(model_config=holder(config["model"]))
        if config["aux"] is not None:
            given.aux_output_config = holder(config["aux"])
    else:
        given = holder(config)
    assert host.host_flag_enabled(framework, given) is enabled


def test_vllm_binds_each_moe_layer_through_its_source(model):
    """As vLLM's `bind_routed_experts_capturer` does: any module of the model
    with a `layer_id` and a `capture_fn`."""
    wrapper = torch.nn.Module()
    wrapper.model = model
    wrapper.sources = host.vllm_capture_sources(model, top_k=2)
    # The layers are the model's; the sources add no parameter path to them.
    assert not [n for n, _ in wrapper.named_modules() if "_moe" in n]
    taken = {}
    for module in wrapper.modules():
        if hasattr(module, "layer_id") and hasattr(module, "capture_fn"):
            assert module.capture_fn is None
            module.capture_fn = lambda ids, i=module.layer_id: taken.update({i: ids})
    for moe in model.moes:
        returned = _route(moe)
        assert returned.shape == (3, 3)
        assert moe.quant_method.use_flydsl_herd is False
    assert sorted(taken) == [1, 2]
    # The shared column is no route.
    assert taken[1].tolist() == [[0, 1], [10, 11], [20, 21]]


def test_unbound_layer_hands_over_nothing(model):
    source, _ = host.vllm_capture_sources(model, top_k=2)
    taken = []
    source.capture_fn = taken.append
    source.capture_fn = None
    _route(model.moes[0])
    assert taken == []


def test_models_the_hosts_buffer_cannot_hold_are_refused(model):
    with pytest.raises(ValueError, match="holds 4"):
        host.vllm_capture_sources(model, top_k=4)
    model.moes[1].prefix = model.moes[0].prefix
    with pytest.raises(ValueError, match="share a decoder layer"):
        host.vllm_capture_sources(model, top_k=2)
    model.moes = torch.nn.ModuleList()
    with pytest.raises(ValueError, match="at least one FusedMoE"):
        host.vllm_capture_sources(model, top_k=2)


def test_a_layer_routing_in_its_own_launch_is_refused():
    with pytest.raises(ValueError, match="routes in its own launch"):
        capturer_module.bind_host_capture(_moe(0, fused_route=print), print)


@pytest.fixture
def sglang(monkeypatch):
    """SGLang's ModelRunner and capturer, as far as the hook reads them."""

    class BaseTopkCapturer:
        topk_size = 2

        def __init__(self):
            self.buffer = torch.full((8, 3, 2), -1)

        def capture(self, layer_id, topk_indices):
            self.buffer[: topk_indices.shape[0], layer_id] = topk_indices.long()

        def _get_local_slice(self, forward_batch, can_run_graph, cuda_graph_batch):
            return self.buffer[: forward_batch.num_tokens]

    class RoutedExpertsCapturer(BaseTopkCapturer):
        def _get_local_slice(self, forward_batch, can_run_graph, cuda_graph_batch):
            return self.buffer[4 : 4 + forward_batch.num_tokens]

    state = SimpleNamespace(capturer=None, enabled=True)

    class ModelRunner:
        def __init__(self, model, is_draft_worker=False):
            self.model, self.is_draft_worker = model, is_draft_worker

        def init_routed_experts_capturer(self):
            if not self.is_draft_worker and state.enabled:
                state.capturer = RoutedExpertsCapturer()

    names = {
        "sglang.srt.state_capturer.base": {"BaseTopkCapturer": BaseTopkCapturer},
        "sglang.srt.state_capturer.routed_experts": {
            "get_global_experts_capturer": lambda: state.capturer
        },
        "sglang.srt.model_executor.model_runner": {"ModelRunner": ModelRunner},
    }
    for name in (
        "sglang",
        "sglang.srt",
        "sglang.srt.state_capturer",
        "sglang.srt.model_executor",
        *names,
    ):
        module = ModuleType(name)
        module.__path__ = []
        vars(module).update(names.get(name, {}))
        monkeypatch.setitem(sys.modules, name, module)
    state.ModelRunner = ModelRunner
    return state


def test_sglang_layers_write_the_target_capturer(model, sglang):
    host.install_sglang_routed_experts()
    installed = sglang.ModelRunner.init_routed_experts_capturer
    host.install_sglang_routed_experts()
    assert sglang.ModelRunner.init_routed_experts_capturer is installed

    sglang.ModelRunner(model).init_routed_experts_capturer()
    for moe in model.moes:
        _route(moe)
    # This rank's rows start at 0 whatever its DP rank.
    rows = sglang.capturer._get_local_slice(SimpleNamespace(num_tokens=3), False, None)
    assert rows[:, 1].tolist() == rows[:, 2].tolist() == [[0, 1], [10, 11], [20, 21]]
    assert (rows[:, 0] == -1).all()

    # A draft loaded later in the same process must not write over them.
    draft = torch.nn.Module()
    draft.moes = torch.nn.ModuleList([_moe(1)])
    sglang.ModelRunner(draft, is_draft_worker=True).init_routed_experts_capturer()
    assert not hasattr(draft.moes[0], capturer_module.ROUTES_BINDING_ATTR)


def test_sglang_with_the_flag_off_binds_nothing(model, sglang):
    sglang.enabled = False
    host.install_sglang_routed_experts()
    sglang.ModelRunner(model).init_routed_experts_capturer()
    assert not hasattr(model.moes[0], capturer_module.ROUTES_BINDING_ATTR)


def test_an_sglang_without_the_hook_point_is_refused(sglang):
    del sglang.ModelRunner.init_routed_experts_capturer
    with pytest.raises(RuntimeError, match="init_routed_experts_capturer"):
        host.install_sglang_routed_experts()


@pytest.mark.parametrize("enabled, algorithm", [(True, "NGRAM"), (False, None)])
def test_sglangs_settings_reach_atoms_config(monkeypatch, enabled, algorithm):
    """The translation itself, with SGLang and ATOM's `Config` stood in: the flag,
    and the speculative algorithm it is refused with. ATOM has no speculative
    config of its own for NGRAM."""
    from atom import config as config_module
    from atom.plugin import config as plugin_config

    for name in (
        "sglang",
        "sglang.srt",
        "sglang.srt.configs",
        "sglang.srt.configs.load_config",
        "sglang.srt.configs.model_config",
        "sglang.srt.configs.modelopt_config",
        "sglang.srt.distributed",
        "sglang.srt.distributed.parallel_state",
        "sglang.srt.server_args",
        "atom.plugin.sglang.deepseek_v41_bridge",
    ):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    bridge = sys.modules["atom.plugin.sglang.deepseek_v41_bridge"]
    bridge.is_deepseek_v41_config.return_value = False
    server_args = MagicMock(
        enable_return_routed_experts=enabled,
        speculative_algorithm=algorithm,
        model_loader_extra_config=None,
        json_model_override_args=None,
        max_prefill_tokens=0,
        chunked_prefill_size=0,
        ep_size=1,
    )
    monkeypatch.setattr(plugin_config, "get_sglang_server_args", lambda: server_args)
    monkeypatch.setattr(
        plugin_config, "_normalize_sglang_parallel_config", lambda **_: (1, 1, 1, 0, 0)
    )
    for name in (
        "_get_sglang_prefill_cp_config",
        "_get_sglang_tbo_flags",
    ):
        monkeypatch.setattr(plugin_config, name, lambda *_: (False, False))
    monkeypatch.setattr(plugin_config, "_build_sglang_parallel_config", MagicMock())
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    atom_config = MagicMock()
    monkeypatch.setattr(config_module, "Config", atom_config)

    plugin_config._generate_atom_config_from_sglang_config(None)

    given = atom_config.call_args.kwargs
    assert given["enable_return_routed_experts"] is enabled
    assert given["speculative_config"] is None
    assert given["plugin_config"].sglang_speculative_algorithm == algorithm


@pytest.mark.parametrize("server", ["openai", "atomesh"])
def test_each_server_refuses_the_flag_at_its_command_line(monkeypatch, capsys, server):
    argv = ["--model", "unused", "--enable-return-routed-experts"]
    with pytest.raises(SystemExit) as stopped:
        if server == "openai":
            from atom.entrypoints.openai import api_server

            monkeypatch.setattr(sys, "argv", ["api_server", *argv])
            api_server.main()
        else:
            from atom.entrypoints.atomesh import server as atomesh_server

            atomesh_server.parse_standalone_args(argv)
    assert stopped.value.code == 2
    assert "routed" in capsys.readouterr().err
