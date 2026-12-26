# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import sys
from types import ModuleType, SimpleNamespace


def test_generic_target_registry_installs_matching_hook_once(monkeypatch):
    from atom.plugin.vllm import target_interface

    hooks = []
    monkeypatch.setattr(target_interface, "_TARGET_INTERFACE_HOOKS", hooks)
    calls = []
    provider = ModuleType("tests.fake_target_interface")
    provider.install = lambda wrapper, config: calls.append((wrapper, config))
    provider.matches = lambda spec: (
        tuple(spec.draft_model_config.hf_config.architectures) == ("TestDraft",)
    )
    monkeypatch.setitem(sys.modules, provider.__name__, provider)
    target_interface.register_target_interface(
        method="test-method",
        matcher=f"{provider.__name__}:matches",
        installer=f"{provider.__name__}:install",
    )
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            method="test-method",
            draft_model_config=SimpleNamespace(
                architectures=["ConflictingDraft"],
                hf_config=SimpleNamespace(architectures=["TestDraft"]),
            ),
        )
    )
    wrapper = object()

    assert target_interface.install_target_interface(
        wrapper,
        config,
        selected_model_arch="Target",
        main_model_arch="Target",
    )
    assert calls == [(wrapper, config)]


def test_generic_target_registry_does_not_import_unmatched_installer(monkeypatch):
    from atom.plugin.vllm import target_interface

    hooks = []
    monkeypatch.setattr(target_interface, "_TARGET_INTERFACE_HOOKS", hooks)
    provider = ModuleType("tests.fake_unmatched_target_interface")
    provider.matches = lambda _spec: False
    monkeypatch.setitem(sys.modules, provider.__name__, provider)
    target_interface.register_target_interface(
        method="dflash",
        matcher=f"{provider.__name__}:matches",
        installer="must.not.import:install",
    )
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            method="mtp",
            draft_model_config=SimpleNamespace(architectures=["SomeMTP"]),
        )
    )

    assert not target_interface.install_target_interface(
        object(),
        config,
        selected_model_arch="Target",
        main_model_arch="Target",
    )


def test_dflash2_target_and_admission_share_registered_matcher(monkeypatch):
    from atom.plugin.vllm import (
        dflash2_input_processor,
        dflash2_target,
        target_interface,
    )

    monkeypatch.setattr(target_interface, "_TARGET_INTERFACE_HOOKS", [])
    dflash2_target.register_dflash2_target_interface()
    hook = target_interface._TARGET_INTERFACE_HOOKS[0]

    assert hook.matcher.endswith(":is_dflash2_speculative_config")
    assert (
        dflash2_input_processor.is_dflash2_speculative_config
        is dflash2_target.is_dflash2_speculative_config
    )
