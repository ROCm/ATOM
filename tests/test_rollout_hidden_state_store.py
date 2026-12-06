# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`RLHFModelRunner._build_hidden_state_store`: the seam a trainer overrides.

`configure_hidden_states()` used to import its Mooncake store from `torchspec`
inline, so a framework that ships its own store had to install a package under
that name. The store now comes from one method a runner subclass can replace;
the default still resolves to `torchspec`.
"""

import sys
import types

from aiter_stub import atom_without_aiter


def _runner_class():
    with atom_without_aiter() as load:
        return load("atom.rollout.model_runner_ext").RLHFModelRunner


def _unconfigured(runner_cls, **members):
    """A runner that skipped `__init__`, with the model lookups answered."""
    members = {
        "label": "r",
        "_find_model_attr": lambda self, name: None,
        "_register_hidden_state_hooks": lambda self: False,
        **members,
    }
    return object.__new__(type("_Runner", (runner_cls,), members))


def test_configure_hidden_states_uses_overridable_store_factory():
    sentinel = object()
    seen = []

    def build(self, mooncake_config):
        seen.append(mooncake_config)
        return sentinel

    runner = _unconfigured(_runner_class(), _build_hidden_state_store=build)

    layers = runner.configure_hidden_states([15, 1], {"hidden_dim": 8})

    assert seen == [{"hidden_dim": 8}]
    assert runner._mooncake_store is sentinel
    assert runner._extract_mode is True
    assert layers == [1, 15]


def test_default_store_factory_imports_torchspec(monkeypatch):
    class MooncakeConfig:
        def __init__(self, **fields):
            self.fields = fields

    class EagleMooncakeStore:
        def __init__(self, config):
            self.config = config

    for name, members in (
        ("torchspec", {}),
        ("torchspec.config", {}),
        ("torchspec.config.mooncake_config", {"MooncakeConfig": MooncakeConfig}),
        ("torchspec.transfer", {}),
        ("torchspec.transfer.mooncake", {}),
        (
            "torchspec.transfer.mooncake.eagle_store",
            {"EagleMooncakeStore": EagleMooncakeStore},
        ),
    ):
        module = types.ModuleType(name)
        vars(module).update(members)
        monkeypatch.setitem(sys.modules, name, module)

    runner = _unconfigured(_runner_class())

    store = runner._build_hidden_state_store({"hidden_dim": 8, "protocol": "tcp"})

    assert isinstance(store, EagleMooncakeStore)
    assert isinstance(store.config, MooncakeConfig)
    assert store.config.fields == {"hidden_dim": 8, "protocol": "tcp"}
