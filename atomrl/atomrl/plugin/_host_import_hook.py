# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Patch the Megatron hosts' train actors as their modules are imported.

Ray binds an actor's methods when it loads the actor class, before
``__init__`` runs, so the weight-sync patch must already be on the class by
then; patching from a Megatron init hook never reaches the methods Ray calls.
A ``.pth`` file installs this hook in every interpreter, Ray workers included,
and the hook does nothing unless ``ATOMRL_PLUGIN_ROLLOUT=atom``.

Install the ``.pth`` file with ``python -m atomrl.plugin._host_import_hook``.
"""

from __future__ import annotations

import importlib.abc
import os
import sys
import sysconfig
from pathlib import Path

PTH_NAME = "atomrl-plugin-host-hook.pth"
ACTOR_MODULES = {
    f"{framework}.backends.megatron_utils.actor": framework
    for framework in ("slime", "vime", "miles")
}


class _PatchingLoader(importlib.abc.Loader):
    def __init__(self, loader: importlib.abc.Loader, framework: str) -> None:
        self._loader = loader
        self._framework = framework

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module) -> None:
        self._loader.exec_module(module)
        from atomrl.plugin import _weight_sync

        _weight_sync.install(self._framework)

    def __getattr__(self, name):
        return getattr(self._loader, name)


class HostActorFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        framework = ACTOR_MODULES.get(fullname)
        if framework is None:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                if spec.loader is not None:
                    spec.loader = _PatchingLoader(spec.loader, framework)
                return spec
        return None


def install() -> None:
    if os.environ.get("ATOMRL_PLUGIN_ROLLOUT", "").lower() != "atom":
        return
    if not any(isinstance(finder, HostActorFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, HostActorFinder())


def write_pth(site_packages: str | None = None) -> Path:
    target = Path(site_packages or sysconfig.get_paths()["purelib"]) / PTH_NAME
    target.write_text(
        "import atomrl.plugin._host_import_hook as _h; _h.install()\n",
        encoding="utf-8",
    )
    return target


if __name__ == "__main__":
    print(f"installed {write_pth(sys.argv[1] if len(sys.argv) > 1 else None)}")
