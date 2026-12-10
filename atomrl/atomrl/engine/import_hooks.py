# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Run a callback on a module right after its body executes."""

import importlib.abc
import importlib.machinery
import sys


def after_import(fullname, callback) -> None:
    """Call ``callback(module)`` once ``fullname`` has executed (now if it has)."""
    module = sys.modules.get(fullname)
    if module is not None:
        callback(module)
        return
    sys.meta_path.insert(0, _AfterImportFinder(fullname, callback))


class _AfterImportFinder(importlib.abc.MetaPathFinder):
    """Delegates to PathFinder and runs the callback after the module body."""

    def __init__(self, fullname, callback) -> None:
        self._fullname = fullname
        self._callback = callback
        self._finding = False

    def find_spec(self, fullname, path, target=None):
        if fullname != self._fullname or self._finding:
            return None
        # A guard flag, not a temporary removal from sys.meta_path: another
        # thread iterating the list during an import would skip a finder.
        self._finding = True
        try:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        finally:
            self._finding = False
        if spec is None or spec.loader is None:
            return spec
        orig_exec = spec.loader.exec_module
        callback = self._callback

        def exec_module(module) -> None:
            orig_exec(module)
            # The module is loaded: this finder is done, so later imports do
            # not pay for it. A failed body keeps it for the retry.
            try:
                callback(module)
            finally:
                if self in sys.meta_path:
                    sys.meta_path.remove(self)

        spec.loader.exec_module = exec_module
        return spec
