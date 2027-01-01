# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Interpreter-start hook of this example; its directory goes on PYTHONPATH.

LABEL_SFT=1: ``run_dsv41.sh`` starts ``atomrl.trainer.main``, which then trains
with ``LabelSFTTrainer`` and ``LabelSFTActorWorker``.
DSV41_BF16_DENSE=1: ATOM loads a checkpoint whose dense linears are BF16
(``eval/bf16_dense.py``), in every process it starts.
Neither set, nothing changes. Files of AtomRL and ATOM are not modified.
"""

import importlib.abc
import importlib.machinery
import os
import sys


def _use_label_sft(module):
    from label_sft.trainer import LabelSFTTrainer
    from label_sft.worker import LabelSFTActorWorker

    module.RLTrainer = LabelSFTTrainer
    module.AtomActorWorker = LabelSFTActorWorker


HOOKS = {}


class _Loader(importlib.abc.Loader):
    def __init__(self, inner, hook):
        self._inner, self._hook = inner, hook

    def create_module(self, spec):
        return self._inner.create_module(spec)

    def exec_module(self, module):
        self._inner.exec_module(module)
        self._hook(module)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name not in HOOKS:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is not None and spec.loader is not None:
            spec.loader = _Loader(spec.loader, HOOKS[name])
        return spec


def _run_next_sitecustomize():
    """The image's own sitecustomize, which this one hides."""
    here = os.path.dirname(os.path.abspath(__file__))
    for d in sys.path:
        path = os.path.join(d or ".", "sitecustomize.py")
        if os.path.abspath(d or ".") != here and os.path.isfile(path):
            with open(path) as f:
                code = compile(f.read(), path, "exec")
            # Another file of the image, run as Python would have (S102).
            exec(  # noqa: S102
                code, {"__name__": "_next_sitecustomize", "__file__": path}
            )
            return


_run_next_sitecustomize()
try:
    if os.environ.get("LABEL_SFT") == "1":
        HOOKS["atomrl.trainer.rl_trainer"] = _use_label_sft
    if os.environ.get("DSV41_BF16_DENSE") == "1":
        here = os.path.dirname(os.path.abspath(__file__))
        sys.path.append(os.path.join(here, "..", "..", "eval"))
        import bf16_dense

        HOOKS.update(bf16_dense.HOOKS)
    if HOOKS:
        sys.meta_path.insert(0, _Finder())
except BaseException as e:  # noqa: BLE001
    # site only prints an error raised here, and the run would go on without
    # the hooks: a run on the wrong trainer, or a wrong model served.
    sys.stderr.write(f"label SFT sitecustomize: {type(e).__name__}: {e}\n")
    sys.stderr.flush()
    os._exit(3)
