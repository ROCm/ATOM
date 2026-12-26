# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A model's mono runner, as its routing wrapper holds it."""

import logging

import torch

from atom.mono.runtime.consensus import MonoUnsupported

logger = logging.getLogger("atom")


class LazyRunner:
    """``create()`` on the first eligible step outside a graph capture (a warmup
    forward: allocation and the peer handshake cannot be captured), then each
    step prepared on its first occurrence (``runner.prepare(rows, *shape)``).

    The two refusals are NOT the same. ``create()`` failing is a deployment
    verdict -- the model or the runtime cannot serve mono at all -- and turns
    mono off for good. ``prepare`` failing is about that one step, and must
    leave every other step alone: a step that pads to an uncaptured width would
    otherwise disable mono for the widths that do build. The runner's
    ``StepKernels`` logs a refused step's reason once and keeps it refused.
    Both calls are collective, so every rank decides alike (the routing inputs
    must be TP-uniform). Which steps a model routes here at all (rows within its
    buffers, whole requests) is its dispatch's to decide before ``ready``."""

    def __init__(self, create, what: str) -> None:
        self._create, self.what = create, what
        self.runner = None
        self.enabled = True

    def start(self, *args) -> bool:
        """``create(*args)`` now if it has not run; whether a runner exists."""
        if not self.enabled:
            return False
        if self.runner is None:
            if torch.cuda.is_current_stream_capturing():
                return False
            try:
                self.runner = self._create(*args)
            except MonoUnsupported as why:
                # exc_info: a refusal raised deliberately carries no cause, but
                # one converted from another failure (consensus.bind_agreed
                # chains the original) would otherwise lose its traceback and
                # read as a plain "mono is off" line.
                logger.warning(
                    "%s off: %s", self.what, why, exc_info=why.__cause__ is not None
                )
                self.enabled = False
                return False
            logger.info("%s on", self.what)
        return True

    def ready(self, rows: int, *shape) -> bool:
        """Whether this ``rows``-row step runs on mono; ``shape`` is passed to ``prepare``."""
        if not self.start():
            return False
        return self.runner.prepare(rows, *shape)
