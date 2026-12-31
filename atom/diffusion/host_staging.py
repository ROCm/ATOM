# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""A component that lives in host memory and visits the GPU per use.

Pipelines list such components in ``host_staged_components``.
"""

import contextlib
import logging
from typing import Any

import torch

logger = logging.getLogger(__name__)


class HostStagedModel:
    """Wraps a read-only model whose authoritative weights are on the host."""

    def __init__(self, model: Any, *, device: torch.device | str) -> None:
        self.model = model
        self.device = torch.device(device)
        # Populated on first resident_on(): the pinned, authoritative host copy.
        self._host_tensors: list[tuple[torch.Tensor, torch.Tensor]] | None = None

    def _tensors(self):
        yield from self.model.parameters()
        yield from self.model.buffers()

    def to(self, device: torch.device | str) -> "HostStagedModel":
        """Move the model and remember where it is."""
        self.model = self.model.to(device)
        self.device = torch.device(device)
        return self

    def prime_host_cache(self) -> None:
        """Pin the host weights once, so no request pays for it.

        Pinning 50 GiB takes ~11 s; done at load it is startup cost, done
        lazily it lands on the first request.
        """
        if self._host_tensors is not None:
            return
        self._host_tensors = []
        for tensor in self._tensors():
            host = tensor.data
            if host.device.type == "cpu" and not host.is_pinned():
                try:
                    host = host.pin_memory()
                except RuntimeError:  # pragma: no cover - host-dependent
                    logger.warning("could not pin host weights; uploads will be slower")
            tensor.data = host
            self._host_tensors.append((tensor, host))

    @contextlib.contextmanager
    def resident_on(self, device: torch.device | str):
        """Hold the model on ``device`` for one use, then release it.

        For a component used once per request, such as a text encoder: at 50 GiB
        it is the largest one on the main rank, and leaving it beside the DiT
        overflows a 192 GB card during denoise (measured: the first served
        request died with 182 GiB allocated).

        Weights are read-only under inference, so the host copy stays
        authoritative and releasing is just dropping the device copy: no
        copy-back. With the host side pinned that turns a 12.7 s round trip
        into a ~2 s upload.
        """
        self.prime_host_cache()

        try:
            # Inside the try: an upload that runs out of memory halfway must
            # give back what it already put on the device.
            for tensor, host in self._host_tensors:
                tensor.data = host.to(device, non_blocking=True)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.device = torch.device(device)
            yield self
        finally:
            for tensor, host in self._host_tensors:
                tensor.data = host
            self.device = torch.device("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
