# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Live Megatron ranks at sync time: the tensors each trainer rank sends from."""

from __future__ import annotations

import socket
from collections.abc import Iterable, Mapping

import torch
from mori.pull.plan.types import Placement

from atomrl.mori_pull.adapters.trainers.megatron.adapter import layout_key
from atomrl.mori_pull.derive.source_map import mori_source_tensors


class MegatronRuntimeSide:
    """Live trainer rank: tensors come from the running Megatron module."""

    def __init__(
        self,
        model,
        engine_config: dict,
        rank: int,
        local_gpu: int,
        host: str | None = None,
        n_trainer: int = 1,
        shards: Mapping[str, tuple] | None = None,
    ) -> None:
        self._model = model
        self.engine_config = engine_config
        self._rank = rank
        self._local_gpu = local_gpu
        self._host = host or socket.gethostname()
        self._n_trainer = n_trainer
        self.shards = dict(shards or {})

    def load_hf(self, model_dir: str) -> None:
        raise RuntimeError("runtime side is already loaded")

    def tensors(self) -> Iterable[tuple[str, torch.Tensor]]:
        return mori_source_tensors(self._model)

    def layout_key(self) -> dict:
        return layout_key(self.engine_config, self._n_trainer)

    def placement(self) -> Placement:
        return Placement(self._rank, self._local_gpu, self._host)


class MegatronChunksSide(MegatronRuntimeSide):
    """Live trainer rank over its (virtual) pipeline chunks, each the bare model
    (no DDP or Float16Module wrapper): plan source names are the bare model's."""

    def __init__(self, chunks, rank: int, local_gpu: int, n_trainer: int = 1) -> None:
        chunks = list(chunks) if isinstance(chunks, (list, tuple)) else [chunks]
        super().__init__(chunks[0], {}, rank, local_gpu, n_trainer=n_trainer)
        self._tensors: dict[str, torch.Tensor] = {}
        for chunk in chunks:
            for name, tensor in mori_source_tensors(chunk):
                if name in self._tensors:
                    raise RuntimeError(
                        f"duplicate Megatron tensor name across chunks: {name}"
                    )
                self._tensors[name] = tensor

    def tensors(self) -> Iterable[tuple[str, torch.Tensor]]:
        return self._tensors.items()
