# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Live Megatron ranks at sync time: the tensors each trainer rank sends from."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import torch

from atomrl.mori_pull.adapters.protocols import Side
from atomrl.mori_pull.derive.source_map import mori_source_tensors


class MegatronRuntimeSide(Side):
    """Live trainer rank: tensors come from the running Megatron module."""

    def __init__(
        self,
        model,
        shards: Mapping[str, tuple] | None = None,
    ) -> None:
        self._model = model
        self.shards = dict(shards or {})

    def tensors(self) -> Iterable[tuple[str, torch.Tensor]]:
        return mori_source_tensors(self._model)


class MegatronChunksSide(MegatronRuntimeSide):
    """Live trainer rank over its (virtual) pipeline chunks, each the bare model
    (no DDP or Float16Module wrapper): plan source names are the bare model's."""

    def __init__(self, chunks) -> None:
        chunks = list(chunks) if isinstance(chunks, (list, tuple)) else [chunks]
        super().__init__(chunks[0])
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
