# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Training-side indexer replay for the DSV4 C4 layers.

With ``config.dsv4_indexer_replay`` a C4 layer picks the top-k compressed rows of a
sample once, and every later forward of that sample takes the same index tensor instead
of selecting again, so near-ties in the indexer scores cannot resolve differently
between the forwards:

* the recomputation of a checkpointed layer takes the rows of its first forward.
  Megatron's ``CheckpointFunction`` runs a training layer without grad first and again
  with grad in the backward, the micro batches in forward order, so each layer keeps a
  queue;
* in RL the update takes the rows of the old log-prob forward. The engine names the
  sample each forward runs (:meth:`IndexerReplay.sequence`); the rows wait in host
  memory, by sample, until the next old log-prob pass;
* or both of those forwards take the rows the rollout selected, which the engine hands
  in with the sample.

The rows are the indexer's own output ``[b, s, k]``, which the attention masks and
offsets as it does rows it selected itself.
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from typing import ClassVar

import numpy as np
import torch

__all__ = ["IndexerReplay"]

# The compress ratio of the layers that select: a token sees (t + 1) // 4 rows.
_RATIO = 4


class IndexerReplay:
    """The rows the C4 layers of this process keep for their later forwards."""

    # C4 layer -> rows of its checkpointed forwards whose recomputation is still to run.
    _recompute: ClassVar[dict[int, deque]] = {}
    # Sample (its token ids) -> C4 layer -> rows, in host memory.
    _records: ClassVar[dict[bytes, dict[int, torch.Tensor]]] = {}
    _sequence: bytes | None = None
    _record = False
    # C4 layer -> the rows handed in with the open sample, instead of those kept for it.
    _given: dict[int, torch.Tensor] | None = None

    # ------------------------------------------------------------ attention side

    @classmethod
    def reuse(
        cls, layer: int, training: bool, shape: tuple[int, int], device
    ) -> torch.Tensor | None:
        """The rows this forward of ``layer`` repeats, or None when it is the first one
        and selects them itself (then hand them to :meth:`keep`). ``shape`` is the
        ``(b, s)`` the forward runs."""
        if training and torch.is_grad_enabled():
            queue = cls._recompute.get(layer)
            if queue:
                return cls._fitting(queue.popleft(), layer, shape)
        if cls._sequence is None:
            return None
        if cls._given is not None:
            recorded = cls._given.get(layer)
            if recorded is None:
                raise RuntimeError(
                    f"DSV4 indexer replay: C4 layer {layer} was handed no rows of the "
                    "rollout for this sample"
                )
        else:
            recorded = cls._records.get(cls._sequence, {}).get(layer)
            if recorded is None:
                if cls._record:
                    return None
                raise RuntimeError(
                    f"DSV4 indexer replay: C4 layer {layer} has no rows of the old "
                    "log-prob forward for this sample; that forward must run it on "
                    "this rank, with the weights of this update"
                )
        rows = cls._fitting(recorded.to(device), layer, shape)
        cls._queue_for_recompute(layer, training, rows)
        return rows

    @classmethod
    def keep(cls, layer: int, training: bool, rows: torch.Tensor) -> None:
        """Keep the rows ``layer`` just selected for the forwards that repeat this one."""
        if cls._sequence is not None:
            cls._records.setdefault(cls._sequence, {})[layer] = rows.cpu()
        cls._queue_for_recompute(layer, training, rows)

    @classmethod
    def _queue_for_recompute(
        cls, layer: int, training: bool, rows: torch.Tensor
    ) -> None:
        # A training forward without grad is the first run of a checkpointed layer.
        if training and not torch.is_grad_enabled():
            cls._recompute.setdefault(layer, deque()).append(rows)

    @staticmethod
    def _fitting(
        rows: torch.Tensor, layer: int, shape: tuple[int, int]
    ) -> torch.Tensor:
        if tuple(rows.shape[:2]) != tuple(shape):
            raise RuntimeError(
                f"DSV4 indexer replay: C4 layer {layer} kept rows of a "
                f"{tuple(rows.shape[:2])} forward, this one is {tuple(shape)}"
            )
        return rows

    # ------------------------------------------------------------ trainer side

    @classmethod
    @contextmanager
    def sequence(
        cls,
        tokens: bytes,
        *,
        record: bool,
        rows: dict[int, torch.Tensor] | None = None,
    ):
        """The forward of the sample with token ids ``tokens``. With ``record`` its
        layers select and their rows are kept for the sample (a sample seen before
        takes those it has); without, they take the kept rows. With ``rows``, C4 layer
        -> ``[b, s, k]``, they take those instead: the rollout's."""
        if cls._sequence is not None:
            raise RuntimeError(
                "DSV4 indexer replay: a sample's forward is already open"
            )
        cls._sequence, cls._record, cls._given = tokens, record, rows
        try:
            yield
        finally:
            cls._sequence = cls._given = None

    @staticmethod
    def rollout_rows(
        picked, layer: int, length: int, padded_length: int, device
    ) -> torch.Tensor:
        """The ``[1, padded_length, k]`` rows of a forward, from the ``[length - 1, k]``
        that C4 ``layer`` of the rollout selected for a sample of ``length`` tokens:
        places in the sample's compressed sequence, -1 for none. The last token, which
        the rollout never ran, and the padding take no row; neither reaches the loss.

        Raises unless every token selected, among the rows it sees, as many as fit k.
        """
        rows = torch.from_numpy(np.array(picked)).to(device)
        if rows.ndim != 2 or rows.shape[0] != length - 1:
            raise RuntimeError(
                f"DSV4 indexer replay: the rollout's rows for C4 layer {layer} are "
                f"{tuple(rows.shape)}; a sample of {length} tokens has [{length - 1}, k]"
            )
        visible = (torch.arange(1, length, device=device) // _RATIO).unsqueeze(1)
        selected = (rows >= 0).sum(dim=1, keepdim=True)
        if not (
            bool((rows < visible).all())
            and bool((selected == visible.clamp(max=rows.shape[1])).all())
        ):
            raise RuntimeError(
                f"DSV4 indexer replay: the rollout's rows for C4 layer {layer} are not "
                f"each token's min((t + 1) // {_RATIO}, {rows.shape[1]}) selections "
                "among the compressed rows it sees"
            )
        padded = rows.new_full((1, padded_length, rows.shape[1]), -1)
        padded[0, : length - 1] = rows
        return padded

    @classmethod
    def clear_records(cls) -> None:
        """Drop the rows kept by sample (before the next old log-prob pass)."""
        cls._records = {}

    @classmethod
    def check_recomputed(cls) -> None:
        """Raise unless every checkpointed forward has been recomputed."""
        left = {layer: len(queue) for layer, queue in cls._recompute.items() if queue}
        if left:
            raise RuntimeError(
                "DSV4 indexer replay: forwards left without their recomputation, per C4 "
                f"layer: {left}"
            )

    @classmethod
    def clear_recompute(cls) -> None:
        """Drop the rows waiting for a recomputation (after a failed pass)."""
        cls._recompute = {}
