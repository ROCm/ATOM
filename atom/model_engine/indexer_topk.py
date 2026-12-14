# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Return, with each finished request, the compressed rows every DeepSeek-V4
indexer selected for it.

A ratio-4 layer attends, per token, to the `index_topk` compressed rows its
indexer scores highest. The selection is a discrete choice the logits depend
on, and a forward over other weights, or the same weights in another order of
operations, can choose differently. An RL trainer replays these rows so the
forward it trains on attends to what the rollout sampled with. The rows take
the path in `token_rows.py`; here are their shape, what writes them, and what
refuses them.
"""

from dataclasses import dataclass

import numpy as np
import torch

from atom.model_engine.token_rows import TokenRowsCapture, token_rows_refusal
from atom.utils import get_hf_text_config


@dataclass(frozen=True)
class IndexerTopkShape:
    """Per token, for each indexer layer in layer order, `top_k` rows of the
    request's ratio-4 compressed sequence, counted from the request's start;
    -1 fills a token that sees fewer."""

    layer_ids: tuple[int, ...]
    top_k: int

    @classmethod
    def from_hf_config(cls, hf_config) -> "IndexerTopkShape":
        ratios = getattr(hf_config, "compress_ratios", None) or ()
        top_k = getattr(hf_config, "index_topk", None)
        # The ratios run on past the target's layers, into the MTP's.
        layer_ids = tuple(
            layer
            for layer, ratio in enumerate(ratios[: hf_config.num_hidden_layers])
            if ratio == 4
        )
        if not layer_ids or not top_k:
            raise ValueError(
                "enable_return_indexer_topk needs a DeepSeek-V4 model: "
                "ratio-4 layers in compress_ratios, and index_topk"
            )
        return cls(layer_ids=layer_ids, top_k=int(top_k))

    @property
    def num_layers(self) -> int:
        return len(self.layer_ids)

    @property
    def numpy_dtype(self) -> np.dtype:
        return np.dtype(np.int32)

    @property
    def torch_dtype(self) -> torch.dtype:
        return torch.int32


def indexer_topk_refusal(config) -> str | None:
    """The feature in `config` that keeps the selections from being returned,
    or None: what refuses any forward's rows, a forward that runs its layers
    once per segment, and layers that reuse an earlier layer's selection."""
    refusal = token_rows_refusal(config)
    if refusal is not None:
        return refusal
    if config.enable_mixed_prefill_decode:
        return "mixed prefill-decode"
    if getattr(get_hf_text_config(config.hf_config), "use_index_cache", False):
        return "the index cache"
    return None


class IndexerTopkCapture(TokenRowsCapture):
    """The GPU rows a forward's indexer layers write their selections into."""

    def __init__(self, shape: IndexerTopkShape, max_rows: int, device):
        super().__init__(shape, max_rows, device)
        self._columns = {layer: column for column, layer in enumerate(shape.layer_ids)}

    def record(self, layer_id: int, topk: torch.Tensor, split=None) -> None:
        """`topk`: the layer's `[rows, top_k]` selection, as its indexer
        returned it; `split`: the forward's row split (`RowSplit`), if any."""
        column = self._columns.get(layer_id)
        if column is None:
            # An MTP layer, numbered past the target's.
            return
        rows = topk.shape[0]
        dest = self.layer_rows(rows, column)
        if split is not None and split.stripe and split.world > 1:
            # Rows dealt round-robin across the ranks sit rank-major in the
            # slots behind the view: row i is rank i % world's i // world-th.
            slots = topk.as_strided(
                (split.world * split.stride, topk.shape[1]), (topk.shape[1], 1)
            )
            row = torch.arange(rows, device=topk.device)
            topk = slots[row % split.world * split.stride + row // split.world]
        dest.copy_(topk)


_capture: IndexerTopkCapture | None = None


def set_indexer_topk_capture(capture: IndexerTopkCapture | None) -> None:
    global _capture
    _capture = capture


def capture_indexer_topk(layer: torch.nn.Module, topk: torch.Tensor, attn_md) -> None:
    """Called by every indexer layer with the rows it selected for the forward.

    Takes the layer and the metadata, not what it reads from them: without a
    capture, an attention pass reads nothing more than it did before the
    selections could be returned."""
    if _capture is not None:
        index_rows = getattr(attn_md, "index_rows", None)
        _capture.record(
            layer.layer_id, topk, index_rows.split if index_rows is not None else None
        )
