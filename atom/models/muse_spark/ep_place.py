# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Static expert -> EP-rank placement for Muse-Spark-Open (256 experts, EP4, 64 per rank).

The decode MoE time of a layer is set by the rank that touches the most distinct experts
(weight-load bound); with the contiguous layout (rank r owns experts 64r..64r+63) that rank
is, on real text, ~4 experts above the mean at 13 requests.  This module re-partitions the
experts per layer (table below, fitted on routing recorded from real decode steps, validated on an
independent run, and on the prefill expert slot counts) so that the experts a step touches are spread more evenly over the ranks.

The id space the kernels see is relabelled, nothing else changes: logical expert e of layer L
lives at physical id P = perm_L[e] (rank P // 64, local row P % 64).
  * weights: the expert loader maps checkpoint expert e to the local row of physical id P
    (``attach`` overrides the layer's checkpoint-id -> local-row lookup);
  * router: rows of the router weight and of the selection bias are permuted so router output
    index P is the logit of the expert stored at P; the top-k ids are then physical ids,
    every consumer (fused_moe expert mask, the prefill combine with its contiguous range) is untouched.
Only the cross-rank summation grouping changes (different rank partial sums), plus tie-breaking
between exactly equal routing scores.  No environment variable is read.
"""

import base64
import zlib

import numpy as np

EXPERTS = 256
EP = 4
PER_RANK = EXPERTS // EP
LAYERS = 62

# zlib + base64 of the uint8 [LAYERS, EXPERTS] rank of every logical expert
_TABLE = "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"

_ranks = None


def _table() -> np.ndarray:
    global _ranks
    if _ranks is None:
        raw = zlib.decompress(base64.b64decode(_TABLE))
        t = np.frombuffer(raw, dtype=np.uint8).reshape(LAYERS, EXPERTS)
        assert all(
            np.bincount(t[l], minlength=EP).tolist() == [PER_RANK] * EP
            for l in range(LAYERS)
        ), "unbalanced placement table"
        _ranks = t
    return _ranks


def supported(config) -> bool:
    return (
        getattr(config, "num_local_experts", None) == EXPERTS
        and getattr(config, "num_experts_per_tok", None) == 8
        and getattr(config, "num_hidden_layers", None) == LAYERS
    )


def physical_ids(layer: int) -> np.ndarray:
    """perm[e] = physical id of logical expert e: its rank * 64 + its index among the rank's experts in ascending e."""
    r = _table()[layer].astype(np.int64)
    perm = np.empty(EXPERTS, dtype=np.int64)
    for k in range(EP):
        idx = np.nonzero(r == k)[0]
        perm[idx] = k * PER_RANK + np.arange(PER_RANK)
    return perm


def layer_of(prefix: str):
    """Layer index of 'model.language_model.layers.<n>.mlp...' (the target model's layers only), else None."""
    parts = prefix.split(".")
    if "language_model" not in parts or "layers" not in parts:
        return None
    try:
        return int(parts[parts.index("layers") + 1])
    except (ValueError, IndexError):
        return None


def attach(moe, layer: int) -> bool:
    """Called from MuseSparkMoE.__init__ right after the experts and the router exist."""
    ex = moe.experts
    if (
        not getattr(ex, "use_ep", False)
        or ex.ep_size != EP
        or ex.tp_size != 1
        or not (0 <= layer < LAYERS)
    ):
        return False
    perm = physical_ids(layer)
    plist = perm.tolist()
    orig = ex._map_global_expert_id_to_local_expert_id

    def mapped(expert_id: int, _orig=orig, _p=plist) -> int:
        return _orig(_p[expert_id])

    ex._map_global_expert_id_to_local_expert_id = mapped
    moe.gate.place_perm = perm
    return True


def permute_router(gate) -> None:
    """Called once from ``MuseRouter.process_weights_after_loading`` before the hi/lo
    split: row P of weight / bias := row of the logical expert stored at P."""
    perm = getattr(gate, "place_perm", None)
    if perm is None or getattr(gate, "_place_done", False):
        return
    import torch

    inv = torch.as_tensor(np.argsort(perm), device=gate.weight.device)  # inv[P] = e
    w = gate.weight.data[inv].clone()
    b = gate.e_score_correction_bias.data[inv].clone()
    gate.weight.data.copy_(w)
    gate.e_score_correction_bias.data.copy_(b)
    gate._place_done = True
