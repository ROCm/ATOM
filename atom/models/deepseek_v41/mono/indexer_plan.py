# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The standalone V4.1 indexer's deployment, decided once at install
(``dispatch.install_mono_decode``): its widest step, its ranks, its build keys.

``key_plan`` makes it from the model and the config; the index workspace
(``indexer_workspace``), the wrapper around the layers
(``indexer_dispatch.MonoIndexerModel``), the background build
(``indexer_aot.Preloader``) and the indexer (``indexer.MonoIndexer``) all take
this one ``KeyPlan``: a preloaded key is the key the indexer launches.
Importable without AITER or FlyDSL.
"""

from __future__ import annotations

import dataclasses

from atom.mono.dsa_indexer import build
from atom.mono.dsa_indexer import plan as ip
from atom.mono.dsa_indexer import tp_plan as tp

# the compression ratios a padded step's per-row metadata carries
# (``MonoIndexer.begin_step``); a model with more runs exact build widths
PAD_RATIOS = 3
# the kernel kinds a width needs: the producer and selecting build, the local
# REINDEX build, the FULL build (the last two where the model has those layers)
KINDS = ("indexer", "reindex", "full")


@dataclasses.dataclass(frozen=True)
class KeyPlan:
    """The deployment's indexer: ``rows`` the widest step it takes (under DP
    attention a rank's indexer is its own and takes ``build.DP_MAX_ROWS``,
    else ``build.MAX_ROWS``), ``world`` the ranks a step's keys split over
    (the TP group; 1 under DP attention), ``bound_max`` a row's widest bound
    (``max_model_len`` in whole chunks), ``full_ratio`` the smallest ratio of
    the non-producing FULL layers (None: none), ``local`` whether any layer
    selects within candidates (REINDEX), ``bucketed`` whether steps build at
    coarse widths (``build.width_bucket``: a model of at most ``PAD_RATIOS``
    ratios)."""

    rows: int
    world: int
    dpa: bool
    bound_max: int
    full_ratio: int | None
    local: bool
    bucketed: bool
    hidden: int
    query_rank: int

    @property
    def peer_plain(self) -> int:
        """The peer buffer's plain bytes a rank (TP only)."""
        if self.world <= 1:
            return 0
        from atom.mono.runtime.step_begin import FENCE_BYTES

        return tp.layout_bytes(tp.peer_layout(self.rows, self.world)) + FENCE_BYTES

    def width(self, rows: int) -> int:
        """The build width a ``rows``-row step runs at."""
        return build.width_bucket(rows) if self.bucketed else rows

    def key(self, rows: int) -> build.IndexerBuild:
        """A ``rows``-wide step's producer and selecting build."""
        world = tp.kernel_world(self.world, rows, self.bound_max)
        return build.IndexerBuild(
            rows,
            self.bound_max,
            True,
            True,
            world=world,
            peer_plain=self.peer_plain if world > 1 else 0,
            hidden_size=self.hidden,
            query_rank=self.query_rank,
        )

    def kinds(self) -> tuple:
        on = (True, self.local, self.full_ratio is not None)
        return tuple(k for k, o in zip(KINDS, on) if o)

    def kind_key(self, kind: str, rows: int) -> build.IndexerBuild:
        key = self.key(rows)
        if kind == "reindex":
            return build.reindex_build(key)
        if kind == "full":
            return build.full_build(key, self.full_ratio)
        return key

    def width_keys(self, rows: int) -> list:
        """A width's builds, every kind the model needs."""
        return [self.kind_key(kind, rows) for kind in self.kinds()]


def key_plan(model, max_model_len: int, tp_size: int, dp_ranks: int) -> KeyPlan:
    """``model``'s indexer plan at ``max_model_len``: over ``tp_size`` ranks,
    or rank-local under ``dp_ranks`` (> 1) DP attention ranks."""
    from atom.models.deepseek_v41.mono.kernels.dims import HIDDEN, Q_RANK

    specs = [b.attn.indexer.spec for b in model.layers if b.attn.indexer is not None]
    dpa = dp_ranks > 1
    return KeyPlan(
        rows=build.DP_MAX_ROWS if dpa else build.MAX_ROWS,
        world=1 if dpa else tp_size,
        dpa=dpa,
        bound_max=ip.cdiv(max_model_len, ip.CHUNK) * ip.CHUNK,
        full_ratio=min(
            (
                s.ratio
                for s in specs
                if s.candidate_source is None and not s.produces_candidates
            ),
            default=None,
        ),
        local=any(s.candidate_source is not None for s in specs),
        bucketed=len({s.ratio for s in specs}) <= PAD_RATIOS,
        hidden=HIDDEN,
        query_rank=Q_RANK,
    )
