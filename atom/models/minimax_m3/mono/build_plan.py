# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Every MiniMax-M3 mono build key a deployment runs, from its bound constants
alone (``M3Plan``; a step's every build ``kernels``, each one the forward
launches by its own key method): the runner's from the loaded model, a
harness's from the same constants, so the keys they build are the same."""

from dataclasses import dataclass
from typing import NamedTuple

from atom.models.minimax_m3.mono.config import ONE_INDEX_HEAD, IndexHeads
from atom.models.minimax_m3.mono.kernels.dense_post import DensePostBuild
from atom.models.minimax_m3.mono.kernels.post_attn import K4Build
from atom.models.minimax_m3.mono.kernels.pre_attn import K1Build


class DenseKeys(NamedTuple):
    """A dense layer's two launches around its original attention: K1 built
    dense (``pre0`` layer 0's, its input norm plain; ``pre`` the others')
    and dense_post."""

    pre0: K1Build
    pre: K1Build
    post: DensePostBuild


@dataclass(frozen=True)
class M3Plan:
    """The build keys of every step of one runner: an n-token step's layer
    kernel of each ``index_topk`` kind the sparse layers take (K1 fused in
    front of K4) and, with a mono dense prefix (``dense_swiglu``), the dense
    layers' kernels. ``index_heads``: the fused projection's index q heads
    (indexer context parallelism, ``IndexHeads``); ``nvfp4``: NVFP4 K/V and
    index pages; ``attn_mxfp8``: native MXFP8 attention linears;
    ``fused_shared``: the shared expert in the routed tables."""

    npes: int
    sm_scale: float
    eps: float
    route_scale: float
    shared_weight: float
    swiglu_limit: float
    init_blocks: int
    local_blocks: int
    index_heads: IndexHeads
    # the sparse layers' kinds (``SparseMoeLayer.index_topk``), each once
    index_topks: tuple[bool, ...]
    timeline: bool
    debug: bool
    nvfp4: bool
    attn_mxfp8: bool
    fused_shared: bool
    # the dense layers' swiglu (alpha, beta, limit); None where the prefix
    # runs on its original modules (``runner.dense_prefix_mono``)
    dense_swiglu: tuple[float, float, float] | None = None

    def k4_key(self, n: int, index_topk: bool) -> K4Build:
        """An n-token step's sparse layer kernel of kind ``index_topk``."""
        heads = self.index_heads
        return K4Build(
            npes=self.npes, tokens=n, init_blocks=self.init_blocks,
            local_blocks=self.local_blocks, index_heads=heads.count,
            index_own=heads.own, timeline=self.timeline, index_topk=index_topk,
            fuse_k1=True, sm_scale=self.sm_scale, eps=self.eps,
            route_scale=self.route_scale, shared_weight=self.shared_weight,
            swiglu_limit=self.swiglu_limit, debug=self.debug,
            kv_nvfp4=self.nvfp4, index_nvfp4=self.nvfp4,
            attn_mxfp8=self.attn_mxfp8, fused_shared=self.fused_shared,
        )  # fmt: skip

    def dense_keys(self, n: int) -> DenseKeys | None:
        """An n-token step's dense layer kernels, None without a mono dense
        prefix."""
        if self.dense_swiglu is None:
            return None
        alpha, beta, limit = self.dense_swiglu

        def pre(plain_norm: bool) -> K1Build:
            return K1Build(
                tokens=n, init_blocks=self.init_blocks,
                local_blocks=self.local_blocks, index_heads=ONE_INDEX_HEAD.count,
                index_own=ONE_INDEX_HEAD.own, timeline=False, dense=True,
                plain_norm=plain_norm, eps=self.eps, sm_scale=self.sm_scale,
            )  # fmt: skip

        post = DensePostBuild(
            npes=self.npes, tokens=n, index_heads=self.index_heads.count,
            timeline=False, eps=self.eps, swiglu_alpha=alpha, swiglu_beta=beta,
            swiglu_limit=limit, debug=self.debug,
        )  # fmt: skip
        return DenseKeys(pre(True), pre(False), post)

    def kernels(self, n: int) -> tuple:
        """Every build an n-token step runs."""
        keys = [self.k4_key(n, index_topk) for index_topk in self.index_topks]
        dense = self.dense_keys(n)
        return tuple(keys if dense is None else keys + list(dense))
