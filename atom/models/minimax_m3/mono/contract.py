# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The fused layer kernel's hand-off contract, checked on a build.

Tracing a build (compile-only, no launch, no GPU needed with ``FLYDSL_GPU_ARCH``
set) records its mailbox accesses (``atom.mono.plan.trace``); ``check_traced``
holds them to ``layout.mailbox_regions``. FlyDSL traces a build before it looks
it up, so a build in its disk cache is traced too.

Usage: python -m atom.models.minimax_m3.mono.contract [S ...]
"""

import itertools
import sys

from atom.models.minimax_m3.mono.config import TP
from atom.models.minimax_m3.mono.kernels.dense_post import (
    DENSE_POST_ABI,
    DensePostBuild,
    build_dense_post_kernel,
)
from atom.models.minimax_m3.mono.kernels.post_attn import (
    K4_ABI,
    K4Build,
    build_post_attn_kernel,
)
from atom.models.minimax_m3.mono.layout import dense_mailbox_regions, mailbox_regions
from atom.mono.runtime.compile import check_traced


def build_layer(
    tokens: int,
    index_heads: int,
    fuse_k1: bool = True,
    index_topk: bool = True,
    kv_nvfp4: bool = False,
    index_nvfp4: bool = False,
    attn_mxfp8: bool = False,
    fused_shared: bool = False,
):
    """The layer kernel for ``tokens`` and ``index_heads`` (1 or TP), K1 fused in
    or not (``fuse_k1``), selecting or reusing a selection (``index_topk``), NVFP4
    K/V / index pages (``kv_nvfp4`` / ``index_nvfp4``), native MXFP8 qkv / o_proj
    (``attn_mxfp8``), the shared expert fused into the routed tables
    (``fused_shared``)."""
    return build_post_attn_kernel(K4Build(
        npes=TP, tokens=tokens, init_blocks=1, local_blocks=1,
        index_heads=index_heads, index_own=0, timeline=False,
        index_topk=index_topk, fuse_k1=fuse_k1, sm_scale=0.088, eps=1e-6,
        route_scale=1.0, shared_weight=1.0, swiglu_limit=7.0, debug=False,
        kv_nvfp4=kv_nvfp4, index_nvfp4=index_nvfp4, attn_mxfp8=attn_mxfp8,
        fused_shared=fused_shared,
    ))  # fmt: skip


def build_dense(tokens: int):
    """The dense layer kernel (dense_post) for ``tokens``."""
    return build_dense_post_kernel(DensePostBuild(
        npes=TP, tokens=tokens, index_heads=1, timeline=False, eps=1e-6,
        swiglu_alpha=1.702, swiglu_beta=1.0, swiglu_limit=7.0, debug=False,
    ))  # fmt: skip


def check_build(
    tokens: int,
    index_heads: int,
    fuse_k1: bool = True,
    index_topk: bool = True,
    kv_nvfp4: bool = False,
    index_nvfp4: bool = False,
    attn_mxfp8: bool = False,
    fused_shared: bool = False,
) -> None:
    """Trace ``build_layer`` and check its hand-offs (``ContractError``)."""
    launcher = build_layer(
        tokens,
        index_heads,
        fuse_k1,
        index_topk,
        kv_nvfp4,
        index_nvfp4,
        attn_mxfp8,
        fused_shared,
    )
    check_traced(
        launcher,
        K4_ABI,
        mailbox_regions(tokens, index_heads, fuse_k1, index_topk, fused_shared),
    )


def check_dense_build(tokens: int) -> None:
    """Trace ``build_dense`` and check its hand-offs."""
    check_traced(build_dense(tokens), DENSE_POST_ABI, dense_mailbox_regions(tokens))


if __name__ == "__main__":
    sizes = [int(a) for a in sys.argv[1:]] or list(range(1, 17))
    both = (False, True)
    for s in sizes:
        check_dense_build(s)
        print(f"S={s} dense: contract holds")
        for ih in (1, TP):
            # indexer context parallelism reads fp8 index caches only
            nvfp4 = both if ih == 1 else (False,)
            # every kind of build a runner makes, its selecting and reusing layers
            for nv, am, fs, it in itertools.product(nvfp4, both, both, both):
                check_build(
                    s, ih, index_topk=it, kv_nvfp4=nv, index_nvfp4=nv,
                    attn_mxfp8=am, fused_shared=fs,
                )  # fmt: skip
                print(
                    f"S={s} index heads={ih} nvfp4={nv} attn_mxfp8={am} "
                    f"fused_shared={fs} index_topk={it}: contract holds"
                )
