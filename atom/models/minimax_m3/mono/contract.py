# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The fused layer kernel's hand-off contract, checked on a build.

Tracing a build (compile-only, no launch, no GPU needed with ``ARCH`` set) records
its mailbox accesses (``atom.mono.plan.trace``); ``check_traced`` holds them to
``layout.mailbox_regions``. FlyDSL traces a build before it looks it up, so a
build in its disk cache is traced too. Each build's whole-wave reductions are
checked to run with the whole wave active (``atom.mono.runtime.full_wave``).

Usage: python -m atom.models.minimax_m3.mono.contract [S ...]
"""

import itertools
import sys

from atom.models.minimax_m3.mono.config import TP, IndexHeads
from atom.models.minimax_m3.mono.kernels.dense_post import (
    DENSE_POST_ABI,
    build_dense_post_kernel,
)
from atom.models.minimax_m3.mono.kernels.post_attn import K4_ABI, build_post_attn_kernel
from atom.models.minimax_m3.mono.layout import dense_mailbox_regions, mailbox_regions
from atom.mono.runtime.compile import check_traced
from atom.mono.runtime.full_wave import check_full_wave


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
    heads = IndexHeads(index_heads, 0)
    return build_post_attn_kernel(
        TP, 0.088, 1e-6, 1.0, 1.0, 7.0, 1, 1, tokens, fuse_k1=fuse_k1, heads=heads,
        index_topk=index_topk, kv_nvfp4=kv_nvfp4, index_nvfp4=index_nvfp4,
        attn_mxfp8=attn_mxfp8, fused_shared=fused_shared,
    )  # fmt: skip


def build_dense(tokens: int):
    """The dense layer kernel (dense_post) for ``tokens``."""
    return build_dense_post_kernel(TP, 1e-6, 1.702, 1.0, 7.0, tokens)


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
    """Trace ``build_layer`` and check its hand-offs (``ContractError``) and its
    whole-wave reductions (``runtime.full_wave``)."""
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
    record = check_traced(
        launcher,
        K4_ABI,
        mailbox_regions(tokens, index_heads, fuse_k1, index_topk, fused_shared),
    )
    check_full_wave(launcher, record.whole_wave_reductions)


def check_dense_build(tokens: int) -> None:
    """Trace ``build_dense`` and check its hand-offs and whole-wave reductions."""
    launcher = build_dense(tokens)
    record = check_traced(launcher, DENSE_POST_ABI, dense_mailbox_regions(tokens))
    check_full_wave(launcher, record.whole_wave_reductions)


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
