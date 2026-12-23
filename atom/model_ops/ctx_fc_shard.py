# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The DSpark draft's context fc of one verified block split by output columns over the TP ranks (gfx1250): each rank
multiplies its 1/TP of the weight's rows, then the columns are gathered (``kernels/ctx_fc_gather_gfx1250.hip``).

An output element is still summed whole on one rank, by the K split and order of the kernel ``tgemm`` serves the
whole weight with at 8 rows (the tuned split-K-8 HGEMM), so the bytes are those of the replicated fc; only the
output tile is narrower. A quarter of the weight is read a rank: beside the LM head, both are bandwidth bound.
``ATOM_DSPARK_CTX_FC_SHARD=1``."""

import ctypes
import os

import torch

from atom.model_ops import lm_head_stream as lhs

_SRC = os.path.join(os.path.dirname(__file__), "kernels", "ctx_fc_gather_gfx1250.hip")
ROWS = 8
_FULL = "flydsl_hgemm_abf16_wbf16_bf16_t16x128x256x2_ks8_w1x2x1_bias0_ktail0_gm0_pht_gfx1250"
_SHARD = (
    "flydsl_hgemm_abf16_wbf16_bf16_t16x32x256x4_ks8_w1x2x1_bias0_ktail0_gm0_pht_gfx1250"
)
POLL_BOUND = 1 << 28
CTAS = 64
_fn = None


def _load():
    global _fn
    if _fn is None:
        P, I, L, U = ctypes.c_void_p, ctypes.c_int, ctypes.c_long, ctypes.c_uint
        fn = lhs._build(
            _SRC, "ctx_fc_gather", "ag", "ctx_fc_gather_launch"
        ).ctx_fc_gather_launch
        fn.restype = I
        fn.argtypes = [P, L, I, I, P, L, P, P, P, P, I, I, P, U, I, P]
        _fn = fn
    return _fn


def shard_gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    from aiter.tuned_gemm import flydsl_gemm

    return flydsl_gemm(x, w, 0, config={"kernelName": _SHARD})


def serves(weight: torch.Tensor, ranks: int) -> bool:
    """The whole weight's 8-row call is the tuned kernel whose order the shard keeps."""
    from aiter.tuned_gemm import get_GEMM_A16W16_tuned_config

    n, k = weight.shape
    if (
        ranks < 2
        or weight.dtype != torch.bfloat16
        or n % (ranks * 48)
        or not weight.is_contiguous()
    ):
        return False
    cfg = get_GEMM_A16W16_tuned_config(
        ROWS, n, k, False, "torch.bfloat16", "torch.bfloat16"
    )
    return cfg is not None and cfg.get("kernelName") == _FULL


class CtxFcShard:
    """Collective over ``group`` to make, eager only."""

    def __init__(self, weight: torch.Tensor, rank: int, ranks: int, group):
        from atom.mono.runtime.peer_memory import SymmetricPeerBuffer

        self.n = weight.shape[0] // ranks
        self.w = weight[rank * self.n : (rank + 1) * self.n]
        self.rank, self.ranks, self.rows = rank, ranks, ROWS
        self.fn = _load()
        self.peer = SymmetricPeerBuffer(
            self.inbox_bytes(self.n, ranks), rank, ranks, group, fine_grained=True
        )
        self.inbox = (self.peer.addresses.tolist() + [0] * 4)[:4]
        self.ctl = torch.zeros(1 + CTAS, dtype=torch.int32, device=weight.device)

    @staticmethod
    def inbox_bytes(n: int, ranks: int) -> int:
        return 2 * ranks * ROWS * (n // 3) * 8

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """[8, K] -> the replicated fc's [8, N], on the current stream."""
        assert x.shape[0] == ROWS
        y = shard_gemm(x, self.w)
        out = torch.empty(ROWS, self.n * self.ranks, dtype=y.dtype, device=y.device)
        rc = self.fn(
            y.data_ptr(), y.stride(0), ROWS, self.n, out.data_ptr(), out.stride(0), *self.inbox, self.rank, self.ranks,
            self.ctl.data_ptr(), POLL_BOUND, CTAS, ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream),
        )  # fmt: skip
        if rc != 0:
            raise RuntimeError(f"context fc gather launch failed ({rc})")
        return out
