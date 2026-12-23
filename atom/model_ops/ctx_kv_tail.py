# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""One verified block's context K/V write after the DSpark draft's column-sharded fc as one launch (gfx1250):
the fc columns' all-gather, the Gemma RMSNorm + MXFP8 quantize, the K/V GEMM of every context layer and their
k_norm + RoPE + fp8 cache write, four launches otherwise. ``kernels/ctx_kv_tail_gfx1250.hip`` has the roles, the
reduction orders it keeps and the ordering. ``ATOM_DSPARK_CTX_KV_TAIL=1`` (with ``ATOM_DSPARK_CTX_FC_SHARD``).
"""

import ctypes
import logging
import os

import torch

from atom.model_ops import lm_head_stream as lhs
from atom.model_ops.ctx_fc_shard import POLL_BOUND, ROWS, CtxFcShard, shard_gemm

logger = logging.getLogger("atom")
_SRC = os.path.join(os.path.dirname(__file__), "kernels", "ctx_kv_tail_gfx1250.hip")
HIDDEN, HEAD_DIM, WORDS = 6144, 128, 48
P, I, L, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_long, ctypes.c_float
_lib = None


class _Args(ctypes.Structure):
    _fields_ = [
        ("y", P), ("ldy", L), ("inbox", P * 4), ("rank", I), ("ranks", I), ("n", I), ("nw", P), ("eps", F),
        ("keps", F), ("w", P), ("ws", P), ("kw", P), ("cosc", P), ("sinc", P), ("cos_stride", L), ("rope_f32", I),
        ("pos", P), ("slots", P), ("cache_off", P), ("scale_off", P), ("kc", P), ("vc", P), ("ks", P), ("vs", P),
        ("kc_block", L), ("kc_dx", L), ("kc_slot", L), ("kc_x", L), ("vc_block", L), ("vc_d", L), ("vc_x", L),
        ("ks_block", L), ("vs_block", L), ("mail", P), ("ctl", P), ("bound", ctypes.c_uint),
    ]  # fmt: skip


def _load():
    global _lib
    if _lib is None:
        lib = lhs._build(_SRC, "ctx_kv_tail", "kvt", "ctx_kv_tail_launch")
        lib.ctx_kv_tail_launch.restype = I
        lib.ctx_kv_tail_launch.argtypes = [ctypes.POINTER(_Args), I, P]
        lib.ctx_kv_tail_inbox_words.argtypes = [I]
        assert lib.ctx_kv_tail_args_bytes() == ctypes.sizeof(
            _Args
        ), "ctx_kv_tail: Args layout"
        _lib = lib
    return _lib


def unfit(kv_weight, norm, write) -> str | None:
    """Why the launch does not take these context layers, or None."""
    weight, scale, group_rows, _ = kv_weight
    m, (k0, v0, ks0, vs0) = write.meta, write.cache0
    layers = write.kw.shape[0]
    n = layers * 2 * HEAD_DIM
    checks = {
        "K/V weight": tuple(weight.shape) == (n, HIDDEN)
        and weight.is_contiguous()
        and bool(weight.is_shuffled),
        "K/V weight scale": group_rows == 1
        and tuple(scale.shape) == (n, HIDDEN // 32)
        and scale.is_contiguous(),
        "one K/V head of 128, half of it rotated": (
            m["num_kv_heads"],
            m["BLOCK_D"],
            m["ROTARY_DIM"],
        )
        == (1, 128, 64),
        "fp8 cache, 16-token pages": m["IS_FP8"]
        and m["BLOCK_SIZE"] == m["X_SIZE"] == 16
        and m["FP8_AMAX"] == 448.0,
        "cache scales": ks0.dtype == vs0.dtype == torch.float32,
        "hidden_norm": norm.weight.dtype == torch.bfloat16
        and norm.weight.numel() == HIDDEN,
        "k_norm": write.kw.dtype == torch.bfloat16 and write.kw.is_contiguous(),
        "rotary table": write.cos_cache.dtype == write.sin_cache.dtype
        and write.cos_cache.dtype in (torch.bfloat16, torch.float32)
        and write.cos_cache.stride() == write.sin_cache.stride()
        and write.cos_cache.stride(1) == 1,
    }
    return next((k for k, ok in checks.items() if not ok), None)


class CtxKvTail:
    """Collective over ``group`` to make, eager only. ``shard``: the fc's `CtxFcShard` (its weight rows)."""

    def __init__(self, shard: CtxFcShard, group):
        from atom.mono.runtime.peer_memory import SymmetricPeerBuffer

        self.shard, self.lib, self.args = shard, _load(), None
        rank, ranks = shard.rank, shard.ranks
        self.peer = SymmetricPeerBuffer(
            8 * self.lib.ctx_kv_tail_inbox_words(ranks),
            rank,
            ranks,
            group,
            fine_grained=True,
        )
        self.inbox = (self.peer.addresses.tolist() + [0] * 4)[:4]

    def bind(self, kv_weight, norm, write) -> bool:
        """The addresses a launch reads (they do not move after the caches are bound). Rank-uniform."""
        why = unfit(kv_weight, norm, write)
        if why is not None:
            logger.warning(
                "DSpark context K/V tail: %s does not fit; the write keeps its launches",
                why,
            )
            return False
        weight, scale, _, _ = kv_weight
        k0, v0, ks0, vs0 = write.cache0
        dev = weight.device
        self.layers = write.kw.shape[0]
        self.mail = torch.zeros(
            self.layers * 2 * ROWS * WORDS, dtype=torch.int64, device=dev
        )
        self.ctl = torch.zeros(1 + self.layers * 8, dtype=torch.int32, device=dev)
        # kept: a launch holds only their addresses
        self.keep = (weight, scale, norm.weight, write)
        self.args = _Args(
            inbox=(P * 4)(*self.inbox), rank=self.shard.rank, ranks=self.shard.ranks, n=self.shard.n,
            nw=norm.weight.data_ptr(), eps=norm.variance_epsilon, keps=write.meta["eps"], w=weight.data_ptr(),
            ws=scale.data_ptr(), kw=write.kw.data_ptr(), cosc=write.cos_cache.data_ptr(),
            sinc=write.sin_cache.data_ptr(), cos_stride=write.cos_cache.stride(0),
            rope_f32=write.cos_cache.dtype == torch.float32, cache_off=write.cache_off.data_ptr(),
            scale_off=write.scale_off.data_ptr(), kc=k0.data_ptr(), vc=v0.data_ptr(), ks=ks0.data_ptr(),
            vs=vs0.data_ptr(), kc_block=k0.stride(0), kc_dx=k0.stride(2), kc_slot=k0.stride(3), kc_x=k0.stride(4),
            vc_block=v0.stride(0), vc_d=v0.stride(3), vc_x=v0.stride(4), ks_block=ks0.stride(0),
            vs_block=vs0.stride(0), mail=self.mail.data_ptr(), ctl=self.ctl.data_ptr(), bound=POLL_BOUND,
        )  # fmt: skip
        return True

    def __call__(
        self, x: torch.Tensor, positions: torch.Tensor, slots: torch.Tensor
    ) -> None:
        """``x`` [8, taps * hidden]: the joined taps; the write of `write_context_kv`, on the current stream."""
        assert (
            x.shape[0] == ROWS == positions.numel() == slots.numel()
            and self.args is not None
        )
        assert (
            positions.dtype == slots.dtype == torch.int64
            and positions.is_contiguous()
            and slots.is_contiguous()
        )
        self.launch(shard_gemm(x, self.shard.w), positions, slots)

    def launch(
        self, y: torch.Tensor, positions: torch.Tensor, slots: torch.Tensor
    ) -> None:
        """The launch alone, on this rank's fc columns ``y`` [8, hidden / ranks]."""
        a = self.args
        a.y, a.ldy, a.pos, a.slots = (
            y.data_ptr(),
            y.stride(0),
            positions.data_ptr(),
            slots.data_ptr(),
        )
        rc = self.lib.ctx_kv_tail_launch(
            ctypes.byref(a),
            2 * self.layers,
            P(torch.cuda.current_stream(y.device).cuda_stream),
        )
        if rc != 0:
            raise RuntimeError(f"context K/V tail launch failed ({rc})")
