# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The DSpark draft's LM head and greedy Markov block of one request in one
resident launch a TP rank (gfx1250, ``kernels/lm_head_markov_gfx1250.hip``): the ids
of ``tgemm.mm`` + ``dspark_markov_block_argmax_tp``. ``ATOM_DSPARK_HEAD_MARKOV=1``
puts it in MiniMax-M3's block at one request a step."""

import ctypes
import hashlib
import os

import torch

from atom.model_ops import lm_head_stream as lhs

_SRC = os.path.join(os.path.dirname(__file__), "kernels", "lm_head_markov_gfx1250.hip")
POLL_BOUND = 1 << 28
RANK = 256
_lib = None


def _load():
    global _lib
    if _lib is not None:
        return _lib
    # the launcher includes dspark_tail_gfx1250.hip: its bytes are in the cache's name
    with open(lhs._SRC, "rb") as f:
        tag = hashlib.sha1(f.read()).hexdigest()[:8]
    lib = lhs._build(_SRC, "lm_head_markov", f"mk_{tag}", "lm_head_markov_launch")
    P, I, L, U = ctypes.c_void_p, ctypes.c_int, ctypes.c_long, ctypes.c_uint
    fn = lib.lm_head_markov_launch
    fn.restype = I
    fn.argtypes = [P, I, L, P, I, I, I, P, P, P, P, I, I, I, P, P, P, P, P, U, I, P]
    _lib = lib
    return lib


class LmHeadMarkov:
    """This rank's launch for blocks of ``T`` (>= 2) with every rank's slots mapped. Collective over ``group`` to make, eager only."""

    def __init__(self, T: int, rank: int, ranks: int, group, device):
        from atom.mono.runtime.peer_memory import SymmetricPeerBuffer

        lib = _load()
        self.rank, self.ranks = rank, ranks
        self.peer = SymmetricPeerBuffer(
            lib.lm_head_markov_slot_bytes(), rank, ranks, group, fine_grained=True
        )
        self.slots = (self.peer.addresses.tolist() + [0] * 4)[:4]
        self.ncta = lhs._cus(device)
        self.ctl = torch.zeros(
            lib.lm_head_markov_ctl_words(self.ncta), dtype=torch.int32, device=device
        )
        self.T = T  # one block length a launch object (the kernel's word reuse)

    def launch(self, x, w, vocab_start: int, w1, w2, anchor, out, stream=None) -> bool:
        """``x`` [T, K] -> ``out`` [1, T] ids chained from ``anchor`` [1]; ``w`` this rank's head rows, ``w1`` /
        ``w2`` the whole [V, 256] tables. False (nothing launched) where the shapes are not served: the same on
        every rank."""
        n = w.shape[0]
        if (
            not lhs._usable(x, w, None)
            or x.shape[0] != self.T
            or anchor.numel() != 1
            or out.shape != (1, x.shape[0])
            or anchor.dtype != out.dtype
            or out.dtype not in (torch.int32, torch.int64)
            or any(
                t.dtype != torch.bfloat16 or t.shape[1] != RANK or not t.is_contiguous()
                for t in (w1, w2)
            )
        ):
            return False
        s = stream or torch.cuda.current_stream(x.device)
        rc = _load().lm_head_markov_launch(
            x.data_ptr(), x.shape[0], x.stride(0), w.data_ptr(), n, w.shape[1], vocab_start,
            w1.data_ptr(), w2.data_ptr() + vocab_start * RANK * 2, anchor.data_ptr(), out.data_ptr(),
            int(out.dtype == torch.int64), self.rank, self.ranks, *self.slots, self.ctl.data_ptr(), POLL_BOUND,
            self.ncta, ctypes.c_void_p(s.cuda_stream),
        )  # fmt: skip
        if rc != 0:
            raise RuntimeError(f"draft LM head + Markov launch failed ({rc})")
        return True
