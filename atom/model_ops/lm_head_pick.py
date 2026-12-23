# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The LM head at a verify's rows and each row's greedy id over every TP rank's
vocab shard, in one launch (gfx1250, ``kernels/lm_head_pick_gfx1250.hip``): what
``lm_head_stream.mm`` + ``lm_head_argmax_pack`` + ``_best_of_ranks`` pick, with no
logits written. ``ATOM_M3_LM_HEAD_PICK=1`` puts it in ``ArgmaxVerifyHead`` for
all-greedy steps; a shape the streamed head does not serve is not bound."""

import ctypes
import hashlib
import os

import torch

from atom.model_ops import lm_head_stream as lhs

_SRC = os.path.join(os.path.dirname(__file__), "kernels", "lm_head_pick_gfx1250.hip")
POLL_BOUND = 1 << 28
_fn = None


def _load():
    global _fn
    if _fn is not None:
        return _fn
    # the launcher includes dspark_tail_gfx1250.hip: its bytes are in the cache's name
    with open(lhs._SRC, "rb") as f:
        tag = hashlib.sha1(f.read()).hexdigest()[:8]
    lib = lhs._build(_SRC, "lm_head_pick", f"pick_{tag}", "lm_head_pick_launch")
    fn = lib.lm_head_pick_launch
    P, I, L, U = ctypes.c_void_p, ctypes.c_int, ctypes.c_long, ctypes.c_uint
    Q = ctypes.c_uint64
    fn.restype = I
    fn.argtypes = [
        P,
        I,
        L,
        P,
        I,
        I,
        I,
        I,
        I,
        P,
        P,
        P,
        P,
        P,
        P,
        P,
        P,
        P,
        P,
        P,
        Q,
        U,
        I,
        P,
    ]
    _fn = fn
    return fn


def ctl_words(ncta: int) -> int:
    return 32 + 2 * 8 * ncta  # lm_head_pick_ctl_words


class LmHeadPick:
    """The launch over ``weight`` (this rank's shard from id ``vocab_start``) with every rank's inbox mapped.
    Collective over ``group`` to make."""

    def __init__(self, weight, vocab_start: int, rank: int, ranks: int, group):
        from atom.mono.runtime.peer_memory import SymmetricPeerBuffer

        self.w, self.v0, self.rank, self.ranks = weight, vocab_start, rank, ranks
        self.fn = _load()
        self.peer = SymmetricPeerBuffer(512, rank, ranks, group, fine_grained=True)
        self.inbox = (self.peer.addresses.tolist() + [0] * 4)[:4]
        self.ncta = lhs._cus(weight.device)
        self.ctl = torch.zeros(
            ctl_words(self.ncta), dtype=torch.int32, device=weight.device
        )

    @staticmethod
    def serves(lm_head) -> bool:
        w = lm_head.weight
        return (
            lm_head.bias is None
            and tuple(w.shape) in lhs.MEASURED_SHAPES
            and w.is_contiguous()
            and w.dtype == torch.bfloat16
            and bool(lhs._cus(w.device))
        )

    def launch(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        stream=None,
        verifier=None,
        input_ids=None,
    ) -> bool:
        """``x``'s rows' ids -> ``ids`` (int32), with ``verifier`` (one request's ``IdVerifier``) its verify of
        ``input_ids``' drafts too, into its buffers; False (nothing launched) where the rows are not served.
        """
        if not lhs._usable(x, self.w, None):
            return False
        s = stream or torch.cuda.current_stream(x.device)
        v = (0, 0, 0, 0, 0, 0)
        if verifier is not None:
            assert verifier.requests == 1 and verifier.rq == x.shape[0]
            assert input_ids.dtype == torch.int32 and input_ids.stride(0) == 1
            rates = verifier.cond_rates
            assert rates is None or rates.dtype == torch.float32
            v = (
                input_ids.data_ptr(), verifier.out.data_ptr(), verifier.spec_status.data_ptr(),
                0 if rates is None else rates.data_ptr(), verifier.launches.data_ptr(),
                verifier.seed_base & ((1 << 64) - 1),
            )  # fmt: skip
        rc = self.fn(
            x.data_ptr(), x.shape[0], x.stride(0), self.w.data_ptr(), *self.w.shape, self.v0,
            self.rank, self.ranks, *self.inbox, self.ctl.data_ptr(), ids.data_ptr(), *v, POLL_BOUND, self.ncta,
            ctypes.c_void_p(s.cuda_stream),
        )  # fmt: skip
        if rc != 0:
            raise RuntimeError(f"LM head pick launch failed ({rc})")
        return True
