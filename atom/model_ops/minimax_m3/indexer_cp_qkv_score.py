# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_M3_QKV_SCORE: a decode step's QKV chain and its indexer-CP scores in one launch.

Under indexer CP a decode step launches the QKV chain (aiter's
`mxfp8_qkv_norm_rope_nvfp4_insert`) and then the CP scorer (`indexer_context_scores_fp4`),
which reads the chain's index q and index keys. One launch of an extension
(`ext_kernels`, ``minimax_m3.gfx1250.qkv_score``) does both: the contexts' index keys are
on their way to the scorer's workgroups while the GEMM runs. Same q, index q, cache rows
and scores, bit for bit.

It talks to no other rank: the scores go where the scorer's go, and what exchanges them
follows as today. So the ranks need not agree on it.
"""

import logging

import torch

from atom.model_ops import ext_kernels
from atom.model_ops.minimax_m3.geometry import SPARSE_BLOCK_SIZE
from atom.utils import envs
from atom.utils.forward_context import get_forward_context

logger = logging.getLogger("atom")

EXTENSION = "minimax_m3.gfx1250.qkv_score"

_logged: set[str] = set()
# `poll_waits`: its calls, and the count it saw last
_polled = {"calls": 0, "seen": 0}


def _log_once(kind: str, msg: str, *args) -> None:
    if kind not in _logged:
        _logged.add(kind)
        logger.info("ATOM_M3_QKV_SCORE " + msg, *args)


def chain_and_score(attn, operands: tuple, index_q) -> bool:
    """The step's QKV chain (``operands``, as the chain takes them; ``index_q`` is the one
    it writes) with this rank's index scores. True: launched, and the scores wait in
    ``attn._aq1_scores`` for `_cp_index_topk_decode`. False: nothing was launched."""
    why = _launch(attn, operands, index_q)
    if why is not None:
        # once a kind of reason: the counts in it change from step to step
        kind = "".join(c for c in why if not c.isdigit())
        _log_once(kind, "declined, the chain and the scorer stay: %s", why)
    return why is None


def _launch(attn, operands, index_q) -> str | None:
    """Launches, or says why not."""
    context = get_forward_context()
    step = attn._sparse_metadata(context)
    decode_md = getattr(step, "decode", None)
    if not context.in_hipgraph:
        # it may have a shape no graph has, and its kernel would be built while serving
        return "an eager step"
    if decode_md is None or getattr(step, "prefill", None) is not None:
        return "not a decode step"
    if attn.indexer_cp_group is None or getattr(step, "index_local", False):
        return "a step that scores its own index head only"
    if getattr(decode_md, "index_block_table", None) is not None:
        return "a sharded index cache"
    if not envs.ATOM_M3_CP_SCORE_FLYDSL:
        return "it needs ATOM_M3_CP_SCORE_FLYDSL=1"
    # the switch asks for it: a warm-up without it ends here, with its ImportError
    ext = ext_kernels.load(EXTENSION)
    world, max_seq_len = attn.indexer_cp_world, int(step.max_seq_len)
    table, lens = decode_md.block_table, decode_md.seq_lens
    given = {
        "num_index_heads": attn.num_idx_heads,
        "block_table": table,
        "seq_lens": lens,
        "max_seq_len": max_seq_len,
        "rank": attn.indexer_cp_rank,
        "world": world,
        "max_query_len": getattr(decode_md, "max_query_len", 1),
    }
    # it builds the launch too: an aiter it is not written for raises here
    why = ext.qkv_score_supported(*operands, **given)
    if why is not None:
        return why
    rows, blocks = index_q.shape[0], -(-max_seq_len // SPARSE_BLOCK_SIZE)
    scores = torch.empty(
        (attn.num_idx_heads, rows, -(-blocks // world)),
        dtype=torch.float32,
        device=index_q.device,
    )
    ext.qkv_score(*operands, **given, sm_scale=attn.scale, scores=scores)
    attn._aq1_scores = (
        index_q.data_ptr(),
        table.data_ptr(),
        lens.data_ptr(),
        scores,
        None,  # no selection: the candidate exchange follows
        False,
    )
    _log_once(
        "armed",
        "armed: decode graphs run the QKV chain and the index scores in one launch "
        "(first: %d rows)",
        rows,
    )
    return None


def poll_waits(every: int = 512) -> None:
    """Report the launch's bounded waits that gave up: it then goes on with what it has, so
    that step's selection may be wrong. The count is read every ``every`` calls (a sync),
    outside any capture, once the launch is in a graph."""
    if "armed" not in _logged:
        return
    _polled["calls"] += 1
    if _polled["calls"] % every:
        return
    count = ext_kernels.load(EXTENSION).waits_given_up()
    if count != _polled["seen"]:
        logger.error(
            "ATOM_M3_QKV_SCORE: %d bounded waits gave up (%d since the start): the "
            "selection of those steps may be wrong",
            count - _polled["seen"],
            count,
        )
        _polled["seen"] = count
