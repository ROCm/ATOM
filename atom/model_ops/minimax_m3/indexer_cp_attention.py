# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_M3_CP_PA_EXCHANGE: the indexer CP's candidate exchange in the sparse attention's
launch.

Behind the scorer, a decode step under indexer CP launches the exchange
(`select_exchanged_candidates`) and then the attention (`nvfp4_sparse_attention`). One
launch of an extension (`ext_kernels`, ``minimax_m3.gfx1250.pa_exchange``) does both: its
workgroups pick this rank's best blocks of every index head, store them into the owners'
mailboxes, wait for the peers' words, merge them and attend. Same output, bit for bit,
up to 192 rows (past that, `_split_of`). A launch is over when its last store is
answered; the exchange waits for that, this launch attends meanwhile.

It uses `CandidateMailbox` as the exchange does, words, banks and counters, so the ranks
need not agree on anything: a step that it does not take, on any rank, exchanges through
the same mailbox.
"""

import logging

import torch

from atom.model_ops import ext_kernels
from atom.utils import envs

logger = logging.getLogger("atom")

# Rows of a step it takes: where it was measured against today's launches (MI455X TP4,
# requests of 8 rows; faster at every count). Below 40 rows that was behind
# ATOM_M3_QKV_SCORE's launch only, so without that switch they keep today's launches.
# ATOM_M3_CP_PA_EXCHANGE_ROWS moves the upper end up.
ROWS = 40, 128
ROWS_WITH_QKV_SCORE = 8, 128
WORKGROUPS_A_CU = 3  # of the launch: 304 VGPRs and 93 KB of LDS each, 4 waves

_logged: set[str] = set()


def _log_once(kind: str, msg: str, *args) -> None:
    if kind not in _logged:
        _logged.add(kind)
        logger.info("ATOM_M3_CP_PA_EXCHANGE " + msg, *args)


def _split_of(rows: int, device) -> tuple[int, int, int]:
    """(workgroups a row, wave groups, rows a cluster): today's (`fused_reduce_split`), so
    today's bytes. Except where a step past ROWS has more workgroups than fit the GPU at
    once: a row that waits for a place sends its words late, and the peers wait for them.
    It gets two workgroups a row, two rows a cluster. Today has as many a row from 257
    rows on and four below: those steps (MI455X: 193 to 256 rows) merge a row's partial
    results in another order, so their last bits are those of today's launch with two.
    """
    from atom.model_ops.minimax_m3.sparse_attn_nvfp4 import fused_reduce_split

    parts, _, page_groups, cluster_rows = fused_reduce_split(rows, device)
    places = (
        WORKGROUPS_A_CU * torch.cuda.get_device_properties(device).multi_processor_count
    )
    if rows > ROWS[1] and (cluster_rows > 1 or rows * parts > places):
        return 2, 1, 2
    return parts, page_groups, cluster_rows


class ExchangingAttention:
    """A decode step's attention, offered the step's scores before they are exchanged
    (`_cp_index_topk_decode`). True: it launched, and ``output`` is what the attention
    behind the exchange would have given for every row of ``q``. False: nothing was
    launched. The selection is not written anywhere, so a step whose selection has another
    reader is not taken."""

    output = None

    def __init__(
        self, attn, q, caches, decode_md, max_query_len, recorded, quantized_output,
        output_scale,
    ):  # fmt: skip
        """``caches``: K payload, K scale, V payload, V scale. ``recorded``: the step
        belongs to a decode graph (its warmup or its recording); an eager step may have a
        shape no graph has, and its kernel would be built while serving."""
        self.attn, self.q, self.caches = attn, q, caches
        self.decode_md, self.max_query_len = decode_md, max_query_len
        self.recorded = recorded
        self.quantized_output, self.output_scale = quantized_output, output_scale

    def __call__(self, scores, mailbox) -> bool:
        why = self._launch(scores, mailbox)
        if why is not None:
            # once a kind of reason: the counts in it change from step to step
            kind = "".join(c for c in why if not c.isdigit())
            _log_once(kind, "declined, the exchange launch stays: %s", why)
        return why is None

    def _launch(self, scores, mailbox) -> str | None:
        """Launches, or says why not."""
        from atom.model_ops.minimax_m3.index_topk import SCORE_KEY_BITS
        from atom.model_ops.minimax_m3.indexer_candidate_exchange import _CALL_PERIOD
        from atom.model_ops.minimax_m3.sparse_attn_nvfp4 import (
            _pa_placement,
            reads_page_table,
        )

        attn, rows = self.attn, scores.shape[1]
        most = max(ROWS[1], envs.ATOM_M3_CP_PA_EXCHANGE_ROWS)
        if not self.recorded:
            return "an eager step"
        least = (ROWS_WITH_QKV_SCORE if envs.ATOM_M3_QKV_SCORE else ROWS)[0]
        if not least <= rows <= most:
            return f"{rows} rows, it takes {least} to {most}"
        if attn.index_topk_cache_state is not None:
            return "layers without an index top-k of their own reuse the selection"
        # where `_flydsl_attention` runs the merge in the attention, which this replaces
        fp32_scales = (
            self.quantized_output is not None
            and self.output_scale.dtype == torch.float32
        )
        if (
            not reads_page_table()
            or not attn.kv_nvfp4
            or not envs.ATOM_M3_PA_FUSED_REDUCE
            or fp32_scales
        ):
            return (
                "it needs gfx1250's NVFP4 K/V, ATOM_M3_PA_FUSED_REDUCE=1 and no FP32 "
                "output scales"
            )
        # the switch asks for it: a warm-up without it ends here, with its ImportError
        ext = ext_kernels.load("minimax_m3.gfx1250.pa_exchange")
        table, lens = self.decode_md.block_table, self.decode_md.seq_lens
        k_payload, k_scale, v_payload, v_scale = self.caches
        step = (
            self.q[:rows].contiguous(), k_payload, v_payload, k_scale, v_scale, table, lens,
            self.max_query_len, attn.scale, scores, mailbox,
        )  # fmt: skip
        # today's placement of the same rows (`_flydsl_attention`)
        parts, page_groups, cluster_rows = _split_of(rows, self.q.device)
        placement = _pa_placement(rows, 1, self.max_query_len, cluster_rows)
        split = parts, page_groups, placement["xcd_rows"]
        if cluster_rows > 1:
            split += (cluster_rows,)
        # what the launch is written for; it refuses a mailbox of another format
        form = mailbox.BANKS, mailbox.MAX_TOPK, SCORE_KEY_BITS, _CALL_PERIOD.value
        named = {
            "quantized_output": self.quantized_output,
            "output_scale": self.output_scale,
            "init_blocks": attn.init_blocks,
            "local_keep": attn.local_blocks,
        }
        # it builds the launch too: what does not build raises before the "armed" below
        why = ext.pa_exchange_supported(*step, form, split, topk=attn.topk, **named)
        if why is not None:
            return why
        self.output = self.quantized_output
        if self.output is None:
            self.output = torch.empty_like(self.q)
            if rows < self.q.shape[0]:
                self.output[rows:].zero_()
            named["output"] = self.output[:rows]
        _log_once(
            "armed",
            "armed: decode graphs of %d to %d rows exchange in their attention (first: "
            "%d rows, %d workgroups a row, %d wave groups each)",
            least,
            most,
            rows,
            parts,
            page_groups,
        )
        if cluster_rows > 1:
            _log_once(
                "clusters",
                "armed: %d rows with %d workgroups a row, %d rows a cluster",
                rows,
                parts,
                cluster_rows,
            )
        ext.pa_exchange(*step, attn.indexer_cp_rank, split, **named)
        return None
