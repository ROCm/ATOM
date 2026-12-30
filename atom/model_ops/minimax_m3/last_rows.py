# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MiniMax-M3's last layer on the rows a prefill's LM head reads
(ATOM_MINIMAX_M3_LAST_LAYER_LOGIT_ROWS).

A prefill step runs a layer to write its K, V and index keys and to hand its hidden
states on. Behind the last layer only the LM head reads those, on each request's last
row of the step, and on a step that ends no prompt nobody does. So the last layer runs
as one op (`minimax_m3_last_layer`): a prefill step writes the caches of every row, then
runs block selection, attention, o_proj, norm, MoE and the model's final norm on the
rows the head reads, or on none.

Such a row is what a decode step runs: one query at the end of its request's tokens. It
takes the decode path's selection and attention over as many requests as a decode graph
is recorded for (`Context.running_bs`), so a server with decode graphs has built every
kernel this runs. The caches hold the same bytes; the logits may differ from the
every-row path's. The decode kernels, and the GEMMs of a few rows, sum in another order
than a prefill's. And a decode step scores the blocks with the index query in two E4M3
terms, a prefill with one: where a request has more blocks than a row selects, the two
may take a different one near the cut.

The op is chosen when the model is built (`conditions`), since torch.compile traces the
forward once for prefill and decode. Inside it every step decides for itself, and a
decode step makes the layer's own calls on every row.
"""

from typing import NamedTuple

import torch

from atom.config import M3_V4G_INDEX_DTYPE, get_current_atom_config
from atom.model_ops.minimax_m3.sparse_attn import (
    SPARSE_BLOCK_SIZE,
    MiniMaxM3SparseMetadata,
    make_sparse_decode_metadata,
)
from atom.model_ops.minimax_m3.sparse_attn_nvfp4 import reads_page_table
from atom.utils import envs, mark_spliting_op
from atom.utils.forward_context import ForwardContext, get_forward_context
from atom.utils.region_graph import eager_region, region_output


class LogitRows(NamedTuple):
    """The rows of a prefill step the LM head reads, as a decode step's."""

    index: torch.Tensor
    """``[running_bs]`` int64: each request's last row of the step. The entries past
    ``requests`` pad to a recorded decode batch and repeat the last row."""
    requests: int
    metadata: MiniMaxM3SparseMetadata
    """Decode metadata of one query a request, a pad's context empty."""


def logit_rows(
    fwd_ctx: ForwardContext, max_seq_len: int, num_idx_heads: int
) -> LogitRows | None:
    """The rows of this prefill step whose logits are read; None where it ends no
    request's prompt (`ModelRunner.forward` then returns before the head)."""
    context, md = fwd_ctx.context, fwd_ctx.attn_metadata
    mode = context.forward_mode
    if mode is not None and mode.sync.max_final_requests_across_dp == 0:
        return None
    # The builder pads all three to `running_bs`: zero rows, zero context.
    batch = context.running_bs
    return LogitRows(
        index=(md.cu_seqlens_q[1 : batch + 1] - 1).to(torch.int64),
        requests=context.scheduled_bs,
        metadata=make_sparse_decode_metadata(
            seq_lens=md.context_lens[:batch],
            block_table=md.block_tables[:batch],
            slot_mapping=md.slot_mapping,
            # a decode graph's bound, which sizes its selection kernels
            max_seq_len=max_seq_len,
            num_idx_heads=num_idx_heads,
            qkv_chain=False,
        ),
    )


def conditions(config, layer) -> dict[str, bool]:
    """What the op needs of a deployment and of its last decoder layer, by name: nobody
    but the LM head reads the layer's rows, every step is a prefill or a decode of this
    one rank, and the layer runs the path the op was written for."""
    from atom.plugin.prepare import is_plugin_mode

    attn = layer.self_attn
    impl = attn.attn.impl
    return {
        # a drafter's taps and Eagle's aux states read every row, a PP stage hands
        # them on, a plugin's host may return them
        "no draft model": config.speculative_config is None,
        "no PP": config.pipeline_parallel_size == 1,
        "no plugin host": not is_plugin_mode(),
        "no per-layer dump": not (
            envs.ATOM_FWD_DUMP_DIR or envs.ATOM_M3_DUMP_PREFILL_TOPK
        ),
        "TP 1": config.tensor_parallel_size == 1,
        "no DP": config.parallel_config.data_parallel_size == 1
        and not config.enable_dp_attention,
        "no EP or EPLB": not (
            config.enable_expert_parallel or config.eplb_enable or config.fake_eplb
        ),
        "no PCP, SP or DCP": config.prefill_context_parallel_size == 1
        and config.sequence_parallel_size == 1
        and config.decode_context_parallel_size == 1
        and config.index_cache_shards == 1,
        "no TBO": not (config.enable_tbo or config.enable_tbo_decode),
        "no mixed batches": not config.enable_mixed_prefill_decode,
        "no RapidServe": not config.enable_rapidserve,
        "MoE layer that selects its own blocks": layer.is_moe_layer
        and getattr(attn, "is_indexed_sparse_attention", False)
        and not attn.skip_index_topk,
        "generic layer path": not layer.tp1
        and layer.launch_a_seam is None
        and layer.dense_seam is None
        and layer.prev_tp_small_block is None
        and not attn.attn.per_token_fp8_out,
        "NVFP4 K/V on gfx1250": getattr(impl, "kv_format", "") == "nvfp4"
        and reads_page_table(),
        f"{M3_V4G_INDEX_DTYPE} index": getattr(impl, "index_cache_dtype", None)
        == M3_V4G_INDEX_DTYPE,
        "128-token KV blocks": config.kv_cache_block_size == SPARSE_BLOCK_SIZE,
    }


class LastLayer:
    """What the op runs: the last decoder layer behind its input norm, and
    ``final_norm(hidden_states, residual)``, the model's norm behind the layer."""

    def __init__(self, layer, final_norm, max_seq_len: int) -> None:
        self.layer, self.final_norm = layer, final_norm
        self.max_seq_len = max_seq_len
        # Set by a reader that shows up after the model was compiled with the op
        # (`MiniMaxM3Model.compute_every_row`).
        self.every_row = False
        self._counts: dict[int, torch.Tensor] = {}

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor | None,
        residual: torch.Tensor,
    ) -> torch.Tensor:
        fwd_ctx = get_forward_context()
        context = fwd_ctx.context
        attn = self.layer.self_attn
        if self.every_row or context.is_draft or not context.is_prefill:
            hidden_states = attn(
                positions=positions,
                hidden_states=hidden_states,
                hidden_states_scale=hidden_states_scale,
            )
            return self.final_norm(*self.layer.feed_forward(hidden_states, residual))
        if context.is_dummy_run:
            # A warmup or a token-graph recording: no metadata, perhaps no cache. The
            # layers before this one ran its full-size kernels.
            return torch.zeros_like(residual)

        rows = logit_rows(fwd_ctx, self.max_seq_len, attn.num_idx_heads)
        attended = attn.attend_rows(positions, hidden_states, hidden_states_scale, rows)
        output = region_output(
            residual.shape, dtype=residual.dtype, device=residual.device
        )
        if rows is None:
            return output
        batch, requests = rows.index.shape[0], rows.requests
        with fwd_ctx.use_pass_rows(batch, self._count(requests, residual.device)):
            hidden_states = self.final_norm(
                *self.layer.feed_forward(
                    attn.project_output(attended), residual.index_select(0, rows.index)
                )
            )
        output.index_copy_(0, rows.index[:requests], hidden_states[:requests])
        return output

    def _count(self, requests: int, device) -> torch.Tensor:
        """``requests`` on the device, as `Context.scheduled_tokens_gpu`: a decode graph
        passes its MoE one on every step, padded or not."""
        count = self._counts.get(requests)
        if count is None:
            count = self._counts[requests] = torch.full(
                (1,), requests, dtype=torch.int32, device=device
            )
        return count


def _last_layer_fake(
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    hidden_states_scale: torch.Tensor | None,
    residual: torch.Tensor,
    name: str,
) -> torch.Tensor:
    return torch.empty_like(residual)


@mark_spliting_op(is_custom=True, gen_fake=_last_layer_fake, mutates_args=[])
@eager_region()
def minimax_m3_last_layer(
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    hidden_states_scale: torch.Tensor | None,
    residual: torch.Tensor,
    name: str,
) -> torch.Tensor:
    """The last decoder layer behind its input norm and the model's final norm
    (the `LastLayer` registered as ``name``): the normed hidden states, on a prefill
    valid in the rows the LM head reads and unwritten elsewhere. ``hidden_states`` and
    ``hidden_states_scale`` are the QKV projection's input."""
    last = get_current_atom_config().compilation_config.static_forward_context[name]
    return last.forward(positions, hidden_states, hidden_states_scale, residual)
