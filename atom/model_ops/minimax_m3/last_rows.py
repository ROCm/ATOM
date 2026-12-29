# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MiniMax-M3's last layer on the rows of a prefill that are read
(ATOM_MINIMAX_M3_LAST_LAYER_LOGIT_ROWS, ATOM_MINIMAX_M3_LAST_LAYER_RING_ROWS).

A prefill step runs a layer to write its K, V and index keys and to hand its hidden
states on. Behind the last layer only the LM head reads those, on each request's last
row of the step, and on a step that ends no prompt nobody does. A DSpark draft that taps
the layer reads the rows its window keeps as well: with a ring a request
(`DraftWindowStateBuilder`), each request's last ones. So the last layer runs as one op
(`minimax_m3_last_layer`): a prefill step writes the caches of every row, then runs block
selection, attention, o_proj, norm, MoE and the model's final norm on the rows that are
read, or on none.

Without a draft (`logit_rows`) such a row is what a decode step runs: one query at the
end of its request's tokens. It takes the decode path's selection and attention over as
many requests as a decode graph is recorded for (`Context.running_bs`), so a server with
decode graphs has built every kernel this runs. The logits may differ from the every-row
path's. The decode kernels, and the GEMMs of a few rows, sum in another order than a
prefill's. And a decode step scores the blocks with the index query in two E4M3 terms, a
prefill with one: where a request has more blocks than a row selects, the two may take a
different one near the cut.

With a draft (`read_rows`) they are thousands of rows and stay a prefill's, of a recorded
token-graph size: the same kernels as among every row, a selection's picked for the whole
step, in the row tiles whose rows the attention sums together. The final norm's other
output, the residual stream, goes to the draft's capture buffer in place of the drafter's
hook.

The caches hold the same bytes either way. The op is chosen when the model is built
(`conditions`), since torch.compile traces the forward once for prefill and decode.
Inside it every step decides for itself, and a decode step makes the layer's own calls on
every row.
"""

from typing import NamedTuple

import torch

from atom.config import M3_V4G_INDEX_DTYPE, get_current_atom_config
from atom.model_ops.minimax_m3.sparse_attn import (
    SPARSE_BLOCK_SIZE,
    MiniMaxM3SparseMetadata,
    make_sparse_decode_metadata,
    make_sparse_prefill_metadata,
)
from atom.model_ops.minimax_m3.sparse_attn_nvfp4 import (
    prefill_tile_rows,
    reads_page_table,
)
from atom.utils import envs, mark_spliting_op
from atom.utils.forward_context import Context, ForwardContext, get_forward_context
from atom.utils.region_graph import eager_region, region_output


class LayerRows(NamedTuple):
    """The rows of a prefill step the last layer computes behind its cache writes."""

    index: torch.Tensor
    """``[batch]`` int64: the rows. The entries past ``count`` pad the pass to a
    recorded size and repeat the last row."""
    count: int
    metadata: MiniMaxM3SparseMetadata
    """A decode step's of one query a request, a pad's context empty, or a prefill's of
    runs of a request's consecutive rows."""
    count_gpu: torch.Tensor | None = None
    """``[1]`` int32: ``count`` on the device, where the step staged it."""


def _ends_a_prompt(context: Context) -> bool:
    """Whether the LM head runs behind this prefill step (`ModelRunner.forward` returns
    before it on a step that ends no request's prompt)."""
    mode = context.forward_mode
    return mode is None or mode.sync.max_final_requests_across_dp > 0


def logit_rows(
    fwd_ctx: ForwardContext, max_seq_len: int, num_idx_heads: int
) -> LayerRows | None:
    """The rows of this prefill step whose logits are read, as a decode step's; None
    where there are none."""
    context, md = fwd_ctx.context, fwd_ctx.attn_metadata
    if not _ends_a_prompt(context):
        return None
    # The builder pads all three to `running_bs`: zero rows, zero context.
    batch = context.running_bs
    return LayerRows(
        index=(md.cu_seqlens_q[1 : batch + 1] - 1).to(torch.int64),
        count=context.scheduled_bs,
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


def read_rows(fwd_ctx: ForwardContext, num_idx_heads: int) -> LayerRows | None:
    """The rows of this prefill step that go to the draft's rings or to the LM head, as
    a prefill of their runs; None where the step computes every row
    (`AttentionMetaData.read_rows`)."""
    md = fwd_ctx.attn_metadata
    read = md.read_rows
    if read is None:
        return None
    step = md.sparse_attention_metadata
    return LayerRows(
        index=read.index,
        count=read.rows,
        metadata=make_sparse_prefill_metadata(
            cu_seqlens_q=read.cu_seqlens,
            seq_lens=read.seq_lens,
            block_table=step.prefill.block_table.index_select(0, read.requests),
            slot_mapping=step.slot_mapping,
            max_query_len=read.longest,
            max_seq_len=step.max_seq_len,
            num_prefills=read.seq_lens.shape[0],
            num_prefill_tokens=read.rows,
            num_idx_heads=num_idx_heads,
            step_rows=step.prefill.qo_indptr.shape[0],
        ),
        count_gpu=read.count,
    )


def conditions(config, layer, layer_id: int, tapped: bool) -> dict[str, bool]:
    """What the op needs of a deployment and of its last decoder layer, by name: nobody
    but the LM head -- and, for the ``tapped`` op, a draft that keeps rings -- reads the
    layer's rows, every step is a prefill or a decode of this one rank, and the layer
    runs the path the op was written for."""
    from atom.plugin.prepare import is_plugin_mode

    attn = layer.self_attn
    impl = attn.attn.impl
    speculative = config.speculative_config
    # a drafter's taps and Eagle's aux states read every row, a PP stage hands them on, a
    # plugin's host may return them
    if tapped:
        from atom.spec_decode.draft_window import draft_window
        from atom.spec_decode.draft_window_state import READ_TILE

        window = draft_window(config)
        draft = getattr(speculative, "draft_model_hf_config", None)
        taps = getattr(draft, "dspark_target_layer_ids", None) or ()
        readers = {
            "a draft window kept as rings (draft_window_state)": window is not None,
            "a draft tap of this layer": layer_id in taps,
            # Else these rows are summed in another order than among all of the step's:
            # beside other rows, or by the kernels for fewer of them.
            f"attention tiles that divide {READ_TILE} rows": READ_TILE
            % prefill_tile_rows()
            == 0,
            "prefill kernels that serve a ring's rows": window is not None
            and window.ring_tokens
            >= max(
                envs.ATOM_M3_SPARSE_PREFILL_REUSE_MIN_ROWS,
                envs.ATOM_M3_INDEX_SCORE_FLYDSL_MIN_ROWS,
            ),
        }
    else:
        readers = {"no draft model": speculative is None}
    return {
        **readers,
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
    ``final_norm(hidden_states, residual)``, the model's norm behind the layer: the
    normed rows and the residual stream it normed. A ``tapped`` layer computes every row
    until the draft hands its capture buffer over (`take_tap`)."""

    def __init__(self, layer, final_norm, max_seq_len: int, tapped: bool = False):
        self.layer, self.final_norm = layer, final_norm
        self.max_seq_len = max_seq_len
        self.tapped = tapped
        # The draft's capture buffer of this layer, a row a row of the step.
        self.tap: torch.Tensor | None = None
        # Set by a reader that shows up after the model was compiled with the op
        # (`MiniMaxM3Model.compute_every_row`).
        self.every_row = tapped
        self._counts: dict[int, torch.Tensor] = {}

    def take_tap(self, buffer: torch.Tensor) -> None:
        self.tap, self.every_row = buffer, False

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
        every_row = self.every_row or context.is_draft or not context.is_prefill
        if not every_row:
            if context.is_dummy_run:
                # A warmup or a token-graph recording: no metadata, perhaps no cache.
                # The layers before this one ran its full-size kernels.
                return torch.zeros_like(residual)
            if self.tap is None:
                rows = logit_rows(fwd_ctx, self.max_seq_len, attn.num_idx_heads)
            else:
                rows = read_rows(fwd_ctx, attn.num_idx_heads)
                every_row = rows is None
        if every_row:
            hidden_states = attn(
                positions=positions,
                hidden_states=hidden_states,
                hidden_states_scale=hidden_states_scale,
            )
            hidden_states, stream = self.final_norm(
                *self.layer.feed_forward(hidden_states, residual)
            )
            if self.tap is not None and not context.is_draft:
                self.tap[: stream.shape[0]] = stream
            return hidden_states

        attended = attn.attend_rows(positions, hidden_states, hidden_states_scale, rows)
        output = region_output(
            residual.shape, dtype=residual.dtype, device=residual.device
        )
        if rows is None:
            return output
        count = rows.count_gpu
        if count is None:
            count = self._count(rows.count, residual.device)
        with fwd_ctx.use_pass_rows(rows.index.shape[0], count):
            hidden_states, stream = self.final_norm(
                *self.layer.feed_forward(
                    attn.project_output(attended), residual.index_select(0, rows.index)
                )
            )
        index = rows.index[: rows.count]
        if self.tap is not None:
            self.tap.index_copy_(0, index, stream[: rows.count])
        if _ends_a_prompt(context):
            output.index_copy_(0, index, hidden_states[: rows.count])
        return output

    def _count(self, count: int, device) -> torch.Tensor:
        """``count`` on the device, as `Context.scheduled_tokens_gpu`: a decode graph
        passes its MoE one on every step, padded or not."""
        held = self._counts.get(count)
        if held is None:
            held = self._counts[count] = torch.full(
                (1,), count, dtype=torch.int32, device=device
            )
        return held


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
