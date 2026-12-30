# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2025 ATOM Project Contributors

import logging

import torch
import triton
import triton.language as tl
from aiter import topk_select
from aiter.dist.communication_op import tensor_model_parallel_all_gather
from aiter.dist.parallel_state import get_dp_group, get_pcp_group, get_tp_group
from aiter.jit.utils.torch_guard import torch_compile_guard
from aiter.tuned_gemm import tgemm
from torch import nn

from atom.distributed.ulysses_sp import sp_gather_rows, sp_is_enabled
from atom.model_ops import dp_head_picks, lm_head_stream
from atom.model_ops.lm_head_argmax import (
    argmax_tile,
    lm_head_argmax_pack,
    lm_head_draw_pack,
    lm_head_tile_bests,
    lm_head_tile_draws,
    lm_head_winner_ids,
)
from atom.model_ops.utils import atom_parameter
from atom.plugin import is_plugin_mode
from atom.utils import envs
from atom.utils.decorators import mark_trace
from atom.utils.forward_context import ForwardContext, get_forward_context
from atom.utils.tbo.ubatching import mark_dp_sync_point

logger = logging.getLogger("atom")


@triton.jit
def _masked_embedding_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    vocab_start_idx,
    vocab_end_idx,
    stride_w_row,
    stride_out_row,
    N,
    D,
    BLOCK_D: tl.constexpr,
):
    pid_row = tl.program_id(0)
    pid_col = tl.program_id(1)
    if pid_row >= N:
        return

    token_id = tl.load(x_ptr + pid_row)
    in_range = (token_id >= vocab_start_idx) & (token_id < vocab_end_idx)
    local_idx = token_id - vocab_start_idx

    col_start = pid_col * BLOCK_D
    cols = col_start + tl.arange(0, BLOCK_D)
    col_mask = cols < D

    # int64, not `local_idx`'s own int32: the row address wraps at
    # vocab * hidden >= 2^31, silently -- `in_range` tests the id, not the address.
    emb = tl.load(
        weight_ptr + local_idx.to(tl.int64) * stride_w_row + cols,
        mask=in_range & col_mask,
        other=0.0,
    )

    tl.store(out_ptr + pid_row * stride_out_row + cols, emb, mask=col_mask)


def _masked_embedding_launcher(
    x: torch.Tensor,
    weight: torch.Tensor,
    vocab_start_idx: int,
    vocab_end_idx: int,
) -> torch.Tensor:
    N = x.numel()
    D = weight.shape[1]
    BLOCK_D = 1024
    out = torch.empty(N, D, dtype=weight.dtype, device=weight.device)
    grid = (N, triton.cdiv(D, BLOCK_D))
    _masked_embedding_kernel[grid](
        x,
        weight,
        out,
        vocab_start_idx,
        vocab_end_idx,
        weight.stride(0),
        out.stride(0),
        N,
        D,
        BLOCK_D=BLOCK_D,
    )
    return out


def _masked_embedding_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    vocab_start_idx: int,
    vocab_end_idx: int,
) -> torch.Tensor:
    return torch.empty(
        x.numel(),
        weight.shape[1],
        dtype=weight.dtype,
        device=weight.device,
    )


@torch_compile_guard(gen_fake=_masked_embedding_fake)
def masked_embedding(
    x: torch.Tensor,
    weight: torch.Tensor,
    vocab_start_idx: int,
    vocab_end_idx: int,
) -> torch.Tensor:
    return _masked_embedding_launcher(x, weight, vocab_start_idx, vocab_end_idx)


def _replicated_embedding_fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.empty(
        x.numel(),
        weight.shape[1],
        dtype=weight.dtype,
        device=weight.device,
    )


@torch_compile_guard(gen_fake=_replicated_embedding_fake)
def replicated_embedding(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # Keep the lookup opaque to torch.compile: inductor otherwise fuses the
    # embedding gather into the surrounding graph, which corrupts the MTP draft
    # rollout (acceptance collapses ~69%->45%) — the same reason
    # VocabParallelEmbedding routes through the masked_embedding custom op.
    #
    # Route through the masked kernel with the full-table range [0, num_rows) so
    # out-of-range ids never reach a raw gather. Under async scheduling + MTP
    # spec-decode, input_ids can transiently carry the optimistic placeholder
    # token -1 (an unresolved "assumed-accepted" draft/bonus slot, produced in
    # gpu_model_runner and read back via prepare_next_token_ids_padded's backup
    # before the deferred correction lands) — for BOTH the target and the shared
    # draft embedding. A raw F.embedding(-1) reads the row before the table ->
    # random illegal memory access. The masked load returns a zero vector for any
    # out-of-range id: bit-identical to F.embedding for every valid token, and
    # matching vLLM's VocabParallelEmbedding (which masks the same -1 to 0) so the
    # unverified -1 slots — whose output is discarded/corrected by async
    # spec-decode — see the same value native does. No accuracy change.
    return _masked_embedding_launcher(x, weight, 0, weight.shape[0])


class VocabParallelEmbedding(nn.Module):

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        prefix: str = "",
    ):
        super().__init__()
        self.prefix = prefix
        self.tp_rank = get_tp_group().rank_in_group
        self.tp_size = get_tp_group().world_size
        assert num_embeddings % self.tp_size == 0
        self.num_embeddings = num_embeddings
        self.num_embeddings_per_partition = self.num_embeddings // self.tp_size
        self.vocab_start_idx = self.num_embeddings_per_partition * self.tp_rank
        self.vocab_end_idx = self.vocab_start_idx + self.num_embeddings_per_partition
        self.weight = atom_parameter(
            torch.empty(self.num_embeddings_per_partition, embedding_dim),
        )
        self.weight.weight_loader = self.weight_loader
        # ATOM_M3_EMBED_FULL: the whole table on every rank beside the shard (the shard stays the
        # LM head's / the checkpoint's view): the lookup is local, no all-reduce.
        if envs.ATOM_M3_EMBED_FULL and self.tp_size > 1:
            self.register_buffer(
                "full_weight",
                torch.empty(num_embeddings, embedding_dim),
                persistent=False,
            )
        else:
            self.full_weight = None

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param_data = param.data
        shard_size = param_data.size(0)
        start_idx = self.tp_rank * shard_size
        if self.full_weight is not None:
            assert self.full_weight.size() == loaded_weight.size()
            # + 0.0: the all-reduce this replaces adds the other ranks' zeros (-0.0 -> +0.0)
            self.full_weight.copy_(loaded_weight).add_(0.0)
        loaded_weight = loaded_weight.narrow(0, start_idx, shard_size)
        assert param_data.size() == loaded_weight.size()
        param_data.copy_(loaded_weight)

    @mark_trace
    def forward(self, x: torch.Tensor):
        # Torch compile will make logical_and, mask, embedding in a fused triton kernel, but make accuracy issue in MTP.
        if self.full_weight is not None:
            y = replicated_embedding(x, self.full_weight)
        elif self.tp_size > 1:
            y = masked_embedding(
                x, self.weight, self.vocab_start_idx, self.vocab_end_idx
            )
            y = get_tp_group().all_reduce(y, ca_fp8_quant=False)
        else:
            # The masked lookup too, over the whole table: a speculative step
            # can leave the -1 truncation sentinel in `input_ids`, and a raw
            # F.embedding hands it to index_select, whose bounds assert takes
            # the rank down (a Kimi-K3 DP8EP8 decode, attention TP1, DSpark).
            # Only a draft slot can carry it, and verify rejects that draft: an
            # anchor is the last emitted token or a committed id, never the -1.
            y = replicated_embedding(x, self.weight)
        return y


class ReplicatedEmbedding(nn.Module):
    """Full vocab embedding replicated on every TP rank (no sharding).

    Each rank holds the complete ``[num_embeddings, embedding_dim]`` table and
    does a purely local lookup, so the forward needs **no all-reduce** — unlike
    ``VocabParallelEmbedding``, which shards the vocab and must all-reduce the
    masked partial lookups to reconstruct the full vector.

    Trades ``(tp-1)/tp`` of the embedding's memory per rank for one fewer
    collective per embed. Use ONLY where the embedding is independent of any
    sharded ``lm_head`` (e.g. the EAGLE3 draft, whose embed/lm_head are separate
    tensors). Do NOT use for an embedding shared/tied with a TP-sharded lm_head
    or with the target model's sharded embedding.
    """

    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.weight = atom_parameter(
            torch.empty(num_embeddings, embedding_dim),
        )
        self.weight.weight_loader = self.weight_loader

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        # Full (un-sharded) copy: every rank gets the complete table.
        assert param.data.size() == loaded_weight.size(), (
            f"ReplicatedEmbedding expects the full weight "
            f"{tuple(param.data.size())}, got {tuple(loaded_weight.size())}"
        )
        param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor):
        return replicated_embedding(x, self.weight)


def empty_token_ids(hidden: torch.Tensor) -> torch.Tensor:
    """Storage ``compute_argmax_token`` answers into, for a caller holding none.

    Sized off the row axis, so a V4 draft's ``[N, hc, dim]`` works as well as a
    plain ``[N, dim]``.
    """
    return torch.empty(hidden.shape[0], dtype=torch.int32, device=hidden.device)


def dp_shards_vocab(tp_size: int, num_embeddings: int) -> bool:
    """A DP-sharded `ATOM_DP_LM_HEAD_MODE` is on, the head is pure DP (TP 1),
    and the vocab splits evenly over a DP group of more than one rank."""
    if envs.ATOM_DP_LM_HEAD_MODE not in ("allgather", "all2all", "argmax"):
        return False
    if tp_size != 1:
        return False
    world = get_dp_group().world_size
    return world > 1 and num_embeddings % world == 0


class ParallelLMHead(VocabParallelEmbedding):
    # the model's logits are this head of its final rows, so a decode verify
    # may take its argmax ids instead (``verify_head``); a head whose logits
    # are not (more than this projection) says False
    logits_are_head = True
    # the TP ranks' gathered bests to ids in one launch (`argmax_of_logits`)
    one_launch_winner = False

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        bias: bool = False,
        **kwargs,
    ):
        super().__init__(num_embeddings, embedding_dim)
        if bias:
            self.bias = atom_parameter(
                torch.empty(self.num_embeddings_per_partition),
            )
            self.bias.weight_loader = self.weight_loader
        else:
            self.register_parameter("bias", None)
        # Static, read on every forward (`_can_use_dp_sharded_head`).
        self.dp_shards_vocab = not is_plugin_mode() and dp_shards_vocab(
            self.tp_size, self.num_embeddings
        )
        if self.tp_size > 1:
            self._arm_tp_picks()

    def _arm_tp_picks(self) -> None:
        """The switches of the TP picks (`argmax_of_logits`), each logged where
        it is on."""
        self.one_launch_winner = envs.ATOM_LM_HEAD_ONE_LAUNCH_WINNER
        columns = self.num_embeddings_per_partition
        if envs.ATOM_LM_HEAD_ARGMAX_TILE:
            tile = argmax_tile(columns)
            logger.info(
                "ATOM_LM_HEAD_ARGMAX_TILE armed: a row's %d logits in %d tile(s) "
                "of %d, %s",
                columns,
                triton.cdiv(columns, tile),
                tile,
                "side by side" if self.one_launch_winner else "one after another",
            )
        if self.one_launch_winner:
            logger.info(
                "ATOM_LM_HEAD_ONE_LAUNCH_WINNER armed: the bests of %d ranks to "
                "token ids in one launch",
                self.tp_size,
            )

    def forward(self, x: torch.Tensor):
        if not is_plugin_mode():
            forward_context: ForwardContext = get_forward_context()
            context = forward_context.context
            attn_metadata = forward_context.attn_metadata
            if context.is_prefill and not context.is_draft:
                if attn_metadata.is_mixed:
                    x = x[attn_metadata.sampled_token_indices].contiguous()
                else:
                    # The scheduled requests' last tokens; a rank with none
                    # takes one padding row, so nothing below gets an empty batch.
                    bs = context.scheduled_bs
                    cu = attn_metadata.cu_seqlens_q
                    last_indices = cu[1 : bs + 1] - 1 if bs else cu[:1]
                    # Under Ulysses SP, x is this rank's token shard.
                    x = sp_gather_rows(x, last_indices)
            if self._can_use_dp_sharded_head(context):
                return self._dp_sharded_logits(x, envs.ATOM_DP_LM_HEAD_MODE)
            if sp_is_enabled() and not self.num_embeddings % get_pcp_group().world_size:
                return self._sp_sharded_logits(x)
        return self.gather_logits(self.local_logits(x))

    def compute_argmax_token(
        self, x: torch.Tensor, *, out: torch.Tensor
    ) -> torch.Tensor:
        """Greedy argmax token over the (TP-sharded) vocab — fills ``out`` with
        ``[N]`` token ids WITHOUT all-gathering the full ``[N, vocab]`` logits.

        ``out`` is required: the storage belongs to whoever knows its lifetime,
        and the draft loop's is a CUDA-graph buffer whose address a capture
        baked. ``empty_token_ids`` makes one for a caller with none.

        int32, the engine's token dtype everywhere else -- ``argmax``'s int64 is
        torch's convention, not a consumer's, so the vLLM/SGLang bridges widen
        at their own boundary.

        For greedy speculative drafting only the argmax is needed, so each rank
        reduces its own vocab shard to ``(max_val, global_idx)`` and we all-gather
        just those ``[N, 2]`` (tp small) instead of the O(vocab) logits.

        On the TP path the GEMM is unchanged, so this is bitwise-identical to a
        full-logits ``argmax`` -- the values compared are the same bf16 logits
        (fp32-packed exactly), and tie-breaking matches the lowest global index
        (``torch.max`` picks the lowest local index, ``argmax`` over ranks the
        lowest rank == lowest vocab range). The DP path (``ATOM_DP_DRAFT_ARGMAX``,
        via ``_dp_sharded_logits(mode="argmax")``) reshapes the GEMM ([M, V] ->
        [dp*M, V/dp]), which ``tgemm`` may tile differently, so its logits are not
        bitwise-identical to the replicated ones and a near-tie can flip. The pick
        itself is still exact over whatever logits it is given; only the GEMM's
        rounding differs.
        """
        assert (
            out.shape == x.shape[:-1]
        ), f"argmax out has shape {tuple(out.shape)}, expected {tuple(x.shape[:-1])}"
        assert (
            out.dtype == torch.int32 and out.device == x.device
        ), "argmax out must be an int32 tensor on the input device"
        # Pure-DP draft: shard the vocab across the DP group instead of a
        # replicated full-vocab GEMM. Skip plugin mode -- its caller decides the
        # collective count per chunk (a mismatch would deadlock DP) -- and skip
        # the context lookup entirely when the env is off.
        if (
            envs.ATOM_DP_DRAFT_ARGMAX
            and not is_plugin_mode()
            and self._can_use_dp_sharded_argmax(get_forward_context().context)
        ):
            return out.copy_(self._dp_sharded_logits(x, "argmax"))
        return self.argmax_of_logits(self.local_logits(x), out=out)

    def local_logits(self, x: torch.Tensor, out: torch.Tensor | None = None):
        """``x``'s logits over this rank's vocab shard [N, vocab/tp] (into
        ``out`` where given). Decode / verify rows on gfx1250: one TDM-streamed
        launch (the narrow head at M <= 8, the wide full-vocabulary head of a DP
        decode rank), bit-identical to ``tgemm.mm`` where it serves
        (``lm_head_stream``)."""
        if out is None:
            logits = lm_head_stream.mm(x, self.weight, self.bias)
            if logits is not None:
                return logits
        return tgemm.mm(x, self.weight, self.bias, out=out)

    def argmax_of_logits(self, logits: torch.Tensor, *, out: torch.Tensor, draw=None):
        """``compute_argmax_token`` from this rank's logits [N, vocab/tp] (its
        vocab shard's, the TP path's) -> ``out``; ``draw``
        (``verify_ids.HeadDraw``): its drawing rows' draws instead, the same on
        every rank."""
        if self.one_launch_winner:
            return self._ranks_winner(logits, out, draw)
        if draw is not None:
            packed = lm_head_draw_pack(
                logits, self.vocab_start_idx, draw, self.num_embeddings
            )
            return out.copy_(self._best_of_ranks(packed))
        if self.tp_size <= 1:
            # `output_idx=out` rather than a returned tensor: a draft pass is
            # recorded, and a capture bakes the address the answer lands at.
            # `tie="low"` keeps the lowest-index pick promised above; `logits`
            # stays bf16, since the reduction widens as it reads.
            topk_select(logits, 1, tie="low", output_idx=out.view(-1, 1))
            return out
        # Pack (val, idx) as fp32 — idx < 2^24 is exact — and all-gather only the
        # per-rank reductions ([N, 2]) instead of the full logits.
        packed = lm_head_argmax_pack(logits, self.vocab_start_idx)
        return out.copy_(self._best_of_ranks(packed))

    def _best_of_ranks(self, packed: torch.Tensor) -> torch.Tensor:
        """The ids [N] (fp32) of the ranks' packed bests [N, 2] (value, id)."""
        if self.tp_size <= 1:
            return packed[:, 1]
        # Custom, like the logits path above: `graph_capture()` arms only that
        # one, and a draft pass records this. The RCCL path is what made the
        # head un-capturable on HIP at TP > 1.
        use_custom = envs.ATOM_USE_CUSTOM_ALL_GATHER
        gathered = get_tp_group().all_gather(packed, dim=0, use_custom=use_custom)
        gathered = gathered.view(self.tp_size, -1, 2)
        winner = gathered[:, :, 0].argmax(dim=0)  # [N] winning rank (ties -> lowest)
        return gathered[:, :, 1].gather(0, winner.unsqueeze(0)).squeeze(0)

    def _ranks_winner(self, logits: torch.Tensor, out: torch.Tensor, draw):
        """``argmax_of_logits`` with one launch after the all-gather, which picks
        each row over every rank's tiles and writes ``out``: the same ids."""
        if draw is None:
            bests = lm_head_tile_bests(logits, self.vocab_start_idx)
        else:
            bests = lm_head_tile_draws(
                logits, self.vocab_start_idx, draw, self.num_embeddings
            )
        use_custom = envs.ATOM_USE_CUSTOM_ALL_GATHER
        gathered = get_tp_group().all_gather(bests, dim=0, use_custom=use_custom)
        ids = out if out.is_contiguous() else empty_token_ids(logits)
        lm_head_winner_ids(gathered, ids)
        return out if ids is out else out.copy_(ids)

    def gather_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """The full logits from this rank's [N, vocab/tp] (``forward``'s TP
        path: one all-gather)."""
        if self.tp_size <= 1:
            return logits
        use_custom = envs.ATOM_USE_CUSTOM_ALL_GATHER
        return tensor_model_parallel_all_gather(logits, use_custom=use_custom)

    def _vocab_shard_logits(
        self, x: torch.Tensor, rank: int, world: int
    ) -> torch.Tensor:
        """``x``'s logits over the ``rank``-th of ``world`` equal vocab slices of
        a replicated head."""
        vshard = self.num_embeddings // world
        vocab = slice(rank * vshard, (rank + 1) * vshard)
        bias = None if self.bias is None else self.bias[vocab]
        weight = self.weight[vocab]
        if bias is None:
            # the TDM-streamed head where it serves this slice (`lm_head_stream`):
            # tgemm.mm's bytes
            logits = lm_head_stream.mm(x, weight)
            if logits is not None:
                return logits
        return tgemm.mm(x, weight, bias)

    @staticmethod
    def payload_fits_row(x: torch.Tensor, payload: torch.Tensor) -> bool:
        """Whether ``payload``'s bytes fit in one row of ``x``, the extra row
        `_dp_gathered_shard_logits` carries it in."""
        return payload.numel() * payload.element_size() <= (
            x.shape[1] * x.element_size()
        )

    def _dp_gathered_shard_logits(
        self,
        x: torch.Tensor,
        dp_group,
        *,
        pad: int = 0,
        payload: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Every DP rank's rows over this rank's vocab slice: all-gather ``x``
        ``[rows, dim]`` over ``dp_group`` (every rank the same ``rows``) and
        project the ``[dp * rows, dim]`` rank-major result onto the slice ->
        ``[dp * rows, V / dp]``.

        ``pad`` zero rows are appended to the GEMM's ``M`` and dropped from its
        output: the pad `dp_vocab_shard_pad.shard_gemm_pad` measured to keep
        the slice bit-identical to the replicated head's.

        ``payload`` (at most one row's bytes, `payload_fits_row`) rides the
        same collective as one extra row, copied as raw bytes so no value of
        it is ever read as a (possibly NaN) float; every rank's comes back as
        ``[dp, *payload.shape]``, else None.
        """
        world, rank = dp_group.world_size, dp_group.rank_in_group
        use_custom = envs.ATOM_USE_CUSTOM_ALL_GATHER
        rows, dim = x.shape
        payloads = None
        if payload is None:
            # [rows, dim] -> [dp * rows, dim] (rank-major concat).
            gathered = dp_group.all_gather(x.contiguous(), dim=0, use_custom=use_custom)
            if pad:
                gathered = torch.cat([gathered, gathered.new_zeros(pad, dim)])
        else:
            payload_bytes = payload.contiguous().reshape(-1).view(torch.uint8)
            nbytes = payload_bytes.numel()
            send = x.new_zeros(rows + 1, dim)
            send[:rows].copy_(x)
            send[rows].view(torch.uint8)[:nbytes].copy_(payload_bytes)
            sent = dp_group.all_gather(send, dim=0, use_custom=use_custom)
            sent = sent.view(world, rows + 1, dim)
            payloads = (
                sent[:, rows]
                .contiguous()
                .view(torch.uint8)[:, :nbytes]
                .contiguous()
                .view(payload.dtype)
                .reshape(world, *payload.shape)
            )
            gathered = x.new_empty(world * rows + pad, dim)
            gathered[world * rows :].zero_()
            gathered[: world * rows].view(world, rows, dim).copy_(sent[:, :rows])
        logits = self._vocab_shard_logits(gathered, rank, world)
        if pad:
            logits = logits[: world * rows]
        return logits, payloads

    def _sp_sharded_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Every Ulysses SP rank (TP1) holds the same rows here: project them
        onto this rank's vocab slice and gather the slices, rather than have
        every rank read the whole LM head."""
        group = get_pcp_group()
        shard = self._vocab_shard_logits(x, group.rank_in_group, group.world_size)
        return group.device_communicator.all_gather(shard, -1)

    # ------------------------------------------------------------------
    # Pure-DP sharded LM head (config ② all-gather / ③ all-to-all, or greedy ids
    # under ATOM_DP_LM_HEAD_MODE=argmax).
    #
    # Precondition (checked by `_can_use_dp_sharded_head`): the model TP group is size 1
    # (pure DP) and the DP group is size > 1. The lm_head weight is currently
    # replicated on every DP rank, so each rank slices out its own vocab shard
    # `weight[dp_rank*V/dp : (dp_rank+1)*V/dp]` at runtime — no weight-loader
    # change needed for this prototype (the full weight still costs VRAM; a real
    # rollout should shard it at load time).
    # ------------------------------------------------------------------
    def _can_use_dp_sharded_head(self, context) -> bool:
        """Whether this step may run the DP-sharded LM head (pure-DP decode only).

        Every DP rank must reach the SAME verdict from globally-synced state, or
        the fixed-size collective in `_dp_sharded_logits` deadlocks. The exchange
        (all-gather, all2all or greedy ids) is ATOM_DP_LM_HEAD_MODE's there.

        `is_prefill` below is per-rank, which is safe only because
        `running_tokens_are_unified` is the DP-reduced form of the same
        question: a prefilling peer drives it False on every rank, so no rank
        can answer True here while another answers False.
        """
        if not self.dp_shards_vocab:
            return False
        # Per-step: all ranks at one height. `is_draft` is its own question,
        # not shorthand for the flag below -- a drafter states uniformity per
        # pass, so a draft arrives with either answer. Prefill is excluded
        # because x is sliced to 1 row/seq, mismatching the pad target.
        if (
            context is None
            or getattr(context, "is_draft", False)
            or getattr(context, "is_prefill", False)
            or not getattr(context, "running_tokens_are_unified", False)
        ):
            return False
        # The shard's GEMM runs dp x running_tokens rows and its exchange moves
        # dp x running_tokens x V/dp logits, both at the padded height of the
        # busiest rank; the replicated head runs this rank's running_tokens rows
        # over the whole vocab, a weight read that does not grow with the height.
        # Past ATOM_DP_LM_HEAD_SHARD_MAX_ROWS (0: no bound) the replicated head is
        # the cheaper of the two. `running_tokens` is DP-agreed here
        # (`running_tokens_are_unified`), so every rank answers alike.
        bound = envs.ATOM_DP_LM_HEAD_SHARD_MAX_ROWS
        if bound > 0 and int(context.running_tokens) > bound:
            return False
        return get_forward_context().dp_metadata is not None

    @staticmethod
    def _a2a_exchange(logits_shard: torch.Tensor, dp_group) -> torch.Tensor:
        """The all2all mode's exchange: every rank's rows of this rank's vocab
        shard out, this rank's rows of every shard in (source major)."""
        logits_shard = logits_shard.contiguous()
        recv = torch.empty_like(logits_shard)
        torch.distributed.all_to_all_single(
            recv.view(-1), logits_shard.view(-1), group=dp_group.device_group
        )
        return recv

    def dp_greedy_row_ids(
        self, x: torch.Tensor, exchange: bool = False
    ) -> torch.Tensor | None:
        """``topk_select(self(x), 1, tie="low")`` ids, int32 ``[rows]``, of a
        decode the all2all DP-sharded head serves; None on any other step (the
        caller takes ``self(x)``). The same collectives as ``self(x)``, so a
        rank may take either on its own: only what is read after the
        all_to_all differs (`dp_head_picks`).

        ``exchange``: the step's DP sync found every rank voting for the picks
        exchange (`ATOM_DP_LM_HEAD_PICKS_EXCHANGE`), so every rank is here and
        the group all-gathers each shard's per-row picks in place of the
        logits all_to_all; the same ids."""
        if (
            is_plugin_mode()
            or envs.ATOM_DP_LM_HEAD_MODE != "all2all"
            or not self._can_use_dp_sharded_head(get_forward_context().context)
        ):
            return None
        return self._dp_sharded_logits(
            x, "picks" if exchange else "all2all", row_ids=True
        )

    def _dp_sharded_logits(
        self, x: torch.Tensor, mode: str, row_ids: bool = False
    ) -> torch.Tensor:
        """This rank's own rows out of a DP-vocab-sharded lm_head.

        Shared front half: pad x to the DP-agreed ``running_tokens``, all-gather
        hidden across DP (fixed-size, identical on all ranks), and project onto
        this rank's vocab slice. ``mode`` then picks the exchange:

        - ``"argmax"``: reduce each shard to a packed ``(max, global_id)`` and
          all-gather only ``[Σrows, 2]``, then pick the winner -> ``[local_rows]``
          ids, still packed as fp32 (drafting, or the decode head under
          ``ATOM_DP_LM_HEAD_MODE=argmax``; the caller narrows into its own).
        - ``"all2all"`` / ``"allgather"``: exchange full-vocab logits ->
          ``[local_rows, vocab]`` (the decode head); ``"all2all"`` with
          ``row_ids``: each row's greedy pick instead, int32 ``[local_rows]``
          (`dp_greedy_row_ids`).
        - ``"picks"``: reduce the shard to each row's ``(value, global id)``
          (`dp_head_picks.shard_best`), all-gather those ``[dp x Σrows, 2]``
          and pick each own row over the shards -> int32 ``[local_rows]``, the
          ids ``"all2all"`` with ``row_ids`` gives; only on a step whose every
          rank voted for it (`dp_greedy_row_ids`).

        Every mode records the DP sync point right after its last collective
        (`mark_dp_sync_point`): the next step's DP metadata gather, on a
        communicator of its own, waits for it on the GPU, so it never runs
        beside these collectives, and the copies and picks that follow them
        here do not hold it back.
        """
        dp_group = get_dp_group()
        dp_size = dp_group.world_size
        dp_rank = dp_group.rank_in_group
        vshard = self.num_embeddings // dp_size
        use_custom = envs.ATOM_USE_CUSTOM_ALL_GATHER

        local_rows = x.shape[0]
        max_rows = int(get_forward_context().context.running_tokens)
        # running_tokens is the padded height, so local_rows <= max_rows always;
        # a loud tripwire beats a silent DP-wide hang on a size mismatch.
        assert local_rows <= max_rows, (
            f"DP sharded head: local_rows={local_rows} > running_tokens={max_rows}; "
            "hidden height exceeds the DP-uniform gather bucket."
        )
        if local_rows < max_rows:
            x = torch.cat([x, x.new_zeros(max_rows - local_rows, x.shape[1])], dim=0)

        # [dp_size * max_rows, V/dp]
        logits_shard, _ = self._dp_gathered_shard_logits(x, dp_group)
        start = dp_rank * max_rows

        if mode == "picks":
            # Each row's pick over this shard; exchange only [Σrows, 2] a rank.
            packed = dp_head_picks.shard_best(
                logits_shard.contiguous(), dp_rank * vshard
            )
            gathered = dp_group.all_gather(packed, dim=0, use_custom=use_custom)
            mark_dp_sync_point()
            return dp_head_picks.source_winner(
                gathered.contiguous(), dp_size, dp_size * max_rows, start, local_rows
            )

        if mode == "argmax":
            # Reduce each shard to (max, global_id); exchange only [Σrows, 2].
            packed = lm_head_argmax_pack(logits_shard, dp_rank * vshard)
            gathered_packed = dp_group.all_gather(
                packed, dim=0, use_custom=use_custom
            ).view(dp_size, dp_size * max_rows, 2)
            mark_dp_sync_point()
            winner = gathered_packed[:, :, 0].argmax(dim=0)  # [Σrows] winning shard
            token = gathered_packed[:, :, 1].gather(0, winner.unsqueeze(0)).squeeze(0)
            return token[start : start + local_rows]  # keep own rows

        if mode == "all2all":
            # Send each destination rank only the rows it owns; receive this
            # rank's rows on every peer's vocab shard.
            recv = self._a2a_exchange(logits_shard, dp_group)
            mark_dp_sync_point()
            if row_ids:
                # each row's greedy pick off the receive itself (`dp_head_picks`)
                return dp_head_picks.row_ids(recv, dp_size, max_rows, local_rows)
            # recv is source-major [dp_size, max_rows, vshard]; the sampler wants
            # the vocab shards along dim 1. That (dp <-> rows) swap is
            # non-contiguous, so the reshape copies -- slice to the real rows
            # first so the copy only touches local_rows, not the padded tail.
            return (
                recv.view(dp_size, max_rows, vshard)[:, :local_rows, :]
                .permute(1, 0, 2)
                .reshape(local_rows, dp_size * vshard)
            )

        # "allgather": materialise the full vocab on every rank, keep own rows.
        global_logits = dp_group.all_gather(
            logits_shard, dim=1, use_custom=use_custom
        )  # [Σrows, V]
        mark_dp_sync_point()
        return global_logits[start : start + local_rows].contiguous()

    # Draft greedy argmax reuses `_dp_sharded_logits(mode="argmax")`: a draft's
    # replicated [N, V] GEMM is weight-read bound at the tiny draft M, so sharding
    # the vocab ([H, V/dp]) and exchanging only the packed [N, 2] argmax pays.
    def _can_use_dp_sharded_argmax(self, context) -> bool:
        """Whether a draft step may run the DP-sharded argmax.

        Total predicate -- returns False, never raises, outside a DP-reduced
        rectangular pure-DP draft. Every DP rank must reach the same verdict, so
        every gated value is DP-agreed: `running_tokens_are_unified` marks a
        rectangular draft, `running_tokens` is bounded past
        ATOM_DP_DRAFT_ARGMAX_MAX_ROWS (the gather outgrows the weight-read win),
        and `dp_metadata is not None` is the proof `running_tokens` was actually
        reduced across DP -- absent under SGLang dp-attention (where aiter's DP
        group is >1 but ATOM's data_parallel_size is 1) and single-GPU. That
        check also gates the raising `get_dp_group()`: dp_metadata is built via
        the DP group, so its presence means the group exists.
        """
        if not envs.ATOM_DP_DRAFT_ARGMAX or is_plugin_mode() or self.tp_size != 1:
            return False
        fc = get_forward_context()
        if (
            context is None
            or fc.dp_metadata is None
            or not getattr(context, "is_draft", False)
            or getattr(context, "is_prefill", False)
            or not getattr(context, "running_tokens_are_unified", False)
            or int(context.running_tokens) > envs.ATOM_DP_DRAFT_ARGMAX_MAX_ROWS
        ):
            return False
        dp_group = get_dp_group()
        return (
            dp_group.world_size > 1 and self.num_embeddings % dp_group.world_size == 0
        )
