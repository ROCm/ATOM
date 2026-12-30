# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2025 ATOM Project Contributors

import torch
import triton
import triton.language as tl
from aiter import topk_select
from aiter.dist.communication_op import tensor_model_parallel_all_gather
from aiter.dist.parallel_state import get_dp_group, get_pcp_group, get_tp_group
from aiter.jit.utils.torch_guard import torch_compile_guard
from aiter.tuned_gemm import tgemm
from torch import nn

from atom.config import get_current_atom_config
from atom.distributed.pcp_utils import get_pcp_world_size
from atom.distributed.ulysses_sp import sp_gather_rows, sp_is_enabled
from atom.model_engine.capabilities import dp_lockstep
from atom.model_ops.lm_head_argmax import (
    argmax_gather,
    lm_head_argmax_pack,
    lm_head_sample_pack,
)
from atom.model_ops.utils import atom_parameter
from atom.model_ops.vocab_topk import local_topk, merge_gathered_topk
from atom.plugin import is_plugin_mode
from atom.utils import envs
from atom.utils.decorators import mark_trace
from atom.utils.forward_context import ForwardContext, get_forward_context

# Past this many logits an unsharded head's `topk_select` (two radix passes)
# outruns `vocab_topk`'s per-tile selection (gfx950).
_VOCAB_TOPK_TP1_MAX = 1 << 24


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

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param_data = param.data
        shard_size = param_data.size(0)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(0, start_idx, shard_size)
        assert param_data.size() == loaded_weight.size()
        param_data.copy_(loaded_weight)

    @mark_trace
    def forward(self, x: torch.Tensor):
        # Torch compile will make logical_and, mask, embedding in a fused triton kernel, but make accuracy issue in MTP.
        if self.tp_size > 1:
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


# Logits modes whose DP-sharded decode head competes with the replicated GEMM
# and so carries a token bound. "argmax" is never bounded: its sampler takes
# the sharded head's ids, which the replicated path does not produce.
DP_LM_HEAD_BOUNDED_MODES = ("all2all", "allgather")

# Tokens per rank the warmup calibration (`calibrate_dp_head`) times, cut at
# the largest decode a rank can schedule. Dense (steps of 8) up to 96, where
# the crossovers of DeepSeek-V4.1 DEP8 on MI355X lie (allgather 16-24; all2all
# 48-96, depending on the GEMM build).
DP_LM_HEAD_CALIBRATION_LADDER = (
    (1, 2, 4, 8, 12, 16) + tuple(range(24, 97, 8)) + (128, 160, 192, 256)
)


def dp_lm_head_ladder(max_tokens: int) -> list[int]:
    """The calibration's token counts for a rank whose largest decode is
    ``max_tokens``: the ladder below it, then ``max_tokens`` itself when it is
    within the ladder (a larger step can never occur, so it ends the ladder)."""
    cap = max(1, int(max_tokens))
    ladder = [m for m in DP_LM_HEAD_CALIBRATION_LADDER if m < cap]
    if cap <= DP_LM_HEAD_CALIBRATION_LADDER[-1]:
        ladder.append(cap)
    return ladder


def pick_dp_head_bound(table) -> int:
    """The bound from DP-reduced timings ``table`` of ``(tokens, sharded_us,
    replicated_us)`` rows in ladder order: the last token count before the
    sharded head first stops beating the replicated GEMM (a tie goes to the
    replicated GEMM, which needs no collective). 0: it loses at the first
    count, so no decode shards. The first loss ends it, so a noisy win past a
    loss never lifts the bound over a measured loss."""
    bound = 0
    for tokens, sharded_us, replicated_us in table:
        if not sharded_us < replicated_us:
            break
        bound = tokens
    return bound


def calibrate_dp_head_bound(ladder, time_point, dp_max) -> tuple[int, list]:
    """Measure the sharded head against the replicated GEMM along ``ladder``
    and pick the bound -> ``(bound, table)``.

    ``time_point(tokens)`` -> this rank's timings of the sharded and the
    replicated path (per round, `_time_us`); ``dp_max(values)`` -> each
    path's ``(sharded_us, replicated_us)`` over the DP group and, under
    context parallelism, the CP group: each round's maximum, then the best
    round (a collective: every rank calls it at every point). The bound gates
    a collective, so it must be identical on every DP rank and CP peer: it
    is picked only from the reduced timings, never from this rank's own. The
    maximum is also what a step costs, since DP ranks step in lockstep. The
    ladder stops one point past
    the first loss (the bound is fixed by then; that point shows the trend in
    the log), and that stop also reads only reduced timings, so every rank
    runs the same points."""
    table = []
    lost = False
    for tokens in ladder:
        sharded_us, replicated_us = dp_max(time_point(tokens))
        table.append((tokens, sharded_us, replicated_us))
        if lost:
            break
        lost = not sharded_us < replicated_us
    return pick_dp_head_bound(table), table


def _time_us(fn, x: torch.Tensor, align, warmup: int, iters: int, rounds: int):
    """``fn(x)``'s device time in us per round: ``rounds`` averages over
    ``iters`` back-to-back calls, after ``warmup`` calls. ``align()`` lines
    the DP ranks up before each round, so a peer's late start is not timed as
    collective wait. Per round, not the best one: the caller reduces each
    round over DP first (a lockstep round costs its slowest rank), then
    takes the best reduced round."""
    for _ in range(warmup):
        fn(x)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(rounds):
        align()
        start.record()
        for _ in range(iters):
            fn(x)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000.0 / iters)
    return times


class ParallelLMHead(VocabParallelEmbedding):
    # the model's logits are this head of its final tokens, so a decode verify
    # may take its argmax ids instead (``verify_head``); a head whose logits
    # are not (more than this projection) says False
    logits_are_head = True
    # its forward reaches `ParallelLMHead.forward`'s DP-sharded dispatch
    # (`_can_use_dp_sharded_head`); a head whose own forward never does says
    # False, so it gets no token bound and warmup does not calibrate it
    dp_sharded_dispatch = True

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
        self._init_dp_head()

    def _init_dp_head(self) -> None:
        """Resolve the DP-sharded head's static choice once: every forward reads
        it (`_can_use_dp_sharded_head`), so no env is parsed per step."""
        # A DWDP engine steps alone: no peer would run the vocab exchange.
        self.dp_shards_vocab = (
            not is_plugin_mode()
            and dp_shards_vocab(self.tp_size, self.num_embeddings)
            and dp_lockstep(get_current_atom_config())
        )
        self.dp_head_mode = envs.ATOM_DP_LM_HEAD_MODE
        # Tokens per rank up to which a unified decode runs the sharded head;
        # None is unbounded (argmax, a head that does not shard or bypasses the
        # dispatch, `=0`, or not calibrated yet), 0 never shards. Unset env: `calibrate_dp_head`
        # measures it at warmup (`dp_head_calibrate`); a set value overrides.
        self.dp_head_max_tokens: int | None = None
        self.dp_head_calibrate = False
        if (
            self.dp_shards_vocab
            and self.dp_sharded_dispatch
            and self.dp_head_mode in DP_LM_HEAD_BOUNDED_MODES
        ):
            bound = envs.ATOM_DP_LM_HEAD_MAX_TOKENS
            if bound is None:
                self.dp_head_calibrate = True
            elif bound > 0:
                self.dp_head_max_tokens = bound

    @torch.inference_mode()
    def calibrate_dp_head(
        self, ladder, *, warmup: int = 3, iters: int = 10, rounds: int = 3
    ) -> tuple[int, list]:
        """Set `dp_head_max_tokens` from a measurement on this machine: this
        mode's sharded head (`_dp_sharded_logits`, its real collectives)
        against the replicated GEMM (`local_logits`), on the loaded weight, at
        each tokens-per-rank count of ``ladder`` (`calibrate_dp_head_bound`).
        -> ``(bound, table)``, ``table`` the DP-max us per count.

        Collective over the DP group, and the CP group under context
        parallelism: every rank calls it with the same ``ladder``, before
        anything else uses the groups' streams."""
        dp_group = get_dp_group()
        device_group = dp_group.device_group
        # Context parallelism (PCP, or Ulysses SP on its group) puts each CP
        # peer in its own DP group, yet the peers run the same probe forwards
        # and broadcast their sampled ids: each round is also MAX-reduced over
        # the CP group, so every DP group of the peers reads one table.
        cp_device_group = (
            get_pcp_group().device_group if get_pcp_world_size() > 1 else None
        )
        mode = self.dp_head_mode
        x_max = torch.randn(
            ladder[-1],
            self.weight.shape[1],
            dtype=self.weight.dtype,
            device=self.weight.device,
        )

        def align():
            torch.cuda.synchronize()
            torch.distributed.all_reduce(
                torch.zeros(1, device=x_max.device), group=device_group
            )
            torch.cuda.synchronize()

        # Each ends where the sampler starts (`Sampler.forward`): every
        # token's logits contiguous, a copy where all2all leaves the shards
        # strided, a view otherwise.
        def sharded(x):
            logits = self._dp_sharded_logits(x, mode, max_num_tokens=x.shape[0])
            return logits.reshape(x.shape[0], -1)

        def replicated(x):
            return self.gather_logits(self.local_logits(x)).reshape(x.shape[0], -1)

        def time_point(tokens):
            x = x_max[:tokens]
            return [
                _time_us(fn, x, align, warmup, iters, rounds)
                for fn in (sharded, replicated)
            ]

        def dp_max(values):
            # values: per path, its per-round times. Each round's DP max is
            # what that lockstep round cost; the path's time is the best one.
            t = torch.tensor(values, dtype=torch.float64, device=x_max.device)
            torch.distributed.all_reduce(
                t, op=torch.distributed.ReduceOp.MAX, group=device_group
            )
            if cp_device_group is not None:
                torch.distributed.all_reduce(
                    t, op=torch.distributed.ReduceOp.MAX, group=cp_device_group
                )
            return t.amin(dim=-1).tolist()

        # One untimed pass over the whole ladder first. Without it the first
        # points timed right after model load ran up to 30% slow on MI355X
        # (first call per shape, allocator growth, GPUs ramping from idle)
        # and moved the bound by a ladder step.
        for tokens in ladder:
            for fn in (sharded, replicated):
                for _ in range(warmup):
                    fn(x_max[:tokens])
        align()
        bound, table = calibrate_dp_head_bound(ladder, time_point, dp_max)
        self.dp_head_max_tokens = bound
        self.dp_head_calibrate = False
        return bound, table

    def forward(self, x: torch.Tensor):
        """``x``'s logits ``(num_tokens, num_vocab_shards,
        vocab_shard_size)``: each token's vocabulary as ``num_vocab_shards``
        shards of ``vocab_shard_size`` ids, shard ``s`` ids from
        ``s * vocab_shard_size`` on, unit stride along the ids. The
        DP-sharded head's all2all leaves its peers' shards where the exchange
        received them (``num_vocab_shards`` the DP size,
        `_dp_sharded_logits`); every other path's token is one shard (a
        view). A consumer that needs each token's logits contiguous reshapes
        to ``(num_tokens, vocab_size)``: a view with one shard, a copy past
        it. Under
        ``ATOM_DP_LM_HEAD_MODE=argmax`` a decode the DP-sharded head serves
        is fp32 greedy ids ``(num_tokens,)`` instead."""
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
                return self._dp_sharded_logits(x, self.dp_head_mode)
            if sp_is_enabled() and not self.num_embeddings % get_pcp_group().world_size:
                return self._sp_sharded_logits(x).unsqueeze(1)
        return self.gather_logits(self.local_logits(x)).unsqueeze(1)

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
        via ``_dp_sharded_logits(mode="argmax")``) reshapes the GEMM ([M, vocab_size] ->
        [dp*M, vocab_size/dp]), which ``tgemm`` may tile differently, so its logits are not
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
        ``out`` where given)."""
        return tgemm.mm(x, self.weight, self.bias, out=out)

    def global_topk_candidates(
        self, x: torch.Tensor, top_k: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Global vocabulary top-k without gathering the full logits.

        Each rank projects only its local vocabulary shard, reduces it to K
        ``(value, exact global id)`` pairs, and all-gathers those pairs through
        the same graph-capture-safe custom collective used by
        :meth:`_best_of_ranks`. The exchanged payload is
        ``[tp * rows, K, 2]`` rather than ``[rows, vocab]``.

        Returns ``(token_ids int64, logits fp32)``. FP32 preserves the unary
        scores consumed by DFlash2's sparse-q selector. IDs are bit-cast from
        int32 into the second fp32 lane for transport, then bit-cast back, so
        the collective cannot round them.
        """
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        local_logits = self.local_logits(x)
        local_width = local_logits.shape[-1]
        if top_k > local_width:
            raise ValueError(
                f"top_k {top_k} exceeds local vocabulary width {local_width}"
            )
        pairs = self.tp_size > 1
        if pairs or (
            local_logits.is_cuda and local_logits.numel() <= _VOCAB_TOPK_TP1_MAX
        ):
            local = local_topk(
                local_logits, top_k, self.vocab_start_idx, self.num_embeddings, pairs
            )
            if not pairs:
                return local
            gathered = get_tp_group().all_gather(
                local, dim=0, use_custom=envs.ATOM_USE_CUSTOM_ALL_GATHER
            )
            return merge_gathered_topk(gathered, self.tp_size, top_k)
        # aiter's topk_select serves k > 1 on float32 only.
        local_logits = local_logits.float()

        local_ids = torch.arange(
            self.vocab_start_idx,
            self.vocab_start_idx + local_width,
            dtype=torch.int64,
            device=local_logits.device,
        )
        if self.vocab_start_idx + local_width > self.num_embeddings:
            local_logits = local_logits.masked_fill(
                local_ids >= self.num_embeddings, -torch.inf
            )

        local_values, local_indices = topk_select(
            local_logits,
            top_k,
            sorted=True,
            tie="low",
            return_value=True,
        )
        local_values = local_values.float()
        candidate_ids = local_indices.to(torch.int64) + self.vocab_start_idx
        return candidate_ids, local_values

    def argmax_of_logits(
        self, logits: torch.Tensor, *, out: torch.Tensor, sampling=None
    ):
        """``compute_argmax_token`` from this rank's logits [N, vocab/tp] (its
        vocab shard's, the TP path's) -> ``out``; ``sampling``
        (``verify_ids.HeadTemperatureSampling``): its sampling tokens' samples
        instead, the same on every rank."""
        if sampling is not None:
            packed = lm_head_sample_pack(
                logits, self.vocab_start_idx, sampling, self.num_embeddings
            )
            return self._best_of_ranks(packed, out)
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
        return self._best_of_ranks(packed, out)

    def _best_of_ranks(self, packed: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """``out`` <- the ids of the ranks' packed bests [N, 2] (value, id).

        TP 1: the pack's own ids. TP > 1: one all-gather of the packs, then the
        id of the rank with the largest value, the lowest rank on a tie, as
        ``torch.argmax`` over the ranks picks it (``argmax_gather``: the pick,
        the id gather and the cast in one launch, into any strided integer
        ``out``)."""
        if self.tp_size <= 1:
            return out.copy_(packed[:, 1])
        # Custom, like the logits path above: `graph_capture()` arms only that
        # one, and a draft pass records this. The RCCL path is what made the
        # head un-capturable on HIP at TP > 1.
        use_custom = envs.ATOM_USE_CUSTOM_ALL_GATHER
        gathered = get_tp_group().all_gather(packed, dim=0, use_custom=use_custom)
        argmax_gather(gathered.view(self.tp_size, -1, 2), out)
        return out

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
        vocab_shard_size = self.num_embeddings // world
        vocab = slice(rank * vocab_shard_size, (rank + 1) * vocab_shard_size)
        bias = None if self.bias is None else self.bias[vocab]
        return tgemm.mm(x, self.weight[vocab], bias)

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
        """Every DP rank's tokens over this rank's vocab slice: all-gather ``x``
        ``(num_tokens, dim)`` over ``dp_group`` (every rank the same
        ``num_tokens``) and project the ``(dp * num_tokens, dim)`` rank-major
        result onto the slice -> ``(dp * num_tokens, vocab_size / dp)``.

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
        num_tokens, dim = x.shape
        payloads = None
        if payload is None:
            # (num_tokens, dim) -> (dp * num_tokens, dim) (rank-major concat).
            gathered = dp_group.all_gather(x.contiguous(), dim=0, use_custom=use_custom)
            if pad:
                gathered = torch.cat([gathered, gathered.new_zeros(pad, dim)])
        else:
            payload_bytes = payload.contiguous().reshape(-1).view(torch.uint8)
            nbytes = payload_bytes.numel()
            send = x.new_zeros(num_tokens + 1, dim)
            send[:num_tokens].copy_(x)
            send[num_tokens].view(torch.uint8)[:nbytes].copy_(payload_bytes)
            sent = dp_group.all_gather(send, dim=0, use_custom=use_custom)
            sent = sent.view(world, num_tokens + 1, dim)
            payloads = (
                sent[:, num_tokens]
                .contiguous()
                .view(torch.uint8)[:, :nbytes]
                .contiguous()
                .view(payload.dtype)
                .reshape(world, *payload.shape)
            )
            gathered = x.new_empty(world * num_tokens + pad, dim)
            gathered[world * num_tokens :].zero_()
            gathered[: world * num_tokens].view(world, num_tokens, dim).copy_(
                sent[:, :num_tokens]
            )
        logits = self._vocab_shard_logits(gathered, rank, world)
        if pad:
            logits = logits[: world * num_tokens]
        return logits, payloads

    def _sp_sharded_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Every Ulysses SP rank (TP1) holds the same tokens here: project them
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
    # `weight[dp_rank*vocab_size/dp : (dp_rank+1)*vocab_size/dp]` at runtime — no weight-loader
    # change needed for this prototype (the full weight still costs VRAM; a real
    # rollout should shard it at load time).
    # ------------------------------------------------------------------
    def _can_use_dp_sharded_head(self, context) -> bool:
        """Whether this step may run the DP-sharded LM head (pure-DP decode only).

        Every DP rank must reach the SAME verdict from globally-synced state, or
        the fixed-size collective in `_dp_sharded_logits` deadlocks. The exchange
        (all-gather, all2all or greedy ids) is ATOM_DP_LM_HEAD_MODE's there;
        above `dp_head_max_tokens` DP-agreed tokens per rank a logits mode runs
        the replicated GEMM instead (measured at warmup, `calibrate_dp_head`).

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
        if get_forward_context().dp_metadata is None:
            return False
        # `running_tokens` is DP-agreed here (unified + dp_metadata): it is the
        # gather height `_dp_sharded_logits` pads to, so every rank reaches the
        # same verdict and none is left waiting in the collective. Never this
        # rank's own row count (`x.shape[0]` / `scheduled_bs`), which differs.
        # The bound is the same on every rank too: an env value, or a
        # calibration picked from DP-max timings (`calibrate_dp_head`).
        bound = self.dp_head_max_tokens
        return bound is None or int(context.running_tokens) <= bound

    def _dp_sharded_logits(
        self, x: torch.Tensor, mode: str, max_num_tokens: int | None = None
    ) -> torch.Tensor:
        """This rank's own tokens out of a DP-vocab-sharded lm_head.

        Shared front half: pad x to the DP-agreed ``running_tokens`` (or
        ``max_num_tokens``, the same on every rank, where no step context exists:
        `calibrate_dp_head`), all-gather hidden across DP (fixed-size,
        identical on all ranks), and project onto this rank's vocab slice.
        ``mode`` then picks the exchange:

        - ``"argmax"``: reduce each shard to a packed ``(max, global_id)`` and
          all-gather only ``(dp_size * max_num_tokens, 2)``, then pick the
          winner -> ``(num_local_tokens,)`` ids, still packed as fp32
          (drafting, or the decode head under ``ATOM_DP_LM_HEAD_MODE=argmax``;
          the caller narrows into its own).
        - ``"all2all"``: send each rank its tokens of this rank's slice ->
          ``(num_local_tokens, dp_size, vocab_shard_size)``, the receive buffer
          read in place (a strided view, `forward`'s layout; the decode head).
        - ``"allgather"``: materialise the full vocab on every rank ->
          ``(num_local_tokens, 1, vocab_size)`` (the decode head).
        """
        dp_group = get_dp_group()
        dp_size = dp_group.world_size
        dp_rank = dp_group.rank_in_group
        vocab_shard_size = self.num_embeddings // dp_size
        use_custom = envs.ATOM_USE_CUSTOM_ALL_GATHER

        num_local_tokens = x.shape[0]
        if max_num_tokens is None:
            max_num_tokens = int(get_forward_context().context.running_tokens)
        # running_tokens is the padded height, so num_local_tokens <=
        # max_num_tokens always; a loud tripwire beats a silent DP-wide hang on
        # a size mismatch.
        assert num_local_tokens <= max_num_tokens, (
            f"DP sharded head: num_local_tokens={num_local_tokens} > "
            f"running_tokens={max_num_tokens}; "
            "hidden height exceeds the DP-uniform gather bucket."
        )
        if num_local_tokens < max_num_tokens:
            x = torch.cat(
                [x, x.new_zeros(max_num_tokens - num_local_tokens, x.shape[1])], dim=0
            )

        # (dp_size * max_num_tokens, vocab_shard_size)
        logits_shard, _ = self._dp_gathered_shard_logits(x, dp_group)
        start = dp_rank * max_num_tokens

        if mode == "argmax":
            # Reduce each shard to (max, global_id); exchange only
            # (dp_size * max_num_tokens, 2).
            packed = lm_head_argmax_pack(logits_shard, dp_rank * vocab_shard_size)
            gathered_packed = dp_group.all_gather(
                packed, dim=0, use_custom=use_custom
            ).view(dp_size, dp_size * max_num_tokens, 2)
            # (dp_size * max_num_tokens,) winning shard
            winner = gathered_packed[:, :, 0].argmax(dim=0)
            token = gathered_packed[:, :, 1].gather(0, winner.unsqueeze(0)).squeeze(0)
            return token[start : start + num_local_tokens]  # keep own tokens

        if mode == "all2all":
            # Send each destination rank only the tokens it owns; receive this
            # rank's tokens on every peer's vocab shard.
            logits_shard = logits_shard.contiguous()
            recv = torch.empty_like(logits_shard)
            torch.distributed.all_to_all_single(
                recv.view(-1), logits_shard.view(-1), group=dp_group.device_group
            )
            # recv is source-major (dp_size, max_num_tokens, vocab_shard_size):
            # peer s's tokens over vocab shard s. Swapping the first two
            # dimensions is a view, so each token's vocab shards stay where the
            # exchange received them, the padded tokens past num_local_tokens
            # never read.
            return recv.view(dp_size, max_num_tokens, vocab_shard_size)[
                :, :num_local_tokens
            ].permute(1, 0, 2)

        # "allgather": materialise the full vocab on every rank, keep own tokens.
        global_logits = dp_group.all_gather(
            logits_shard, dim=1, use_custom=use_custom
        )  # (dp_size * max_num_tokens, vocab_size)
        return global_logits[start : start + num_local_tokens].unsqueeze(1)

    # Draft greedy argmax reuses `_dp_sharded_logits(mode="argmax")`: a draft's
    # replicated [N, vocab_size] GEMM is weight-read bound at the tiny draft M,
    # so sharding the vocab ([H, vocab_size/dp]) and exchanging only the packed [N, 2] argmax pays.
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


def lm_head_vocab_shard_counts(model) -> tuple[int, ...]:
    """Every ``num_vocab_shards`` the LM heads of ``model`` lay a token's
    logits in (`ParallelLMHead.forward`): one, and the DP size where a
    DP-sharded head's all2all serves a decode."""
    vocab_shard_counts = {1}
    if envs.ATOM_DP_LM_HEAD_MODE == "all2all" and any(
        isinstance(m, ParallelLMHead) and m.dp_shards_vocab for m in model.modules()
    ):
        vocab_shard_counts.add(get_dp_group().world_size)
    return tuple(sorted(vocab_shard_counts))
