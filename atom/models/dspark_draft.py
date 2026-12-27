# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""Shared surface for the DSpark block drafters.

Every DSpark flavor -- the inline DeepSeek-V4 draft that ships inside the target
checkpoint (``deepseek_v4_dspark.py``), the standalone Kimi-K3 draft
(``kimi_k3_dspark.py``), whatever lands next -- owes ``DSparkProposer`` the same
two things: absorb the target's context into the draft's own KV, then draft a
whole block in one backbone pass.

Absorbing the context has the same shape in every flavor, and that shape is the
only thing implemented here:

    project the concatenated aux hidden states ONCE, then hand that single
    tensor to every layer, each of which recomputes KV from it using its OWN
    weights (the q half of the fused projection is computed and dropped).

Below that line the flavors diverge at every step, so the per-layer write stays
in the subclass. V4 writes a 512-wide MQA row into a private rolling window
addressed by absolute position, with the RMSNorm covering the RoPE lanes and
fp8 QAT on the rest; K3 writes a 576-wide MLA latent into its rows of the
engine's paged pool addressed by slot mapping, and norms only the compressed
half. The steps line up one for one and not one of them is the same computation
-- which is why the seam is here, above the per-layer write, and not inside it.

The heads after the backbone are the same in every flavor, so they live here
too: ``DSparkMarkovHead``, ``DSparkConfidenceHead`` and ``linear_out``.
The standalone GQA drafts (Kimi-K3 DSpark GQA, MiniMax-M3.1) also share one layer
forward, ``DSparkGQADecoderLayer``.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, NamedTuple

import torch
from torch import nn

from atom.config import QuantizationConfig
from atom.spec_decode.draft_kv import DraftKvPoolSpec
from atom.spec_decode.draft_q_staging import race_takes_block
from atom.utils import envs

if TYPE_CHECKING:
    from atom.model_ops.spec_sampling.draft.markov_sample_launch import MarkovWork
    from atom.model_ops.spec_sampling.sparse_q_store import SparseQStore
    from atom.quant_spec import LayerQuantConfig


@dataclass(frozen=True)
class DraftSampling:
    """Everything the block sampler needs to sample -- and publish -- a real q.

    Built once, when the runner has allocated the target's own sampling
    inputs (`DSparkLossless.bind_target`), before any warmup or capture: the block head is cudagraph-captured
    (``DSparkProposer._declare_draft_graphs``, ``capture_epilogue=True``), so
    every address here is baked into the recording. That is also why the
    per-step seed and row bases are device tensors rather than python ints:
    their values are refreshed outside it.

    The per-row tensors are sized at ``max_num_seqs``; the block runs at
    ``running_bs <= max_num_seqs`` and slices.
    """

    #: [slots * T, K] -- q, the distribution each draft token was sampled from
    #: (its top K entries; see `SparseQStore`; a race-drafted row holds the
    #: draft's one entry, its q dense in `race`), one block of T rows per live
    #: request. Read a step later by the accept kernel, so it outlives the pass
    #: and cannot live in the graph's private pool.
    q_store: "SparseQStore"
    #: [max_bs] int32, the first ``q_store`` row each batch row writes; block
    #: position k goes to row ``base + k``. Negative writes nothing.
    q_row_base: torch.Tensor
    #: [1] int32, the Philox key. Must hold the same value on every TP rank.
    seed: torch.Tensor
    #: The noise counter's stride a block position, ``q_row_base``'s rows
    #: (the buffers' max batch, not a step's) times the whole vocab: the
    #: uniform a (position, row, id) samples does not move with the batch,
    #: and no two positions of one block share one. Every sampler of the
    #: block keys on it (`sample_block`, the V4.1 mono draft's race head).
    position_stride: int
    #: The sampled op's work buffers, allocated once for the max batch
    #: (`markov_sample_launch.dspark_markov_sample_work`) and for the op the
    #: block calls: a TP group's where it samples a vocab shard
    #: (`DSparkDraftModel.lossless_sample_shard`), this rank's own where it
    #: samples the whole vocab. So the draft step allocates nothing and the
    #: profiling run sees them.
    work: "MarkovWork"
    #: The target's own per-row sampling inputs (`ModelRunner.forward_vars`),
    #: so draft and target cannot disagree on them. [max_bs] fp32 temperatures,
    #: clamped to ``SAMPLER_EPS``, where a row at ``SAMPLER_EPS`` is greedy
    #: (`sampling_params.is_greedy`) and drafts its argmax.
    temperatures: torch.Tensor
    #: [max_bs] int32, the request's top-k the draft samples within; -1 is off.
    top_k: torch.Tensor
    #: [max_bs] fp32, the request's top-p, over the unfiltered q and
    #: intersected with top-k (aiter's rule); 1.0 is off.
    top_p: torch.Tensor
    #: The race draft's work (`race_sample.RaceWork`) where it is armed
    #: (``ATOM_SPEC_LOSSLESS_RACE``): a block of up to `race_max_rows` rows
    #: samples by `race_sample_block` instead of `sample_position`, q dense.
    race: object = None


class VocabShard(NamedTuple):
    """This TP rank's slice of a sharded LM head: the base logits a sampler
    is handed hold vocab ids ``vocab_start_idx`` on only, on TP rank
    ``tp_rank`` of ``tp_size``, whose other ranks hold the rest."""

    vocab_start_idx: int
    tp_rank: int
    tp_size: int

    @classmethod
    def of_head(cls, head) -> "VocabShard":
        """This rank's slice of ``head`` (a `ParallelLMHead`)."""
        return cls(head.vocab_start_idx, head.tp_rank, head.tp_size)


class ConcatenatedLinears(NamedTuple):
    """Several linears' weights concatenated along the output rows: one GEMM
    over ``weight`` gives every linear's output, ``output_size_per_linear``
    columns each."""

    weight: torch.Tensor  # carries the shards' `is_shuffled` layout flag
    weight_scale: torch.Tensor
    native_a8_group_rows: int  # the native A8 weight's source block rows
    output_size_per_linear: int


def concat_linears(shards) -> ConcatenatedLinears | None:
    """``shards`` (linears, or row views of them: `LinearBase.make_row_view`,
    `shard_view`) concatenated into one native A8 weight, or None where one
    GEMM cannot stand in for them: their layouts differ (source block rows,
    input or output width, preshuffled or not; a (16, 16)-preshuffled weight
    permutes only within 16-row groups, so shards sharing that layout
    concatenate in it), one is not native A8 or is dequantized to bf16, or one
    has a bias. A DSpark draft's context K/V over several layers is one such
    GEMM (DeepSeek-V4.1, MiniMax-M3.1)."""
    layouts = {
        (
            s.native_a8_group_rows,
            s.input_size,
            s.output_size,
            getattr(s.weight, "is_shuffled", False),
        )
        for s in shards
    }
    (native_a8_group_rows, _, output_size, preshuffled), *others = layouts
    if (
        others
        or native_a8_group_rows is None
        or any(s.runs_bf16 for s in shards)
        or any(s.bias is not None for s in shards)
    ):
        return None
    weight = torch.cat([s.weight for s in shards])
    # the concatenation is a new tensor in the shards' layout: it carries their
    # layout flag, as every loaded weight does
    weight.is_shuffled = preshuffled
    return ConcatenatedLinears(
        weight,
        torch.cat([s.weight_scale for s in shards]),
        native_a8_group_rows,
        output_size,
    )


def mxfp8_input_config(lin) -> "LayerQuantConfig | None":
    """``lin``'s quant config where it takes an MXFP8 input (a native 1x32 FP8
    weight run as such, not dequantized to bf16): a draft builds the norm in
    front of it with this, so the norm writes that input (`GemmaRMSNorm`'s
    per_1x32 FP8 mode) instead of bf16 + a quantize pass. Else None. Fixed
    when ``lin`` is built."""
    if (
        lin.native_a8_group_rows == 1
        and not lin.runs_bf16
        and lin.params_dtype == torch.float8_e4m3fn
    ):
        return lin.layer_quant_config
    return None


def linear_out(output):
    """ATOM quantized linears may return (tensor, scale); take the tensor."""
    return output[0] if isinstance(output, tuple) else output


def draft_rope_kwargs(config, *, is_neox_style: bool, rope_type=None) -> dict:
    """`get_rope` arguments from a standalone draft's OWN config.

    A draft is trained with its own rope, not the target's, and the context
    rows it writes are rotated with it, so it must be read from the draft
    config: the target's loads clean, so nothing would catch the draft
    inheriting it. The neox style and, for YaRN, the ``rope_type`` are the
    caller's, because they differ between drafts. ``rope_scaling`` is ``None``
    for a plain rope.
    """
    rope_params = dict(getattr(config, "rope_parameters", None) or {})
    rope_theta = rope_params.get("rope_theta") or getattr(config, "rope_theta", 10000.0)
    use_yarn = rope_params.get("rope_type") in ("yarn", "deepseek_yarn") or (
        rope_params.get("factor", 1.0) not in (1.0, None)
    )
    rope_scaling = None
    if use_yarn:
        rope_scaling = dict(rope_params)
        if rope_type is not None:
            rope_scaling["rope_type"] = rope_type
        rope_scaling.setdefault(
            "original_max_position_embeddings", config.max_position_embeddings
        )
    return {
        "max_position": config.max_position_embeddings,
        "base": rope_theta,
        "rope_scaling": rope_scaling,
        "is_neox_style": is_neox_style,
    }


def draft_quant_config(config, *, draft: str, accepted=()) -> QuantizationConfig:
    """A standalone draft's own quantization, independent of the target's.

    The atom config copied onto the draft carries the TARGET's offline and
    online quantization, which does not describe the draft checkpoint, so the
    draft's own block goes through the registered parser here; a draft config
    without one is BF16. ``accepted`` holds the ``(quant_type, quant_dtype)``
    pairs the ``draft`` runs besides BF16; anything else is refused.
    """
    draft_qc = QuantizationConfig(config)
    spec = draft_qc.global_spec
    if draft_qc.quant_method and (spec.quant_type, spec.quant_dtype) not in accepted:
        raise ValueError(
            f"the {draft} draft does not support quant_method="
            f"{draft_qc.quant_method!r} ({spec.quant_type}, {spec.quant_dtype})"
        )
    return draft_qc


class DSparkMarkovHead(nn.Module):
    """Low-rank first-order Markov transition bias over the draft logits.

    The full ``V x V`` transition matrix is factorized as ``B = W1 @ W2^T`` with
    ``W1, W2 in R^{V x r}`` (checkpoint: ``markov_w{1,2}.weight [V, r]``). Given
    the previously sampled token ``x_{k-1}``, the bias added to position ``k``'s
    base logits is ``W1[x_{k-1}] @ W2^T in R^V``. ``r = dspark_markov_rank``
    keeps both storage and per-step compute small, so the sequential sampling
    loop stays light relative to the parallel backbone.

    Because the bias is added INSIDE a per-position softmax (a local correction,
    not a global renormalization), per-token probabilities stay exact, which is
    what lets speculative verification remain lossless.

    Both tables stay replicated across TP ranks: the bias is added to the
    full-vocab logits the shared LM head produces, so a sharded ``W2`` would have
    to be gathered anyway.
    """

    def __init__(self, vocab_size: int, rank: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.rank = rank
        self.markov_w1 = nn.Embedding(vocab_size, rank)
        self.markov_w2 = nn.Embedding(vocab_size, rank)
        # Read once here rather than per sampled position: envs re-reads the
        # environment on every attribute access.
        self.fused_sample = envs.ATOM_DSPARK_FUSED_MARKOV_SAMPLE

    def forward(self, token_ids: torch.Tensor):
        """Args:
            token_ids: [*]  ids of the previously sampled token x_{k-1}.
        Returns:
            logits_bias:  [*, V]  bias to add to the next position's logits.
            markov_embed: [*, r]  W1[x_{k-1}], reused by the confidence head.
        """
        markov_embed = self.markov_w1(token_ids)
        # fp32 matmul: the bias enters the softmax that gates acceptance.
        logits_bias = torch.matmul(
            markov_embed.float(), self.markov_w2.weight.float().t()
        )
        return logits_bias, markov_embed

    def previous_token_embeds(
        self, anchor_ids: torch.Tensor, out_ids: torch.Tensor
    ) -> torch.Tensor:
        """``W1[x_{k-1}]`` of every position of a sampled block: the confidence
        head's input, which the greedy op hands over and the sampled one does
        not.

        Args:
            anchor_ids: (batch_size,) the token before each block.
            out_ids:    (batch_size, num_draft) the sampled block.

        Returns:
            (batch_size, num_draft, markov_rank)
        """
        prev_ids = torch.cat([anchor_ids[:, None], out_ids[:, :-1]], dim=1)
        return self.markov_w1(prev_ids)

    def sample_next(
        self, token_ids: torch.Tensor, base_logits: torch.Tensor, out: torch.Tensor
    ) -> torch.Tensor:
        """One greedy block position: the argmax of the biased logits into `out`.

        The bias itself is never returned, which is what lets the fused path
        skip materializing it: ``dspark_markov_argmax`` keeps ``W2`` bf16 and
        reduces straight to ids, with the same fp32 accumulation the softmax
        guarantee above asks for (see that module for the numerics argument).
        ``markov_embed`` is the return because the confidence head consumes it;
        the ids are not, so that `out` stays the only place to read them whether
        or not the caller is compiled.

        Args:
            token_ids:   [B]     ids of the previously sampled token x_{k-1}.
            base_logits: [B, V]  this position's base logits.
            out:         [B]     where the ids land; a strided view is fine,
                                 which is how the caller's own block becomes
                                 the destination instead of a copy's source.
        Returns:
            markov_embed: [B, r]  W1[x_{k-1}].
        """
        if self.fused_sample:
            # Imported here, not at module scope: the op imports Triton and
            # AITER, and this module stays importable without them.
            from atom.model_ops.dspark_markov_argmax import dspark_markov_argmax

            return dspark_markov_argmax(
                base_logits,
                token_ids,
                self.markov_w1.weight,
                self.markov_w2.weight,
                out,
            )
        bias, markov_embed = self(token_ids)
        # bf16 + fp32 promotes the slice to fp32 before the add, so an explicit
        # .float() would only materialize it twice for the same sum.
        out.copy_((base_logits + bias).argmax(dim=-1))
        return markov_embed

    def sample_block(
        self,
        base_logits: torch.Tensor,  # [B, T, V]
        anchor_ids: torch.Tensor,  # [B]
        sampling: "DraftSampling | None",
        shard: VocabShard | None = None,
    ) -> torch.Tensor:
        """The block, left to right, each position from ``x_{k-1}`` into its
        own column of one ``[B, T + 1]`` block whose first column is the
        anchor; returns the drafts ``[B, T]``:

            logits_k <- U_k + B(x_{k-1}, .)
            x_k      <- argmax(logits_k)                      (``sampling`` None)
            x_k      <- sampled from the top of softmax(logits_k / T),
                        that q stored at q_store[base + k]     (lossless)
            x_k      <- raced over all of softmax(logits_k / T), the one
                        entry (x_k, q(x_k)) at q_store[base + k] and the
                        dense logits at sampling.race          (race, small B)

        Kimi-K3's loop: one for greedy and lossless, so the column convention
        and the noise counters cannot drift apart. V4, V4.1 and MiniMax-M3.1
        keep their own greedy loops, because their confidence head reads each
        position's ``W1[x_{k-1}]``, which the sampled op does not produce
        (V4.1's and MiniMax-M3.1's sampled blocks take this loop and gather
        those rows after it, `previous_token_embeds`). Lossless, each row
        writes its q straight into the row block its request owns
        (``sampling.q_row_base``), which the accept kernel reads a step later.
        The branch on ``sampling`` is python, so a recording holds one side; an
        armed drafter records both (`DSparkProposer.block_greedy`).

        ``shard``: ``base_logits`` is this rank's ``[B, T, V / tp]`` slice of a
        sharded LM head, which the sampled op keeps sharded
        (`dspark_markov_sample_tp`); it samples and stores what it would from
        the whole vocab. Lossless only: a greedy flavor that shards its head
        runs its own loop.
        """
        bs, num_draft, _ = base_logits.shape
        if shard is not None:
            assert sampling is not None, "only the sampled block keeps a shard"
        if sampling is not None:
            # Imported here for the reason `sample_next` gives.
            from atom.model_ops.spec_sampling.draft.dspark_markov_sample import (
                sample_position,
            )

            position_stride = sampling.position_stride
        out_ids = anchor_ids.new_empty(bs, num_draft + 1)
        out_ids[:, 0] = anchor_ids
        race = None if sampling is None else sampling.race
        # A block of up to the race's rows races; a larger one takes the
        # top-n draft below. The host stages race rows by the same predicate
        # over the same bound (`race_takes_block`, `DraftQStaging.stage`, by
        # the step's `running_bs`, this ``bs``).
        if race is not None and race_takes_block(bs, race.race_rows):
            from aiter.dist.parallel_state import get_tp_group

            from atom.model_ops.spec_sampling.draft.race_sample import (
                race_sample_block,
            )

            # Armed only on a TP-sharded head (`DSparkLossless.bind_target`).
            race_sample_block(
                base_logits,
                out_ids[:, 0],
                self.markov_w1.weight,
                self.markov_w2.weight,
                out_ids[:, 1:],
                sampling.q_store,
                sampling.q_row_base[:bs],
                sampling.temperatures[:bs],
                sampling.seed,
                position_stride,
                race,
                shard.vocab_start_idx,
                get_tp_group(),
            )
            return out_ids[:, 1:]
        for k in range(num_draft):
            if sampling is None:
                # Greedy: temperature/sampling is applied by the target's
                # verify. The column is the op's destination, so no id is
                # written twice.
                self.sample_next(out_ids[:, k], base_logits[:, k], out_ids[:, k + 1])
                continue
            sample_position(
                base_logits[:, k],
                out_ids[:, k],
                self.markov_w1.weight,
                self.markov_w2.weight,
                out_ids[:, k + 1],
                sampling,
                k,
                k * position_stride,
                shard,
            )
        return out_ids[:, 1:]


class DSparkConfidenceHead(nn.Module):
    """Per-position survival-probability estimator.

        c_k = sigma( w^T [ h_k ; W1[x_{k-1}] ] (+ b) )

    Input is the concatenation of ``h_k`` (hidden) and the Markov embedding
    ``W1[x_{k-1}]`` (rank), so the projection weight is ``[1, hidden + rank]``.
    Which ``h_k`` a flavor feeds is part of its checkpoint's training: V4 feeds
    the PRE-norm mHC head reduction, MiniMax-M3.1 the post-final-norm hidden the
    LM head reads. Only MiniMax-M3.1's projection has a bias.

    The sigmoid lives here rather than in the caller: VerifyScheduler consumes
    ``c_k`` as an absolute probability, so the (0, 1) range is part of this
    module's contract.
    """

    def __init__(self, hidden_size: int, rank: int, bias: bool = False):
        super().__init__()
        self.proj = nn.Linear(hidden_size + rank, 1, bias=bias)

    def forward(
        self, hidden_states: torch.Tensor, markov_embeds: torch.Tensor
    ) -> torch.Tensor:
        """Args:
            hidden_states: [*, hidden]  h_k.
            markov_embeds: [*, rank]    W1[x_{k-1}].
        Returns:
            confidence: [*]  sigmoid survival probability in (0, 1).
        """
        # FP32 out (the downstream scheduler needs calibrated absolute
        # probabilities). The checkpoint head is BF16 [1, hidden + rank]: the
        # GEMV takes it as is and accumulates and writes FP32, which is what
        # casting both operands to FP32 first would compute, minus the casts.
        weight, bias = self.proj.weight, self.proj.bias
        if hidden_states.is_cuda:
            # Triton is imported here, not at module load: this module imports
            # without it.
            from atom.model_ops.dspark_confidence import (
                can_fuse_confidence,
                fused_confidence,
            )

            if can_fuse_confidence(hidden_states, markov_embeds, weight, bias):
                # FP32 accumulation in one launch, without the concatenated
                # copy (its reduction order differs from the GEMM's).
                return fused_confidence(hidden_states, markov_embeds, weight)
        x = torch.cat([hidden_states, markov_embeds], dim=-1)
        if not x.is_cuda:
            logit = torch.nn.functional.linear(
                x.float(), weight.float(), None if bias is None else bias.float()
            )
            return torch.sigmoid(logit).squeeze(-1)

        # aiter is imported here, not at module load: this module imports
        # without it.
        import aiter
        from aiter.tuned_gemm import tgemm

        if weight.dtype != x.dtype:
            weight = weight.to(x.dtype)
        logit = tgemm.mm(x.reshape(-1, x.shape[-1]), weight, otype=torch.float32)
        if bias is not None:
            logit = logit + bias.float()
        return aiter.sigmoid(logit).view(x.shape[:-1])


class KVCacheBinding(nn.Module):
    """What a draft KV pool binds one layer's cache onto, and nothing else.

    ``DraftKvBuilder`` recognizes a non-MLA attention module by these
    attributes and sets ``k_cache`` / ``v_cache`` (in the layout that draft's
    pool binds), the scales and ``max_model_len`` on it; the layer then reads
    and writes the cache itself.

    ``check_cache``, if given, is called with the views before they are bound,
    and raises for a pool its reader was not built for.
    ``page_tokens`` declares the page the reader views; None uses the pool's
    own block, while a reader that re-pages it must name that page explicitly.
    """

    base_attention = None
    use_mla = False

    def __init__(
        self, layer_num: int, check_cache=None, *, page_tokens: int | None = None
    ) -> None:
        super().__init__()
        self.layer_num = layer_num
        self.check_cache = check_cache
        self.page_tokens = page_tokens
        self.max_model_len = 0
        self.k_cache = self.v_cache = torch.tensor([])
        self.k_scale = self.v_scale = None

    @property
    def bound(self) -> bool:
        """Whether a pool is bound. Unbound is a real state, not an error:
        `warmup_model()` runs before `allocate_kv_cache()`, so the binding still
        holds its empty init tensor."""
        return self.k_cache.numel() > 0


class AllocationCap:
    """Each request's allocation, in tokens, for a paged block draft.

    The block writes up to T positions past the anchor, which can run past the
    pages the scheduler allocated; a table column that was never allocated
    reads as block 0, another request's entry. ``apply`` drops those positions'
    writes (slot -1) and returns the allocation so the caller can cap what the
    block reads. Buffers are sized at ``max_bs`` and only sliced, so a captured
    block replays against each step's numbers.
    """

    def __init__(self, max_bs: int, device) -> None:
        self._alloc = torch.zeros(max_bs, dtype=torch.int32, device=device)
        self._alloc_host = torch.zeros(
            max_bs, dtype=torch.int32, device="cpu", pin_memory=True
        )
        # Recorded after each copy out of `_alloc_host`; a fresh event has
        # nothing to wait for.
        self._alloc_copied = torch.cuda.Event()

    def upload(
        self,
        allocated_pages,  # [>= scheduled_bs] host, pages each request holds
        scheduled_bs: int,
        running_bs: int,
    ) -> torch.Tensor:
        """Each row's allocation in pages, on the device (1 on pad rows)."""
        # The host can run a step ahead of the device: the previous copy must
        # have read the pinned buffer before it is rewritten.
        self._alloc_copied.synchronize()
        pages = self._alloc_host.numpy()[:running_bs]
        n = min(len(allocated_pages), scheduled_bs)
        pages[:n] = allocated_pages[:n]
        # Pad rows and the warmup batch address page 0 by convention and read
        # one page.
        pages[n:] = 1
        pages.clip(min=1, out=pages)
        alloc = self._alloc[:running_bs]
        alloc.copy_(self._alloc_host[:running_bs], non_blocking=True)
        self._alloc_copied.record()
        return alloc

    def apply(
        self,
        allocated_pages,  # [>= scheduled_bs] host, pages each request holds
        scheduled_bs: int,
        block_positions: torch.Tensor,  # [running_bs, T]
        slots: torch.Tensor,  # [running_bs, T] the block's KV write slots
        unit: int,  # tokens one allocated page id spans
    ) -> torch.Tensor:
        """Mask ``slots`` past each row's allocation; return it in tokens."""
        running_bs = block_positions.shape[0]
        alloc = self.upload(allocated_pages, scheduled_bs, running_bs)
        alloc.mul_(unit)
        slots.masked_fill_(block_positions >= alloc.view(running_bs, 1), -1)
        return alloc


def _pre_norm(norm: nn.Module, x: torch.Tensor, residual: torch.Tensor | None):
    """``norm(x [+ residual])`` as ``(the next linear's input, its scale or
    None, the residual)``. A norm with ``use_fused_quant`` writes the next
    linear's quantized input, ``(q, scale, bf16 or None[, residual])``
    (`GemmaRMSNorm._forward_fused_fp8`)."""
    if residual is None:
        out, residual = norm(x), x
    else:
        out = norm(x, residual)
        if not norm.use_fused_quant:
            out, residual = out
    if not norm.use_fused_quant:
        return out, None, residual
    return out[0], out[1], out[-1] if len(out) == 4 else residual


class DSparkGQADecoderLayer(nn.Module):
    """The forward of a standalone GQA draft layer: pre-norm attention, then a
    pre-norm MLP. A subclass builds ``self_attn``, ``mlp``, ``input_layernorm``
    and ``post_attention_layernorm``; a norm built with the next linear's quant
    config (``use_fused_quant``) hands that linear its quantized input, which
    ``self_attn`` and ``mlp`` then take with ``x_scale``."""

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Residual add fused into the norm, as in Qwen3DecoderLayer.
        x, x_scale, residual = _pre_norm(self.input_layernorm, hidden_states, residual)
        hidden_states = (
            self.self_attn(positions, x)
            if x_scale is None
            else self.self_attn(positions, x, x_scale=x_scale)
        )
        x, x_scale, residual = _pre_norm(
            self.post_attention_layernorm, hidden_states, residual
        )
        out = self.mlp(x) if x_scale is None else self.mlp(x, x_scale=x_scale)
        return out, residual

    def write_context_kv(
        self,
        ctx_hidden: torch.Tensor,  # [N, hidden] projected + normed target hidden
        positions: torch.Tensor,  # [N] absolute positions
        slot_mapping: torch.Tensor,  # [N] destination slots
    ) -> None:
        """The context rows bypass ``input_layernorm``: the reference feeds
        ``hidden_norm(fc(aux))`` straight into the K/V projection; only the
        block stream goes through the layer's input norm."""
        self.self_attn.write_context_kv(ctx_hidden, positions, slot_mapping)


class DSparkDraftModel(nn.Module):
    """What a DSpark draft model must provide to ``DSparkProposer``."""

    supports_block_graph = True
    # Whether `write_context_kv` is a fixed-shape, side-effect-only pass whose
    # addresses stay stable across decode steps, so the proposer may record it
    # per request bucket and replay it after the target graph.
    supports_context_kv_graph = False
    # Whether the block attends through MLA decode, whose persistent metadata
    # the proposer plans. A draft that attends its block another way (MiniMax-
    # M3.1's per-row MHA decode) builds what it reads itself: in
    # `build_block_metadata` where `fused_block_metadata_ok()`, else in
    # `prepare_paged_block`.
    block_attention_is_mla = True
    # A pool of the draft's own, outside the target's DCP group. None is the
    # generic pool, inside the group.
    kv_pool_spec: ClassVar[DraftKvPoolSpec | None] = None
    #: The allocation the default ``prepare_paged_block`` keeps a non-MLA
    #: block inside. Every draft whose block attention is not MLA sets it in
    #: its ``__init__`` (``check_alloc_cap``); an MLA draft leaves it None.
    _alloc_cap: AllocationCap | None = None

    #: Does this flavor's block sampler hand ``draft_sampling`` to
    #: ``DSparkMarkovHead.sample_block``, so it samples from, and publishes, a
    #: real q? A class flag, not a probe: every flavor's head has the method.
    #: ``DSparkProposer`` binds sampling buffers only where it is set.
    supports_lossless_draft = False

    #: Once lossless sampling arms, verify a sampled request's drafts as one
    #: block (Sun et al. 2024; `ratio_verify`) rather than token by token: the
    #: same output law, never fewer accepted drafts in expectation. A class
    #: flag beside ``supports_lossless_draft``, set where it has been run.
    lossless_block_verify: ClassVar[bool] = False

    #: Set where the API server admits this model's sampled requests only
    #: because lossless sampling arms (`api_server._serves_greedy_sampling`): a
    #: draft that cannot arm then refuses to start instead of falling back to
    #: the greedy pair (`DSparkLossless.arm`).
    lossless_unpins_greedy_admission: ClassVar[bool] = False

    #: The buffers the block sampler samples into, set once lossless speculative
    #: sampling arms (`DSparkLossless.bind_target`), before any warmup or
    #: capture; None keeps the greedy block sampler, as does
    #: ``head_and_sample(..., greedy=True)`` whatever is set. The branch is
    #: python, so a captured graph holds whichever side it was recorded with.
    draft_sampling: "DraftSampling | None" = None

    def init_block_fields(self, config) -> None:
        """The fields every standalone draft reads off its config alike: the
        block's mask id, the target layers it taps, and the Markov head.

        Call it where the draft registers its Markov head: registration order
        is ``named_parameters`` order, which dummy weight init walks.
        """
        self.noise_token_id = int(config.dspark_noise_token_id)
        self.target_layer_ids = tuple(config.dspark_target_layer_ids)
        self.markov_head = DSparkMarkovHead(
            int(config.vocab_size), int(config.dspark_markov_rank)
        )

    def prepare_block(self, metadata_builder, num_draft, scheduled_bs, running_bs):
        """Mask padded writes for models whose draft pass mutates private KV."""
        return

    @property
    def first_attention_layer_num(self) -> int:
        """``kv_cache_data`` key of this draft's first attention layer.

        A paged draft binds that layer on ``layers[0].self_attn.kv`` (a
        ``KVCacheBinding``); a draft whose attention module lives somewhere
        else (Kimi-K3's MLA draft) overrides this. Inline drafts that keep a
        private KV window never reach the call site.
        """
        return self.layers[0].self_attn.kv.layer_num

    def prepare_paged_block(
        self,
        attn_metadata,
        block_tables: torch.Tensor,  # [running_bs, W] page ids
        block_positions: torch.Tensor,  # [running_bs, T]
        slots: torch.Tensor,  # [running_bs, T] the block's KV write slots
        ctx_lens: torch.Tensor,  # [running_bs] anchor + 1 + T
        allocated_pages,  # [>= scheduled_bs] host, pages each request holds
        scheduled_bs: int,
        entry_tokens: int,  # tokens one block table id spans, the slots' unit
    ) -> None:
        """The per-step metadata only a non-MLA block attention reads, built
        outside the captured block from the proposer's paged block metadata.

        By default, where the draft holds an ``_alloc_cap``: keep the block
        inside the blocks each request was allocated. The block writes up to T
        positions past the anchor, which can run past the scheduler's
        allocation; that table column reads as block 0, another request's
        entry. Such positions are neither written (slot -1) nor read (the
        context is capped at the allocation), as MiniMax-M3.1's draft does.
        Every non-MLA draft holds one (``check_alloc_cap``).
        """
        alloc = self._alloc_cap.apply(
            allocated_pages, scheduled_bs, block_positions, slots, entry_tokens
        )
        torch.minimum(ctx_lens, alloc, out=ctx_lens)

    def check_alloc_cap(self) -> None:
        """Refuse a draft whose block attention is not MLA and that holds no
        ``_alloc_cap``: the proposer hands such a block to
        ``prepare_paged_block``, which keeps it inside each request's
        allocation through it. The proposer calls this once, where it builds
        the draft's block buffers, not each step."""
        if not self.block_attention_is_mla and self._alloc_cap is None:
            raise TypeError(
                f"{type(self).__name__}'s block attention is not MLA, so it must "
                "set `_alloc_cap` (an `AllocationCap`) in its __init__: "
                "`prepare_paged_block` caps the block at the allocation with it."
            )

    def write_context_kv(
        self,
        taps: Sequence[torch.Tensor],  # per tap [N, target_hidden]
        positions: torch.Tensor,  # [N] absolute positions
        slot_mapping: torch.Tensor | None = None,  # [N] paged-pool slots
        pcp_num_tokens: int | None = None,
    ) -> None:
        """Absorb one target forward's hidden states into this draft's KV.

        ``taps`` are the target's aux hidden states in tap order, as
        ``Drafter.aux_for`` serves them; under PP the leading entry may be
        several taps already joined, relayed from earlier stages. Joining
        them is the model's business, in ``project_context``.

        Where those rows land -- a private rolling window, a paged pool -- is
        the layer's business, not this method's. A paged layer writes at
        ``slot_mapping`` and ``positions`` (see
        :meth:`DSparkProposer.compute_draft_kv` for which slots); a window
        draft (DeepSeek-V4.1's) ignores both and addresses the rows by the
        live forward context's step, positions included.

        That makes the call site load-bearing: this must run while
        ``attn_metadata`` still describes the TARGET forward that produced
        ``taps``. A drafter that has already retargeted the metadata to
        its own block pass (see ``DSparkProposer._propose_with_draft``) is
        past the point where these rows can be placed.

        After a PCP row-split target prefill of ``pcp_num_tokens`` rows,
        each tap is only this rank's round-robin stripe of them
        (``pcp_aux_rows``); see ``write_split_context_kv``.
        """
        from atom.utils.forward_context import get_forward_context

        # warmup_model() runs at the end of ModelRunner.__init__, BEFORE
        # allocate_kv_cache(), so on a dummy run there is nothing to write into:
        # every layer's cache is still the empty init tensor and the store would
        # abort inside the cache kernels. Skipping is safe -- warmup discards
        # the draft's output. The block forward needs no such guard; it is also
        # the memory-profiling pass, so it must still run.
        if get_forward_context().context.is_dummy_run:
            return
        if pcp_num_tokens is not None:
            self.write_split_context_kv(taps, positions, pcp_num_tokens, slot_mapping)
            return
        ctx_hidden = self.project_context(taps)
        for layer in self.context_layers:
            layer.write_context_kv(ctx_hidden, positions, slot_mapping)

    def write_split_context_kv(
        self,
        taps_local: Sequence[torch.Tensor],  # this PCP rank's stripe of each tap
        positions: torch.Tensor,  # [num_tokens] absolute positions
        num_tokens: int,
        slot_mapping: torch.Tensor | None = None,
    ) -> None:
        """`write_context_kv` from this rank's stripe of the aux rows: gather
        every tap in one collective, then write as usual. A draft that projects
        its context KV row by row overrides this to gather the (smaller) KV
        rows instead."""
        from atom.distributed.pcp_utils import pcp_allgather_rerange_many

        taps = [t[:num_tokens] for t in pcp_allgather_rerange_many(list(taps_local))]
        self.write_context_kv(taps, positions, slot_mapping)

    @staticmethod
    def concat_taps(taps: Sequence[torch.Tensor]) -> torch.Tensor:
        """The taps as one ``[N, target_hidden * num_taps]`` tensor, for a
        projection that wants it; no copy when they arrive already joined."""
        return taps[0] if len(taps) == 1 else torch.cat(tuple(taps), dim=-1)

    #: The TP group ``fc``'s output columns are split over
    #: (``build_context_fc``); None: ``fc`` is replicated.
    _fc_group = None

    def build_context_fc(self, in_features: int, hidden: int) -> nn.Module:
        """The context projection ``fc`` [in_features -> hidden], BF16 (the
        drafts keep it an ignored layer). The aux taps arrive replicated, so
        under TP, where ``hidden`` splits evenly, each rank holds its share of
        the output columns and ``context_fc_out`` all-gathers them: no rank
        reads the whole weight. Else it is replicated."""
        from atom.model_ops import linear

        # The group `ColumnParallelLinear` itself splits over (linear's
        # `get_tp_group`), so the split and its gather read one lookup.
        group = linear.get_tp_group()
        split = group.world_size > 1 and hidden % group.world_size == 0
        self._fc_group = group if split else None
        self._fc_custom_ag = envs.ATOM_USE_CUSTOM_ALL_GATHER
        cls = linear.ColumnParallelLinear if split else linear.ReplicatedLinear
        return cls(in_features, hidden, bias=False, quant_config=None, prefix="fc")

    def context_fc_out(self, taps: Sequence[torch.Tensor]) -> torch.Tensor:
        """``fc(concat(taps))`` [N, hidden]: with ``fc``'s columns split over
        TP, every rank's gathered along the last dim (aiter's custom
        all-gather where it takes the size, NCCL past it)."""
        out = linear_out(self.fc(self.concat_taps(taps)))
        group = self._fc_group
        if group is None:
            return out
        dc = group.device_communicator
        ca = dc.ca_comm if dc is not None else None
        use_custom = self._fc_custom_ag and ca is not None and ca.should_custom_ag(out)
        return group.all_gather(out, use_custom=use_custom, dim=-1)

    def project_context(self, taps: Sequence[torch.Tensor]) -> torch.Tensor:
        """Fuse the target aux taps into one [N, hidden] context tensor,
        shared by every layer: ``hidden_norm(fc(concat(taps)))``.

        A target layer id is that layer's output, the residual stream before
        any final norm, which is what the standalone drafts are trained on.
        """
        return self.hidden_norm(self.context_fc_out(taps))

    @property
    def context_layers(self):
        """The layers that hold context KV, in order."""
        return self.layers

    def forward_spec(
        self,
        input_ids: torch.Tensor,  # [B] verified anchor token per request
        positions: torch.Tensor,  # flavor-defined, see `block_backbone`
        num_draft: "int | None" = None,
    ):
        """One DSpark block: parallel backbone pass + sequential Markov
        sampling. Returns ``(draft_token_ids [B, T], confidence | None)``.

        The composition of the two halves below, so the whole block and the
        captured block cannot drift apart: the proposer captures the backbone
        and runs the head as its epilogue."""
        return self.head_and_sample(
            self.block_backbone(input_ids, positions, num_draft),
            input_ids,
            num_draft,
        )

    def block_backbone(
        self,
        input_ids: torch.Tensor,  # [B] verified anchor token per request
        positions: torch.Tensor,  # flavor-defined, see below
        num_draft: int,
    ):
        """The parallel half: embed the block, run the layers, norm.

        Returns whatever this flavor's ``head_and_sample`` takes -- a hidden
        tensor, a tuple of them, its own business. Nothing in between looks
        inside: the proposer captures the backbone as a pass and the head as
        its epilogue, and hands one's return straight to the other.

        ``positions`` is the one argument the flavors disagree on: K3 takes the
        block's absolute positions ``[B*T]``, because its caller built the paged
        slot mapping from those exact numbers; V4 takes the anchor position
        ``[B]`` and expands inside its compiled region.
        ``DSparkProposer._block_positions`` is the only place that knows which.

        By default, the standalone drafts' block: ``[anchor, MASK, ...]`` of
        width T embedded, every layer over ``rope_positions(positions)`` (the
        ``[B*T]`` form), then ``final_norm``. Returns ``[B*T, hidden]``, flat,
        which is what the LM head takes, T = ``num_draft`` the block's width,
        the anchor's row among them. A flavor whose block differs (V4, V4.1)
        overrides this; DFlash2 runs it over its ``block_size`` rows and drops
        the anchor's row, which drafts nothing there, from what it returns.

        T positions in, T draft tokens out, the convention vLLM and SGLang use.
        (dflash.py's standalone ``spec_generate`` demo slices
        ``[:, -block_size+1:]`` instead; no production implementation does.)
        """
        hidden = self.embed_block(input_ids, num_draft)
        positions = self.rope_positions(positions)
        residual = None
        for layer in self.layers:
            hidden, residual = layer(positions, hidden, residual)
        hidden, _ = self.final_norm(hidden, residual)
        return hidden

    def fused_block_metadata_ok(self) -> bool:
        """Whether ``build_block_metadata`` serves this draft's block. A draft
        that returns True must provide it (see ``build_block_metadata``)."""
        return False

    def build_block_metadata(
        self,
        attn_metadata,
        block_tables: torch.Tensor,  # [running_bs, W] page ids
        anchor_positions: torch.Tensor,  # [running_bs] int64 out
        block_positions: torch.Tensor,  # [running_bs, T] int64 out
        slots: torch.Tensor,  # [running_bs, T] int64 out
        ctx_lens: torch.Tensor,  # [running_bs] int32 out
        allocated_pages,  # [>= scheduled_bs] host, or a device int32 tensor
        scheduled_bs: int,
        entry_tokens: int,
        pad_ctx_len: int,
        stage,  # (next_token_ids, positions, rows, ids_out): the anchors to stage
    ) -> None:
        """The block's whole paged metadata, anchors staged, in place of the
        proposer's generic build and ``prepare_paged_block``; called by
        `DSparkProposer._build_paged_block_metadata` only where
        ``fused_block_metadata_ok()`` (MiniMax-M3.1:
        `MiniMaxM3DSpark.build_block_metadata`)."""
        raise NotImplementedError(type(self).__name__)

    def embed_block(self, input_ids: torch.Tensor, block_width: int) -> torch.Tensor:
        """The default ``block_backbone``'s embedded block: ``[anchor, MASK,
        ...]``, ``block_width`` rows per request, the anchor's included,
        ``[B * block_width, hidden]``."""
        bs = input_ids.shape[0]
        draft_ids = input_ids.new_full((bs, block_width), self.noise_token_id)
        draft_ids[:, 0] = input_ids
        return self.embed_tokens(draft_ids.view(-1))

    def rope_positions(self, positions: torch.Tensor) -> torch.Tensor:
        """The positions the default ``block_backbone``'s layers rope at: the
        block's own, unless a draft's rope cache cannot reach them."""
        return positions

    def head_and_sample(
        self, out, anchor_ids: torch.Tensor, num_draft: int, *, greedy: bool = False
    ):
        """The sequential half: LM head, then Markov sampling over the block.

        ``out`` is what ``block_backbone`` returned; ``anchor_ids`` is the one
        argument whose shape says how many requests there are. ``greedy``
        takes the greedy sampler whatever ``draft_sampling`` holds; only a
        flavor with ``supports_lossless_draft`` is asked for it. By default a
        draft with no confidence head: ``(draft_token_ids [B, T], None)``.
        """
        base_logits = self.lm_head(out).view(anchor_ids.shape[0], num_draft, -1)
        return self._sample_block(base_logits, anchor_ids, greedy), None

    def _sample_block(
        self,
        base_logits: torch.Tensor,  # [B, T, V]
        anchor_ids: torch.Tensor,  # [B]
        greedy: bool = False,
    ) -> torch.Tensor:
        """Markov-biased left-to-right sampling over the already-computed block:
        the head's ``sample_block`` with this model's ``draft_sampling``, or
        with none when ``greedy``.

            logits_k <- U_k + B(x_{k-1}, .)
            x_k      <- argmax(logits_k)       (``greedy``, or ``draft_sampling`` None)
            x_k      <- sampled from the top of softmax(logits_k / T), its q
                        published for the accept rule   (lossless)

        Only this loop is sequential, and it is T tiny rank-256 matmuls rather
        than T backbone passes -- which is the entire point of DSpark.
        """
        return self.markov_head.sample_block(
            base_logits, anchor_ids, None if greedy else self.draft_sampling
        )

    def lossless_sample_shard(self) -> VocabShard | None:
        """The vocab shard the lossless block hands the sampled op
        (`DSparkMarkovHead.sample_block`'s ``shard``), or None where it hands
        it the whole vocab's logits. `DSparkLossless.bind_target` allocates
        the op's work by the same answer, so it is asked after load, once the
        draft shares its target's head. None here: ``head_and_sample`` scores
        the block with the gathered head."""
        return None

    def lossless_num_q_candidates(self) -> int:
        """Entries per stored q row this draft's sampled block fills
        (`SparseQStore`): the vocab's default top-n, or fewer where a
        flavor samples over its own shorter candidate set (Muse DFlash2 selector
        keeps 16)."""
        from atom.model_ops.spec_sampling.sparse_q_store import num_q_candidates_for

        return num_q_candidates_for(int(self.vocab_size))

    def lossless_draft_unsupported(self, device) -> str | None:
        """Why the loaded draft cannot run the fused sampled op, or None.
        Default: its Markov head's weights (`sampled_weights_unsupported`).
        Asked by `DSparkLossless.arm` before any serve."""
        from atom.model_ops.spec_sampling.draft.dspark_markov_sample import (
            sampled_weights_unsupported,
        )

        head = self.markov_head
        weights = [head.markov_w1.weight, head.markov_w2.weight]
        if weights[0].is_meta:
            # Built ahead of its weights, which then land on the drafter's
            # device: ask about weights like them there.
            weights = [
                torch.empty(0, *w.shape[1:], dtype=w.dtype, device=device)
                for w in weights
            ]
        return sampled_weights_unsupported(*weights)

    def allocate_lossless_work(
        self, owner, max_bs, vocab_size, logits_dtype, device, shard
    ):
        """The sampled op's work buffers, allocated once by
        `DSparkLossless.bind_target` for the max batch. Default: the fused
        Markov op's (`dspark_markov_sample_work`), this rank's own on a whole
        vocab and the TP group's on a sharded head. ``()`` where the block
        needs no work buffers (Muse DFlash2's candidate-selector walk)."""
        from aiter.dist.parallel_state import get_tp_group

        from atom.model_ops.spec_sampling.draft.markov_sample_launch import (
            dspark_markov_sample_work,
        )

        head = self.markov_head
        args = (
            owner,
            max_bs,
            vocab_size,
            head.markov_w1.weight,
            head.markov_w2.weight,
            logits_dtype,
            device,
        )
        if shard is None:
            return dspark_markov_sample_work(*args)
        return dspark_markov_sample_work(
            *args, get_tp_group().cpu_group, shard.tp_rank, shard.tp_size
        )

    def share_with_target(self, target_base: nn.Module, loaded: set) -> None:
        """Bind the embedding and LM head to the target's loaded instances.

        ``target_base`` is the target ``*ForCausalLM`` (ModelRunner unwraps a
        multimodal ``language_model`` wrapper first), whose embedding lives on
        ``.model``. The vocabularies must agree or the shared LM head would
        silently score the wrong rows.
        """
        # The head the draft scores with; embed_tokens may be a PPMissingLayer
        # under PP.
        target_vocab = int(target_base.lm_head.num_embeddings)
        if target_vocab != self.vocab_size:
            raise ValueError(
                f"{type(self).__name__} draft vocab {self.vocab_size} != target "
                f"vocab {target_vocab}. The draft shares the target's embedding "
                "and LM head, so the two must agree."
            )
        # A stage without the target's embedding binds its PPMissingLayer,
        # which the drafter's check_shared_embedding refuses.
        self.embed_tokens = target_base.model.embed_tokens
        self.lm_head = target_base.lm_head
