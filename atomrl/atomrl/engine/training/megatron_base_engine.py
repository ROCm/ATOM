# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Shared training logic for Megatron-Core engines.

The concrete native engine owns model construction, topology, and checkpoint
format. This base provides common forward, packed batching, log-prob, policy
loss, optimizer, scheduler, and data-parallel helpers.
"""

from __future__ import annotations

import logging
import math
import os
from contextlib import contextmanager, nullcontext
from typing import Any

import torch
import torch.distributed as dist

from atomrl.algorithms.loss_functions import (
    asymmetric_clip_loss,
    policy_gradient_loss,
    reduce_reported_loss,
    reference_kl_penalty,
    reference_kl_tokens,
)
from atomrl.algorithms.rollout_correction import (
    fill_unreported_log_probs,
    rollout_is_weights,
)
from atomrl.algorithms.score_centering import NO_SCORE_CENTERING, ScoreCentering
from atomrl.core.protocol import DataProto
from atomrl.core.types import AlgorithmName
from atomrl.engine.training.base_engine import BaseEngine
from atomrl.engine.training.bridges.gpt import GPTDims
from atomrl.engine.training.packing import selected_log_probs
from atomrl.utils.torch_functional import mm_bf16_f32, mm_f32_bf16

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("ATOMRL_LOGGING_LEVEL", "INFO"))


def _reported_row_loss(
    total: float,
    rows: int,
    algorithm: str,
    batch_num_tokens: int | None,
    loss_agg_mode: str,
) -> float:
    """Sum contributions with a batch denominator, average local row objectives."""
    if algorithm in (AlgorithmName.GRPO.value, AlgorithmName.DAPO.value) and (
        batch_num_tokens is not None
        or (
            algorithm == AlgorithmName.GRPO.value
            and loss_agg_mode.startswith("seq-mean-")
        )
    ):
        return reduce_reported_loss(total)
    return total / max(1, rows)


def _has_pi_old(t, r) -> bool:
    """Whether the batch's ``old_log_probs`` hold row `r`'s pi_old: with
    ``algorithm.skip_zero_advantage`` the log-prob pass may leave out the rows without advantage,
    and ``old_log_probs_rows`` marks the rows it computed."""
    rows = t.get("old_log_probs_rows")
    return rows is None or bool(rows[r])


def _response_mask_is_token_indexed(tensors: dict[str, torch.Tensor]) -> bool:
    """Whether response_mask uses token columns [S], rather than log-prob columns [S-1]."""
    response_mask = tensors.get("response_mask")
    input_ids = tensors.get("input_ids")
    return bool(
        response_mask is not None
        and input_ids is not None
        and response_mask.shape[-1] >= input_ids.shape[-1]
    )


def moe_dispatcher_kwargs(
    engine_config: dict[str, Any],
    *,
    tp: int,
    cp: int,
    sp: bool,
    max_tokens_per_gpu: int = 0,
) -> dict[str, Any]:
    """Map ``megatron_cfg`` dispatcher fields onto ``TransformerConfig``.

    Megatron-LM's pretrain script derives ``moe_mori_max_tokens_per_rank`` in
    ``validate_args``. AtomRL constructs ``TransformerConfig`` directly, so a
    MORI flex dispatcher must set that heap size here. Packed RL forwards use
    ``max_tokens_per_gpu`` as the per-rank token ceiling (then CP / SP).
    """
    dispatcher = str(engine_config.get("moe_token_dispatcher_type", "alltoall"))
    out: dict[str, Any] = {"moe_token_dispatcher_type": dispatcher}
    if dispatcher != "flex":
        return out
    backend = str(engine_config.get("moe_flex_dispatcher_backend") or "mori")
    out["moe_flex_dispatcher_backend"] = backend
    if backend != "mori":
        return out
    mori_max = engine_config.get("moe_mori_max_tokens_per_rank")
    if mori_max is None:
        budget = int(max_tokens_per_gpu or 0) or 21504
        if cp > 1:
            budget = (budget + cp - 1) // cp
        if sp and tp > 1:
            budget = (budget + tp - 1) // tp
        mori_max = budget
    out["moe_mori_max_tokens_per_rank"] = int(mori_max)
    kernel = engine_config.get("moe_mori_kernel_type")
    if kernel:
        out["moe_mori_kernel_type"] = str(kernel)
    logger.info(
        "MoE flex dispatcher: backend=mori moe_mori_max_tokens_per_rank=%s",
        out["moe_mori_max_tokens_per_rank"],
    )
    return out


# Scratch buffer used by the merged native-engine log-prob gap diagnostic.
_GAP_ROWS: list = []
_GAP_SENTINEL = "/tmp/atomrl_gap_dump_dir"


def _gap_dump_dir() -> str | None:
    directory = os.environ.get("ATOMRL_DUMP_LOGPROB_GAP")
    if directory:
        return directory
    try:
        with open(_GAP_SENTINEL) as sentinel:
            return sentinel.read().strip() or None
    except OSError:
        return None


def _accum_sc(acc: dict[str, float], sc_stats: dict[str, float]) -> None:
    """Sum one row's score-centering token sums (``sc/*_sum``, ``sc_tok``); a row's
    ``stats["sc"]``, empty when score centering is off."""
    for key, val in sc_stats.items():
        acc[key] = acc.get(key, 0.0) + val


# Sum / token-count pairs that ``_row_policy_loss`` adds: under
# force_on_policy_ratio what the skipped old-log-prob pass would report, the
# in-loss importance weights, and the response positions those weights found
# unreported (their share, and the mean log-prob filled in, which is ~0 for a
# token that really was certain); with a reference policy its KL. Returned as
# pairs because the controller averages each key over workers, which keeps
# sum / count exact.
_ROW_STAT_NAMES = ("tmpe", "ent", "ris", "refkl", "unrep", "unreplp")
_ON_POLICY_STATS = tuple(f"{n}_{p}" for n in _ROW_STAT_NAMES for p in ("sum", "tok"))

# Gradient-buffer elements _grads_finite checks at a time. torch.isfinite's
# temporaries grow with its input: over a whole 16 GiB FP32 buffer they took
# 28 GiB on top of it right before the optimizer step (ROCm PyTorch 2.10); a
# chunk of 2^26 elements takes 448 MiB, however large the buffers are.
_FINITE_CHECK_CHUNK = 1 << 26


def on_policy_metrics(sums: dict[str, float]) -> dict[str, float]:
    out = {}
    for name in _ROW_STAT_NAMES:
        if sums.get(f"{name}_tok", 0.0) > 0:
            out[f"{name}_sum"] = sums[f"{name}_sum"]
            out[f"{name}_tok"] = sums[f"{name}_tok"]
    return out


def force_gloo_dp_zero_gather(optimizer) -> None:
    """Make Megatron's dp_zero optimizer-state gather use gloo (CPU), not RCCL.

    ``sharded_param_state_dp_zero`` hard-codes ``use_gloo_comm=False``. On RCCL
    2.27.7 a world-size-7 ``torch.distributed.gather`` delivers only the first
    half of each non-root rank's tensor once it is >= ~256 MiB
    (ROCm/rocm-systems#16018), which saved checkpoints with zeroed main params and
    Adam moments.

    Every engine that saves ``dp_zero_gather_scatter`` optimizer state must call
    this, and :func:`check_main_params_match_model` after loading it.

    A workaround: remove it once the RCCL in the image carries the #16018 fix, or
    once ROCm/Megatron-LM exposes ``use_gloo_comm`` to the dist-checkpoint save so
    it can be set there instead of patched onto the optimizer.
    """
    for o in getattr(optimizer, "chained_optimizers", [optimizer]):
        # use_distributed_optimizer=false builds no dp_zero state and has no such
        # method; Megatron's chained save path skips those optimizers too.
        orig = getattr(o, "get_parameter_state_dp_zero", None)
        if orig is None or getattr(orig, "_atomrl_gloo", False):
            continue

        def _gloo(*args, _orig=orig, **kwargs):
            kwargs["use_gloo_comm"] = True
            return _orig(*args, **kwargs)

        _gloo._atomrl_gloo = True
        o.get_parameter_state_dp_zero = _gloo


def check_main_params_match_model(
    optimizer, rank: int, tag: str, rtol: float = 1e-2
) -> None:
    """Raise if the optimizer's fp32 main param shards disagree with the bf16 model
    params (they must match to bf16 rounding, ~4e-3 relative). A mismatch means the
    optimizer state was not restored, and the next step would copy it into the model.

    Either every rank raises or none does. The half-gather zeroes non-root ranks only,
    so raising locally would leave the healthy ranks in the caller's barrier until the
    collective watchdog fires, which buries the real error in a timeout.
    """
    worst, n, unchecked = 0.0, 0, 0
    for o in getattr(optimizer, "chained_optimizers", [optimizer]):
        mgs = getattr(o, "model_float16_groups", None)
        sgs = getattr(o, "shard_fp32_from_float16_groups", None)
        if mgs is None or sgs is None:
            continue  # not a Megatron distributed optimizer: nothing to compare
        for mg, sg in zip(mgs, sgs):
            for mp, sp in zip(mg, sg):
                r = o._get_model_param_range_map(mp)["param"]
                m = mp.detach().reshape(-1)[r.start : r.end].float()
                if m.numel() == 0:
                    continue
                if sp is None:
                    # use_precision_aware_optimizer -- which optimizer_cpu_offload
                    # turns on -- keeps the master weights in the optimizer (in
                    # pinned host memory when offloaded), not in this list.
                    sp = o._get_main_param_and_optimizer_states(mp).get("param")
                if sp is None or sp.numel() != m.numel():
                    unchecked += 1
                    continue
                s = sp.detach().reshape(-1).float().to(m.device)
                rel = float((m - s).abs().max() / (m.abs().max() + 1e-12))
                # A NaN shard is corrupt, but max() drops it (nan > x is False)
                # and so would the rtol test, so it would read as matching.
                worst = math.inf if math.isnan(rel) else max(worst, rel)
                n += 1

    # A shard that could not be compared is unverified, and one matching shard does
    # not vouch for it: a wrong-shaped master is exactly what a broken layout leaves.
    local_unreadable = unchecked > 0
    local_bad = worst > rtol
    any_unreadable, any_bad = local_unreadable, local_bad
    if dist.is_initialized():
        # Both failures go through the one collective, so a rank that fails either
        # way cannot leave the others waiting in it.
        flags = torch.tensor(
            [float(local_unreadable), float(local_bad)],
            device=("cuda" if dist.get_backend() == "nccl" else "cpu"),
        )
        dist.all_reduce(flags, op=dist.ReduceOp.MAX)
        any_unreadable, any_bad = bool(flags[0].item()), bool(flags[1].item())
    remedy = (
        "Checkpoints saved through the RCCL gather (before force_gloo_dp_zero_gather, "
        "ROCm/rocm-systems#16018) can carry zeroed optimizer state: resume from one "
        "saved since, or restart from the HF weights."
    )
    if local_unreadable:
        raise RuntimeError(
            f"rank {rank}: could not compare {unchecked} of {unchecked + n} main "
            f"param shards with the model {tag} (missing or wrong-shaped masters), "
            f"so the checkpoint's optimizer state is unverified. {remedy}"
        )
    if local_bad:
        raise RuntimeError(
            f"rank {rank}: optimizer main params do not match the model {tag} "
            f"(max relative diff {worst:.3e} over {n} shards); the checkpoint's "
            f"optimizer state is corrupt. {remedy}"
        )
    if any_bad or any_unreadable:
        raise RuntimeError(
            f"rank {rank}: the checkpoint's optimizer state failed the {tag} check "
            f"on another rank; this rank's {n} shards match (max relative diff "
            f"{worst:.3e}). {remedy}"
        )
    logger.info(
        "rank %d: main params match the model %s (max rel diff %.2e, %d shards)",
        rank,
        tag,
        worst,
        n,
    )


def drop_rope_tables() -> None:
    """Empty Megatron's per-length RoPE table caches before giving memory back.

    Dynamic microbatches populate Megatron's per-length LRU cache. A small
    live table can pin an entire allocator segment after training. Clearing
    the cache releases it and the next forward recomputes the same table.
    Subclasses such as YarnRotaryEmbedding (MLA models) cache their own
    ``forward``, so every loaded RotaryEmbedding class is cleared.
    """
    try:
        from megatron.core.models.common.embeddings.rotary_pos_embedding import (
            RotaryEmbedding,
        )
    except ImportError:
        return
    todo, seen = [RotaryEmbedding], set()
    while todo:
        cls = todo.pop()
        if cls in seen:
            continue
        seen.add(cls)
        todo.extend(cls.__subclasses__())
        clear = getattr(vars(cls).get("forward"), "cache_clear", None)
        if clear is not None:
            clear()


def _head_weight(weight: torch.Tensor, bf16: bool) -> torch.Tensor:
    return weight.to(torch.bfloat16) if bf16 else weight.float()


def _head_logits(hidden: torch.Tensor, w: torch.Tensor, bf16: bool) -> torch.Tensor:
    """``hidden @ w.T`` in fp32 for ``w`` from ``_head_weight``."""
    if bf16:
        import os

        if os.environ.get("KL_EXACT") == "1":
            from kl_fixed_bf import fixed

            return torch.cat(
                [
                    fixed(hidden.bfloat16().contiguous(), part, torch.bfloat16)
                    for part in w.chunk(4)
                ],
                1,
            ).float()
        return mm_bf16_f32(hidden.to(torch.bfloat16), w.t())
    return hidden.float() @ w.t()


class _HeadTokenLogProb(torch.autograd.Function):
    """``log p(target)`` under ``hidden @ weight.T / temperature``, a chunk of
    positions at a time, each chunk's logits recomputed in backward: never more
    than one ``[chunk, V]`` alive, where ``_FusedTokenLogProb`` keeps ``[L, V]``.
    ``bf16``: hidden and weight hold bf16 values, and the GEMMs run in bf16
    accumulating in fp32 (``mm_bf16_f32``; the gradients ``mm_f32_bf16``)."""

    @staticmethod
    def forward(ctx, hidden, weight, target, temperature, chunk, bf16):
        w = _head_weight(weight, bf16)
        out = torch.empty(hidden.shape[0], dtype=torch.float32, device=hidden.device)
        for s in range(0, hidden.shape[0], chunk):
            logits = _head_logits(hidden[s : s + chunk], w, bf16) / temperature
            tgt = logits.gather(-1, target[s : s + chunk].unsqueeze(-1)).squeeze(-1)
            import os

            if os.environ.get("KL_EXACT") == "1":
                from kl_normalizer import normalizer

                out[s : s + chunk] = tgt - normalizer(logits)
            else:
                out[s : s + chunk] = tgt - torch.logsumexp(logits, dim=-1)
        ctx.save_for_backward(hidden, weight, target)
        ctx.temperature, ctx.chunk, ctx.bf16 = temperature, chunk, bf16
        return out

    @staticmethod
    def backward(ctx, grad_lp):
        hidden, weight, target = ctx.saved_tensors
        t, chunk, bf16 = ctx.temperature, ctx.chunk, ctx.bf16
        w = _head_weight(weight, bf16)
        want_w = ctx.needs_input_grad[1]
        grad_h = torch.empty(hidden.shape, dtype=torch.float32, device=hidden.device)
        grad_w = (
            torch.zeros(weight.shape, dtype=torch.float32, device=weight.device)
            if want_w
            else None
        )
        for s in range(0, hidden.shape[0], chunk):
            h = hidden[s : s + chunk]
            g = torch.softmax(_head_logits(h, w, bf16) / t, dim=-1).neg_()
            g.scatter_add_(
                -1, target[s : s + chunk].unsqueeze(-1), torch.ones_like(g[:, :1])
            )
            g.mul_(grad_lp[s : s + chunk].unsqueeze(-1) / t)
            if bf16:
                grad_h[s : s + chunk] = mm_f32_bf16(g, w)
                if want_w:
                    grad_w.add_(mm_f32_bf16(g.t(), h.to(torch.bfloat16)))
            else:
                grad_h[s : s + chunk] = g @ w
                if want_w:
                    grad_w.addmm_(g.t(), h.float())
        return (
            grad_h.to(hidden.dtype),
            grad_w.to(weight.dtype) if want_w else None,
            None,
            None,
            None,
            None,
        )


class HeadLogits:
    """The logits ``hidden @ weight.T / temperature`` of ``hidden`` [L, d], never
    materialized: what a family whose last stage returns its final hidden states
    (``ModelSpec.output_head``) hands the log-prob helpers. Sliced along positions
    like the ``[L, V]`` tensor it stands for; at 32K positions and a 129K vocab
    that tensor is 17 GB in fp32 before its gradient. ``bf16``: as for
    ``_HeadTokenLogProb``."""

    def __init__(
        self,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        temperature: float,
        bf16: bool = False,
    ) -> None:
        self.hidden, self.weight, self.temperature, self.bf16 = (
            hidden,
            weight,
            temperature,
            bf16,
        )

    @property
    def shape(self) -> torch.Size:
        return torch.Size((self.hidden.shape[0], self.weight.shape[0]))

    @property
    def device(self) -> torch.device:
        return self.hidden.device

    def __getitem__(self, rows) -> HeadLogits:
        if not isinstance(rows, slice):
            raise TypeError("HeadLogits slices positions only")
        return HeadLogits(self.hidden[rows], self.weight, self.temperature, self.bf16)

    def sum(self) -> torch.Tensor:
        """A scalar on the autograd graph, for a loss of zero (`logits.sum() * 0.0`)."""
        return self.hidden.float().sum()

    def token_logprob(self, targets: torch.Tensor, chunk: int) -> torch.Tensor:
        return _HeadTokenLogProb.apply(
            self.hidden, self.weight, targets, self.temperature, chunk, self.bf16
        )

    @torch.no_grad()
    def logprob_entropy(self, targets: torch.Tensor, chunk: int, want_entropy: bool):
        w = _head_weight(self.weight, self.bf16)
        lps, ents = [], []
        for s in range(0, self.hidden.shape[0], chunk):
            import os

            scaled = (
                _head_logits(self.hidden[s : s + chunk], w, self.bf16)
                / self.temperature
            )
            if os.environ.get("KL_EXACT") == "1":
                from kl_normalizer import normalizer

                lsm = scaled - normalizer(scaled)[:, None]
            else:
                lsm = torch.log_softmax(scaled, dim=-1)
            lps.append(lsm.gather(-1, targets[s : s + chunk].view(-1, 1)).squeeze(-1))
            if want_entropy:
                ents.append(-(lsm.exp() * lsm).sum(-1))
        return torch.cat(lps), (torch.cat(ents) if want_entropy else None)


class _HostStash:
    """A device tensor's bytes in pinned host memory, in chunks of 1 GiB: torch rounds a pinned
    allocation up to a power of two, which for one 68 GB buffer would pin 128 GB."""

    CHUNK = 1 << 30

    def __init__(self, nbytes: int):
        self.nbytes = nbytes
        self.chunks = [
            torch.empty(
                min(self.CHUNK, nbytes - a),
                dtype=torch.uint8,
                pin_memory=torch.cuda.is_available(),
            )
            for a in range(0, nbytes, self.CHUNK)
        ]

    def save(self, flat: torch.Tensor) -> None:
        for a, chunk in zip(range(0, self.nbytes, self.CHUNK), self.chunks):
            chunk.copy_(flat[a : a + chunk.numel()], non_blocking=True)
        if flat.is_cuda:
            torch.cuda.current_stream(flat.device).synchronize()

    def load(self, flat: torch.Tensor) -> None:
        for a, chunk in zip(range(0, self.nbytes, self.CHUNK), self.chunks):
            flat[a : a + chunk.numel()].copy_(chunk, non_blocking=True)
        if flat.is_cuda:
            torch.cuda.current_stream(flat.device).synchronize()


class MegatronBaseEngine(BaseEngine):
    """Shared implementation for concrete Megatron-Core engines."""

    # Set by snapshot_reference_weights; overlap_param_gather by a subclass.
    _reference_weights: dict[str, torch.Tensor] | None = None
    _overlap_param_gather: bool = False
    _overlap_grad_reduce: bool = False

    def release_runtime_caches(self) -> None:
        drop_rope_tables()

    def largest_export_tensor_bytes(self, keep_fp32: bool = False) -> int:
        return self._recorded_export_tensor_bytes(keep_fp32)

    def __init__(
        self, model_config, engine_config, optimizer_config, model_name: str = ""
    ):
        super().__init__()
        self.model_config = (
            model_config if isinstance(model_config, dict) else vars(model_config)
        )
        self.engine_config = (
            engine_config if isinstance(engine_config, dict) else vars(engine_config)
        )
        self.optimizer_config = (
            optimizer_config
            if isinstance(optimizer_config, dict)
            else vars(optimizer_config)
        )
        self.model_name = model_name or self.model_config.get("local_path", "")
        self.module: torch.nn.Module | None = (
            None  # unwrapped GPTModel (eval fwd, save/load)
        )
        self._ddp: Any = None  # Megatron DistributedDataParallel wrapper
        self.optimizer: Any = None  # Megatron distributed optimizer
        self.lr_scheduler: Any = None  # Megatron OptimizerParamScheduler
        self._dims: GPTDims | None = None
        self.mode: str | None = None

    # -- offload (Ray path: never offload) --
    @property
    def is_param_offload_enabled(self) -> bool:
        return False

    @property
    def is_optimizer_offload_enabled(self) -> bool:
        return False

    def train_mode(self, **kwargs):
        return nullcontext()

    def _grad_buffers(self) -> list[Any]:
        if self._ddp is None:
            return []
        return [
            *getattr(self._ddp, "buffers", []),
            *getattr(self._ddp, "expert_parallel_buffers", []),
        ]

    def offload_params(self) -> float:
        """Move the DDP buffers' parameters to pinned host memory until `onload_params`, and
        free their device memory; return the bytes moved. For a colocated rollout that needs
        the device while the trainer waits: nothing reads a parameter between a weight sync
        and the next log-prob pass. Every parameter is a view of its buffer, so the storage is
        shrunk in place (as `release_grad_buffers` does) and the views come back with it.
        """
        moved = 0
        for buf in self._grad_buffers():
            storage = (
                buf.param_data.untyped_storage() if buf.param_data is not None else None
            )
            if storage is None or not storage.nbytes():
                continue
            stash = getattr(buf, "_atomrl_param_stash", None)
            if stash is None:
                stash = buf._atomrl_param_stash = _HostStash(storage.nbytes())
            stash.save(buf.param_data.view(torch.uint8))
            moved += storage.nbytes()
            storage.resize_(0)
        return float(moved)

    def onload_params(self) -> float:
        """Bring back what `offload_params` moved; return the bytes moved (0 if nothing was off)."""
        moved = 0
        for buf in self._grad_buffers():
            stash = getattr(buf, "_atomrl_param_stash", None)
            storage = (
                buf.param_data.untyped_storage() if buf.param_data is not None else None
            )
            if stash is None or storage is None or storage.nbytes():
                continue
            storage.resize_(stash.nbytes)
            stash.load(buf.param_data.view(torch.uint8))
            moved += stash.nbytes
        return float(moved)

    def eval_mode(self, **kwargs):
        return nullcontext()

    # ------------------------------------------------------------------
    def _rank(self) -> int:
        return dist.get_rank() if dist.is_initialized() else 0

    def get_data_parallel_size(self) -> int:
        try:
            from megatron.core import parallel_state as mpu

            return mpu.get_data_parallel_world_size()
        except (AssertionError, RuntimeError):
            return dist.get_world_size() if dist.is_initialized() else 1

    def get_data_parallel_rank(self) -> int:
        try:
            from megatron.core import parallel_state as mpu

            return mpu.get_data_parallel_rank()
        except (AssertionError, RuntimeError):
            return self._rank()

    def get_data_parallel_group(self):
        try:
            from megatron.core import parallel_state as mpu

            return mpu.get_data_parallel_group()
        except (AssertionError, RuntimeError):
            return dist.group.WORLD if dist.is_initialized() else None

    def to(
        self, device: str, model: bool = True, optimizer: bool = True, grad: bool = True
    ) -> None:
        return

    # ------------------------------------------------------------------
    def _forward_logits(
        self, ids: torch.Tensor, model=None, upcast: bool = True
    ) -> torch.Tensor:
        """Run the model on a single unpadded sequence -> logits [L, V] (float, or the
        model dtype with ``upcast=False``).

        ``model`` defaults to the unwrapped GPTModel (eval); pass ``self._ddp``
        during training so DDP grad hooks fire and grads land in the buffer.
        """
        m = model if model is not None else self.module
        L = ids.numel()
        inp = ids.view(1, L)
        pos = torch.arange(L, device=ids.device).view(1, L)
        out = m(input_ids=inp, position_ids=pos, attention_mask=None)
        logits = out.logits if hasattr(out, "logits") else out
        logits = logits.view(L, -1)
        return logits.float() if upcast else logits

    def _forward_logits_packed(
        self,
        ids_list,
        model=None,
        upcast: bool = True,
    ) -> tuple[torch.Tensor, list[int]]:
        """Packed varlen forward: concat ``ids_list`` (per-sequence 1D token tensors)
        into one [1,T] stream and run a single GPTModel forward with thd
        ``PackedSeqParams``. Returns ``(logits [T,V], offsets)`` (float, or the model
        dtype with ``upcast=False``) where
        ``offsets[i]:offsets[i+1]`` slices sequence ``i``'s logits.

        Rotary is applied per-segment by Megatron's thd path (via cu_seqlens);
        attention is isolated per-segment by flash_attn_varlen. So each sequence's
        logits are identical to a standalone forward (up to bf16 nondeterminism)."""
        from megatron.core.packed_seq_params import PackedSeqParams

        m = model if model is not None else self.module
        lens = [int(t.numel()) for t in ids_list]
        offsets = [0]
        for L in lens:
            offsets.append(offsets[-1] + L)
        T = offsets[-1]
        tokens = torch.cat([t.view(-1) for t in ids_list], dim=0).view(1, T)
        # per-segment position ids (0..L_i-1); ignored by thd rotary but kept correct.
        pos = torch.cat(
            [torch.arange(L, device=tokens.device) for L in lens], dim=0
        ).view(1, T)
        # Same token-count alignment the pipelined path applies (TP/SP scatter,
        # DSv4's compressor, and TE's assert_dim_for_fp8_exec under FP8). The pp
        # path padded for this and this one did not, so an FP8 run that happened
        # to take the dense path tripped TE instead.
        align = max(1, int(self._packed_token_align()))
        if align > 1 and T % align:
            pad = align - (T % align)
            # One extra cu_seqlens bin so attention stays isolated from the real
            # sequences, and the caller's `offsets` is left untouched so no layout
            # entry points into the pad and its logits are never read for loss.
            tokens = torch.cat([tokens.view(-1), tokens.new_zeros(pad)], dim=0).view(
                1, T + pad
            )
            pos = torch.cat(
                [pos.view(-1), torch.arange(pad, device=pos.device)], dim=0
            ).view(1, T + pad)
            padded_offsets = offsets + [offsets[-1] + pad]
        else:
            pad = 0
            padded_offsets = offsets
        cu = torch.tensor(padded_offsets, dtype=torch.int32, device=tokens.device)
        # Every bin, pad included. The pad bin can be longer than every real
        # sequence (a microbatch of short sequences with a large alignment pad),
        # and rotary/attention slice their tables to max_seqlen -- so taking the
        # max over real sequences only hands that bin a short slice.
        max_seqlen = self._packed_max_seqlen(padded_offsets, 1)  # cp == 1 on this path
        pp = PackedSeqParams(
            cu_seqlens_q=cu,
            cu_seqlens_kv=cu,
            max_seqlen_q=max_seqlen,
            max_seqlen_kv=max_seqlen,
            qkv_format="thd",
        )
        out = m(
            input_ids=tokens,
            position_ids=pos,
            attention_mask=None,
            packed_seq_params=pp,
        )
        logits = out.logits if hasattr(out, "logits") else out
        # Drop the pad bin's rows: callers index by `offsets`, which covers real tokens only.
        logits = logits.view(T + pad, -1)[:T]
        return (logits.float() if upcast else logits), offsets

    def _packed_token_align(self) -> int:
        """Token-count divisibility this packed forward must satisfy; 1 = no padding.

        Overridden by MegatronNativeEngine, which knows the run's TP/SP, DSv4 and
        FP8 constraints. A base hook rather than a getattr probe so the contract is
        visible here and a subclass cannot silently fail to provide it.
        """
        return 1

    @staticmethod
    def _packed_max_seqlen(local_offsets, cp: int) -> int:
        """``max_seqlen`` for PackedSeqParams: every cu_seqlens bin, pad included.

        Megatron sizes the RoPE table from this (``get_rotary_seq_len``), then
        ``_apply_rotary_pos_emb_thd`` slices ``freqs[:len]`` per bin. A trailing
        pad bin longer than ``max_seqlen`` therefore gets a short slice, and the
        packed freqs come out shorter than the activation. It only bites when the
        pad exceeds every real sequence, so a microbatch of short sequences is
        what exposes it.
        """
        bins = [
            (local_offsets[i + 1] - local_offsets[i]) * cp
            for i in range(len(local_offsets) - 1)
        ]
        return max(bins) if bins else 0

    def _build_bins(self, lengths: list[int], budget: int) -> list[list[int]]:
        """Greedy bin-packing of row indices into groups whose summed token length
        stays <= ``budget`` (a row longer than budget forms its own bin)."""
        if budget <= 0:
            budget = max(lengths) if lengths else 1
        order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
        bins: list[list[int]] = []
        bin_tokens: list[int] = []
        for i in order:
            Li = lengths[i]
            placed = False
            for b in range(len(bins)):
                if bin_tokens[b] + Li <= budget:
                    bins[b].append(i)
                    bin_tokens[b] += Li
                    placed = True
                    break
            if not placed:
                bins.append([i])
                bin_tokens.append(Li)
        return bins

    @staticmethod
    def _real_block(mask_row: torch.Tensor) -> tuple[int, int]:
        idx = mask_row.nonzero(as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            return 0, 0
        return int(idx[0].item()), int(idx.numel())

    # ---- memory-efficient log-prob helpers ----
    def _token_logprob_train(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        *,
        extra_ids: torch.Tensor | None = None,
        temperature: float = 1.0,
        chunk_rows: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Per-token log-prob ``[L]`` (fp32) with grad, of ``softmax(logits / T)``,
        plus the log-probs ``[L, k]`` at ``extra_ids`` (score centering's sampler
        head) under the same log-sum-exp per row, or ``None`` without them.

        Takes the model's bf16 logits directly: the op upcasts one row chunk at a
        time (``chunk_rows``, else ``log_probs_chunk_size``) and saves only the input
        for backward, so no fp32 ``[L, V]`` copy or softmax is kept. ``HeadLogits``
        (a family whose last stage returns its final hidden states) score through
        their head, at the temperature they were built with.
        """
        if isinstance(logits, HeadLogits):
            if extra_ids is not None or temperature != 1.0:
                raise NotImplementedError(
                    "HeadLogits carry their temperature and no sampler head"
                )
            cs = chunk_rows or self._logprob_chunk_size
            return logits.token_logprob(targets, cs if cs and cs > 0 else 1024), None
        if chunk_rows is None:
            cs = self._logprob_chunk_size
            chunk_rows = cs if cs and cs > 0 else max(1, logits.shape[0])
        ids = targets.view(-1, 1)
        if extra_ids is not None:
            ids = torch.cat([ids.long(), extra_ids.long()], dim=1)
        out = selected_log_probs(
            logits,
            ids,
            temperature=temperature,
            chunk_rows=chunk_rows,
            vocab_size=self._vocab_size,
        )
        return out[:, 0], (out[:, 1:] if extra_ids is not None else None)

    def _logprob_entropy_nograd(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        want_entropy: bool,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """No-grad per-token log-prob (+ optional entropy) of ``softmax(logits / T)``,
        chunked over the sequence. Takes the model's bf16 logits: each ``[chunk, V]``
        slice is upcast to fp32 and temperature-scaled here, so no full fp32 copy.
        ``HeadLogits`` score through their head, at the temperature they were built with.
        """
        if isinstance(logits, HeadLogits):
            if temperature != 1.0:
                raise NotImplementedError("HeadLogits carry their temperature")
            cs = (
                self._logprob_chunk_size
                if (self._logprob_chunk_size and self._logprob_chunk_size > 0)
                else 1024
            )
            return logits.logprob_entropy(targets, cs, want_entropy)
        cs = (
            self._logprob_chunk_size
            if (self._logprob_chunk_size and self._logprob_chunk_size > 0)
            else logits.shape[0]
        )
        cs = max(1, cs)
        lps, ents = [], []
        for s in range(0, logits.shape[0], cs):
            lg = logits[s : s + cs].float()
            if temperature != 1.0:
                lg = lg / temperature
            lsm = torch.log_softmax(lg, dim=-1)
            lps.append(lsm.gather(-1, targets[s : s + cs].view(-1, 1)).squeeze(-1))
            if want_entropy:
                ents.append(-(lsm.exp() * lsm).sum(-1))
        lp = torch.cat(lps, dim=0)
        ent = torch.cat(ents, dim=0) if want_entropy else None
        return lp, ent

    @staticmethod
    def _row_columns(t, r, start, Lm, dev) -> dict:
        """The per-token columns of row `r` from `start` that its loss reads -- ``old_lp``,
        ``mask`` (float), ``adv``, ``ris``, ``ref_lp``, ``rlp``, None where the batch has none --
        cut to their common width (at most `Lm`, the row's log-prob columns), kept as ``width``.
        """

        def _col(name, shift):
            x = t.get(name)
            if x is None:
                return None
            x = x[r].to(dev)
            s0 = start + (1 if shift else 0)
            return x[s0:].reshape(1, -1)

        cols = {
            "old_lp": _col("old_log_probs", shift=False),
            # Trainer masks are normally width S-1 and already aligned to log-prob
            # columns. Preserve compatibility with token-indexed width-S masks.
            "mask": _col("response_mask", shift=_response_mask_is_token_indexed(t)),
            "ris": _col("rollout_is_weights", shift=False),
            "ref_lp": _col("ref_log_probs", shift=False),
            "rlp": _col("rollout_log_probs", shift=False),
        }
        adv_t = t.get("advantages")
        if adv_t is None:
            cols["adv"] = None
        elif adv_t.dim() == 1:
            cols["adv"] = adv_t[r].to(dev).view(1, 1).expand(1, Lm).float()
        else:
            cols["adv"] = adv_t[r].to(dev)[start:].reshape(1, -1).float()
        width = min([Lm] + [v.shape[-1] for v in cols.values() if v is not None])
        cols = {k: (v[..., :width] if v is not None else None) for k, v in cols.items()}
        if cols["mask"] is not None:
            cols["mask"] = cols["mask"].float()
        cols["width"] = width
        return cols

    def _row_trains(self, t, r, start, length) -> bool:
        """Whether row `r` (`length` tokens from `start`) has a loss token of nonzero advantage.
        Without a KL or entropy term, a row without one adds exactly zero to the gradient.
        """
        cols = self._row_columns(t, r, start, length - 1, torch.device("cpu"))
        if cols["adv"] is None:
            return False
        nonzero = cols["adv"] != 0
        if cols["mask"] is not None:
            nonzero &= cols["mask"] != 0
        return bool(nonzero.any())

    def _skipped_row_stats(self, t, r, start, length) -> dict:
        """`_row_policy_loss`'s statistics for a row left out of the update for having no advantage:
        its loss tokens still count in ``ppo_kl_tok``, pg_clipfrac's denominator (none of them is
        clipped, and pi_old is the policy being updated, so its PPO-KL is 0), and its train-rollout
        gap is taken against pi_old where the batch has it. It counts as a row of zero loss in the
        mean loss reported."""
        stats = {
            "loss": 0.0,
            "n": 1,
            "ppo_kl_sum": 0.0,
            "ppo_kl_tok": 0.0,
            "rc_kl_sum": 0.0,
            "rc_kl_tok": 0.0,
            "sc": {},
            **dict.fromkeys(_ON_POLICY_STATS, 0.0),
            "clip_sum": 0.0,
        }
        cols = self._row_columns(t, r, start, length - 1, torch.device("cpu"))
        mask = cols["mask"]
        if mask is None:
            return stats
        tok = float(mask.sum())
        stats["ppo_kl_tok"] = tok
        if cols["old_lp"] is not None and cols["rlp"] is not None and _has_pi_old(t, r):
            from atomrl.workers.actor_worker import AtomActorWorker

            delta = (cols["rlp"] - cols["old_lp"]) * mask
            stats["rc_kl_sum"] = float(delta.sum())
            stats["rc_kl_tok"] = tok
            stats.update(AtomActorWorker._mismatch_metrics(delta, mask, tok))
        return stats

    def _row_policy_loss(
        self,
        t,
        r,
        start,
        token_lp,
        algo_name,
        cfg_fn,
        bnt,
        dp,
        loss_agg_mode,
        global_batch_size,
        head_lp=None,
        sc: ScoreCentering = NO_SCORE_CENTERING,
        token_ent=None,
        in_loss_is=None,
    ):
        """DAPO/PG loss + PPO-KL metrics for one sequence, given its (grad-carrying)
        per-token log-prob ``token_lp`` [1, Lm]. Returns ``(loss_tensor|None, stats|None)``.
        Shared by the packed and per-row training paths.

        ``sc`` applies score centering to that loss (a no-op when disabled);
        ``head_lp`` [1, Lm, k] are then the trainer log-probs at the sampler's head
        ids (the ``extra_ids`` of :meth:`_token_logprob_train`).

        With ``force_on_policy_ratio`` the old log-probs are ``token_lp``
        detached, so this forward also reports what the skipped old-log-prob
        pass would have: NeMo-RL's token_mult_prob_error against the rollout and,
        given the no-grad ``token_ent`` aligned with ``token_lp``, the entropy.
        ``in_loss_is`` (the rollout-correction settings) then forms the
        importance weights from them as well, as NeMo-RL does. Positions the
        rollout never reported take the detached log-probs first, as the
        trainer-side correction does (``fill_unreported_log_probs``)."""
        Lm = token_lp.shape[-1]
        dev = token_lp.device
        force_on_policy = bool(cfg_fn("force_on_policy_ratio", False))

        def _col(name, shift):
            x = t.get(name)
            if x is None:
                return None
            x = x[r].to(dev)
            s0 = start + (1 if shift else 0)
            return x[s0:].reshape(1, -1)

        old_lp = None if force_on_policy else _col("old_log_probs", shift=False)
        if old_lp is None and not force_on_policy:
            if not cfg_fn("old_log_prob_from_update", False):
                return None, None
            old_lp = token_lp.detach()
        # Trainer masks are normally width S-1 and already aligned to log-prob
        # columns. Preserve compatibility with token-indexed width-S masks.
        resp_mask = _col(
            "response_mask",
            shift=_response_mask_is_token_indexed(t),
        )
        adv_t = t.get("advantages")
        if adv_t is None:
            return None, None
        if not _has_pi_old(t, r):
            raise RuntimeError(
                f"row {r} trains but the batch left it out of the log-prob pass: "
                "the rows skipped there must be the ones without advantage"
            )
        if adv_t.dim() == 1:
            adv = adv_t[r].to(dev).view(1, 1).expand(1, Lm).float()
        else:
            adv = adv_t[r].to(dev)[start:].reshape(1, -1).float()
        ris = _col("rollout_is_weights", shift=False)
        ref_lp0 = _col("ref_log_probs", shift=False)
        rlp0 = _col("rollout_log_probs", shift=False)

        q_head0 = sc.q_head(t, r, start, dev)

        cand = [token_lp, adv]
        for v in (old_lp, resp_mask, ris, ref_lp0, rlp0):
            if v is not None:
                cand.append(v)
        for v in (head_lp, q_head0):
            if v is not None:
                cand.append(v[..., 0])
        Le = min(v.shape[-1] for v in cand)
        token_lp = token_lp[..., :Le]
        old_lp = token_lp.detach() if force_on_policy else old_lp[..., :Le]
        adv = adv[..., :Le]
        mask = resp_mask[..., :Le].float() if resp_mask is not None else None
        ris = ris[..., :Le] if ris is not None else None
        ref_lp = ref_lp0[..., :Le] if ref_lp0 is not None else None
        rlp = rlp0[..., :Le] if rlp0 is not None else None
        if getattr(self, "_kl_trace", None) is not None:
            self._kl_trace.add(r, start, token_lp, old_lp, rlp, mask)
        rlp_reported = rlp
        unreported = None
        if force_on_policy and in_loss_is and rlp is not None and q_head0 is None:
            rlp, unreported = fill_unreported_log_probs(
                rlp, old_lp, mask if mask is not None else torch.ones_like(old_lp)
            )
        if force_on_policy and in_loss_is:
            if rlp is None:
                raise RuntimeError(
                    "rollout IS in the loss needs the batch's rollout_log_probs, "
                    "which this training batch does not carry"
                )
            ris, _ = rollout_is_weights(
                old_lp - rlp,
                mask if mask is not None else torch.ones_like(old_lp),
                in_loss_is["rollout_is"],
                in_loss_is["rollout_is_threshold"],
                in_loss_is.get("rollout_is_seq_reduction", "sum"),
            )

        if algo_name == AlgorithmName.DAPO.value:
            clip_low = float(cfg_fn("clip_ratio_low", 0.2))
            clip_high = float(cfg_fn("clip_ratio_high", 0.28))
        elif algo_name == AlgorithmName.GRPO.value:
            clip_low = float(cfg_fn("clip_ratio", 0.2))
            clip_high = float(cfg_fn("clip_ratio_high", 0.28))
        else:
            clip_low = clip_high = float(cfg_fn("clip_ratio", 0.2))

        def clip_loss():
            if algo_name == AlgorithmName.DAPO.value:
                return asymmetric_clip_loss(
                    token_lp,
                    old_lp,
                    adv,
                    clip_low,
                    clip_high,
                    mask=mask,
                    clip_ratio_c=float(cfg_fn("clip_ratio_c", 0.0)),
                    batch_num_tokens=bnt,
                    dp_size=dp,
                    rollout_is_weights=ris,
                )
            if algo_name == AlgorithmName.GRPO.value:
                return asymmetric_clip_loss(
                    token_lp,
                    old_lp,
                    adv,
                    clip_low,
                    clip_high,
                    mask=mask,
                    batch_num_tokens=bnt,
                    dp_size=dp,
                    loss_agg_mode=loss_agg_mode,
                    global_batch_size=global_batch_size,
                    rollout_is_weights=ris,
                )
            return policy_gradient_loss(
                token_lp,
                old_lp,
                adv,
                clip_low,
                mask=mask,
            )

        loss, sc_stats = sc.policy_loss(
            clip_loss,
            algo_name=algo_name,
            token_lp=token_lp,
            head_lp=head_lp[:, :Le] if head_lp is not None else None,
            q_y=rlp,
            q_head=q_head0[:, :Le] if q_head0 is not None else None,
            advantages=adv,
            mask=mask,
            loss_agg_mode=loss_agg_mode,
            dp_size=dp,
            batch_num_tokens=bnt,
            global_batch_size=global_batch_size,
        )
        ref_kl = reference_kl_penalty(
            algo_name,
            cfg_fn,
            token_lp,
            ref_lp,
            mask=mask,
            loss_agg_mode=loss_agg_mode,
            dp_size=dp,
            batch_num_tokens=bnt,
            global_batch_size=global_batch_size,
        )
        if ref_kl is not None:
            loss = loss + ref_kl.coeff * ref_kl.value

        stats = {
            "loss": float(loss.detach()),
            "ppo_kl_sum": 0.0,
            "ppo_kl_tok": 0.0,
            "rc_kl_sum": 0.0,
            "rc_kl_tok": 0.0,
            "sc": sc_stats,
            **dict.fromkeys(_ON_POLICY_STATS, 0.0),
            "clip_sum": 0.0,
        }
        if mask is not None:
            with torch.no_grad():
                tok = float(mask.sum())
                stats["ppo_kl_sum"] = float(((old_lp - token_lp) * mask).sum())
                stats["ppo_kl_tok"] = tok
                if ref_kl is not None:
                    kl_tok = reference_kl_tokens(
                        token_lp.detach(), ref_lp, ref_kl.kl_type
                    )
                    stats["refkl_sum"] = float((kl_tok * mask).sum())
                    stats["refkl_tok"] = tok
                if force_on_policy and ris is not None:
                    stats["ris_sum"] = float((ris * mask).sum())
                    stats["ris_tok"] = tok
                # verl's pg_clipfrac: the tokens whose clipped term is the one taken
                ratio = torch.exp(token_lp - old_lp)
                clipped = ((adv > 0) & (ratio > 1 + clip_high)) | (
                    (adv < 0) & (ratio < 1 - clip_low)
                )
                stats["clip_sum"] = float((clipped.float() * mask).sum())
                if rlp is not None:
                    from atomrl.workers.actor_worker import AtomActorWorker

                    delta = (rlp - token_lp) * mask
                    stats["rc_kl_sum"] = float(delta.sum())
                    stats["rc_kl_tok"] = tok
                    stats.update(AtomActorWorker._mismatch_metrics(delta, mask, tok))
                if force_on_policy and rlp is not None:
                    # NeMo-RL's definition reads the rollout as reported: an
                    # exact 0.0 the fill took for a gap may be a real mismatch.
                    gap = (rlp_reported.float() - token_lp.float()).abs()
                    stats["tmpe_sum"] = float(torch.exp(gap[mask > 0]).sum())
                    stats["tmpe_tok"] = tok
                if unreported is not None:
                    filled = unreported.float()
                    stats["unrep_sum"] = float(filled.sum())
                    stats["unrep_tok"] = tok
                    stats["unreplp_sum"] = float((old_lp.float() * filled).sum())
                    stats["unreplp_tok"] = stats["unrep_sum"]
                if force_on_policy and token_ent is not None:
                    ent = token_ent[..., :Le].to(dev).float()
                    stats["ent_sum"] = float((ent * mask).sum())
                    stats["ent_tok"] = tok
        return loss, stats

    def _engine_flag(self, name: str) -> bool:
        return bool(self.engine_config.get(name, False))

    def _row_entropy_nograd(self, logits, targets, temperature: float = 1.0):
        """No-grad entropy [1, L] of ``softmax(logits / T)`` for one row, for the
        metrics that the old-log-prob pass reports and ``force_on_policy_ratio``
        skips."""
        with torch.no_grad():
            _, ent = self._logprob_entropy_nograd(
                logits.detach(), targets, True, temperature
            )
        return ent.view(1, -1)

    # ---- gradient buffers released between updates ----
    def _grad_buffer_tensors(self) -> list:
        ddp = self._ddp
        return [b.grad_data for b in (*ddp.buffers, *ddp.expert_parallel_buffers)]

    def release_grad_buffers(self) -> None:
        """Give the DDP gradient buffers' memory back between updates
        (``release_grads_between_updates``), for a colocated rollout to use.

        Nothing reads them between an optimizer step and the next update's
        ``zero_grad_buffer``; ``main_grad`` and the buckets are views of the
        same storage, which ``restore_grad_buffers`` sizes back."""
        if not self._engine_flag("release_grads_between_updates") or getattr(
            self, "_released_grad_nbytes", None
        ):
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        grads = self._grad_buffer_tensors()
        self._released_grad_nbytes = [g.untyped_storage().nbytes() for g in grads]
        for g in grads:
            g.untyped_storage().resize_(0)

    def restore_grad_buffers(self) -> None:
        nbytes = getattr(self, "_released_grad_nbytes", None)
        if not nbytes:
            return
        for g, n in zip(self._grad_buffer_tensors(), nbytes):
            g.untyped_storage().resize_(n)
            g.zero_()
        self._released_grad_nbytes = None

    # ---- frozen reference policy held by the actor ----
    def snapshot_reference_weights(self) -> None:
        """Keep this rank's current weights as the reference policy: on the GPU,
        or with ``reference_weights_on_cpu`` in pinned host memory, which gives
        their size back to a colocated rollout for a host round trip on each
        reference forward.

        Taken before the first update (and before a checkpoint resume), so the
        reference is the initial model. Refuses ``overlap_param_gather`` here,
        at setup, rather than at the first reference forward after a rollout."""
        self._refuse_overlap_param_gather()
        on_cpu = self._engine_flag("reference_weights_on_cpu")
        pin = on_cpu and torch.cuda.is_available()

        def keep(p: torch.Tensor) -> torch.Tensor:
            if not on_cpu:
                return p.detach().clone()
            host = torch.empty(p.shape, dtype=p.dtype, device="cpu", pin_memory=pin)
            return host.copy_(p.detach())

        with torch.no_grad():
            self._reference_weights = {
                name: keep(t) for name, t in self._reference_tensors()
            }

    def _reference_tensors(self):
        """What the reference policy keeps: every parameter, and the router's
        expert bias, a buffer that ``moe_router_enable_expert_bias`` updates
        every step and the top-k reads."""
        yield from self.module.named_parameters()
        for name, buf in self.module.named_buffers():
            if name.endswith("mlp.router.expert_bias"):
                yield name, buf

    @contextmanager
    def reference_weights(self):
        """Run the enclosed forwards with the reference weights in the model.

        The weights are exchanged in place, so parameter storage (and the DDP
        buffers it is a view of) never moves, and they are exchanged back on the
        way out, bit for bit."""
        if self._reference_weights is None:
            raise RuntimeError(
                "snapshot_reference_weights() must run before a reference forward."
            )
        self._refuse_overlap_param_gather()
        self._swap_reference_weights()
        try:
            yield
        finally:
            self._swap_reference_weights()

    def _refuse_overlap_param_gather(self) -> None:
        if self._overlap_param_gather:
            raise NotImplementedError(
                "a reference forward needs the updated weights gathered first; "
                "overlap_param_gather defers that into the next forward"
            )

    @torch.no_grad()
    def _swap_reference_weights(self) -> None:
        for name, t in self._reference_tensors():
            ref = self._reference_weights[name]
            cur = t.data.clone()
            t.data.copy_(ref)
            ref.copy_(cur)

    # ---- TE's cached FP8 weight copies ----
    def _requantize_fp8_weights(self) -> None:
        """Have every TE layer cast its FP8 weight afresh on its next forward,
        through megatron-core's ``MegatronModule.set_is_first_microbatch`` (a
        no-op unless the config quantizes).

        Under FP8 training TE keeps each layer's FP8 weight (and its transpose)
        across forwards and casts it again only while the layer's
        ``is_first_microbatch`` is set. Megatron's pipeline schedules set it on
        every call; the loops here do not, so without this every forward after
        the first -- the reference policy's, and each update's after an
        optimizer step -- would read the first forward's weights."""
        self.module.set_is_first_microbatch()

    def release_fp8_weight_caches(self) -> None:
        """Drop TE's cached FP8 weight copies between updates, for a colocated
        rollout to use. The next forward casts them again."""
        if not isinstance(self.module, torch.nn.Module):
            return
        for m in self.module.modules():
            workspaces = getattr(m, "_fp8_workspaces", None)
            if workspaces:
                workspaces.clear()

    # ---- engine-level compute_log_probs (actor delegates here) ----
    def engine_compute_log_probs(self, batch: DataProto) -> DataProto:
        self._requantize_fp8_weights()
        seqs = batch["input_ids"]
        B, S = seqs.shape
        am = batch.tensors.get("attention_mask")
        if am is None:
            am = torch.ones_like(seqs)
        want_ent = bool(batch.meta.get("calculate_entropy", False))
        temperature = float(batch.meta.get("temperature", 1.0) or 1.0)

        lp_out = torch.zeros(B, S, dtype=torch.float32)
        ent_out = torch.zeros(B, S, dtype=torch.float32) if want_ent else None
        self.module.eval()

        def _emit(r, start, L, seg_logits, ids_row):
            tok_lp, ent = self._logprob_entropy_nograd(
                seg_logits[:-1],
                ids_row[1:],
                want_ent,
                temperature=temperature,
            )  # [L-1]
            lp_out[r, start : start + L - 1] = tok_lp.cpu()
            if want_ent and ent is not None:
                ent_out[r, start : start + L - 1] = ent.cpu()

        with torch.no_grad():
            rows = []
            for r in range(B):
                start, L = self._real_block(am[r])
                if L >= 2:
                    rows.append((r, start, L))
            if self._dynamic_batch:
                budget = (
                    self._max_tokens_per_gpu if self._max_tokens_per_gpu > 0 else 21504
                )
                lengths = [L for (_, _, L) in rows]
                for bin_rows in self._build_bins(lengths, budget):
                    ids_list = [
                        seqs[rows[j][0], rows[j][1] : rows[j][1] + rows[j][2]].to(
                            "cuda"
                        )
                        for j in bin_rows
                    ]
                    # Model-dtype logits; _emit upcasts per chunk and applies temperature.
                    logits_packed, offsets = self._forward_logits_packed(
                        ids_list,
                        model=self.module,
                        upcast=False,
                    )
                    for k, j in enumerate(bin_rows):
                        r, start, L = rows[j]
                        _emit(
                            r,
                            start,
                            L,
                            logits_packed[offsets[k] : offsets[k + 1]],
                            ids_list[k],
                        )
            else:
                for r, start, L in rows:
                    ids = seqs[r, start : start + L].to("cuda")
                    logits = self._forward_logits(ids, upcast=False)  # [L,V]
                    _emit(r, start, L, logits, ids)
        tensors = {"log_probs": lp_out, "input_ids": batch["input_ids"]}
        if want_ent:
            tensors["entropy"] = ent_out
        return DataProto(tensors=tensors, meta=dict(batch.meta))

    # ---- engine-level DAPO/GRPO/SFT update (actor delegates here) ----
    def engine_update_policy(self, batch: DataProto) -> dict[str, float]:
        self._requantize_fp8_weights()
        if batch.batch_size == 0:
            return {"loss": 0.0, "lr": self._cur_lr(), "grad_norm": 0.0}
        meta = dict(batch.meta)
        if meta.get("task_type") == "sft":
            return self._engine_update_sft(batch)
        algo_name = str(meta.get("algorithm", "dapo")).lower()
        temperature = float(meta.get("temperature", 1.0) or 1.0)
        bnt = meta.get("batch_num_tokens")
        dp = int(meta.get("dp_size", self.get_data_parallel_size()) or 1)
        algo_cfg_full = meta.get("algo_config", {}) or {}
        _sub = algo_cfg_full.get(algo_name)
        _sub = _sub if isinstance(_sub, dict) else {}

        def _cfg(key, default):
            v = _sub.get(key, algo_cfg_full.get(key, default))
            return default if v is None else v

        t = batch.tensors
        seqs = t["input_ids"]
        am = t.get("attention_mask")
        if am is None:
            am = torch.ones_like(seqs)
        B, _S = seqs.shape
        loss_agg_mode = str(_cfg("loss_agg_mode", "token-mean"))
        global_batch_size = int(meta.get("global_batch_size") or B * dp)

        self.module.train()
        self._ddp.zero_grad_buffer()
        self.optimizer.zero_grad()

        loss_accum = 0.0
        ppo_kl_sum = 0.0
        ppo_kl_tok = 0.0
        rc_kl_sum = 0.0
        rc_kl_tok = 0.0
        clip_sum = 0.0
        n_rows = 0
        sc = ScoreCentering.from_algo_config(algo_cfg_full)
        sc_acc: dict[str, float] = {}
        force_on_policy = bool(_cfg("force_on_policy_ratio", False))
        on_policy_sums = dict.fromkeys(_ON_POLICY_STATS, 0.0)

        def _accum(stats):
            nonlocal loss_accum, ppo_kl_sum, ppo_kl_tok, rc_kl_sum, rc_kl_tok, clip_sum, n_rows
            loss_accum += stats["loss"]
            n_rows += 1
            ppo_kl_sum += stats["ppo_kl_sum"]
            ppo_kl_tok += stats["ppo_kl_tok"]
            rc_kl_sum += stats["rc_kl_sum"]
            rc_kl_tok += stats["rc_kl_tok"]
            clip_sum += stats.get("clip_sum", 0.0)
            _accum_sc(sc_acc, stats["sc"])
            for key in _ON_POLICY_STATS:
                on_policy_sums[key] += stats[key]

        def _row_lp(seg_logits, ids_row, r, start):
            """(token_lp [1, L-1], head_lp [1, L-1, k] | None) for one row."""
            tok, head = self._token_logprob_train(
                seg_logits,
                ids_row,
                extra_ids=sc.head_ids(
                    t, r, start, seg_logits.shape[0], seg_logits.device
                ),
                temperature=temperature,
                chunk_rows=sc.chunk_rows,
            )
            return tok.view(1, -1), (head.unsqueeze(0) if head is not None else None)

        # Collect valid (non-empty) rows.
        rows = []
        for r in range(B):
            start, L = self._real_block(am[r])
            if L >= 2:
                rows.append((r, start, L))

        overlap = self._overlaps_grad_reduce()
        if self._dynamic_batch:
            # ---- dynamic-batch packing: concat rows into varlen forwards ----
            budget = self._max_tokens_per_gpu if self._max_tokens_per_gpu > 0 else 21504
            lengths = [L for (_, _, L) in rows]
            bins = self._build_bins(lengths, budget)
            for b, bin_rows in enumerate(bins):
                last = b == len(bins) - 1
                ids_list = [
                    seqs[rows[j][0], rows[j][1] : rows[j][1] + rows[j][2]].to("cuda")
                    for j in bin_rows
                ]
                # Model-dtype [T,V] logits: the log-prob op upcasts per row chunk and
                # applies temperature, so no full fp32 copy (12 GiB at T=21.5K) exists.
                logits_packed, offsets = self._forward_logits_packed(
                    ids_list,
                    model=self._ddp,
                    upcast=False,
                )
                bin_loss = None
                for k, j in enumerate(bin_rows):
                    r, start, _L = rows[j]
                    seg = logits_packed[offsets[k] : offsets[k + 1]]  # [L,V]
                    token_lp, head_lp = _row_lp(seg[:-1], ids_list[k][1:], r, start)
                    token_ent = (
                        self._row_entropy_nograd(seg[:-1], ids_list[k][1:], temperature)
                        if force_on_policy
                        else None
                    )
                    loss, stats = self._row_policy_loss(
                        t,
                        r,
                        start,
                        token_lp,
                        algo_name,
                        _cfg,
                        bnt,
                        dp,
                        loss_agg_mode,
                        global_batch_size,
                        head_lp=head_lp,
                        sc=sc,
                        token_ent=token_ent,
                        in_loss_is=meta.get("in_loss_rollout_is"),
                    )
                    if loss is None:
                        continue
                    bin_loss = loss if bin_loss is None else bin_loss + loss
                    _accum(stats)
                if bin_loss is None and last and overlap:
                    # The last backward issues the reduce-scatter, so it must run.
                    bin_loss = logits_packed.sum() * 0.0
                if bin_loss is not None:
                    if overlap and not last:
                        with self._ddp.no_sync():
                            bin_loss.backward()
                    else:
                        bin_loss.backward()
        else:
            # ---- per-sequence forward (original path) ----
            for i, (r, start, L) in enumerate(rows):
                last = i == len(rows) - 1
                ids = seqs[r, start : start + L].to("cuda")
                logits = self._forward_logits(
                    ids, model=self._ddp, upcast=False
                )  # [L,V] (grad)
                token_lp, head_lp = _row_lp(logits[:-1], ids[1:], r, start)  # [1,L-1]
                token_ent = (
                    self._row_entropy_nograd(logits[:-1], ids[1:], temperature)
                    if force_on_policy
                    else None
                )
                loss, stats = self._row_policy_loss(
                    t,
                    r,
                    start,
                    token_lp,
                    algo_name,
                    _cfg,
                    bnt,
                    dp,
                    loss_agg_mode,
                    global_batch_size,
                    head_lp=head_lp,
                    sc=sc,
                    token_ent=token_ent,
                    in_loss_is=meta.get("in_loss_rollout_is"),
                )
                if loss is None:
                    if not (last and overlap):
                        continue
                    loss, stats = logits.sum() * 0.0, None
                if overlap and not last:
                    with self._ddp.no_sync():
                        loss.backward()
                else:
                    loss.backward()
                if stats is not None:
                    _accum(stats)

        grad_norm = self._optimizer_step()
        lr = self._sched_step()
        metrics = {
            # Sum rows normalized by the batch's tokens, average rows normalized
            # on their own, as the pipeline paths report.
            "loss": _reported_row_loss(
                loss_accum, n_rows, algo_name, bnt, loss_agg_mode
            ),
            "lr": lr,
            "grad_norm": grad_norm,
            **self._skip_metrics(),
        }
        if ppo_kl_tok > 0:
            metrics["ppo_kl_sum"] = ppo_kl_sum
            metrics["ppo_kl_tok"] = ppo_kl_tok
            metrics["clip_sum"] = clip_sum
        if rc_kl_tok > 0:
            metrics["rollout_corr_kl_sum"] = rc_kl_sum
            metrics["rollout_corr_kl_tok"] = rc_kl_tok
        metrics.update(sc_acc)
        metrics.update(on_policy_metrics(on_policy_sums))
        return metrics

    def _engine_update_sft(self, batch: DataProto) -> dict[str, float]:
        """SFT training update: forward → log_probs → NLL → backward.

        Uses global token-mean normalization with cross-DP all-reduce,
        matching the FSDP2 path's ``sft_loss()`` behavior.
        """
        if self._overlaps_grad_reduce():
            raise NotImplementedError(
                "overlap_grad_reduce is not wired into the SFT update: its rows can "
                "skip the backward that would issue the reduce-scatter"
            )
        meta = dict(batch.meta)
        t = batch.tensors
        seqs = t["input_ids"]
        am = t.get("attention_mask")
        if am is None:
            am = torch.ones_like(seqs)
        loss_masks = t["loss_mask"]
        B, _S = seqs.shape
        dp = int(meta.get("dp_size", self.get_data_parallel_size()) or 1)

        self.module.train()
        self._ddp.zero_grad_buffer()
        self.optimizer.zero_grad()

        rows = []
        for r in range(B):
            start, L = self._real_block(am[r])
            if L >= 2:
                rows.append((r, start, L))

        # Global token count for token-mean normalization (cross-DP all-reduce).
        local_tokens = sum(
            float(loss_masks[r, start + 1 : start + L].sum()) for r, start, L in rows
        )
        num_tokens_t = torch.tensor(local_tokens, device="cuda")
        dp_group = self.get_data_parallel_group()
        if dp_group is not None and dist.is_initialized():
            dist.all_reduce(num_tokens_t, group=dp_group)
        global_num_tokens = max(int(num_tokens_t.item()), 1)

        loss_accum = 0.0
        token_accum = local_tokens

        for r, start, L in rows:
            ids = seqs[r, start : start + L].to("cuda")
            logits = self._forward_logits(ids, model=self._ddp)
            token_lp = self._token_logprob_train(logits[:-1], ids[1:])

            mask = loss_masks[r, start + 1 : start + L].to(token_lp.device).float()
            Le = min(token_lp.shape[0], mask.shape[0])
            token_lp = token_lp[:Le]
            mask = mask[:Le]

            if mask.sum() < 1:
                del logits, token_lp
                continue
            loss = -(token_lp * mask).sum() / global_num_tokens * dp
            loss.backward()

            loss_accum += float(-(token_lp.detach() * mask).sum())
            del logits, token_lp, loss

        torch.cuda.empty_cache()
        grad_norm = self._optimizer_step()
        lr = self._sched_step()
        avg_loss = loss_accum / max(token_accum, 1)
        return {
            "loss": avg_loss,
            "sft_loss": avg_loss,
            "num_tokens": token_accum,
            "lr": lr,
            "grad_norm": grad_norm,
            **self._skip_metrics(),
        }

    def _nan_scan(self, losses) -> None:
        """Report non-finite grads BEFORE the reduce-and-clip inside optimizer.step().

        ``optimizer.step()`` returns an already-global grad_norm, so a NaN there
        says only "somewhere on some rank". This runs per rank on the local
        gradients right after the backward, which distinguishes: a bad forward
        (non-finite microbatch loss), one bad layer, one bad rank, or everything.
        Opt-in via ATOMRL_NAN_SCAN=1 -- it walks every parameter.
        """
        if os.environ.get("ATOMRL_NAN_SCAN", "0") != "1":
            return
        rank = self._rank()
        bad_loss = []
        for i, l in enumerate(losses or []):
            for k, v in (l.items() if isinstance(l, dict) else [("loss", l)]):
                if torch.is_tensor(v) and not torch.isfinite(v).all():
                    bad_loss.append(f"mb{i}:{k}")
        offenders, n_params, n_with_grad = [], 0, 0
        for name, prm in self.module.named_parameters():
            n_params += 1
            g = getattr(prm, "main_grad", None)
            src = "main_grad"
            if g is None:
                g, src = prm.grad, "grad"
            if g is None:
                continue
            n_with_grad += 1
            if not torch.isfinite(g).all():
                offenders.append(
                    f"{name}[{src}] nan={int(torch.isnan(g).sum())} "
                    f"inf={int(torch.isinf(g).sum())}/{g.numel()}"
                )
        print(
            f"[NAN_SCAN rank={rank}] params={n_params} with_grad={n_with_grad} "
            f"bad_microbatch_loss={bad_loss or 'none'} "
            f"non_finite_grads={len(offenders)}"
            + (
                "".join(
                    "\n  [NAN_SCAN rank=" + str(rank) + "] " + o for o in offenders[:8]
                )
                if offenders
                else ""
            ),
            flush=True,
        )

    def _overlaps_grad_reduce(self) -> bool:
        return self._overlap_grad_reduce

    def _optimizer_step(self) -> float:
        """Reduce grads across DP (+reduce-scatter for the distributed optimizer),
        then step the Megatron distributed optimizer."""
        self._nan_scan(None)
        from megatron.core.distributed import finalize_model_grads

        finalize_model_grads([self._ddp])
        update_successful, grad_norm, _num_zeros = self._step_optimizer()
        if not update_successful and not self._update_skipped:
            logger.warning("optimizer.step reported update_successful=False")
        return float(grad_norm) if grad_norm is not None else 0.0

    def _grads_finite(self) -> bool:
        """Whether every rank's gradients are finite: the DDP gradient buffers
        after the reduce, before the optimizer copies them into its main grads.

        The buffers are checked ``_FINITE_CHECK_CHUNK`` elements at a time with
        the flag kept on the device, so the check holds one chunk's temporaries
        at most and syncs with the host once, after the all-reduce."""
        grads = self._grad_buffer_tensors()
        dev = grads[0].device if grads else torch.device("cpu")
        bad = torch.zeros((), dtype=torch.bool, device=dev)
        for g in grads:
            flat = g.view(-1)
            for start in range(0, flat.numel(), _FINITE_CHECK_CHUNK):
                chunk = flat[start : start + _FINITE_CHECK_CHUNK]
                bad |= ~torch.isfinite(chunk).all()
        flag = bad.to(torch.float32)
        if dist.is_available() and dist.is_initialized():
            # On NCCL the all-reduce is ordered after the chunk checks on the
            # current stream, so it reads the final ``bad``.
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return not bool(flag)

    def _step_optimizer(self):
        """``optimizer.step()``. BF16 training has no loss scaler, so Megatron
        applies a non-finite gradient and the weights are lost from that update
        on; with ``skip_nonfinite_grad`` such an update is skipped instead, and
        the LR schedule holds, as Megatron does for an fp16 overflow."""
        self._update_skipped = False
        if self._engine_flag("skip_nonfinite_grad") and not self._grads_finite():
            self._update_skipped = True
            self._nonfinite_updates_skipped = (
                getattr(self, "_nonfinite_updates_skipped", 0) + 1
            )
            logger.warning(
                "non-finite gradient: update skipped (%d so far)",
                self._nonfinite_updates_skipped,
            )
            return False, float("nan"), None
        return self.optimizer.step()

    def _skip_metrics(self) -> dict[str, float]:
        if not self._engine_flag("skip_nonfinite_grad"):
            return {}
        skipped = getattr(self, "_update_skipped", False)
        return {"nonfinite_update_skipped": float(skipped)}

    def _cur_lr(self) -> float:
        try:
            return float(self.optimizer.param_groups[0]["lr"])
        except (TypeError, ValueError):
            return 0.0

    def _sched_step(self) -> float:
        skipped = getattr(self, "_update_skipped", False)
        if self.lr_scheduler is not None and not skipped:
            self.lr_scheduler.step(increment=1)
        return self._cur_lr()

    def lr_scheduler_step(self) -> float:
        return self._cur_lr()
