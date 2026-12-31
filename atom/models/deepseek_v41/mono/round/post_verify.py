# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A served verify step's verdict and Engram cursor commit inside the target graph (the V4.1 mono hi hook,
``ATOM_DSV41_MONO_HI``): the forward's head output.

After the target graph a verify step runs, on ATOM's path, the verdict (the rejection sampler on the logits' rows)
and Engram's cursor commit (``TentativeState.commit``: ``_commit_cursors``). On a served step both read only device
state: the head's id a token (the hook's verify head, greedy or one sample a sampled token) and the tentative staging
plane. The hook launches them as one kernel (``_post_verify_kernel``, a program a request, each request's tokens at
once) at the
end of its forward (``HiLayers.end_step``), so a captured graph replays it:

- the verdict on the head's ids (ATOM's greedy / synthetic rejection kernels' arithmetic), the width's verify / bonus
  tokens and draft counts laid out as the served step lays them (``batch_size`` requests of ``num_tokens_per_req``
  tokens: ``num_tokens_per_req - 1`` drafts and a bonus token each), into persistent outputs a width (the output ids
  [batch_size, num_tokens_per_req] and the verdict [3, batch_size], as the rejection sampler lays them out); under forced acceptance the uniforms are seeded from the hook's launch-tag step (bumped by every
  forward: the same on every TP rank);
- the commit: each live request's accepted prefix's candidate cursor (ATOM's tentative staging plane, written on
  the device on served steps) into its slot's Engram cursor (a padding request of a bs-B graph commits nothing: its
  slot entry is padding, which names some other slot).

The outputs (``output``, read by ``HiLayers.token_ids``) are recorded with the forward. The runner takes them for its
step's requests (the first of the width's) where they stand for the step, else ATOM's path runs on the logits. The
commit (``commit_speculative_state``) then skips its launch exactly when the anchors it commits are these outputs' (``PostVerify.committed``): the runner took them, and the kernel committed them; on any
other step ATOM's commit rewrites the cursor, so the in-graph write it never asked for is overwritten. The ids that
feed the next step are not staged here: the runner broadcasts the output ids over TP and gathers each request's next
id from them, and the DSpark proposer stages its anchors from those, as on ATOM's logits path. The outputs are a
width's fixed addresses, read after the step by the runner's side-stream copies (the sampled ids, the verdict counts)
with no reverse wait, as ``send_draft_token_ids_to_cpu`` reads the draft graph's: the replay that rewrites them is the
next target forward's end, a draft pass and a whole forward later on the default stream.
"""

from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl

from atom.model_ops.rejection_sampler import (
    _SYNTHETIC_RNG_BASE_SEED,
    _get_synthetic_cond_rates,
)
from atom.model_ops.verify_ids import IdVerifier, VerifyOutput
from atom.model_ops.verify_kernels import _verify_by_ids
from atom.models.deepseek_v41.mono.hi_bridge import REQ_LIVE

logger = logging.getLogger("atom")


@triton.jit(do_not_specialize=["num_spec_steps", "seed_base"])
def _post_verify_kernel(
    out_ptr, verify_outcome_ptr, cu_ptr, input_ids_ptr, target_idx_ptr, bonus_idx_ptr, head_ids_ptr, cond_rates_ptr,
    step_ptr, used_seed_ptr, cursor_ptr, cursor_stride, staging_ptr, staging_req_stride, staging_row_stride, starts_ptr,
    slots_ptr, live_ptr, num_spec_steps, seed_base,
    WIDTH: tl.constexpr, BLOCK: tl.constexpr, SP: tl.constexpr, SYNTHETIC: tl.constexpr, SHADOW: tl.constexpr,
):  # fmt: skip
    """Program b, request b: the verdict (ATOM's rejection kernels' arithmetic, its rows at once: the first rejected
    position is a min over the rows) and the commit (request b's accepted prefix's candidate cursor,
    ``staging[b, anchor - start]``, into ``cursor[slot]`` when ``live_ptr[b]`` (the hook's request word: not a padding
    request); ``SHADOW``: into ``cursor[b]``, the check's rows). The uniforms' seed is ``seed_base`` + the hook's
    launch-tag step (bumped by every forward's begin-step: the same on every TP rank), recorded in
    ``used_seed_ptr``."""
    b = tl.program_id(0)
    seed = seed_base + tl.load(step_ptr).to(tl.int64)
    if b == 0:
        tl.store(used_seed_ptr, seed)
    anchor = _verify_by_ids(
        out_ptr, verify_outcome_ptr, cu_ptr, input_ids_ptr, target_idx_ptr, bonus_idx_ptr,
        head_ids_ptr, cond_rates_ptr, seed, b, num_spec_steps,
        SP=SP, SYNTHETIC=SYNTHETIC,
    )  # fmt: skip
    cols = tl.arange(0, BLOCK)
    keep = cols < WIDTH
    prefix = anchor - tl.load(starts_ptr + b)
    crow = tl.load(
        staging_ptr + b * staging_req_stride + prefix * staging_row_stride + cols,
        mask=keep,
    )
    if SHADOW:
        dst = b.to(tl.int64)
    else:
        dst = tl.load(slots_ptr + b).to(tl.int64)
    if (
        tl.load(live_ptr + b) != 0
    ):  # (a padding request's slot entry names some other request's slot, or a free one)
        tl.store(cursor_ptr + dst * cursor_stride + cols, crow, mask=keep)


class PostVerify:
    """The hook's in-graph post-verify (module docstring): a width's persistent outputs and constant token layout, its
    launch from the hook's forward, its outputs as the forward's head output and the commit's skip.
    """

    def __init__(self, widths, split, device):
        self.split = split
        self.seed_base = _SYNTHETIC_RNG_BASE_SEED
        self.used_seed = torch.zeros(1, dtype=torch.int64, device=device)
        self.launched = set()
        # a width's token layout and outputs (its own kernel launches them)
        self.bufs = {
            num_tokens: IdVerifier(*split[num_tokens], device) for num_tokens in widths
        }

    def launch(self, hook, cache, step, num_tokens: int) -> None:
        """At the end of a served forward (``HiLayers.end_step``; a capture records it): the kernel on this
        width's fixed buffers. Every input is a fixed address of this width: the head's ids, the step's input ids,
        query starts and slots, ATOM's cursor and tentative staging plane."""
        batch_size, num_tokens_per_req = self.split[num_tokens]
        bufs = self.bufs[num_tokens]
        sampler = (
            getattr(hook.runner, "rejection_sampler", None)
            if hook.runner is not None
            else None
        )
        if sampler is None or hook.step_ids is None:
            raise RuntimeError(
                "V4.1 mono hi post-verify: needs the runner's rejection sampler and the step's input ids"
            )
        rates = sampler.synthetic_acceptance_rates
        cond = (
            _get_synthetic_cond_rates(rates, self.used_seed.device)
            if rates is not None
            else bufs.out
        )
        staging, cursor = cache.tentative_staging.gpu, cache.cursor
        self.launched.add(num_tokens)
        _post_verify_kernel[(batch_size,)](
            bufs.out, bufs.spec_status, bufs.cu, hook.step_ids, bufs.target, bufs.bonus, hook.head_ids,
            cond, hook.step, self.used_seed, cursor, cursor.stride(0), staging, staging.stride(0), staging.stride(1),
            step.cu_seqlens_q, step.slots, hook.req[REQ_LIVE:], num_tokens_per_req - 1, self.seed_base,
            WIDTH=cache.cursor.shape[1], BLOCK=triton.next_power_of_2(cache.cursor.shape[1]),
            SP=triton.next_power_of_2(num_tokens_per_req), SYNTHETIC=rates is not None, SHADOW=False, num_warps=1,
        )  # fmt: skip

    def output(self, num_tokens: int) -> VerifyOutput:
        """The verify of a step of ``num_tokens`` tokens (``HiLayers.token_ids``)."""
        b = self.bufs[num_tokens]
        return VerifyOutput(b.out, b.spec_status)

    def committed(self, metadata, anchors) -> bool:
        """The builder's commit (``HiRound.committed``) at ``anchors``: a step whose anchors are a width's in-graph
        verdict's (the runner took the forward's head output) committed in the graph (``_post_verify_kernel``); here
        only the bookkeeping ``cache.commit_tentative`` does. -> committed.
        """
        cache = metadata.cache
        pending = getattr(cache, "pending", None)
        if anchors is None or pending is None or not pending.staged_on_device:
            return False
        ptr = anchors.data_ptr()
        if not any(
            ptr == self.bufs[num_tokens].spec_status[2].data_ptr()
            for num_tokens in self.launched
        ):
            return False
        if pending.step is not metadata.step:
            raise RuntimeError("Tentative state was not prepared for this step")
        cache.pending = None
        return True
