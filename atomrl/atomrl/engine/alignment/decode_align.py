# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM rollout patches that make its logprobs equal the trainer's bit for bit.

Installed at interpreter start (``startup/sitecustomize.py``) in the ATOM Ray
actor and every EngineCore it spawns, only for ATOMRL_CONSISTENT=1 runs:

- Prefill and decode attention run aiter RoPE and the q_len=1 arithmetic of
  ``flash_attn_varlen_func`` (``qlen1_kernels``), the attention the packed
  trainer runs. Full-sequence causal varlen and the q_len=1 call disagree on
  some prompt lengths (0.06-0.18 on the first response token of a 354-token
  prompt). Decode keeps each layer's K/V in a pool of per-sequence slots and
  attends every sequence in one launch; ATOMRL_ALIGN_STATIC_DECODE=1 uses fixed
  index buffers so CUDA graphs can capture it.
- Sampled tokens are scored with float32 ``log_softmax``, the trainer's formula.
- BF16 ``TunedGemm.mm`` is padded onto reproducible rows (``stable_mm``).
- Qwen3-MoE routed experts and gates run the trainer's batch-invariant
  kernels (``align_moe``).
- The scheduler's freed and preempted requests release their pool slots.
"""

import logging
import os
import sys

import aiter.rotary_embedding as aiter_rope
import torch

from atom.config import get_current_atom_config
from atom.model_ops.rotary_embedding import RotaryEmbedding
from atomrl.engine.alignment import align_moe, qlen1_kernels
from atomrl.engine.import_hooks import after_import
from atomrl.lumen.models.qwen3.qwen3_atom import stable_mm
from atomrl.lumen.ops import aligned_bf16

logger = logging.getLogger("atomrl.alignment.decode")

# Concurrency model: each global below is read and written by one thread only,
# so there is no lock. ATOM calls Scheduler.schedule/postprocess/preempt from
# the engine core's one scheduling loop (its other threads only move socket
# messages) and ModelRunner.prepare_inputs/run_model from each worker's one
# forward loop. Scheduler and workers are separate processes: they share no
# objects, and the scheduler hands retirements to the workers inside the
# pickled batch. A caller that runs these hooks from several threads must add
# its own lock.

# One engine step, published from ModelRunner.prepare_inputs. Layers share it.
# req_ids, new token counts, context length after this step, row offset of
# each sequence in k_out. None while no real batch is active.
_step = None
# Requests whose KV was freed, as the worker knows them: the ids the scheduler
# stamped on the batch. _plan_step frees their slots and empties the set in the
# same prepare_inputs call, so an id is never applied to a later step.
_retired: set[int] = set()
# Scheduler process: request id -> batches that still carry it, oldest first.
# The scheduler does not hear back from the workers, so each id rides on this
# many batches and is then forgotten. One batch that reaches a worker is enough;
# a batch may never reach one (an idle tick), hence the margin.
_RETIRE_STAMPS = 256
# Most ids the scheduler keeps, and pickles on every batch. Past it the oldest
# is dropped, after riding _RETIRE_MAX / (retirements per batch) batches. Below
# _RETIRE_MAX / _RETIRE_STAMPS = 16 retirements per batch it is never reached.
_RETIRE_MAX = 4096
_sched_retired: dict[int, int] = {}
# An id that is retired again (re-preempted) is moved to the newest end with a full
# stamp count, because its slot has to be freed again. It still takes one entry, so
# repeated preemption of one request cannot crowd others out; only more than
# _RETIRE_MAX distinct requests retired inside one stamp window can evict an id, and
# that is logged once, because the evicted request's slot may then not be freed.
_warned_retire_evict = False
_capacity = 8192

# Each layer keeps its K/V history in one pool of fixed-size slots, so decode
# attends every sequence in one launch. Slot numbers and stored lengths are
# shared by all layers; _plan holds this step's indices, built once in
# prepare_inputs.
_slot_of: dict[int, int] = {}
_slot_len: dict[int, int] = {}
_free_slots: list[int] = []
_num_slots = 0
_plan = None
# ((step, cu_seqlens_q, cu_seqlens_k, keys), plan) of the current prefill, shared by its layers.
_prefill_plan = None


def reset_state() -> None:
    """Put every module-level singleton back to its import-time value.

    For a process that builds a second ATOM engine (a test suite, a multi-trial
    job): the first engine's requests, slots and plans must not leak into it.
    K/V pools hang off the attention modules and go with them. Never call it
    while a CUDA graph captured against ``_static`` can still replay.
    """
    global _step, _capacity, _num_slots, _plan, _prefill_plan, _static
    global _warned_retire_evict
    _step = None
    _retired.clear()
    _sched_retired.clear()
    _warned_retire_evict = False
    _capacity = 8192
    _slot_of.clear()
    _slot_len.clear()
    _free_slots.clear()
    _num_slots = 0
    _plan = None
    _prefill_plan = None
    _static = None
    _paged_write_skipped.clear()
    _flags.clear()


def _step_spans(new_tokens, ends):
    """(row_start, row_end, hist_start, hist_end) for each sequence.

    ``ends`` is the context length after this step. The new rows are the tail,
    so a later prefill chunk writes after the rows already stored and a longer
    prompt does not need another code change.
    """
    spans = []
    row = 0
    for new, end in zip(new_tokens, ends):
        new = int(new)
        end = int(end)
        if new < 0 or end < new:
            raise ValueError(
                f"decode step has {new} new tokens for a context of {end}; "
                "the new rows must be a tail of the context"
            )
        spans.append((row, row + new, end - new, end))
        row += new
    return spans


def install():
    """Patch aiter and ATOM in this process, once."""
    if getattr(sys, "_atomrl_alignment_installed", False):
        return
    sys._atomrl_alignment_installed = True
    logger.info(
        "alignment constants (rollout, pid %d): %s",
        os.getpid(),
        qlen1_kernels.alignment_signature(),
    )
    after_import("aiter.tuned_gemm", _patch_tuned_gemm)
    after_import("atom.models.qwen3", _patch_qwen3_attention)
    after_import("atom.models.qwen3_moe", _patch_qwen3_moe)
    after_import("atom.model_ops.moe", align_moe.patch_moe)
    after_import("atom.model_ops.attention_mha", patch_attention)
    after_import("atom.model_engine.token_logprobs", _patch_score_rows)
    after_import("atom.model_engine.model_runner", _patch_runner_kv_plan)
    after_import("atom.model_engine.scheduler", _patch_scheduler)


def _patch_tuned_gemm(module) -> None:
    orig = module.TunedGemm.mm

    def mm(
        self,
        inp,
        weight,
        bias=None,
        otype=None,
        scale_a=None,
        scale_b=None,
        scale_c=None,
        out=None,
        **kwargs,
    ):
        # Scaled (per_Tensor FP8) and any other call shape is not BF16 padding's
        # business: delegate unchanged.
        extra = {
            name: value
            for name, value in (
                ("scale_a", scale_a),
                ("scale_b", scale_b),
                ("scale_c", scale_c),
            )
            if value is not None
        }
        if extra or kwargs:
            if out is not None:
                kwargs["out"] = out
            return orig(self, inp, weight, bias, otype, **extra, **kwargs)
        return stable_mm(orig, self, inp, weight, bias, otype, out=out)

    module.TunedGemm.mm = mm
    logger.info("aligned BF16 TunedGemm.mm pads M onto reproducible rows")


def _patch_qwen3_attention(module, cls_name="Qwen3Attention") -> None:
    """q_norm and k_norm in one launch read from qkv, the kernel the trainer runs."""
    if not aligned_bf16.qk_norm_enabled():
        return
    if module.ATOM_ENABLE_QK_NORM_ROPE_CACHE_QUANT_FUSION:
        raise RuntimeError(
            "ATOMRL_ALIGN_QK_NORM=1 replaces the unfused q/k norm; "
            "unset ATOM_ENABLE_QK_NORM_ROPE_CACHE_QUANT_FUSION"
        )

    def forward(self, positions, hidden_states, **model_kwargs):
        qkv = self.qkv_proj(hidden_states)
        q, k, v = torch.split(qkv, [self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = aligned_bf16.qk_rmsnorm(
            q, k, self.q_norm.weight, self.k_norm.weight, self.q_norm.eps, self.head_dim
        )
        o = self.attn(q, k, v, positions, **model_kwargs)
        return self.o_proj(o)

    getattr(module, cls_name).forward = forward
    logger.info("aligned %s q/k norm runs aligned_bf16.qk_rmsnorm", cls_name)


def _patch_qwen3_moe(module) -> None:
    _patch_qwen3_attention(module, "Qwen3MoeAttention")
    align_moe.patch_qwen3_moe_gate(module)


def _patch_score_rows(module) -> None:
    orig = module._score_rows
    # Idempotent: the replacement below carries this marker, so a second call
    # finds it on ``module._score_rows`` and returns without patching again.
    if getattr(orig, "_atomrl_log_softmax", False):
        return

    def _score_rows(logits, rows, ids, k):
        """``log_softmax(logits.float())`` gathers; ATOM's ``token_logit - logsumexp``
        equals it in exact arithmetic but rounds about one ulp away."""
        # An identity plan passes no indices. Normalize over the whole vocabulary,
        # including every shard of a [tokens, shards, shard_size] LM head.
        selected = logits if rows is None else logits.index_select(0, rows)
        selected = selected.flatten(1).float()
        log_probs = torch.log_softmax(selected, dim=-1)
        token_logits = selected.gather(-1, ids[:, None])
        ranks = (selected > token_logits).sum(-1).to(torch.int32) + 1
        values = log_probs.gather(-1, ids[:, None])
        if k:
            top_ids = torch.topk(selected, k, dim=-1).indices
            values = torch.cat((values, log_probs.gather(-1, top_ids)), dim=-1)
            candidates = top_ids.to(torch.int32)
        else:
            candidates = torch.empty(
                (ids.shape[0], 0), device=logits.device, dtype=torch.int32
            )
        return values, candidates, ranks

    _score_rows._atomrl_log_softmax = True
    module._score_rows = _score_rows
    logger.info("aligned decode scores sampled tokens with float32 log_softmax")


def _history_blocked(fwd_ctx) -> bool:
    """A microbatch sees only part of the step, so its rows are not the plan."""
    return getattr(fwd_ctx, "ubatch_slices", None) is not None


def _publish_step(runner, batch):
    """Record this forward's per-request row layout. Dummy steps clear it."""
    global _step, _capacity
    _capacity = max(int(runner.config.max_model_len), 1)
    for req in getattr(batch, "atomrl_retired", ()) or ():
        _retired.add(int(req))
    if batch is None or getattr(batch, "is_dummy_run", False):
        _step = None
        return
    n = int(getattr(batch, "total_seqs_num", 0) or 0)
    req_ids = tuple(int(x) for x in list(batch.req_ids)[:n])
    new_tokens = tuple(int(x) for x in list(batch.num_scheduled_tokens)[:n])
    ends = tuple(int(x) for x in list(batch.context_lens)[:n])
    if len(req_ids) != n or len(new_tokens) != n or len(ends) != n:
        _step = None
        return
    if any(end < new for end, new in zip(ends, new_tokens)):
        _step = None
        return
    _step = (req_ids, new_tokens, ends, _step_spans(new_tokens, ends))


_flags: dict[str, bool] = {}


def _flag(name: str) -> bool:
    """An env switch. It is set before the worker starts, so read once."""
    value = _flags.get(name)
    if value is None:
        value = os.environ.get(name, "0") == "1"
        _flags[name] = value
    return value


def _plan_step():
    """Assign pool slots and build this step's write and attention indices."""
    global _plan, _num_slots
    _plan = None
    # Apply each retirement once, here. A request that was preempted and runs
    # again gets a new slot below, so a stale id must not outlive this call.
    retired = tuple(_retired)
    _retired.clear()
    for req in retired:
        _paged_write_skipped.discard(req)
        slot = _slot_of.pop(req, None)
        _slot_len.pop(req, None)
        if slot is not None:
            _free_slots.append(slot)
    if _step is None:
        return
    req_ids, _new, ends, spans = _step
    cap = _capacity
    if max(ends, default=0) > cap:
        raise RuntimeError(
            f"batched decode: context {max(ends)} exceeds slot capacity {cap}"
        )
    slots = []
    for req in req_ids:
        slot = _slot_of.get(req)
        if slot is None:
            if _free_slots:
                slot = _free_slots.pop()
            else:
                slot = _num_slots
                _num_slots += 1
            _slot_of[req] = slot
            _slot_len[req] = 0
        slots.append(slot)

    write_src, write_dst, after = [], [], []
    for req, slot, (row0, row1, start, end) in zip(req_ids, slots, spans):
        length = _slot_len[req]
        # A hole means earlier tokens came from the prefix cache. Leave the
        # length; the next decode gathers the paged cache into the slot.
        if row1 > row0 and 0 <= start <= length:
            write_src.extend(range(row0, row1))
            write_dst.extend(range(slot * cap + start, slot * cap + end))
            after.append(end)
        else:
            after.append(length)

    # Rows sorted by slot keep cu_seqlens_k_padded non-decreasing, the same
    # layout training uses, where all rows of a sequence share one start.
    perm, starts, lens = [], [], []
    for i in sorted(range(len(req_ids)), key=lambda i: slots[i]):
        row0, row1, start, _end = spans[i]
        for j in range(row0, row1):
            perm.append(j)
            starts.append(slots[i] * cap)
            lens.append(start + (j - row0) + 1)

    rows = spans[-1][1] if spans else 0
    _plan = {
        "cap": cap,
        "slots": slots,
        "after": after,
        "complete": all(a >= int(e) for a, e in zip(after, ends)),
        "rows": rows,
        "write_src": None if write_src == list(range(rows)) else write_src,
        "write_dst": write_dst,
        "perm": None if perm == list(range(rows)) else perm,
        "starts": starts,
        "lens": lens,
        "max_len": max(lens, default=0),
        "blocked": False,
        "absorbed": False,
        "dev": None,
        "attn": None,
        "split": None,
    }


def _finish_step():
    """Record each slot's stored length once every layer has written it."""
    global _plan
    plan = _plan
    _plan = None
    # A blocked step (microbatched, too few K/V rows, or a gather of the wrong
    # size) leaves the lengths as they were. The next step then sees a hole,
    # as after a prefix-cache hit, and gathers the paged cache. A request whose
    # paged write static decode skipped cannot do that: _gather_step_kv raises
    # instead of reading rows that were never written.
    if plan is None or plan["blocked"] or _step is None:
        return
    req_ids, _new, ends, _spans = _step
    stored = ends if plan["absorbed"] else plan["after"]
    for req, length in zip(req_ids, stored):
        if req in _slot_of:
            _slot_len[req] = int(length)


def _to_device(parts, dtype, device):
    """Upload host lists as one pinned buffer; return a device view per part.

    The caching host allocator records the copy's stream on the pinned block
    and hands it out again only after the copy has run, so ``host`` may be
    dropped on return, the copy is asynchronous and the host does not wait for
    the GPU queue. ``.pin_memory().to(device, non_blocking=True)`` relies on the
    same behavior wherever it is used. A GPU test in
    ``test_train_infer_consistency.py`` holds the stream busy and reuses pinned
    blocks of the same size to check it.
    """
    flat = [x for part in parts if part is not None for x in part]
    if not flat:
        return [
            None if part is None else torch.empty(0, dtype=dtype, device=device)
            for part in parts
        ]
    host = torch.tensor(flat, dtype=dtype, pin_memory=True)
    buf = host.to(device, non_blocking=True)
    views = []
    offset = 0
    for part in parts:
        if part is None:
            views.append(None)
            continue
        views.append(buf[offset : offset + len(part)])
        offset += len(part)
    return views


def _plan_tensors(device):
    dev = _plan["dev"]
    if dev is None:
        write_src, write_dst, perm = _to_device(
            [_plan["write_src"], _plan["write_dst"], _plan["perm"]], torch.long, device
        )
        dev = {"write_src": write_src, "write_dst": write_dst, "perm": perm}
        _plan["dev"] = dev
    return dev


def _absorb_index(device):
    cap = _plan["cap"]
    dst = []
    for slot, end in zip(_plan["slots"], _step[2]):
        dst.extend(range(slot * cap, slot * cap + int(end)))
    (index,) = _to_device([dst], torch.long, device)
    return index


def _attn_tensors(device, rep, pool_rows, hq):
    """cu_seqlens_q, cu_seqlens_k, padded K starts and padded Q starts of this step's rows.

    The same values ``row_prefix_attention`` computes on every call, built on
    the host once per step instead of with five device ops in every layer.
    The Q starts place entry ``e`` at its query row (``grouped_padding``).
    """

    attn = _plan["attn"]
    if attn is not None and attn[0] == (rep, pool_rows, hq):
        return attn[1]
    rows = len(_plan["lens"])
    cu_q = list(range(0, rep * rows + 1, rep))
    cu_k = [0]
    for n in _plan["lens"]:
        cu_k.append(cu_k[-1] + int(n))
    padded = list(_plan["starts"]) + [int(pool_rows)]
    src = _plan["perm"] if _plan["perm"] is not None else range(rows)
    tensors = _to_device(
        [cu_q, cu_k, padded, qlen1_kernels.grouped_padding(src, hq, rep)],
        torch.int32,
        device,
    )
    _plan["attn"] = ((rep, pool_rows, hq), tensors)
    return tensors


def _pool_slots() -> int:
    """Sequences one engine decodes at once on the static path."""
    return int(os.environ.get("ATOMRL_ALIGN_POOL_SLOTS", "32") or 32)


def _pool_cap() -> int:
    """Cap the indices were built with. A planless capture uses the engine config."""
    if _plan is not None:
        return int(_plan["cap"])
    return _cap()


def _pool_mismatch(pool, like) -> bool:
    return pool[0].shape[1:] != like.shape[1:] or pool[0].dtype != like.dtype


def _pool(module, like):
    """This layer's K/V pool.

    Static decode captures a CUDA graph on the pool's address, so that path
    allocates ``_pool_slots()`` sequence slots plus one scratch slot once and
    never moves it. The eager path grows, as it did before static decode.
    """
    if _flag("ATOMRL_ALIGN_STATIC_DECODE"):
        return _pool_fixed(module, like)
    return _pool_grow(module, like)


def _pool_fixed(module, like):
    cap = _pool_cap()
    slots = _pool_slots()
    if _num_slots > slots:
        raise RuntimeError(
            f"batched decode: {_num_slots} concurrent sequences exceed "
            f"ATOMRL_ALIGN_POOL_SLOTS={slots}"
        )
    need = (slots + 1) * cap
    pool = getattr(module, "_atomrl_pool", None)
    if pool is not None:
        if _pool_mismatch(pool, like) or pool[0].shape[0] != need:
            raise RuntimeError(
                f"batched decode: K/V {tuple(like.shape)} {like.dtype} does not match "
                f"fixed pool {tuple(pool[0].shape)} {pool[0].dtype} for cap={cap} slots={slots}"
            )
        return pool
    k = torch.zeros((need, *like.shape[1:]), dtype=like.dtype, device=like.device)
    v = torch.zeros_like(k)
    module._atomrl_pool = (k, v)
    return module._atomrl_pool


def _pool_grow(module, like):
    cap = _pool_cap()
    pool = getattr(module, "_atomrl_pool", None)
    if pool is not None and _pool_mismatch(pool, like):
        raise RuntimeError(
            f"batched decode: K/V {tuple(like.shape[1:])} {like.dtype} does not match "
            f"pool {tuple(pool[0].shape[1:])} {pool[0].dtype}"
        )
    # Slot s starts at row s * cap, so a pool is only valid for the cap it was built with.
    built_cap = module.__dict__.get("_atomrl_pool_cap", cap)
    if pool is not None and built_cap != cap:
        raise RuntimeError(
            f"batched decode: slot capacity is {cap} but this pool was built with "
            f"{built_cap}; its slots would be read from the wrong rows"
        )
    if pool is not None and pool[0].shape[0] >= _num_slots * cap:
        return pool
    slots = (max(_num_slots, 1) + 7) // 8 * 8
    # Zeros, as in ``_pool_fixed``: a slot-assignment bug that reads rows nobody
    # wrote then attends over zeros instead of whatever the allocator left there.
    k = torch.zeros(
        (slots * cap, *like.shape[1:]), dtype=like.dtype, device=like.device
    )
    v = torch.zeros_like(k)
    if pool is not None:
        k[: pool[0].shape[0]].copy_(pool[0])
        v[: pool[1].shape[0]].copy_(pool[1])
    module._atomrl_pool = (k, v)
    module._atomrl_pool_cap = cap
    return module._atomrl_pool


# Index buffers of decode_static_attention, at fixed addresses for CUDA graphs.
_static = None


def _engine_config():
    """The engine config of this process, or None before ATOM has set one."""
    try:
        return get_current_atom_config()
    except AssertionError:
        return None


def _cap() -> int:
    """Slot capacity from the engine config, so capture and later steps agree."""
    global _capacity
    config = _engine_config()
    if config is not None:
        _capacity = max(int(config.max_model_len), 1)
    return _capacity


def _static_rows() -> int:
    """Largest decode batch: every captured graph size is at most max_num_seqs."""
    config = _engine_config()
    if config is None:
        return 64
    return int(config.max_num_seqs)


def _static_buffers(device, rep):
    global _static
    cap = _pool_cap()
    slots = _pool_slots()
    if _static is not None:
        same = (
            _static["rep"] == rep
            and _static["cap"] == cap
            and _static["slots"] == slots
            and _static["gather"].device == device
        )
        if not same:
            raise RuntimeError(
                f"batched decode: static buffers are rep={_static['rep']} cap={_static['cap']} "
                f"slots={_static['slots']} device={_static['gather'].device}, "
                f"this step is rep={rep} cap={cap} slots={slots} device={device}"
            )
        return _static
    qa = qlen1_kernels
    rows = _static_rows()
    width = -(-cap // qa.SPLIT_KEYS)
    entries = rows * width
    if entries + 1 + rows > cap:
        raise RuntimeError(
            f"batched decode: scratch slot of {cap} rows cannot hold {entries} entries"
        )
    i32 = {"dtype": torch.int32, "device": device}
    _static = {
        "rows": rows,
        "width": width,
        "rep": rep,
        "cap": cap,
        "slots": slots,
        "scratch": slots * cap,
        "write_dst": torch.zeros(rows, dtype=torch.long, device=device),
        "gather": torch.zeros(entries, dtype=torch.long, device=device),
        "cu_q": torch.arange(0, rep * (entries + 1), rep, **i32),
        "cu_k": torch.zeros(entries + 1, **i32),
        "k_start": torch.zeros(entries + 1, **i32),
        "idx": torch.zeros((rows, width), **i32),
        "npart": torch.zeros(rows, **i32),
        "dst": torch.arange(rows, **i32),
    }
    _fill_static(None)
    return _static


def _static_lists(row_starts, row_lens, order, rows, width, scratch, split, rep):
    """Host contents of the decode_static_attention buffers.

    ``row_starts[i]``/``row_lens[i]`` are pool start and key count of real
    row ``i``; ``order`` lists the real rows by pool start, so entry starts
    stay non-decreasing. Rows past the real ones and entries past the real
    ones read scratch rows. Every padded row merges the first padded entry;
    the entries after it get no query rows and gather ``-1``, so attention
    and the query copy skip them.
    """
    n = len(row_lens)
    entries = rows * width
    write_dst = [row_starts[i] + row_lens[i] - 1 for i in range(n)] + [
        scratch + i for i in range(n, rows)
    ]
    gather, k_start, k_len = [], [], []
    idx = [[0] * width for _ in range(rows)]
    npart = [1] * rows
    for i in order:
        parts = 0
        for p in range(0, row_lens[i], split):
            idx[i][parts] = len(gather)
            parts += 1
            gather.append(i)
            k_start.append(row_starts[i] + p)
            k_len.append(min(split, row_lens[i] - p))
        if parts == 0:
            # No partial to merge: the merge would divide by a zero weight sum.
            raise RuntimeError(f"batched decode: row {i} has no keys to attend")
        if parts > width:
            raise RuntimeError(
                f"batched decode: row of {row_lens[i]} keys needs {parts} > {width} blocks"
            )
        npart[i] = parts
    real = len(gather)
    for i in range(n, rows):
        idx[i][0] = real
    for e in range(real, entries):
        gather.append(0 if e == real else -1)
        k_start.append(scratch + (e - real))
        k_len.append(1)
    k_start.append(scratch + (entries - real))
    cu_k = [0]
    for x in k_len:
        cu_k.append(cu_k[-1] + x)
    cu_q = [min(e, real + 1) * rep for e in range(entries + 1)]
    flat_idx = [x for row in idx for x in row]
    return write_dst, gather, cu_k, k_start, flat_idx, npart, cu_q


def _fill_static(plan):
    """Upload this step's decode indices (or all-padding) into ``_static``."""
    st = _static
    if st is None:
        return
    if plan is None:
        starts, lens, order = [], [], []
    else:
        lens = [int(x) for x in plan["lens"]]
        starts = [int(x) for x in plan["starts"]]
        perm = plan["perm"] if plan["perm"] is not None else list(range(len(lens)))
        # plan["starts"]/["lens"] are listed in perm order; map them back to rows.
        row_starts = [0] * len(lens)
        row_lens = [0] * len(lens)
        for pos, row in enumerate(perm):
            row_starts[row] = starts[pos]
            row_lens[row] = lens[pos]
        starts, lens = row_starts, row_lens
        order = list(perm)
    write_dst, gather, cu_k, k_start, idx, npart, cu_q = _static_lists(
        starts,
        lens,
        order,
        st["rows"],
        st["width"],
        st["scratch"],
        qlen1_kernels.SPLIT_KEYS,
        st["rep"],
    )
    device = st["gather"].device
    # dst never changes, but is uploaded too: sleep mode may drop device
    # memory between steps.
    longs = _to_device([write_dst, gather], torch.long, device)
    ints = _to_device(
        [cu_k, k_start, idx, npart, cu_q, list(range(st["rows"]))], torch.int32, device
    )
    st["write_dst"].copy_(longs[0], non_blocking=True)
    st["gather"].copy_(longs[1], non_blocking=True)
    st["cu_k"].copy_(ints[0], non_blocking=True)
    st["k_start"].copy_(ints[1], non_blocking=True)
    st["idx"].view(-1).copy_(ints[2], non_blocking=True)
    st["npart"].copy_(ints[3], non_blocking=True)
    st["cu_q"].copy_(ints[4], non_blocking=True)
    st["dst"].copy_(ints[5], non_blocking=True)
    if plan is not None:
        plan["static"] = True


def _static_step(plan) -> bool:
    """A decode step that decode_static_attention can run: one new row per sequence."""
    return (
        plan is not None
        and plan["complete"]
        and plan["rows"] == len(plan["slots"])
        and plan["rows"] <= (_static["rows"] if _static is not None else _static_rows())
    )


def _static_decode(impl, fwd_ctx, rows) -> bool:
    """Decode through decode_static_attention, the CUDA-graph-capturable path.

    Without a plan this is a graph capture or a dummy step: every row is padding.
    """
    return (
        _flag("ATOMRL_ALIGN_STATIC_DECODE")
        and not _history_blocked(fwd_ctx)
        and rows <= (_static["rows"] if _static is not None else _static_rows())
        and (_plan is None or (_static_step(_plan) and rows >= _plan["rows"]))
    )


def _pool_write(module, k_out, v_out, defer=False):
    """Write this step's new K/V rows into the pool.

    With ``defer`` a launchable write is left in ``module._atomrl_pending``
    for this layer's attention, which runs it in the same launch as its own
    query copy (``_flush_pending`` runs it on its own otherwise).
    """
    _flush_pending(module)
    if not _plan["write_dst"]:
        return
    if k_out.shape[0] < _plan["rows"]:
        _plan["blocked"] = True
        return
    k_pool, v_pool = _pool(module, k_out)
    dev = _plan_tensors(k_out.device)
    if dev["write_src"] is None:
        k_new = k_out[: _plan["rows"]]
        v_new = v_out[: _plan["rows"]]
    else:
        k_new = k_out.index_select(0, dev["write_src"])
        v_new = v_out.index_select(0, dev["write_src"])
    dim = k_new.shape[2]
    if k_new.stride()[1:] == (dim, 1) and v_new.stride()[1:] == (dim, 1):
        if defer:
            module._atomrl_pending = (k_new, v_new, dev["write_dst"])
            return
        qlen1_kernels.pool_write(k_new, v_new, dev["write_dst"], k_pool, v_pool)
        return
    k_pool.index_copy_(0, dev["write_dst"], k_new)
    v_pool.index_copy_(0, dev["write_dst"], v_new)


def _take_pending(module):
    pending = module.__dict__.get("_atomrl_pending")
    if pending is not None:
        module._atomrl_pending = None
    return pending


def _flush_pending(module):
    pending = _take_pending(module)
    if pending is not None:
        k_pool, v_pool = module._atomrl_pool
        qlen1_kernels.pool_write(pending[0], pending[1], pending[2], k_pool, v_pool)


def _gather_step_kv(impl, q, k, v, k_cache, v_cache, k_scale, v_scale, meta):
    """Gather each sequence's paged K/V, back to back, plus host lengths."""
    if _step is not None and _paged_write_skipped.intersection(_step[0]):
        raise RuntimeError(
            "aligned decode: static decode skipped the paged K/V write, "
            "but this step gathers K/V from the paged cache"
        )
    lengths = meta.context_lens.to(dtype=torch.int32)
    nseq = int(lengths.shape[0])
    cu_k = torch.empty(nseq + 1, dtype=torch.int32, device=q.device)
    cu_k[0] = 0
    torch.cumsum(lengths, dim=0, out=cu_k[1:])
    total = int(cu_k[-1].item())
    if meta.cu_seqlens_q is not None and int(meta.cu_seqlens_q.shape[0]) == nseq + 1:
        cu_q = meta.cu_seqlens_q
    else:
        cu_q = torch.arange(nseq + 1, device=q.device, dtype=torch.int32)
    batch_id = torch.repeat_interleave(
        torch.arange(nseq, device=q.device, dtype=torch.int32),
        lengths,
    )
    # Each sequence's whole context is gathered from its first token, so the
    # offsets are zero, as ATOM keeps them ("prefix at position 0",
    # atom/model_ops/attentions/backends.py).
    seq_starts = torch.zeros(nseq, dtype=torch.int32, device=q.device)
    gather_meta = type("GatherMeta", (), {})()
    gather_meta.cu_seqlens_k = cu_k
    gather_meta.total_kv = total
    gather_meta.block_tables = meta.block_tables
    gather_meta.batch_id_per_k_token = batch_id
    gather_meta.seq_starts = seq_starts
    _, k_full, v_full, _, _, _, _ = impl._gather_prefix_and_concat_kv(
        q, k, v, k_cache, v_cache, k_scale, v_scale, gather_meta
    )
    ends = [int(x) for x in cu_k.diff().tolist()]
    q_bounds = [int(x) for x in cu_q.tolist()]
    new_tokens = [q_bounds[i + 1] - q_bounds[i] for i in range(nseq)]
    return k_full, v_full, ends, new_tokens


def _split_plan(device, rep, pool_rows):
    """``decode_split_plan`` of this step's rows, built once and shared by all layers."""
    split = _plan["split"]
    if split is not None and split[0] == (rep, pool_rows):
        return split[1]
    src = _plan["perm"] if _plan["perm"] is not None else range(len(_plan["lens"]))
    plan = qlen1_kernels.decode_split_plan(
        src, _plan["starts"], _plan["lens"], pool_rows, rep, device
    )
    _plan["split"] = ((rep, pool_rows), plan)
    return plan


def _pool_attention(module, q):
    qa = qlen1_kernels
    pool = module.__dict__.get("_atomrl_pool")
    slots = _plan["slots"]
    # An empty plan has no sequence whose K/V could have reached the pool.
    if not slots or pool is None or pool[0].shape[0] < (max(slots) + 1) * _plan["cap"]:
        raise RuntimeError(
            "batched decode: attention before this step's K/V reached the pool"
        )
    k_pool, v_pool = pool
    hq, dim = q.shape[1], q.shape[2]
    rep = hq // k_pool.shape[1]
    split = _split_plan(q.device, rep, k_pool.shape[0])
    if split is not None:
        pending = _take_pending(module)
        if pending is not None and not (q.stride(2) == 1 and q.stride(1) == dim):
            qa.pool_write(pending[0], pending[1], pending[2], k_pool, v_pool)
            pending = None
        return qa.decode_split_attention(
            q, k_pool, v_pool, split, module.scale, pending
        )
    _flush_pending(module)
    cu_q, cu_k, padded, q_padded = _attn_tensors(q.device, rep, k_pool.shape[0], hq)
    if q.is_contiguous():
        return qa.row_prefix_attention_inplace(
            q,
            k_pool,
            v_pool,
            cu_q,
            q_padded,
            cu_k,
            padded,
            _plan["max_len"],
            module.scale,
        )
    dev = _plan_tensors(q.device)
    rows = q if dev["perm"] is None else q.index_select(0, dev["perm"])
    out = qa.row_prefix_attention_planned(
        rows, k_pool, v_pool, cu_q, cu_k, padded, _plan["max_len"], module.scale
    )
    if dev["perm"] is None:
        return out
    result = torch.empty_like(out)
    result.index_copy_(0, dev["perm"], out)
    return result


def _patch_runner_kv_plan(module):
    runner = module.ModelRunner
    orig_prepare = runner.prepare_inputs
    orig_run = runner.run_model

    def prepare_inputs(self, batch, *args, **kwargs):
        _publish_step(self, batch)
        _plan_step()
        # A replayed graph runs no Python, so its indices are uploaded here.
        if _static is not None and _flag("ATOMRL_ALIGN_STATIC_DECODE"):
            if _plan is None:
                _fill_static(None)
            elif _static_step(_plan):
                _fill_static(_plan)
        return orig_prepare(self, batch, *args, **kwargs)

    def run_model(self, *args, **kwargs):
        try:
            return orig_run(self, *args, **kwargs)
        finally:
            _finish_step()

    runner.prepare_inputs = prepare_inputs
    runner.run_model = run_model


def _stamp_retired(req_id: int) -> None:
    """Name ``req_id`` on the next ``_RETIRE_STAMPS`` batches; keep at most ``_RETIRE_MAX`` ids."""
    global _warned_retire_evict
    _sched_retired.pop(req_id, None)  # a re-retired id goes to the newest end
    _sched_retired[req_id] = _RETIRE_STAMPS
    while len(_sched_retired) > _RETIRE_MAX:
        evicted = next(iter(_sched_retired))
        left = _sched_retired.pop(evicted)
        if not _warned_retire_evict:
            _warned_retire_evict = True
            logger.warning(
                "retirement table is full (%d ids): dropped request %d with %d of %d "
                "stamps left, so its pool slot may not be freed on every worker "
                "(logged once)",
                _RETIRE_MAX,
                evicted,
                left,
                _RETIRE_STAMPS,
            )


def _patch_scheduler(module) -> None:
    """Retire a request's pool slot when the scheduler frees or preempts it."""
    sched = module.Scheduler
    orig_post = sched.postprocess
    orig_preempt = sched.preempt
    orig_schedule = sched.schedule

    def postprocess(self, seqs, fwd_output, *args, **kwargs):
        finished = orig_post(self, seqs, fwd_output, *args, **kwargs)
        for seq in finished or ():
            _stamp_retired(int(seq.id))
        return finished

    def preempt(self, seq, *args, **kwargs):
        ok = orig_preempt(self, seq, *args, **kwargs)
        if ok:
            _stamp_retired(int(seq.id))
        return ok

    def schedule(self, *args, **kwargs):
        result = orig_schedule(self, *args, **kwargs)
        batch = result[0] if isinstance(result, tuple) and result else None
        if batch is not None and _sched_retired:
            # Workers pickle this with the batch. A batch may never reach them
            # (an idle tick), so an id rides on several batches; it then leaves
            # this process, so the set stays bounded by the recent retirements.
            batch.atomrl_retired = tuple(_sched_retired)
            n = int(getattr(batch, "total_seqs_num", 0) or 0)
            running = {int(x) for x in list(getattr(batch, "req_ids", ()))[:n]}
            for req in tuple(_sched_retired):
                # A preempted request that runs again owns a new slot: stop
                # naming it, or the workers would free that slot every step.
                if req in running or _sched_retired[req] <= 1:
                    del _sched_retired[req]
                else:
                    _sched_retired[req] -= 1
        return result

    sched.postprocess = postprocess
    sched.preempt = preempt
    sched.schedule = schedule


# Requests whose decode tokens were written to the pool and not the paged
# cache. Gathering one of them would read a stale cache. Other requests are
# unaffected, and a request leaves the set when the scheduler frees it.
# A dummy or graph-capture step has no request ids and must not mark anyone.
_paged_write_skipped: set[int] = set()


def _rope_without_cache(impl, q, k, v, position, fwd_ctx):
    """ATOM's aiter-RoPE ``rope_cache`` branch without its paged K/V write.

    Static decode attends over the pool alone, so nothing reads that write.
    When ``_deferred_rope`` allows it, q and k come back unrotated and
    ``impl._atomrl_rope`` holds what decode_static_attention needs to rotate
    them in its pool write. ``None`` when this layer would take another ATOM
    branch (fused QK norm, Triton attention or no rotary), which then runs
    unchanged.
    """
    if (
        impl.rotary_emb is None
        or impl.q_norm is not None
        or impl.k_norm is not None
        or impl.sliding_window != -1
        or impl.head_dim != 128
        or position is None
    ):
        return None
    layer = fwd_ctx.kv_cache_data[f"layer_{impl.layer_num}"]
    impl.use_triton_attn = False
    asm_layout = impl._use_asm_cache_layout(
        layer.k_cache, layer.v_cache, use_triton_attn=False
    )
    rope = _deferred_rope(impl.rotary_emb, q, k, position)
    if rope is None:
        q, k = impl.rotary_emb(position, q, k)
    impl._atomrl_rope = rope
    # Read by ATOM's prefix-cache gather (atom/model_ops/attention_mha.py,
    # ``use_shuffle = getattr(self, "_cache_format", "SHUFFLE") == "SHUFFLE"``):
    # it must say which layout this branch wrote, as ATOM's own rope-cache
    # branches do. The default there is SHUFFLE, wrong for the NHD case.
    # ATOM's own branches set it on every call, so the non-static path rewrites it
    # before any gather (a prefill step) reads it; it never outlives its step.
    impl._cache_format = "SHUFFLE" if asm_layout else "NHD"
    return q, k, v, layer.k_cache, layer.v_cache, layer.k_scale, layer.v_scale


def _deferred_rope(rotary, q, k, position):
    """``(positions, cos, sin)`` for decode_static_attention to rotate q and k itself.

    Only for a plain neox ``RotaryEmbedding`` over the whole head, ATOM's or
    aiter's on its HIP backend: both end in
    ``aiter.rope_cached_positions_2c_fwd_inplace`` over the per-position
    half-width cache. q/k rows need contiguous heads. ``None`` leaves the
    rotation to ATOM.
    """

    dim = q.shape[-1]
    if type(rotary) is aiter_rope.RotaryEmbedding:
        if aiter_rope.AITER_ROPE_TRITON_BACKEND or aiter_rope.AITER_ROPE_NATIVE_BACKEND:
            return None
    elif type(rotary) is RotaryEmbedding:
        rotary.cos_cache = rotary.cos_cache.to(q.device, dtype=q.dtype)
        rotary.sin_cache = rotary.sin_cache.to(q.device, dtype=q.dtype)
    else:
        return None
    if (
        not rotary.is_neox_style
        or rotary.rotary_dim != dim
        or q.dim() != 3
        or k.dim() != 3
        or q.stride()[1:] != (dim, 1)
        or k.stride()[1:] != (dim, 1)
        or position.dim() != 1
        or position.shape[0] < q.shape[0]
    ):
        return None
    cos, sin = rotary.cos_cache, rotary.sin_cache
    if (
        cos.dtype != q.dtype
        or sin.dtype != q.dtype
        or cos.device != q.device
        or cos.shape[-1] * 2 != dim
        or not (cos.is_contiguous() and sin.is_contiguous())
    ):
        return None
    return position, cos, sin


def patch_attention(module):
    impl = module.PagedAttentionImpl
    orig_rope = impl.rope_cache

    def rope_cache(self, q, k, v, qkv, position, fwd_ctx):
        prefill = bool(getattr(getattr(fwd_ctx, "context", None), "is_prefill", False))
        static = not prefill and _static_decode(self, fwd_ctx, q.shape[0])
        result = (
            _rope_without_cache(self, q, k, v, position, fwd_ctx) if static else None
        )
        if result is not None:
            if _step is not None:
                _paged_write_skipped.update(_step[0])
        else:
            # ATOM fixes use_triton_attn in __init__ from ATOM_FORCE_ATTN_TRITON.
            # Its Triton fused_qk_rope_reshape_and_cache rotates with different
            # arithmetic from the aiter rotary_emb the trainer runs.
            self.use_triton_attn = False
            result = orig_rope(self, q, k, v, qkv, position, fwd_ctx)
        if static:
            _q_out, k_out, v_out, *_ = result
            self._atomrl_static_kv = (k_out, v_out)
        elif _plan is not None:
            if _history_blocked(fwd_ctx):
                _plan["blocked"] = True
            else:
                _q_out, k_out, v_out, *_ = result
                _pool_write(self, k_out, v_out, defer=not prefill)
        return result

    def paged_attention_varlen(
        self, q, k, v, k_cache, v_cache, k_scale, v_scale, fwd_ctx
    ):
        static_kv = self.__dict__.get("_atomrl_static_kv")
        if static_kv is not None:
            self._atomrl_static_kv = None
            k_pool, v_pool = _pool(self, static_kv[0])
            st = _static_buffers(q.device, q.shape[1] // k_pool.shape[1])
            if _plan is not None and not _plan.get("static"):
                _fill_static(_plan)
            rope = self.__dict__.get("_atomrl_rope")
            self._atomrl_rope = None
            return qlen1_kernels.decode_static_attention(
                q, static_kv[0], static_kv[1], k_pool, v_pool, st, self.scale, rope
            )

        def attend_each(k_full, v_full, ends, new_tokens):
            """Each sequence's new rows over its own K/V, as training scores them."""
            q_bounds, k_bounds = [0], [0]
            for end, new in zip(ends, new_tokens):
                q_bounds.append(q_bounds[-1] + int(new))
                k_bounds.append(k_bounds[-1] + int(end))
            plan = qlen1_kernels.causal_chunk_meta(
                q_bounds, k_bounds, k_full.shape[0], q.device
            )
            return qlen1_kernels.chunked_causal_attention(
                q[: q_bounds[-1]], k_full, v_full, plan, self.scale
            )

        if (
            _plan is not None
            and not _plan["blocked"]
            and not _history_blocked(fwd_ctx)
            and _plan["rows"] > 0
            and q.shape[0] == _plan["rows"]
        ):
            if not _plan["complete"]:
                # Earlier tokens came from the prefix cache: gather them once.
                _flush_pending(self)
                k_full, v_full, ends, new_tokens = _gather_step_kv(
                    self,
                    q,
                    k,
                    v,
                    k_cache,
                    v_cache,
                    k_scale,
                    v_scale,
                    fwd_ctx.attn_metadata,
                )
                if k_full.shape[0] != sum(int(e) for e in _step[2]):
                    _plan["blocked"] = True
                    return attend_each(k_full, v_full, ends, new_tokens)
                k_pool, v_pool = _pool(self, k_full)
                index = _absorb_index(q.device)
                k_pool.index_copy_(0, index, k_full)
                v_pool.index_copy_(0, index, v_full)
                _plan["absorbed"] = True
            return _pool_attention(self, q)

        _flush_pending(self)
        k_full, v_full, ends, new_tokens = _gather_step_kv(
            self, q, k, v, k_cache, v_cache, k_scale, v_scale, fwd_ctx.attn_metadata
        )
        return attend_each(k_full, v_full, ends, new_tokens)

    def prefill_attention_decode_varlen(
        self, q, k, v, k_cache, v_cache, k_scale, v_scale, fwd_ctx
    ):
        """Prefill with the arithmetic of one q_len=1 varlen call per query row.

        For a prefix-cache hit, ``q`` has only the new rows while the gathered
        K/V include cached and new rows. Query row ``j`` attends through
        ``prefix_len + j``, the K/V prefix decode would read for it.
        """
        global _prefill_plan
        meta = fwd_ctx.attn_metadata
        if meta.has_cached:
            q, k, v, _, _, _, _ = self._gather_prefix_and_concat_kv(
                q, k, v, k_cache, v_cache, k_scale, v_scale, meta
            )
        cu_q = meta.cu_seqlens_q
        cu_k = meta.cu_seqlens_k
        # _step is rebuilt by every prepare_inputs, so it pins the plan to
        # this forward even if ATOM refills the same cu_seqlens buffers.
        key = (_step, cu_q, cu_k, k.shape[0])
        cached = _prefill_plan
        if (
            _step is not None
            and cached is not None
            and all(a is b for a, b in zip(cached[0][:3], key[:3]))
            and cached[0][3] == key[3]
        ):
            plan = cached[1]
        else:
            plan = qlen1_kernels.causal_chunk_meta(
                cu_q.tolist(), cu_k.tolist(), k.shape[0], q.device
            )
            _prefill_plan = (key, plan)
        return qlen1_kernels.chunked_causal_attention(q, k, v, plan, self.scale)

    def dispatch_backend(self, fwd_ctx, q, k, v):
        if self.sinks is not None or self.sliding_window > 0:
            raise RuntimeError(
                "ATOMRL_CONSISTENT=1 attention has no sink or sliding-window path"
            )
        prefill = bool(getattr(getattr(fwd_ctx, "context", None), "is_prefill", False))
        if prefill:
            return self.prefill_attention_decode_varlen
        return self.paged_attention_varlen

    impl.rope_cache = rope_cache
    impl.paged_attention_varlen = paged_attention_varlen
    impl.prefill_attention_decode_varlen = prefill_attention_decode_varlen
    impl.dispatch_backend = dispatch_backend
    logger.info(
        "aligned attention: aiter RoPE and q_len=1 varlen arithmetic for prefill "
        "and decode, pooled K/V (static=%s)",
        _flag("ATOMRL_ALIGN_STATIC_DECODE"),
    )
