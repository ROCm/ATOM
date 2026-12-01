# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CUDA graphs for SimWAM GRPO's grad-enabled ``action_velocity`` (forward and backward).

Needs manual data parallel (``manual_dp.py``). The graphs read the shared state that the
patches of ``plugin.py`` record: the per-step views of ``install_batched_logprobs``, the
mask flag of ``install_lean_lumen_attention``, the KV slots and the flat gradient buffer.
``SIMWAM_GRPO_TRAIN_GRAPH=0`` installs nothing.
"""

from __future__ import annotations

import logging
import os

from examples.SimWAM_NAVSIM.plugin import (
    _CHUNK,
    _GRAD_FLAT,
    _KV_TRAIN_SLOTS,
    _LEAN_ATTN,
    _OFF,
    _RT,
    _STATS,
    _TRAIN_PENDING,
    _XKV,
    _capture_oplog,
    _copy_changed,
    _kv_shared,
    _slot_cat_function,
)

logger = logging.getLogger(__name__)


def install_train_graphs() -> None:
    """Replay the policy's grad-enabled ``action_velocity`` forward and backward from CUDA graphs.

    With ``install_batched_logprobs`` each inner epoch makes one grad-enabled ``action_velocity``
    call followed by one backward. A forward graph and a backward graph are captured per input
    shape/stride and wrapped in an autograd Function that takes the trainable (LoRA) parameters
    as explicit inputs, so their gradients leave the backward graph as ordinary outputs and are
    accumulated, reduced and stepped outside the graph exactly as in eager.

    Unlike ``torch.cuda.make_graphed_callables``:
    * the parameter gradients and the output are cloned out of the graph's memory pool, so
      nothing outside the graph holds memory that the next replay overwrites;
    * the captured output is detached afterwards, which frees the capture-time autograd graph.
      That graph otherwise keeps the parameters' AccumulateGrad nodes alive with the capture
      stream recorded on them;
    * warmup uses ``autograd.grad`` and never touches ``.grad``; each shape gets its own pool.

    The batched call still runs its GEMMs once per step (``_install_chunked_ops``); the per-step
    views of the caller's chain that the action encoder reads are part of the graph's static
    inputs, and the lean-attention mask check runs before capture, as in the no_grad graphs.

    Only without DeepSpeed (``install_manual_data_parallel``): with DeepSpeed ZeRO-1 the backward
    capture segfaults in ``capture_end`` (DeepSpeed 0.19.8, ROCm 7.14), so nothing is installed.
    Install after ``install_action_velocity_graphs`` (no_grad calls go to that path).
    ``SIMWAM_GRPO_TRAIN_GRAPH=0`` turns this off; ``SIMWAM_GRPO_TRAIN_GRAPH_VERIFY=1`` also runs
    eager forward and backward before each replay and counts outputs and LoRA gradients that
    are not bit-identical. With ``SIMWAM_GRPO_KV_SLOT_TRAIN`` (default ``1``) the shared video K/V buffers of
    ``install_batched_logprobs`` are the leading rows of static ``[B, Sv + Sa, D]`` buffers, and inside the
    captured forward the per-layer concatenation with the action K/V writes only the action rows (same values,
    no copy of the cache, and attention saves the static buffer instead of a new concatenation per layer).
    """
    if os.environ.get("SIMWAM_GRPO_TRAIN_GRAPH", "1").strip().lower() in _OFF:
        return
    if os.environ.get("ACCELERATE_USE_DEEPSPEED", "false").strip().lower() not in _OFF:
        logger.info(
            "Training CUDA graphs need SIMWAM_GRPO_MANUAL_DP=1 (not DeepSpeed); not installed"
        )
        return
    import torch
    from simwam.models.wan22.simwam_grpo import ActionGRPOMixin

    if getattr(ActionGRPOMixin.action_velocity, "_train_graph", False):
        return
    inner = ActionGRPOMixin.action_velocity
    eager = getattr(inner, "eager", None) or inner
    verify = os.environ.get("SIMWAM_GRPO_TRAIN_GRAPH_VERIFY", "0") == "1"
    warmup = int(os.environ.get("SIMWAM_GRPO_TRAIN_GRAPH_WARMUP", "3"))
    graphs = {}
    stats = {
        "graphed": 0,
        "eager": 0,
        "captures": 0,
        "out_mismatch": 0,
        "grad_mismatch": 0,
        "checks": 0,
        "out_maxabs": 0.0,
        "grad_maxabs": 0.0,
        "kv_slot_cats": 0,
    }
    _STATS["train_graph"] = stats
    _COND = ("video_kv_cache", "context", "context_mask", "attention_mask")
    torch_cat = torch.cat
    slot_cat = _slot_cat_function()

    def train_slot_cat(tensors, dim=0, *, out=None):
        # inside the capture: the per-layer [cached video K/V, action K/V] concatenation on a shared buffer
        # that is the leading rows of a static buffer (SIMWAM_GRPO_KV_SLOT_TRAIN) writes only the action rows
        if out is None and dim == 1 and len(tensors) == 2:
            a, b = tensors
            hit = _KV_TRAIN_SLOTS.get(a.data_ptr())
            if hit is not None and not a.requires_grad:
                full, sv = hit
                if (
                    a.dtype == b.dtype == full.dtype
                    and a.stride() == full.stride()
                    and tuple(a.shape) == (full.shape[0], sv, *full.shape[2:])
                    and tuple(b.shape)
                    == (full.shape[0], full.shape[1] - sv, *full.shape[2:])
                ):
                    stats["kv_slot_cats"] += 1
                    return slot_cat.apply(b, full, sv)
        return (
            torch_cat(tensors, dim) if out is None else torch_cat(tensors, dim, out=out)
        )

    def flat(cond):
        kv = [t for layer in cond["video_kv_cache"] for t in (layer["k"], layer["v"])]
        return kv + [cond["context"], cond["context_mask"], cond["attention_mask"]]

    def unflat(rest, layers, tensors):
        cond = dict(rest)
        cond.update(
            video_kv_cache=[
                {"k": tensors[2 * i], "v": tensors[2 * i + 1]} for i in range(layers)
            ],
            context=tensors[2 * layers],
            context_mask=tensors[2 * layers + 1],
            attention_mask=tensors[2 * layers + 2],
        )
        return cond

    class _Replay(torch.autograd.Function):
        @staticmethod
        def forward(ctx, g, *inputs):
            for static, value in zip(g["inputs"], inputs[: g["n_in"]]):
                if static.data_ptr() != value.data_ptr():
                    static.copy_(value)
            g["fwd"].replay()
            ctx.g = g
            ctx.params = inputs[g["n_in"] :]
            _TRAIN_PENDING["n"] += 1
            return g["out"].clone()

        @staticmethod
        def backward(ctx, grad_out):
            g = ctx.g
            g["grad_out"].copy_(grad_out)
            flat = g.get("flat")
            if flat is not None:
                # a gradient still held in the flat buffer from an earlier backward would be overwritten
                ptr = flat.untyped_storage().data_ptr()
                for p in ctx.params:
                    if (
                        p.grad is not None
                        and p.grad.untyped_storage().data_ptr() == ptr
                    ):
                        p.grad = p.grad.clone()
            g["bwd"].replay()
            _TRAIN_PENDING["n"] = max(0, _TRAIN_PENDING["n"] - 1)
            if flat is not None:
                # fresh views, so autograd adopts them as .grad without copying
                grads = tuple(
                    flat[a : a + n].view(shape) for a, n, shape in g["flat_meta"]
                )
            else:
                grads = tuple(None if x is None else x.clone() for x in g["grads"])
            return (None,) + (None,) * g["n_in"] + grads

    def chunk_views():
        # install_batched_logprobs feeds some weights per-step views of the caller's chain instead
        # of slices of the batched input; the graph must read them from a static copy of that base
        views = _CHUNK["views"]
        if not views:
            return [], (), None
        bases, geometry = [], []
        for wid, vlist in sorted(views.items()):
            base = vlist[0]._base if vlist[0]._base is not None else vlist[0]
            if any((v._base if v._base is not None else v) is not base for v in vlist):
                raise ValueError("per-step views do not share one base")
            bases.append(base)
            geometry.append(
                (
                    wid,
                    tuple(
                        (
                            tuple(v.shape),
                            tuple(v.stride()),
                            v.storage_offset() - base.storage_offset(),
                        )
                        for v in vlist
                    ),
                )
            )
        return bases, tuple(geometry), tuple(_CHUNK["sizes"] or ())

    def capture(self, args, cond, params, n_cond, geometry):
        for expert in (self.action_expert, getattr(self, "ref_action_expert", None)):
            freqs = getattr(expert, "freqs", None)
            if torch.is_tensor(freqs) and freqs.device != args[0].device:
                expert.freqs = freqs.to(args[0].device)
        layers = len(cond["video_kv_cache"])
        rest = {
            k: v for k, v in cond.items() if k not in _COND and k != "_cuda_graph_tag"
        }
        # a broadcast input (SIMWAM_GRPO_EXPAND_VIEW) gets dense storage: a static copy with its stride-0 dims would
        # alias its elements
        inputs = [
            (
                t
                if _kv_shared(t)
                else (
                    torch.empty(t.shape, dtype=t.dtype, device=t.device)
                    if any(st == 0 and n > 1 for st, n in zip(t.stride(), t.shape))
                    else torch.empty_strided(
                        t.shape, t.stride(), dtype=t.dtype, device=t.device
                    )
                )
            )
            for t in args
        ]
        _copy_changed(inputs, list(args))
        static_views = {}
        for base, (wid, geo) in zip(inputs[2 + n_cond :], geometry):
            static_views[wid] = [
                base.as_strided(shape, stride, base.storage_offset() + offset)
                for shape, stride, offset in geo
            ]

        def run():
            saved = _CHUNK["views"]
            if static_views:
                _CHUNK["views"] = static_views
            if _KV_TRAIN_SLOTS:
                torch.cat = train_slot_cat
            try:
                return eager(
                    self,
                    inputs[0],
                    inputs[1],
                    unflat(rest, layers, inputs[2 : 2 + n_cond]),
                    use_ref=False,
                )
            finally:
                _CHUNK["views"] = saved
                torch.cat = torch_cat

        torch.cuda.synchronize()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(warmup):
                out = run()
                torch.autograd.grad(
                    out, params, grad_outputs=torch.zeros_like(out), allow_unused=True
                )
                del out
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        # Capture on the warmup stream: hipBLASLt fails ("operation not permitted when stream is
        # capturing") the first time it sees a new stream inside a capture.
        fwd, bwd = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(fwd, stream=side), _capture_oplog("train_fwd"):
            out = run()
        grad_out = torch.zeros_like(out)
        flat = _GRAD_FLAT.get("buf") if _RT.get("SIMWAM_GRPO_TRAIN_GRAD_FLAT") else None
        meta = None
        if flat is not None and all(id(p) in _GRAD_FLAT["offsets"] for p in params):
            meta = [_GRAD_FLAT["offsets"][id(p)] for p in params]
            dst = [flat[a : a + n].view(shape) for a, n, shape in meta]
        with (
            torch.cuda.graph(bwd, pool=fwd.pool(), stream=side),
            _capture_oplog("train_bwd"),
        ):
            grads = torch.autograd.grad(
                out, params, grad_outputs=grad_out, allow_unused=True
            )
            if meta is not None:
                # the gradients leave the graph in the optimizer's flat buffer instead of one clone each
                used = [(d, x) for d, x in zip(dst, grads) if x is not None]
                torch._foreach_copy_([d for d, _ in used], [x for _, x in used])
                for d, x in zip(dst, grads):
                    if x is None:
                        d.zero_()
        torch.cuda.synchronize()
        stats["captures"] += 1
        return {
            "fwd": fwd,
            "bwd": bwd,
            "inputs": inputs,
            "n_in": len(inputs),
            "out": out.detach(),
            "grad_out": grad_out,
            "grads": grads,
            "flat": flat if meta is not None else None,
            "flat_meta": meta,
        }

    def action_velocity(self, latents_action, timestep_action, cond, use_ref=False):
        if use_ref or not torch.is_grad_enabled() or not latents_action.is_cuda:
            return inner(self, latents_action, timestep_action, cond, use_ref=use_ref)
        params = [p for p in self.action_expert.parameters() if p.requires_grad]
        # the lean attention path checks the masks once per condition (a host sync); do it here,
        # outside capture, so the cached flag travels with the condition into the graph
        lean = (
            _LEAN_ATTN["flag"](cond, int(latents_action.shape[1]))
            if _LEAN_ATTN["flag"]
            else None
        )
        cond_tensors = flat(cond)
        bases, geometry, sizes = chunk_views()
        args = (latents_action, timestep_action, *cond_tensors, *bases)
        key = (
            tuple((tuple(t.shape), tuple(t.stride()), t.dtype) for t in args),
            len(params),
            tuple(k for k in cond if k not in _COND),
            int(cond.get("video_seq_len", -1)),
            lean,
            geometry,
            sizes,
            _XKV["reps"],
        )
        g = graphs.get(key)
        if g is None and lean is False:
            g = graphs[key] = False
        if g is None:
            try:
                g = capture(self, args, cond, params, len(cond_tensors), geometry)
            except Exception as exc:  # noqa: BLE001 - any capture failure keeps eager
                logger.warning(
                    "CUDA graph capture of the training action_velocity failed (%s); using eager",
                    exc,
                )
                g = False
            graphs[key] = g
        if g is False:
            stats["eager"] += 1
            return eager(self, latents_action, timestep_action, cond, use_ref=False)
        if verify:
            ref = eager(self, latents_action, timestep_action, cond, use_ref=False)
            # a private generator, so verification does not advance the default CUDA RNG the rollout samples from
            w = torch.randn(
                ref.shape,
                dtype=ref.dtype,
                device=ref.device,
                generator=torch.Generator(device=ref.device).manual_seed(1234),
            )
            g_ref = torch.autograd.grad(ref, params, grad_outputs=w, allow_unused=True)
            out = _Replay.apply(g, *args, *params)
            g_out = torch.autograd.grad(out, params, grad_outputs=w, allow_unused=True)
            stats["checks"] += 1
            if not torch.equal(ref, out):
                stats["out_mismatch"] += 1
                stats["out_maxabs"] = max(
                    stats["out_maxabs"], float((ref.float() - out.float()).abs().max())
                )
            for a, b in zip(g_ref, g_out):
                if (a is None) != (b is None) or (
                    a is not None and not torch.equal(a, b)
                ):
                    stats["grad_mismatch"] += 1
                    if a is not None and b is not None:
                        stats["grad_maxabs"] = max(
                            stats["grad_maxabs"],
                            float((a.float() - b.float()).abs().max()),
                        )
                    break
        stats["graphed"] += 1
        return _Replay.apply(g, *args, *params)

    action_velocity._train_graph = True
    action_velocity._cuda_graph = getattr(inner, "_cuda_graph", False)
    action_velocity.stats = getattr(inner, "stats", stats)
    action_velocity.train_stats = stats
    action_velocity.eager = eager
    ActionGRPOMixin.action_velocity = action_velocity
    logger.info("grad-enabled action_velocity replays CUDA graphs (verify=%s)", verify)
