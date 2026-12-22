# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The RLHFModelRunner every ATOM replica runs, which can disable aiter custom all-reduce.

It also fixes three ways ATOM's weight sync silently or loudly fails for
DeepSeek-V4.1: the factory answers class-level capability questions for the
runner it builds (``_ResolvesToRunner``), ``clear_kv_cache`` tolerates a runner
with no ``kv_cache``, and native group32 FP8 weights are requantized
(``quantize_native_group``). With ``ATOMRL_ATOM_SLEEP_KEEPS_WEIGHTS=1`` a sleep
moves the weights to host memory instead of discarding them (``offload_weights``),
for a trainer that does not sync every weight.

When ``ATOMRL_DISABLE_CUSTOM_AR=1`` is set, monkey-patches aiter so that
``CustomAllreduce`` is never instantiated.  This avoids the
``hipIpcGetMemHandle`` / ``exit(0)`` crash on ROCm where
``hipDeviceMallocUncached`` memory does not support IPC handles.

The patch runs inside ``_setup_device_and_distributed``, *after* the normal
import chain has initialized aiter, but *before* ``init_dist_env`` is called
(which would trigger the fatal HIP IPC path).

Usage: pass ``runner_qualname="atomrl.engine.inference.model_runner_nocustomar.NoCustomARModelRunner"``
to ``AsyncLLMEngine`` (via ``engine_kwargs``).
"""

import importlib
import logging
import os
import sys

logger = logging.getLogger("atom")

_patched = False


def _patch_disable_custom_ar():
    """Permanently disable aiter custom all-reduce.

    Uses sys.modules to access aiter submodules (already loaded by
    RLHFModelRunner's import chain) instead of ``import aiter.dist.parallel_state``
    which would trigger a circular import through aiter.__init__.
    """
    global _patched
    if _patched:
        return
    _patched = True

    _ps = sys.modules["aiter.dist.parallel_state"]
    _comm = sys.modules["aiter.ops.communication"]

    _ps._ENABLE_CUSTOM_ALL_REDUCE = False
    os.environ["ATOM_USE_CUSTOM_ALL_GATHER"] = "0"

    def _noop(enable: bool) -> None:
        pass

    _ps.set_custom_all_reduce = _noop
    _comm.set_custom_all_reduce = _noop

    import torch

    _GC = _ps.GroupCoordinator

    def _all_gather_nccl(self, input_, dim=0):
        world_size = self.world_size
        input_size = input_.size()
        output_tensor = torch.empty(
            (world_size,) + input_size,
            dtype=input_.dtype,
            device=input_.device,
        )
        torch.distributed.all_gather_into_tensor(
            output_tensor,
            input_,
            group=self.device_group,
        )
        output_tensor = output_tensor.movedim(0, dim)
        return output_tensor.reshape(
            input_size[:dim] + (world_size * input_size[dim],) + input_size[dim + 1 :]
        )

    _GC._all_gather_out_place = _all_gather_nccl
    logger.info("Patched _all_gather_out_place to NCCL fallback")

    def _init_dist_env_no_ca(
        tensor_model_parallel_size,
        rankID,
        backend="cpu:gloo,cuda:nccl",
        distributed_init_method="env://",
        local_rank=-1,
        data_parallel_size=1,
        data_parallel_rank=0,
        **extra_kwargs,
    ):
        pipeline_model_parallel_size = 1
        world_size = pipeline_model_parallel_size * tensor_model_parallel_size
        _ps.init_distributed_environment(
            world_size=world_size,
            rank=rankID,
            distributed_init_method=distributed_init_method,
            backend=backend,
            local_rank=local_rank,
            data_parallel_size=data_parallel_size,
            data_parallel_rank=data_parallel_rank,
        )
        _ps.ensure_model_parallel_initialized(
            tensor_model_parallel_size,
            pipeline_model_parallel_size,
            data_parallel_size=data_parallel_size,
        )
        logger.info(
            "init_dist_env (no custom AR): rank=%d/%d ready",
            rankID,
            tensor_model_parallel_size,
        )

    _comm.init_dist_env = _init_dist_env_no_ca

    _aiter = sys.modules.get("aiter")
    if _aiter is not None:
        _aiter.init_dist_env = _init_dist_env_no_ca

    logger.info(
        "Patched aiter: custom all-reduce permanently disabled (hipIpcGetMemHandle workaround)"
    )


def round_stochastically(x, fp8_dtype, generator=None):
    """``x`` (float, within ``fp8_dtype``'s range) to ``fp8_dtype``: each element to one of
    the two values around it, the far one with probability (distance to the near one) /
    (distance between them), so its expected value is ``x``; an element already
    representable stays. E4M3 (OCP) only -- other formats round to nearest."""
    import torch

    q = x.to(fp8_dtype)
    if fp8_dtype != torch.float8_e4m3fn:
        return q
    qf = q.float()
    err = x.float() - qf
    bits = q.view(torch.uint8).to(torch.int16)
    mag, sign = bits & 0x7F, bits & 0x80
    away = (qf == 0) | ((err > 0) == (qf > 0))  # the other value is further from zero
    other_mag = torch.where(away, mag + 1, mag - 1).clamp(0, 0x7E)  # 0x7F is NaN
    other_sign = torch.where(qf == 0, (err < 0).to(torch.int16) * 0x80, sign)
    other = (other_sign | other_mag).to(torch.uint8)
    gap = (other.view(fp8_dtype).float() - qf).abs()
    p = torch.where(gap > 0, err.abs() / gap, torch.zeros_like(gap))
    take = torch.rand(x.shape, device=x.device, generator=generator) < p
    return torch.where(take, other, q.view(torch.uint8)).view(fp8_dtype)


def quantize_native_group(weight, rows: int, fp8_dtype, generator=None):
    """``weight`` [N, K] in a native group32 layout: ``fp8_dtype`` with one
    power-of-two scale per ``rows`` x 32 block, the scales E8M0 [N / rows, K / 32]
    (DeepSeek-V4.1 stores its linears so with ``rows`` 32). A scale is
    ``2 ** ceil(log2(amax / fp8_max))``, as the release and ATOM's
    ``quantize_fp8`` round it, so a dequantized release weight comes back as the
    same values.

    The values are rounded stochastically: a training step moves a weight far less
    than an FP8 step (an Adam step of 5e-6 against ~2e-3 between neighbours at
    |w| ~ 0.02), and a released weight starts exactly on the grid, so rounding to
    nearest returned the released value at every sync and the rollout never saw
    the training (rollout k3 doubled in six steps at lr 5e-6)."""
    import torch

    n, k = weight.shape
    fp8_max = torch.finfo(fp8_dtype).max
    blocks = weight.float().view(n // rows, rows, k // 32, 32)
    amax = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-4)
    mantissa, exponent = torch.frexp(amax / fp8_max)  # an exact power of two stays put
    exponent = torch.where(mantissa == 0.5, exponent - 1, exponent)
    scale = torch.ldexp(torch.ones_like(amax), exponent)
    q = round_stochastically(
        (blocks / scale[:, None, :, None]).clamp(-fp8_max, fp8_max),
        fp8_dtype,
        generator,
    )
    return q.view(n, k), scale.to(torch.float8_e8m0fnu)


def _native_group_fp8(module) -> bool:
    """An FP8 weight in ``native_a8_group_rows`` x 32 blocks with E8M0 scales (DeepSeek-V4.1's
    linears); W4A8 FP4 weights carry the same attribute, packed into another dtype."""
    import torch

    weight = getattr(module, "weight", None)
    return (
        getattr(module, "native_a8_group_rows", None) is not None
        and weight is not None
        and weight.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
    )


def _sleep_keeps_weights() -> bool:
    return os.environ.get("ATOMRL_ATOM_SLEEP_KEEPS_WEIGHTS", "0") in (
        "1",
        "true",
        "True",
    )


# torch's pinned allocator rounds every allocation up to a power of two and pins all of it:
# as one tensor, the 84.8 GB of a V4.1 TP rank pinned 137 GB.
HOST_CHUNK_BYTES = 1 << 32


def host_weight_buffers(runner) -> dict:
    """Host tensors shaped like every parameter of ``runner.model``: views of pinned
    allocations of at most ``HOST_CHUNK_BYTES`` (parameters packed largest first), made
    when the runner starts. Pinned per parameter at the first sleep instead, ~70 GB a
    card of V4.1 took past ATOM's timeout for `release_memory` on a busy host."""
    import torch

    params = list(runner.model.named_parameters())
    sizes = [
        -(-p.numel() * p.element_size() // 256) * 256 for _, p in params
    ]  # aligned views
    used, place = [], {}
    for i in sorted(range(len(params)), key=lambda i: -sizes[i]):
        c = next(
            (c for c, u in enumerate(used) if u + sizes[i] <= HOST_CHUNK_BYTES),
            len(used),
        )
        if c == len(used):
            used.append(0)
        place[i] = (c, used[c])
        used[c] += sizes[i]
    chunks = [
        torch.empty(u, dtype=torch.uint8, pin_memory=torch.cuda.is_available())
        for u in used
    ]
    views = {}
    for i, (name, p) in enumerate(params):
        c, offset = place[i]
        nbytes = p.numel() * p.element_size()
        views[name] = chunks[c][offset : offset + nbytes].view(p.dtype).view(p.shape)
    logger.info(
        "host copy of %d parameters: %.1f GB in %d pinned chunks",
        len(params),
        sum(sizes) / 1e9,
        len(chunks),
    )
    return views


def offload_weights(runner) -> None:
    """Every parameter of ``runner.model`` to host memory, the device copy freed.

    ATOM's sleep discards the weights and counts on the next sync to rewrite
    every one; a trainer that syncs only what it trains (DeepSeek-V4.1 keeps its
    routed experts and indexers frozen) would wake to empty ones."""
    import torch

    from atom.rollout.memory_manager import release_cudagraphs

    release_cudagraphs(runner)
    host = getattr(runner, "_host_weights", None)
    if host is None:
        host = runner._host_weights = host_weight_buffers(runner)
    for name, p in runner.model.named_parameters():
        host[name].copy_(p.data, non_blocking=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    for p in runner.model.parameters():
        p.data = torch.empty(0, dtype=p.dtype, device=p.device)
    for module in runner._weight_memory_modules():
        module.release_weight_memory()
    runner._weights_offloaded = True
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def restore_weights(runner) -> None:
    """The parameters ``offload_weights`` moved, back on the device as they were."""
    import torch

    for name, p in runner.model.named_parameters():
        p.data = runner._host_weights[name].to(runner.device, non_blocking=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    runner._weights_offloaded = False
    for module in runner._weight_memory_modules():
        module.resume_weight_memory()


def recapture_cudagraphs(runner) -> None:
    """Capture again the graphs a sleep released, as ATOM's ``_recapture_cudagraphs_if_needed``
    does once the weights and ``kv_cache`` are both back -- for a runner that has no ``kv_cache``.
    A failed capture leaves the runner eager, as ATOM's does."""
    label = getattr(runner, "label", "runner")
    logger.info(
        "%s: recapturing CUDA graphs after sleep/wake (KV pools stayed on the device)",
        label,
    )
    try:
        runner.capture_cudagraph()
    except Exception:
        logger.exception(
            "%s: CUDA graph recapture failed; falling back to enforce_eager", label
        )
        runner.enforce_eager, runner.req_graph = True, None
    runner._graphs_released_for_sleep = False
    if hasattr(runner, "_graphs_backup_keys"):
        del runner._graphs_backup_keys


def score_at_sampling_temperature(gather, runner):
    """ATOM's ``gather_token_logprobs`` on the distribution each request was sampled from.

    ATOM samples with ``logits / T`` but scores the sampled token on the raw logits, while the
    trainer scores old log-probs at the sampling temperature (``logits.float() / T``, as verl
    does). At T = 0.8 their ratio, p_0.8 / p_1, became every token's rollout-correction weight
    -- down to 0.0017 -- where the behaviour policy was p_0.8 all along. Greedy rows (T at ATOM's
    floor) keep their logits; at T = 1 nothing changes. Speculative and grammar-snapshot scoring
    are left to ATOM."""
    import torch

    def scored(logits, sampled_ids, batch, metadata=None, *, snapshot=None, rows=None):
        if metadata is None and snapshot is None:
            t = runner.forward_vars["temperatures"].gpu[: logits.shape[0]].float()
            t = torch.where(t > 1e-5, t, torch.ones_like(t))
            # ATOM's rows are [vocab shards, shard size] each.
            logits = logits.float() / t.view(-1, *(1,) * (logits.dim() - 1))
        return gather(
            logits, sampled_ids, batch, metadata, snapshot=snapshot, rows=rows
        )

    scored.atomrl_wraps = gather
    return scored


def rank_shard(tensor, shape: tuple, rank: int, world: int):
    """This TP rank's part of a full ``tensor`` for a parameter of ``shape``."""
    if tuple(tensor.shape) == tuple(shape):
        return tensor
    for dim, (full, part) in enumerate(zip(tensor.shape, shape)):
        if full == part * world and tensor.dim() == len(shape):
            return tensor.narrow(dim, rank * part, part)
    raise ValueError(
        f"a {tuple(tensor.shape)} weight does not shard onto {tuple(shape)} over TP {world}"
    )


def loaded_shard(module, param, tensor):
    """This rank's part of a full ``tensor`` laid out as the module's loader lays a checkpoint
    out: ATOM pads some TP shards past an even split (DeepSeek-V4.1's shared-expert down
    projection at TP8, 288 -> 320 columns, zeros behind), which only its ``weight_loader``
    knows. A full-precision buffer of the parameter's shape, as ATOM's packed FP8 path uses.
    """
    import torch

    loader = getattr(module, "weight_loader", None)
    if loader is None:
        raise ValueError(
            f"a {tuple(tensor.shape)} weight does not shard onto {tuple(param.shape)} and its module has no loader"
        )
    buf = torch.nn.Parameter(
        torch.zeros(param.shape, dtype=torch.float32, device=tensor.device),
        requires_grad=False,
    )
    process = getattr(param, "weight_loader_process", None)
    if process is not None:
        buf.weight_loader_process = process
    loader(buf, tensor.float())
    return buf.data


class _ResolvesToRunner(type):
    """Class-level lookups on the factory answer for the runner it builds.

    ATOM decides what a deployment may do from the runner CLASS before any
    runner exists: ``atom.mono.runtime.deployment._takes_weight_updates`` asks
    ``hasattr(cls, "update_weights")``. Asked of a factory with no such
    attribute, the answer was no, so DeepSeek-V4.1 decoded through "mono" --
    whose weight copies no sync reaches, under parameter names no sync matches
    -- and every weight update applied nothing.
    """

    def __getattr__(cls, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(cls.runner_class(), name)


class NoCustomARModelRunner(metaclass=_ResolvesToRunner):
    """Lazy-import wrapper that creates a patched RLHFModelRunner subclass.

    The real base class is resolved inside the spawned subprocess (avoids
    importing ATOM/aiter in the driver).  The subclass applies the aiter
    patch inside ``_setup_device_and_distributed`` — after aiter is fully
    imported but before ``init_dist_env`` triggers the HIP IPC path.
    """

    _real_cls = None

    @classmethod
    def runner_class(cls):
        if cls._real_cls is not None:
            return cls._real_cls
        from atom.rollout.model_runner_ext import RLHFModelRunner

        class _PatchedRunner(RLHFModelRunner):
            def __init__(self, rank, config, *args, **kwargs):
                super().__init__(rank, config, *args, **kwargs)
                if _sleep_keeps_weights():
                    self._host_weights = host_weight_buffers(self)
                atom_runner = importlib.import_module("atom.model_engine.model_runner")
                if not hasattr(atom_runner.gather_token_logprobs, "atomrl_wraps"):
                    atom_runner.gather_token_logprobs = score_at_sampling_temperature(
                        atom_runner.gather_token_logprobs, self
                    )

            def clear_kv_cache(self) -> bool:
                # ATOM sets `kv_cache` only when the shared paged pool is not
                # empty. A model whose attention builders own every pool
                # (DeepSeek-V4.1) never gets it, and the mixin reads it
                # unguarded, so the clear that ends every weight sync raised.
                if not hasattr(self, "kv_cache"):
                    self.kv_cache = None
                return super().clear_kv_cache()

            def _release_weights(self) -> None:
                if _sleep_keeps_weights():
                    return offload_weights(self)
                return super()._release_weights()

            @property
            def restores_released_weights(self) -> bool:
                # Moved to host memory whole, the base comes back without a sync.
                return _sleep_keeps_weights()

            def _resume_weights(self) -> None:
                if getattr(self, "_weights_offloaded", False):
                    return restore_weights(self)
                return super()._resume_weights()

            def _recapture_cudagraphs_if_needed(
                self, *, replace_live_graphs=False
            ) -> None:
                # ATOM recaptures once `kv_cache` is back, and a model whose attention builders
                # own every pool (DeepSeek-V4.1) never sets it: its pools stay on the device
                # through sleep, only the weights move, and the graphs the weight release dropped
                # were never recaptured -- the first decode after a wake replayed one that was
                # gone (KeyError (None, (64, 0)) in `region_graph.replay`).
                # An ATOM that frees and rebuilds those pools itself sets `_kv_cache_num_blocks` at
                # the release and clears it at the rebuild, and recaptures on its own path. One that
                # keeps them (`Config.sleep_keeps_kv_cache`) sets nothing and recaptures after the
                # KV wake, once the sync has allocated the weights (`allocate_weights_on_sync`).
                pools_stayed = (
                    getattr(self, "kv_cache", None) is None
                    and not hasattr(self, "_kv_cache_num_blocks")
                    and not getattr(
                        getattr(self, "config", None), "sleep_keeps_kv_cache", False
                    )
                )
                weights_back = not (
                    getattr(self, "_weights_offloaded", False)
                    or getattr(self, "_weights_discarded", False)
                )
                if (
                    pools_stayed
                    and weights_back
                    and not getattr(self, "enforce_eager", True)
                    and getattr(self, "_graphs_released_for_sleep", False)
                ):
                    return recapture_cudagraphs(self)
                return super()._recapture_cudagraphs_if_needed(
                    replace_live_graphs=replace_live_graphs
                )

            def _requantized_on_sync(self, module, name, param) -> bool:
                # ATOM main refuses a whole sync before its first write when a parameter's FP8
                # layout is not in its own table, which has no native group32.
                if _native_group_fp8(module) and name in ("weight", "weight_scale"):
                    return True
                return super()._requantized_on_sync(module, name, param)

            def _requantize_fp8_weight(self, module, param_name, param, tensor) -> bool:
                # ATOM's own knows per_1x128, per-tensor and per-token, and for any
                # other layout -- a native group32 weight, every FP8 linear of
                # DeepSeek-V4.1 -- writes nothing while the update is counted.
                if not _native_group_fp8(module):
                    return super()._requantize_fp8_weight(
                        module, param_name, param, tensor
                    )
                try:
                    tensor = rank_shard(
                        tensor, tuple(param.shape), self.rank, self.world_size
                    )
                except ValueError:
                    tensor = loaded_shard(module, param, tensor.to(self.device))
                q, scale = quantize_native_group(
                    tensor.to(self.device), module.native_a8_group_rows, param.dtype
                )
                # the scale rides on the weight's fence, as in ATOM's per_1x128 path
                self._copy_into_param(param, q)
                module.weight_scale.data.copy_(scale.view(module.weight_scale.dtype))
                self._post_process_fp8_weight(module, param)
                return True  # ATOM main credits the weight and its scale only when told

            def _setup_device_and_distributed(self, rank, config):
                _dbg2 = os.environ.get("ATOMRL_DEBUG", "0") in ("1", "true", "True")
                disable = os.environ.get("ATOMRL_DISABLE_CUSTOM_AR", "0") in (
                    "1",
                    "true",
                    "True",
                )
                if _dbg2:
                    logger.info(
                        "[DBG] _PatchedRunner._setup_device_and_distributed: rank=%s disable_ca=%s tp=%s",
                        rank,
                        disable,
                        getattr(config, "tensor_parallel_size", "?"),
                    )
                if disable:
                    _patch_disable_custom_ar()
                super()._setup_device_and_distributed(rank, config)

        cls._real_cls = _PatchedRunner
        return _PatchedRunner

    def __new__(cls, rank, *args, **kwargs):
        if os.environ.get("ATOMRL_DEBUG", "0") in ("1", "true", "True"):
            logger.info(
                "[DBG] NoCustomARModelRunner: creating _PatchedRunner(rank=%s)", rank
            )
        return cls.runner_class()(rank, *args, **kwargs)
