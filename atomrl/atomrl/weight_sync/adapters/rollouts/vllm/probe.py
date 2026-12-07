# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Offline vLLM probe: models built on CPU and loaded with vLLM's own loader.

``CpuVllm`` builds one rank in this process; ``VllmRanks`` runs one process per rank
(``shard_maps`` under torchrun) and groups ranks whose loaded weights are equal.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from datetime import timedelta

import torch

from atomrl.weight_sync.build.launch import free_port, torchrun
from atomrl.weight_sync.derive.source_map import SourceMap

# Rollout engine arguments that change serving but not the loaded weights.
VLLM_RUNTIME_ARGS = frozenset(
    {
        "gpu_memory_utilization",
        "enforce_eager",
        "disable_custom_all_reduce",
        "enable_chunked_prefill",
        "enable_prefix_caching",
        "max_num_batched_tokens",
        "max_num_seqs",
        "enable_sleep_mode",
        "disable_log_stats",
        "max_model_len",
        "enable_return_routed_experts",
        "seed",
    }
)
VLLM_PARALLEL_ARGS = {
    "tensor_parallel_size": "tp",
    "pipeline_parallel_size": "pp",
    "data_parallel_size": "dp",
    "prefill_context_parallel_size": "pcp",
    "decode_context_parallel_size": "dcp",
    "enable_expert_parallel": "expert_parallel",
}

# Quantizations weight sync supports: vLLM applies them to the BF16 checkpoint tensors as they
# load, through the same loaders as an unquantized model. The plan therefore copies BF16
# into those checkpoint tensors each sync and vLLM quantizes them itself.
# Every other quantization would need the plan to reproduce vLLM's arithmetic (computed
# parameters), which is not implemented.
ONLINE_QUANTIZATION = frozenset({"fp8_per_block"})


def split_vllm_args(engine_kwargs: dict) -> tuple[dict, dict]:
    """A rollout's vLLM engine arguments as (parallel sizes keyed by ``CpuVllm``'s
    names, the other arguments that can change the loaded weights)."""
    parallel = {
        a: engine_kwargs[k] for k, a in VLLM_PARALLEL_ARGS.items() if k in engine_kwargs
    }
    rest = {
        k: v
        for k, v in engine_kwargs.items()
        if k not in VLLM_PARALLEL_ARGS and k not in VLLM_RUNTIME_ARGS
    }
    return parallel, rest


def map_engine_args(engine_args: dict | None) -> dict | None:
    """Engine arguments to capture the maps with.

    Under online quantization the plan feeds BF16 checkpoint tensors to vLLM's own
    loaders, so the maps only need which checkpoint elements each rank's loaders read.
    vLLM quantizes each layer inside ``load_weights`` as soon as its weights are
    complete (meta-device online methods), so a quantized probe's parameters are FP8
    values and scales that hold no ids. The same loaders without the quantization
    read the same elements into BF16 parameters that do."""
    if not engine_args or engine_args.get("quantization") not in ONLINE_QUANTIZATION:
        return engine_args
    return {
        k: v
        for k, v in engine_args.items()
        if k not in ("quantization", "quantization_config")
    }


def checkpoint_dtype(model_dir: str) -> str | None:
    """The ``torch_dtype`` (or ``dtype``) the model's ``config.json`` declares."""
    with open(os.path.join(model_dir, "config.json")) as f:
        hf = json.load(f)
    for c in (hf, hf.get("text_config") or {}):
        for k in ("torch_dtype", "dtype"):
            if c.get(k):
                return str(c[k]).removeprefix("torch.")
    return None


def check_engine_args(engine_kwargs: dict, model_dir: str) -> None:
    """Reject vLLM settings the maps can't serve: the plan copies BF16 bytes, into
    vLLM's parameters as loaded or, for online quantization, into checkpoint tensors
    vLLM loads itself; other quantizations (computed parameters) are not implemented."""
    q = engine_kwargs.get("quantization")
    if q and q not in ONLINE_QUANTIZATION:
        raise NotImplementedError(
            f"vLLM quantization={q!r} is not supported: weight sync moves BF16 weights, "
            f"either as loaded (no quantization) or into checkpoint tensors that vLLM "
            f"quantizes as it loads them (supported: {sorted(ONLINE_QUANTIZATION)}). "
            f"Other quantizations compute their parameters from the weights."
        )
    dtype = str(engine_kwargs.get("dtype") or "auto")
    if dtype == "auto":
        dtype = checkpoint_dtype(model_dir) or "unknown"
    if dtype not in ("bfloat16", "bf16"):
        raise NotImplementedError(
            f"MORI weight sync copies BF16 weights; vLLM dtype is {dtype}"
        )


class CpuVllm:
    """A vLLM model built on CPU, loaded with the engine's own loader and post-processing.

    ``world > 1`` builds this process's shard. vLLM's world is
    ``dp x pp x prefill_cp x tp``; expert parallel is a flag that splits whole experts
    across that group instead of tensor-sharding each one. Every rank passes
    ``local_rank=0`` because the parameters stay on CPU. ``engine_args`` are the
    rollout's weight-relevant engine arguments (``split_vllm_args``).
    """

    def __init__(
        self,
        model_dir: str,
        tp: int = 1,
        pp: int = 1,
        dp: int = 1,
        pcp: int = 1,
        dcp: int = 1,
        expert_parallel: bool = False,
        rank: int = 0,
        world: int = 1,
        engine_args: dict | None = None,
    ) -> None:
        from vllm.config import set_current_vllm_config
        from vllm.distributed import (
            init_distributed_environment,
            initialize_model_parallel,
        )
        from vllm.engine.arg_utils import EngineArgs

        self.tp, self.pp, self.dp, self.pcp, self.dcp = tp, pp, dp, pcp, dcp
        self.expert_parallel = expert_parallel
        self.engine_args = {"dtype": "bfloat16", **(engine_args or {})}
        args = dict(
            model=model_dir, **self.engine_args, enforce_eager=True, max_model_len=2048
        )
        if world > 1:
            args.update(
                tensor_parallel_size=tp,
                pipeline_parallel_size=pp,
                data_parallel_size=dp,
                prefill_context_parallel_size=pcp,
                decode_context_parallel_size=dcp,
                enable_expert_parallel=expert_parallel,
                distributed_executor_backend="external_launcher",
            )
        self.cfg = EngineArgs(**args).create_engine_config()
        self.cfg.load_config.device = "cpu"
        self._ctx = set_current_vllm_config(self.cfg)
        self._ctx.__enter__()

        # A torchrun worker joins the store torchrun already started. Opening a second
        # store on WEIGHT_MAP_PORT leaves every rank a client of a port nobody listens
        # on. The single-process capture has no torchrun, so it opens its own.
        # One GPU is visible and the weights stay on CPU, so every rank reports
        # local rank 0 and the model-parallel groups do not open an NCCL communicator.
        if world > 1:
            from vllm.distributed import parallel_state

            method = "env://"
            original = parallel_state.init_model_parallel_group

            def groups_without_nccl(*args, **kwargs):
                kwargs["use_device_communicator"] = False
                return original(*args, **kwargs)

            parallel_state.init_model_parallel_group = groups_without_nccl
        else:
            method = None
        for attempt in range(5):
            if world == 1:
                port = os.environ.get("WEIGHT_MAP_PORT") if attempt == 0 else None
                method = f"tcp://127.0.0.1:{port or free_port()}"
            try:
                init_distributed_environment(
                    world_size=world,
                    rank=rank,
                    local_rank=0,
                    backend="gloo",
                    distributed_init_method=method,
                    timeout=timedelta(seconds=120),
                )
                break
            except torch.distributed.DistNetworkError as e:
                # free_port() can race with other processes on a busy node.
                if world > 1 or "EADDRINUSE" not in str(e) or attempt == 4:
                    raise
        initialize_model_parallel(
            tp,
            pp,
            prefill_context_model_parallel_size=pcp,
            decode_context_model_parallel_size=dcp,
        )

    def load(self, weights, keep_loader_stage: bool):
        from vllm.model_executor.model_loader.utils import (
            initialize_model,
            process_weights_after_loading,
        )
        from vllm.utils.torch_utils import set_default_torch_dtype

        self.cfg.compilation_config.static_forward_context.clear()
        with set_default_torch_dtype(self.cfg.model_config.dtype), torch.device("cpu"):
            model = initialize_model(
                vllm_config=self.cfg, model_config=self.cfg.model_config
            )
        model.load_weights(weights(model) if callable(weights) else weights)
        loader = (
            {n: p.detach().clone() for n, p in model.named_parameters()}
            if keep_loader_stage
            else None
        )
        process_weights_after_loading(model, self.cfg.model_config, torch.device("cpu"))
        final = {n: p.detach() for n, p in model.named_parameters()}
        return loader, final

    def real_weights(self):
        """The real checkpoint through vLLM's own weight iterator, bound to the model."""
        from vllm.model_executor.model_loader import get_model_loader

        loader = get_model_loader(self.cfg.load_config)
        return lambda model: loader.get_all_weights(self.cfg.model_config, model)


class VllmRanks:
    """One vLLM process per rank (``shard_maps``), grouped by identical weights.

    Tensor, pipeline and expert parallel put different weights on different ranks, so
    each distinct rank gets its own map and plan. Data-parallel and context-parallel
    ranks that loaded the same bytes share one.
    """

    def __init__(
        self,
        model_dir: str,
        out: str,
        tp: int,
        pp: int,
        dp: int,
        pcp: int,
        dcp: int,
        expert_parallel: bool,
        threads: int,
        engine_args: dict | None = None,
        prepare: Sequence[str] = (),
    ) -> None:
        self.model, self.out = model_dir, out
        self.engine_args = {"dtype": "bfloat16", **(engine_args or {})}
        self.prepare = list(prepare)
        self.tp, self.pp, self.dp, self.pcp, self.dcp = tp, pp, dp, pcp, dcp
        self.expert_parallel, self.threads = expert_parallel, threads
        self.world = tp * pp * dp * pcp
        self.groups: list[dict] = []

    def _run(self, real: bool) -> None:
        cmd = [
            "-m",
            "atomrl.weight_sync.adapters.rollouts.vllm.shard_maps",
            "--model",
            self.model,
            "--out",
            os.path.join(self.out, "vllm_ranks"),
            "--tp",
            str(self.tp),
            "--pp",
            str(self.pp),
            "--dp",
            str(self.dp),
            "--pcp",
            str(self.pcp),
            "--dcp",
            str(self.dcp),
            "--engine-args",
            json.dumps(self.engine_args),
            "--prepare",
            json.dumps(self.prepare),
            "--threads",
            str(max(1, self.threads // self.world)),
        ]
        if self.expert_parallel:
            cmd.append("--ep")
        if real:
            cmd.append("--real")
        torchrun(self.world, cmd)

    def capture(self) -> list[dict]:
        self._run(real=False)
        seen: dict[str, int] = {}
        for r in range(self.world):
            m = SourceMap.load(os.path.join(self.out, "vllm_ranks", f"vllm_rank{r}.pt"))
            fp = _rank_fingerprint(m)
            gi = seen.get(fp)
            if gi is None:
                seen[fp] = gi = len(self.groups)
                self.groups.append(
                    {"ranks": [], "map": m, "classes": m.meta.get("classes", {})}
                )
            self.groups[gi]["ranks"].append(r)
        return self.groups

    def real_params(self, rank: int) -> dict:
        return torch.load(
            os.path.join(self.out, "vllm_ranks", f"real_rank{rank}.pt"),
            weights_only=False,
        )["params"]


def _rank_fingerprint(m: SourceMap) -> str:
    h = hashlib.sha1()
    for name in sorted(m.params):
        h.update(name.encode())
        h.update(m.params[name].fingerprint().encode())
    h.update(json.dumps(m.meta.get("classes", {}), sort_keys=True).encode())
    h.update(json.dumps(m.meta.get("permutations", {}), sort_keys=True).encode())
    return h.hexdigest()
