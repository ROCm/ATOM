# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""One vLLM rank built on CPU and loaded with vLLM's own loader and post-processing."""

from __future__ import annotations

import os
from datetime import timedelta

import torch

from atomrl.mori_pull.planning.launch import free_port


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
        if keep_loader_stage:
            # Id passes: elements the loader leaves unwritten (vLLM's AITER MoE
            # padding) must read as 0, not as whatever torch.empty's memory held.
            with torch.no_grad():
                for p in model.parameters():
                    p.zero_()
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
