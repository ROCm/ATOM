# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ZhangDanyang-AMD
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM RolloutReplica adapter for verl.

Bridges verl's ``RolloutReplica`` interface to AtomRL's ``ATOMRayServer`` so
that verl can use ATOM as a rollout backend. Each replica launches one server
on its own workers' GPUs. The server streams every request through ATOM's
group pump, which is safe under the concurrent ``generate()`` calls verl's
agent loop issues; the plain engine call is not.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Mapping
from typing import Any

import ray
from verl.workers.rollout.replica import RolloutReplica, TokenOutput

logger = logging.getLogger(__name__)

SERVER_NAME_PREFIX = "atomrl-verl-atom-"
SERVER_NAMESPACE = "atomrl"


def server_name(replica_rank: int) -> str:
    """Name of a replica's server, scoped to the Ray job that runs the trainer.

    The replicas and the training workers are created under the same driver,
    so both sides see the same job id; another job on the cluster does not.
    """
    job_id = ray.get_runtime_context().get_job_id()
    return f"{SERVER_NAME_PREFIX}{job_id}-{replica_rank}"


def _resource_name() -> str:
    from verl.utils.device import get_resource_name

    return get_resource_name()


def _make_verl_server_cls():
    """Create an ATOMRayServer subclass with verl's ``generate()`` signature."""
    from atomrl.engine.inference.atom_group_pump import AtomGroupPump
    from atomrl.engine.inference.atom_ray_server import ATOMRayServer

    class _ATOMServerForVerl(ATOMRayServer):
        def __init__(self, *args, prompt_length: int, response_length: int, **kwargs):
            super().__init__(*args, **kwargs)
            self._prompt_length = int(prompt_length)
            self._response_length = int(response_length)
            self.global_steps = None

        async def set_global_steps(self, global_steps: int):
            """Record the trainer step whose weights this server now holds."""
            self.global_steps = global_steps

        async def node_id(self) -> str:
            return ray.get_runtime_context().get_node_id()

        async def launch(self) -> bool:
            await super().launch()
            self._pump = AtomGroupPump(self.engine)
            return True

        async def generate(
            self,
            request_id: str = "",
            prompt_ids: list[int] | None = None,
            prompt: list[int] | None = None,
            sampling_params: dict | None = None,
            **kwargs,
        ):
            actual_prompt = list(prompt_ids or prompt or [])
            params = dict(sampling_params or {})
            if "max_tokens" not in params and "max_new_tokens" not in params:
                params["max_tokens"] = max(
                    1,
                    min(
                        self._response_length,
                        self._prompt_length
                        + self._response_length
                        - len(actual_prompt),
                    ),
                )
            max_tokens = int(params.get("max_tokens", params.get("max_new_tokens")))
            result = await super().generate(
                prompt=actual_prompt,
                sampling_params=params,
                request_id=request_id or None,
            )
            token_ids = result.get("token_ids", []) if isinstance(result, dict) else []
            logprobs = result.get("logprobs") if isinstance(result, dict) else None
            return TokenOutput(
                token_ids=token_ids,
                log_probs=[float(x) for x in logprobs] if logprobs else None,
                stop_reason="length" if len(token_ids) >= max_tokens else "completed",
                extra_fields={"global_steps": self.global_steps},
            )

    return _ATOMServerForVerl


class ATOMRolloutReplica(RolloutReplica):
    """verl ``RolloutReplica`` backed by one AtomRL ``ATOMRayServer``."""

    async def launch_servers(self):
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

        resource_name = _resource_name()
        worker_infos = await asyncio.gather(
            *[
                w.__ray_call__.remote(
                    lambda self: (
                        ray.get_runtime_context().get_node_id(),
                        ray.get_runtime_context().get_accelerator_ids()[resource_name][
                            0
                        ],
                    )
                )
                for w in self.workers
            ]
        )
        node_id = worker_infos[0][0]
        gpu_ids_str = ",".join(str(gpu) for _, gpu in worker_infos)
        env_vars = {
            "CUDA_VISIBLE_DEVICES": gpu_ids_str,
            "HIP_VISIBLE_DEVICES": gpu_ids_str,
            "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1",
            "RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES": "1",
            "RAY_EXPERIMENTAL_NOSET_ROCR_VISIBLE_DEVICES": "1",
            "NCCL_CUMEM_ENABLE": "0",
            "MASTER_PORT": str(29500 + self.replica_rank),
            "LUMEN_REPLICA_RANK": str(self.replica_rank),
        }
        for key in ("ATOM_ISOLATE_TORCH_COMPILE_CACHE", "TORCHDYNAMO_DISABLE"):
            if key in os.environ:
                env_vars[key] = os.environ[key]

        cfg = self.config
        server_cls = ray.remote(_make_verl_server_cls())
        handle = server_cls.options(
            num_gpus=0,
            num_cpus=1,
            name=server_name(self.replica_rank),
            namespace=SERVER_NAMESPACE,
            max_concurrency=int(getattr(cfg, "ray_actor_max_concurrency", 0) or 1024),
            scheduling_strategy=NodeAffinitySchedulingStrategy(
                node_id=node_id, soft=False
            ),
            runtime_env={"env_vars": env_vars},
        ).remote(
            model_name=self._model_path(),
            engine_kwargs=self._build_engine_kwargs(),
            replica_rank=self.replica_rank,
            base_seed=getattr(cfg, "seed", None),
            prompt_length=cfg.prompt_length,
            response_length=cfg.response_length,
        )
        await handle.launch.remote()
        logger.info(
            "ATOMRolloutReplica[%d]: ATOMRayServer launched on GPUs %s",
            self.replica_rank,
            gpu_ids_str,
        )
        self._server_handle = handle
        self.servers = [handle]

    def _model_path(self) -> str:
        model_config = self.model_config
        return model_config.path if hasattr(model_config, "path") else str(model_config)

    async def wake_up(self):
        # ATOM stays resident next to the trainer, as in AtomRL's own recipes.
        pass

    async def sleep(self):
        pass

    async def abort_all_requests(self, reject_request: bool = False):
        """Drain in-flight requests; ATOM does not reject newly submitted work.

        ``reject_request`` is retained only for verl API compatibility.
        """
        await asyncio.gather(
            *[s.wait_for_requests_to_drain.remote() for s in self.servers]
        )

    async def resume_generation(self):
        pass

    async def clear_kv_cache(self):
        await asyncio.gather(*[s.reset_prefix_cache.remote() for s in self.servers])

    async def release_kv_cache(self):
        await self.sleep()

    async def resume_kv_cache(self):
        await self.wake_up()

    async def start_profile(self, **kwargs):
        pass

    async def stop_profile(self):
        pass

    def _build_engine_kwargs(self) -> dict[str, Any]:
        cfg = self.config
        kwargs: dict[str, Any] = {
            "tensor_parallel_size": cfg.tensor_model_parallel_size,
            "dtype": str(cfg.dtype),
            "enforce_eager": getattr(cfg, "enforce_eager", True),
            "gpu_memory_utilization": cfg.gpu_memory_utilization,
            "max_model_len": cfg.max_model_len,
            "max_num_batched_tokens": cfg.max_num_batched_tokens,
            "max_num_seqs": cfg.max_num_seqs,
            "enable_chunked_prefill": getattr(cfg, "enable_chunked_prefill", True),
        }
        quantization = _quantization_name(getattr(cfg, "quantization", None))
        if quantization:
            kwargs["quantization"] = quantization
        if hasattr(cfg, "enable_prefix_caching"):
            kwargs["enable_prefix_caching"] = cfg.enable_prefix_caching
        extra = getattr(cfg, "engine_kwargs", None)
        if extra and hasattr(extra, "get"):
            atom_extra = extra.get("atom", {})
            if hasattr(atom_extra, "items"):
                kwargs.update(dict(atom_extra.items()))
        return kwargs


def _quantization_name(value: Any) -> str | None:
    """ATOM's quantization method from verl's string or structured config.

    verl 0.10 made ``rollout.quantization`` a ``RolloutQuantizationConfig``;
    that object is always truthy, so only a named method is forwarded.
    """
    if value is None or isinstance(value, str):
        return value or None
    if isinstance(value, Mapping) or hasattr(value, "get"):
        for key in ("method", "name", "quant_method"):
            name = value.get(key) if hasattr(value, "get") else None
            if name:
                return str(name)
        return None
    for key in ("method", "name", "quant_method"):
        name = getattr(value, key, None)
        if name:
            return str(name)
    return None
