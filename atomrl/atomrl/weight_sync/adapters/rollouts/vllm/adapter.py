# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""vLLM rollout adapter: offline CPU/GPU probe and runtime write targets."""

from __future__ import annotations

import os
import socket
import time
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import torch
from mori.pull.plan.types import Placement

from atomrl.weight_sync import hooks
from atomrl.weight_sync.adapters.rollouts.vllm.probe import (
    CpuVllm,
    VllmRanks,
    check_engine_args,
    map_engine_args,
    split_vllm_args,
)
from atomrl.weight_sync.derive.source_map import capture


def layout_key(engine_kwargs: dict, model_dir: str | None = None) -> dict:
    parallel, rest = split_vllm_args(engine_kwargs)
    out = {
        "tp": int(
            parallel.get("tp", engine_kwargs.get("tensor_parallel_size", 1)) or 1
        ),
        "pp": int(
            parallel.get("pp", engine_kwargs.get("pipeline_parallel_size", 1)) or 1
        ),
        "dp": int(parallel.get("dp", engine_kwargs.get("data_parallel_size", 1)) or 1),
        "pcp": int(
            parallel.get("pcp", engine_kwargs.get("prefill_context_parallel_size", 1))
            or 1
        ),
        "dcp": int(
            parallel.get("dcp", engine_kwargs.get("decode_context_parallel_size", 1))
            or 1
        ),
        "expert_parallel": bool(
            parallel.get(
                "expert_parallel", engine_kwargs.get("enable_expert_parallel", False)
            )
        ),
        "engine_args": rest,
        # AITER MoE shuffle (and friends) change the loaded layout; bake the env in.
        "aiter": {
            k: os.environ.get(k)
            for k in sorted(os.environ)
            if k.startswith("VLLM_ROCM_USE_AITER")
        },
    }
    if model_dir:
        out["model"] = os.path.abspath(model_dir)
    return out


class VllmProbeSide:
    """One vLLM rank built offline for probing."""

    def __init__(
        self, model_dir: str, key: dict, rank: int = 0, device: str = "cpu"
    ) -> None:
        self.model_dir = model_dir
        self.key = key
        self.rank = rank
        self.device = device
        world = key["tp"] * key["pp"] * key["dp"] * key["pcp"]
        self._vm = CpuVllm(
            model_dir,
            tp=key["tp"],
            pp=key["pp"],
            dp=key["dp"],
            pcp=key["pcp"],
            dcp=key["dcp"],
            expert_parallel=key["expert_parallel"],
            rank=rank,
            world=world,
            engine_args=key.get("engine_args"),
        )
        if device == "cuda":
            # Gpu path: load onto the rank's device instead of forcing CPU.
            self._vm.cfg.load_config.device = (
                f"cuda:{rank % max(1, torch.cuda.device_count())}"
            )
        self._loader: dict[str, torch.Tensor] = {}
        self._final: dict[str, torch.Tensor] = {}

    def layout_key(self) -> dict:
        return dict(self.key)

    def placement(self) -> Placement:
        return Placement(
            self.rank,
            self.rank % max(1, torch.cuda.device_count()),
            socket.gethostname(),
        )

    def load_hf(self, model_dir: str) -> None:
        self._loader, self._final = self._vm.load(
            self._vm.real_weights(), keep_loader_stage=True
        )

    def load_pass(self, weights, keep_loader_stage: bool = True):
        return self._vm.load(weights, keep_loader_stage=keep_loader_stage)

    def post_load(self) -> None:
        pass  # CpuVllm.load already runs process_weights_after_loading

    def tensors(self) -> Iterable[tuple[str, torch.Tensor]]:
        return self._loader.items()

    def write_targets(self) -> Iterable[tuple[str, torch.Tensor]]:
        return self._final.items()

    def finalize(self, written: list[str]) -> None:
        return None


class VllmRuntimeSide:
    """Live vLLM rank: write targets are the engine's named parameters."""

    def __init__(
        self,
        params: Mapping[str, torch.Tensor],
        rank: int,
        local_gpu: int,
        host: str | None = None,
        key: dict | None = None,
        finalize_fn=None,
        model=None,
        model_config=None,
    ) -> None:
        self._model, self._model_config = model, model_config
        self._params = dict(params)
        self._rank = rank
        self._local_gpu = local_gpu
        self._host = host or socket.gethostname()
        self._key = key or {}
        self._finalize_fn = finalize_fn

    def load_hf(self, model_dir: str) -> None:
        raise RuntimeError("runtime side is already loaded")

    def post_load(self) -> None:
        return None

    def tensors(self) -> Iterable[tuple[str, torch.Tensor]]:
        return self._params.items()

    def write_targets(self) -> Iterable[tuple[str, torch.Tensor]]:
        return self._params.items()

    def finalize(self, written: list[str]) -> None:
        if self._finalize_fn is not None:
            self._finalize_fn(written)

    # Online quantization: vLLM's own layerwise reload loads the staged BF16 checkpoint
    # tensors and quantizes each layer once all of its weights have arrived.
    def begin_checkpoint_load(self) -> None:
        from vllm.model_executor.model_loader.reload import initialize_layerwise_reload

        from atomrl.weight_sync.adapters.rollouts.vllm import (
            cache_guard,
            fast_quant,
            load_profile,
        )

        self._fast_quant = fast_quant.install() if fast_quant.enabled() else None
        self._cache_guard = cache_guard.install() if cache_guard.enabled() else None
        self._profile = None
        if load_profile.enabled():
            self._profile = load_profile.LoadProfile(self._model)
            self._profile.start()
            self._profile_s = 0.0
        initialize_layerwise_reload(self._model)

    def load_checkpoint(self, weights: list) -> None:
        t = time.perf_counter()
        self._model.load_weights(weights)
        if self._profile is not None:
            self._profile_s += time.perf_counter() - t

    def end_checkpoint_load(self) -> None:
        from vllm.model_executor.model_loader.reload import finalize_layerwise_reload

        t = time.perf_counter()
        try:
            finalize_layerwise_reload(self._model, self._model_config)
        finally:
            if self._fast_quant is not None:
                self._fast_quant.undo()
                self._fast_quant = None
            if self._cache_guard is not None:
                n = self._cache_guard.undo()
                print(
                    f"ATOMRL_WS_CACHE_GUARD skipped {n} empty_cache calls, "
                    f"reserved {torch.cuda.memory_reserved() / 2**30:.1f} GiB",
                    flush=True,
                )
                self._cache_guard = None
            if self._profile is not None:
                finalize_s = time.perf_counter() - t
                self._profile.t["finalize"] = finalize_s
                self._profile.stop(self._profile_s + finalize_s)
                self._profile = None

    def layout_key(self) -> dict:
        return dict(self._key)

    def placement(self) -> Placement:
        return Placement(self._rank, self._local_gpu, self._host)


class VllmAdapter:
    name = "vllm"
    # Files, relative to the atomrl.weight_sync package, whose contents change the plan.
    code_paths = (
        "adapters/rollouts/vllm/probe.py",
        "adapters/rollouts/vllm/shard_maps.py",
    )

    def build_side(self, layout_key: dict, rank: int, device: str):
        return VllmProbeSide(layout_key["model"], layout_key, rank=rank, device=device)

    def distinct_ranks(self, layout_key: dict) -> list[list[int]]:
        return [[r] for r in range(self.world_size(layout_key))]

    # -- offline plan building (``atomrl.weight_sync.adapters.protocols.RolloutPlanner``) ----------------------

    def validate(self, engine_kwargs: dict, model_dir: str) -> None:
        """Raise NotImplementedError for settings the plan cannot serve."""
        check_engine_args(engine_kwargs, model_dir)

    def layout_key(self, engine_kwargs: dict, model_dir: str | None = None) -> dict:
        return layout_key(engine_kwargs, model_dir)

    def world_size(self, layout: dict) -> int:
        """Ranks of one rollout instance: ``tp x pp x dp x prefill_cp``."""
        return layout["tp"] * layout["pp"] * layout["dp"] * layout["pcp"]

    def online_quantization(self, engine_kwargs: dict) -> str | None:
        """The online quantization the loader applies (plans then read into checkpoint
        tensors), or None."""
        return engine_kwargs.get("quantization") or None

    def versions(self) -> dict:
        try:
            import vllm
        except ImportError:
            return {}
        return {"vllm": getattr(vllm, "__version__", "unknown")}

    def verify_reference(
        self,
        layout: dict,
        model_dir: str,
        out: str,
        threads: int = 32,
        prepare: Sequence[str] = (),
    ) -> tuple[Any, dict | None]:
        """What a plan's result is compared with: ``(ranks, None)`` with every rank's real
        parameters, or ``(None, params)`` for one rank. Needs ``capture_maps`` first when
        the instance is a single rank."""
        if self.world_size(layout) > 1 or layout["expert_parallel"]:
            ranks = VllmRanks(
                model_dir,
                out,
                layout["tp"],
                layout["pp"],
                layout["dp"],
                layout["pcp"],
                layout["dcp"],
                layout["expert_parallel"],
                threads,
                layout.get("engine_args"),
                prepare,
            )
            ranks._run(real=True)
            return ranks, None
        vm = self.cpu_vllm
        _, single = vm.load(vm.real_weights(), keep_loader_stage=False)
        return None, single

    def capture_maps(
        self,
        model_dir: str,
        engine_kwargs: dict,
        out: str,
        threads: int = 32,
        prepare: Sequence[str] = (),
    ) -> list[dict]:
        """Capture vLLM maps; one entry per distinct-weight group."""
        key = layout_key(engine_kwargs, model_dir)
        sharded = (
            (key["tp"], key["pp"], key["dp"], key["pcp"]) != (1, 1, 1, 1)
            or key["dcp"] > 1
            or key["expert_parallel"]
        )
        if sharded:
            ranks = VllmRanks(
                model_dir,
                out,
                key["tp"],
                key["pp"],
                key["dp"],
                key["pcp"],
                key["dcp"],
                key["expert_parallel"],
                threads,
                map_engine_args(key.get("engine_args")),
                prepare,
            )
            return ranks.capture()

        from atomrl.weight_sync.derive.source_map import CheckpointIndex

        index = CheckpointIndex.from_dir(model_dir)
        hooks.apply(prepare)
        # vLLM's parallel state can be initialized once per process: verify reuses it.
        vm = self.cpu_vllm = CpuVllm(
            model_dir, engine_args=map_engine_args(key.get("engine_args"))
        )

        def vllm_pass(k):
            loader, final = vm.load(index.id_tensors(k), keep_loader_stage=True)
            return {"loader": loader, "final": final}

        vmaps, classes = capture(index, vllm_pass, compare=("loader", "final"))
        return [{"ranks": [0], "map": vmaps["loader"], "classes": classes}]
