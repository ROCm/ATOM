# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""vLLM rollout adapter: layout key, supported engine arguments and offline map capture."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from typing import Any

from atomrl.mori_pull import hooks
from atomrl.mori_pull.adapters.protocols import RolloutPlanner
from atomrl.mori_pull.adapters.rollouts.vllm.model import CpuVllm
from atomrl.mori_pull.adapters.rollouts.vllm.probe import VllmRanks
from atomrl.mori_pull.derive.source_map import capture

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


class VllmAdapter(RolloutPlanner):
    name = "vllm"
    # Files, relative to the atomrl.mori_pull package, whose contents change the plan.
    code_paths = (
        "adapters/rollouts/vllm/model.py",
        "adapters/rollouts/vllm/probe.py",
        "adapters/rollouts/vllm/probe_worker.py",
    )

    # -- offline plan building (``atomrl.mori_pull.adapters.protocols.RolloutPlanner``) ----------------------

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

        from atomrl.mori_pull.derive.source_map import CheckpointIndex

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
