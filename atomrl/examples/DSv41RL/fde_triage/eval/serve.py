# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM's OpenAI server for the trained model, on the engine class AtomRL's rollouts use.

Full parameters: ``--model`` is the directory of export_fullparam.py.
LoRA: ``--model`` is the released checkpoint and ADAPTER the run's adapter.safetensors; the adapter is
written once, through the rollouts' weight sync, before the port opens.
serve.sh sets the environment. The other arguments are atom.entrypoints.openai.api_server's.
"""

from __future__ import annotations

import os

# The configs' dsv41_lora (configs/dapo_dsv41_flash_lora_routed_1node.yaml).
LAYERS = list(range(20, 40))
TARGETS = [
    "attn.wq_a",
    "attn.wkv",
    "attn.wq_b",
    "attn.wo_a",
    "attn.wo_b",
    "ffn.shared_experts.w1",
    "ffn.shared_experts.w3",
    "ffn.shared_experts.w2",
    "ffn.experts",
]


def main() -> None:
    from atom.process_env import setup_api_server_metrics

    setup_api_server_metrics()
    from atom.entrypoints.openai import api_server
    from atom.model_engine.arg_utils import EngineArgs
    from atom.rollout.async_engine import AsyncLLMEngine
    from atom.utils import set_ulimit

    path = os.environ.get("ADAPTER", "")

    def create_engine(self, tokenizer=None):
        kwargs = self._get_engine_kwargs()
        kwargs["enable_prefix_caching"] = False  # as in the rollouts
        if not path:
            return AsyncLLMEngine(self.model, tokenizer=tokenizer, **kwargs)
        from safetensors import safe_open

        with safe_open(path, "pt") as f:
            meta = f.metadata()
            kwargs["lora_config"] = {
                "rank": int(meta["rank"]),
                "alpha": float(meta["alpha"]),
                "layers": LAYERS,
                "targets": TARGETS,
            }
            engine = AsyncLLMEngine(self.model, tokenizer=tokenizer, **kwargs)
            names = sorted(f.keys())
            engine.load_weights(((n, f.get_tensor(n)) for n in names), mode="shm")
        status = engine.get_weight_sync_status()
        if not all(s["whole"] and not s["fenced"] and not s["failure"] for s in status):
            raise RuntimeError(f"{path} was not written whole: {status}")
        print(f"adapter {path}: {len(names)} tensors written", flush=True)
        return engine

    EngineArgs.create_engine = create_engine
    set_ulimit()
    api_server.main()


if __name__ == "__main__":
    main()
