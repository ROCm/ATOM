# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Probe SGLang's weight loader on CPU with id passes, and check the map against a real load.

One process per SGLang rank (torchrun). Weights stay on CPU; one GPU is visible so the
ROCm platform code paths are the ones exercised (``SGLANG_USE_CPU_ENGINE`` stays unset).

    torchrun --nproc-per-node 2 sglang_cpu_map.py --model .../Qwen3-8B-Base --tp 2
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(
    0,
    os.environ.get(
        "ATOMRL_WS_ROOT",
        os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")),
    ),
)
from atomrl.weight_sync.derive.source_map import CheckpointIndex, capture


def log(rank, msg):
    print(f"[sglang {rank}] {msg}", flush=True)


class CpuSglang:
    def __init__(
        self, model_dir: str, tp: int, ep: int, rank: int, world: int, threads: int
    ):
        from sglang.srt.configs.load_config import LoadConfig
        from sglang.srt.configs.model_config import ModelConfig
        from sglang.srt.distributed import parallel_state as ps
        from sglang.srt.runtime_context import SpawnRanks, publish, spawn_world_rank
        from sglang.srt.server_args import ServerArgs

        torch.set_num_threads(threads)
        self.server_args = ServerArgs(
            model_path=model_dir,
            tp_size=tp,
            ep_size=ep,
            dtype="bfloat16",
            disable_cuda_graph=True,
        )
        publish(
            self.server_args,
            role="scheduler",
            ranks=SpawnRanks(
                world_rank=spawn_world_rank(self.server_args, tp_rank=rank, pp_rank=0),
                dp_rank=None,
                gpu_id=0,
            ),
        )
        if world > 1:
            method = "env://"
        else:
            os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
            os.environ.setdefault("MASTER_PORT", "29511")
            method = "env://"
            os.environ.setdefault("RANK", "0")
            os.environ.setdefault("WORLD_SIZE", "1")
        # Every rank shares the one visible GPU and the weights stay on CPU: no device
        # communicators, only gloo.
        original = ps.init_model_parallel_group

        def groups_without_device_comms(*a, **kw):
            kw.update(
                use_pynccl=False,
                use_custom_allreduce=False,
                use_mscclpp=False,
                use_torch_symm_mem_allreduce=False,
                use_message_queue_broadcaster=False,
            )
            return original(*a, **kw)

        ps.init_model_parallel_group = groups_without_device_comms
        ps.init_distributed_environment(
            world_size=world,
            rank=rank,
            local_rank=0,
            distributed_init_method=method,
            backend="gloo",
        )
        ps.initialize_model_parallel(backend="gloo")
        self.model_config = ModelConfig.from_server_args(self.server_args)
        self.load_config = LoadConfig(load_format="auto")

    def build(self):
        from sglang.srt.model_loader.loader import (
            _initialize_model,
            set_default_torch_dtype,
        )

        with set_default_torch_dtype(torch.bfloat16), torch.device("cpu"):
            return _initialize_model(self.model_config, self.load_config, None)

    def load(self, weights, keep_loader_stage: bool):
        from sglang.srt.model_loader.loader import DefaultModelLoader

        model = self.build()
        cpu = torch.device("cpu")
        DefaultModelLoader.load_weights_only(model, weights, cpu)
        loader = (
            {n: p.detach().clone() for n, p in model.named_parameters()}
            if keep_loader_stage
            else None
        )
        DefaultModelLoader.postprocess_weights(model, cpu)
        final = {n: p.detach() for n, p in model.named_parameters()}
        return loader, final


def real_checkpoint(model_dir: str):
    from safetensors import safe_open

    for f in sorted(x for x in os.listdir(model_dir) if x.endswith(".safetensors")):
        with safe_open(os.path.join(model_dir, f), "pt") as fh:
            for name in fh.keys():  # noqa: SIM118  safe_open handles are not iterable
                yield name, fh.get_tensor(name)


def check(
    index: CheckpointIndex, m, real_loader: dict, model_dir: str, rank: int
) -> dict:
    """Every mapped element of the real loader stage equals the checkpoint element its id names."""
    starts = torch.tensor([t.start for t in index.tensors])
    flat = {}
    for name, t in real_checkpoint(model_dir):
        flat[name] = t.reshape(-1)
    names = [t.name for t in index.tensors]
    ok = bad = unmapped = 0
    first_bad = None
    for pname, p in m.params.items():
        if not p.valid:
            continue
        ids = p.ids()
        got = real_loader[pname].reshape(-1)
        sel = ids >= 0
        unmapped += int((~sel).sum())
        ids_s = ids[sel]
        ti = torch.searchsorted(starts, ids_s, right=True) - 1
        want = torch.empty(ids_s.numel(), dtype=got.dtype)
        for u in torch.unique(ti).tolist():
            mask = ti == u
            want[mask] = flat[names[u]][ids_s[mask] - starts[u]].to(got.dtype)
        if torch.equal(
            got[sel].view(torch.int16) if got.dtype == torch.bfloat16 else got[sel],
            want.view(torch.int16) if want.dtype == torch.bfloat16 else want,
        ):
            ok += 1
        else:
            bad += 1
            first_bad = first_bad or pname
    return {
        "params_ok": ok,
        "params_bad": bad,
        "unmapped_elements": unmapped,
        "first_bad": first_bad,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--ep", type=int, default=1)
    ap.add_argument("--out", default="/tmp/sglang_maps")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--no-check", action="store_true")
    args = ap.parse_args()
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world != args.tp:
        raise SystemExit(f"world {world} != tp {args.tp}")

    t0 = time.time()
    sg = CpuSglang(args.model, args.tp, args.ep, rank, world, args.threads)
    log(rank, f"setup {time.time() - t0:.1f}s")
    index = CheckpointIndex.from_dir(args.model)

    def run(k):
        loader, final = sg.load(index.id_tensors(k), keep_loader_stage=True)
        return {"loader": loader, "final": final}

    t0 = time.time()
    maps, classes = capture(
        index,
        run,
        compare=("loader", "final"),
        log=(lambda s: log(rank, s)) if rank == 0 else (lambda s: None),
    )
    m = maps["loader"]
    kinds = {}
    for c in classes.values():
        kinds[c] = kinds.get(c, 0) + 1
    report = {
        "rank": rank,
        "tp": args.tp,
        "ep": args.ep,
        "capture_s": round(time.time() - t0, 1),
        "classes": kinds,
        "non_identity": sorted(n for n, c in classes.items() if c != "identity"),
        **m.stats(),
    }
    os.makedirs(args.out, exist_ok=True)
    m.meta["classes"] = classes
    m.save(os.path.join(args.out, f"sglang_tp{args.tp}_ep{args.ep}_rank{rank}.pt"))
    if not args.no_check:
        t0 = time.time()
        real_loader, _ = sg.load(real_checkpoint(args.model), keep_loader_stage=True)
        report["check"] = check(index, m, real_loader, args.model, rank)
        report["check_s"] = round(time.time() - t0, 1)
    log(rank, "REPORT " + json.dumps(report))
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
