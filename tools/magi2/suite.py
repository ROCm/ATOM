# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Fixed test run: numbers, speed and clips. Judge the result with judge.py.


torchrun --nproc-per-node 8 suite.py OUT_DIR [--ref REF_DIR] [--clips N] [--selftest]

Without --ref this makes a reference. With --ref the DiT is fed the
reference's saved inputs, so one step is compared with one step and nothing
accumulates. --selftest breaks the model on purpose and records what the
numbers part sees.
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist

from atom.diffusion.config import DiffusionConfig
from atom.diffusion.engine.pipeline_runner import PipelineRunner
from atom.diffusion.models.magi2 import dit as D
from atom.diffusion.models.magi2.pipeline import Magi2Pipeline
from atom.diffusion.request import DiffusionJob
from atom.diffusion.ulysses import UlyssesGroup

p = argparse.ArgumentParser()
p.add_argument("out")
p.add_argument("--ref")
p.add_argument("--clips", type=int, default=8)
p.add_argument("--selftest", action="store_true")
args = p.parse_args()
PROMPTS = json.loads(
    Path(__file__).with_name("prompts.json").read_text(encoding="utf-8")
)
FULL, KEEP, CLIP_SECONDS, FPS = PROMPTS[1], (0, 5, 10, 15), 5.0, 25  # FULL runs at 10 s

rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
dev = torch.device("cuda", rank)
dist.init_process_group("nccl")
world = dist.get_world_size()
say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
os.makedirs(args.out, exist_ok=True)
cfg = DiffusionConfig(
    model_path=os.environ["MAGI2_ROOT"],
    pipeline_class="x.y",
    num_gpus=world,
    ulysses_degree=world,
    num_inference_steps=16,
    output_dir=args.out,
)
pipe = Magi2Pipeline(cfg, UlyssesGroup())
pipe.load_components()
dist.barrier()
runner = PipelineRunner(cfg, pipe, device=dev)
runner.place_components()
dit = pipe.component("transformer")
forward = dit.forward
result = {
    "gpu": torch.cuda.get_device_name(0),
    "world": world,
    "node": os.environ.get("NODE", ""),
}


def rel(a, b):
    a, b = a.double().cpu(), b.double().cpu()
    return float((a - b).norm() / b.norm())


def clip_stats(frames, wav):
    """Cheap signs of a broken clip. frames [3, n, h, w] in 0..1, wav [ch, samples]."""
    f = frames.float().to(dev)
    luma = (f * torch.tensor([0.299, 0.587, 0.114], device=dev).view(3, 1, 1, 1)).sum(0)
    lap = (
        4 * luma[:, 1:-1, 1:-1]
        - luma[:, :-2, 1:-1]
        - luma[:, 2:, 1:-1]
        - luma[:, 1:-1, :-2]
        - luma[:, 1:-1, 2:]
    )
    move = (luma[1:-1] - luma[:-2]).abs().mean(
        (1, 2)
    ) * 255  # the last frame repeats the one before it
    w = wav.float().cpu()
    level = w.pow(2).mean(0).unfold(0, 4410, 4410).mean(-1).sqrt()
    return {
        "finite": bool(f.isfinite().all() and w.isfinite().all()),
        "brightness": float(luma.mean() * 255),
        "contrast": float(luma.std((1, 2)).mean() * 255),
        "sharpness": float(lap.std((1, 2)).mean() * 255),
        "motion": float(move.mean()),
        "frozen": float((move < 0.02).float().mean()),
        "jump": float(move.max() / move.median().clamp_min(1e-3)),
        "loudness": float(w.pow(2).mean().sqrt()),
        "peak": float(w.abs().max()),
        "silent": float((level < 1e-4).float().mean()),
    }


def generate(item, seconds, name):
    marks, last = [], [0.0]

    def progress(i, total):
        torch.cuda.synchronize()
        now = time.time()
        marks.append(now - last[0])
        last[0] = now

    job = DiffusionJob(
        prompt=item["prompt"],
        num_inference_steps=16,
        seed=item["seed"],
        job_id=name,
        target={"duration_seconds": seconds},
    )
    torch.cuda.reset_peak_memory_stats()
    dist.barrier()
    start = last[0] = time.time()
    batch = runner.run_job(job, on_progress=progress)
    torch.cuda.synchronize()
    took = time.time() - start
    out = {
        "total_s": took,
        "step_s": sorted(marks[1:])[len(marks[1:]) // 2],
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
    }
    if rank == 0:
        out.update(clip_stats(batch.require("frames"), batch.require("audio")))
        say(
            name,
            {k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()},
        )
    return out


# --- speed, and in a reference run the inputs to keep ----------------------
kept, seen = [], [0]


def keep(video, audio, text, **kw):
    out = forward(video, audio, text, **kw)
    if seen[0] in KEEP and rank == 0:
        kept.append(
            {
                "video": video.cpu(),
                "audio": audio.cpu(),
                "text": text.cpu(),
                "video_t": kw["video_t"],
                "audio_t": kw["audio_t"],
                "out_video": out[0].cpu(),
                "out_audio": out[1].cpu(),
            }
        )
    seen[0] += 1
    return out


generate(FULL, 2.0, "warmup")
if not args.ref:
    dit.forward = keep
result["speed"] = generate(FULL, 10.0, "full")
dit.forward = forward


def gpu_speed():
    """Milliseconds of one attention call per GPU, while hot. One slow GPU slows every step."""
    a = dit.arch
    rows = 227_000
    torch.cuda.empty_cache()
    q = torch.randn(
        rows, a.num_heads // world, a.head_dim, device=dev, dtype=torch.bfloat16
    )
    k = q[:, : a.num_kv_heads // world].contiguous()
    for i in range(16):
        if i == 6:
            torch.cuda.synchronize()
            start = time.perf_counter()
        D.dense_attention_with_lse(q, k, k, softmax_scale=a.head_dim**-0.5)
    torch.cuda.synchronize()
    every = [None] * world
    dist.all_gather_object(every, (time.perf_counter() - start) * 100)
    return every


result["speed"]["gpu_ms"] = gpu_speed()
say("attention ms per GPU", [round(x) for x in result["speed"]["gpu_ms"]])
steps_file = f"{args.ref or args.out}/steps.pt"
if not args.ref and rank == 0:
    torch.save(kept, steps_file)
dist.barrier()

# --- numbers: same inputs, one step ----------------------------------------
steps = torch.load(steps_file, map_location="cpu", weights_only=True)
GRID = (63, 45, 80)


def one_step(s, fps=FPS):
    lay = dit.layout(GRID, audio=len(s["audio"]), text=len(s["text"]))
    v, a = dit(
        s["video"].to(dev),
        s["audio"].to(dev),
        s["text"].to(dev),
        video_t=s["video_t"],
        audio_t=s["audio_t"],
        layout=lay,
        rope=dit.rope_cache(lay, fps=fps, device=dev),
    )
    return {"video": rel(v, s["out_video"]), "audio": rel(a, s["out_audio"])}


result["numbers"] = {str(k): one_step(s) for k, s in zip(KEEP, steps)}
say("numbers", result["numbers"])
if rank == 0:
    with pipe.component("text_encoder").resident_on(dev) as enc:
        result["text"] = rel(enc.encode(FULL["prompt"]), steps[0]["text"])
    say("text", result["text"])
dist.barrier()

# --- numbers: each layer on its own, all fed the same embedding -------------
layers_file = f"{args.ref or args.out}/layers_{rank}.pt"


def layers(fps=FPS):
    """What each layer adds to its input, on a few rows of this rank."""
    s = steps[1]
    lay = dit.layout(GRID, audio=len(s["audio"]), text=len(s["text"]))
    rope = dit.rope_cache(lay, fps=fps, device=dev)
    with torch.no_grad():
        x = dit._embed(
            (s["video"].to(dev), s["audio"].to(dev), s["text"].to(dev)),
            (s["video_t"], s["audio_t"], 0.0),
            lay,
        )
        x = x.view(lay.local, dit.arch.num_streams, dit.arch.hidden_size)
        rows = [
            torch.linspace(a, b - 1, 8).long() for a, b in lay.modality_ranges if b > a
        ]
        rows = torch.cat(rows).unique().to(dev)
        return torch.stack(
            [
                (l(x, rope=rope, layout=lay, ulysses=dit.ulysses)[rows] - x[rows])
                .float()
                .cpu()
                for l in dit.block.layers
            ]
        )


def layer_diff(**kw):
    new = layers(**kw).double()
    part = torch.stack(
        [(new - want).pow(2).sum((1, 2, 3)), want.pow(2).sum((1, 2, 3))]
    ).to(dev)
    dist.all_reduce(part)
    return (part[0] / part[1]).sqrt().tolist()


if not args.ref:
    torch.save(layers(), layers_file)
want = torch.load(layers_file, map_location="cpu", weights_only=True).double()
result["layers"] = layer_diff()
say("layers", [f"{v:.1e}" for v in result["layers"]])

if args.selftest:  # Mistakes of the kind that still give a plausible video.
    result["selftest"] = {}

    def broken(name, **kw):
        d = {**one_step(steps[1], **kw), "layers": layer_diff(**kw)}
        result["selftest"][name] = d
        say(
            "broken",
            name,
            d["video"],
            d["audio"],
            "layers",
            [f"{v:.1e}" for v in d["layers"]],
        )

    broken("frame rate 24 in the positions", fps=24)
    saved = [
        (l.attention.sinks, l.attention.sinks.data.clone()) for l in dit.block.layers
    ]
    for q, _ in saved:
        q.data.fill_(-1e4)
    broken("no sink gate")
    for q, v in saved:
        q.data.copy_(v)
    bias = dit.block.layers[20].mlp.moe_mlp.router.expert_bias
    old = bias.data.clone()
    bias.data.zero_()
    broken("no router bias in one layer")
    bias.data.copy_(old)
    D.MOE_INTERMEDIATE_BYTES *= 2
    broken("131072 rows per expert call")
    D.MOE_INTERMEDIATE_BYTES //= 2
    broken("restored")

# --- clips -----------------------------------------------------------------
result["clips"] = {
    item["name"]: generate(item, CLIP_SECONDS, item["name"])
    for item in PROMPTS[: args.clips]
}
if rank == 0:
    Path(args.out, "result.json").write_text(json.dumps(result, indent=1))
    say("wrote", f"{args.out}/result.json")
dist.barrier()
dist.destroy_process_group()
