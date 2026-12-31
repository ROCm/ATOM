# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""MAGI-2 pipeline: a prompt to an MP4 through every stage, on stub components."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from atom.diffusion.config import DiffusionConfig
from atom.diffusion.engine.pipeline_runner import PipelineRunner
from atom.diffusion.models.magi2 import pipeline as magi2
from atom.diffusion.models.magi2.denoise import denoise
from atom.diffusion.request import DiffusionJob

av = pytest.importorskip("av", reason="PyAV needed to write the MP4")

STEPS = 3
TEXT_ROWS = 5


class StubTextEncoder:
    def __init__(self):
        self.prompts = []

    def resident_on(self, device):
        return nullcontext(self)

    def encode(self, prompt):
        self.prompts.append(prompt)
        return torch.zeros(TEXT_ROWS, 8)


class StubDiT:
    """Predicts zero velocity, so the clean latent is the noise it was given."""

    arch = SimpleNamespace(video_channels=48, audio_channels=64, text_dim=8)

    def __init__(self):
        self.calls = []

    def layout(self, grid, *, audio, text):
        return SimpleNamespace(grid=grid, audio=audio, text=text)

    def rope_cache(self, layout, *, fps, device):
        return None

    def __call__(self, video, audio, text, **step):
        self.calls.append(SimpleNamespace(video=video, audio=audio, **step))
        return torch.zeros_like(video), torch.zeros_like(audio)


class StubVideoVAE:
    """Frame ``i`` of ``n`` is a flat ``i / n``, so frames can be told apart."""

    def decode(self, latent, ulysses):
        self.shape = latent.shape
        _, frames, height, width = latent.shape
        n = 4 * frames - 3
        ramp = torch.arange(n) / n
        return ramp.view(1, n, 1, 1).expand(3, n, 16 * height, 16 * width)


class StubAudioVAE:
    def decode(self, latent):
        self.shape = latent.shape
        return torch.zeros(2, 1024 * len(latent))


def make_pipeline(tmp_path, ulysses=None):
    config = DiffusionConfig(
        model_path="<test>",
        pipeline_class="atom.diffusion.models.magi2.pipeline.Magi2Pipeline",
        num_gpus=1,
        ulysses_degree=1,
        num_inference_steps=STEPS,
        output_dir=str(tmp_path),
    )
    return magi2.Magi2Pipeline(config, ulysses, model_root="/w")


@pytest.fixture
def pipe(tmp_path):
    pipe = make_pipeline(tmp_path)
    pipe.register_component("transformer", StubDiT())
    pipe.register_component("video_vae", StubVideoVAE())
    pipe.register_component("audio_vae", StubAudioVAE())
    pipe.register_component("text_encoder", StubTextEncoder())
    return pipe


def run(pipe, seconds=0.4, **kwargs):
    target = {"height": 32, "width": 48, "duration_seconds": seconds}
    job = DiffusionJob(prompt="a dog", task="t2va", target=target, **kwargs)
    PipelineRunner(pipe.config, pipe).run_job(job)
    return job


# 249 frames are generated for 250; 49 for 49, where the held one is cut off.
@pytest.mark.parametrize("seconds, frames, held", [(10, 250, True), (1.96, 49, False)])
def test_the_mp4_has_the_requested_length(pipe, monkeypatch, seconds, frames, held):
    written = {}

    def write(path, video, audio, **kwargs):
        written.update(video=video, audio=audio)
        return write_video_with_audio(path, video, audio, **kwargs)

    write_video_with_audio = magi2.write_video_with_audio
    monkeypatch.setattr(magi2, "write_video_with_audio", write)
    job = run(pipe, seconds)

    assert list(pipe.last_stage_times) == [
        "ValidationStage",
        "TextEncodingStage",
        "DenoiseStage",
        "DecodeStage",
        "PresentationStage",
    ]
    assert written["audio"].shape == (2, round(seconds * 44100))
    video = written["video"]
    assert video.shape == (3, frames, 32, 48)
    assert torch.equal(video[:, -1], video[:, -2]) is held
    assert not torch.equal(video[:, -2], video[:, -3])
    with av.open(job.output_path) as mp4:
        assert sum(1 for _ in mp4.decode(video=0)) == frames
        assert mp4.streams.audio[0].rate == 44100


def test_steps_and_seed_reach_the_sampler(pipe):
    calls = pipe.component("transformer").calls

    def noise(**kwargs):
        calls.clear()
        job = run(pipe, **kwargs)
        assert job.current_step == job.total_steps == len(calls)
        assert calls[0].video_t == calls[0].audio_t == 1
        return len(calls), calls[0].video, calls[0].audio

    steps, video, audio = noise(seed=7)
    assert steps == STEPS
    assert (len(video), len(audio)) == (3 * 2 * 3, 18)
    steps, again, _ = noise(seed=7, num_inference_steps=2)
    assert steps == 2
    assert torch.equal(video, again)
    assert not torch.equal(video, noise(seed=8)[1])
    assert torch.equal(noise()[1], noise(seed=magi2.DEFAULT_SEED)[1])


def test_the_sampler_steps_video_and_audio_on_their_own_schedules():
    class ConstantDiT(StubDiT):
        def __call__(self, video, audio, text, **step):
            super().__call__(video, audio, text, **step)
            video_v, audio_v = [(2.0, 5.0), (3.0, 7.0)][len(self.calls) - 1]
            return torch.full_like(video, video_v), torch.full_like(audio, audio_v)

    dit = ConstantDiT()
    rows = torch.zeros(4, 48), torch.zeros(3, 64), torch.zeros(1, 8)
    video, audio = denoise(dit, *rows, grid=(1, 2, 2), fps=25, steps=2)
    # Shift 7 puts the middle video step at 0.875, shift 3 the audio one at 0.75.
    assert [(c.video_t, c.audio_t) for c in dit.calls] == [(1, 1), (0.875, 0.75)]
    assert video.unique().tolist() == [-(2 * 0.125 + 3 * 0.875)]
    assert audio.unique().tolist() == [-(5 * 0.25 + 7 * 0.75)]


def test_a_refused_request_runs_nothing(pipe):
    with pytest.raises(ValueError, match="not supported"):
        run(pipe, conditions=[{"type": "image"}])
    assert pipe.component("text_encoder").prompts == []


def test_warmup_runs_every_component_at_the_largest_size(pipe):
    assert pipe.warmup("cpu") is True
    (step,) = pipe.component("transformer").calls
    assert step.layout.grid == (63, 45, 80)
    assert pipe.component("video_vae").shape == (48, 63, 45, 80)
    assert pipe.component("audio_vae").shape == (431, 64)
    assert pipe.component("text_encoder").prompts == ["warmup"]


@pytest.mark.parametrize("rank", [0, 1])
def test_each_rank_loads_the_components_it_runs(tmp_path, monkeypatch, rank):
    paths = {}

    def loader(name):
        def load(*args, **kwargs):
            paths[name] = args
            return SimpleNamespace(prime_host_cache=lambda: None)

        return load

    monkeypatch.setattr(magi2, "build_dit", loader("dit"))
    for name in ("VideoDecoder", "AudioDecoder", "Magi2TextEncoder"):
        stub = SimpleNamespace(from_pretrained=loader(name))
        monkeypatch.setattr(magi2, name, stub)
    ulysses = SimpleNamespace(rank=rank, world_size=2, is_main=rank == 0)
    make_pipeline(tmp_path, ulysses).load_components()

    want = {"dit": ("/w/base",), "VideoDecoder": ("/w/turbo_vae",)}
    if rank == 0:
        want["Magi2TextEncoder"] = ("/w/text_encoder",)
        want["AudioDecoder"] = (
            "/w/ear_vae/pretrained_weight/ear_vae_44k.pyt",
            "/w/base/audio_latent_stats.safetensors",
        )
    assert paths == want
