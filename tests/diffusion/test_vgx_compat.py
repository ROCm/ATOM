# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""VideoGenX (InferenceX video-generation) request and output compatibility.

The VideoGenX client speaks SGLang's H3 protocol. These pin the four places
where ATOM silently diverged from it: steps counted as sigma points, flow
shifts and encoder settings dropped as unknown fields, the canvas given as
aspect ratio + short edge, and audio sized from the unsnapped duration.
"""

from pathlib import Path

import pytest
import torch

from atom.diffusion.config import DiffusionConfig
from atom.diffusion.models.minimax_h3.pipeline import PlanStage
from atom.diffusion.pipeline import DiffusionBatch
from atom.diffusion.request import DiffusionJob

# Exactly what evaluator/runner.py::_payload builds for runtime "sglang" from
# specs/h3-v2.yaml (release-v1), seed and prompt aside.
VGX_BODY = {
    "model": "MiniMaxAI/MiniMax-H3",
    "prompt": "A single continuous shot of a potter shaping a wet clay bowl.",
    "seed": 11,
    "num_inference_steps": 49,
    "flow_shift": 12.0,
    "task": "t2va",
    "conditions": [],
    "target": {"duration_seconds": 5, "aspect_ratio": "16:9", "short_edge": 768},
    "audio_flow_shift": 3.0,
    "x264_preset": "ultrafast",
    "output_compression": 63,
}


class _Engine:
    """Captures submitted jobs; the route handlers need nothing else."""

    def __init__(self) -> None:
        self.jobs: list[DiffusionJob] = []

    def submit(self, job: DiffusionJob) -> None:
        self.jobs.append(job)

    def get(self, job_id: str):
        return next((j for j in self.jobs if j.job_id == job_id), None)

    def stats(self) -> dict:
        return {}


@pytest.fixture
def api():
    fastapi = pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from atom.diffusion.entrypoints.video_api import router

    engine = _Engine()
    app = fastapi.FastAPI()
    app.state.engine = engine
    app.include_router(router)
    return TestClient(app, raise_server_exceptions=False), engine


def test_resolve_canvas_matches_the_h3_cell():
    from atom.diffusion.entrypoints.video_api import resolve_canvas

    assert resolve_canvas("16:9", 768) == (1344, 768)
    assert resolve_canvas("9:16", 768) == (768, 1344)
    assert resolve_canvas("1:1", 768) == (768, 768)
    with pytest.raises(ValueError):
        resolve_canvas("16x9", 768)
    with pytest.raises(ValueError):
        resolve_canvas("16:9", 770)


@pytest.mark.parametrize("updates,expected", [("1", 50), ("0", 49)])
def test_vgx_request_reaches_the_job(api, monkeypatch, updates, expected):
    monkeypatch.setenv("ATOM_DIFFUSION_STEPS_ARE_UPDATES", updates)
    http, engine = api
    response = http.post("/v1/videos", json=VGX_BODY)
    assert response.status_code == 202, response.text
    job = engine.jobs[-1]
    # 49 updates need 50 sigma points; without the flag ATOM would run 48.
    assert job.num_inference_steps == expected
    target = job.target
    assert (target["width"], target["height"]) == (1344, 768)
    assert target["duration_seconds"] == 5
    assert target["flow_shift"] == 12.0
    assert target["audio_flow_shift"] == 3.0
    assert target["x264_preset"] == "ultrafast"
    # SGLang's mapping: int((1 - 63 / 100) * 51) == 18.
    assert target["x264_crf"] == 18


def test_explicit_target_fields_win(api):
    http, engine = api
    body = dict(VGX_BODY)
    body["target"] = {"height": 768, "width": 1344, "flow_shift": 6.0}
    response = http.post("/v1/videos", json=body)
    assert response.status_code == 202, response.text
    target = engine.jobs[-1].target
    assert target["flow_shift"] == 6.0  # target wins over the top-level field


def test_bad_canvas_is_a_400(api):
    http, _ = api
    body = dict(VGX_BODY)
    body["target"] = {"aspect_ratio": "wide", "short_edge": 768}
    assert http.post("/v1/videos", json=body).status_code == 400


def _plan(monkeypatch, *, duration, snap):
    monkeypatch.setenv("ATOM_H3_SNAP_AUDIO_TO_FRAMES", "1" if snap else "0")
    job = DiffusionJob(
        prompt="x",
        task="t2va",
        num_inference_steps=50,
        seed=11,
        target={"height": 768, "width": 1344, "duration_seconds": duration, "fps": 24},
    )
    batch = DiffusionBatch(job=job)
    batch.meta.update({"ulysses_world": 1, "ulysses_rank": 0, "device": "cpu"})
    batch.set("prompt_embeds", torch.randn(40, 5120))
    config = DiffusionConfig(
        model_path="/nonexistent",
        pipeline_class="atom.diffusion.models.minimax_h3.pipeline.MiniMaxH3Pipeline",
    )
    PlanStage()(batch, config)
    return batch.require("geometry"), job


def test_audio_snaps_to_the_delivered_frames(monkeypatch):
    geo, job = _plan(monkeypatch, duration=5, snap=True)
    assert geo.frame_count == 124
    assert geo.latent_t == 37
    assert geo.video_rows == 37_296
    # 124 / 24 s of audio at 40 latents/s, the reference's 414 audio tokens.
    assert geo.audio_t == 207 and geo.audio_rows == 414
    assert job.total_steps == 49


def test_unsnapped_audio_is_short(monkeypatch):
    geo, _ = _plan(monkeypatch, duration=5, snap=False)
    assert geo.frame_count == 124
    assert geo.audio_t == 200  # 5.0 s against a 5.17 s clip: the old behaviour


def test_snap_leaves_an_exact_duration_alone(monkeypatch):
    on, _ = _plan(monkeypatch, duration=124 / 24, snap=True)
    off, _ = _plan(monkeypatch, duration=124 / 24, snap=False)
    assert on.audio_t == off.audio_t == 207


def test_mux_writes_the_requested_x264_settings(tmp_path):
    pytest.importorskip("av")
    from atom.diffusion.mux import write_video_with_audio

    frames = torch.rand(3, 9, 64, 64)
    audio = torch.zeros(2, 32000 // 4)
    path = write_video_with_audio(
        str(tmp_path / "vgx.mp4"), frames, audio, x264_preset="ultrafast", x264_crf=18
    )
    data = Path(path).read_bytes()
    start = data.find(b"x264 - core ")
    assert start >= 0, "x264 wrote no SEI header"
    sei = data[start : start + 4096]
    # The options VideoGenX checks for ultrafast, and the CRF it requests.
    for option in (b"crf=18.0", b"cabac=0", b"me=dia", b"subme=0", b"bframes=0"):
        assert option in sei, option


def test_mux_defaults_are_libx264s(tmp_path):
    pytest.importorskip("av")
    from atom.diffusion.mux import write_video_with_audio

    path = write_video_with_audio(str(tmp_path / "def.mp4"), torch.rand(3, 9, 64, 64))
    data = Path(path).read_bytes()
    sei = data[data.find(b"x264 - core ") :][:4096]
    assert b"crf=23.0" in sei and b"subme=7" in sei


def _h3_pipelines_module():
    """The tiny-DiT pipeline builder from test_h3_pipelines, loaded by path."""
    import importlib.util
    import pathlib

    path = pathlib.Path(__file__).with_name("test_h3_pipelines.py")
    spec = importlib.util.spec_from_file_location("_h3_pipelines_for_vgx", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sync_free_loop_is_bit_exact(tmp_path, monkeypatch):
    pytest.importorskip("av")
    h3p = _h3_pipelines_module()
    outs = []
    for flag in ("0", "1"):
        monkeypatch.setenv("ATOM_H3_SYNC_FREE_LOOP", flag)
        pipe, batch, job, _ = h3p.build_t2va_pipeline(tmp_path / f"sf{flag}", steps=4)
        with torch.no_grad():
            pipe.forward(batch)
        outs.append(
            (
                batch.require("denoised_video").clone(),
                batch.require("denoised_audio").clone(),
            )
        )
        assert job.current_step == 3
    assert torch.equal(outs[0][0], outs[1][0])
    assert torch.equal(outs[0][1], outs[1][1])


def test_sync_free_loop_still_catches_non_finite(tmp_path, monkeypatch):
    pytest.importorskip("av")
    h3p = _h3_pipelines_module()
    monkeypatch.setenv("ATOM_H3_SYNC_FREE_LOOP", "1")
    pipe, batch, _job, _ = h3p.build_t2va_pipeline(tmp_path / "nan", steps=3)
    dit = pipe.component("transformer")
    real_forward = dit.forward

    def nan_forward(**kwargs):
        video, audio = real_forward(**kwargs)
        return video * float("nan"), audio

    monkeypatch.setattr(dit, "forward", nan_forward)
    with torch.no_grad(), pytest.raises(ValueError, match="non-finite"):
        pipe.forward(batch)
    from atom.diffusion.models.minimax_h3.denoise import _DEFERRED

    assert _DEFERRED.active is False  # reset even on failure


@pytest.mark.parametrize("ratio", ["inf:9", "16:nan", "0:9", "-1:9"])
def test_non_finite_or_nonpositive_canvas_is_rejected(ratio):
    from atom.diffusion.entrypoints.video_api import resolve_canvas

    with pytest.raises(ValueError):
        resolve_canvas(ratio, 768)


def test_explicit_encoder_target_fields_win(api):
    http, engine = api
    body = dict(VGX_BODY)
    body["target"] = {
        "width": 1344,
        "height": 768,
        "x264_preset": "medium",
        "x264_crf": 23,
    }
    response = http.post("/v1/videos", json=body)
    assert response.status_code == 202, response.text
    assert engine.jobs[-1].target["x264_preset"] == "medium"
    assert engine.jobs[-1].target["x264_crf"] == 23


@pytest.mark.parametrize(
    "field,value",
    [("output_compression", -1), ("output_compression", 101), ("crf", -1), ("crf", 52)],
)
def test_out_of_range_compression_is_rejected(api, field, value):
    http, engine = api
    body = dict(VGX_BODY)
    body[field] = value
    assert http.post("/v1/videos", json=body).status_code == 422
    assert not engine.jobs
