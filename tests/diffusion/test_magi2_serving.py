# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""MAGI-2 behind the diffusion server: selection, defaults, bad requests."""

import json
from types import SimpleNamespace

import pytest

from atom.diffusion.engine.job_scheduler import JobScheduler
from atom.diffusion.entrypoints.diffusion_server import build_parser, config_from_args
from atom.diffusion.models.magi2.pipeline import ValidationStage
from atom.diffusion.pipeline import DiffusionBatch
from atom.diffusion.request import DiffusionJob

PIPELINE = "atom.diffusion.models.magi2.pipeline.Magi2Pipeline"


def config(root, *flags):
    (root / "model_index.json").write_text(json.dumps({"_class_name": "Magi2Pipeline"}))
    return config_from_args(build_parser().parse_args(["--model", str(root), *flags]))


def test_checkpoint_selects_the_pipeline_and_its_steps(tmp_path):
    got = config(tmp_path)
    assert (got.pipeline_class, got.num_inference_steps) == (PIPELINE, 16)
    assert config(tmp_path, "--num-inference-steps", "8").num_inference_steps == 8


def test_other_models_keep_their_steps():
    dummy = "atom.diffusion.examples.dummy_pipeline.DummyPipeline"
    args = build_parser().parse_args(["--model", "/m", "--pipeline", dummy])
    assert config_from_args(args).num_inference_steps == 50


@pytest.mark.parametrize("asked, steps", [({}, None), ({"num_inference_steps": 4}, 4)])
def test_request_steps(tmp_path, asked, steps):
    fastapi = pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from atom.diffusion.entrypoints.video_api import router

    scheduler = JobScheduler(config(tmp_path))
    app = fastapi.FastAPI()
    app.state.engine = SimpleNamespace(submit=scheduler.add_job)
    app.include_router(router)
    body = {"prompt": "a dog", "task": "t2va", **asked}
    assert TestClient(app).post("/v1/videos", json=body).status_code == 202
    assert scheduler.waiting[0].num_inference_steps == steps
    body["num_inference_steps"] = 0
    assert TestClient(app).post("/v1/videos", json=body).status_code == 422


def validate(**job):
    job = DiffusionJob(**{"prompt": "a dog", "task": "t2va", **job})
    return ValidationStage()(DiffusionBatch(job=job), None)


@pytest.mark.parametrize(
    "target",
    [
        {},
        {"duration_seconds": 2},
        {"height": 1280, "width": 720},
        {"height": 480, "width": 832, "duration_seconds": 10},
    ],
)
def test_accepted_targets(target):
    validate(target=target)


@pytest.mark.parametrize(
    "job, message",
    [
        ({"task": "ref2va"}, "task"),
        ({"conditions": [{"type": "image"}]}, "not supported"),
        ({"prompt": "  "}, "non-empty"),
        ({"target": {"height": 721}}, "multiple"),
        ({"target": {"height": 0}}, "positive"),
        ({"target": {"duration_seconds": 10.5}}, "limit"),
        ({"target": {"height": 1088, "width": 1920}}, "limit"),
        # Few rows in all, but in one huge frame.
        (
            {"target": {"height": 5040, "width": 11520, "duration_seconds": 0.04}},
            "per frame",
        ),
        ({"target": {"duration_seconds": 0}}, "positive"),
        ({"target": {"duration_seconds": -1}}, "positive"),
        ({"target": {"duration_seconds": float("nan")}}, "positive"),
        ({"target": {"duration_seconds": 0.001}}, "one frame"),
        # Few video rows, hours of audio.
        ({"target": {"height": 16, "width": 16, "duration_seconds": 3600}}, "limit"),
        ({"target": {"duration_seconds": "5"}}, "number"),
        ({"target": {"duration_seconds": True}}, "number"),
        ({"target": {"hieght": 480}}, "unknown"),
        ({"target": {"height": float("inf")}}, "positive"),
        ({"target": {"fps": 60}}, "limit"),
        ({"target": {"fps": 0}}, "fps"),
        ({"target": {"fps": 23.976}}, "fps"),
    ],
)
def test_refused_requests(job, message):
    with pytest.raises(ValueError, match=message):
        validate(**job)
