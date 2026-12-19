# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""OpenAI-shaped ``/v1/videos`` routes over a :class:`DiffusionEngine`.

Asynchronous by contract, because the work is: submitting returns a job id in
milliseconds while the generation runs for minutes. Three routes carry it --
create, poll, fetch content -- plus an abort.

The route handlers stay synchronous-in-spirit (the engine's methods are quick,
lock-guarded dict operations) and never touch the GPU; everything expensive
happens in the worker processes behind ZMQ.
"""

import logging
import math
import os
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from atom.diffusion.engine.diffusion_engine import AdmissionError, DiffusionEngine
from atom.diffusion.request import DiffusionJob, JobStatus

logger = logging.getLogger(__name__)

router = APIRouter()


class VideoCreateRequest(BaseModel):
    """A generation request.

    ``task`` is required and has no default. Its absence from sglang's offline
    CLI is exactly what makes that CLI unable to drive MiniMax-H3, so it is a
    first-class field here rather than something inferred from the conditions.
    """

    prompt: str
    task: str
    model: str | None = None
    conditions: list[dict[str, Any]] = Field(default_factory=list)
    target: dict[str, Any] = Field(default_factory=dict)
    num_inference_steps: int = 50
    seed: int | None = None
    seconds: float | None = None
    # SGLang-shaped fields the VideoGenX client sends (InferenceX
    # video-generation/evaluator/runner.py). Unknown fields are otherwise
    # dropped silently by pydantic, which is how a request could ask for a
    # flow shift or an encoder setting and never get it.
    flow_shift: float | None = None
    audio_flow_shift: float | None = None
    x264_preset: str | None = None
    # SGLang has no CRF field: crf = int((1 - output_compression / 100) * 51).
    output_compression: int | None = Field(default=None, ge=0, le=100)
    crf: int | None = Field(default=None, ge=0, le=51)


def _env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def steps_are_updates() -> bool:
    """Whether ``num_inference_steps`` counts denoising *updates*.

    ATOM's pipeline counts sigma points (50 points -> 49 updates), the Diffusers
    convention. SGLang and vLLM-Omni count updates, and VideoGenX sends 49 to
    mean 49 updates (its spec asserts denoising_updates == num_inference_steps).
    With this on, the API adds the terminal sigma point.
    """
    return _env_flag("ATOM_DIFFUSION_STEPS_ARE_UPDATES")


def resolve_canvas(
    aspect_ratio: str, short_edge: int, *, stride: int = 32
) -> tuple[int, int]:
    """``"16:9"`` + short edge -> ``(width, height)``, long edge floored to ``stride``.

    The stride is the VAE's spatial compression (16) times the DiT patch (2), so
    every canvas this returns patchifies. 16:9 at 768 -> 1344x768, the H3 cell.
    """
    try:
        a, b = (float(part) for part in str(aspect_ratio).split(":"))
    except ValueError as exc:
        raise ValueError(
            f"aspect_ratio must look like 'W:H', got {aspect_ratio!r}"
        ) from exc
    if (
        not math.isfinite(a)
        or not math.isfinite(b)
        or a <= 0
        or b <= 0
        or short_edge <= 0
        or short_edge % stride
    ):
        raise ValueError(
            f"bad canvas request: aspect_ratio={aspect_ratio!r} short_edge={short_edge}"
        )
    long_edge = int(short_edge * max(a, b) / min(a, b) // stride) * stride
    return (long_edge, short_edge) if a >= b else (short_edge, long_edge)


def request_target(body: "VideoCreateRequest") -> dict[str, Any]:
    """The pipeline's ``target`` dict, with the SGLang-shaped fields folded in."""
    target = dict(body.target)
    if body.seconds is not None:
        target.setdefault("duration_seconds", float(body.seconds))
    for name in ("flow_shift", "audio_flow_shift"):
        value = getattr(body, name)
        if value is not None:
            target.setdefault(name, float(value))
    if (
        "width" not in target
        and "height" not in target
        and target.get("aspect_ratio")
        and target.get("short_edge")
    ):
        width, height = resolve_canvas(
            target["aspect_ratio"], int(target["short_edge"])
        )
        target["width"], target["height"] = width, height
    if body.x264_preset:
        target.setdefault("x264_preset", str(body.x264_preset))
    crf = body.crf
    if crf is None and body.output_compression is not None:
        crf = int((1 - float(body.output_compression) / 100) * 51)
    if crf is not None:
        target.setdefault("x264_crf", int(crf))
    return target


class VideoResponse(BaseModel):
    id: str
    object: str = "video"
    status: str
    progress: float
    task: str
    error: str | None = None
    output_path: str | None = None
    inference_time_s: float | None = None
    peak_memory_mb: float | None = None


def job_to_response(job: DiffusionJob) -> VideoResponse:
    payload = job.to_dict()
    return VideoResponse(
        id=payload["id"],
        status=payload["status"],
        progress=payload["progress"],
        task=payload["task"],
        error=payload["error"],
        output_path=payload["output_path"],
        inference_time_s=payload["inference_time_s"],
        peak_memory_mb=payload["peak_memory_mb"],
    )


def get_engine(request: Request) -> DiffusionEngine:
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(status_code=503, detail="engine is not ready")
    return engine


@router.post("/v1/videos", response_model=VideoResponse, status_code=202)
def create_video(body: VideoCreateRequest, request: Request) -> VideoResponse:
    engine = get_engine(request)
    try:
        target = request_target(body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    steps = body.num_inference_steps + (1 if steps_are_updates() else 0)
    job = DiffusionJob(
        prompt=body.prompt,
        task=body.task,
        conditions=body.conditions,
        target=target,
        num_inference_steps=steps,
        seed=body.seed,
    )
    logger.info(
        "accepted %s: task=%s seed=%s sigma_points=%d target=%s",
        job.job_id,
        job.task,
        job.seed,
        steps,
        {k: target[k] for k in sorted(target)},
    )
    try:
        engine.submit(job)
    except AdmissionError as exc:
        # 429, not 503: the replica is healthy, the caller is early. Queueing
        # instead would turn a visible rejection into an invisible multi-minute
        # wait.
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return job_to_response(job)


@router.get("/v1/videos/{job_id}", response_model=VideoResponse)
def get_video(job_id: str, request: Request) -> VideoResponse:
    job = get_engine(request).get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"unknown job {job_id}")
    return job_to_response(job)


@router.delete("/v1/videos/{job_id}", response_model=VideoResponse)
def abort_video(job_id: str, request: Request) -> VideoResponse:
    engine = get_engine(request)
    job = engine.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"unknown job {job_id}")
    engine.abort(job_id)
    return job_to_response(job)


@router.get("/v1/videos/{job_id}/content")
def get_video_content(job_id: str, request: Request):
    job = get_engine(request).get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"unknown job {job_id}")
    if job.status is not JobStatus.COMPLETED:
        # 409, not 404: the job exists and the caller polled too early, which
        # is a different fix from a bad id.
        raise HTTPException(
            status_code=409,
            detail=f"job {job_id} is {job.status.name.lower()}, not completed",
        )
    if not job.output_path or not os.path.exists(job.output_path):
        raise HTTPException(
            status_code=500, detail=f"job {job_id} completed but its file is missing"
        )
    return FileResponse(
        job.output_path, media_type="video/mp4", filename=f"{job_id}.mp4"
    )


@router.get("/health")
def health(request: Request) -> JSONResponse:
    """Liveness plus queue depth.

    Reports the engine's own view rather than a bare 200: on the LLM side a
    healthy-looking ``/health`` with no model loaded has cost real debugging
    time, so this fails loudly when the engine is absent.
    """
    engine = get_engine(request)
    return JSONResponse({"status": "ok", **engine.stats()})
