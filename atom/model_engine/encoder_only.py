# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The encoder-only server (``--encoder-only``): no engine core.

The server builds a model's vision modules alone on one GPU and loads their
weights, skipping the language model's. Each image request is encoded on one
thread, in arrival order, into an ``atom.ec_transfer`` writer (Mooncake) that
a prefill server reads; the chat handler answers with the writer's handle as
``ec_transfer_params``.
``/start_profile`` and ``/stop_profile`` trace that thread: the trace lands in
``--torch-profiler-dir``/encoder, with ``encode[imgs= rows=]`` around each
request and ``mm_vision_tower`` around its tower.
"""

import asyncio
import gzip
import logging
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, ClassVar

import torch
from torch import nn

from atom.config import Config
from atom.model_engine.multimodal_runtime import multimodal_cache_seed
from atom.model_loader.loading_core import load_weights_into_model
from atom.model_loader.weight_iterator import safetensors_weights_iterator
from atom.models.registry import support_model_arch_dict
from atom.utils import envs, resolve_obj_by_qualname

logger = logging.getLogger("atom")


class VisionEncoder(nn.Module):
    """A model's vision modules under the model's attribute names, which are
    the checkpoint's, encoding as the model's ``get_vision_embeddings`` does."""

    # Every checkpoint tensor outside the vision modules. Skipping matches the
    # checkpoint's names, before ``weights_mapping`` renames them: MiniMax-M3's
    # mapping also takes ``model.language_model.``, which must not be read.
    skip_weight_prefixes: ClassVar[list[str]] = [
        "language_model.",
        "model.language_model.",
    ]

    def __init__(self, model_cls: type, modules: dict[str, nn.Module]) -> None:
        super().__init__()
        for name, module in modules.items():
            self.add_module(name, module)
        self.has_vision_tower = True
        self.packed_modules_mapping = model_cls.packed_modules_mapping
        self.weights_mapping = model_cls.weights_mapping
        self._get_vision_embeddings = model_cls.get_vision_embeddings

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor):
        return self._get_vision_embeddings(self, pixel_values, grid_thw)


def _copy_weight(param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
    # One GPU: every tensor is whole.
    param.data.copy_(loaded_weight)


def load_vision_weights(encoder: nn.Module, config: Config) -> None:
    load_weights_into_model(
        encoder,
        config.model,
        config.hf_config,
        load_dummy=config.load_dummy,
        default_weight_loader=_copy_weight,
        fuse_shared_expert=lambda *_: False,
        is_rank0=lambda: True,
        weights_iterator=safetensors_weights_iterator,
    )


class EncoderOnly:
    """Encodes one request's images at a time into the pool."""

    def __init__(
        self,
        config: Config,
        encoder: nn.Module,
        pool: Any,  # an atom.ec_transfer.EcWriter
        device: torch.device | str,
    ) -> None:
        self.config = config
        self._encoder = encoder
        self._pool = pool
        self._device = device
        # One thread, fed by the executor's queue.
        self._thread = ThreadPoolExecutor(1, thread_name_prefix="atom-encoder")
        self._profiler = None

    async def encode(self, data: dict[str, Any]) -> dict[str, Any]:
        """``ec_transfer_params`` for ``data`` as ``_prepare_multimodal_inputs``
        built it. Raises ``EcStoreFull`` when the pool has no room past its
        leases."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._thread, self._encode, data)

    async def start_profile(self) -> None:
        """Start a torch profiler on the encoder thread, which runs every
        encode, with the ATOM_PROFILER_* options the engine's ranks take."""
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._thread, self._start_profile)

    async def stop_profile(self) -> list[dict[str, Any]]:
        """Stop the profiler and write its trace under ``--torch-profiler-dir``
        in ``encoder/``; answers as the engine's ``stop_profile`` does."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._thread, self._stop_profile)

    def _start_profile(self) -> None:
        if self.config.torch_profiler_dir is None:
            raise RuntimeError("profiling needs --torch-profiler-dir")
        if self._profiler is not None:
            return
        activities = [torch.profiler.ProfilerActivity.CPU]
        if torch.device(self._device).type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        self._profiler = torch.profiler.profile(
            activities=activities,
            record_shapes=envs.ATOM_PROFILER_RECORD_SHAPES,
            with_stack=envs.ATOM_PROFILER_WITH_STACK,
            profile_memory=envs.ATOM_PROFILER_PROFILE_MEMORY,
        )
        self._profiler.start()
        logger.info("Encoder-only: profiler started")

    def _stop_profile(self) -> list[dict[str, Any]]:
        trace_dir = os.path.join(self.config.torch_profiler_dir or "", "encoder")
        if self._profiler is None:
            return [{"trace_dir": trace_dir, "elapsed": 0.0}]
        started = time.monotonic()
        if torch.device(self._device).type == "cuda":
            torch.cuda.synchronize(self._device)
        profiler, self._profiler = self._profiler, None
        profiler.stop()
        os.makedirs(trace_dir, exist_ok=True)
        model = os.path.basename(self.config.model.rstrip("/"))
        name = "".join(c if c.isalnum() or c in "_-." else "_" for c in model)
        ts = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        ms = int((time.time() % 1) * 1000)
        path = os.path.join(
            trace_dir, f"{name or 'encoder'}_ts_{ts}_{ms:03d}.pt.trace.json"
        )
        profiler.export_chrome_trace(path)
        # Level 3 as the engine's ranks write theirs: stop_profile waits for it.
        with (
            open(path, "rb") as src,
            gzip.open(path + ".gz", "wb", compresslevel=3) as dst,
        ):
            shutil.copyfileobj(src, dst, 64 << 20)
        os.remove(path)
        elapsed = round(time.monotonic() - started, 1)
        logger.info("Encoder-only: trace exported to %s.gz (%.1fs)", path, elapsed)
        return [{"trace_dir": trace_dir, "elapsed": elapsed}]

    @torch.inference_mode()
    def _encode(self, data: dict[str, Any]) -> dict[str, Any]:
        expected = sum(count for _, count in data["embedding_spans"])
        # encode[...] spans the tower and the write into the pool; mm_vision_tower
        # is the tower alone, named as the prefill ranks name theirs.
        label = f"encode[imgs={len(data['image_grid_thw'])} rows={expected}]"
        with torch.profiler.record_function(label):
            with torch.profiler.record_function("mm_vision_tower"):
                pixel_values = data["pixel_values"].to(
                    device=self._device, dtype=self.config.torch_dtype
                )
                rows = self._encoder(pixel_values, data["image_grid_thw"])
            if rows.shape[0] != expected:
                raise RuntimeError(
                    f"Vision output has {rows.shape[0]} rows; the image spans "
                    f"hold {expected}"
                )
            return self._pool.put(multimodal_cache_seed(data), rows)

    def close(self) -> None:
        self._thread.shutdown(wait=False, cancel_futures=True)


def create_encoder_only(config: Config) -> EncoderOnly:
    """Build and load the vision modules on GPU 0, then give the pool what
    ``gpu_memory_utilization`` of the GPU leaves."""
    from atom.ec_transfer import create_writer

    arch = config.hf_config.architectures[0]
    qualname = support_model_arch_dict.get(arch)
    model_cls = resolve_obj_by_qualname(qualname) if qualname else None
    if not hasattr(model_cls, "encoder_only_modules"):
        raise ValueError(f"--encoder-only does not serve {arch}")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(config.torch_dtype)
    try:
        with device:
            encoder = VisionEncoder(model_cls, model_cls.encoder_only_modules(config))
    finally:
        torch.set_default_dtype(default_dtype)
    load_vision_weights(encoder, config)
    encoder.eval()
    free, total = torch.cuda.mem_get_info(device)
    pool_bytes = int(total * config.gpu_memory_utilization) - (total - free)
    # Mooncake registers a region this large in slices, and registration fails
    # when a slice starts inside a 2 MiB GPU page: whole GiB keep them aligned.
    pool_bytes = pool_bytes >> 30 << 30
    if pool_bytes <= 0:
        raise ValueError(
            f"--gpu-memory-utilization {config.gpu_memory_utilization} leaves no "
            f"memory for the embedding pool: {(total - free) >> 20} MiB of "
            f"{total >> 20} MiB are in use after the vision modules"
        )
    logger.info("Encoder-only: %d MiB embedding pool", pool_bytes >> 20)
    return EncoderOnly(
        config, encoder, create_writer("mooncake", pool_bytes, device), device
    )
