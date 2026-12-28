# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Launches around Kimi-K3's latent MoE GEMMs folded into those GEMMs' launches
(``ATOM_KIMI_K3_FUSED_LAUNCHES=1``; the kernel side is ``fused.h``).

* ``route_and_project_down``: the router and the latent down-projection, whose
  weights lie in one buffer, and the router's top-16;
* ``norm_and_project_up``: the routed RMSNorm and the latent up-projection.

Each serves the shapes of ``fused.csv`` and returns None for others, so a caller
keeps its separate launches as the other branch.
"""

import csv
import ctypes
import functools
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from . import (
    _SRC,
    Config,
    _buffers,
    _compile,
    _launch,
    _load,
    _plain_bf16,
)

logger = logging.getLogger("atom")

_TABLE = Path(__file__).with_name("fused.csv")
MAX_ROWS = 128
NORM, TOPK = 2, 4  # what a kernel has beside its GEMM
NUM_EXPERTS, TOP_K = 896, 16
Key = tuple[int, int, int, int]  # rows bucket, N, K, parts


@functools.cache
def table() -> dict[Key, tuple[Config, dict[str, int]]]:
    """The configuration of each (rows bucket, N, K, parts), and what the router adds
    to it: its workgroups (RGROUPS) and the blocks the other loaders keep on the way
    (DL)."""
    with _TABLE.open(newline="") as f:
        return {
            tuple(int(r[name]) for name in ("rows", "N", "K", "parts")): (
                Config(*(int(r[name]) for name in Config._fields)),
                {name: int(r[name]) for name in ("RGROUPS", "DL")},
            )
            for r in csv.DictReader(f)
        }


def _key(m: int, n: int, k: int, parts: int) -> Key:
    return (-(-m // 16) * 16, n, k, parts)


def served(m: int, n: int, k: int, parts: int) -> bool:
    return 0 < m <= MAX_ROWS and _key(m, n, k, parts) in table()


FRONT = "router, latent down-projection and top-16"
BACK = "routed norm and latent up-projection"


@functools.cache
def refuse(what: str, why: str) -> None:
    """One line for each reason some launches stay separate. Every rank of a deployment
    pads a step to the longest one, so a refusal on one of them slows down all."""
    logger.info("%s: separate launches, %s", what, why)


def serves(what: str, m: int, n: int, k: int, parts: int) -> bool:
    """``served``, saying once for each bucket of decode rows, and once for all longer
    passes, that it is not."""
    if served(m, n, k, parts):
        return True
    rows = f"{_key(m, n, k, parts)[0]} rows" if m <= 256 else "more than 256 rows"
    refuse(what, f"{rows}: no kernel for {n} x {k} (fused.csv ends at {MAX_ROWS})")
    return False


class Ext(ctypes.Structure):
    """``struct Ext`` of ``fused.h``, field by field."""

    _fields_ = [
        ("bias", ctypes.c_void_p),
        ("ids", ctypes.c_void_p),
        ("wts", ctypes.c_void_p),
        ("valid", ctypes.c_void_p),
        ("logits", ctypes.c_void_p),
        ("mail", ctypes.c_void_p),
        ("nw", ctypes.c_void_p),
        ("flags", ctypes.c_void_p),
        ("neps", ctypes.c_float),
        ("scale", ctypes.c_float),
        ("wv", ctypes.c_void_p),
        ("o", ctypes.c_void_p),
        ("ldo", ctypes.c_uint32),
    ]


def _defines(key: Key, config: Config, router) -> dict[str, int]:
    rows, n, k, parts = key
    defines = {"MR": rows, "NN": n, "KK": k, **config._asdict(), **dict(router)}
    return defines | {"NORM": int(parts == NORM), "TOPK": int(parts == TOPK)}


def _build(key: Key, config: Config, router) -> Path:
    name = f"fused{key[3]}_{key[0]}x{key[1]}x{key[2]}"
    return _compile(_SRC, name, _defines(key, config, router))


def build() -> int:
    """Compile every kernel of the table, in parallel; returns how many."""
    with ThreadPoolExecutor(16) as pool:
        return len(list(pool.map(lambda i: _build(i[0], *i[1]), table().items())))


@functools.cache
def _function(key: Key, config: Config, router, device: int) -> ctypes.c_void_p:
    return _load(_build(key, config, router), b"stream_gemm", device)


def _run(a, b, out, parts: int, **values) -> None:
    (m, k), n, device = a.shape, b.size(0), a.device
    key = _key(m, n, k, parts)
    config, router = table()[key]
    stream = torch.cuda.current_stream(device)
    ws, sem, flags, mail = _buffers()(stream, device, config.S)
    ext = Ext(flags=flags.data_ptr(), mail=mail.data_ptr(), **values)
    arguments = [ctypes.c_void_p(t.data_ptr()) for t in (out, a, b)]
    arguments += [ctypes.c_uint32(m), ctypes.c_void_p(0)]
    arguments += [ctypes.c_void_p(t.data_ptr()) for t in (ws, sem)]
    arguments += [ctypes.c_uint32((a.stride(0) if m > 1 else k) * 2)]
    arguments += [(ctypes.c_float * 4)(), ext]
    function = _function(key, config, tuple(router.items()), device.index or 0)
    _launch(function, device, config.WGS, config.threads, arguments)


def route_and_project_down(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    down_weight: torch.Tensor,
    correction_bias: torch.Tensor,
    routed_scaling_factor: float,
    num_valid_rows: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """``(router_logits, latent, topk_weights, topk_ids)`` in one launch: the two
    GEMMs, and AITER's ``biased_grouped_topk`` of the logits for one group,
    renormalized. The weights must lie in one buffer, the router's rows first."""
    m, k = hidden_states.shape
    n = NUM_EXPERTS + down_weight.size(0)
    behind_router = router_weight.data_ptr() + router_weight.numel() * 2
    if not serves(FRONT, m, n, k, TOPK):
        return None
    if router_weight.shape != (NUM_EXPERTS, k) or (
        down_weight.data_ptr() != behind_router
    ):
        refuse(FRONT, "the two weights do not lie one behind the other")
        return None
    if not (
        _plain_bf16(hidden_states, router_weight)
        and _plain_bf16(hidden_states, down_weight)
        and correction_bias.dtype == torch.float32
        and correction_bias.shape == (NUM_EXPERTS,)
        and correction_bias.is_contiguous()
    ):
        refuse(FRONT, "a tensor is not contiguous, aligned BF16 or the bias not FP32")
        return None
    router_logits = hidden_states.new_empty(m, NUM_EXPERTS)
    latent = hidden_states.new_empty(m, down_weight.size(0))
    topk_weights = hidden_states.new_empty(m, TOP_K, dtype=torch.float32)
    topk_ids = hidden_states.new_empty(m, TOP_K, dtype=torch.int32)
    _run(
        hidden_states,
        router_weight.as_strided((n, k), (k, 1)),
        latent,
        TOPK,
        bias=correction_bias.data_ptr(),
        ids=topk_ids.data_ptr(),
        wts=topk_weights.data_ptr(),
        valid=0 if num_valid_rows is None else num_valid_rows.data_ptr(),
        logits=router_logits.data_ptr(),
        scale=routed_scaling_factor,
    )
    return router_logits, latent, topk_weights, topk_ids


def norm_and_project_up(
    routed_output: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    up_weight: torch.Tensor,
) -> torch.Tensor | None:
    """``rmsnorm(routed_output, norm_weight, eps) @ up_weight^T`` in one launch."""
    if not serves(BACK, routed_output.size(0), *up_weight.shape, NORM):
        return None
    if not (
        _plain_bf16(routed_output, up_weight)
        and norm_weight.dtype == torch.bfloat16
        and norm_weight.shape == (up_weight.size(1),)
        and norm_weight.is_contiguous()
        and norm_weight.data_ptr() % 16 == 0
    ):
        refuse(BACK, "a tensor is not contiguous, aligned BF16")
        return None
    out = routed_output.new_empty(routed_output.size(0), up_weight.size(0))
    _run(routed_output, up_weight, out, NORM, nw=norm_weight.data_ptr(), neps=eps)
    return out
