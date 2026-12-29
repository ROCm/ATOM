# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""BF16 stream GEMM for decode rows on gfx950 (``ATOM_STREAM_GEMM=1``).

``install`` puts ``kernel.hip`` in front of AITER's ``_gemm_a16w16``, which every
``tgemm.mm`` reaches: a plain BF16 GEMM of at most 128 rows whose (rows rounded up
to 16, N, K) is in ``table.csv`` is launched here, everything else goes to AITER
as before. The kernels are built with hipcc once per container (about half a
second each, in parallel) before warm-up, so nothing compiles inside a capture.

Two ops fold a neighbouring launch into the GEMM and fall back to the separate
launches for a shape without a kernel: ``mm_strided`` reads its rows from a column
slice of a wider tensor (no copy first), ``gate_up_situ`` applies SiTUv2 to the
[gate | up] result while it is still in registers. ``fused.py`` folds Kimi-K3's
router top-16 and routed norm in the same way (``ATOM_KIMI_K3_FUSED_LAUNCHES=1``).
``nf12_weights.py`` holds dense weights in 12 bits a value for their GEMMs to read
(``ATOM_STREAM_GEMM_NF12``).
"""

import csv
import ctypes
import functools
import hashlib
import logging
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import torch
from aiter.jit.utils.torch_guard import torch_compile_guard

logger = logging.getLogger("atom")

_SRC = Path(__file__).with_name("kernel.hip")
_TABLE = Path(__file__).with_name("table.csv")
# of table.csv, and of attn_res.hip, whose cost is by the row, but with
# ATOM_KIMI_K3_ATTN_RES_HIP_PREFILL
MAX_ROWS = 128
GATE_ROWS = 112  # the same for a GATE kernel, which has no AITER GEMM beside it
WORKSPACE_BYTES = 24 << 20  # partial tiles: the largest of table.csv and fused.csv

# The weights ``nf12_weights.py`` holds in 12 bits, by the id of their BF16 storage.
twelve_bits: dict = {}


class Config(NamedTuple):
    """Compile-time shape of a kernel; see the head of ``kernel.hip``."""

    S: int
    WGS: int
    KBLK: int
    CW: int
    LW: int
    DB: int
    DA: int

    @property
    def threads(self) -> int:
        return 64 * (self.CW + self.LW)

    def workspace_bytes(self, n: int, use: int) -> int:
        """Partial tiles of the split-K workgroups; 0 without a split."""
        if self.S == 1:
            return 0
        bands = self.WGS // self.S
        halves = 2 if use == SITU else 1
        sums = 2 if use in (SITU, GATE) else 1
        columns = -(-(n // halves // 4) // bands) * 4
        return self.WGS * self.CW * -(-columns // 16) * sums * 1024


# What a row of the table is for: see the ops below; GATE: `dsa_fold.gated_v_up`.
PLAIN, SITU, STRIDED, GATE = 0, 1, 2, 3
Key = tuple[int, int, int, int]  # rows bucket, N, K, use


@functools.cache
def table() -> dict[Key, Config]:
    """The tuned configuration of each (rows bucket, N, K, use); with
    ``ATOM_K31_TAIL`` those of the DSpark draft's projections too."""
    from atom.utils import envs

    tail = Path(__file__).parents[1] / "k31_tail" / "gemm.csv"
    configs = []
    for path in [_TABLE] + [tail] * envs.ATOM_K31_TAIL:
        with path.open(newline="") as f:
            configs += [
                ((int(r["rows"]), int(r["N"]), int(r["K"])), r)
                for r in csv.DictReader(f)
            ]
    return {
        (*shape, int(r["use"])): Config(*(int(r[name]) for name in Config._fields))
        for shape, r in configs
    }


def _key(m: int, n: int, k: int, use: int = PLAIN) -> Key:
    return (-(-m // 16) * 16, n, k, use)


@functools.cache
def _shapes() -> frozenset:
    return frozenset(key[1:] for key in table())


@functools.cache
def _say_unserved(rows: int, n: int, k: int, use: int) -> None:
    """Once for each bucket of decode rows: one rank without a kernel slows down all."""
    logger.info(
        "ATOM_STREAM_GEMM: no kernel for %d x %d (use %d) at %d rows, AITER's runs",
        *(n, k, use, rows),
    )


def lookup(m: int, n: int, k: int, use: int = PLAIN) -> Config | None:
    key, limit = _key(m, n, k, use), GATE_ROWS if use == GATE else MAX_ROWS
    config = table().get(key) if 0 < m <= limit else None
    if config is None and m <= 256 and key[1:] in _shapes():
        _say_unserved(*key)
    return config


def plain_rows(
    A, B, bias=None, otype=None, scale_a=None, scale_b=None, scale_c=None, out=None
) -> int | None:
    """The rows of a ``_gemm_a16w16`` call that is one BF16 GEMM of whole tensors on the
    GPU, which is all the kernels here compute; None for any other."""
    if bias is not None or any(s is not None for s in (scale_a, scale_b, scale_c)):
        return None
    if A.dtype != torch.bfloat16 or B.dtype != torch.bfloat16 or B.dim() != 2:
        return None
    if otype not in (None, torch.bfloat16) or getattr(B, "is_shuffled", False):
        return None
    k = A.size(-1)
    if A.dim() < 2 or k == 0 or k != B.size(1):
        return None
    if not (A.is_cuda and B.is_cuda and A.is_contiguous() and B.is_contiguous()):
        return None
    m, n = A.numel() // k, B.size(0)
    if out is not None and (
        out.dtype != torch.bfloat16 or not out.is_contiguous() or out.numel() != m * n
    ):
        return None
    return m


def served_config(A, B, *args, **kwargs) -> Config | None:
    """The configuration serving this ``_gemm_a16w16`` call, or None for AITER."""
    m = plain_rows(A, B, *args, **kwargs)
    config = None if m is None else lookup(m, *B.shape)
    # The LDS DMA moves 16 aligned bytes a lane.
    if config is None or A.data_ptr() % 16 or B.data_ptr() % 16:
        return None
    return config


def _cache_dir() -> Path:
    return Path(os.path.expanduser("~/.cache/atom/stream_gemm"))


def _compile(source: Path, name: str, defines: dict[str, int], flags=()) -> Path:
    hipcc = shutil.which("hipcc") or os.path.join(
        os.environ.get("ROCM_PATH", "/opt/rocm"), "bin", "hipcc"
    )
    flags = ["--genco", "--offload-arch=gfx950", "-O3", "-std=c++17", "-w", *flags]
    flags += [f"-D{key}={value}" for key, value in defines.items()]
    headers = b"".join(h.read_bytes() for h in sorted(source.parent.glob("*.h")))
    text = source.read_bytes() + headers + repr(flags).encode()
    digest = hashlib.sha256(text).hexdigest()
    path = _cache_dir() / f"{name}_{digest[:20]}.co"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        # Ranks of one node build at the same time: each writes its own file.
        partial = path.with_suffix(f".{os.getpid()}.tmp")
        done = subprocess.run(
            [hipcc, *flags, str(source), "-o", str(partial)],
            capture_output=True,
            text=True,
            check=False,
        )
        if done.returncode:
            raise RuntimeError(f"{source.name} {name} does not build:\n{done.stderr}")
        os.replace(partial, path)
    return path


def _build(key: Key, config: Config) -> Path:
    rows, n, k, use = key
    defines = {"MR": rows, "NN": n, "KK": k, **config._asdict()}
    defines |= {"SITU": int(use == SITU), "GATE": int(use == GATE)}
    return _compile(_SRC, f"{rows}x{n}x{k}", defines)


@functools.cache
def _hip():
    from aiter.jit.utils.hip_runtime import load_hip_runtime

    return load_hip_runtime()


def _load(path: Path, symbol: bytes, device: int) -> ctypes.c_void_p:
    module, function = ctypes.c_void_p(), ctypes.c_void_p()
    with torch.cuda.device(device):
        error = _hip().hipModuleLoadData(ctypes.byref(module), path.read_bytes())
        error = error or _hip().hipModuleGetFunction(
            ctypes.byref(function), module, symbol
        )
    if error:
        raise RuntimeError(f"{path.name}: loading {symbol.decode()} gave hip {error}")
    return function


def _launch(function, device: torch.device, groups, threads: int, values) -> None:
    """Launch on the current stream of ``device``; a capture records it.
    ``groups``: workgroups, a number or [x, y]."""
    x, y = groups if isinstance(groups, tuple) else (groups, 1)
    args = (ctypes.c_void_p * len(values))(*map(ctypes.addressof, values))
    one = ctypes.c_uint(1)
    stream = torch.cuda.current_stream(device).cuda_stream
    with torch.cuda.device(device):
        error = _hip().hipModuleLaunchKernel(
            function,
            ctypes.c_uint(x),
            ctypes.c_uint(y),
            one,
            ctypes.c_uint(threads),
            one,
            one,
            ctypes.c_uint(0),
            ctypes.c_void_p(stream),
            args,
            None,
        )
    if error:
        raise RuntimeError(f"launch of {groups} x {threads} failed, hip {error}")


@functools.cache
def _function(key: Key, device: int) -> ctypes.c_void_p:
    return _load(_build(key, table()[key]), b"stream_gemm", device)


@functools.cache
def _buffers():
    from aiter.utility.graph_alloc import capture_scoped_cache, persistent_alloc

    @capture_scoped_cache
    def buffers(stream, device, split, workspace=WORKSPACE_BYTES):
        """Workspace and band counters of one split on one stream; for ``fused.h``
        the bands' flags and the logits' mailbox (all ones between launches). The
        counters and flags advance by a fixed count a launch and are never reset,
        so kernels with different splits must not share them; launches of a stream
        are serial."""
        with persistent_alloc(device):
            return (
                torch.empty(workspace, dtype=torch.uint8, device=device),
                torch.zeros(256 * 32, dtype=torch.int32, device=device),
                torch.zeros(128 * 64, dtype=torch.int32, device=device),
                torch.full((128, 448), -1, dtype=torch.int32, device=device),
            )

    return buffers


def launch(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    config: Config,
    use: int = PLAIN,
    act: tuple[float, ...] = (0.0,) * 4,
    v_up: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """``out[M, N] = a[M, K] @ b[N, K]^T`` on the current stream; ``a`` may have any
    row stride. ``act``: the constants of a ``SITU`` kernel; ``v_up``: the V-up
    weights and the attention's output of a ``GATE`` one."""
    (m, k), n, device = a.shape, b.size(0), a.device
    stream = torch.cuda.current_stream(device)
    ws = sem = flags = 0
    if config.S > 1:
        size = max(WORKSPACE_BYTES, config.workspace_bytes(n, use))
        ws, sem, flags, _ = (
            t.data_ptr() for t in _buffers()(stream, device, config.S, size)
        )
    function = _function(_key(m, n, k, use), device.index or 0)
    values = [ctypes.c_void_p(p) for p in (out.data_ptr(), a.data_ptr(), b.data_ptr())]
    values += [ctypes.c_uint32(m), ctypes.c_void_p(0)]
    values += [ctypes.c_void_p(ws), ctypes.c_void_p(sem)]
    values += [ctypes.c_uint32((a.stride(0) if m > 1 else k) * 2)]
    values += [(ctypes.c_float * 4)(*act)]
    if use == GATE:
        from .fused import Ext

        weight, latent = v_up
        values += [
            Ext(
                flags=flags,
                wv=weight.data_ptr(),
                o=latent.data_ptr(),
                ldo=latent.stride(0) * 2,
            )
        ]
    _launch(function, device, config.WGS, config.threads, values)


@functools.cache
def _gfx950_256() -> bool:
    from aiter.jit.utils.chip_info import get_gfx_runtime

    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return get_gfx_runtime() == "gfx950" and props.multi_processor_count == 256


def build(keys: list[Key]) -> None:
    """Compile the kernels of these rows of the table, in parallel."""
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(lambda key: _build(key, table()[key]), keys))


def install(device: torch.device) -> bool:
    """Serve the table's shapes from here on; False when this GPU cannot."""
    from aiter import tuned_gemm

    native = tuned_gemm._gemm_a16w16
    if getattr(native, "serves_stream_gemm", False):
        return True
    if not _gfx950_256():
        logger.warning("ATOM_STREAM_GEMM needs a gfx950 with 256 CUs: left off")
        return False
    build([key for key in table() if key[3] != GATE])

    @functools.wraps(native)
    def _gemm_a16w16(A, B, *args, **kwargs):
        if twelve_bits:
            from . import nf12_weights

            if (served := nf12_weights.mm(A, B, *args, **kwargs)) is not None:
                return served
            B = nf12_weights.bf16(B)
        config = served_config(A, B, *args, **kwargs)
        if config is None:
            return native(A, B, *args, **kwargs)
        out = kwargs.get("out", args[5] if len(args) > 5 else None)
        a, n = A.view(-1, A.size(-1)), B.size(0)
        result = (
            torch.empty(a.size(0), n, dtype=A.dtype, device=A.device)
            if out is None
            else out.view(-1, n)
        )
        launch(a, B, result, config)
        return result.view(*A.shape[:-1], n)

    _gemm_a16w16.serves_stream_gemm = True
    tuned_gemm._gemm_a16w16 = _gemm_a16w16
    logger.info(
        "ATOM_STREAM_GEMM: %d kernels for %d weight shapes",
        sum(key[3] != GATE for key in table()),
        len({key[1:3] for key in table()}),
    )
    from atom.utils import envs

    if envs.ATOM_KIMI_K3_FUSED_LAUNCHES:
        from . import fused

        logger.info("ATOM_KIMI_K3_FUSED_LAUNCHES: %d kernels", fused.build())
    return True


def _plain_bf16(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and x.dtype == weight.dtype == torch.bfloat16
        and x.dim() == weight.dim() == 2
        and x.stride(1) == 1
        and weight.is_contiguous()
        and not getattr(weight, "is_shuffled", False)
        and (x.stride(0) * 2) % 16 == x.data_ptr() % 16 == weight.data_ptr() % 16 == 0
        and weight.data_ptr() != 0  # null: only its 12 bits are held
    )


def _installed() -> bool:
    from aiter import tuned_gemm

    return getattr(tuned_gemm._gemm_a16w16, "serves_stream_gemm", False)


def _mm_strided_fake(x, weight):
    return torch.empty(x.size(0), weight.size(0), dtype=x.dtype, device=x.device)


@torch_compile_guard(gen_fake=_mm_strided_fake, mutates_args=[])
def mm_strided(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """BF16 ``x @ weight^T`` for an ``x`` [M, K] that is a column slice of a wider
    tensor: read in place by a stream kernel, else copied for AITER's GEMM."""
    if twelve_bits:
        from . import nf12_weights

        if (served := nf12_weights.serve(x, weight)) is not None:  # any row stride
            return served
    config = lookup(x.size(0), *weight.shape, STRIDED) if _installed() else None
    if config is not None and _plain_bf16(x, weight):
        out = _mm_strided_fake(x, weight)
        launch(x, weight, out, config, STRIDED)
        return out
    from aiter import tuned_gemm

    # Not .contiguous(): it returns a one-row view as is, with the wide row stride.
    rows = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    return tuned_gemm._gemm_a16w16(rows.copy_(x), weight, otype=x.dtype)


def _gate_up_situ_fake(x, weight, beta, linear_beta):
    return torch.empty(x.size(0), weight.size(0) // 2, dtype=x.dtype, device=x.device)


@torch_compile_guard(gen_fake=_gate_up_situ_fake, mutates_args=[])
def gate_up_situ(
    x: torch.Tensor, weight: torch.Tensor, beta: float, linear_beta: float
) -> torch.Tensor:
    """``situ_and_mul(x @ weight^T, beta, linear_beta)`` for a [gate | up] weight."""
    config = lookup(x.size(0), *weight.shape, SITU) if _installed() else None
    if config is not None and _plain_bf16(x, weight):
        out = _gate_up_situ_fake(x, weight, beta, linear_beta)
        act = (beta, 1.0 / beta, linear_beta, 1.0 / linear_beta)
        launch(x, weight, out, config, SITU, act)
        return out
    from aiter import tuned_gemm

    from atom.model_ops.kimi_k3 import situ_and_mul

    gate_up = tuned_gemm._gemm_a16w16(x, weight, otype=x.dtype)
    return situ_and_mul(gate_up, beta, linear_beta)


_ATTN_RES_SRC = Path(__file__).with_name("attn_res.hip")
ATTN_RES_WAVES, ATTN_RES_MAX_BANKS = 7, 8


@functools.cache
def _attn_res_function(h: int, banks: int, adds: int, device: int) -> ctypes.c_void_p:
    defines = {"H": h, "NB": banks, "ADDS": adds, "WAVES": ATTN_RES_WAVES}
    path = _compile(_ATTN_RES_SRC, f"attn_res{h}x{banks}a{adds}", defines)
    return _load(path, b"attn_res", device)


def attn_res_serves(prefix, bank, score_weight, adds, out_norm_weight, banks) -> bool:
    """Whether ``attn_res`` runs this call of ``_apply_attn_res_impl``: decode rows (any
    rows with ATOM_KIMI_K3_ATTN_RES_HIP_PREFILL) of plain BF16, all rows unit-stride
    and 16-byte aligned."""
    from atom.utils import envs

    rows = [prefix, *adds]
    return (
        prefix.is_cuda
        and 0 < prefix.size(0)
        and (prefix.size(0) <= MAX_ROWS or envs.ATOM_KIMI_K3_ATTN_RES_HIP_PREFILL)
        and 1 <= banks <= ATTN_RES_MAX_BANKS
        and prefix.size(1) % 512 == 0
        and out_norm_weight is not None
        and score_weight.dtype == torch.float32
        and all(t.dtype == torch.bfloat16 for t in (*rows, bank, out_norm_weight))
        and all(t.dim() == 2 and t.stride(1) == 1 for t in rows)
        and all(s * 2 % 16 == 0 for t in (*rows, bank) for s in t.stride()[:-1])
        and all(
            t.data_ptr() % 16 == 0 for t in (*rows, bank, out_norm_weight, score_weight)
        )
        and _gfx950_256()
    )


def attn_res(
    y: torch.Tensor,
    prefix_out: torch.Tensor | None,
    bank: torch.Tensor,
    prefix: torch.Tensor,
    adds: list[torch.Tensor],
    score_weight: torch.Tensor,
    out_norm_weight: torch.Tensor,
    banks: int,
    eps: float,
    out_eps: float,
) -> None:
    """``_attn_res_fused_kernel`` of ``kimi_k3/attention_residual.py`` for the calls
    ``attn_res_serves`` accepts; ``prefix_out`` gets the summed prefix."""
    (t, h), device = prefix.shape, prefix.device
    function = _attn_res_function(h, banks, len(adds), device.index or 0)
    add1, add2 = [*adds, prefix, prefix][:2]
    pointers = (y, prefix_out, bank, prefix, add1, add2, score_weight, out_norm_weight)
    values = [ctypes.c_void_p(0 if p is None else p.data_ptr()) for p in pointers]
    strides = [bank.stride(0), bank.stride(1)]
    strides += [0 if prefix_out is None else prefix_out.stride(0)]
    strides += [r.stride(0) for r in (prefix, add1, add2)]
    values += [ctypes.c_uint64(s * 2) for s in strides]
    values += [ctypes.c_float(eps), ctypes.c_float(out_eps)]
    _launch(function, device, t, 64 * ATTN_RES_WAVES, values)
