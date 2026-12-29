# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The dense weights a decode server holds in 12 bits a value (``ATOM_STREAM_GEMM_NF12``,
with ``ATOM_STREAM_GEMM=1``): which, where, and which GEMMs read them.

A decode GEMM lasts as long as its weight needs from memory. ``nf12.py`` packs a BF16
weight into 12 bits a value without a loss, ``nf12.hip`` multiplies from that. `install`
encodes, once the weights are loaded and merged, those whose shape has a kernel in
``nf12.csv`` and that only their own GEMM reads (`LINEARS`). In Kimi-K3.1 at TP1 these
are the KDA layers' ``in_proj`` (q | k | v | g | b | f_a), every ``o_proj`` and the LM
head, which the DSpark draft reads too; the sparse attention's ``fused_qkv_a_proj``, the
dense layer's MLP and the draft's projections stay BF16 until the table has their shapes.
At TP8 it is a rank's shard of the LM head alone.
Each weight is decoded and compared bit by bit before a GEMM reads it.

``=1`` holds both forms: the GEMMs of a decode step read the 12 bits, any other call the
BF16. The copies take three quarters of the weights' memory, which the KV cache lacks.

``=2``, for a decode server (at most `MAX_ROWS` a pass), gives the BF16 memory back. A
call without a kernel gets the values decoded for the call. Weights that some path of the
server slices or reads by itself stay BF16 (`refusal`, `misfit`), so none takes more
memory than before. One without its BF16 keeps its shape but has no address: a slice of it
raises, a kernel that is handed it past `bf16` faults, and neither goes wrong in silence.

Both happen before warm-up, whose memory profile sizes the KV cache.
"""

import csv
import ctypes
import functools
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn
from torch.multiprocessing.reductions import StorageWeakRef

from . import MAX_ROWS, _buffers, _compile, _installed, _launch, _load, nf12, plain_rows
from . import twelve_bits as held

logger = logging.getLogger("atom")

_SRC = Path(__file__).with_name("nf12.hip")
_TABLE = Path(__file__).with_name("nf12.csv")
COMPUTE_WAVES = 4

# The linears, by attribute name, whose weight only `tgemm.mm` reads in a decode step.
# Not here: what a launch of several parts reads in BF16, g_proj, q_b_proj and the
# indexer's (`dsa_fold`), and all of a MoE block (`fused`, the experts' own kernels).
LINEARS = frozenset(
    {
        "in_proj",
        "o_proj",
        "fused_qkv_a_proj",
        "gate_up_proj",
        "down_proj",
        "qkv_proj",
        "fc",
        "lm_head",
    }
)


class Config(NamedTuple):
    """Compile-time shape of a kernel; see the head of ``nf12.hip``."""

    S: int
    WGS: int
    LW: int
    DB: int
    DA: int
    SOFT: int
    START: int

    @property
    def threads(self) -> int:
        return 64 * (COMPUTE_WAVES + self.LW)

    @property
    def split(self) -> tuple[int, int]:
        """Bands of columns and chunks of K, by which the kept groups are listed."""
        return self.WGS // self.S, self.S


Key = tuple[int, int, int]  # rows bucket, N, K


@functools.cache
def table() -> dict[Key, Config]:
    """The tuned configuration of each (rows bucket, N, K). The buckets of a shape split
    it alike: they read one list."""
    with _TABLE.open(newline="") as f:
        return {
            tuple(int(r[name]) for name in ("rows", "N", "K")): Config(
                *(int(r[name]) for name in Config._fields)
            )
            for r in csv.DictReader(f)
        }


def _buckets(n: int, k: int) -> list[int]:
    return sorted(rows for rows, *shape in table() if shape == [n, k])


@functools.cache
def lookup(m: int, n: int, k: int) -> Key | None:
    """The kernel for ``m`` rows: the smallest bucket that holds them. Fewer rows than
    the smallest take it too, for the time of a decode GEMM is its weight's."""
    rows = next((rows for rows in _buckets(n, k) if 0 < m <= rows), None)
    return None if rows is None else (rows, n, k)


class Held(NamedTuple):
    """A weight of this process in 12 bits."""

    name: str
    storage: StorageWeakRef  # of the BF16 weight: pins the id, not the memory
    shape: tuple[int, int]
    encoded: nf12.Encoded
    bound: nf12.Bound  # to the split of the shape's kernels

    @property
    def nbytes(self) -> int:
        """What a GEMM reads."""
        return self.encoded.packed.nbytes + self.bound.list.nbytes

    def with_lists_on(self, device) -> "Held":
        """All but the packed values, some 2 MB, on ``device``."""
        packed, *lists = self.encoded
        encoded = nf12.Encoded(packed, *(t.to(device) for t in lists))
        bound = self.bound._replace(list=self.bound.list.to(device))
        return self._replace(encoded=encoded, bound=bound)


def find(weight: torch.Tensor) -> Held | None:
    """What is held of ``weight``, or of the weight it is a view of.

    By the storage: a parameter, its ``.data``, a detached alias and the input of a
    compiled graph share it. Its id is an address that no other storage gets while the
    entry refers to it, also not once it is dead; so a parameter that was given other
    memory is not found, and runs in BF16."""
    return held.get(weight.untyped_storage()._cdata)


def is_released(weight: torch.Tensor) -> bool:
    """Whether the 12 bits are all there is of ``weight``."""
    return find(weight) is not None and not weight.untyped_storage().nbytes()


def bf16(weight: torch.Tensor) -> torch.Tensor:
    """``weight`` itself, or its values decoded where only the 12 bits are held."""
    if not is_released(weight):
        return weight
    return nf12.decode(find(weight).encoded).view(weight.shape)


class _List(ctypes.Structure):
    """``struct Nf`` of ``nf12.hip``."""

    _fields_ = [("list", ctypes.c_void_p), ("cap", ctypes.c_uint32)]


def _build(key: Key, config: Config) -> Path:
    rows, n, k = key
    defines = {"MR": rows, "NN": n, "KK": k, "LST": nf12.ROOM}
    defines |= config._asdict()
    return _compile(_SRC, f"nf12_{rows}x{n}x{k}", defines)


@functools.cache
def _function(key: Key, device: int) -> ctypes.c_void_p:
    return _load(_build(key, table()[key]), b"stream_nf12", device)


def serve(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor | None:
    """BF16 ``x @ weight^T`` from the weight's 12 bits; ``x`` [M, K] may have any row
    stride of whole 16 bytes. None where no kernel serves the call: a weight not held, a
    part of one, more rows than the table has, rows off 16 bytes."""
    entry = find(weight)
    if entry is None or tuple(weight.shape) != entry.shape or x.dim() != 2:
        return None
    (m, k), n, device = x.shape, weight.size(0), x.device
    key = lookup(max(m, 1), n, k)
    if key is None or x.dtype != torch.bfloat16 or not x.is_cuda:
        return None
    row_bytes = (x.stride(0) if m > 1 else k) * 2
    if x.stride(1) != 1 or row_bytes % 16 or x.data_ptr() % 16:
        return None
    if out is None:
        out = torch.empty((m, n), dtype=x.dtype, device=device)
    if m == 0:  # an idle rank's step
        return out
    config = table()[key]
    pointers = (out.data_ptr(), x.data_ptr(), entry.encoded.packed.data_ptr())
    values = [ctypes.c_void_p(p) for p in pointers]
    values += [ctypes.c_uint32(m), ctypes.c_uint32(row_bytes)]
    values += [_List(entry.bound.list.data_ptr(), entry.bound.cap)]
    tiles = flags = 0
    if config.S > 1:
        stream = torch.cuda.current_stream(device)
        buffers = _buffers()(stream, device, f"nf12 {config.S}")
        tiles, _, flags, _ = (t.data_ptr() for t in buffers)
    values += [ctypes.c_void_p(p) for p in (0, tiles, flags)]
    function = _function(key, device.index or 0)
    _launch(function, device, config.WGS, config.threads, values)
    return out


def mm(A, B, *args, **kwargs) -> torch.Tensor | None:
    """`serve` for a ``_gemm_a16w16`` call: the result as that returns it, or None."""
    if find(B) is None or plain_rows(A, B, *args, **kwargs) is None:
        return None
    out = kwargs.get("out", args[5] if len(args) > 5 else None)
    n, k = B.shape
    result = serve(A.view(-1, k), B, None if out is None else out.view(-1, n))
    return None if result is None else result.view(*A.shape[:-1], n)


def dense_weights(models: dict[str, nn.Module]) -> dict[str, torch.Tensor]:
    """The weights of `LINEARS` outside MoE blocks, by name, each once, also where two
    parameters share its memory; ``models``: by the prefix of their names."""
    found, seen = {}, set()
    for prefix, model in models.items():
        modules = dict(model.named_modules())
        blocks = {n.rpartition(".")[0] for n in modules if n.endswith("experts")}
        for name, module in modules.items():
            parent, _, leaf = name.rpartition(".")
            if leaf not in LINEARS or any(
                f"{parent}.".startswith(f"{block}.") for block in blocks
            ):
                continue
            weight = getattr(module, "weight", None)
            if not isinstance(weight, torch.Tensor):
                continue
            storage = weight.untyped_storage()._cdata
            memory = storage, weight.storage_offset(), tuple(weight.shape)
            if memory not in seen:
                seen.add(memory)
                found[prefix + name] = weight
    return found


def refusal(config, release: bool) -> str | None:
    """Why this server's weights stay in BF16, or None."""
    from atom.mono.runtime.deployment import _takes_weight_updates
    from atom.utils import envs

    if _takes_weight_updates(config):
        return "a weight update writes their BF16 values in place"
    if config.enable_rapidserve:
        return "RapidServe's two processes share them"
    if not release:
        return None
    if config.max_num_batched_tokens > MAX_ROWS:
        return (
            f"a pass of more than {MAX_ROWS} rows reads them (2 is for a decode server)"
        )
    if envs.ATOM_MONO_ENABLE:
        return "mono kernels may read them (ATOM_MONO_ENABLE=0 serves without)"
    if envs.ATOM_DIAG_DIR:
        return "the checksums of ATOM_DIAG_DIR read them"
    return None


def _sliced_by(name: str, config) -> str | None:
    """What reads rows of this weight as a slice, which one without memory has not."""
    from atom.utils import envs

    leaf = name.rpartition(".")[2]
    if leaf == "qkv_proj":
        return "the draft's context write reads its k and v rows"
    if leaf == "in_proj" and envs.ATOM_KDA_INPROJ_SPLIT_ROWS:
        return "ATOM_KDA_INPROJ_SPLIT_ROWS cuts it in two"
    ranks = config.parallel_config.data_parallel_size * config.sequence_parallel_size
    shares = envs.ATOM_DP_LM_HEAD_MODE != "default" or envs.ATOM_DP_DRAFT_ARGMAX
    if _is_head(name) and ranks > 1 and shares:
        return "the ranks may share the vocabulary out"
    return None


def _is_head(name: str) -> bool:
    return name.rpartition(".")[2] == "lm_head"


def _sampled_rows(config) -> int:
    """The most rows a step sends through the LM head: those it samples from."""
    spec = config.speculative_config
    return config.max_num_seqs * (1 + (spec.num_speculative_tokens if spec else 0))


def misfit(name: str, weight: torch.Tensor, release: bool, config) -> str | None:
    """Why ``weight`` is not held in 12 bits, before a look at its values, or None."""
    if weight.dtype != torch.bfloat16 or getattr(weight, "is_shuffled", False):
        return "not a plain BF16 weight"
    if weight.dim() != 2 or not _buckets(*weight.shape):
        return "no kernel for the shape"
    storage = weight.untyped_storage()
    if not weight.is_contiguous() or storage.nbytes() != weight.nbytes:
        return "a view of a larger buffer"
    if not release:
        return None
    if not storage.resizable():
        return "its BF16 memory is another process's"
    if _is_head(name) and _sampled_rows(config) > _buckets(*weight.shape)[-1]:
        return "a step may sample more rows than its kernels take"
    return _sliced_by(name, config)


def _give_back_unused() -> None:
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def hold(name: str, weight: torch.Tensor, release: bool) -> Held | None:
    """Encode ``weight``, compare what it decodes to bit by bit, and have its GEMMs read
    it from here on; with ``release`` its BF16 memory is given back. None where a
    workgroup would keep more groups in BF16 than its list holds.

    The allocator returns whole segments only, so what stays must not lie in one with
    the temporaries or the BF16: the packed values are allocated first, the lists wait
    in host memory until all else is gone."""
    for key in [key for key, entry in held.items() if entry.storage.expired()]:
        del held[key]
    _give_back_unused()
    shape, device = tuple(weight.shape), weight.device
    config = table()[(_buckets(*shape)[0], *shape)]
    encoded = nf12.encode(weight)
    bound = nf12.bind(encoded, *config.split)
    if bound is None:
        return None
    if not torch.equal(
        nf12.decode(encoded).view(torch.int16), weight.view(torch.int16)
    ):
        raise RuntimeError(f"{name}: its 12 bits do not decode to its BF16 values")
    storage = weight.untyped_storage()
    entry = Held(name, StorageWeakRef(storage), shape, encoded, bound)
    entry = entry.with_lists_on("cpu")
    del encoded, bound
    if release:
        storage.resize_(0)
    _give_back_unused()
    held[storage._cdata] = entry.with_lists_on(device)
    return held[storage._cdata]


def install(device: torch.device, models: dict[str, nn.Module], config) -> None:
    """Hold the dense weights of ``models`` in 12 bits, behind `stream_gemm.install` and
    before warm-up, whose memory profile then counts them."""
    from atom.utils import envs

    value = envs.ATOM_STREAM_GEMM_NF12
    if not value:
        return
    release = value == 2
    why = "the kernels of ATOM_STREAM_GEMM are off"
    if _installed():
        why = refusal(config, release)
    if why is not None:
        logger.warning("ATOM_STREAM_GEMM_NF12: the weights stay BF16, %s", why)
        return
    began, weights = time.perf_counter(), dense_weights(models)
    whys = {name: misfit(name, w, release, config) for name, w in weights.items()}
    shapes = {tuple(weights[name].shape) for name, why in whys.items() if why is None}
    keys = [key for key in table() if key[1:] in shapes]
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(lambda key: _build(key, table()[key]), keys))
    for key in keys:
        _function(key, device.index or 0)  # loaded here, not inside a capture
    _give_back_unused()
    before = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    for name, weight in weights.items():
        if whys[name] is None and hold(name, weight, release) is None:
            whys[name] = "too many of its groups do not fit"
    _give_back_unused()
    after = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    grown = [(b - a) / (1 << 30) for a, b in zip(before, after, strict=True)]
    _report(weights, whys, grown, time.perf_counter() - began)
    # Whatever a pass holds, the head gets the rows it samples from (`misfit`).
    dense = {tuple(w.shape) for name, w in weights.items() if not _is_head(name)}
    most = min((_buckets(*shape)[-1] for shape in shapes & dense), default=MAX_ROWS)
    if release and config.max_num_batched_tokens > most:
        logger.warning(
            "ATOM_STREAM_GEMM_NF12=2: a pass of more than %d rows decodes weights to "
            "BF16 first, which is slow; --max-num-batched-tokens %d rules it out",
            most,
            most,
        )


def _report(weights, whys, grown: list[float], seconds: float) -> None:
    """One line for what is read in 12 bits, one for each reason why a weight is not."""
    entries = [find(weights[name]) for name, why in whys.items() if why is None]
    values = sum(n * k for n, k in (entry.shape for entry in entries))
    packed = sum(entry.nbytes for entry in entries)
    kept = sum(len(entry.encoded.row) for entry in entries)
    logger.info(
        "ATOM_STREAM_GEMM_NF12: %d weights in 12 bits, %.2f GB in place of %.2f GB of "
        "BF16 (%.2f GB less to read), %.3f %% of their groups kept in BF16; GPU memory "
        "%+.2f GiB allocated, %+.2f GiB reserved; %.1f s",
        len(entries),
        packed / 1e9,
        2 * values / 1e9,
        (2 * values - packed) / 1e9,
        800 * kept / max(values, 1),
        *grown,
        seconds,
    )
    reasons: dict[str, list[str]] = {}
    for name, why in whys.items():
        if why is not None:
            reasons.setdefault(why, []).append(name)
    for why, names in reasons.items():
        logger.info(
            "ATOM_STREAM_GEMM_NF12: %d weights (%.2f GB) stay BF16, %s: %s",
            len(names),
            sum(weights[name].nbytes for name in names) / 1e9,
            why,
            ", ".join(names[:4]) + ", ..." * (len(names) > 4),
        )
