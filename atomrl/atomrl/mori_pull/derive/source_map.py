# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Black-box source maps: where each checkpoint element lands in a side's parameters.

Both the trainer and the rollout engine already have a function that loads an HF
checkpoint into their own parameters. Running it on an *id checkpoint*, where every
element holds its own global index, and reading the parameters back says which
checkpoint element each parameter element holds, without reading the loader's code.
The checkpoint is then the pivot between the two sides (``weight_plan``).

BF16 holds the integers 0-256 exactly, so the id goes through one byte per pass:
pass ``k`` fills every element with ``(id >> 8k) & 255``. An extra pass of ones marks
the elements a loader writes at all (padding reads 0 in every pass, like id 0).

Ids are never stored per element during the passes. Each parameter records its
bytes compactly (``_Packed``). After the last pass the bytes are assembled into
ids once and segmented into runs (``Runs``): ``length`` parameter elements from
``param_offset`` holding ``ckpt_offset + ckpt_stride * j``. A slice copy is one run
per contiguous stretch, so the saved map follows the number of runs, not elements.
A parameter whose runs explode (a fine-grained permutation) keeps its ids raw,
bounded by its own size.
"""

from __future__ import annotations

import bisect
import hashlib
import itertools
import json
import math
import os
import struct
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field

import torch
from mori.pull.torch.views import apply_view

__all__ = [
    "CheckpointIndex",
    "CheckpointTensor",
    "ParamMap",
    "Runs",
    "SourceMap",
    "capture",
    "checkpoint_map",
    "factor_view",
    "gather_of",
    "merge_rectangles",
    "mori_source_tensors",
    "permutation_of",
]

_ST_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


def mori_source_tensors(model):
    """The trainer tensors MORI reads: every parameter, plus the noaux_tc router bias
    (DeepSeek-V3 family), a persistent fp32 buffer that Megatron updates in place and
    the rollout's top-k reads."""
    yield from model.named_parameters()
    for name, buf in model.named_buffers():
        if name.endswith("mlp.router.expert_bias"):
            yield name, buf


# Above this many runs a parameter is kept raw: a run per few elements costs more
# than the int64 ids themselves, and only permutations get there.
DEFAULT_RUN_LIMIT = 1 << 20


@dataclass(frozen=True)
class CheckpointTensor:
    """One checkpoint tensor and the global id of its first element."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    start: int
    numel: int

    @property
    def dtype_name(self) -> str:
        """The torch dtype's name (``bfloat16``), as maps record dtypes."""
        return str(_ST_DTYPES[self.dtype]).removeprefix("torch.")


class CheckpointIndex:
    """The checkpoint's tensors in safetensors file order, numbered globally.

    Only the headers are read; the id checkpoint is generated, never loaded.
    """

    def __init__(self, tensors: list[CheckpointTensor]) -> None:
        self.tensors = tensors
        self.total = max((t.start + t.numel for t in tensors), default=0)
        self._by_name = {t.name: t for t in tensors}

    @classmethod
    def from_dir(cls, model_dir: str) -> CheckpointIndex:
        files = sorted(f for f in os.listdir(model_dir) if f.endswith(".safetensors"))
        if not files:
            raise FileNotFoundError(f"no safetensors under {model_dir}")
        tensors, start = [], 0
        for f in files:
            with open(os.path.join(model_dir, f), "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                header = json.loads(fh.read(n))
            header.pop("__metadata__", None)
            for name, info in sorted(
                header.items(), key=lambda kv: kv[1]["data_offsets"][0]
            ):
                shape = tuple(int(s) for s in info["shape"])
                numel = 1
                for s in shape:
                    numel *= s
                tensors.append(
                    CheckpointTensor(name, shape, info["dtype"], start, numel)
                )
                start += numel
        return cls(tensors)

    @property
    def passes(self) -> int:
        """Byte passes needed for the largest id."""
        return max(1, ((self.total - 1).bit_length() + 7) // 8)

    def fingerprint(self) -> str:
        """Names, shapes and dtypes in order: what the ids depend on."""
        import hashlib

        h = hashlib.sha1()
        for t in self.tensors:
            h.update(f"{t.name}|{t.shape}|{t.dtype};".encode())
        return h.hexdigest()

    def id_tensor(self, name: str, k: int | None) -> torch.Tensor:
        """Pass ``k`` of one tensor's ids, or all ones for ``k=None``."""
        t = self._by_name[name]
        dtype = _ST_DTYPES.get(t.dtype)
        if dtype is None:
            raise TypeError(
                f"{name}: id passes support {sorted(_ST_DTYPES)}, not {t.dtype}"
            )
        if k is None:
            return torch.ones(t.shape, dtype=dtype)
        return _id_bytes(t.start, t.numel, k).to(dtype).view(t.shape)

    def id_tensors(self, k: int | None) -> Iterator[tuple[str, torch.Tensor]]:
        """The whole id checkpoint for pass ``k``, one tensor at a time."""
        for t in self.tensors:
            yield t.name, self.id_tensor(t.name, k)

    def id_state(self, k: int | None) -> dict[str, torch.Tensor]:
        """The whole id checkpoint for pass ``k`` as a dict, for loaders that want one."""
        return dict(self.id_tensors(k))


_BYTE_CYCLE = torch.arange(256, dtype=torch.uint8)


def _id_bytes(start: int, n: int, k: int) -> torch.Tensor:
    """``(id >> 8k) & 255`` for ids ``start .. start+n-1``, as uint8.

    Written without the int64 ids: byte 0 cycles through 0-255, and byte k >= 1 is
    constant over each aligned block of 256**k ids, so the blocks are one broadcast
    fill. One byte is written per element instead of several int64 temporaries.
    """
    if k == 0:
        o = start & 255
        return _BYTE_CYCLE.repeat((n + o) // 256 + 1)[o : o + n]
    w = 1 << (8 * k)
    out = torch.empty(n, dtype=torch.uint8)
    head = min(n, -start % w)
    if head:
        out[:head] = (start >> (8 * k)) & 255
    m = (n - head) // w
    if m:
        first = (start + head) >> (8 * k)
        out[head : head + m * w].view(m, w)[:] = (
            torch.arange(first, first + m) & 255
        ).to(torch.uint8)[:, None]
    tail = head + m * w
    if tail < n:
        out[tail:] = ((start + tail) >> (8 * k)) & 255
    return out


@dataclass
class Runs:
    """Strided views pairing parameter elements with checkpoint ids, one per run.

    Run ``r`` covers the index grid ``shape[r]``. Its element ``(i_0, .., i_{D-1})``
    sits at ``param_offset[r] + sum_d i_d * param_strides[r, d]`` in the flat
    parameter and holds checkpoint id ``ckpt_offset[r] + sum_d i_d * ckpt_strides[r, d]``.
    ``shape`` and both strides are ``[runs, D]``. The decoder emits lines: ``D = 1``
    with ``param_strides`` 1 (``Runs.lines``).
    """

    param_offset: torch.Tensor
    ckpt_offset: torch.Tensor
    shape: torch.Tensor
    param_strides: torch.Tensor
    ckpt_strides: torch.Tensor

    _FIELDS = ("param_offset", "ckpt_offset", "shape", "param_strides", "ckpt_strides")

    @classmethod
    def lines(
        cls,
        param_offset: torch.Tensor,
        length: torch.Tensor,
        ckpt_offset: torch.Tensor,
        ckpt_stride: torch.Tensor,
    ) -> Runs:
        """1-D runs: ``length[r]`` consecutive parameter elements, ids step ``ckpt_stride[r]``."""
        return cls(
            param_offset,
            ckpt_offset,
            length.view(-1, 1),
            torch.ones_like(length).view(-1, 1),
            ckpt_stride.view(-1, 1),
        )

    def __len__(self) -> int:
        return int(self.param_offset.numel())

    @property
    def ndim(self) -> int:
        return int(self.shape.shape[1]) if self.shape.dim() == 2 else 1

    def is_lines(self) -> bool:
        """1-D with contiguous parameter elements: what the decoder and the line join use."""
        return self.ndim == 1 and bool((self.param_strides == 1).all())

    @property
    def length(self) -> torch.Tensor:
        """Elements per run."""
        return self.shape.prod(1)

    def as_lines(self) -> Runs | None:
        """The same elements as 1-D runs (one per rectangle row), or None if not 1-D/2-D
        with contiguous rows on the parameter side."""
        if self.is_lines():
            return self
        if self.ndim != 2 or not bool((self.param_strides[:, 1] == 1).all()):
            return None
        rep, i = _run_offsets(self.shape[:, 0])
        return Runs.lines(
            self.param_offset[rep] + i * self.param_strides[rep, 0],
            self.shape[rep, 1],
            self.ckpt_offset[rep] + i * self.ckpt_strides[rep, 0],
            self.ckpt_strides[rep, 1],
        )

    def to_dict(self) -> dict[str, torch.Tensor]:
        return {k: getattr(self, k) for k in self._FIELDS}

    @classmethod
    def from_dict(cls, d: Mapping[str, torch.Tensor]) -> Runs:
        if "pos" in d:  # maps saved before the rename: 1-D (pos, length, id0, step)
            return cls.lines(d["pos"], d["length"], d["id0"], d["step"])
        return cls(*(d[k] for k in cls._FIELDS))

    def expand(self, numel: int) -> torch.Tensor:
        """Per-element ids, -1 where nothing was written. For tests and fallbacks."""
        out = torch.full((numel,), -1, dtype=torch.int64)
        if len(self):
            rep, j = _run_offsets(self.length)
            pos, ids = self.param_offset[rep].clone(), self.ckpt_offset[rep].clone()
            for d in reversed(range(self.ndim)):
                n = self.shape[rep, d]
                i = j % n
                j = j // n
                pos += i * self.param_strides[rep, d]
                ids += i * self.ckpt_strides[rep, d]
            out[pos] = ids
        return out


@dataclass
class ParamMap:
    """One parameter's map at one capture point."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    runs: Runs | None = None
    raw: torch.Tensor | None = None
    valid: bool = True

    @property
    def numel(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n

    def ids(self) -> torch.Tensor:
        """Per-element ids, -1 where nothing was written."""
        if self.raw is not None:
            return self.raw
        assert self.runs is not None
        return self.runs.expand(self.numel)

    def fingerprint(self) -> str:
        """Equal for two ranks exactly when they hold the same elements in the same places."""
        h = hashlib.sha1(f"{tuple(self.shape)}|{self.dtype}|{self.valid}".encode())
        if self.runs is not None:
            for t in self.runs.to_dict().values():
                h.update(t.contiguous().numpy().tobytes())
        if self.raw is not None:
            h.update(self.raw.contiguous().numpy().tobytes())
        return h.hexdigest()


@dataclass
class SourceMap:
    """Every parameter of one side, at one capture point."""

    params: dict[str, ParamMap]
    meta: dict = field(default_factory=dict)

    def save(self, path: str) -> None:
        blob = {"meta": self.meta, "params": {}}
        for n, p in self.params.items():
            blob["params"][n] = {
                "shape": list(p.shape),
                "dtype": p.dtype,
                "valid": p.valid,
                "runs": p.runs.to_dict() if p.runs is not None else None,
                "raw": p.raw,
            }
        torch.save(blob, path)

    @classmethod
    def load(cls, path: str) -> SourceMap:
        blob = torch.load(path, weights_only=False)
        params = {}
        for n, d in blob["params"].items():
            params[n] = ParamMap(
                n,
                tuple(d["shape"]),
                d["dtype"],
                runs=Runs.from_dict(d["runs"]) if d["runs"] is not None else None,
                raw=d["raw"],
                valid=d["valid"],
            )
        return cls(params, blob["meta"])

    def stats(self) -> dict:
        valid = [p for p in self.params.values() if p.valid]
        return {
            "params": len(self.params),
            "invalid": len(self.params) - len(valid),
            "raw": sum(p.raw is not None for p in valid),
            "runs": sum(len(p.runs) for p in valid if p.runs is not None),
            "elements": sum(p.numel for p in self.params.values()),
        }


# ---------------------------------------------------------------- decoding


def _run_offsets(length: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """For runs of ``length``: each element's run index and offset within its run."""
    rep = torch.repeat_interleave(torch.arange(length.numel()), length)
    first = torch.cumsum(length, 0) - length
    return rep, torch.arange(rep.numel()) - first[rep]


def _blocks(written: torch.Tensor | None, n: int) -> list[tuple[int, int]]:
    """Maximal ``[start, end)`` stretches of written elements."""
    if written is None or bool(written.all()):
        return [(0, n)]
    w = written.to(torch.int8)
    edges = torch.nonzero(w[1:] != w[:-1]).squeeze(1) + 1
    bounds = [0, *edges.tolist(), n]
    return [(a, b) for a, b in itertools.pairwise(bounds) if bool(written[a])]


def _segment(
    x: torch.Tensor, written: torch.Tensor | None, modulus: int, limit: int
) -> Runs | None:
    """Greedy maximal runs of constant step (mod ``modulus``) over written elements."""
    n = x.numel()
    blocks = _blocks(written, n)
    if n > 1:
        dx = torch.remainder(x[1:] - x[:-1], modulus)
        if written is not None:
            dx[~(written[1:] & written[:-1])] = -1
        change = torch.ones(n - 1, dtype=torch.bool)
        change[1:] = dx[1:] != dx[:-1]
        starts_t = torch.nonzero(change).squeeze(1)
        if starts_t.numel() > 2 * limit:
            return None
        starts = starts_t.tolist()
        ends = [s - 1 for s in starts[1:]] + [n - 2]
        vals = dx[starts_t].tolist()
    offset, length, stride = [], [], []
    for b0, b1 in blocks:
        p = b0
        while p < b1:
            if p == b1 - 1:
                offset.append(p), length.append(1), stride.append(0)
                break
            r = bisect.bisect_right(starts, p) - 1
            e = min(ends[r], b1 - 2)
            offset.append(p), length.append(e + 2 - p), stride.append(vals[r])
            p = e + 2
            if len(offset) > limit:
                return None
    offset_t = torch.tensor(offset, dtype=torch.int64)
    return Runs.lines(
        offset_t,
        torch.tensor(length, dtype=torch.int64),
        torch.remainder(x[offset_t], modulus),
        torch.tensor(stride, dtype=torch.int64),
    )


def merge_rectangles(runs: Runs) -> Runs:
    """Merge consecutive lines of equal length and step whose parameter and checkpoint
    offsets advance by constant amounts into 2-D runs, one row per original line.

    Lossless (``as_lines`` gives the input back). A row-parallel TP shard, half of every
    checkpoint row, becomes one run instead of one per row. Returns ``runs`` unchanged
    when nothing merges.
    """
    if not runs.is_lines() or len(runs) < 2:
        return runs
    po, co = runs.param_offset.tolist(), runs.ckpt_offset.tolist()
    ln, st = runs.length.tolist(), runs.ckpt_strides[:, 0].tolist()
    out = {k: [] for k in ("po", "co", "rows", "len", "ps", "cs", "st")}
    n, i = len(po), 0
    while i < n:
        j = i
        if (
            i + 1 < n
            and ln[i + 1] == ln[i]
            and st[i + 1] == st[i]
            and po[i + 1] - po[i] >= ln[i]
        ):
            dp, dc = po[i + 1] - po[i], co[i + 1] - co[i]
            j = i + 1
            while (
                j + 1 < n
                and ln[j + 1] == ln[i]
                and st[j + 1] == st[i]
                and po[j + 1] - po[j] == dp
                and co[j + 1] - co[j] == dc
            ):
                j += 1
        rows = j - i + 1
        out["po"].append(po[i]), out["co"].append(co[i]), out["rows"].append(rows)
        out["len"].append(ln[i]), out["st"].append(st[i])
        out["ps"].append(po[i + 1] - po[i] if rows > 1 else ln[i])
        out["cs"].append(co[i + 1] - co[i] if rows > 1 else 0)
        i = j + 1
    if len(out["po"]) == n:
        return runs
    t = {k: torch.tensor(v, dtype=torch.int64) for k, v in out.items()}
    return Runs(
        t["po"],
        t["co"],
        torch.stack([t["rows"], t["len"]], 1),
        torch.stack([t["ps"], torch.ones_like(t["ps"])], 1),
        torch.stack([t["cs"], t["st"]], 1),
    )


def _intervals(p: ParamMap) -> tuple[torch.Tensor, torch.Tensor]:
    """``[start, end)`` id ranges a parameter holds (unmerged, possibly overlapping)."""
    r = p.runs.as_lines() if p.runs is not None else None
    if r is not None and bool(((r.ckpt_strides[:, 0] == 1) | (r.length == 1)).all()):
        return r.ckpt_offset, r.ckpt_offset + r.length
    ids = p.ids()
    ids = torch.unique(ids[ids >= 0])
    if ids.numel() == 0:
        return ids, ids
    cut = torch.nonzero(ids[1:] != ids[:-1] + 1).squeeze(1)
    first = torch.cat([torch.zeros(1, dtype=torch.int64), cut + 1])
    last = torch.cat([cut, torch.tensor([ids.numel() - 1])])
    return ids[first], ids[last] + 1


def checkpoint_map(m: SourceMap, index: CheckpointIndex) -> SourceMap:
    """The checkpoint elements ``m``'s parameters were loaded from, as a map onto the
    checkpoint tensors themselves (element ``j`` of tensor ``t`` is id ``t.start + j``).

    For an engine fed checkpoint tensors through its own loader each sync (online
    quantization): these are the elements its loader reads, one entry per
    tensor it reads any of. Elements of a tensor it never reads are left out.
    """
    bad = sorted(n for n, p in m.params.items() if not p.valid)
    if bad:
        raise ValueError(f"{len(bad)} parameters have no map, e.g. {bad[:5]}")
    parts = [_intervals(p) for p in m.params.values()]
    a = torch.cat([x for x, _ in parts]) if parts else torch.zeros(0, dtype=torch.int64)
    b = torch.cat([y for _, y in parts]) if parts else a
    order = torch.argsort(a)
    a, b = a[order], b[order]
    params: dict[str, ParamMap] = {}
    if a.numel():
        reach = torch.cummax(b, 0).values
        new = torch.ones_like(a, dtype=torch.bool)
        new[1:] = a[1:] > reach[:-1]
        group = torch.cumsum(new.to(torch.int64), 0) - 1
        lo = a[new]
        hi = torch.zeros_like(lo).scatter_reduce(
            0, group, b, "amax", include_self=False
        )
        starts = torch.tensor([t.start for t in index.tensors], dtype=torch.int64)
        t_lo = torch.searchsorted(starts, lo, right=True) - 1
        t_hi = torch.searchsorted(starts, hi - 1, right=True) - 1
        one = t_lo == t_hi
        xs, ys, ks = [lo[one]], [hi[one]], [t_lo[one]]
        cross = torch.nonzero(~one).squeeze(1).tolist()
        if cross:
            split = []
            for x, y, i, j in zip(
                lo[cross].tolist(),
                hi[cross].tolist(),
                t_lo[cross].tolist(),
                t_hi[cross].tolist(),
            ):
                for k in range(i, j + 1):
                    t = index.tensors[k]
                    split.append((max(x, t.start), min(y, t.start + t.numel), k))
            s = torch.tensor(split, dtype=torch.int64)
            xs.append(s[:, 0]), ys.append(s[:, 1]), ks.append(s[:, 2])
        x, y, k = torch.cat(xs), torch.cat(ys), torch.cat(ks)
        order = torch.argsort(x)
        x, y, k = x[order], y[order], k[order]
        tensors, counts = torch.unique_consecutive(k, return_counts=True)
        for ti, xi, yi in zip(
            tensors.tolist(), x.split(counts.tolist()), y.split(counts.tolist())
        ):
            t = index.tensors[ti]
            n = yi - xi
            runs = Runs.lines(xi - t.start, n, xi, torch.ones_like(n))
            params[t.name] = ParamMap(t.name, t.shape, t.dtype_name, runs)
    meta = {k: m.meta[k] for k in ("checkpoint", "elements", "passes") if k in m.meta}
    return SourceMap(params, {**meta, "stage": "checkpoint"})


def permutation_of(loader: torch.Tensor, final: torch.Tensor) -> torch.Tensor | None:
    """``perm`` with ``final[i] == loader[perm[i]]``, or None if ``final`` is not a
    permutation of ``loader`` (unwritten or repeated ids, or ids ``loader`` lacks)."""
    if loader.numel() != final.numel() or bool((loader < 0).any()):
        return None
    order = torch.argsort(loader)
    ls = loader[order]
    if bool((ls[1:] == ls[:-1]).any()):
        return None
    pos = torch.searchsorted(ls, final).clamp_(max=ls.numel() - 1)
    if not torch.equal(ls[pos], final):
        return None
    if bool((torch.bincount(pos, minlength=pos.numel()) != 1).any()):
        return None
    return order[pos]


def gather_of(source: torch.Tensor, final: torch.Tensor) -> torch.Tensor | None:
    """``idx`` with ``final[i] == source[idx[i]]``, or None if ``final`` is not a
    selection of distinct ``source`` elements (unwritten or repeated ids, ids
    ``source`` lacks, or ids ``source`` holds twice)."""
    if final.numel() == 0 or bool((final < 0).any()):
        return None
    order = torch.argsort(source)
    ss = source[order]
    held = ss[ss >= 0]
    if bool((held[1:] == held[:-1]).any()):
        return None
    pos = torch.searchsorted(ss, final).clamp_(max=ss.numel() - 1)
    if not torch.equal(ss[pos], final):
        return None
    if torch.unique(pos).numel() != pos.numel():
        return None
    return order[pos]


def factor_view(perm: torch.Tensor) -> dict | None:
    """``perm`` as one strided view of ``arange``: ``{"sizes", "strides", "offset"}`` with
    ``arange(n).as_strided(sizes, strides, offset).reshape(-1) == perm``, or None.

    Greedy, innermost first: the longest prefix stepping by a constant is one dimension;
    every row of that length must step the same way, and the rows' starts are the next
    level up. AITER's 30B-A3B ``w13`` comes out as sizes ``[12288, 256, 16, 8]``.

    ``-1`` entries are holes: final elements the loader never wrote (vLLM pads AITER
    MoE weights to an aligned intermediate size and zeroes the padding). The view is
    then fitted on the other entries and must still be a bijection, so it maps the
    holes exactly onto the elements the loader left unwritten; ``"padded"`` counts
    them.
    """
    if bool((perm < 0).any()):
        return _factor_padded_view(perm)
    sizes: list[int] = []
    strides: list[int] = []
    cur = perm
    while cur.numel() > 1:
        d = cur[1] - cur[0]
        if d < 0:  # as_strided takes no negative strides
            return None
        steps = cur[1:] - cur[:-1]
        bad = torch.nonzero(steps != d)
        r = int(bad[0]) + 1 if bad.numel() else cur.numel()
        if cur.numel() % r:
            return None
        rows = cur.view(-1, r)
        if r > 1 and not bool((rows[:, 1:] - rows[:, :-1] == d).all()):
            return None
        sizes.insert(0, r)
        strides.insert(0, int(d))
        cur = rows[:, 0].contiguous()
    return {
        "sizes": sizes,
        "strides": strides,
        "offset": int(cur[0]) if cur.numel() else 0,
    }


def _row_starts(cur: torch.Tensor, r: int, d: int) -> torch.Tensor | None:
    """Each length-``r`` row's start if its known elements step by ``d`` from it (``-1``
    for a row of holes), else None."""
    rows = cur.view(-1, r)
    held = rows >= 0
    has = held.any(1)
    j = held.to(torch.uint8).argmax(1)
    start = rows[torch.arange(rows.shape[0]), j] - j * d
    want = start[:, None] + torch.arange(r) * d
    if bool((has & (start < 0)).any()) or not torch.equal(rows[held], want[held]):
        return None
    return torch.where(has, start, -1)


def _factor_padded_view(perm: torch.Tensor) -> dict | None:
    """``factor_view`` of a ``perm`` with ``-1`` holes. A row boundary inside holes shows
    no break in the step, so each level's row length is the longest that divides every
    known break and leaves every row stepping evenly."""
    n = perm.numel()
    sizes: list[int] = []
    strides: list[int] = []
    cur = perm
    while cur.numel() > 1:
        both = (cur[1:] >= 0) & (cur[:-1] >= 0)
        steps = cur[1:] - cur[:-1]
        known = torch.nonzero(both).squeeze(1)
        if not known.numel():
            return None
        d = int(steps[known[0]])
        if d < 0:
            return None
        g = cur.numel()
        for i in torch.nonzero(both & (steps != d)).squeeze(1).tolist():
            g = math.gcd(g, i + 1)
        small = [r for r in range(1, math.isqrt(g) + 1) if g % r == 0]
        for r in sorted({*small, *(g // r for r in small)}, reverse=True):
            start = _row_starts(cur, r, d) if r > 1 else None
            if start is not None:
                break
        else:
            return None
        sizes.insert(0, r)
        strides.insert(0, d)
        cur = start
    if not cur.numel() or int(cur[0]) < 0:
        return None
    view = {"sizes": sizes, "strides": strides, "offset": int(cur[0])}
    if view["offset"] + sum((s - 1) * t for s, t in zip(sizes, strides)) >= n:
        return None
    full = torch.arange(n).as_strided(sizes, strides, view["offset"]).reshape(-1)
    held = perm >= 0
    if not torch.equal(full[held], perm[held]) or bool(
        (torch.bincount(full, minlength=n) != 1).any()
    ):
        return None
    return {**view, "padded": int((~held).sum())}


class _ParamDecoder:
    """Records one parameter's passes, then segments the assembled ids once."""

    def __init__(
        self, name: str, shape: tuple[int, ...], dtype: str, limit: int
    ) -> None:
        self.map = ParamMap(name, shape, dtype)
        self.obs: dict[int | None, _Packed] = {}
        self.limit = limit

    def record(self, k: int | None, b: torch.Tensor) -> None:
        if self.map.valid:
            self.obs[k] = _pack(b)

    def assemble(
        self,
        passes: list[int | None],
        other: Mapping[int | None, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The ids and the written mask (None: all written) from the recorded passes, with
        ``other``'s bytes in place of a pass's where given (another stage's readback).
        """
        other = other or {}

        def pass_bytes(k):
            b = other.get(k)
            if b is not None:
                return b, (int(b[0]) if b.numel() and bool((b == b[0]).all()) else None)
            p = self.obs[k]
            expand = p.fill is None or (k is None and p.fill != 1)
            return (p.bytes() if expand else None), p.fill

        ones, fill = pass_bytes(None)
        written = None if fill == 1 else (ones == 1)
        ids = torch.zeros(self.obs[None].n, dtype=torch.int64)
        # Byte k of an int64 id occupies lane k. This host is little-endian.
        assert torch.tensor([1], dtype=torch.int64).view(torch.uint8)[0] == 1
        view = ids.view(torch.uint8)
        for k in passes:
            if k is None:
                continue
            b, fill = pass_bytes(k)
            if fill is None:
                view[k::8] = b
            elif fill != 0:
                view[k::8] = fill
        return ids, written

    def finish(
        self, passes: list[int | None], bits: int, keep: bool = False
    ) -> ParamMap:
        """The map from the recorded passes; ``keep`` holds the passes for later checks
        (``clear`` drops them)."""
        m = self.map
        if m.valid and self.obs:
            ids, written = self.assemble(passes)
            runs = _segment(ids, written, 1 << bits, self.limit)
            if runs is None:
                if written is not None:
                    ids[~written] = -1
                m.raw = ids
            else:
                half = 1 << (bits - 1)
                s = runs.ckpt_strides
                runs.ckpt_strides = torch.where(s >= half, s - (1 << bits), s)
                m.runs = merge_rectangles(runs)
        if not keep:
            self.obs.clear()
        return m

    def clear(self) -> None:
        self.obs.clear()


_ROUND_TRIP = (torch.bfloat16, torch.float16, torch.float32, torch.float64)


def _as_bytes(t: torch.Tensor, ones: bool) -> torch.Tensor | None:
    """Flat uint8 values if every element is a valid id byte (or 0/1), else None.

    A round trip through uint8 can only reproduce a value that is a whole number in
    0..255, whatever the cast does with NaN, negatives or values above 255, so it
    rejects exactly what a range-and-integer check rejects.
    """
    f = t.detach().reshape(-1)
    if f.dtype == torch.uint8:
        u = f
    elif f.dtype in _ROUND_TRIP:
        u = f.to(torch.uint8)
        if not torch.equal(u.to(f.dtype), f):
            return None
    else:
        g = f.to(torch.float32)
        if not bool(((g == g.round()) & (g >= 0) & (g <= 255)).all()):
            return None
        u = g.to(torch.uint8)
    if ones and bool((u > 1).any()):
        return None
    return u


# ---------------------------------------------------------------- recorded passes
#
# Each pass is stored until the last one, run-length coded on its byte differences
# (a slice copy is a few bytes per carry). ``_ParamDecoder.finish`` assembles the
# ids and segments once.


@dataclass
class _Packed:
    """One pass's bytes for one parameter, run-length coded on their differences mod 256.

    Packing is deterministic, so two byte arrays are equal exactly when their packed
    forms are. Step-1 runs give a constant difference except at carries; anything
    with more changes than that is kept raw.
    """

    n: int
    starts: torch.Tensor | None = None
    vals: torch.Tensor | None = None
    raw: torch.Tensor | None = None
    # Set when every byte has this value: the ones pass is usually all 1 and the
    # high id bytes all 0, and finish uses them without expanding n bytes.
    fill: int | None = None

    def same(self, other: _Packed) -> bool:
        if self.n != other.n or (self.raw is None) != (other.raw is None):
            return False
        if self.raw is not None:
            return torch.equal(self.raw, other.raw)
        return torch.equal(self.starts, other.starts) and torch.equal(
            self.vals, other.vals
        )

    def bytes(self) -> torch.Tensor:
        if self.raw is not None:
            return self.raw
        d = torch.zeros(self.n, dtype=torch.uint8)
        v = self.vals
        d[self.starts] = v - torch.cat([v.new_zeros(1), v[:-1]])
        return _cumsum_u8(_cumsum_u8(d))

    def at(self, pos: torch.Tensor) -> torch.Tensor:
        """The bytes at ``pos``, as int64."""
        if self.raw is not None:
            return self.raw[pos].to(torch.int64)
        lens = torch.diff(self.starts, append=torch.tensor([self.n]))
        v = self.vals.to(torch.int64)
        before = torch.cumsum(v * lens, 0) - v * lens
        seg = torch.searchsorted(self.starts, pos, right=True) - 1
        return (before[seg] + v[seg] * (pos - self.starts[seg] + 1)) & 255


def _cumsum_u8(d: torch.Tensor, chunks: int = 1024) -> torch.Tensor:
    """``cumsum`` mod 256. A 1-D cumsum runs on one thread; scanning rows of a 2-D
    view runs them in parallel, and each row then adds the total of the rows before it.
    """
    n = d.numel()
    m = n - n % chunks
    out = torch.empty_like(d)
    carry = 0
    if m:
        h = torch.cumsum(d[:m].view(chunks, -1), 1, dtype=torch.uint8)
        totals = torch.cumsum(h[:, -1], 0, dtype=torch.uint8)
        h[1:] += totals[:-1, None]
        out[:m] = h.view(-1)
        carry = totals[-1]
    if m < n:
        out[m:] = torch.cumsum(d[m:], 0, dtype=torch.uint8) + carry
    return out


def _pack(u: torch.Tensor) -> _Packed:
    n = u.numel()
    fill = int(u[0]) if n and bool((u == u[0]).all()) else None
    d = u.clone()
    d[1:] -= u[:-1]
    change = torch.nonzero(d[1:] != d[:-1]).squeeze(1) + 1
    if 9 * (change.numel() + 1) > n:
        return _Packed(n, raw=u.contiguous().clone(), fill=fill)
    starts = torch.cat([torch.zeros(1, dtype=torch.int64), change])
    return _Packed(n, starts=starts, vals=d[starts], fill=fill)


ReadBack = Mapping[str, Mapping[str, torch.Tensor]]


class _Views:
    """Final-stage bytes of the parameters whose final stage differs from the loader's.

    Parameters group by name with layer numbers erased, shape and dtype. The first of
    each group keeps its final bytes in full, so its permutation can be derived and
    factored into a view; the rest keep theirs run-length coded (``_pack``, never larger
    than raw), so every element is checked to move the same way, with no sampling.

    A parameter post-processing creates (no loader stage of its own, e.g. vLLM MLA's
    ``W_UK_T`` from ``kv_b_proj``) is a view of the loader parameter holding its ids,
    which the view names as ``src`` (``resolve_from_others``).
    """

    def __init__(self) -> None:
        self.groups: dict[tuple, list[str]] = {}
        self.final: dict[str, dict[int | None, torch.Tensor | _Packed]] = {}

    def record(
        self, name: str, k: int | None, final: torch.Tensor, t: torch.Tensor
    ) -> None:
        import re

        # layer number erased
        members = self.groups.setdefault(
            (re.sub(r"\.\d+\.", ".#.", name), tuple(t.shape), t.dtype), []
        )
        if name not in members:
            members.append(name)
        keep = final.clone() if members[0] == name else _pack(final)
        self.final.setdefault(name, {})[k] = keep

    def resolve(
        self,
        decs: Mapping[str, _ParamDecoder],
        classes: Mapping[str, str],
        passes: list[int | None],
        log: Callable[[str], None],
    ) -> dict[str, dict]:
        """``{param: view}`` for every parameter whose final stage is its loader stage
        moved by one strided view (``apply_view``)."""
        views: dict[str, dict] = {}
        for group in self.groups.values():
            rep = group[0]
            members = [
                m
                for m in group
                if classes.get(m) == "changed" and m in decs and decs[m].map.valid
            ]
            if not members or members[0] != rep:
                continue
            fin = self.final.pop(rep)
            perm = self._derive(decs[rep], fin, passes)
            view = factor_view(perm) if perm is not None else None
            if view is None:
                log(
                    f"{rep}: final stage is not one strided view of the loader stage "
                    f"(loader shape {list(decs[rep].map.shape)}, "
                    f"final elements {self._final_numel(fin)})"
                )
                continue
            views[rep] = view
            for m in members[1:]:
                if self._check(decs[m], self.final.pop(m, {}), view, passes):
                    views[m] = view
                else:
                    log(f"{m}: does not move like {rep}")
        return views

    def _orphans(self, decs: Mapping[str, _ParamDecoder]) -> list[list[str]]:
        """Groups of parameters with no loader stage under their own name."""
        return [g for g in self.groups.values() if g[0] not in decs]

    def has_orphans(self, decs: Mapping[str, _ParamDecoder]) -> bool:
        return bool(self._orphans(decs))

    def resolve_from_others(
        self,
        decs: Mapping[str, _ParamDecoder],
        maps: Mapping[str, ParamMap],
        classes: Mapping[str, str],
        passes: list[int | None],
        log: Callable[[str], None],
    ) -> dict[str, dict]:
        """``{param: view}`` with ``view["src"]`` for every parameter without a loader
        stage whose final stage is one strided view of another parameter's loader stage.

        The source must be ``identity`` (its final stage is its loader stage), so the
        view applies to the live tensor. ``decs`` must still hold their passes and
        ``maps`` are their finished maps, for looking up which parameter holds an id.
        """
        orphans = self._orphans(decs)
        if not orphans:
            return {}
        names = [
            n
            for n, p in maps.items()
            if p.valid and classes.get(n, "identity") == "identity" and n in decs
        ]
        lo, hi, owner = [torch.zeros(0, dtype=torch.int64)] * 3
        for j, n in enumerate(names):
            a, b = _intervals(maps[n])
            lo, hi = torch.cat([lo, a]), torch.cat([hi, b])
            owner = torch.cat([owner, torch.full_like(a, j)])

        def holders(i: int) -> list[str]:
            hit = owner[(lo <= i) & (i < hi)].unique().tolist()
            return sorted(names[j] for j in hit)

        views: dict[str, dict] = {}
        for group in orphans:
            rep = group[0]
            members = [m for m in group if classes.get(m) == "changed"]
            if not members or members[0] != rep:
                continue
            fin = self.final.pop(rep)
            ids = _final_ids(rep, fin, passes)
            view = None
            for src in holders(int(ids[0])) if ids is not None else ():
                idx = gather_of(maps[src].ids(), ids)
                view = factor_view(idx) if idx is not None else None
                if view is not None:
                    view["src"] = src
                    break
            if view is None:
                log(f"{rep}: no loader parameter holds it as one strided view")
                continue
            views[rep] = view
            for m in members[1:]:
                fm = self.final.pop(m, {})
                first = _first_id(fm, passes)
                for src in holders(first) if first is not None else ():
                    if self._check(decs[src], fm, view, passes):
                        views[m] = {**view, "src": src}
                        break
                else:
                    log(f"{m}: does not move like {rep}")
        return views

    @staticmethod
    def _final_numel(final: dict) -> int | None:
        for v in final.values():
            return int(v.n) if isinstance(v, _Packed) else int(v.numel())
        return None

    @staticmethod
    def _derive(dec: _ParamDecoder, final: dict, passes) -> torch.Tensor | None:
        """``perm`` with ``final[i] == loader[perm[i]]`` over the written elements and
        ``-1`` where neither stage wrote (padding), or None."""
        loader, lw = dec.assemble(passes)
        moved, fw = dec.assemble(passes, final)
        if lw is None and fw is None:
            return permutation_of(loader, moved)
        lpos = torch.nonzero(lw if lw is not None else loader >= 0).squeeze(1)
        fpos = torch.nonzero(fw if fw is not None else moved >= 0).squeeze(1)
        sub = permutation_of(loader[lpos], moved[fpos])
        if sub is None:
            return None
        perm = torch.full_like(loader, -1)
        perm[fpos] = lpos[sub]
        return perm

    @staticmethod
    def _check(dec: _ParamDecoder, final: dict, view: dict, passes) -> bool:
        """Whether every byte of ``dec``'s final stage is its loader stage moved by
        ``view``, on every pass. A pass missing from ``final`` was unchanged. With a
        padded view only the written elements are compared, and the written masks
        (the ones pass) must move by ``view`` too."""
        keep = None
        if view.get("padded"):
            ones = dec.obs[None].bytes()
            keep = (final[None].bytes() if None in final else ones) == 1
            if not torch.equal(apply_view(view, ones == 1), keep):
                return False
        for k in passes:
            loader = dec.obs[k].bytes()
            want = final[k].bytes() if k in final else loader
            got = apply_view(view, loader)
            if keep is not None:
                got, want = got[keep], want[keep]
            if not torch.equal(got, want):
                return False
        return True


def _final_ids(
    name: str, final: Mapping[int | None, torch.Tensor], passes: list[int | None]
) -> torch.Tensor | None:
    """Ids from one parameter's full final bytes on every pass, or None if a pass is
    missing or an element is unwritten."""
    if any(k not in final for k in passes):
        return None
    dec = _ParamDecoder(name, (final[None].numel(),), "uint8", 0)
    for k in passes:
        dec.record(k, final[k])
    ids, written = dec.assemble(passes)
    return ids if written is None else None


def _first_id(
    final: Mapping[int | None, _Packed], passes: list[int | None]
) -> int | None:
    """The id of a parameter's first element from its packed final bytes, or None if
    a pass is missing or the element is unwritten."""
    if any(k not in final for k in passes) or not final[None].n:
        return None
    at = torch.zeros(1, dtype=torch.int64)
    if int(final[None].at(at)[0]) != 1:
        return None
    return sum(int(final[k].at(at)[0]) << (8 * k) for k in passes if k is not None)


def capture(
    index: CheckpointIndex,
    run_pass: Callable[[int | None], ReadBack],
    decode_stages: tuple[str, ...] = ("loader",),
    compare: tuple[str, str] | None = None,
    limit: int = DEFAULT_RUN_LIMIT,
    log: Callable[[str], None] = print,
) -> tuple[dict[str, SourceMap], dict[str, str]]:
    """Run every id pass through a side's loader and decode its parameters.

    Each pass is only recorded. After the last pass every parameter's bytes are
    assembled into ids and segmented once.

    Args:
        index: The checkpoint.
        run_pass: Loads pass ``k`` (``None`` = the ones pass) with the side's own
            code and returns ``{stage: {param_name: tensor}}``, e.g. the vLLM
            parameters after ``load_weights`` (``"loader"``) and after
            post-processing (``"final"``).
        decode_stages: Stages to decode into maps.
        compare: ``(a, b)``: classify each parameter by comparing stage ``b``'s
            bytes with stage ``a``'s on every pass.
        limit: Runs per parameter above which its ids are kept raw.

    Returns:
        ``({stage: SourceMap}, {param: class})``, class one of ``identity``
        (b equals a), ``view`` (b is a moved by one strided view, stored
        in ``maps[a].meta["views"][param]``; see ``apply_view``; a parameter
        stage a lacks is a view of the one its ``src`` names),
        ``changed`` (b holds valid ids but differs some other way) or
        ``computed`` (b's values are not ids).
    """
    import time

    decoders: dict[str, dict[str, _ParamDecoder]] = {s: {} for s in decode_stages}
    classes: dict[str, str] = {}
    moved = _Views()
    passes: list[int | None] = [None, *range(index.passes)]
    for k in passes:
        t0 = time.time()
        readback = run_pass(k)
        for stage in decode_stages:
            decs = decoders[stage]
            for name, t in readback[stage].items():
                dec = decs.get(name)
                if dec is None:
                    dec = decs[name] = _ParamDecoder(
                        name, tuple(t.shape), str(t.dtype).removeprefix("torch."), limit
                    )
                b = _as_bytes(t, ones=k is None)
                if b is None:
                    dec.map.valid = False
                else:
                    dec.record(k, b)
        if compare is not None:
            a, bstage = compare
            for name, tb in readback[bstage].items():
                ta = readback[a].get(name)
                prev = classes.get(name, "identity")
                if prev == "computed":
                    continue
                same = (
                    ta is not None
                    and ta.shape == tb.shape
                    and ta.dtype == tb.dtype
                    and torch.equal(ta, tb)
                )
                a_dec = decoders.get(a, {}).get(name)
                if same and a_dec is not None and a_dec.map.valid:
                    # Byte-equal to a stage that just passed the check: valid too.
                    classes[name] = prev
                    continue
                fb = _as_bytes(tb, ones=k is None)
                if fb is None:
                    classes[name] = "computed"
                elif not same:
                    classes[name] = "changed"
                    moved.record(name, k, fb, tb)
                else:
                    classes[name] = prev
        del readback
        log(f"pass {'ones' if k is None else k}: {time.time() - t0:.1f}s")
    views: dict[str, dict] = {}
    resolving = compare is not None and compare[0] in decoders
    if resolving:
        t0 = time.time()
        views = moved.resolve(decoders[compare[0]], classes, passes, log)
        for name in views:
            classes[name] = "view"
        log(f"views: {len(views)} in {time.time() - t0:.1f}s")
    # Views from other parameters look ids up in finished maps and check against the
    # recorded passes, so those stay until then.
    keep = resolving and moved.has_orphans(decoders[compare[0]])
    bits = 8 * index.passes
    maps = {}
    for stage, decs in decoders.items():
        t0 = time.time()
        params = {n: d.finish(passes, bits, keep=keep) for n, d in decs.items()}
        meta = {
            "checkpoint": index.fingerprint(),
            "elements": index.total,
            "passes": index.passes,
            "stage": stage,
        }
        if compare is not None and stage == compare[0]:
            meta["views"] = views
        maps[stage] = SourceMap(params, meta)
        log(f"{stage} finish: {time.time() - t0:.1f}s")
    if keep:
        t0 = time.time()
        a = compare[0]
        derived = moved.resolve_from_others(
            decoders[a], maps[a].params, classes, passes, log
        )
        for name in derived:
            classes[name] = "view"
        views.update(derived)
        for decs in decoders.values():
            for d in decs.values():
                d.clear()
        log(f"views from other parameters: {len(derived)} in {time.time() - t0:.1f}s")
    return maps, classes
