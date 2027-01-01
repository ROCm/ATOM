# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Writing trained weights from a rank, and keeping large files out of the page cache.

Nothing here imports AtomRL.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch

PART_BYTES = 4 << 30


def drop_page_cache(path: str | os.PathLike) -> int:
    """Ask the kernel to drop the pages of the files under *path*; returns their number."""
    files = 0
    for d, _, names in os.walk(path):
        for name in names:
            try:
                fd = os.open(os.path.join(d, name), os.O_RDONLY)
            except OSError:
                continue
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
            files += 1
    return files


class PartWriter:
    """Writes named tensors to ``<stem>-<i>.safetensors`` files of about
    ``part_bytes`` in *out_dir*, then an index ``<stem>.json`` {name: [file,
    dtype, shape]}, whose presence says the set is complete."""

    def __init__(
        self, out_dir: Path, stem: str, step: int, part_bytes: int = PART_BYTES
    ) -> None:
        self.out_dir, self.stem, self.part_bytes = out_dir, stem, part_bytes
        self.metadata = {"format": "pt", "step": str(step)}
        self.index: dict[str, list] = {}
        self.bytes = 0
        self._part: dict[str, torch.Tensor] = {}
        self._size = self._files = 0
        out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    def add(self, name: str, tensor: torch.Tensor) -> None:
        if name in self.index or name in self._part:
            raise ValueError(f"{name} is saved twice")
        self._part[name] = tensor.detach().contiguous().cpu().clone()
        self._size += tensor.numel() * tensor.element_size()
        if self._size >= self.part_bytes:
            self._flush()

    def _flush(self) -> None:
        if not self._part:
            return
        name = f"{self.stem}-{self._files:03d}.safetensors"
        save_synced(self._part, self.out_dir / name, self.metadata)
        for k, t in self._part.items():
            self.index[k] = [name, str(t.dtype), list(t.shape)]
        self.bytes += self._size
        self._part, self._size, self._files = {}, 0, self._files + 1

    def close(self) -> None:
        self._flush()
        with open(self.out_dir / f"{self.stem}.json", "w") as f:
            json.dump(self.index, f)


def save_synced(tensors: dict, path: Path, metadata: dict[str, str]) -> None:
    """A safetensors file that is whole when it has its name, written through and
    dropped from the page cache (a full-parameter save is ~0.5 TB a node)."""
    from safetensors.torch import save_file

    tmp = path.with_name(path.name + ".tmp")
    save_file(tensors, tmp, metadata=metadata)
    fd = os.open(tmp, os.O_RDONLY)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    os.replace(tmp, path)
