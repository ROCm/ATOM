# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2025 ATOM Project Contributors

"""Reading checkpoint tensors off disk.

Split out of `loader.py`, which imports AITER at module level: the CPU unit
suite has no AITER build, and the shard-skipping logic here is worth covering
against real files.
"""

import atexit
import concurrent.futures
import itertools
import logging
import os
import threading
import time
from collections.abc import Callable, Generator

import safetensors
import safetensors.torch
import torch
from tqdm import tqdm

from atom.model_loader.weight_utils import (
    SafetensorsShards,
    download_weights_from_hf,
    safetensors_header,
)
from atom.utils import envs

logger = logging.getLogger("atom")

# safetensors<=0.7.0 ships a Python `_TYPES` dict missing the `F8_E8M0`
# (MX scale) entry, even though both torch and the safetensors-rust binary
# support it. The mmap'd `safe_open` path goes through Rust and works, but
# the `ATOM_DISABLE_MMAP=true` reader maps dtypes through `_TYPES` and would
# raise `KeyError: 'F8_E8M0'` on DeepSeek-V4-Pro shards. Register the
# missing dtype string so both paths behave identically.
if "F8_E8M0" not in safetensors.torch._TYPES and hasattr(torch, "float8_e8m0fnu"):
    safetensors.torch._TYPES["F8_E8M0"] = torch.float8_e8m0fnu


def _read_header(st_file: str) -> tuple[dict, int] | None:
    """A safetensors file's header and the file offset its data starts at.

    The header is a little-endian u64 byte count followed by that much JSON, so
    this costs one small read and never touches the tensor data
    (`safetensors_header`).

    Returns None if the header cannot be read, so the caller falls back to the
    real reader and that produces the real diagnostic -- a truncated or corrupt
    file should not be reported as a JSON error from a fast path.
    """
    try:
        header_len, header = safetensors_header(st_file)
    except (OSError, ValueError):
        return None
    header.pop("__metadata__", None)
    return header, 8 + header_len


def _shard_tensor_names(st_file: str) -> list[str] | None:
    """Tensor names in a safetensors file, from its header alone."""
    parsed = _read_header(st_file)
    return None if parsed is None else list(parsed[0])


def tensor_table(model_dir: str) -> dict[str, tuple]:
    """{tensor name: (dtype, shape)} of the checkpoint in a directory, from
    its shards' headers alone. Raises where that cannot be told."""
    if not os.path.isdir(model_dir):
        raise RuntimeError(f"{model_dir} is not a directory")
    table = {}
    for st_file in sorted(_weight_files(model_dir)):
        parsed = _read_header(st_file)
        if parsed is None:
            raise RuntimeError(f"the header of {st_file} cannot be read")
        for name, meta in parsed[0].items():
            table[name] = (meta["dtype"], tuple(meta["shape"]))
    return table


def has_safetensors(model_dir: str) -> bool:
    """Whether *model_dir* is a directory holding a shard `tensor_table` reads.
    Lists the directory and reads its shard index, if any, to pick the shards
    as `tensor_table` does; reads no shard header. A path that is not a
    directory is not looked up on the hub."""
    return os.path.isdir(model_dir) and bool(_weight_files(model_dir))


def _read_shard(
    st_file: str, wants: Callable[[str], bool] | None
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """The wanted tensors of a shard, read with `read()` rather than mmap.

    One `readinto` of the byte span the wanted tensors cover, into a tensor
    that every result is a view of. `safetensors.torch.load(f.read())` copies
    twice -- into `bytes`, then out of it per tensor. DeepSeek-V4.1-Flash,
    TP=4, cold, prefetching: 169-207s with that, 84-86s with this.
    """
    parsed = _read_header(st_file)
    if parsed is None:
        with open(st_file, "rb") as f:
            for name, tensor in safetensors.torch.load(f.read()).items():
                if wants is None or wants(name):
                    yield name, tensor
        return
    header, data_start = parsed
    entries = [(n, m) for n, m in header.items() if wants is None or wants(n)]
    if not entries:
        return
    # Start the span on an aligned offset, so a tensor's offset in the buffer
    # keeps the alignment it has in the data section.
    lo = min(m["data_offsets"][0] for _, m in entries) & ~63
    hi = max(m["data_offsets"][1] for _, m in entries)
    buf = torch.empty(hi - lo, dtype=torch.uint8)
    view = memoryview(buf.numpy())
    with open(st_file, "rb", buffering=0) as f:
        f.seek(data_start + lo)
        done = 0
        while done < len(view):
            n = f.readinto(view[done:])
            if not n:
                raise OSError(f"{st_file}: truncated at byte {data_start + lo + done}")
            done += n
    for name, meta in entries:
        start, end = meta["data_offsets"]
        dtype = safetensors.torch._TYPES[meta["dtype"]]
        raw = buf[start - lo : end - lo]
        # safetensors' writer orders tensors so each is aligned; another
        # writer need not, and `view(dtype)` rejects a misaligned offset.
        if (start - lo) % dtype.itemsize:
            raw = raw.clone()
        yield name, raw.view(dtype).reshape(meta["shape"])


def _node_local_rank() -> tuple[int, int]:
    """This process's rank and world size *within its node*.

    Page cache is per node, so a prefetch split has to be node-local: splitting
    by global rank would hand each node only 1/world of the shards and leave
    the rest of that node's checkpoint to be faulted in on demand.

    Falls back to ``(0, 1)`` -- every rank prefetches everything -- whenever the
    node layout cannot be established. That errs the safe way: duplicate reads
    are absorbed by the shared page cache, whereas over-estimating the node
    count would silently leave part of the checkpoint unprefetched.
    """
    env_rank, env_size = os.environ.get("LOCAL_RANK"), os.environ.get(
        "LOCAL_WORLD_SIZE"
    )
    if env_rank is not None and env_size is not None:
        try:
            return int(env_rank), max(1, int(env_size))
        except ValueError:
            pass
    if not torch.distributed.is_initialized():
        return 0, 1
    world = torch.distributed.get_world_size()
    try:
        visible = torch.cuda.device_count()
    except Exception:  # noqa: BLE001
        visible = 0
    if visible and world <= visible:
        # Every rank fits on this node's GPUs, so global rank is node-local.
        return torch.distributed.get_rank(), world
    return 0, 1


# Set when prefetching is no longer useful -- the load finished, or the process
# is exiting. `ThreadPoolExecutor`'s workers are not daemon threads and are
# joined by `concurrent.futures`' own atexit hook, so the `daemon=True` on the
# thread below cannot by itself keep a failed load from blocking process exit
# behind an in-flight multi-GB read. The read loop has to bail out on its own.
_prefetch_stop = threading.Event()

# Registered after `concurrent.futures.thread` imported (and registered
# `_python_exit`), so LIFO ordering runs this first and the reads are already
# unwinding by the time the executor is joined.
atexit.register(_prefetch_stop.set)


def _read_whole_file(path: str, block_size: int) -> None:
    """Read `path` sequentially so the kernel caches it, discarding the data.

    Abandons the file as soon as `_prefetch_stop` is set: the pages read so far
    stay cached, and warming the rest is worthless once nobody is loading.
    """
    with open(path, "rb") as f:
        while not _prefetch_stop.is_set() and f.read(block_size):
            pass


def _start_prefetch(
    files: list[str], num_threads: int, block_size: int
) -> threading.Thread | None:
    """Warm the page cache for this rank's share of `files`, in the background
    (the thread that does, None if it has none).

    A plain sequential ``read()`` rather than ``posix_fadvise(WILLNEED)``:
    WILLNEED is a hint the kernel may drop, and for a 350 GiB checkpoint it
    drops most of it, leaving the real work to demand faults through the mmap.
    Measured on a local NVMe here, that fault pattern sustains 3.2 GB/s while
    the device does 6.9 GB/s and even a *single* sequential reader reaches
    6.06 GB/s -- so the gap is the access pattern, not queue depth, and a
    sequential reader is exactly what closes it.

    Detached on purpose: loading starts immediately and rides whatever is
    already cached instead of waiting for the whole checkpoint.
    """
    rank, local_world = _node_local_rank()
    mine = files[rank::local_world]
    if not mine:
        return None
    # A thread count of zero is the obvious way to try to switch this off, and
    # `ThreadPoolExecutor` rejects it -- from inside the detached thread below,
    # where it would surface only as a bare traceback. `ATOM_LOADER_PREFETCH`
    # is the documented off switch; treat 0 as "as few as possible" instead.
    num_threads = max(1, num_threads)
    _prefetch_stop.clear()

    def _run() -> None:
        started = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as pool:
            remaining = iter(mine)
            pending = {
                pool.submit(_read_whole_file, p, block_size)
                for p in itertools.islice(remaining, num_threads)
            }
            # Bounded window: the point is to stay ahead of the loader, not to
            # queue every shard at once and compete with it for bandwidth.
            while pending:
                done, pending = concurrent.futures.wait(
                    pending, return_when=concurrent.futures.FIRST_COMPLETED
                )
                for fut in done:
                    try:
                        fut.result()
                    except OSError as e:
                        # A prefetch failure costs speed, never correctness:
                        # the loader still reads the shard itself.
                        logger.debug("Prefetch failed: %s", e)
                    nxt = next(remaining, None)
                    if nxt is not None and not _prefetch_stop.is_set():
                        pending.add(pool.submit(_read_whole_file, nxt, block_size))
        logger.info(
            "Checkpoint prefetch finished: %d/%d shards in %.1fs",
            len(mine),
            len(files),
            time.perf_counter() - started,
        )

    logger.info(
        "Prefetching %d/%d shards into page cache in the background "
        "(node-local rank %d of %d, %d threads, %d MiB blocks)",
        len(mine),
        len(files),
        rank,
        local_world,
        num_threads,
        block_size // (1024 * 1024),
    )
    thread = threading.Thread(target=_run, name="ckpt-prefetch", daemon=True)
    thread.start()
    return thread


def _shards_worth_reading(
    files: list[str],
    wants: Callable[[str], bool] | None,
    names: dict[str, list[str] | None] | None = None,
) -> list[str]:
    """Drop shards holding nothing the caller wants, by header alone
    (``names``: each shard's tensor names, where they are read already).

    A drafter load reads the target's checkpoint to pick out the MTP block --
    typically one shard out of dozens -- so this is what keeps both the loader
    and the prefetcher off the other 98%.

    A shard whose header cannot be read is kept: the real reader should produce
    the real diagnostic, not a fast path whose only job is to skip files.
    """
    if wants is None:
        return files
    kept = []
    for st_file in files:
        held = _shard_tensor_names(st_file) if names is None else names[st_file]
        if held is None or any(map(wants, held)):
            kept.append(st_file)
    return kept


def _weight_files(model_name_or_path: str) -> list[str]:
    """The checkpoint's safetensors files (a hub id is downloaded first), as
    `SafetensorsShards` has them: the shards its index names, else the ones
    its directory lists, by name. A checkpoint with an index is not listed, so
    its load does not depend on a listing; one without raises `OSError` where
    its directory cannot be listed: a rank that takes a failed listing for an
    empty one loads nothing and serves on the values its parameters were made
    with."""
    path = (
        model_name_or_path
        if os.path.isdir(model_name_or_path)
        else download_weights_from_hf(
            model_name_or_path, None, ["*.safetensors"], ignore_patterns=["original/*"]
        )
    )
    return [os.path.join(path, shard) for shard in SafetensorsShards(path).shards]


def safetensors_weights_iterator(
    model_name_or_path: str,
    disable_mmap: bool = False,
    wants: Callable[[str], bool] | None = None,
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Iterate over the weights in the model safetensor files.

    `wants` lets the caller reject a tensor by name before it is materialized.
    Without it every tensor of every shard is built and then thrown away by the
    caller -- which is what a drafter load does, since it reads the target's
    checkpoint to pick out the MTP block and discards the other ~98%.
    """
    logger.info(f"disable_mmap: {disable_mmap}")
    hf_weights_files = _shards_worth_reading(_weight_files(model_name_or_path), wants)
    enable_tqdm = (
        not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
    )

    # The prefetcher and the WILLNEED hint do the same job, and doing both is
    # worse than either: the hint asks the kernel to read-ahead 350 GiB of
    # random-ish ranges while the prefetcher is streaming the same files
    # sequentially, so they compete for the same device.
    #
    # Prefetching serves the whole-file reads of `disable_mmap` as well: they
    # go through the same page cache, and without it every rank streams every
    # shard itself, one shard at a time. DeepSeek-V4.1-Flash, TP=4, cold, on a
    # local NVMe: 282-315s without it, 169-207s with it.
    prefetching = envs.ATOM_LOADER_PREFETCH
    if prefetching:
        # Sorted, and read in the same order below: the ranks must agree
        # exactly or the stride partition leaves shards unclaimed
        # (`_weight_files` hands the shards by name; the order is fixed here,
        # where it matters). Reading in that same order also keeps the loader
        # trailing the prefetchers instead of racing ahead of them.
        hf_weights_files = sorted(hf_weights_files)
        _start_prefetch(
            hf_weights_files,
            envs.ATOM_LOADER_PREFETCH_THREADS,
            envs.ATOM_LOADER_PREFETCH_BLOCK_MB * 1024 * 1024,
        )

    iters = tqdm(
        hf_weights_files,
        desc=f"Loading safetensors shards[{model_name_or_path}]",
        disable=not enable_tqdm,
    )
    try:
        yield from _iter_shards(iters, disable_mmap, prefetching, wants)
    finally:
        # Whether the caller drained this or abandoned it, nothing is going to
        # read these files again, so stop warming the cache for them. Without
        # this a load that raises leaves the prefetcher streaming the rest of
        # the checkpoint and the process cannot exit until it finishes.
        _prefetch_stop.set()


def read_ahead(model_name_or_path: str) -> None:
    """Read this rank's share of the checkpoint's files once, before
    returning (`ATOM_LOADER_PREFETCH`): the page cache has them for a load
    whose reads must not wait for the disk."""
    if not envs.ATOM_LOADER_PREFETCH:
        return
    reading = _start_prefetch(
        sorted(_weight_files(model_name_or_path)),
        envs.ATOM_LOADER_PREFETCH_THREADS,
        envs.ATOM_LOADER_PREFETCH_BLOCK_MB * 1024 * 1024,
    )
    if reading is not None:
        reading.join()


def indexed_weights_iterator(model_name_or_path: str):
    """A weights iterator for a load that reads one checkpoint in several
    passes (`loader.load_model`'s ``units``): which shard holds which tensors
    is read here, once, so a pass opens only the shards it reads. Raises
    if the checkpoint has no weight file."""
    files = sorted(_weight_files(model_name_or_path))
    if not files:
        raise RuntimeError(f"no weights (*.safetensors) are at {model_name_or_path}")
    names = {f: _shard_tensor_names(f) for f in files}

    def weights(_path, disable_mmap, wants):
        kept = _shards_worth_reading(files, wants, names)
        yield from _iter_shards(kept, disable_mmap, False, wants)

    return weights


def _iter_shards(
    iters, disable_mmap: bool, prefetching: bool, wants: Callable[[str], bool] | None
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Yield every wanted tensor of each shard, in the order given."""
    for st_file in iters:
        # Advise kernel for sequential read-ahead (mmap optimization)
        if (
            not prefetching
            and envs.ATOM_LOADER_FADVISE
            and not disable_mmap
            and hasattr(os, "posix_fadvise")
        ):
            try:
                fd = os.open(st_file, os.O_RDONLY)
                file_size = os.fstat(fd).st_size
                os.posix_fadvise(
                    fd,
                    0,
                    file_size,
                    os.POSIX_FADV_SEQUENTIAL | os.POSIX_FADV_WILLNEED,
                )
                os.close(fd)
            except OSError:
                pass

        if disable_mmap:
            yield from _read_shard(st_file, wants)
        else:
            with safetensors.safe_open(st_file, framework="pt", device="cpu") as f:
                # `.keys()` is not redundant here: `safe_open` is a Rust object
                # with no `__iter__`, so iterating it directly raises TypeError.
                for name in f.keys():  # noqa: SIM118
                    if wants is None or wants(name):
                        yield name, f.get_tensor(name)
