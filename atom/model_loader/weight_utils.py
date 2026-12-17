# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

# This code is adapted from https://github.com/ROCm/vllm/blob/main/vllm/model_executor/model_loader/weight_utils.py

import contextlib
import fnmatch
import functools
import hashlib
import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import filelock
import huggingface_hub.constants
import torch
from huggingface_hub import HfFileSystem, snapshot_download
from torch import nn
from tqdm.auto import tqdm
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME

logger = logging.getLogger(__name__)

# use system-level temp directory for file locks, so that multiple users
# can share the same lock without error.
# lock files in the temp directory will be automatically deleted when the
# system reboots, so users will not complain about annoying lock files
temp_dir = tempfile.gettempdir()


def enable_hf_transfer():
    """automatically activates hf_transfer"""
    if "HF_HUB_ENABLE_HF_TRANSFER" not in os.environ:
        try:
            # enable hf hub transfer if available
            import hf_transfer  # type: ignore # noqa

            huggingface_hub.constants.HF_HUB_ENABLE_HF_TRANSFER = True
        except ImportError:
            pass


enable_hf_transfer()


class DisabledTqdm(tqdm):
    def __init__(self, *args, **kwargs):
        kwargs["disable"] = True
        super().__init__(*args, **kwargs)


def get_lock(model_name_or_path: str | Path, cache_dir: str | None = None):
    lock_dir = cache_dir or temp_dir
    model_name_or_path = str(model_name_or_path)
    os.makedirs(os.path.dirname(lock_dir), exist_ok=True)
    model_name = model_name_or_path.replace("/", "-")
    hash_name = hashlib.sha256(model_name.encode()).hexdigest()
    # add hash to avoid conflict with old users' lock files
    lock_file_name = hash_name + model_name + ".lock"
    # mode 0o666 is required for the filelock to be shared across users
    lock = filelock.FileLock(os.path.join(lock_dir, lock_file_name), mode=0o666)
    return lock


def local_model_dir(model: str) -> str:
    """The directory a model's files are in, whether it was named by id or path.

    `Config.model` is whatever the caller typed. Anything that reaches a file
    by joining onto it needs this first: joining onto a hub id yields
    `org/name/file`, a relative path that does not exist, and its absence reads
    as a missing checkpoint rather than as an unresolved id -- which is how
    `deepseek-ai/DeepSeek-V4.1-Flash/model.safetensors.index.json` reached a
    `FileNotFoundError` in CI.

    Resolution only, never a download: `allow_patterns=[]` asks for no files.
    Most callers run after the weights have loaded, when the snapshot is in the
    hub cache; the weight cache's key is taken before, from what is there so
    far.

    A name that resolves to nothing comes back unchanged, because every caller
    already has an answer for "there is no such directory" and none of them is
    improved by a second one. The strict readers say so themselves --
    `CheckpointReader` refuses a non-directory and names this function -- and
    the probes treat it the way they treat a checkpoint without the file they
    were looking for.
    """
    if not model or os.path.isdir(model):
        return model
    try:
        return snapshot_download(model, local_files_only=True, allow_patterns=[])
    except Exception:  # noqa: BLE001 -- any failure to resolve means "not local"
        return model


# Longest safetensors header accepted (the safetensors library's own limit). A
# length past it is a corrupt or non-safetensors file, not a header to read.
_MAX_SAFETENSORS_HEADER_BYTES = 100_000_000


def safetensors_header(path: str | Path) -> tuple[int, dict[str, Any]]:
    """`(header length, header)` of the safetensors file `path`: the 8-byte
    little-endian length and the JSON object it prefixes, without reading a
    tensor. The header is as stored, ``__metadata__`` entry included.

    Raises `ValueError` when the file cannot hold a header: shorter than the
    length field (an empty shard), a length of 0 or above
    `_MAX_SAFETENSORS_HEADER_BYTES`, fewer header bytes than the length says (a
    truncated shard), or a header that is not a JSON object. `OSError` from
    opening or reading the file passes through.
    """
    with open(path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError(
                f"{path}: {len(raw_len)} bytes, too short for a safetensors header"
            )
        header_len = int.from_bytes(raw_len, "little")
        if not 0 < header_len <= _MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(
                f"{path}: safetensors header length {header_len} is outside "
                f"1..{_MAX_SAFETENSORS_HEADER_BYTES}"
            )
        raw_header = f.read(header_len)
    if len(raw_header) != header_len:
        raise ValueError(
            f"{path}: truncated safetensors header ({len(raw_header)} of "
            f"{header_len} bytes)"
        )
    header = json.loads(raw_header)  # JSONDecodeError is a ValueError
    if isinstance(header, dict):
        return header_len, header
    # A malformed file, refused like the cases above, not a caller type error.
    raise ValueError(f"{path}: safetensors header is not a JSON object")


def safetensors_file_names(directory: str | Path) -> list[str]:
    """The names of the shards in `directory`, in directory order: its
    ``*.safetensors`` entries, less the hidden ones (a copy made on macOS
    leaves an AppleDouble ``._<shard>`` beside each shard, which is no
    safetensors file). Raises `OSError` where the directory cannot be listed.

    Not a glob: `glob.glob` and `Path.glob` both answer a listing that failed
    (an I/O error on a network mount) with no entry, `glob.glob` also with
    the entries it read before the failure, and a checkpoint that lists no
    shard is one with nothing to load. `glob.glob` also takes a ``[``, ``?``
    or ``*`` in the directory's own name for a pattern."""
    with os.scandir(directory) as entries:
        return [
            entry.name
            for entry in entries
            if entry.name.endswith(".safetensors") and not entry.name.startswith(".")
        ]


class SafetensorsShards:
    """The safetensors shards of the local checkpoint in `directory`, and which
    tensor each one holds.

    The readers built on this class (`safetensors_weight_map`,
    `unquantized_layer_keys` and the V4.1 `CheckpointReader`) take their choice
    between the shard index and the shards themselves from it; the generic
    loader decides that separately (`filter_duplicate_safetensors_files`,
    `loading_core.verify_shard_files_present`). `index` is the ``weight_map`` of
    `model.safetensors.index.json`,
    or None when the checkpoint has none (a hub cache populated by a download
    that skipped it). The shards are the ones the index names, else every
    ``*.safetensors`` file of the directory. Each shard header is read at most
    once, and only when asked for: with an index, `weight_map` reads none.
    """

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        index = self.directory / SAFE_WEIGHTS_INDEX_NAME
        self.index: dict[str, str] | None = (
            json.loads(index.read_text())["weight_map"] if index.is_file() else None
        )

    @functools.cached_property
    def shards(self) -> tuple[str, ...]:
        if self.index is not None:
            return tuple(sorted(set(self.index.values())))
        try:
            return tuple(sorted(safetensors_file_names(self.directory)))
        except (FileNotFoundError, NotADirectoryError):
            # No directory there (a hub id nobody resolved) is no shard, which
            # `weight_map` says. One that is there and cannot be listed is
            # not that: its error is the caller's.
            return ()

    @functools.cached_property
    def headers(self) -> dict[str, dict[str, Any]]:
        """Shard file name -> its tensors' header entries. A shard's
        ``__metadata__`` (``{"format": "pt"}`` in a torch-saved shard) names
        no tensor and is left out."""
        headers = {}
        for shard in self.shards:
            _, header = safetensors_header(self.directory / shard)
            header.pop("__metadata__", None)
            headers[shard] = header
        return headers

    @functools.cached_property
    def weight_map(self) -> dict[str, str]:
        """Tensor name -> shard file name: exactly the index's ``weight_map``
        when there is one, else the same map built from the shard headers. A
        name stored in two shards is refused rather than resolved to either.
        A directory with neither an index nor a shard raises
        `FileNotFoundError`, as the missing index did before; shards that hold
        no tensor (only ``__metadata__``) raise `ValueError`, which says so."""
        if self.index is not None:
            return self.index
        weight_map: dict[str, str] = {}
        for shard, header in self.headers.items():
            for name in header:
                if name in weight_map:
                    raise ValueError(
                        f"{name} is stored in both {weight_map[name]} and {shard}"
                    )
                weight_map[name] = shard
        if not self.headers:
            raise FileNotFoundError(
                f"{self.directory} has neither {SAFE_WEIGHTS_INDEX_NAME} nor a "
                "*.safetensors shard"
            )
        if not weight_map:
            raise ValueError(
                f"{self.directory} has no {SAFE_WEIGHTS_INDEX_NAME}, and its "
                f"{len(self.headers)} *.safetensors shard(s) hold no tensors "
                "(only __metadata__)"
            )
        return weight_map


def safetensors_weight_map(model: str | Path) -> dict[str, str]:
    """Tensor name -> shard file name of the checkpoint `model`, named by
    local directory or by hub id (resolved by `local_model_dir`, never
    downloaded): `SafetensorsShards.weight_map`, its shard index, else the map
    its shard headers build.

    This is the one entry point for "which shard holds tensor X": a reader
    that opens the index itself has to remember both the hub-id resolve and
    the index-less snapshot, and the copies that did not are what this
    replaced."""
    return SafetensorsShards(local_model_dir(str(model))).weight_map


# safetensors dtype tags of unquantized storage.
_PLAIN_FLOAT_TAGS = frozenset({"F32", "BF16", "F16"})


def checkpoint_layer_key(name: str) -> str:
    """A tensor's or module's name from `layers.` on (whole outside the layer
    stack), so checkpoint and model prefixes need not agree."""
    at = name.find("layers.")
    return name if at < 0 else name[at:]


@functools.lru_cache(maxsize=4)
def unquantized_layer_keys(model: str) -> frozenset[str]:
    """`checkpoint_layer_key`s of the layers the local checkpoint `model`
    stores unquantized: every `weight*` tensor of the layer is a plain float.
    Read from the shard headers, without loading a tensor. Empty when `model`
    is not a local directory (a hub id not downloaded yet)."""
    model_dir = local_model_dir(model)
    if not model_dir or not os.path.isdir(model_dir):
        return frozenset()
    plain, quantized = set(), set()
    for header in SafetensorsShards(model_dir).headers.values():
        for name, info in header.items():
            stem, _, leaf = name.rpartition(".")
            if not leaf.startswith("weight"):
                continue
            stored_plain = info["dtype"] in _PLAIN_FLOAT_TAGS
            (plain if stored_plain else quantized).add(checkpoint_layer_key(stem))
    # A key some checkpoint layer stores quantized stays quantized: prefixes
    # cut away (e.g. an MTP or vision stack) can make two layers share one.
    return frozenset(plain - quantized)


def download_weights_from_hf(
    model_name_or_path: str,
    cache_dir: str | None,
    allow_patterns: list[str],
    revision: str | None = None,
    ignore_patterns: str | list[str] | None = None,
) -> str:
    """Download model weights from Hugging Face Hub.

    Args:
        model_name_or_path (str): The model name or path.
        cache_dir (Optional[str]): The cache directory to store the model
            weights. If None, will use HF defaults.
        allow_patterns (list[str]): The allowed patterns for the
            weight files. Files matched by any of the patterns will be
            downloaded.
        revision (Optional[str]): The revision of the model.
        ignore_patterns (Optional[Union[str, list[str]]]): The patterns to
            filter out the weight files. Files matched by any of the patterns
            will be ignored.

    Returns:
        str: The path to the downloaded model weights.
    """
    local_only = huggingface_hub.constants.HF_HUB_OFFLINE
    if not local_only:
        # Before we download we look at that is available:
        fs = HfFileSystem()
        file_list = fs.ls(model_name_or_path, detail=False, revision=revision)

        # depending on what is available we download different things
        for pattern in allow_patterns:
            matching = fnmatch.filter(file_list, pattern)
            if len(matching) > 0:
                allow_patterns = [pattern]
                break

    logger.info("Using model weights format %s", allow_patterns)
    # Use file lock to prevent multiple processes from
    # downloading the same model weights at the same time.
    with get_lock(model_name_or_path, cache_dir):
        start_time = time.perf_counter()
        hf_folder = snapshot_download(
            model_name_or_path,
            allow_patterns=allow_patterns,
            ignore_patterns=ignore_patterns,
            cache_dir=cache_dir,
            tqdm_class=DisabledTqdm,
            revision=revision,
            local_files_only=local_only,
        )
        time_taken = time.perf_counter() - start_time
        if time_taken > 0.5:
            logger.info(
                "Time spent downloading weights for %s: %.6f seconds",
                model_name_or_path,
                time_taken,
            )
    return hf_folder


def set_weight_attrs(
    weight: torch.Tensor,
    weight_attrs: dict[str, Any] | None,
):
    """Set attributes on a weight tensor.

    This method is used to set attributes on a weight tensor. This method
    will not overwrite existing attributes.

    Args:
        weight: The weight tensor.
        weight_attrs: A dictionary of attributes to set on the weight tensor.
    """
    if weight_attrs is None:
        return
    for key, value in weight_attrs.items():
        assert not hasattr(weight, key), f"Overwriting existing tensor attribute: {key}"

        # NOTE(woosuk): During weight loading, we often do something like:
        # narrowed_tensor = param.data.narrow(0, offset, len)
        # narrowed_tensor.copy_(real_weight)
        # expecting narrowed_tensor and param.data to share the same storage.
        # However, on TPUs, narrowed_tensor will lazily propagate to the base
        # tensor, which is param.data, leading to the redundant memory usage.
        # This sometimes causes OOM errors during model loading. To avoid this,
        # we sync the param tensor after its weight loader is called.
        # TODO(woosuk): Remove this hack once we have a better solution.
        setattr(weight, key, value)


def filter_duplicate_safetensors_files(
    hf_weights_files: list[str], hf_folder: str, index_file: str
) -> list[str]:
    # model.safetensors.index.json is a mapping from keys in the
    # torch state_dict to safetensors file holding that weight.
    index_file_name = os.path.join(hf_folder, index_file)
    if not os.path.isfile(index_file_name):
        return hf_weights_files

    # Iterate through the weight_map (weight_name: safetensors files)
    # to identify weights that we should use.
    with open(index_file_name) as f:
        weight_map = json.load(f)["weight_map"]
    weight_files_in_index = set()
    for weight_name in weight_map:
        weight_files_in_index.add(os.path.join(hf_folder, weight_map[weight_name]))
    # Filter out any fields that are not found in the index file.
    hf_weights_files = [f for f in hf_weights_files if f in weight_files_in_index]
    return hf_weights_files


def zeroed_like(param: nn.Parameter, device) -> torch.Tensor:
    """Memory of ``param``'s shape and dtype on ``device`` with every byte
    zero, the padding bytes of a packed dtype among them."""
    buf = torch.empty(tuple(param.shape), dtype=param.dtype, device=device)
    buf.view(torch.uint8).zero_()
    return buf


def swap_param(old, new: nn.Parameter, attrs: dict) -> bool:
    """Move ``new``'s data into ``old``, keeping the Parameter object other
    references hold, with attributes ``attrs``. False: it cannot be swapped
    (another type, or extra references to its data)."""
    if type(old) is not nn.Parameter:
        return False
    try:
        torch.utils.swap_tensors(old, new)
    except Exception:  # noqa: BLE001 - the caller installs ``new`` instead
        return False
    old.__dict__.clear()
    old.__dict__.update(attrs)
    return True


@contextlib.contextmanager
def params_on_meta():
    """Build a model with every Parameter on the meta device; buffers are
    built normally. Each Parameter stays the object the constructor holds, so
    attributes set on it later (set_weight_attrs) land."""
    orig = nn.Module.register_parameter

    def register_parameter(self, name, param):
        orig(self, name, param)
        p = self._parameters.get(name)
        if p is None or p.is_meta:
            return
        meta = nn.Parameter(p.detach().to("meta"), requires_grad=p.requires_grad)
        if not swap_param(p, meta, dict(vars(p))):
            meta.__dict__.update(vars(p))
            self._parameters[name] = meta

    nn.Module.register_parameter = register_parameter
    try:
        yield
    finally:
        nn.Module.register_parameter = orig
