# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Writes vllm_store_keys.jsonl: the object keys vLLM's Mooncake Store connector gives the
blocks of given prompts, and the hashes its KV events carry of them, by vLLM's own code.

    python -I -B gen_vllm_store_keys.py <vllm source dir> vllm_store_keys.jsonl      (python with cbor2 and numpy)

<vllm source dir> is the `vllm` package directory of the engine's image (the fixture in the
tree is of vllm/vllm-openai-rocm:deepseek-v41-flash-8a13616). The package is not imported,
which would need torch: the definitions below are executed from its source as it stands.
  - utils/hashing.py, whole: `sha256` (pickle) and `sha256_cbor` (cbor2, canonical);
  - v1/token_buffer.py, whole: the `TokenBuffer` a request keeps its ids in;
  - v1/core/kv_cache_utils.py: `init_none_hash` (the chain's start, from PYTHONHASHSEED or
    vLLM's default seed), `get_request_block_hasher` (which hash blocks a request has, each
    with its lookahead tokens), `hash_block_tokens`, `maybe_convert_block_hash` (the 64 bits
    an event carries);
  - distributed/kv_transfer/kv_connector/v1/mooncake_store/layout.py: `KeyMetadata`,
    `PoolKey`, `RankLocalStoreLayout` (the key of a hash at a rank);
  - .../mooncake_store/data.py: `ChunkedTokenDatabase.process_tokens` (the hash that keys
    each stored chunk).
The request is a stand-in with what the hasher reads of a text request: its ids, and no
LoRA, media, cache salt or prompt embeddings.

The vectors are of that one revision (vLLM commit 8a13616). The connector of another can key
otherwise: vLLM 0b3ba88, the default VLLM_COMMIT of docker/Dockerfile, keys a stored block
longer than a hash block by its hash blocks' hashes concatenated, not by the last, and keeps
the connector in other files (mooncake/store/data.py, no layout.py), which the reads above
would have to follow before this script writes that revision's vectors.
"""

import ast
import dataclasses
import hashlib
import importlib.abc
import importlib.util
import json
import os
import sys
import types
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any, NamedTuple, NewType, cast, overload

sys.dont_write_bytecode = True
src, out = sys.argv[1], sys.argv[2]
STORE = f"{src}/distributed/kv_transfer/kv_connector/v1/mooncake_store"


def load(name, path, fakes=()):
    for mod_name, attrs in fakes:
        mod = types.ModuleType(mod_name)
        mod.__dict__.update(attrs)
        sys.modules[mod_name] = mod
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def defs(path, names):
    """The source of the named top-level definitions of `path`, in file order."""
    with open(path) as f:
        text = f.read()
    picked, found = [], set()
    for node in ast.parse(text).body:
        name = getattr(node, "name", None)
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
        if name in names:
            first = min(
                [node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])]
            )
            picked.append("\n".join(text.splitlines()[first - 1 : node.end_lineno]))
            found.add(name)
    assert found == set(names), (path, set(names) - found)
    return "\n\n".join(picked)


class Excerpt(importlib.abc.InspectLoader):
    """Loads the named top-level definitions of a file as the source of a module."""

    def __init__(self, path, names):
        self.path, self.names = path, names

    def is_package(self, fullname):
        return False

    def get_source(self, fullname):
        return defs(self.path, self.names)


def excerpt(name, path, names, scope):
    """The namespace of a module made of the named definitions of `path`, which find
    `scope` in it."""
    spec = importlib.util.spec_from_loader(name, Excerpt(path, names))
    mod = importlib.util.module_from_spec(spec)
    vars(mod).update(scope)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return vars(mod)


hashing = load("vllm_hashing", f"{src}/utils/hashing.py")
as_list = lambda x: x if isinstance(x, list) else list(x)
token_buffer = load(
    "vllm_token_buffer",
    f"{src}/v1/token_buffer.py",
    fakes=[
        ("vllm", {}),
        ("vllm.utils", {}),
        ("vllm.utils.collection_utils", {"as_list": as_list}),
    ],
)
TokenBuffer, token_slice = token_buffer.TokenBuffer, token_buffer.token_slice


class ConstantList:  # vllm/v1/utils.py
    def __init__(self, x):
        self._x = x

    def __getitem__(self, item):
        return self._x[item]

    def __len__(self):
        return len(self._x)


class Request:  # what get_request_block_hasher reads of a text request (vllm/v1/request.py)
    def __init__(self, tokens):
        self._all_token_ids = TokenBuffer(tokens)
        self.all_token_ids = ConstantList(self._all_token_ids)
        self.block_hashes = []
        self.mm_features = []
        self.lora_request = None
        self.cache_salt = None
        self.prompt_embeds = None
        self._prompt_embeds_per_block_hashes = {}

    @property
    def num_tokens(self):
        return len(self._all_token_ids)


class _Envs:
    VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES = True  # vLLM's default


class _Logger:
    def warning(self, *a, **k):
        pass

    warning_once = info_once = warning


BlockHash = NewType("BlockHash", bytes)
# What vLLM reads of `os` for the chain's start: PYTHONHASHSEED, which each case sets here
# and not in this process's environment, and random bytes where it draws its own seed.
seed_env = {}
scope = {
    "Any": Any,
    "Callable": Callable,
    "Sequence": Sequence,
    "Iterable": Iterable,
    "Iterator": Iterator,
    "overload": overload,
    "cast": cast,
    "os": types.SimpleNamespace(getenv=seed_env.get, urandom=os.urandom),
    "hashlib": hashlib,
    "BlockHash": BlockHash,
    "ExternalBlockHash": Any,
    "Request": Request,
    "envs": _Envs,
    "logger": _Logger(),
    "token_slice": token_slice,
    "xxhash": hashing.xxhash,
    "xxhash_cbor": hashing.xxhash_cbor,
    "get_mm_features_in_window": None,
    "tensor_data": None,
}
kv_cache_utils = excerpt(
    "vllm_kv_cache_utils",
    f"{src}/v1/core/kv_cache_utils.py",
    {
        "DEFAULT_NONE_HASH_SEED",
        "_NON_CRYPTO_HASH_FUNCTIONS",
        "_NONE_HASH_SEED",
        "resolve_none_hash_seed",
        "init_none_hash",
        "maybe_convert_block_hash",
        "_gen_mm_extra_hash_keys",
        "_gen_lora_extra_hash_keys",
        "_gen_prompt_embeds_extra_hash_keys",
        "generate_block_hash_extra_keys",
        "hash_block_tokens",
        "get_request_block_hasher",
        "generate_lookahead_block_hash_extra_keys",
        "BlockHashListWithBlockSize",
    },
    scope,
)
scope = {
    "dataclass": dataclasses.dataclass,
    "Sequence": Sequence,
    "Iterable": Iterable,
    "BlockHash": BlockHash,
    "torch": types.SimpleNamespace(Tensor=object),
    "np": None,
}
names = {
    "KeyMetadata",
    "PoolKey",
    "StoreShardId",
    "RankNamespace",
    "StoreLayout",
    "RankLocalStoreLayout",
}
layout = excerpt("vllm_store_layout", f"{STORE}/layout.py", names, scope)
KeyMetadata, PoolKey = layout["KeyMetadata"], layout["PoolKey"]
scope = {
    "Sequence": Sequence,
    "Iterable": Iterable,
    "cast": cast,
    "NamedTuple": NamedTuple,
    "BlockHash": BlockHash,
    "BlockHashListWithBlockSize": kv_cache_utils["BlockHashListWithBlockSize"],
    "KeyMetadata": KeyMetadata,
    "StoreLayout": layout["StoreLayout"],
    "RankLocalStoreLayout": layout["RankLocalStoreLayout"],
    "cdiv": lambda a, b: -(a // -b),
}
data = excerpt(
    "vllm_store_data",
    f"{STORE}/data.py",
    {
        "_CompactChunkHashList",
        "chunk_hashes_for_block_size",
        "ChunkedTokenDatabase",
    },
    scope,
)
ChunkedTokenDatabase = data["ChunkedTokenDatabase"]


def case(
    name,
    hash_algo,
    python_hash_seed,
    hash_block_size,
    block_size,
    num_lookahead_tokens,
    tokens,
    group=0,
    cache_prefix="",
):
    """One prompt's keys and event hashes, as an engine with these settings gives them."""
    hash_fn = hashing.get_hash_fn_by_name(hash_algo)
    seed_env.clear()
    if python_hash_seed is not None:
        seed_env["PYTHONHASHSEED"] = python_hash_seed
    # the chain's start, as the engine sets it
    kv_cache_utils["init_none_hash"](hash_fn)
    request = Request(tokens)
    hasher = kv_cache_utils["get_request_block_hasher"]
    hashes = hasher(hash_block_size, hash_fn, num_lookahead_tokens)(request)
    meta = KeyMetadata(
        model_name="DeepSeek-V4.1-Flash",
        tp_rank=0,
        pcp_rank=0,
        dcp_rank=0,
        pp_rank=0,
        group_id=group,
        cache_prefix=cache_prefix,
    )
    db = ChunkedTokenDatabase(meta, block_size, hash_block_size=hash_block_size)
    # as the connector's sender: the whole chunks the hashes cover
    stored = len(hashes) * hash_block_size // block_size * block_size
    chunks = [h for _start, _end, h in db.process_tokens(stored, hashes)]
    return {
        "name": name,
        "hash_algo": hash_algo,
        "seed": kv_cache_utils["_NONE_HASH_SEED"],
        "hash_block_size": hash_block_size,
        "block_size": block_size,
        "num_lookahead_tokens": num_lookahead_tokens,
        "key_prefix": PoolKey.build_prefix(meta),
        "tokens": tokens,
        "none_hash": kv_cache_utils["NONE_HASH"].hex(),
        "keys": [db.store_layout.key_for(0, h) for h in chunks],
        "event_hashes": [
            str(kv_cache_utils["maybe_convert_block_hash"](h)) for h in chunks
        ],
    }


def prompt(num_tokens, floor=0):
    """ids of one, two and four bytes in either serialisation; with `floor`, of four alone."""
    return [
        floor + ((i * 7919) % 150_000 if i % 3 else i % 251) for i in range(num_tokens)
    ]


cases = []
for hash_algo in ("sha256", "sha256_cbor"):
    for seed in (None, "0"):
        s = f"{hash_algo}/" + ("default-seed" if seed is None else f"seed-{seed}")
        # hash blocks smaller than a stored block, as with a `prefix_match_unit`
        name = f"{s}/hash-8-block-128"
        cases.append(case(name, hash_algo, seed, 8, 128, 0, prompt(300)))
        for num_lookahead_tokens in (1, 2, 5):
            name = f"{s}/hash-8-block-128/lookahead-{num_lookahead_tokens}"
            rule = (hash_algo, seed, 8, 128, num_lookahead_tokens)
            cases.append(case(name, *rule, prompt(300)))
        # a block is hashed once the tokens past it are there: one token short of the second
        # block's lookahead, and with it
        for num_tokens, what in ((2 * 16 + 4, "short"), (2 * 16 + 5, "there")):
            name = f"{s}/block-16/lookahead-5-{what}"
            cases.append(case(name, hash_algo, seed, 16, 16, 5, prompt(num_tokens)))
        cases.append(case(f"{s}/block-16", hash_algo, seed, 16, 16, 0, prompt(53)))
    name = f"{hash_algo}/default-seed/block-2"
    cases.append(case(name, hash_algo, None, 2, 2, 0, prompt(7)))
    # the ids on either side of each width an id is written in, in either serialisation,
    # and the largest an engine's token buffer holds
    widths = [0, 23, 24, 255, 256, 65_535, 65_536, 2**31 - 1] * 2
    name = f"{hash_algo}/default-seed/widths"
    cases.append(case(name, hash_algo, None, 16, 16, 0, widths))
    cases.append(
        case(
            f"{hash_algo}/default-seed/cache-prefix",
            hash_algo,
            None,
            16,
            16,
            0,
            prompt(33),
            3,
            "img-8a13616",
        )
    )
# the largest hash block a rule may have, of the widest ids and the most lookahead tokens: its
# pickle is still one frame of Python's pickler, which opens another past 64 KiB
cases.append(
    case(
        "sha256/seed-0/block-8192/lookahead-64",
        "sha256",
        "0",
        8192,
        8192,
        64,
        prompt(8192 + 64, 65_536),
    )
)
# the two sizes of a tuple no case above pickles: one item, a hash block of one token, and
# four, a block's None with three lookahead tokens, the first past pickle's short tuples
cases.append(case("sha256/default-seed/block-1", "sha256", None, 1, 1, 0, prompt(3)))
name = "sha256/default-seed/block-16/lookahead-3"
cases.append(case(name, "sha256", None, 16, 16, 3, prompt(2 * 16 + 3)))

with open(out, "w") as f:  # one case a line
    f.writelines(json.dumps(c, separators=(",", ":")) + "\n" for c in cases)
print(f"{len(cases)} cases -> {out}")
for c in cases[:1] + cases[-1:]:
    print(
        c["name"],
        len(c["tokens"]),
        "tokens,",
        len(c["keys"]),
        "keys",
        c["keys"][0][-20:],
        c["event_hashes"][0],
    )
