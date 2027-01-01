# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The weight cache without a GPU: the key, the before/after load diff and
export/import (CPU tensors stand in for device ones); a launch's session, a
rank's decisions and the daemon's socket, with threads or fakes for its rank
processes; stop / load / restore, the write of a checkpoint into held weights
and the EPLB placement. What needs device memory: `gpu.test_weight_cache`."""

import contextlib
import dataclasses
import json
import multiprocessing
import multiprocessing.connection
import os
import pathlib
import pickle
import queue
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import types
import weakref
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter
from conftest import atom_config_double
from torch import nn
from wait_helpers import WAIT_S, wait_until

import atom.model_loader.weight_cache.__main__ as cli
from atom.config import Config, ParallelConfig
from atom.entrypoints.openai import api_server
from atom.model_engine import engine_core_mgr
from atom.model_engine.request import server_abort
from atom.model_loader import weight_utils
from atom.model_loader.weight_cache import client as client_module
from atom.model_loader.weight_cache import (
    export,
    key,
    preload,
    session,
    transport,
    values,
)
from atom.model_loader.weight_dispatch import LOAD_NAMES_ATTR
from atom.utils import envs


def _daemon_module():
    """The daemon's module, against the stand-ins where AITER cannot run."""
    with atom_without_aiter() as load:
        return load("atom.model_loader.weight_cache.daemon")


def _laid_out(monkeypatch, daemon, launch) -> None:
    """Have ``daemon`` lay a `load` out as ``launch(held, model)`` says, for
    a checkpoint whose files are not looked at (`_differs` has its own tests)."""
    monkeypatch.setattr(daemon, "_launch", launch)
    monkeypatch.setattr(daemon, "_differs", lambda *a: [])


# What a daemon started with (`run_daemon`'s ``held``), for a launch without a
# drafter: its Config, as far as a `load` reads it.
_NO_DRAFTER = SimpleNamespace(speculative_config=None)
_HELD = SimpleNamespace(config=_NO_DRAFTER)


def _spec(standalone=False, **more):
    """A launch's drafter as far as the cache asks: inside the model's
    checkpoint, or a checkpoint of its own."""
    return SimpleNamespace(standalone_checkpoint=lambda: standalone, **more)


# --------------------------------------------------------------------------
# Key
# --------------------------------------------------------------------------


def test_checkpoint_rewritten_in_place_changes_the_key(tmp_path):
    def shard(body: bytes):
        header = b'{"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}'
        (tmp_path / "model.safetensors").write_bytes(
            len(header).to_bytes(8, "little") + header + body
        )

    (tmp_path / "config.json").write_text("{}")
    shard(b"\0" * 8 + b"x" * (2 << 20))
    a = key._checkpoint_digest(str(tmp_path))
    assert key._checkpoint_digest(str(tmp_path)) == a
    time.sleep(0.01)
    shard(b"\1" * 8 + b"x" * (2 << 20))  # same names, shapes and size: new weights
    assert key._checkpoint_digest(str(tmp_path)) != a


def test_only_the_files_loading_reads_are_in_the_key(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"\0" * 16)
    a = key._checkpoint_digest(str(tmp_path))
    # What a load writes there (online quantization's info), and what it
    # does not read.
    (tmp_path / "online_quant_info_20261120_000000.json").write_text("{}")
    (tmp_path / "tokenizer.json").write_text("{}")
    (tmp_path / "original").mkdir()
    (tmp_path / "original" / "model.safetensors").write_bytes(b"\1" * 16)
    assert key._checkpoint_digest(str(tmp_path)) == a
    (tmp_path / "model.safetensors.index.json").write_text("{}")
    assert key._checkpoint_digest(str(tmp_path)) != a


def test_a_checkpoint_without_its_weights_is_told_apart_by_its_path(tmp_path):
    # A hub model before its download: two repos' config.json can be the same.
    a, b = tmp_path / "a", tmp_path / "b"
    for d in (a, b):
        d.mkdir()
        (d / "config.json").write_text("{}")
    first = key._checkpoint_digest(str(a))
    assert first != key._checkpoint_digest(str(b))
    (a / "config.json").write_text('{"hidden_size": 8}')  # what is there counts too
    assert key._checkpoint_digest(str(a)) != first
    (a / "config.json").write_text("{}")
    for d in (a, b):
        (d / "model.safetensors").write_bytes(b"\0" * 16)
    assert key._checkpoint_digest(str(a)) == key._checkpoint_digest(str(b))


def _key_config(tmp_path, **settings):
    """A toy launch's config with ``settings`` on it."""
    (tmp_path / "config.json").write_text("{}")
    listed = dict.fromkeys(n for n in key._CONFIG_FIELDS if "." not in n)
    subs: dict = {}  # a sub-config's listed settings, by its name
    for sub, name in (n.split(".") for n in key._CONFIG_FIELDS if "." in n):
        subs.setdefault(sub, {})[name] = False
    return SimpleNamespace(
        **{
            **listed,
            "model": str(tmp_path),
            "hf_config": SimpleNamespace(to_dict=lambda: {"hidden_size": 8}),
            "parallel_config": SimpleNamespace(
                data_parallel_size=1, data_parallel_rank=0
            ),
            "speculative_config": None,
            "quant_config": None,
            "tensor_parallel_size": 1,
            "tp_world_size": 1,
            "pcp_group_size": 1,
            "sequence_parallel_size": 1,
            "enable_dp_attention": False,
            "enable_expert_parallel": False,
            **{sub: SimpleNamespace(**names) for sub, names in subs.items()},
            **settings,
        }
    )


def _key(tmp_path, monkeypatch, **settings):
    return key.compute_key(_key_config(tmp_path, **settings), 0)


def test_the_key_holds_the_listed_settings_only(tmp_path, monkeypatch):
    monkeypatch.delenv("ATOM_MOE_GU_ITLV", raising=False)
    base = _key(tmp_path, monkeypatch, moe_backend="standard", max_model_len=4096)
    # A serving option is not on the list: the same weights.
    same = _key(tmp_path, monkeypatch, moe_backend="standard", max_model_len=8192)
    assert same == base
    diffs = key._diff_key(base, _key(tmp_path, monkeypatch, moe_backend="mega"))
    assert diffs == ["options.moe_backend: daemon=standard client=mega"]
    monkeypatch.setenv("ATOM_MOE_GU_ITLV", "1")
    monkeypatch.setenv("ATOM_LOADER_NUM_THREADS", "8")  # how it loads, not what
    diffs = key._diff_key(base, _key(tmp_path, monkeypatch, moe_backend="standard"))
    assert diffs == ["env.ATOM_MOE_GU_ITLV: daemon=None client=1"]


def test_a_setting_of_a_sub_config_is_in_the_key(tmp_path, monkeypatch):
    # Project-before-merge: loading then keeps a tensor the other way lacks.
    off, on = (
        _key(
            tmp_path,
            monkeypatch,
            dcp_config=SimpleNamespace(
                enable_query_replication=False,
                indexer_dcp_only=False,
                enable_project_before_merge=pbm,
            ),
        )
        for pbm in (False, True)
    )
    name = "options.dcp_config.enable_project_before_merge"
    assert key._diff_key(off, on) == [f"{name}: daemon=False client=True"]


def test_the_path_a_checkpoint_was_named_by_is_not_in_the_key(tmp_path):
    def named(path, size=8):
        said = {"hidden_size": size, "_name_or_path": path, "_commit_hash": None}
        said["text_config"] = {"width": 4, "_name_or_path": path}  # a sub-config's
        hf = SimpleNamespace(to_dict=lambda: said)
        return key.compute_key(_key_config(tmp_path, hf_config=hf), 0)

    # A trailing slash or a link: the same files, so the same checkpoint.
    assert named("/m") == named("/m/")
    assert key._diff_key(named("/m"), named("/m", size=9))


def test_the_daemons_key_names_the_files_it_found_before_loading(tmp_path, monkeypatch):
    config = _key_config(tmp_path)
    shard = tmp_path / "model.safetensors"
    shard.write_bytes(b"\0" * 16)
    before = key.compute_key(config, 0)

    def load(config, build, load):
        shard.write_bytes(b"\1" * 16)  # rewritten under the load
        return SimpleNamespace(model=nn.Linear(1, 1))

    with atom_without_aiter() as load_module:
        daemon = load_module("atom.model_loader.weight_cache.daemon")
        monkeypatch.setattr(daemon, "_load_and_export", load)
        loader = daemon._DaemonLoad(0, False)
        loader(config, None, torch.device("cpu"))
    # No server's files give this key, so none takes these weights for them.
    assert loader.key == before != key.compute_key(config, 0)


def test_placeholders_are_built_and_loaded_under_the_checkpoints_key(
    tmp_path, monkeypatch
):
    # What the rank's own Config says at each step: a model's code asks the
    # process's, not the one it is handed.
    did, own = [], []

    def build(config, model_class, device):
        did.append(("build", own[-1].load_dummy))
        return nn.Linear(1, 1)

    with atom_without_aiter() as load_module:
        daemon = load_module("atom.model_loader.weight_cache.daemon")
        key_of = lambda config, rank: {"dummy": config.load_dummy}
        monkeypatch.setattr(daemon, "compute_key", key_of)
        monkeypatch.setattr(daemon, "build_model", build)

        def loaded(model, config):
            did.append(("load", own[-1].load_dummy))
            model.made = nn.Parameter(torch.zeros(1))  # as processing makes one
            return {"weight"}

        monkeypatch.setattr(daemon, "load_weights", loaded)
        draft = lambda *a: did.append(("draft", own[-1].load_dummy))
        monkeypatch.setattr(daemon, "_build_draft", draft)
        monkeypatch.setattr(daemon, "_load_draft", draft)
        for placeholders, dummy in ((False, "empty"), (True, None)):
            config = _checkpoint_config(tmp_path)
            config.load_dummy, config.speculative_config = dummy, object()
            own.append(config)
            loader = daemon._DaemonLoad(0, placeholders)
            loader(config, None, torch.device("cpu"))
            # A restart finds what a parallel first start's daemon holds.
            assert loader.key == {"dummy": dummy}
            # Placeholders are over every parameter the model is built with:
            # each is said written, so a fill that leaves one fails (`lacks`).
            names = {"weight", "bias"} if placeholders else set()
            assert loader.rec.loaded == {"weight"} | names
    # Any other daemon loads as its launch says (`--load_dummy`), drafter too.
    assert did[:4] == [("build", "empty"), ("load", "empty")] + [("draft", "empty")] * 2
    # A dummy load to what builds the model too, not to the loader alone; its
    # drafter builds and loads as ever: what it loaded decides what it shares.
    assert did[4:] == [("build", "xavier"), ("load", "xavier")] + [("draft", None)] * 2


def test_what_decides_fused_moe_communication_is_in_the_key(tmp_path, monkeypatch):
    off, on = (_key(tmp_path, monkeypatch, enable_tbo=tbo) for tbo in (False, True))
    assert key._diff_key(off, on) == ["options.enable_tbo: daemon=False client=True"]


_CONFIG = {
    "hidden_size": 8,
    "transformers_version": "5.1",
    "torch_dtype": "bfloat16",
    "text_config": {"engram_max_ngram_size": 3, "use_cache": True},
}
_TENSORS = {"embed.weight": ("BF16", (4, 8)), "layers.0.scale": ("F8_E8M0", (8,))}


def _shard(path, tensors: dict) -> None:
    """A safetensors file whose header names ``tensors`` ({name: (dtype,
    shape)}): all of it a `load` looks at before the servers stop."""
    header = json.dumps(
        {
            name: {"dtype": dtype, "shape": list(shape), "data_offsets": [0, 0]}
            for name, (dtype, shape) in tensors.items()
        }
    )
    path.write_bytes(len(header).to_bytes(8, "little") + header.encode())


def _checkpoint_at(root, config=_CONFIG, shards=(_TENSORS,)) -> str:
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir()
    (root / "config.json").write_text(json.dumps(config))
    for i, tensors in enumerate(shards):
        _shard(root / f"model-{i}.safetensors", tensors)
    return str(root)


def _load_of(tmp_path, monkeypatch, model=None, **checkpoint) -> list[str]:
    """What a `load` says of a checkpoint (`_checkpoint_at`; ``model``: the
    path it is asked by), to a daemon that holds one of `_CONFIG` and
    `_TENSORS`."""
    other = _checkpoint_at(tmp_path / "other", **checkpoint)
    # Asked whether they could take other weights once the checkpoint passed.
    server = SimpleNamespace(
        cannot_stop=lambda rewrite=False: ["asked"] * rewrite,
        stopped=False,
        model="org/held",
    )
    keys = [{"checkpoint": "a"}] * 2
    daemon = _daemon_module()
    held = SimpleNamespace(
        config=_NO_DRAFTER, json=key._without_source(_CONFIG), tensors=dict(_TENSORS)
    )
    launch = (None, [(0, None), (1, None)], [{"checkpoint": "b"}] * 2)
    monkeypatch.setattr(daemon, "_launch", lambda held, model: launch)
    # No Config is built from the checkpoint to check it (nor by `_launch`,
    # which has its own test).
    built = lambda *a, **k: pytest.fail("built")
    monkeypatch.setattr(daemon, "prepare_config", built)
    why = daemon._load(held, model or other, server, ["g0", "g1"], keys, [], fill=None)
    # Before any server stops: nothing is written, the held keys stay.
    assert keys[0]["checkpoint"] == "a"
    return why


_TAKEN = ["a server that has the weights cannot take others:", "asked"]


def test_a_load_refuses_a_checkpoint_of_another_config(tmp_path, monkeypatch):
    # The servers keep what they built from their config (an Engram table's
    # hashing, a norm's epsilon): a load brings other values, nothing else.
    text = {"engram_max_ngram_size": 4, "use_cache": True}
    why = _load_of(tmp_path, monkeypatch, config={**_CONFIG, "text_config": text})
    assert "not another checkpoint" in why[0]
    assert "config.json differs in text_config.engram_max_ngram_size: the" in why[-1]
    # A field only one of them has is named too: named, with neither file's
    # value (anyone may ask for a load of any directory).
    why = _load_of(tmp_path, monkeypatch, config={**_CONFIG, "new_knob": "s3cret"})
    assert "config.json differs in new_knob: the" in why[-1]
    assert "s3cret" not in " ".join(why)
    # So is the dtype the model is built in.
    why = _load_of(tmp_path, monkeypatch, config={**_CONFIG, "torch_dtype": "float32"})
    assert "config.json differs in torch_dtype: the" in why[-1]
    assert "float32" not in why[-1] and "bfloat16" not in why[-1]
    # Several, by name.
    more = {**_CONFIG, "torch_dtype": "float32", "hidden_size": 16, "new_knob": 1}
    why = _load_of(tmp_path, monkeypatch, config=more)
    assert "config.json differs in hidden_size, new_knob, torch_dtype: the" in why[-1]


def test_a_load_takes_a_config_that_was_only_saved_again(tmp_path, monkeypatch):
    # As a fine-tuning tool leaves it: other metadata, the same model.
    saved = {
        **_CONFIG,
        "transformers_version": "5.19",
        "_name_or_path": "/tuned",
        "_commit_hash": "0a1b",
        "text_config": {"engram_max_ngram_size": 3, "use_cache": False},
    }
    assert _load_of(tmp_path, monkeypatch, config=saved) == _TAKEN


def test_a_load_takes_the_absolute_path_of_a_directory_here(tmp_path, monkeypatch):
    # Another name would be looked up on the Hub, and a relative path means
    # another directory to the daemon than to the server that was asked.
    monkeypatch.chdir(tmp_path)
    for name in ("org/other", str(tmp_path / "missing"), "other"):
        (why,) = _load_of(tmp_path, monkeypatch, model=name)
        assert why.startswith(f"{name} is not the absolute path of a directory here")
    # The checkpoint the daemon holds, by the name it was started with.
    why = _load_of(tmp_path, monkeypatch, model="org/held")
    assert "absolute path" not in " ".join(why)


@pytest.mark.parametrize(
    "shards, why",
    [
        (({"embed.weight": ("BF16", (4, 8))},), "it lacks layers.0.scale"),
        (({**_TENSORS, "new.bias": ("F32", (8,))},), "it adds new.bias"),
        (
            ({**_TENSORS, "embed.weight": ("F32", (4, 8))},),
            "another shape or dtype for embed.weight",
        ),
        (
            ({**_TENSORS, "layers.0.scale": ("F8_E8M0", (4,))},),
            "another shape or dtype for layers.0.scale",
        ),
        ((), "it lacks embed.weight, layers.0.scale"),
    ],
)
def test_a_load_refuses_a_checkpoint_of_other_tensors(
    tmp_path, monkeypatch, shards, why
):
    # Said from the shards' headers, before any server stops: written, it
    # would leave some weights of the checkpoint before, or fail half way.
    refusal = _load_of(tmp_path, monkeypatch, shards=shards)
    assert "not another checkpoint" in refusal[0]
    assert refusal[-1] == f"its tensors are not those of the checkpoint held: {why}"


def test_a_load_takes_a_checkpoint_whose_tensors_are_in_other_shards(
    tmp_path, monkeypatch
):
    split = tuple({name: said} for name, said in reversed(_TENSORS.items()))
    assert _load_of(tmp_path, monkeypatch, shards=split) == _TAKEN


def test_a_load_reads_the_checkpoint_as_data_and_runs_nothing_of_it(
    tmp_path, monkeypatch
):
    # A launch that trusts its own checkpoint's code (--trust-remote-code)
    # does not thereby trust what a `load` names.
    config = {**_CONFIG, "auto_map": {"AutoConfig": "planted_cfg.Cfg"}}
    planted = _checkpoint_at(tmp_path / "planted", config)
    ran = tmp_path / "ran"
    code = f"open({str(ran)!r}, 'w').close()\n"
    pathlib.Path(planted, "planted_cfg.py").write_text(code)
    # Code the held checkpoint's config does not name makes it another model.
    why = _load_of(tmp_path, monkeypatch, model=planted)
    assert "config.json differs in auto_map: the" in why[-1]
    # Where the held one names it too, the checkpoint is the model's, and
    # still none of it is imported.
    held = SimpleNamespace(json=key._without_source(config), tensors=dict(_TENSORS))
    assert _daemon_module()._differs(held, planted, "/held", []) == []
    assert not ran.exists() and "planted_cfg" not in sys.modules


def test_the_tensors_of_the_checkpoint_held_are_read_once_from_what_was_loaded(
    tmp_path,
):
    daemon = _daemon_module()
    holds = _checkpoint_at(tmp_path / "held")
    other = _checkpoint_at(tmp_path / "other")
    keys = [{"checkpoint": key._checkpoint_digest(holds)}]
    held = SimpleNamespace(json=key._without_source(_CONFIG), tensors=None)
    assert daemon._differs(held, other, holds, keys) == [] and held.tensors == _TENSORS
    # Kept from then on: what its files hold later is not what was loaded.
    _shard(tmp_path / "held" / "model-0.safetensors", {"x": ("F32", (1,))})
    assert daemon._differs(held, other, holds, keys) == []
    # Never read, and its files replaced since: nothing to compare with.
    held.tensors = None
    (why,) = daemon._differs(held, other, holds, keys)
    assert why == f"{holds}, which the daemon holds, changed on disk"
    # A shard whose header cannot be read is not taken as holding nothing.
    (tmp_path / "other" / "model-0.safetensors").write_bytes(b"\0" * 4)
    held.tensors = dict(_TENSORS)
    (why,) = daemon._differs(held, other, holds, keys)
    assert "cannot be told from its files" in why and "model-0.safetensors" in why
    # Nor is a config.json that is no JSON, or no object, compared.
    for text in ("{", '["auths"]'):
        (tmp_path / "other" / "config.json").write_text(text)
        assert daemon._differs(held, other, holds, keys) == [
            f"{other} has no config.json that can be read"
        ]


@pytest.mark.parametrize(
    "name",
    [
        # They decide the layout experts are kept in, and the dtype of a sink.
        "ATOM_USE_TRITON_MOE_DECODE",
        "ATOM_USE_UNIFIED_ATTN",
        "ATOM_FORCE_ATTN_TRITON",
        "AITER_DISABLE_COMM_FUSED_MOE",
        # Whether the shared expert has a side stream, which a model's
        # post-load processing goes by.
        "ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD",
        # Read by the MoE method online quantization creates while loading,
        # which a server gets as the daemon built it.
        "AITER_FLYDSL_USE_HERD",
        "ATOM_MORI_FP4_DISPATCH",
        "ATOM_MORI_V2",
        "ATOM_USE_TRITON_MOE_A4W4",
        # They pick MegaMoE's dispatch, which decides whether the shared
        # expert is fused.
        "ATOM_MEGA_STAGE1_FUSED",
        "ATOM_MEGA_STAGE2_FUSED",
        "MEGA_DISPATCH_WIRE",
        # Whether loading realigns a fused norm's quantization.
        "ATOM_ENABLE_ALLREDUCE_RMSNORM_FUSION",
        "ATOM_LLAMA_ENABLE_AITER_TRITON_FUSED_RMSNORM_QUANT",
        # Whether loading builds a second, unsharded copy of a projection.
        "ATOM_M3_SP_PREFILL",
        # Which layers EPLB places, so which take redundant expert slots.
        "ATOM_EPLB_DECODER_LAYERS",
        "ATOM_EPLB_DECODE_STATS",
        # Whether a Qwen3.8 hyper-connection builds the MFMA mix's weights.
        "ATOM_QWEN4_EXP_HC_MFMA",
    ],
)
def test_a_backend_switch_loading_goes_by_is_in_the_key(tmp_path, monkeypatch, name):
    monkeypatch.setenv(name, "1")
    on = _key(tmp_path, monkeypatch)
    monkeypatch.setenv(name, "0")
    off = _key(tmp_path, monkeypatch)
    assert key._diff_key(on, off) == [f"env.{name}: daemon=1 client=0"]


def test_the_quantization_config_is_in_the_key(tmp_path, monkeypatch):
    quant = [SimpleNamespace(compute_hash=lambda h=h: h) for h in ("fp8", "online")]
    a, b = (_key(tmp_path, monkeypatch, quant_config=q) for q in quant)
    assert key._diff_key(a, b) == ["quant: daemon=fp8 client=online"]


# --------------------------------------------------------------------------
# Values, checksums, key filters
# --------------------------------------------------------------------------


def module_level_function():
    return 1


def _guard(fn):
    def wrapper(*args, **kwargs):  # named after the decorator, like aiter's guards
        return fn(*args, **kwargs)

    wrapper.__wrapped__ = fn
    return wrapper


@_guard
def guarded_function():
    return 2


def test_pack_unpack_roundtrip():
    ex = export._Exporter()
    value = {
        "a": [torch.arange(3), 2, ("x", torch.ones(2))],
        "fn": module_level_function,
        "guarded": guarded_function,
    }
    # As sent: the wrapper itself would not pickle.
    packed = pickle.loads(pickle.dumps(export._pack(value, ex)))
    sent = {"storages": {}, "host": ex.host}
    make, _ = export._maker(sent, torch.device("cpu"))
    out = export._unpack(packed, make)
    assert torch.equal(out["a"][0], torch.arange(3)) and out["a"][1] == 2
    assert isinstance(out["a"][2], tuple) and torch.equal(out["a"][2][1], torch.ones(2))
    assert out["fn"] is module_level_function and out["guarded"] is guarded_function
    with pytest.raises(values._Unshippable):
        export._pack(lambda: 0, ex)


def test_values_that_differ_do_not_render_alike():
    assert values._norm(1 + 2j) != values._norm(3 + 4j)

    def boom(v):
        raise RuntimeError("cannot be fingerprinted")

    # Not known to be unchanged: counts as changed, on this side and the other.
    assert values.safe_fp(boom, 1) != values.safe_fp(boom, 1)


def test_checksum_sees_reorder():
    t = torch.arange(1000, dtype=torch.float32)
    u = t.clone()
    u[[3, 7]] = u[[7, 3]]
    assert values._checksum(t) == values._checksum(t.clone()) != values._checksum(u)


def test_checksum_sees_data_moved_between_chunks(monkeypatch):
    monkeypatch.setattr(values, "_CHECKSUM_CHUNK", 8)
    monkeypatch.setattr(values, "_CHECKSUM_WEIGHTS", {})
    t = torch.arange(16, dtype=torch.int64)
    u = t.clone()
    u[[1, 9]] = u[[9, 1]]  # the same position in two chunks
    assert values._checksums([t, u])[0] != values._checksums([u])[0]


def test_norm_uses_compute_hash():
    class Q:
        def __init__(self, h):
            self.h = h

        def compute_hash(self):
            return self.h

    assert values._norm(Q("a")) != values._norm(Q("b"))


# --------------------------------------------------------------------------
# Before/after diff, export and import (CPU)
# --------------------------------------------------------------------------


class QuantState:
    def __init__(self):
        self.mode = "raw"
        self.scale = torch.ones(2)


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(4, 4), requires_grad=False)
        self.register_buffer("rope", torch.arange(8.0))
        self.register_buffer("scratch", torch.zeros(3))
        self.flag = False
        self.q = QuantState()
        self.child = nn.Linear(2, 2)

    def fake_load(self, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.w.data.copy_(torch.randn(4, 4, generator=g))
        self.register_parameter(
            "w_shuffled", nn.Parameter(torch.randn(8, generator=g), requires_grad=False)
        )
        self.scratch[1] = 5.0  # in place
        self.flag = True
        self.absorbed = torch.randn(2, 2, generator=g)
        self.lst = [torch.ones(2), 3]
        self.q.mode = "shuffled"
        self.q.scale = torch.full((2,), 2.0)
        del self.child._parameters["bias"]


@pytest.fixture
def toy_packages(monkeypatch):
    monkeypatch.setattr(
        values, "_DIFF_PACKAGES", values._DIFF_PACKAGES + (QuantState.__module__,)
    )


def _export(model, load):
    built, before = key.structure(model), export.snapshot(model)
    load(model)
    exp = export.build_export(model, before, export.snapshot(model))
    exp["storages"] = export.share_storages(exp.pop("views"))
    return built, exp


def test_export_import_reproduces_the_load(toy_packages):
    daemon = Toy()
    built, exp = _export(daemon, Toy.fake_load)
    assert exp["unshippable"] == []
    assert "scratch" in exp["plan"][""]["buffers"]  # written in place
    with weight_utils.params_on_meta():
        client = Toy()
    assert key._diff_key(built, key.structure(client)) == []
    export.apply_export(client, exp, torch.device("cpu"))
    assert export._leftover_meta(client) == []
    for name in ("w", "w_shuffled", "scratch", "absorbed", "rope"):
        assert torch.equal(getattr(client, name), getattr(daemon, name)), name
    assert (
        client.flag
        and client.q.mode == "shuffled"
        and torch.equal(client.q.scale, daemon.q.scale)
    )
    assert torch.equal(client.lst[0], torch.ones(2)) and client.lst[1] == 3
    assert "bias" not in client.child._parameters
    assert client.child.weight.requires_grad and not client.w.requires_grad


def test_none_and_tensors_loading_sets_on_parameters_travel(toy_packages):
    def load(m):
        m.child.bias = None  # a registered parameter dropped by loading
        m.w.scale = torch.full((2,), 3.0)  # a tensor hung on a parameter

    _, exp = _export(Toy(), load)
    assert exp["unshippable"] == []
    with weight_utils.params_on_meta():
        client = Toy()
    export.apply_export(client, exp, torch.device("cpu"))
    assert "bias" in client.child._parameters and client.child.bias is None
    assert torch.equal(client.w.scale, torch.full((2,), 3.0))


def test_a_parameter_slot_loading_registers_empty_travels():
    def load(m):  # e.g. the bias of experts quantized while loading
        m.register_parameter("extra", None)

    _, exp = _export(nn.Linear(2, 2), load)
    with weight_utils.params_on_meta():
        client = nn.Linear(2, 2)
    export.apply_export(client, exp, torch.device("cpu"))
    assert "extra" in client._parameters and client.extra is None


def test_leaving_modules_out_reports_what_went_with_them():
    def item(storage):
        held = {"weight": {"storage": storage}}
        return {
            "params": held,
            "buffers": {},
            "attrs": {"mode": ("V", 1)},
            "delete": [],
        }

    exp = {
        "plan": {"embed": item(1), "embed::cfg": item(2), "w": item(3)},
        "views": {1: "embed's", 3: "w's"},
        "host": {2: "cfg's", 3: "w's"},
    }
    # An object below a module that is left out may be held elsewhere too.
    assert export.leave_out(exp, {"embed"}) == ["embed::cfg"]
    assert set(exp["plan"]) == {"w"}
    # With the storages nothing left in it uses.
    assert exp["views"] == {3: "w's"} and exp["host"] == {3: "w's"}


def test_a_parameter_registered_empty_is_filled_by_loading():
    def load(m):  # e.g. the scale of a layer quantized while loading
        m.bias = nn.Parameter(torch.full((2,), 5.0), requires_grad=False)

    _, exp = _export(nn.Linear(2, 2, bias=False), load)
    with weight_utils.params_on_meta():
        client = nn.Linear(2, 2, bias=False)
    export.apply_export(client, exp, torch.device("cpu"))
    assert torch.equal(client.bias, torch.full((2,), 5.0))


def test_an_object_at_a_freed_ones_address_is_not_taken_for_it(monkeypatch):
    class Kernel:  # outside the walked packages: told apart by its address
        pass

    # As if each Kernel were allocated where the one before it was freed.
    fp = export._fp
    monkeypatch.setattr(
        export,
        "_fp",
        lambda v, *a, **k: (
            ("O", 1, "Kernel") if isinstance(v, Kernel) else fp(v, *a, **k)
        ),
    )

    def load(m):
        m.kernel = Kernel()

    model = nn.Linear(2, 2, bias=False)
    model.kernel = Kernel()
    _, exp = _export(model, load)
    assert any("kernel" in u for u in exp["unshippable"])
    _, exp = _export(model, lambda m: None)  # the same one is left alone
    assert exp["unshippable"] == [] and "kernel" not in exp["plan"][""]["attrs"]


def test_a_snapshot_does_not_keep_the_parameters_loading_replaces():
    model = nn.Linear(2, 2, bias=False)
    old = weakref.ref(model.weight)
    before = export.snapshot(model)
    model.weight = nn.Parameter(torch.ones(2, 2), requires_grad=False)
    assert old() is None  # freed, so its address may name the new one
    exp = export.build_export(model, before, export.snapshot(model))
    assert exp["plan"][""]["params"]["weight"]["replaced"]


@dataclasses.dataclass(frozen=True)
class Spec:
    kind: str = "raw"
    block: tuple = (1, 32)


def test_an_immutable_record_loading_replaces_travels_as_a_value(toy_packages):
    def build():
        m = Toy()
        m.spec = Spec()
        return m

    def load(m):  # e.g. the spec of a layer quantized while loading
        m.spec = Spec("fp8", (128, 128))

    _, exp = _export(build(), load)
    assert exp["unshippable"] == []
    with weight_utils.params_on_meta():
        client = build()
    shared = client.spec  # other layers may hold the same record
    export.apply_export(client, exp, torch.device("cpu"))
    assert client.spec == Spec("fp8", (128, 128)) and shared == Spec()


class Method:
    def __init__(self, state):
        self.state, self.kind, self.scale = state, "fp8", torch.ones(2)


def test_an_object_loading_creates_travels_with_what_it_refers_to(toy_packages):
    def load(m):  # e.g. the method of experts quantized while loading
        m.method = Method(m.q)  # refers to an object every client has
        m.hooks = {"loader": m.fake_load}  # and to a method of the model

    _, exp = _export(Toy(), load)
    assert exp["unshippable"] == []
    exp["plan"] = pickle.loads(pickle.dumps(exp["plan"]))  # as sent
    with weight_utils.params_on_meta():
        client = Toy()
    export.apply_export(client, exp, torch.device("cpu"))
    assert type(client.method) is Method and client.method.state is client.q
    assert client.method.kind == "fp8" and torch.equal(
        client.method.scale, torch.ones(2)
    )
    assert client.hooks["loader"].__self__ is client


def test_an_object_loading_creates_stays_one_object(toy_packages):
    def load(m):
        m.method = Method(m.q)
        m.also = [m.method]  # held twice

    _, exp = _export(Toy(), load)
    exp["plan"] = pickle.loads(pickle.dumps(exp["plan"]))
    with weight_utils.params_on_meta():
        client = Toy()
    export.apply_export(client, exp, torch.device("cpu"))
    assert client.also[0] is client.method


def test_what_was_not_sent_is_not_referred_to(toy_packages):
    def load(m):
        m.method = Method(m.q)
        m.w.hooks = [m.method, lambda: 0]  # dropped: a closure cannot travel
        m.also = m.method

    _, exp = _export(Toy(), load)
    assert exp["unshippable"] == []
    with weight_utils.params_on_meta():
        client = Toy()
    export.apply_export(client, exp, torch.device("cpu"))
    assert client.also is client.method and not hasattr(client.w, "hooks")


def test_an_object_of_the_config_is_not_copied(toy_packages):
    config, model = QuantState(), Toy()  # the config: held outside the model
    config.hf_config = None
    before = export.snapshot(model, config)
    model.settings = config  # loading hangs it on the model
    exp = export.build_export(model, before, export.snapshot(model))
    assert any(u.startswith("<root>.settings: ") for u in exp["unshippable"])


def test_an_object_moved_onto_anothers_path_is_not_copied(toy_packages):
    def build():
        m = Toy()
        m.child.other = QuantState()
        return m

    def load(m):
        m.child.other.mode = "x"
        m.q = m.child.other  # now reached where another object was

    _, exp = _export(build(), load)
    assert any(u.startswith("<root>.q: ") for u in exp["unshippable"])


def test_an_object_held_where_no_path_leads_is_not_copied(toy_packages):
    def build():
        m = Toy()
        m.holders = [QuantState()]
        return m

    def load(m):
        m.picked = m.holders[0]  # a client's own is another object

    _, exp = _export(build(), load)
    assert any(u.startswith("<root>.picked: ") for u in exp["unshippable"])


@pytest.mark.parametrize("serves", [True, False])
def test_a_process_that_only_loads_leaves_moe_communication_setup(
    monkeypatch, tmp_path, serves
):
    with atom_without_aiter() as load:
        loader = load("atom.model_loader.loader")
        FusedMoEMethodBase = load("atom.model_ops.moe").FusedMoEMethodBase
        ran = []

        class Method(FusedMoEMethodBase):
            def __init__(self):
                pass

            def process_weights_after_loading(self, layer):
                pass

            apply = create_weights = get_fused_moe_quant_config = None

            def init_prepare_finalize(self, layer):
                ran.append(layer)

        model = nn.Module()
        model.experts = nn.Module()
        model.experts.quant_method = Method()
        monkeypatch.setattr(loader, "MOE_PREPARE_FINALIZE", serves)  # a daemon: off
        hf_config = SimpleNamespace(num_hidden_layers=1)
        loader.load_model(model, str(tmp_path), hf_config, load_dummy="empty")
    assert ran == ([model.experts] if serves else [])


def test_a_daemon_rank_loads_without_communicators_or_moe_setup(monkeypatch):
    class Stop(Exception):
        pass

    asked = []

    def init_model_env(config, rank, **options):
        asked.append(options)
        raise Stop  # what follows needs a GPU

    with atom_without_aiter() as load:
        daemon = load("atom.model_loader.weight_cache.daemon")
        for name, fake in (
            # What a rank process does to itself first, not to this test's.
            ("tune_gc", lambda: None),
            ("numa_bind_to_node", lambda *a: None),
            ("local_device_index", lambda config, rank: 0),
            ("enable_orphan_reaping", lambda: None),
            ("set_process_title", lambda title: None),
            ("worker_process_name", lambda config, rank: "TP0"),
            ("setup_weight_cache_rank_process", lambda **at: setups.append(at)),
            ("gpu_path", lambda identity: "/nonexistent/gpu.sock"),
            ("daemon_socket", lambda pid: f"/nonexistent/daemon_{pid}.sock"),
            ("gpu_identity", lambda gpu: "gpu"),
            ("_DaemonLock", lambda path, **info: locked.append((path, info))),
            ("init_model_env", init_model_env),
        ):
            monkeypatch.setattr(daemon, name, fake)
        monkeypatch.setattr(daemon.loader, "MOE_PREPARE_FINALIZE", True)
        ready, locked, setups = queue.Queue(), [], []
        config = SimpleNamespace(model="m", master_addr="127.0.0.1", port=8006)
        with pytest.raises(Stop):
            daemon._serve_rank(0, config, ready, 0, None, {}, False)
        # Its rendezvous is set at its entry, before it joins its group.
        assert setups == [{"master_addr": "127.0.0.1", "master_port": "8006"}]
        # It holds its GPU first, and says there where the daemon's socket is
        # and which process stops the daemon: a launch finds it by that.
        ((path, info),) = locked
        main = os.getppid()
        assert path == "/nonexistent/gpu.sock" and info["model"] == "m"
        assert info["daemon_pid"] == main
        assert info["socket"] == f"/nonexistent/daemon_{main}.sock"
        # The main process learns which GPU this rank holds before it loads.
        assert ready.get_nowait() == ("holds", 0, "gpu.sock")
        # Servers set up MoE communication themselves, on their own groups.
        assert asked == [{"device_communicators": False}]
        assert daemon.loader.MOE_PREPARE_FINALIZE is False

        # Loaded: it says that it serves, serves until it is stopped, and
        # lets go of its GPU.
        did, key = [], {"rank": 0}
        lock = SimpleNamespace(release=lambda: did.append("released"))

        def load_and_serve(config, rank, device, conn, held, t0, launch_key, fills):
            # A parallel first start's rank is told so as its process starts.
            assert (held, launch_key, fills) == (lock, key, True)
            serve = lambda stopped: did.append(ready.get_nowait())
            return SimpleNamespace(serve=serve), None

        monkeypatch.setattr(daemon, "_DaemonLock", lambda path, **info: lock)
        monkeypatch.setattr(daemon, "_init_env", lambda config, rank: "cpu")
        monkeypatch.setattr(daemon, "_load_and_serve", load_and_serve)
        monkeypatch.setattr(signal, "signal", lambda *a: None)  # this process's own
        daemon._serve_rank(0, config, ready, 0, None, key, True)
        assert did == [("holds", 0, "gpu.sock"), "released"]
        assert ready.get_nowait() == ("serves", 0, None)


class Tied(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b = nn.Linear(2, 2, bias=False), nn.Linear(2, 2, bias=False)
        self.b.weight = self.a.weight


@pytest.mark.parametrize("untie", [False, True])
def test_tied_parameters_stay_tied_unless_loading_untied_them(untie):
    def load(m):
        m.a.weight.data.fill_(1.0)
        if untie:  # e.g. one side quantized
            m.b.weight = nn.Parameter(torch.full((2, 2), 7.0), requires_grad=False)

    daemon = Tied()
    _, exp = _export(daemon, load)
    with weight_utils.params_on_meta():
        client = Tied()
    export.apply_export(client, exp, torch.device("cpu"))
    assert torch.equal(client.a.weight, daemon.a.weight)
    assert torch.equal(client.b.weight, daemon.b.weight)
    assert (client.a.weight is client.b.weight) is not untie


def test_host_tensors_keep_their_aliasing(toy_packages):
    def load(m):
        m.absorbed = torch.arange(4.0)
        m.tail = m.absorbed[2:]

    _, exp = _export(Toy(), load)
    with weight_utils.params_on_meta():
        client = Toy()
    export.apply_export(client, exp, torch.device("cpu"))
    client.absorbed[3] = -1.0
    assert client.tail.tolist() == [2.0, -1.0]


def test_a_load_that_changes_the_environment_is_not_shared(monkeypatch):
    """A client could replay the change only by writing its environment in the
    middle of loading: the daemon's load is unshippable instead (the daemon
    logs why and exits, the servers load from disk)."""
    monkeypatch.delenv("ATOM_TEST_LOAD_SET", raising=False)

    def load(model):
        monkeypatch.setenv("ATOM_TEST_LOAD_SET", "1")  # as a lazy import may
        return set()

    with atom_without_aiter() as load_module:
        daemon = load_module("atom.model_loader.weight_cache.daemon")
        rec = daemon._load_and_export(None, lambda: nn.Linear(1, 1), load)
    reason = (
        "environment variable ATOM_TEST_LOAD_SET: changed during load, "
        "a server cannot replay it"
    )
    assert rec.export["unshippable"] == [reason]


_READS = ["__iter__", "__len__", "__getitem__", "__contains__"]


def _recording(base, calls):
    """A ``base`` subclass whose read methods record a call and change state
    (as atom.plugin.register's lazy model table imports models from items())."""
    names = _READS + (["items", "values", "keys", "get"] if base is dict else [])

    def method(name):
        def call(self, *args):
            calls.append(f"{base.__name__}.{name}")
            return getattr(base, name)(self, *args)

        return call

    return type(f"Lazy{base.__name__}", (base,), {n: method(n) for n in names})


def test_a_snapshot_reads_container_subclasses_without_their_overrides(monkeypatch):
    """A snapshot reads a dict/list/tuple/set subclass through the built-in
    type, never through its overrides: atom.plugin.register's lazy model table
    imports every model from items(), so a snapshot that called it would
    change state itself and the next snapshot would see the change."""
    calls = []
    lazy = {b: _recording(b, calls) for b in (dict, list, tuple, frozenset)}

    def func():
        return 0

    mod = types.ModuleType("atom._wc_test_lazy_table")
    # Plain contents (_is_plain, _norm) and not plain ones (_fp's containers).
    mod.MODELS = lazy[dict]({"A": "pkg.a:A", "B": "pkg.b:B"})
    mod.NESTED = {"models": lazy[dict]({"C": "pkg.c:C"})}
    mod.ROWS = lazy[list]([1, (2, 3)])
    mod.PAIR = lazy[tuple](("x", 1))
    mod.NAMES = lazy[frozenset]({"y"})
    mod.CLASSES = lazy[dict]({"Linear": nn.Linear})  # after a lookup stored a class
    mod.HOOKS = lazy[list]([func, nn.Linear])
    mod.PAIRS = lazy[tuple]((func, 1))
    mod.BY_OBJECT = lazy[dict]({object(): 1})  # a key that is not plain
    mod.CALLS = calls
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    before = export.process_snapshot()
    after = export.process_snapshot()
    assert calls == []
    ours = [k for k in before["state"] if k[1] == mod.__name__]
    assert len(ours) == 10
    assert all(before["state"][k] == after["state"][k] for k in ours)
    for name, kind in (
        ("CLASSES", "D"),
        ("HOOKS", "C"),
        ("PAIRS", "C"),
        ("BY_OBJECT", "O"),
    ):
        assert after["state"][("global", mod.__name__, name)][0] == kind, name
    key = ("global", mod.__name__, "MODELS")
    dict.__setitem__(mod.MODELS, "D", "pkg.d:D")  # its contents still count
    assert export.process_snapshot()["state"][key] != after["state"][key]
    assert calls == []


def test_a_snapshot_does_not_import_the_lazy_model_table():
    """The CI flake behind test_a_load_that_changes_the_environment_is_not_shared:
    with atom.plugin.register imported, reading its model table imported
    every model, whose mono kernels registered into
    atom.mono.runtime.kernels._BINDINGS, so a load looked unshippable."""
    with atom_without_aiter() as load_module:
        kernels = load_module("atom.mono.runtime.kernels")
        register = load_module("atom.plugin.register")
        table = register._ATOM_SUPPORTED_MODELS
        stored = dict(dict.items(table))
        bindings = dict(kernels._BINDINGS)
        before = export.process_snapshot()
        after = export.process_snapshot()
        assert dict(dict.items(table)) == stored
        assert kernels._BINDINGS == bindings
        exp = export.process_export([before, after])
    assert not [u for u in exp["unshippable"] if "_BINDINGS" in u]


def test_config_written_during_load_is_refused():
    config = SimpleNamespace(hf_config=SimpleNamespace(rope_theta=1.0), block_size=16)
    before = export.process_snapshot(config)
    config.hf_config.rope_theta = 2.0
    exp = export.process_export([before, export.process_snapshot(config)])
    assert any(u.startswith("hf_config:rope_theta") for u in exp["unshippable"])


def test_unshareable_state_is_reported(toy_packages):
    class Kernel:
        pass

    def load(m):
        m.kernel = Kernel()
        del m.child

    _, exp = _export(Toy(), load)
    assert any("kernel" in u for u in exp["unshippable"])
    assert any("child: submodule removed" in u for u in exp["unshippable"])


def test_change_out_of_the_walks_reach_is_reported(toy_packages):
    def build():
        m = Toy()
        m.holders = [QuantState()]  # in a container: the walk does not export it
        return m

    def load(m):
        m.holders[0].mode = "shuffled"

    _, exp = _export(build(), load)
    assert any("holders[0]::mode: changed during load" in u for u in exp["unshippable"])


def test_change_to_an_object_now_reached_another_way_is_reported(toy_packages):
    def build():
        m = Toy()
        m.child.shared = m.q  # one object, held twice
        return m

    def load(m):
        m.q.mode = "shuffled"
        m.q = None  # the walk now reaches it through the other holder

    _, exp = _export(build(), load)
    assert any(
        u.startswith("child::shared: changed during load") for u in exp["unshippable"]
    )


def test_a_table_of_the_daemons_addresses_is_refused(toy_packages):
    def load(m):
        m.absorbed = torch.arange(4.0)
        m.bases = torch.tensor([m.absorbed.data_ptr()])  # where this process has it

    _, exp = _export(Toy(), load)
    assert any("holds addresses" in u for u in exp["unshippable"])


def test_submodule_replaced_by_another_class_is_reported(toy_packages):
    def load(m):
        m.child = nn.Identity()  # same path, another forward

    _, exp = _export(Toy(), load)
    assert any(u.startswith("child: replaced by a ") for u in exp["unshippable"])


def test_process_state_loading_changes_travels_or_is_refused(monkeypatch):
    mod = types.ModuleType("atom._wc_test_state")

    class Settings:
        LAYOUT = 1

    class Holder:
        mode = "raw"

    for cls in (Settings, Holder):
        cls.__module__ = mod.__name__
    mod.Settings, mod.Holder, mod.FLAG, mod.TABLE = Settings, Holder, False, {"a": 1}
    mod.holder = Holder()
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    monkeypatch.delenv("ATOM_TEST_LOAD_SET", raising=False)
    before = export.process_snapshot()
    mod.FLAG, Settings.LAYOUT = True, 16  # what loading decided
    mod.TABLE["b"] = 2
    monkeypatch.setenv("ATOM_TEST_LOAD_SET", "1")  # a client cannot replay it
    mod.kernel = lambda: 0  # cannot be shared
    mod.registry = Holder()  # nor an object: a client may hold its own elsewhere
    mod.holder.mode = "set"  # an object's attribute: out of reach
    new = types.ModuleType("atom._wc_test_imported")  # imported by the load:
    new.make = lambda: 0  # importing it again builds it again
    monkeypatch.setitem(sys.modules, new.__name__, new)
    exp = export.process_export([before, export.process_snapshot()])
    changed = {(kind, ".".join(rest)) for kind, _, rest, _ in exp["changes"]}
    assert changed == {
        ("global", "FLAG"),
        ("global", "TABLE"),
        ("class", "Settings.LAYOUT"),
    }
    assert "environment variable ATOM_TEST_LOAD_SET: changed during load" in " ".join(
        exp["unshippable"]
    )
    assert any(u.startswith(f"{mod.__name__}:kernel") for u in exp["unshippable"])
    assert any(u.startswith(f"{mod.__name__}:registry") for u in exp["unshippable"])
    assert any(u.startswith(f"{mod.__name__}:holder.mode") for u in exp["unshippable"])
    # A client starts from the state before loading.
    mod.FLAG, mod.TABLE, Settings.LAYOUT = False, {"a": 1}, 1
    held = mod.TABLE  # as a module that imported the name holds it
    monkeypatch.delenv("ATOM_TEST_LOAD_SET")
    exp["storages"] = export.share_storages(exp.pop("views"))
    export.apply_process(exp, torch.device("cpu"))
    assert mod.FLAG and held == {"a": 1, "b": 2} and Settings.LAYOUT == 16
    assert "ATOM_TEST_LOAD_SET" not in os.environ  # not replayed


def test_module_tree_change_is_seen():
    built = key.structure(Toy())
    with weight_utils.params_on_meta():
        client = Toy()
    client.extra = nn.Linear(2, 2)  # a constructor now builds another submodule
    assert key._diff_key(built, key.structure(client))


def test_params_on_meta_keeps_the_constructor_object():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            p = nn.Parameter(torch.empty(3))
            self.register_parameter("p", p)
            p.loader = "set after registration"  # like set_weight_attrs
            self.held = p

    with weight_utils.params_on_meta():
        m = M()
    assert m.p.is_meta and m.p is m.held and m.p.loader == "set after registration"


# --------------------------------------------------------------------------
# ATOM_PRELOAD daemon management
# --------------------------------------------------------------------------


@pytest.fixture
def cache_dir(monkeypatch):
    # Under /tmp: a socket path holds 107 bytes.
    d = pathlib.Path(tempfile.mkdtemp(prefix="wc", dir="/tmp")) / "wc"
    monkeypatch.setattr(transport, "_DIR", str(d))
    monkeypatch.setenv("ATOM_PRELOAD", "")  # so what a test leaves there is undone too
    monkeypatch.delenv("ATOM_PRELOAD")
    yield d
    shutil.rmtree(d.parent, ignore_errors=True)


def test_process_helpers():
    assert (
        preload._pid_running(os.getpid())
        and not preload._pid_running(0)
        and not preload._pid_running(None)
    )
    assert preload._ancestors(os.getpid())[0] == os.getppid()


@pytest.mark.parametrize("placeholders", [False, True])
def test_record_launch_saves_the_environment_from_exec(
    cache_dir, tmp_path, placeholders
):
    """In a process exec'd with a known environment (not this one: how pytest
    was exec'd decides what /proc/self/environ holds here), a variable set
    after exec -- as an import sets one -- is not saved, a setting loading goes
    by or a GPU list that the launch unset since is not either, and recording
    leaves the environment as it is."""
    unset = {"CUDA_VISIBLE_DEVICES": "7", "ATOM_MOE_GU_ITLV": "at-exec"}
    code = (
        "import json, os, stat, sys\n"
        "from atom.model_loader.weight_cache import preload, transport\n"
        "transport._DIR = sys.argv[1]\n"
        "os.environ['WC_TEST_SET_AT_RUNTIME'] = '1'\n"
        "del os.environ['CUDA_VISIBLE_DEVICES'], os.environ['ATOM_MOE_GU_ITLV']\n"
        "before = dict(os.environ)\n"
        f"record = preload.record_launch('m', {{'tp': 2}}, {placeholders})\n"
        "path = preload._launch_path(record)\n"
        "with open(path) as f:\n"
        "    launch = json.load(f)\n"
        "launch['mode'] = stat.S_IMODE(os.stat(path).st_mode)\n"
        "launch['path'], launch['environ_kept'] = path, dict(os.environ) == before\n"
        "engine = preload.launch_engine(path)\n"
        "launch['read_back'] = [engine.model, engine._get_engine_kwargs()]\n"
        "launch['placeholders'] = engine.placeholders\n"
        "print(json.dumps(launch))\n"
    )
    env = dict(os.environ)
    env.pop("WC_TEST_SET_AT_RUNTIME", None)
    env["WC_TEST_SET_AT_EXEC"] = "1"
    env.update(unset)
    run = subprocess.run(
        [sys.executable, "-c", code, str(cache_dir)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    launch = json.loads(run.stdout.strip().splitlines()[-1])
    assert launch["mode"] == 0o600  # holds the environment
    assert launch["argv"][0] == sys.executable and launch["cwd"] == str(tmp_path)
    assert launch["env"] == {k: v for k, v in env.items() if k not in unset}
    # The launch's name travels in its session, not in the environment.
    assert launch["environ_kept"]
    # What the daemon it starts reads back: the engine's arguments.
    assert launch["argv"][1:] == [
        "-m",
        "atom.model_loader.weight_cache",
        "daemon",
        launch["path"],
    ]
    assert launch["read_back"] == ["m", {"tp": 2}]
    # And whether the launch asked for a parallel first start: not its environment.
    assert launch["placeholders"] is placeholders


def test_a_launch_records_the_settings_loading_goes_by_as_they_are(
    cache_dir, monkeypatch
):
    # A launch that is a script may have set one itself, after exec.
    monkeypatch.setenv("ATOM_PRELOAD", "1")
    monkeypatch.setenv("ATOM_MOE_GU_ITLV", "wc-test")
    # And the GPUs it runs on, which its daemon is to load on.
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "2,3")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    with open(preload._launch_path(preload.record_launch("m", {}, False))) as f:
        env = json.load(f)["env"]
    assert env["ATOM_MOE_GU_ITLV"] == "wc-test" and env["HIP_VISIBLE_DEVICES"] == "2,3"
    assert "CUDA_VISIBLE_DEVICES" not in env


def test_recording_a_launch_removes_what_launches_that_are_gone_left(cache_dir):
    os.makedirs(cache_dir, mode=0o700)
    # A record, and what an earlier version of ATOM kept beside one.
    gone = [
        cache_dir / f"launch_{_NO_PID}_1.0.json{beside}" for beside in ("", ".daemon")
    ]
    mine = cache_dir / f"launch_{os.getpid()}_1.0.json.daemon"  # of one that runs
    for path in (*gone, mine):
        path.write_text("{}")
    assert preload.record_launch("m", {}, False) is not None
    assert not any(path.exists() for path in gone) and mine.exists()


def _saved_launch(cache_dir, tmp_path, code, **env) -> str:
    """A recorded launch whose command line, started as a daemon, runs
    ``code``: its name."""
    os.makedirs(cache_dir, mode=0o700)
    launch = {
        "argv": [sys.executable, "-c", code],
        "cwd": str(tmp_path),
        "env": {**os.environ, "ATOM_PRELOAD": "1", **env},
        "cpus": sorted(os.sched_getaffinity(0)),
    }
    (cache_dir / "launch_1_1.json").write_text(json.dumps(launch))
    return "1_1"


def test_a_spawned_daemon_is_detached(cache_dir, tmp_path):
    out = tmp_path / "out"
    code = (
        "import os, time\n"
        "open(os.environ['WC_OUT'], 'w').write(os.environ['ATOM_PRELOAD'])\n"
        "time.sleep(60)\n"
    )
    first = preload._spawn_daemon(
        _saved_launch(cache_dir, tmp_path, code, WC_OUT=str(out))
    )
    try:
        wait_until(lambda: out.exists() and out.read_text(), "the daemon's output")
        assert out.read_text() == "1"  # in the environment the launch recorded
        assert preload._pid_running(first["pid"])
        assert os.getpid() not in preload._ancestors(
            first["pid"]
        )  # survives a tree kill
        assert os.getsid(first["pid"]) != os.getsid(0)  # and a Ctrl-C to our group
    finally:
        os.kill(first["pid"], signal.SIGKILL)


@pytest.fixture
def stop_fakes(monkeypatch):
    """A stop in `preload` whose signals are only recorded and whose clock
    only its own sleeps move: (now, sent)."""
    now, sent = [0.0], []
    clock = SimpleNamespace(
        monotonic=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s)
    )
    monkeypatch.setattr(preload, "time", clock)
    monkeypatch.setattr(os, "kill", lambda pid, sig: sent.append((pid, sig)))
    return now, sent


def test_a_pid_that_no_longer_names_the_daemon_started_is_not_signalled(stop_fakes):
    now, sent = stop_fakes
    # Gone as it was started, or since: this process stands for whatever has
    # its pid now (it runs, and was not started when that daemon was).
    preload.stop_started({"pid": os.getpid(), "created": None})
    preload.stop_started({"pid": os.getpid(), "created": 1.0})
    assert not sent and now[0] == 0


def test_a_daemon_started_that_does_not_go_is_an_error_at_the_deadline(
    stop_fakes, monkeypatch
):
    now, sent = stop_fakes
    # Up for more looks than a wait takes (not for ever: this test ends).
    up = iter([True] * 1000)
    monkeypatch.setattr(preload, "_pid_running", lambda pid, created: next(up, False))
    with pytest.raises(RuntimeError, match=r"\(pid 7\) has not exited 180s"):
        preload.stop_started({"pid": 7, "created": 1.0})
    # Told once, and waited for as long as `stop_daemon` waits.
    assert sent == [(7, signal.SIGTERM)] and 180 <= now[0] <= 181


def test_a_daemon_its_launch_goes_without_is_stopped_and_waited_for(
    cache_dir, tmp_path
):
    out = tmp_path / "out"
    # One that takes a while to go, as a daemon's main does while its ranks exit.
    code = (
        "import os, signal, sys, time\n"
        "signal.signal(signal.SIGTERM, lambda *_: (time.sleep(0.5), sys.exit(0)))\n"
        "open(os.environ['WC_OUT'], 'w').write('up')\n"
        "time.sleep(600)\n"
    )
    started = preload._spawn_daemon(
        _saved_launch(cache_dir, tmp_path, code, WC_OUT=str(out))
    )
    try:
        wait_until(lambda: out.exists() and out.read_text(), "the daemon's handler")
        assert preload._pid_running(started["pid"], started["created"])  # known as it
        preload.stop_started(started)
        # Gone by the time it returns: the launch's ranks load on its GPUs next.
        assert not preload._pid_running(started["pid"])
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(started["pid"], signal.SIGKILL)


def test_a_launch_that_cannot_be_started_as_a_daemon_goes_without(
    cache_dir, tmp_path, monkeypatch
):
    launch = _saved_launch(cache_dir, tmp_path, "raise SystemExit(3)")
    monkeypatch.setattr(sys, "executable", "/nonexistent/python")
    with pytest.raises(values._Miss, match="could not start"):
        preload._spawn_daemon(launch)


_FAKE_MAIN = """
import os, signal, subprocess, sys, time
from atom.model_loader.weight_cache import transport
transport._DIR = sys.argv[3]  # the test's
sock = transport.daemon_socket(os.getpid())  # as a daemon's main names its own
server = transport._Server(sock, "t", ranks=1, moves=False)
child = subprocess.Popen([sys.executable, *sys.argv[1:3], sock])
def stop(*_):
    child.terminate()
    child.wait()
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
while True:
    time.sleep(0.1)
"""

_FAKE_RUNNER = """
import os, signal, sys, time
from atom.model_loader.weight_cache.transport import _DaemonLock
lock = _DaemonLock(
    sys.argv[1], name="TP0", model="toy-model", daemon_pid=os.getppid(),
    socket=sys.argv[2], idle_timeout_s=3600,
)
def stop(*_):
    lock.release()  # like a runner: the lock goes early in the shutdown
    time.sleep(2)
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
while True:
    time.sleep(0.1)
"""


def test_status_and_shutdown_of_a_daemon_launch(cache_dir, tmp_path, capsys):
    """A fake daemon launch: a main process whose child holds a GPU's lock,
    the way a runner does."""
    (tmp_path / "main.py").write_text(_FAKE_MAIN)
    (tmp_path / "runner.py").write_text(_FAKE_RUNNER)
    path = os.path.join(transport.socket_dir(), "gpu_test.sock")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    scripts = [str(tmp_path / "main.py"), str(tmp_path / "runner.py")]
    main = subprocess.Popen(
        [sys.executable, *scripts, path, transport.socket_dir()],
        env=env,
        start_new_session=True,
    )
    sock = transport.daemon_socket(main.pid)
    try:
        # The state file, not the lock: each `daemon_alive` probe takes the lock
        # shared for a moment, and probed without pause it keeps the runner's
        # non-blocking exclusive take from ever landing.
        wait_until(
            lambda: (transport.daemon_state(path) or {}).get("pid"),
            "the runner's lock in the daemon's state",
        )
        assert transport.daemon_alive(path)
        st = transport.daemon_state(path)
        assert (
            st["daemon_pid"] == main.pid
            and st["state"] == "loading"
            and st["model"] == "toy-model"
        )
        # A daemon that was killed leaves its socket; the next one removes
        # it, and no live one's.
        left = pathlib.Path(transport.daemon_socket(_NO_PID))
        left.touch()
        preload.prune_daemon_files()
        assert not left.exists() and os.path.exists(sock)
        assert cli.main(["status"]) == 0
        shown = capsys.readouterr().out
        assert f"daemon pid {main.pid}: toy-model" in shown and "TP0: loading" in shown
        assert cli.main(["shutdown"]) == 0
        assert f"stopped daemon pid {main.pid}" in capsys.readouterr().out
        # Returns once the runner has exited, not when it let go of the lock.
        assert not transport.daemon_alive(path) and not preload._pid_running(st["pid"])
        assert main.wait(WAIT_S) == 0
        assert cli.main(["status"]) == 0
        assert "no weight cache daemon running" in capsys.readouterr().out
    finally:
        if main.poll() is None:
            os.killpg(main.pid, signal.SIGKILL)  # the main process and its runner


class _Daemon:
    """A daemon's socket with rank processes' weights behind it (threads
    here), built as run_daemon and _serve_rank build them: ``gpus`` maps a
    GPU's name to (payload, views, the storages at each place of its plan),
    ``keys`` to its rank's launch key (unnamed: {"rank": its index});
    ``moves``: its launches move the experts they map (EPLB)."""

    def __init__(self, name, gpus, keys=None, moves=False):
        d = transport.socket_dir()
        self.socket = os.path.join(d, f"daemon_{name}.sock")
        self.server = transport._Server(self.socket, "t", ranks=len(gpus), moves=moves)
        self.stop, self.holders, self.paths = threading.Event(), {}, {}
        self.locks = []
        for i, (gpu, (payload, views, *places)) in enumerate(gpus.items()):
            path = self.paths[gpu] = os.path.join(d, f"{gpu}.sock")
            # Held from before the load, as a rank holds its GPU's.
            lock = transport._DaemonLock(path, socket=self.socket)
            self.locks.append(lock)
            ours, theirs = multiprocessing.Pipe()
            self.server.add(
                os.path.basename(path), ours, (keys or {}).get(gpu, {"rank": i})
            )
            holder = self.holders[gpu] = transport._Holder(
                theirs, payload, views, "t", lock, places[0] if places else {}
            )
            lock.set_state("serving")
            threading.Thread(
                target=holder.serve, args=(self.stop.is_set,), daemon=True
            ).start()
            self.server.serves(os.path.basename(path))
        self.path = next(iter(self.paths.values()))

    def ask(self, path=None, **request):
        conn = transport._connect(path or self.path)
        request = {"v": transport.PROTOCOL, "who": "test", **request}
        transport._send(conn, request)
        return conn, transport._recv(conn)

    def get(self, path=None):
        path = path or self.path
        return self.ask(path, cmd="get", gpu=os.path.basename(path))

    def close(self):
        if self.stop.is_set():
            return  # closed by its test: another daemon may be at its paths by now
        self.stop.set()
        self.server.close()
        for lock in self.locks:
            lock.release()


@pytest.fixture
def daemons(cache_dir, monkeypatch):
    """Starts `_Daemon`s (its arguments), closed after the test with the
    session a launch of the test's opened on one."""
    started = []
    monkeypatch.setattr(session, "_control", None)

    def start(*args, **kwargs):
        started.append(_Daemon(*args, **kwargs))
        return started[-1]

    yield start
    # The test's end: a launch whose connection closes now leaves nothing to
    # load again, or that load would run on (and log) into the next test.
    for d in started:
        d.server.stopping = True
    session.close_session()
    # One the test's own last close started finishes while its ranks still serve.
    wait_until(
        lambda: not any(t.name == "weight-cache-settle" for t in threading.enumerate()),
        "the daemons' loads again",
    )
    for d in started:
        d.close()


@pytest.fixture
def one_gpu_daemon(daemons):
    return lambda views=None: daemons("t", {"gpu_t": ({"key": 1}, views or {})})


def test_idle_timeout_counts_connected_servers(one_gpu_daemon):
    d = one_gpu_daemon()
    idle, all_serving = threading.Event(), threading.Event()
    d.server.watch_idle(1, idle.set, all_serving)
    # The clock starts once every rank of the daemon serves.
    assert not idle.wait(1.6)
    # Connected before the clock starts, so no wait for the connection counts.
    conn, payload = d.get()
    assert payload["key"] == 1
    all_serving.set()
    assert not idle.wait(1.6)  # a connected server keeps the daemon
    assert transport._ping(d.path)["clients"] == 1
    conn.close()
    assert idle.wait(WAIT_S)
    assert transport._ping(d.path)["clients"] == 0
    # Stopping now: a server that arrives late is turned away.
    late, reply = d.get()
    assert "shutting down" in reply["error"]
    late.close()
    assert not os.path.exists(d.socket + f".{os.getpid()}.tmp")


def test_every_gpu_of_a_daemon_is_served_on_its_one_socket(daemons):
    d = daemons("two", {"gpu_a": ({"key": "a"}, {}), "gpu_b": ({"key": "b"}, {})})
    a, b = d.paths["gpu_a"], d.paths["gpu_b"]
    conn_a, payload_a = d.get(a)
    conn_b, payload_b = d.get(b)
    assert (payload_a["key"], payload_b["key"]) == ("a", "b")
    conn_b.close()
    wait_until(lambda: transport._ping(b)["clients"] == 0, "gpu_b's client gone")
    assert transport._ping(a)["clients"] == 1  # counted by GPU
    conn_a.close()
    # A GPU another daemon holds, and a server that speaks other messages.
    conn, reply = d.ask(cmd="get", gpu="gpu_c.sock")
    assert "no rank of this daemon holds gpu_c.sock" in reply["error"]
    conn.close()
    conn, reply = d.ask(cmd="get", gpu="gpu_a.sock", v=transport.PROTOCOL - 1)
    assert "restart it" in reply["error"]
    conn.close()


def test_a_ping_waits_once_for_all_the_ranks_that_are_busy(daemons, monkeypatch):
    # Seven ranks busy (a hand-out checksums first), a free one behind them:
    # one wait, inside the 5 s the status command gives a ping, however many
    # ranks there are, and the free one is still asked.
    d = daemons("busy", {f"gpu_{c}": ({"key": c}, {}) for c in "abcdefgh"})
    d.holders["gpu_h"].poisoned = [1]
    now, waits = [0.0], []

    class Busy:
        def acquire(self, timeout):
            waits.append(timeout)
            now[0] += timeout + 1  # busy past the wait it was given
            return False

    for gpu in sorted(d.server.holders)[:-1]:
        d.server.holders[gpu] = (d.server.holders[gpu][0], Busy())
    clock = SimpleNamespace(monotonic=lambda: now[0], sleep=time.sleep)
    with monkeypatch.context() as m:
        m.setattr(transport, "time", clock)  # this module's only
        said = transport._ping(d.paths["gpu_h"])
    assert len(waits) == 7 and 0 < waits[0] < 5 and not any(waits[1:])
    assert said["poisoned"] == 1


def test_a_launch_attaches_to_the_daemon_that_serves_it(daemons):
    held = {g: {"checkpoint": "c", "rank": i} for i, g in enumerate(("gpu_a", "gpu_b"))}
    gpus = {"gpu_a": ({"key": "a"}, {}), "gpu_b": ({"key": "b"}, {})}
    d = daemons("at", gpus, keys=held)
    names = [os.path.basename(p) for p in d.paths.values()]
    keys = dict(zip(names, held.values()))
    # Its ranks have not all taken their GPUs: asked again in a moment.
    d.server.ranks = 3
    conn, reply = d.ask(cmd="attach", launch="1_1.0", keys=keys)
    assert reply == {"fits": False, "starting": True}
    conn.close()
    d.server.ranks = 2
    # Another checkpoint, or other GPUs: it says why.
    other = {**keys, names[1]: {"checkpoint": "d", "rank": 1}}
    conn, reply = d.ask(cmd="attach", launch="1_1.0", keys=other)
    assert reply["fits"] is False and "checkpoint: daemon=c client=d" in reply["why"]
    conn.close()
    conn, reply = d.ask(cmd="attach", launch="1_1.0", keys={names[0]: keys[names[0]]})
    assert "it holds 2 GPU(s) and the launch runs on 1" in reply["why"][0]
    conn.close()
    # The launch it serves stays connected, and counts as a server from
    # then on: another launch cannot stop the daemon, its own ranks can.
    conn, reply = d.ask(cmd="attach", launch="1_1.0", keys=keys)
    assert reply == {"fits": True, "placement": {}}
    other = preload._hold_unused(d.path, "2_2.0", wait_s=0.2)
    assert "1 other running server" in other[1]
    hold, why = preload._hold_unused(d.path, "1_1.0", wait_s=0.2)
    assert why is None
    hold.close()
    conn.close()


def test_write_into_shared_weights_is_caught_after_the_writer_left(one_gpu_daemon):
    weights = torch.zeros(64, dtype=torch.uint8)
    d = one_gpu_daemon({1: weights})
    conn, payload = d.get()
    assert "error" not in payload
    weights[5] = 7  # the connected server writes into the shared weights
    conn.close()
    holder = d.holders["gpu_t"]
    wait_until(lambda: holder.poisoned, "the holder poisoned")  # checked once it left
    assert transport._ping(d.path)["poisoned"] == 1
    conn, payload = d.get()
    assert "changed since export" in payload["error"]
    conn.close()
    # Refused, so no server is counted as using it.
    wait_until(lambda: transport._ping(d.path)["clients"] == 0, "no client left")
    assert holder.clients == 0


def test_a_daemon_about_to_be_stopped_takes_no_server(one_gpu_daemon):
    nowhere = os.path.join(transport.socket_dir(), "gpu_none.sock")
    assert preload._hold_unused(nowhere, wait_s=0.2) == (None, None)  # no daemon
    d = one_gpu_daemon()
    conn, _ = d.get()
    hold, why = preload._hold_unused(d.path, wait_s=0.2)
    assert hold is None and "1 other running server" in why
    conn.close()
    hold, why = preload._hold_unused(d.path, "1_1.0", wait_s=5)  # once it has gone
    assert why is None
    # Held: a server that arrives before the stop is turned away...
    late, reply = d.get()
    assert "shutting down" in reply["error"]
    late.close()
    # ...and so is another launch that wants to stop it...
    assert "being stopped" in preload._hold_unused(d.path, "2_2.0", wait_s=0.2)[1]
    # ...but not another rank of the launch that holds it.
    second, why = preload._hold_unused(d.path, "1_1.0", wait_s=0.2)
    assert why is None
    hold.close()
    wait_until(lambda: d.server.holds == 1, "one hold")
    assert d.server.held_by is not None  # while one of them holds it
    second.close()  # let go without stopping it: it serves again
    wait_until(lambda: d.server.held_by is None, "the hold released")
    conn, payload = d.get()
    assert payload["key"] == 1
    conn.close()


def test_a_hold_whose_holder_went_before_the_reply_is_let_go(
    one_gpu_daemon, monkeypatch
):
    d = one_gpu_daemon()
    send = transport._send

    def reply_fails(conn, obj):
        if isinstance(obj, dict) and obj.get("held"):
            raise BrokenPipeError("the holder is gone")
        send(conn, obj)

    monkeypatch.setattr(transport, "_send", reply_fails)
    holder = transport._connect(d.path)
    send(holder, {"cmd": "hold", "v": transport.PROTOCOL, "by": "1_1.0"})
    assert holder.recv(16) == b""  # the daemon gave the request up
    holder.close()
    wait_until(lambda: d.server.held_by is None, "the hold released")
    conn, payload = d.get()  # so it serves, and can be held again
    assert payload["key"] == 1
    conn.close()


@pytest.fixture
def daemon_launch(cache_dir, monkeypatch):
    """run_daemon with its rank processes replaced by ones that never run:
    ``exits`` is each one's exit code, by name, for those that end at once;
    ``ready``: what the ranks say on the way; ``waits``: none ends by itself;
    ``at_start``: called as each one starts."""
    launch = SimpleNamespace(exits={}, procs=[], unsupported=[], ready=[])
    launch.eplb = launch.waits = False
    launch.at_start = lambda: None

    class Proc:
        pid = None

        def __init__(self, target, args, name):
            self.args, self.name, self.exitcode = args, name, None
            launch.procs.append(self)

        def start(self):
            launch.at_start()
            self.exitcode = launch.exits.get(self.name)
            # HIP's pageable-copy threshold as the rank process would start.
            self.pinned_min_xfer = os.environ.get("GPU_PINNED_MIN_XFER_SIZE")

        def is_alive(self):
            return self.exitcode is None

        def terminate(self):
            self.exitcode = -signal.SIGTERM

        def join(self, timeout=None):
            pass

        close = join

    class Ready:
        polls = 0

        def get(self, timeout):
            if launch.ready:
                return launch.ready.pop(0)
            if launch.waits:  # until the test ends a rank
                time.sleep(0.02)
                raise queue.Empty
            Ready.polls += 1
            if Ready.polls > 100:
                pytest.fail("run_daemon waits for ranks that never exit")
            raise queue.Empty

    class Engine(str):  # an engine's Config, told from the others by name
        eplb_enable = property(lambda self: launch.eplb)

    pc = SimpleNamespace(data_parallel_master_ip="127.0.0.1")
    config = SimpleNamespace(parallel_config=pc, tp_world_size=2, pcp_group_size=1)
    config.model, config.speculative_config = "m", None
    launch.config = config
    engine = SimpleNamespace(
        prepare_config=lambda model, **options: (config, None),
        layout_engines=lambda config: [(0, 0), (1, 1)],
        engine_config=lambda config, dp, local: Engine(f"dp{dp}"),
    )
    ctx = SimpleNamespace(Queue=Ready, Pipe=lambda: (None, None), Process=Proc)
    server = SimpleNamespace(
        watch_idle=lambda *a: None, close=lambda: launch.closed.append(1)
    )
    launch.closed, launch.server = [], server
    # A test of the server itself has it made as run_daemon makes it.
    launch.new_server = lambda path, label, ranks, moves: server
    launch.socket = "/nonexistent/daemon.sock"
    with atom_without_aiter() as load, monkeypatch.context() as m:
        daemon = launch.daemon = load("atom.model_loader.weight_cache.daemon")
        m.setattr(daemon.multiprocessing, "get_context", lambda kind: ctx)
        m.setattr(daemon, "daemon_socket", lambda pid: launch.socket)
        m.setattr(daemon, "prune_daemon_files", lambda: None)
        m.setattr(daemon, "compute_key", lambda config, rank: {"rank": rank})
        m.setattr(daemon, "_Server", lambda *a, **k: launch.new_server(*a, **k))
        m.setattr(signal, "signal", lambda *a: None)  # this process keeps its own
        store = SimpleNamespace(port=1)
        m.setattr(torch.distributed, "TCPStore", lambda *a, **k: store)
        m.setattr(daemon, "unsupported", lambda config: launch.unsupported)
        m.setattr(daemon, "prepare_config", engine.prepare_config)
        for name in ("layout_engines", "engine_config"):
            m.setattr(engine_core_mgr, name, getattr(engine, name))
        args = SimpleNamespace(model="m", _get_engine_kwargs=dict)
        launch.run = lambda placeholders=False: daemon.run_daemon(args, placeholders)
        yield launch


def test_a_daemon_runs_a_process_for_every_rank_of_every_engine(daemon_launch):
    daemon_launch.exits = {"WeightCache1": 0}
    daemon_launch.run()  # that rank's load cannot be cached: no failure
    ranks = [p.args[:2] for p in daemon_launch.procs]
    assert ranks == [(0, "dp0"), (1, "dp0"), (0, "dp1"), (1, "dp1")]
    # The others are stopped with it, and no server is taken meanwhile.
    stopped = -signal.SIGTERM
    assert [p.exitcode for p in daemon_launch.procs] == [stopped, 0, stopped, stopped]
    assert daemon_launch.server.stopping and daemon_launch.closed


def test_a_daemons_ranks_start_with_staged_pageable_copies(daemon_launch, monkeypatch):
    monkeypatch.delenv("GPU_PINNED_MIN_XFER_SIZE", raising=False)
    daemon_launch.exits = {"WeightCache1": 0}
    daemon_launch.run()
    never = str(4 * 1024 * 1024)
    assert [p.pinned_min_xfer for p in daemon_launch.procs] == [never] * 4
    assert "GPU_PINNED_MIN_XFER_SIZE" not in os.environ


def test_a_daemon_whose_rank_fails_exits_with_an_error(daemon_launch):
    daemon_launch.exits = {"WeightCache0": 0, "WeightCache2": 1}
    with pytest.raises(SystemExit) as exit_:
        daemon_launch.run()
    assert exit_.value.code == 1


@pytest.mark.parametrize("placeholders", [False, True])
def test_only_a_parallel_first_starts_daemon_hands_out_placeholders(
    daemon_launch, monkeypatch, placeholders
):
    launch, fills, held_all, held_at_start = daemon_launch, [], [], []
    ran_as = []
    # Not its environment's to say: the launch that starts it told it.
    monkeypatch.setenv("ATOM_PRELOAD", "1" if placeholders else "parallel")

    def fill(held, server, gpus, keys, loaders, all_serving):
        ran_as.append(threading.current_thread().name)
        fills.append((held, server, gpus, keys, loaders))
        held_all.append(all_serving.wait(WAIT_S))

    def last_rank_exits():  # once the main process has heard every rank
        try:
            wait_until(lambda: not launch.ready, "every rank heard")
        finally:
            launch.procs[1].exitcode = 0

    monkeypatch.setattr(launch.daemon, "_fill", fill)
    names = [f"gpu{i}" for i in range(4)]
    launch.server.add = launch.server.serves = lambda *a: None
    launch.server._changing = threading.Lock()
    fills_now = lambda: "weight-cache-fill" in [t.name for t in threading.enumerate()]
    at_start = lambda: (launch.server._changing.locked(), fills_now())
    launch.at_start = lambda: held_at_start.append(at_start())
    launch.ready = [("holds", i, gpu) for i, gpu in enumerate(names)]
    launch.ready += [("serves", i, None) for i in range(4)]
    launch.waits = True
    threading.Thread(target=last_rank_exits, daemon=True).start()
    launch.run(placeholders)
    # Its ranks are told as their processes start, each in its arguments.
    assert [p.args[-1] for p in launch.procs] == [placeholders] * 4
    # They hand out placeholders, and it writes their checkpoint meanwhile:
    # held for it from before any rank runs, so nothing else changes them.
    # Its thread starts after they have: their environment is one thread's.
    assert held_at_start == [(placeholders, False)] * 4
    assert launch.server.filling == launch.server._changing.locked() == placeholders
    if not placeholders:
        assert not fills
        return
    wait_until(lambda: held_all, "the fill told that every rank holds")
    assert ran_as == ["weight-cache-fill"]  # the name `fills_now` asks by
    ((held, server, gpus, keys, loaders),) = fills
    assert server is launch.server and held.config is launch.config
    assert keys == [{"rank": rank} for rank in (0, 1, 0, 1)]
    # What it writes into: the GPU each rank said it holds, once all serve
    # their placeholders; with the list a `load`'s write processes are kept in.
    assert gpus == names and held_all == [True] and loaders == []


def test_a_daemon_that_stops_leaves_a_loads_write_processes_to_it(
    daemon_launch, monkeypatch
):
    launch, reaped, seen = daemon_launch, threading.Event(), []

    class Writer:
        """A write process of `_load` as the daemon's shutdown may find it:
        not started (no pid), running, or closed by `_load`, which reaps its
        own (`multiprocessing.Process` then raises on any use)."""

        def __init__(self, pid, closed=False):
            self._pid, self.closed, self.ended = pid, closed, threading.Event()

        def _open(self):
            if self.closed:
                raise ValueError("process object is closed")

        @property
        def pid(self):
            self._open()
            return self._pid

        def is_alive(self):
            self._open()
            return self._pid is not None and not self.ended.is_set()

        def terminate(self):
            self._open()
            # By then the daemon takes no load: one that starts its write
            # processes past this finds that out (`_load`).
            seen.append(getattr(launch.server, "stopping", False))
            self.ended.set()

        def join(self, timeout=None):
            self._open()
            assert self._pid is not None, "can only join a started process"

        def close(self):
            self.closed = True

    running, unstarted, closed = Writer(7), Writer(None), Writer(8, closed=True)

    def load(held, model, server, gpus, keys, loaders, only, said, fill):
        loaders += [closed, unstarted, running]  # as `_load` lists its own
        # The ranks take as long to go as `_load` takes to reap its own.
        joining = threading.Event()
        launch.procs[0].join = lambda timeout=None: joining.set() or reaped.wait(WAIT_S)
        # A rank ends, also one that only starts now: the daemon stops.
        launch.exits["WeightCache1"] = 0
        launch.procs[1].exitcode = 0
        seen.append(running.ended.wait(WAIT_S))  # only told to end
        seen.append(joining.wait(WAIT_S))
        running.close()
        del loaders[:]
        reaped.set()
        return []

    def asked():  # a `load`, once the daemon runs its ranks
        try:
            wait_until(
                lambda: launch.procs and hasattr(launch.server, "load"),
                "the daemon running its ranks",
            )
            launch.server.load("/c")
        finally:
            launch.procs[1].exitcode = 0  # whatever happened: the daemon stops

    monkeypatch.setattr(launch.daemon, "_load", load)
    launch.waits = True
    threading.Thread(target=asked, daemon=True).start()
    launch.run()
    # Stopped as ever: its ranks ended, its socket closed. The write process
    # that ran was ended, once the daemon took no more loads, and left to its
    # load; the others were not touched.
    assert launch.server.stopping and launch.closed and reaped.is_set()
    assert seen == [True, True, True]
    assert not unstarted.ended.is_set() and not closed.ended.is_set()


def test_a_daemon_refuses_a_launch_the_cache_does_not_serve(daemon_launch):
    daemon_launch.unsupported = ["pipeline parallelism"]
    with pytest.raises(ValueError, match="pipeline parallelism"):
        daemon_launch.run()
    assert daemon_launch.procs == []


def test_a_daemons_main_process_serves_what_its_ranks_hold(daemon_launch, monkeypatch):
    launch, made, asked = daemon_launch, [], []
    launch.new_server = (
        lambda *a, **k: made.append(transport._Server(*a, **k)) or made[-1]
    )
    launch.socket = os.path.join(transport.socket_dir(), "daemon_w.sock")
    launch.eplb = launch.waits = True  # its servers move the experts they map
    gpus = [f"gpu_{i}.sock" for i in range(4)]
    # Each rank takes its GPU, then has loaded.
    launch.ready = [("holds", i, gpu) for i, gpu in enumerate(gpus)]
    launch.ready += [("serves", i, None) for i in range(4)]
    for name in ("_load", "_restore"):
        said = lambda *a, name=name, **k: asked.append((name, a, k)) or ["no"]
        monkeypatch.setattr(launch.daemon, name, said)
    ran = threading.Thread(target=launch.run, daemon=True)
    ran.start()
    try:
        wait_until(lambda: made and made[0].serving == set(gpus), "every GPU served")
        server = made[0]
        keys = [{"rank": rank} for rank in (0, 1, 0, 1)]
        assert (server.ranks, server.moves, server.model) == (4, True, "m")
        # Under the key a launch's main process has for each rank's GPU.
        assert server.keys == dict(zip(gpus, keys)) and set(server.holders) == set(gpus)
        # `load` and `restore` are the daemon's to do, for its launch, on the
        # GPUs and under the keys its ranks have.
        for cmd in ({"cmd": "load", "model": "/b"}, {"cmd": "restore"}):
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
                conn.connect(launch.socket)
                transport._send(conn, {"v": transport.PROTOCOL, **cmd})
                assert transport._recv(conn)["why"] == ["no"]
        (load, loaded, how), (restore, restored, _) = asked
        assert (load, restore) == ("_load", "_restore")
        assert loaded[1:5] == ("/b", server, gpus, keys) and loaded[6] is None
        assert how == {"fill": None}  # a `load` asked of it is no fill
        assert restored[:2] == (server, gpus)
    finally:
        launch.procs[0].exitcode = 0  # one rank goes: the daemon stops
        ran.join(WAIT_S)
    assert not ran.is_alive() and server.stopping
    assert not os.path.exists(launch.socket)


def test_a_daemon_lays_a_load_out_from_the_config_it_started_with(
    daemon_launch, monkeypatch
):
    launch, laid = daemon_launch, []
    layout = engine_core_mgr.layout_engines
    config = launch.config
    config.model, config.speculative_config = "/a", SimpleNamespace(model="/a")
    held = SimpleNamespace(config=config)
    # No Config is built from the other checkpoint: nothing of it runs.
    built = lambda *a, **k: pytest.fail("built")
    with monkeypatch.context() as m:  # undone before the fixture's own
        m.setattr(launch.daemon, "prepare_config", built)
        m.setattr(
            engine_core_mgr, "layout_engines", lambda c: laid.append(c) or layout(c)
        )
        launch.daemon._launch(held, "/b")
        config.speculative_config.model = "/d"
        launch.daemon._launch(held, "/b")
    same, apart = laid
    # A drafter given no path of its own is named where the model is; one given
    # a path keeps it. What the daemon started with stays, for the next load.
    assert (same.model, same.speculative_config.model) == ("/b", "/b")
    assert (apart.model, apart.speculative_config.model) == ("/b", "/d")
    assert config.model == "/a" and same is not config


def test_a_recorded_launchs_engine_arguments_are_given_as_a_copy():
    spec = SimpleNamespace(model="/d")
    engine = preload._Engine("/a", {"speculative_config": spec}, False)
    # A Config keeps and fills what it is given: the record stays as it is.
    given = engine._get_engine_kwargs()["speculative_config"]
    assert given is not spec and given.model == "/d"


def test_a_launchs_ranks_have_the_keys_its_daemon_has_for_them(
    daemon_launch, monkeypatch
):
    launch, laid = daemon_launch, []
    layout = engine_core_mgr.layout_engines
    key_of = lambda config, rank: {"engine": str(config), "rank": rank}
    gpus = [f"gpu{i}|0000:0{i}:00" for i in range(4)]
    # Undone here, before the fixture undoes what these stand on.
    with monkeypatch.context() as m:
        m.setattr(
            engine_core_mgr, "layout_engines", lambda c: laid.append(c) or layout(c)
        )
        m.setattr(launch.daemon, "compute_key", key_of)
        for name, fake in (
            ("compute_key", key_of),
            ("gpu_identities", lambda: gpus),
            # An engine's ranks on its own two GPUs.
            ("local_device_index", lambda config, rank: 2 * int(config[2]) + rank),
        ):
            m.setattr(session, name, fake)
        ranks = session._ranks(launch.config)
        held = SimpleNamespace(config=launch.config)
        _, _, keys = launch.daemon._launch(held, "m")
    # Rank for rank what the daemon's main process has: it serves the launch.
    assert [r.key for r in ranks] == keys and len(keys) == 4
    assert [r.gpu for r in ranks] == gpus
    assert [r.path for r in ranks] == [transport.gpu_path(gpu) for gpu in gpus]
    # Each on a copy: the launch's Config is its engine's to lay out, the
    # daemon's the one its next load starts from.
    assert laid[0] is not launch.config and laid[1] is not launch.config


def test_a_daemon_counts_only_its_own_process_on_the_gpu(tmp_path, monkeypatch):
    def fd(name, pdev, vram):
        (tmp_path / name).write_text(
            f"pos:\t0\ndrm-driver:\tamdgpu\ndrm-pdev:\t{pdev}\n"
            f"drm-memory-vram:\t{vram}\ndrm-memory-gtt:\t4136 KiB\n"
        )

    with atom_without_aiter() as load:
        daemon = load("atom.model_loader.weight_cache.daemon")
        (tmp_path / "3").write_text("pos:\t0\nflags:\t02\n")  # no GPU's
        fd("13", "0001:a5:00.0", "4347204 KiB")
        fd("14", "0001:c9:00.0", "2108 KiB")  # another GPU this process opened
        assert daemon._own_vram("0001:a5:00.0", str(tmp_path)) == 4347204 << 10
        assert daemon._own_vram("0000:0a:00.0", str(tmp_path)) is None
        # A kernel that does not say: what the allocator holds.
        monkeypatch.setattr(daemon, "gpu_pci_bdf", lambda device: "0000:0a:00.0")
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 7 << 20)
        asked = []
        monkeypatch.setattr(daemon, "_own_vram", lambda pdev: asked.append(pdev))
        assert daemon._own_device_memory(torch.device("cuda", 0)) == 7 << 20
        assert asked == ["0000:0a:00.0"]
        monkeypatch.setattr(daemon, "_own_vram", lambda pdev: 9 << 20)
        assert daemon._own_device_memory(torch.device("cuda", 0)) == 9 << 20


def test_a_daemon_rank_gives_its_holder_what_it_loaded(monkeypatch):
    weights = {1: torch.zeros(64, dtype=torch.uint8)}
    layer = {"params": {"w": {"storage": 1}}, "buffers": {}, "attrs": {}}
    served = []

    def get_model(config, device, load):
        load.key = {"rank": 0}
        export = {
            "unshippable": [],
            "plan": {"layers.0": layer},
            "views": dict(weights),
        }
        process = {"changes": [], "views": {}}
        load.rec = SimpleNamespace(export=export, process=process, built={}, model=None)
        load.rec.loaded = {"layers.0.w", "embed"}

    with atom_without_aiter() as load:
        daemon = load("atom.model_loader.weight_cache.daemon")
        for name, fake in (
            ("get_model", get_model),
            ("worker_process_name", lambda config, rank: "TP0"),
            ("_release_other_memory", lambda views, device, label: None),
            ("share_storages", lambda views: dict.fromkeys(views)),
            ("_Holder", lambda *args: served.append(args)),
            # On this GPU its process holds 5 MiB more than the weights.
            ("_own_device_memory", lambda device: 64 + (5 << 20)),
        ):
            monkeypatch.setattr(daemon, name, fake)
        lock = SimpleNamespace(set_state=lambda state, **info: None)
        cpu = torch.device("cpu")
        daemon._load_and_serve(SimpleNamespace(), 0, cpu, "conn", lock, 0.0, {}, False)
    ((conn, payload, views, label, its_lock, places),) = served
    # For a server's KV budget, which counts only the weights.
    assert payload["load_extra"] == 5 << 20 and set(views) == {1}
    # What its load wrote: a `load` into these weights has to write each again.
    assert payload["loaded"] == ["embed", "layers.0.w"]
    # The storages at each place of the plan (a server names the experts it
    # moves by place), and its GPU's lock, whose state names what it holds.
    assert places == {"layers.0": {1}} and its_lock is lock
    assert (conn, label) == ("conn", "TP0")


def test_a_daemon_rank_follows_eplb_moves_of_its_drafter(monkeypatch, cache_dir):
    # include_draft_layers: a server tells the drafter's moves at DRAFT_PLACE.
    # The holder must know those places, or it refuses the next hand-out.
    weights = {1: torch.zeros(64, dtype=torch.uint8)}
    drafts = {2: torch.zeros(64, dtype=torch.uint8)}
    layer = {"params": {"w": {"storage": 1}}, "buffers": {}, "attrs": {}}
    draft_layer = {"params": {"w": {"storage": 2}}, "buffers": {}, "attrs": {}}
    served = []

    def get_model(config, device, load):
        load.key = {"rank": 0}
        export = {"unshippable": [], "plan": {"layers.0": layer}, "views": weights}
        process = {"changes": [], "views": {}}
        load.rec = SimpleNamespace(export=export, process=process, built={}, model=None)
        load.rec.loaded = {"layers.0.w"}
        draft_export = {
            "unshippable": [],
            "plan": {"layers.0": draft_layer},
            "views": drafts,
        }
        load.draft = SimpleNamespace(
            export=draft_export,
            process={"changes": [], "views": {}},
            built={},
            loaded={"layers.0.w"},
        )

    with atom_without_aiter() as load:
        daemon = load("atom.model_loader.weight_cache.daemon")
        for name, fake in (
            ("get_model", get_model),
            ("worker_process_name", lambda config, rank: "TP0"),
            ("_release_other_memory", lambda views, device, label: None),
            ("share_storages", lambda views: dict.fromkeys(views)),
            ("_leave_out_shared", lambda d, target: []),
            ("_Holder", lambda *args: served.append(args)),
            ("_own_device_memory", lambda device: 0),
        ):
            monkeypatch.setattr(daemon, name, fake)
        lock = SimpleNamespace(set_state=lambda state, **info: None)
        daemon._load_and_serve(
            SimpleNamespace(), 0, torch.device("cpu"), "conn", lock, 0.0, {}, False
        )
        at = f"{daemon.DRAFT_PLACE}.layers.0"
    ((_, payload, views, _, _, places),) = served
    assert payload["draft"] is not None and set(views) == {1, 2}
    # The drafter's storages, at its place as a server names it.
    assert places == {"layers.0": {1}, at: {2}}
    # A server moves the drafter's experts and says so: the next hand-out
    # finds them as it left them, not changed by nobody.
    holder, _ = _holder(views, places)
    holder._connected(+1)
    holder._moves({"moving": {43: at}})
    views[2][:4] = 7
    holder._moves({"moved": {43: at}})
    assert holder._check() == [] and not holder._unknown
    holder.lock.release()


def test_a_parallel_first_starts_rank_holds_placeholders(monkeypatch):
    loads = []

    def get_model(config, device, load):
        loads.append(load.placeholders)
        load.key = {"rank": 0}
        export = {"unshippable": [], "plan": {}, "views": {}}
        process = {"changes": [], "views": {}}
        load.rec = SimpleNamespace(export=export, process=process, built={}, model=None)
        load.rec.loaded = set()

    with atom_without_aiter() as load:
        daemon = load("atom.model_loader.weight_cache.daemon")
        for name, fake in (
            ("get_model", get_model),
            ("worker_process_name", lambda config, rank: "TP0"),
            ("_release_other_memory", lambda views, device, label: None),
            ("share_storages", lambda views: dict.fromkeys(views)),
            ("_own_device_memory", lambda device: 0),
        ):
            monkeypatch.setattr(daemon, name, fake)
        lock = SimpleNamespace(set_state=lambda state, **info: None)
        # Whatever the environment says: the daemon's main process tells it.
        monkeypatch.setenv("ATOM_PRELOAD", "parallel")
        for placeholders in (False, True):
            args = (SimpleNamespace(), 0, torch.device("cpu"), None, lock, 0, {})
            holder, _ = daemon._load_and_serve(*args, placeholders)
            # Loaded as placeholders, and handed out unchecked until written.
            assert loads[-1] == holder.filling == placeholders


def test_dp_attention_gives_every_tp_rank_an_engine_config_of_its_own():
    # What a daemon lays its ranks out with (run_daemon), as CoreManager does.
    engine_config = engine_core_mgr.engine_config
    layout_engines = engine_core_mgr.layout_engines

    pc = SimpleNamespace(
        data_parallel_size=2,
        data_parallel_size_local=2,
        data_parallel_rank=0,
        data_parallel_rank_local=None,
        pipeline_parallel_rank=0,
        is_multinode_dp=False,
    )
    config = SimpleNamespace(
        parallel_config=pc,
        tensor_parallel_size=2,
        enable_dp_attention=True,
        pipeline_parallel_size=1,
        fake_eplb=False,
    )
    # DP attention: every TP rank is a DP rank of its own.
    assert layout_engines(config) == [(0, 0), (1, 1), (2, 2), (3, 3)]
    assert (pc.data_parallel_size, config.tensor_parallel_size) == (4, 1)
    # All on this node, which is what the cache reads as one it serves.
    assert pc.data_parallel_size_local == pc.data_parallel_size
    rank3 = engine_config(config, 3, 3).parallel_config
    assert (rank3.data_parallel_rank, rank3.data_parallel_rank_local) == (3, 3)
    assert pc.data_parallel_rank == 0  # a copy


# --------------------------------------------------------------------------
# The client's decisions (one rank; the daemon-facing calls replaced)
# --------------------------------------------------------------------------


_NO_PID = (1 << 22) + 1  # above any pid_max: a fake that can never be signalled


@pytest.fixture
def client():
    """The client module."""
    return client_module


class _Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(2), requires_grad=False)
        # Like attention/MoE layers: registered globally by name.
        config.compilation_config.static_forward_context["layers.0"] = self


_SESSION = {
    "launch": "1_1.0",
    "socket": "/nonexistent/daemon.sock",
    "pid": _NO_PID,
    "log": "daemon.log",
    "paths": ["/nonexistent/gpu.sock"],
}


def _config(session=_SESSION):
    """A rank's Config, with what its launch's main process found for it
    (``session``; None: no daemon)."""
    ctx = {"other": 1}
    return atom_config_double(
        model="/c",
        # A drafter inside the model's checkpoint.
        speculative_config=_spec(model="/c"),
        compilation_config=SimpleNamespace(static_forward_context=ctx),
        parallel_config=SimpleNamespace(data_parallel_size=1, data_parallel_rank=0),
        weight_cache_session=session and dict(session),
    )


def _from_cache(client, config=None, model_class=None):
    return client.load_from_cache(
        config or _config(), model_class or _Model, torch.device("cpu"), rank=0
    )


class _MoEModel(_Model):
    """A model with an MoE layer EPLB places, known by its id."""

    moe_layer = 3

    def __init__(self, config):
        super().__init__(config)
        self.moe = nn.Module()
        self.moe.layer_id = self.moe_layer


class _Conn:
    def recv(self, n):
        return b""

    def close(self):
        pass


@pytest.fixture
def loop(client, monkeypatch):
    """One rank's client with the daemon replaced: ``reasons`` is why this
    rank cannot use the weights of its launch's daemon (`_config`)."""
    calls = SimpleNamespace(reasons=[], stopped=0, built={}, conns=[], eplb=[])
    # EPLB, as a load from the daemon tells it: what it was told.
    told = SimpleNamespace(
        add_eplb_move_listener=lambda *listener: calls.eplb.append(listener),
        set_eplb_start_placement=calls.eplb.append,
    )
    monkeypatch.setitem(sys.modules, "atom.model_ops.eplb", told)
    payload = {
        "structure": {},
        "export": {"plan": {}, "storages": {}},
        "process": {"changes": [], "storages": {}},
        "draft": {
            "structure": {},
            "export": {"plan": {}, "storages": {}},
            "process": {"changes": [], "storages": {}},
            "loaded": ["mtp.0.w"],
        },
        "load_extra": 7 << 20,
    }

    def probe(me, session, key):
        calls.conns.append(None if calls.reasons else _Conn())
        return calls.conns[-1], payload, calls.reasons

    def stop(path):
        calls.stopped += 1

    for name, fn in {
        "_probe": probe,
        "_wait_serving": lambda me, session: False,
        # The fake pids must never be signalled.
        "_pid_running": lambda pid, created=None: False,
        "stop_daemon": stop,
        "_hold_unused": lambda path, launch: (None, None),
        # What needs the GPU stack: the launch's group, the real build, a key.
        "_runner": lambda config, device, rank: client._Runner(
            "TP0", "/nonexistent/gpu.sock", device, None
        ),
        "build_model": lambda config, model_class, device: model_class(config),
        "compute_key": lambda config, rank: {"rank": rank},
        "exported_structure": lambda built, export: calls.built,
        "apply_export": lambda model, export, device: 0,
        "apply_process": lambda export, device: 0,
        "_leftover_meta": lambda model: [],
        "_run_prepare_finalize": lambda model: 0,
    }.items():
        monkeypatch.setattr(client, name, fn)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a, **k: None)
    # What a rank keeps of the daemon it took its model from: this test's own.
    for name, value in (
        ("_draft", None),
        ("_load_extra", 0),
        ("_disk_drafter", None),
        ("_daemon", None),
    ):
        monkeypatch.setattr(client, name, value)
    return calls


def test_a_rank_maps_the_weights_of_the_launchs_daemon(loop, client):
    # Its Config says where the launch before left a layer's experts (layer
    # 43 is no layer of the model: its drafter's, say).
    config = _config({**_SESSION, "placement": {3: [1, 0], 43: [0, 1]}})
    model = _from_cache(client, config, _MoEModel)
    assert isinstance(model, _Model) and loop.stopped == 0
    # EPLB is told before its runtime starts: to tell the daemon, on the
    # connection the model came over, where it moves the experts of the model
    # as loaded; and the placement its layers start from.
    (moving, moved), start = loop.eplb
    experts = moving.__self__
    assert moved.__self__ is experts and experts._sock is loop.conns[-1]
    assert experts._places[id(model)] == "" and start == {3: [1, 0]}


def test_a_rank_of_a_launch_without_a_daemon_loads_from_disk(loop, client, monkeypatch):
    # ATOM_PRELOAD is off, the launch's main process found none it may use,
    # or there is no such process (a TP worker node builds no engine). Any
    # daemon there is left alone, and the rank leaves before it waits for the
    # others.
    for name in ("_runner", "_wait_serving", "_probe", "group_agree"):
        monkeypatch.setattr(client, name, lambda *a: pytest.fail("looked for one"))
    assert _from_cache(client, _config(session=None)) is None
    assert loop.stopped == 0 and not loop.eplb


class _Drafter:
    def __init__(self, config):
        self.model = _Model(config)

    def attach_to_target(self, target, loaded):
        self.attached = (target, loaded)


class _MoEDraftModel(_MoEModel):
    moe_layer = 43


class _MoEDrafter(_Drafter):
    def __init__(self, config):
        self.model = _MoEDraftModel(config)


def test_drafter_comes_from_the_daemon_the_model_came_from(loop, client, monkeypatch):
    monkeypatch.setattr(client, "construct_drafter", lambda c, d, r: _MoEDrafter(c))
    cpu = torch.device("cpu")
    config = _config({**_SESSION, "placement": {3: [1, 0], 43: [0, 1]}})
    target = _from_cache(client, config, _MoEModel)
    # Until the drafter is mapped from the daemon, only the model's layers
    # start where the daemon has them.
    assert loop.eplb[1] == {3: [1, 0]}
    drafter = client.load_drafter_from_cache(config, cpu, None, target, rank=0)
    assert drafter.attached == (target, {"mtp.0.w"})
    # The one the daemon holds: a `load` writes it too.
    assert client.disk_drafter_refusal() is None
    # EPLB's draft moves (include_draft_layers) are told to the daemon at the
    # drafter's place, and its draft layers start where the daemon has them.
    moving, _ = loop.eplb[0]
    sent = []
    monkeypatch.setattr(client, "_send", lambda sock, said: sent.append(said))
    moving({43: drafter.model})
    assert sent == [{"moving": {43: client.DRAFT_PLACE}}]
    assert loop.eplb[2:] == [{3: [1, 0], 43: [0, 1]}]
    # A module the daemon does not hold (a drafter read from disk) is not told.
    sent.clear()
    moving({44: torch.nn.Linear(1, 1)})
    assert sent == []
    # Taken once: a later drafter has nothing to map (a disk load follows).
    assert client.load_drafter_from_cache(config, cpu, None, target, rank=0) is None
    # One built differently loads from disk, after unregistering its meta build.
    target = _from_cache(client, config)
    loop.built = {"mtp.0": "another layer"}
    del config.compilation_config.static_forward_context["layers.0"]
    assert client.load_drafter_from_cache(config, cpu, None, target, rank=0) is None
    assert config.compilation_config.static_forward_context == {"other": 1}


def test_drafter_modules_left_out_come_from_attaching(loop, client, monkeypatch):
    made = []
    monkeypatch.setattr(
        client,
        "construct_drafter",
        lambda c, d, r: made.append(_Drafter(c)) or made[-1],
    )
    # The daemon left the drafter's embedding out: on meta until attached.
    monkeypatch.setattr(
        client,
        "_leftover_meta",
        lambda m: (
            ["embed.weight"] if made and not hasattr(made[-1], "attached") else []
        ),
    )
    config = _config()
    target = _from_cache(client, config)
    drafter = client.load_drafter_from_cache(
        config, torch.device("cpu"), None, target, rank=0
    )
    assert drafter is made[-1] and drafter.attached[0] is target


def test_a_rank_asks_the_daemon_for_its_gpus_weights(daemons, client):
    d = daemons("pr", {"gpu_a": ({"key": {"rank": 0}}, {})})
    me = client._Runner("TP0", d.path, torch.device("cpu"), None)
    found = {"launch": "1_1.0", "socket": d.socket, "pid": _NO_PID, "log": None}
    # For its launch and by its GPU: counted among that launch's servers.
    sock, payload, reasons = client._probe(me, found, {"rank": 0})
    assert reasons == [] and payload == {"key": {"rank": 0}}
    gpu = os.path.basename(d.path)
    wait_until(lambda: d.server.clients[gpu] == 1, "one client of the GPU")
    assert d.server.users == {"1_1.0": 1}
    sock.close()
    wait_until(lambda: not d.server._users(), "the daemon without users")
    # Weights loaded for another shard: why, and no connection is kept.
    sock, payload, reasons = client._probe(me, found, {"rank": 1})
    assert sock is None and "rank: daemon=0 client=1" in reasons
    wait_until(lambda: not d.server._users(), "the daemon without users")


def test_a_rank_takes_only_the_daemon_the_launch_found(client, monkeypatch, tmp_path):
    me = client._Runner("TP0", str(tmp_path / "gpu.sock"), None, None)
    session = {**_SESSION, "paths": [me.path]}
    monkeypatch.setattr(client, "_fetch", lambda *a: pytest.fail("took its weights"))
    # It exited before it served: its memory may still be in use.
    _, _, reasons = client._probe(me, session, {})
    assert "exited before serving" in reasons[0]
    # Another daemon holds the GPU (one an aborted launch left starting).
    for module in (client, preload):
        monkeypatch.setattr(module, "daemon_alive", lambda path: True)
    monkeypatch.setattr(preload, "daemon_state", lambda path: {"socket": "/other.sock"})
    _, _, reasons = client._probe(me, session, {})
    assert "another daemon holds this GPU" in reasons[0]


def test_no_rank_stops_a_daemon_another_rank_must_keep(client, monkeypatch):
    monkeypatch.setattr(client, "daemon_alive", lambda path: False)
    hold = SimpleNamespace(closed=False)
    hold.close = lambda: setattr(hold, "closed", True)
    held_by = []
    monkeypatch.setattr(
        client,
        "_hold_unused",
        lambda path, launch: held_by.append(launch) or (hold, None),
    )  # fine here...
    monkeypatch.setattr(
        client, "group_agree", lambda ok, group: False
    )  # ...not elsewhere
    monkeypatch.setattr(
        client, "_stop_and_reclaim", lambda *a: pytest.fail("stopped before agreeing")
    )
    me = client._Runner("TP0", "/x.sock", None, None)
    with pytest.raises(RuntimeError):
        client._stop_together(me, [], False, _SESSION)
    assert held_by == ["1_1.0"]  # as a rank of its launch, with the others
    assert hold.closed  # let go: the daemon it keeps serves again


def test_a_rank_that_cannot_stop_its_daemon_fails_with_the_others(client, monkeypatch):
    hold = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(client, "_hold_unused", lambda path, launch: (hold, None))
    agreed = []
    monkeypatch.setattr(
        client, "group_agree", lambda ok, group: agreed.append(ok) or ok
    )

    def stuck(*a):
        raise RuntimeError("it has not exited")

    monkeypatch.setattr(client, "_stop_and_reclaim", stuck)
    me = client._Runner("TP0", "/x.sock", None, None)
    # Told to every rank: none loads from disk beside a daemon that stays.
    with pytest.raises(preload._InUse, match="could not stop the daemon: it has not"):
        client._stop_together(me, [], False, _SESSION)
    assert agreed == [True, False]


def test_a_rank_waits_for_the_memory_of_the_daemon_it_stopped(client, monkeypatch):
    waited = []
    monkeypatch.setattr(client, "await_freed", lambda used, *a: waited.append(a))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1, 3))
    gpu = torch.device("cuda", 0)
    # A daemon of another layout: the GPUs it never held have nothing to free.
    monkeypatch.setattr(client, "stop_daemon", lambda path: None)
    client._stop_and_reclaim("/x.sock", gpu, False)
    assert not waited
    # One it stopped, or that held the GPU while this launch waited: from
    # what was in use there before the stop (the size unknown: it loaded).
    monkeypatch.setattr(client, "stop_daemon", lambda path: 7)
    client._stop_and_reclaim("/x.sock", gpu, False)
    monkeypatch.setattr(client, "stop_daemon", lambda path: None)
    client._stop_and_reclaim("/x.sock", gpu, True)
    assert waited == [(2, 0, gpu)] * 2


def test_drafter_that_cannot_attach_loads_from_disk(loop, client, monkeypatch):
    class Broken(_Drafter):
        def attach_to_target(self, target, loaded):
            raise RuntimeError("no such module")

    monkeypatch.setattr(client, "construct_drafter", lambda c, d, r: Broken(c))
    config = _config()
    target = _from_cache(client, config)
    del config.compilation_config.static_forward_context["layers.0"]
    cpu = torch.device("cpu")
    assert client.load_drafter_from_cache(config, cpu, None, target, rank=0) is None
    assert config.compilation_config.static_forward_context == {"other": 1}


def test_a_daemon_that_is_its_containers_init_is_not_stopped(monkeypatch):
    monkeypatch.setattr(preload, "daemon_alive", lambda path: True)
    monkeypatch.setattr(
        preload, "daemon_state", lambda path: {"pid": os.getpid(), "daemon_pid": 1}
    )
    monkeypatch.setattr(preload, "_ancestors", lambda pid: [1])
    monkeypatch.setattr(os, "kill", lambda *a: pytest.fail("signalled PID 1"))
    with pytest.raises(RuntimeError, match="PID 1"):
        preload.stop_daemon("/x.sock")


def test_preload_reads_on_and_off_as_a_flag_does(monkeypatch):
    for value, mode in (
        ("", "off"),
        ("0", "off"),
        ("false", "off"),
        ("no", "off"),
        (" Off ", "off"),
        ("1", "server"),
        ("true", "server"),
        ("daemon", "daemon"),
        (" Parallel", "parallel"),
    ):
        monkeypatch.setenv("ATOM_PRELOAD", value)
        assert envs.ATOM_PRELOAD == mode
    monkeypatch.setenv("ATOM_PRELOAD", "deamon")
    with pytest.raises(ValueError, match="ATOM_PRELOAD"):
        _ = envs.ATOM_PRELOAD


def test_a_launch_that_cannot_be_recorded_goes_without_the_cache(
    cache_dir, monkeypatch
):
    def taken():  # e.g. another user made the directory first
        raise PermissionError("not this user's directory")

    monkeypatch.setattr(preload, "socket_dir", taken)
    # No launch: the server starts all the same.
    assert preload.record_launch("m", {"tp": 2}, False) is None


def test_socket_dir_must_be_private(monkeypatch):
    d = tempfile.mkdtemp(dir="/tmp")
    try:
        os.chmod(d, 0o755)
        monkeypatch.setattr(transport, "_DIR", d)
        with pytest.raises(PermissionError):
            transport.socket_dir()
        assert stat.S_IMODE(os.stat(d).st_mode) == 0o755  # left as it was
        os.chmod(d, 0o700)
        assert transport.socket_dir() == d
    finally:
        os.rmdir(d)


@pytest.mark.parametrize("gone", [False, True])
def test_a_daemon_a_rank_cannot_use_is_stopped_for_a_disk_load(loop, client, gone):
    # Its weights do not fit (e.g. it loaded under a setting the key does not
    # list), or it is gone (it found its load uncacheable and exited).
    loop.built = {} if gone else {"layers.0": "another layer"}
    loop.reasons = ["the weight cache daemon does not hold this GPU"] * gone
    config = _config()
    assert _from_cache(client, config) is None  # a disk load follows
    # Stopped: by that its main process learns the launch has no daemon's
    # weights (session.serve_notices). EPLB is told nothing: the placement
    # the daemon kept is not that of weights read from disk.
    assert loop.stopped == 1 and not loop.eplb
    # The meta-built model is unregistered, so the disk load can build it again.
    assert config.compilation_config.static_forward_context == {"other": 1}


def test_loads_from_disk_when_the_model_cannot_be_built_on_meta(loop, client):
    class Broken(nn.Module):
        def __init__(self, config):
            super().__init__()
            config.compilation_config.static_forward_context["layers.0"] = self
            raise RuntimeError("reads a parameter's value")

    config = _config()
    assert client.load_from_cache(config, Broken, torch.device("cpu"), rank=0) is None
    assert config.compilation_config.static_forward_context == {"other": 1}


def test_drafter_state_that_cannot_be_applied_loads_from_disk(
    loop, client, monkeypatch
):
    monkeypatch.setattr(client, "construct_drafter", lambda c, d, r: _Drafter(c))

    def broken(export, device):
        raise RuntimeError("a global the daemon's load set cannot be set here")

    config = _config()
    target = _from_cache(client, config)
    monkeypatch.setattr(client, "apply_process", broken)
    cpu = torch.device("cpu")
    assert client.load_drafter_from_cache(config, cpu, None, target, rank=0) is None
    # A drafter from the model's checkpoint, in this process's memory: a
    # `load` of another checkpoint would leave it, so its runner takes none.
    assert "loaded from disk here" in client.disk_drafter_refusal()


def test_a_standalone_drafter_loaded_from_disk_says_nothing_itself(
    loop, client, monkeypatch
):
    monkeypatch.setattr(client, "construct_drafter", lambda c, d, r: _Drafter(c))
    config = _config()
    config.speculative_config = _spec(True, model="/d")  # --draft-model
    target = _from_cache(client, config)
    loop.built = {"mtp.0": "another layer"}  # the daemon's cannot be used here
    del config.compilation_config.static_forward_context["layers.0"]
    cpu = torch.device("cpu")
    assert client.load_drafter_from_cache(config, cpu, None, target, rank=0) is None
    # A checkpoint of its own: no write of the model's changes what it is of,
    # and its launch takes no other checkpoint (the daemon refuses that).
    assert client.disk_drafter_refusal() is None


def test_ranks_agree_before_the_drafters_moe_setup(loop, client, monkeypatch):
    monkeypatch.setattr(client, "construct_drafter", lambda c, d, r: _Drafter(c))
    config = _config()
    target = _from_cache(client, config)
    order = []
    for name, step in (("apply_process", "state"), ("_run_prepare_finalize", "moe")):
        monkeypatch.setattr(client, name, lambda *a, step=step: order.append(step) or 0)
    monkeypatch.setattr(
        client, "group_agree", lambda ok, group: order.append("agree") or ok
    )
    client.load_drafter_from_cache(config, torch.device("cpu"), None, target, rank=0)
    # The setup is a collective: a rank whose state failed must keep the
    # others out of it.
    at = order.index("state")
    assert order[at : at + 3] == ["state", "agree", "moe"]


def test_a_rank_leaves_a_daemon_other_servers_use(loop, client, monkeypatch):
    monkeypatch.setattr(
        client,
        "_hold_unused",
        lambda path, launch: (None, "1 other running server(s) use it"),
    )
    loop.reasons = ["atom/model_loader/loader.py:load_model"]
    with pytest.raises(RuntimeError, match="other running server"):
        _from_cache(client)
    assert loop.stopped == 0


def test_a_server_that_is_its_containers_init_goes_without_the_cache(
    cache_dir, monkeypatch
):
    # Its exit stops the container, and the daemon in it.
    monkeypatch.setattr(os, "getpid", lambda: 1)
    assert preload.record_launch("m", {"tp": 2}, False) is None
    assert not list(cache_dir.glob("launch_*"))


def _launch_config(**settings):
    config = SimpleNamespace(
        runner_qualname="atom.model_engine.model_runner.ModelRunner",
        fake_eplb=False,
        online_quant_config=None,
        pipeline_parallel_size=1,
        sequence_parallel_size=1,
        parallel_config=SimpleNamespace(
            data_parallel_size=1, data_parallel_size_local=1, data_parallel_rank=0
        ),
        is_multinode_tp=False,
        enable_dwdp=False,
    )
    vars(config).update(settings)
    return config


@pytest.mark.parametrize("placeholders", [False, True])
def test_a_launch_the_cache_does_not_serve_loads_from_disk(
    launch, monkeypatch, placeholders
):
    monkeypatch.setattr(session, "unsupported", preload.unsupported)
    monkeypatch.setattr(session, "_ranks", lambda c: pytest.fail("looked for one"))
    # Nor is it recorded: there is no daemon to start with the record.
    monkeypatch.setattr(session, "record_launch", lambda *a: pytest.fail("recorded"))
    # Asked first: what a parallel first start does not take is not, with EPLB.
    config = _launch_config(is_multinode_tp=True, eplb_enable=True)
    assert session.open_session(config, "m", {}, placeholders) is False
    assert "tensor parallelism across nodes" in launch.off[0] and launch.spawned == 0
    assert preload.unsupported(_launch_config()) == []
    both = _launch_config(runner_qualname="x.Runner", fake_eplb=True)
    assert preload.unsupported(both) == ["x.Runner", "--fake-eplb"]
    split = _launch_config(sequence_parallel_size=2, pipeline_parallel_size=2)
    assert preload.unsupported(split) == [
        "pipeline parallelism",
        "sequence parallelism",
    ]


def test_a_dwdp_launch_loads_from_disk():
    """DWDP exports its expert slices to its peers over CUDA IPC; torch does
    not export a slice mapped from a daemon's memory."""
    assert preload.unsupported(_launch_config(enable_dwdp=True)) == ["--enable-dwdp"]


def test_every_rank_finds_the_same_launch_unsupported():
    def dp(size, local, rank):
        pc = SimpleNamespace(
            data_parallel_size=size,
            data_parallel_size_local=local,
            data_parallel_rank=rank,
        )
        return preload.unsupported(_launch_config(parallel_config=pc))

    # A worker's config holds its own rank: that is not another node's.
    assert dp(2, 2, 0) == dp(2, 2, 1) == []
    assert dp(4, 2, 0) == dp(4, 2, 2) == ["data parallelism across nodes"]


def test_streaming_online_quantization_goes_without_the_cache(monkeypatch):
    # It swaps parameters, which the daemon's diff of the load holds on to.
    quant = _launch_config(online_quant_config={"global_quant_config": "ptpc_fp8"})
    assert preload.unsupported(quant) == []
    monkeypatch.setenv("ATOM_ONLINE_QUANT_STREAMING", "1")
    assert preload.unsupported(quant) == ["streaming online quantization"]
    assert preload.unsupported(_launch_config()) == []  # nothing to stream


def test_the_daemons_progress_bar_is_read_from_its_log(client, tmp_path):
    log = tmp_path / "daemon.log"
    bar = "Loading safetensors shards[/m]: %3d%%|###  | %d/160 [00:01<00:02, 5.9it/s]"
    drawn = "\r".join(bar % (p, p) for p in (0, 12, 47))
    log.write_bytes(drawn.encode() + b"[atom 00:00:01] another process\n")
    assert client._load_bar(str(log)) == bar % (47, 47)  # the last one, alone
    assert client._load_bar(None) == ""  # a daemon started by hand
    assert client._load_bar(str(tmp_path / "none.log")) == ""


def test_rank_0_draws_the_daemons_bar_while_it_waits(client, monkeypatch, capsys):
    bars = iter(["bar  10%|#  | 1/10 [a]", "bar 100%|###| 10/10 [b]"])
    monkeypatch.setattr(client, "_load_bar", lambda log: next(bars, ""))
    states = iter(["loading", "loading", "serving"])  # two looks at the log
    monkeypatch.setattr(client, "daemon_alive", lambda path: True)
    monkeypatch.setattr(client, "daemon_state", lambda path: {"state": next(states)})
    monkeypatch.setattr(client, "_pid_running", lambda pid, created=None: True)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    me = client._Runner("TP0", "/nonexistent/gpu.sock", torch.device("cpu"), None)
    assert client._wait_serving(me, _SESSION) is True
    # As a disk load's own bar: redrawn in place, a new line once it is full.
    assert capsys.readouterr().err == (
        "\r[weight-cache] daemon: bar  10%|#  | 1/10 [a]"
        "\r[weight-cache] daemon: bar 100%|###| 10/10 [b]\n"
    )


@pytest.mark.parametrize(
    "steps, held",
    [
        (["serves"], True),  # the launch found it loading
        # The one the launch started has yet to take the GPUs, then loads...
        (["takes the GPUs", "serves"], True),
        (["exits"], False),  # ... or exits before it does
    ],
)
def test_a_rank_waits_until_the_daemon_holds_every_gpus_weights(
    client, monkeypatch, tmp_path, steps, held
):
    me = client._Runner("TP0", str(tmp_path / "gpu0.sock"), torch.device("cpu"), None)
    other = str(tmp_path / "gpu1.sock")  # another rank's
    steps = list(steps)
    # Whether the daemon holds the GPUs, and whether its main process runs.
    now = SimpleNamespace(alive=steps[0] == "serves", running=True, state="loading")

    def step(seconds):  # between two looks
        what = steps.pop(0)
        if what == "serves":
            now.state = "serving"
        elif what == "takes the GPUs":
            now.alive = True
        else:
            now.running = False

    looks = []
    monkeypatch.setattr(
        client, "daemon_alive", lambda path: looks.append(path) or now.alive
    )
    monkeypatch.setattr(client, "daemon_state", lambda path: {"state": now.state})
    monkeypatch.setattr(client, "_pid_running", lambda pid, created=None: now.running)
    clock = SimpleNamespace(monotonic=time.monotonic, sleep=step)
    monkeypatch.setattr(client, "time", clock)  # this module's only
    session = {**_SESSION, "log": None, "paths": [me.path, other]}
    assert client._wait_serving(me, session) is held
    # Every rank waits for all of them (none is held: nothing to wait for).
    assert not steps and (other in looks) is held


def test_a_markov_head_built_ahead_of_its_weights_arms_lossless_sampling(monkeypatch):
    with atom_without_aiter() as load:
        lossless = load("atom.spec_decode.dspark_lossless")
        asked = []

        def supported(w1, w2):
            asked.extend([w1, w2])

        monkeypatch.setattr(
            load("atom.model_ops.spec_sampling.draft.dspark_markov_sample"),
            "sampled_weights_unsupported",
            supported,
        )
        monkeypatch.setattr(lossless, "AITER_TOPK_TOPP_AVAILABLE", True)
        monkeypatch.setattr(lossless, "get_pcp_world_size", lambda: 1)
        monkeypatch.setattr(lossless, "get_gfx_runtime", lambda: "gfx950")
        meta = [
            torch.empty(8, 4, dtype=torch.bfloat16, device="meta") for _ in range(2)
        ]
        head = SimpleNamespace(
            markov_w1=SimpleNamespace(weight=meta[0]),
            markov_w2=SimpleNamespace(weight=meta[1]),
        )
        drafter = SimpleNamespace(
            config=SimpleNamespace(
                torch_dtype=torch.bfloat16,
                kv_transfer_config={},
                enable_rapidserve=False,
                disagg_is_decode=False,
                pipeline_parallel_size=1,
            ),
            draft_tokens_per_seq=5,
            mtp_k=5,
            is_block_drafter=True,
            device=torch.device("cpu"),
            model=SimpleNamespace(markov_head=head, draft_block_has_anchor=False),
        )
        base = load("atom.models.dspark_draft").DSparkDraftModel
        drafter.model.lossless_draft_unsupported = types.MethodType(
            base.lossless_draft_unsupported, drafter.model
        )
        assert lossless.lossless_unsupported_reason(drafter) is None
        # A server builds its drafter on meta and maps the weights onto its
        # device: the question is put for weights like them there.
        assert [(w.device, w.dtype, w.shape[1:]) for w in asked] == [
            (drafter.device, torch.bfloat16, torch.Size([4]))
        ] * 2


def test_uncacheable_loads_are_remembered_until_shutdown(cache_dir, capsys):
    key_a, key_b = {"rank": 0, "quant": "a"}, {"rank": 0, "quant": "b"}
    why = ["layers.0.workspace: a dataclass with __slots__"]
    assert preload.uncacheable(key_a) is None and preload.uncacheable_marks() == []
    preload.mark_uncacheable(key_a, why)
    assert preload.uncacheable(key_a) == why and preload.uncacheable(key_b) is None
    assert len(preload.uncacheable_marks()) == 1  # whichever load's
    assert cli.main(["shutdown"]) == 0
    assert "forgot" in capsys.readouterr().out
    assert preload.uncacheable(key_a) is None and preload.uncacheable_marks() == []


def test_a_launch_starts_its_daemon_first_only_with_nothing_in_the_cache_directory(
    cache_dir, monkeypatch
):
    did = []
    started = {"pid": _NO_PID, "log": None, "created": 1.0}
    monkeypatch.setattr(session, "_mine", [])
    monkeypatch.setattr(
        session, "_spawn_daemon", lambda launch: did.append("started") or started
    )
    monkeypatch.setattr(session, "_ranks", lambda config: did.append("ranks") or [])

    def order():
        del did[:]
        assert session._launch_session(None, "1_1.0")["started"]
        return did

    assert order() == ["started", "ranks"]
    # A mark of any load: whether it is this launch's, its keys tell.
    preload.mark_uncacheable({"rank": 9}, ["layers.0.workspace"])
    assert order() == ["ranks", "started"]
    assert preload.forget_uncacheable() == 1 and order() == ["started", "ranks"]
    # A daemon on any GPU: whether that is one of the launch's, its GPUs tell.
    path = os.path.join(transport.socket_dir(), "gpu_other.sock")
    lock = transport._DaemonLock(path, name="TP0", model="m", daemon_pid=_NO_PID)
    try:
        assert order() == ["ranks", "started"]
    finally:
        lock.release()
    assert order() == ["started", "ranks"]


def test_a_daemon_whose_load_cannot_be_shared_records_it_and_exits(
    cache_dir, monkeypatch
):
    key = {"rank": 0, "checkpoint": "c"}
    why = ["layers.0.workspace: a dataclass with __slots__"]

    def get_model(config, device, load):
        load.key = {"rank": 0, "checkpoint": "c", "quant": "as the rank has it"}
        load.rec = SimpleNamespace(export={"unshippable": why}, process={})

    with atom_without_aiter() as load:
        daemon = load("atom.model_loader.weight_cache.daemon")
        monkeypatch.setattr(daemon, "get_model", get_model)
        monkeypatch.setattr(daemon, "worker_process_name", lambda config, rank: "TP0")
        with pytest.raises(SystemExit) as exit_:
            daemon._load_and_serve(
                SimpleNamespace(), 0, torch.device("cpu"), None, None, 0.0, key, False
            )
    # By design, so the daemon's main process reports no failure (run_daemon).
    assert exit_.value.code == 0
    # Under the key a launch's main process has for that rank: it looks there.
    assert preload.uncacheable(key) == why


# --------------------------------------------------------------------------
# A launch's decisions, in its main process (the daemon-facing calls replaced)
# --------------------------------------------------------------------------

_GPUS = ["/x/gpu0.sock", "/x/gpu1.sock"]
_STATE = {"daemon_pid": 7, "socket": "/x/daemon_7.sock", "log": "d.log", "bytes": 4}
_AHEAD = {"pid": _NO_PID, "log": "daemon.log", "created": 1.0}  # what `launch` starts


@pytest.fixture
def launch(monkeypatch):
    """A two-rank launch's main process with the daemons replaced: ``held``
    maps the GPUs a daemon holds to its state, ``unfit`` is why that daemon
    does not serve the launch, ``in_use`` why it must not be stopped,
    ``marks`` the loads found uncacheable, by rank."""
    calls = SimpleNamespace(
        held={}, unfit=[], in_use=None, marks={}, spawned=0, stopped=[], off=[]
    )
    calls.attached = []  # the sockets it asked
    calls.recorded = []  # whether each launch it recorded asked for a parallel start
    calls.did = []  # in order: a daemon started, the launch's ranks asked for
    calls.ended = []  # the daemons it started and then went without
    # The engine's Config: where the launch's ranks find what it decided.
    calls.config = atom_config_double()
    # No mono kernels: a launch a parallel first start takes.
    monkeypatch.setenv("ATOM_MONO_ENABLE", "0")
    ranks = [
        session._Rank(_GPUS[i], f"gpu{i}|0000:0{i}:00", {"rank": i}) for i in range(2)
    ]

    def spawn(launch):
        calls.spawned += 1
        calls.did.append("started")
        return dict(_AHEAD)

    def attach(sock, ranks, launch, until_written):
        assert not until_written  # a daemon it finds: asked as any launch asks
        calls.attached.append(sock)
        return calls.unfit

    def record(model, kwargs, placeholders):
        calls.recorded.append(placeholders)
        return "1_1.0"

    for name, fn in {
        "record_launch": record,
        "unsupported": lambda config: [],
        "_ranks": lambda config: calls.did.append("ranks") or ranks,
        # Any GPU here, the launch's or not; any load's mark.
        "running_daemons": lambda: list(calls.held),
        "uncacheable_marks": lambda: list(calls.marks),
        "stop_started": calls.ended.append,
        "daemon_alive": lambda path: path in calls.held,
        "daemon_state": lambda path: calls.held.get(path),
        "_attach": attach,
        "_hold_unused": lambda path, launch: (None, calls.in_use),
        "stop_daemon": lambda path: calls.stopped.append(path) or 7,
        "vram_used": lambda gpu: None,
        "uncacheable": lambda key: calls.marks.get(key["rank"]),
        "_spawn_daemon": spawn,
        "daemon_socket": lambda pid: f"/x/daemon_{pid}.sock",
        "_off": calls.off.append,
        # What a launch leaves there is this test's own.
        "_session": None,
    }.items():
        monkeypatch.setattr(session, name, fn)
    return calls


def test_a_launch_with_no_daemon_on_its_gpus_starts_one(launch):
    assert session.open_session(launch.config, "m", {}, False) is True
    found = launch.config.weight_cache_session  # for its ranks
    assert launch.spawned == 1 and not launch.stopped and not launch.off
    assert found["started"] and found["paths"] == _GPUS and found["launch"] == "1_1.0"
    assert (found["pid"], found["socket"]) == (_NO_PID, f"/x/daemon_{_NO_PID}.sock")
    # Nothing here to find: started before the launch's GPUs and keys are asked.
    assert launch.did == ["started", "ranks"] and not launch.ended


@pytest.mark.parametrize("here", ["a daemon on other GPUs", "another load's mark"])
def test_a_launch_looks_before_it_starts_one_where_something_is_here(launch, here):
    if here == "a daemon on other GPUs":
        launch.held = {"/x/gpu9.sock": _STATE}
    else:
        launch.marks = {9: ["layers.0.workspace: a dataclass with __slots__"]}
    assert session.open_session(launch.config, "m", {}, False) is True
    # Whether it is on the launch's GPUs, or of its load, its ranks tell.
    assert launch.did == ["ranks", "started"] and launch.spawned == 1
    assert launch.config.weight_cache_session["started"] and not launch.attached


@pytest.mark.parametrize("placeholders", [False, True])
def test_a_daemon_started_ahead_is_not_looked_for_on_the_gpus_it_takes(
    launch, monkeypatch, placeholders
):
    # By the time the launch's GPUs are known its own daemon may hold them.
    monkeypatch.setattr(session, "daemon_alive", lambda path: True)
    monkeypatch.setattr(session, "daemon_state", lambda path: _STATE)
    assert session.open_session(launch.config, "m", {}, placeholders) is True
    found = launch.config.weight_cache_session
    assert launch.spawned == 1 and not launch.attached and not launch.stopped
    # The one it started: a parallel first start takes its placeholders.
    takes = found.get("placeholders")
    assert found["pid"] == _NO_PID and takes is (placeholders or None)


@pytest.mark.parametrize("placeholders", [False, True])
@pytest.mark.parametrize("ahead", [True, False])
@pytest.mark.parametrize("why", ["no GPU could be asked", "cannot share"])
def test_a_daemon_started_ahead_is_stopped_when_the_launch_goes_without(
    launch, monkeypatch, caplog, why, ahead, placeholders
):
    ranks = session._ranks

    def meanwhile(config):
        if why == "no GPU could be asked":
            raise RuntimeError(why)
        # Its load is found uncacheable by another's daemon since it looked.
        launch.marks[1] = ["layers.0.workspace: a dataclass with __slots__"]
        return ranks(config)

    monkeypatch.setattr(session, "_ranks", meanwhile)
    if not ahead:
        launch.held = {"/x/gpu9.sock": _STATE}  # looked for first: none started
    with caplog.at_level("WARNING", logger="atom"):
        assert session.open_session(launch.config, "m", {}, placeholders) is False
    # Its disk load needs the GPUs that daemon would take.
    assert launch.ended == [_AHEAD] * ahead and launch.spawned == ahead
    assert launch.config.weight_cache_session is None and len(launch.off) == 1
    # Said with its pid, its log and why; and not that none could be started.
    said = [r.getMessage() for r in caplog.records if "it started" in r.getMessage()]
    assert len(said) == ahead and why in launch.off[0]
    assert all(f"(pid {_NO_PID}, log daemon.log)" in s and why in s for s in said)
    assert "started" not in launch.off[0]


def test_a_launch_fails_when_the_daemon_it_started_ahead_cannot_be_stopped(
    launch, monkeypatch, caplog
):
    def no_ranks(config):  # any error of the launch, not one kind of it
        raise OSError("no GPU could be asked")

    def stuck(started):
        assert "it started" in caplog.text  # said before the wait
        raise RuntimeError("it has not exited")

    monkeypatch.setattr(session, "_ranks", no_ranks)
    monkeypatch.setattr(session, "stop_started", stuck)
    # It may hold the launch's GPUs: a disk load would not fit beside it.
    # Named by pid and log: `shutdown` finds a daemon by the GPUs it holds.
    told = rf"it started \(pid {_NO_PID}\): it has not exited\. End that process"
    caplog.set_level("WARNING", logger="atom")
    with pytest.raises(preload._InUse, match=told) as failed:
        session.open_session(launch.config, "m", {}, False)
    assert "its log: daemon.log" in str(failed.value)
    assert str(failed.value.__cause__) == "no GPU could be asked"
    assert not launch.off and launch.config.weight_cache_session is None


def test_an_interrupt_stays_one_when_the_daemon_started_ahead_cannot_be_stopped(
    launch, monkeypatch, caplog
):
    def interrupted(config):
        raise KeyboardInterrupt

    def stuck(started):
        raise RuntimeError("it has not exited")

    monkeypatch.setattr(session, "_ranks", interrupted)
    monkeypatch.setattr(session, "stop_started", stuck)
    with caplog.at_level("ERROR", logger="atom"), pytest.raises(KeyboardInterrupt):
        session.open_session(launch.config, "m", {}, False)
    assert f"it started (pid {_NO_PID}): it has not exited" in caplog.text


def test_an_interrupted_launch_stops_the_daemon_it_started_ahead(launch, monkeypatch):
    def interrupted(config):
        raise KeyboardInterrupt

    monkeypatch.setattr(session, "_ranks", interrupted)
    with pytest.raises(KeyboardInterrupt):
        session.open_session(launch.config, "m", {}, False)
    # Detached, it would outlive the launch: a Ctrl-C does not reach it.
    assert launch.ended == [_AHEAD] and not launch.off


@pytest.mark.parametrize("placeholders", [False, True])
@pytest.mark.parametrize("finds", [False, True])
def test_a_launch_tells_the_daemon_it_starts_that_it_asked_to_start_parallel(
    launch, placeholders, finds
):
    if finds:
        launch.held = dict.fromkeys(_GPUS, _STATE)
    assert session.open_session(launch.config, "m", {}, placeholders) is True
    # In its record, for the daemon it starts, which reads no switch; and in
    # its session, for itself once its ranks serve (`serve_notices`). On a
    # daemon it found it is as any launch.
    assert launch.recorded == [placeholders] and launch.spawned == (not finds)
    found = launch.config.weight_cache_session
    assert found.get("placeholders") is (True if placeholders and not finds else None)


@pytest.mark.parametrize("placeholders", [False, True])
@pytest.mark.parametrize(
    "what", ["EPLB", "mono kernels", "--load_dummy", "its drafter", "its KV connector"]
)
def test_a_parallel_first_start_is_refused_for_what_it_does_not_take(
    launch, monkeypatch, placeholders, what
):
    launch.config.speculative_config = _spec()  # in the model's checkpoint
    assert preload.parallel_unsupported(launch.config) == []
    if what == "EPLB":
        launch.config.eplb_enable = True
    elif what == "mono kernels":
        monkeypatch.setenv("ATOM_MONO_ENABLE", "1")
    elif what == "--load_dummy":
        launch.config.load_dummy = "zero"
    elif what == "its drafter":
        launch.config.speculative_config = _spec(standalone=True)
    else:
        launch.config.kv_transfer_config = {"kv_connector": "moriio"}
    if not placeholders:  # as ever: EPLB's moves go through the daemon
        assert session.open_session(launch.config, "m", {}, False) is True
        assert launch.spawned == 1
        return
    # Said before a daemon is recorded, looked for or started.
    told = f"ATOM_PRELOAD=parallel does not take this launch: {what}"
    with pytest.raises(RuntimeError, match=told):
        session.open_session(launch.config, "m", {}, True)
    assert not launch.recorded and launch.spawned == 0 and not launch.off
    assert session._session is None


def test_a_launch_uses_the_daemon_that_serves_it(launch, monkeypatch):
    launch.held = dict.fromkeys(_GPUS, _STATE)
    # Where the launch before left the experts it moved, as the daemon said.
    monkeypatch.setattr(session, "_placement", {3: [1, 0]})
    session.open_session(launch.config, "m", {}, False)
    found = {"socket": "/x/daemon_7.sock", "pid": 7, "log": "d.log", "paths": _GPUS}
    assert launch.config.weight_cache_session == {
        **found,
        "launch": "1_1.0",
        "placement": {3: [1, 0]},
    }
    assert launch.spawned == 0 and not launch.stopped
    assert launch.attached == ["/x/daemon_7.sock"]  # the one its state names


def test_a_daemon_that_does_not_serve_the_launch_is_replaced(launch, monkeypatch):
    launch.held = dict.fromkeys(_GPUS, _STATE)
    launch.unfit = ["env X: daemon=1 client=2"]
    session.open_session(launch.config, "m", {}, False)
    assert launch.stopped == _GPUS and launch.spawned == 1
    assert launch.config.weight_cache_session["started"]
    # One of another layout holds only some of the GPUs: not even asked.
    launch.held, launch.stopped = {_GPUS[0]: _STATE}, []
    monkeypatch.setattr(session, "_attach", lambda *a: pytest.fail("asked it"))
    session.close_session()  # the next launch of this process
    session.open_session(launch.config, "m", {}, False)
    assert launch.stopped == _GPUS[:1] and launch.spawned == 2
    # Nor are two launches' daemons, each on one of its GPUs: both stopped,
    # and named by no pid where they cannot be.
    other = {**_STATE, "daemon_pid": 8, "socket": "/x/daemon_8.sock"}
    launch.held, launch.stopped = {_GPUS[0]: _STATE, _GPUS[1]: other}, []
    session.close_session()
    session.open_session(launch.config, "m", {}, False)
    assert launch.stopped == _GPUS and launch.spawned == 3
    launch.in_use = "1 other running server(s) use it"
    session.close_session()
    with pytest.raises(preload._InUse, match="daemons of several launches") as no:
        session.open_session(launch.config, "m", {}, False)
    assert "(pid" not in str(no.value)


def test_a_launch_fails_when_the_daemon_to_replace_cannot_be_stopped(
    launch, monkeypatch
):
    launch.held = dict.fromkeys(_GPUS, _STATE)
    launch.unfit = ["env X: daemon=1 client=2"]

    def stuck(path):
        raise RuntimeError("it has not exited")

    monkeypatch.setattr(session, "stop_daemon", stuck)
    # It still holds the GPUs: a disk load would not fit beside it.
    with pytest.raises(preload._InUse, match="could not stop the daemon: it has not"):
        session.open_session(launch.config, "m", {}, False)
    assert launch.spawned == 0 and launch.config.weight_cache_session is None


def test_a_daemon_of_another_version_is_not_replaced_unasked(cache_dir, monkeypatch):
    # One whose state names no socket (it had one a GPU): it answers nothing
    # here, so whether servers use it cannot be asked.
    path = os.path.join(transport.socket_dir(), "gpu_old.sock")
    lock = transport._DaemonLock(path, name="TP0", model="m", daemon_pid=_NO_PID)
    rank = session._Rank(path, "gpu0|0000:00:00", {"rank": 0})
    monkeypatch.setattr(
        session,
        "_hold_unused",
        lambda path, launch: preload._hold_unused(path, launch, wait_s=0.2),
    )
    monkeypatch.setattr(session, "_spawn_daemon", lambda *a: pytest.fail("started one"))
    monkeypatch.setattr(session, "_mine", [])
    try:
        with pytest.raises(preload._InUse) as refused:
            session._find_or_start([rank], "1_1.0", None)
        assert "another version of ATOM started it" in str(refused.value)
        assert "shutdown --force" in str(refused.value)
        assert transport.daemon_alive(path)
    finally:
        lock.release()


def test_a_launch_fails_when_the_daemon_to_replace_is_in_use(launch):
    launch.held = dict.fromkeys(_GPUS, _STATE)
    launch.unfit = ["atom/model_loader/loader.py:load_model"]
    launch.in_use = "1 other running server(s) use it"
    with pytest.raises(RuntimeError, match="other running server"):
        session.open_session(launch.config, "m", {}, False)
    assert not launch.stopped and launch.spawned == 0
    assert launch.config.weight_cache_session is None


@pytest.mark.parametrize(
    "error",
    [values._Miss("launcher exited with 1"), PermissionError("the launch's record")],
)
def test_a_launch_loads_from_disk_when_no_daemon_can_start(launch, monkeypatch, error):
    def no_spawn(launch):
        raise error

    monkeypatch.setattr(session, "_spawn_daemon", no_spawn)
    # The server starts all the same.
    assert session.open_session(launch.config, "m", {}, False) is False
    assert launch.config.weight_cache_session is None and len(launch.off) == 1


def test_a_load_a_daemon_found_uncacheable_starts_no_daemon(launch):
    # Whichever rank's load left the state: the launch's main has every key.
    launch.marks = {1: ["layers.0.workspace: a dataclass with __slots__"]}
    session.open_session(launch.config, "m", {}, False)  # a disk load, at once
    assert launch.spawned == 0 and not launch.stopped
    assert launch.config.weight_cache_session is None
    assert "cannot share" in launch.off[0] and "layers.0.workspace" in launch.off[0]
    # A daemon of another launch on these GPUs is stopped for the disk load.
    launch.held = dict.fromkeys(_GPUS, _STATE)
    launch.unfit = ["options.moe_backend: daemon=standard client=mega"]
    session.open_session(launch.config, "m", {}, False)
    assert launch.spawned == 0 and launch.stopped == _GPUS
    assert launch.config.weight_cache_session is None


def test_outside_a_recorded_launch_no_daemon_is_looked_for(launch, monkeypatch):
    # E.g. a server that is its container's PID 1.
    monkeypatch.setattr(session, "record_launch", lambda model, kwargs, parallel: None)
    monkeypatch.setattr(session, "_ranks", lambda c: pytest.fail("looked for one"))
    assert session.open_session(launch.config, "m", {}, False) is False
    assert launch.config.weight_cache_session is None and not launch.off


def test_a_second_engine_of_a_process_loads_from_disk(launch, monkeypatch):
    # The session is the engine's that opened it.
    assert session.open_session(launch.config, "m", {}, False) is True
    found = launch.config.weight_cache_session
    # Its ranks would take, or stop, the daemon the first one's have: it goes
    # without (its own Config names no daemon), and the first one's session
    # is as it was.
    second = atom_config_double()
    monkeypatch.setattr(session, "record_launch", lambda *a: pytest.fail("named"))
    assert session.open_session(second, "m2", {}, False) is False
    assert second.weight_cache_session is None and launch.spawned == 1
    assert "another engine" in launch.off[0] and session._session is found


def test_a_launchs_main_process_stays_connected_to_its_daemon(daemons, monkeypatch):
    d = daemons("ctl", {"gpu_a": ({"key": "a"}, {}), "gpu_b": ({"key": "b"}, {})})
    ranks = [
        session._Rank(path, f"gpu{i}|0000:0{i}:00", {"rank": i})
        for i, path in enumerate(d.paths.values())
    ]
    # Its ranks are still taking their GPUs: asked again until they have.
    d.server.ranks = 3
    monkeypatch.setattr(session.time, "sleep", lambda s: setattr(d.server, "ranks", 2))
    assert session._attach(d.socket, ranks, "1_1.0", False) == []
    assert d.server.users == {"1_1.0": 1}  # in use, before any rank maps
    session._control.close()
    wait_until(lambda: not d.server._users(), "the daemon without users")
    # Another checkpoint: why, and no connection is kept.
    other = [ranks[0], ranks[1]._replace(key={"rank": 7})]
    assert session._attach(d.socket, other, "1_1.0", False) == [
        "rank: daemon=1 client=7"
    ]
    assert not d.server._users()
    d.close()
    # It has gone.
    assert "does not answer" in session._attach(d.socket, ranks, "1_1.0", False)[0]


# --------------------------------------------------------------------------
# stop and load: the weights a daemon holds, and the servers that have them
# --------------------------------------------------------------------------


def _opened(monkeypatch, found, launch="1_1.0"):
    """As `open_session` leaves the main process of ``launch``, which uses
    the daemon ``found`` names."""
    opened = {"launch": launch, "pid": _NO_PID, **found}
    monkeypatch.setattr(session, "_session", opened)


def _engines(stop, use=lambda changed: None):
    """The utility command of a launch's engines (`serve_notices`), which do
    ``stop(rewrite, why[, undo])`` and ``use(changed)``."""

    def tell(cmd, **kw):
        if cmd == session.WEIGHTS_IN_USE_CMD:
            use(kw["changed"])
            return [{}]
        why = server_abort(kw["abort"])  # as the entrypoints read it
        assert (why is None) == (kw["abort"] is None)
        undone = stop(kw["rewrite"], why, *([True] if kw["undo"] else []))
        return [{"result": undone, "aborted": (0, 0)}]

    return tell


def _holder(views, places):
    """What holds a daemon rank's ``views``, as `_load_and_serve` builds it
    (under ``cache_dir``), and its GPU's name."""
    path = os.path.join(transport.socket_dir(), "gpu_h.sock")
    lock = transport._DaemonLock(path, model="/a")
    return transport._Holder(None, {"key": "a"}, views, "TP0", lock, places), path


def test_a_daemon_rank_serves_what_a_load_wrote_into_its_storages(cache_dir):
    held = torch.full((4,), 1, dtype=torch.uint8)
    holder, path = _holder({1: held}, {})
    holder.poisoned = [1]  # as `writing` leaves them: a load is writing there
    held.fill_(2)
    assert not holder._hand_out()[0]  # nobody gets them half written
    assert holder._filled("b", "/b") == []
    handed_out, payload = holder._hand_out()  # as they are now, under its key
    assert handed_out and pickle.loads(payload) == {"key": "b"}
    # `status`, and a server that asks what its daemon holds, read it here.
    state = transport.daemon_state(path)
    assert (state["model"], state["state"]) == ("/b", "serving")
    holder.lock.release()


@pytest.mark.parametrize("writes", [False, True])
def test_a_server_connected_through_a_load_is_checked_when_it_goes(cache_dir, writes):
    held = torch.full((4,), 1, dtype=torch.uint8)
    holder, _ = _holder({1: held}, {})
    assert holder._hand_out()[0]  # a server has them
    held.fill_(2)  # a load writes another checkpoint into them
    assert holder._filled("b", "/b") == []
    if writes:
        held[0] = 9  # that server, afterwards
    holder._connected(-1)
    # What the load wrote is what is held; what the server wrote is not.
    assert holder._hand_out()[0] is not writes
    holder.lock.release()


def test_stop_and_load_reach_the_servers_that_have_the_weights(daemons, monkeypatch):
    d = daemons("sl", {"gpu_a": ({"key": "a"}, {})})
    gpu = os.path.basename(d.path)
    rank = session._Rank(d.path, "gpu0|0000:00:00", {"rank": 0})
    found = {"socket": d.socket, "paths": [d.path]}
    _opened(monkeypatch, found)
    # A launch that has no daemon's weights has none to change.
    assert "ATOM_PRELOAD" in session.change_weights("stop", None, {})[0]
    assert session.weights_status() is None
    told = []

    ended = []

    def stop(rewrite, why):
        told.append(("stop", rewrite))
        ended.append(why)
        if rewrite:
            raise RuntimeError("mono kernels keep copies")

    assert session._attach(d.socket, [rank], "1_1.0", False) == []
    # Its servers do not serve yet: they cannot be told, so nothing stops.
    assert "still starting" in d.server.stop()[0] and not d.server.stopped
    session.serve_notices(_engines(stop, lambda changed: told.append(("use", changed))))
    # Asked once whether it could go on with other weights: no request
    # ends for that.
    assert told == [("stop", True), ("use", False)] and ended == [None]
    # Once the daemon has heard that the servers serve: until then it
    # only says they are still starting.
    refusals = lambda: d.server.cannot_stop(rewrite=True)
    wait_until(
        lambda: any("mono kernels" in why for why in refusals()), "a mono refusal"
    )
    assert "mono kernels" in refusals()[0]
    assert d.server.stop() == [] and told[-1] == ("stop", False)
    # A stop ends the requests the servers have, and says why: the
    # weights are stopped, or, as here later, others are loaded.
    assert ended[-1] == session._ENDED_BY_STOP
    assert d.server.resume(changed=False) == []
    assert d.server.stop(load="/b") == [] and ended[-1] == session._ENDED_BY_LOAD
    # Stopped: no server gets them, and `status` says so.
    conn, reply = d.get()
    assert "stopped" in reply["error"]
    conn.close()
    assert transport._ping(d.path)["stopped"]
    assert d.server.resume(changed=True, keys={gpu: {"rank": 9}}) == []
    assert told[-1] == ("use", True) and d.server.keys[gpu] == {"rank": 9}
    conn, reply = d.get()
    assert reply["key"] == "a"
    conn.close()
    wait_until(
        lambda: not d.server.cannot_stop(), "every launch able to stop"
    )  # the daemon has seen it go
    # `load` is the daemon's to do; why it did not goes to whoever asked.
    refused = lambda model, only=None, said=None: [f"no room for {model}"]
    d.server.load = refused
    conn, reply = d.ask(cmd="load", model="/b")
    # A refusal: the servers are as they were, here serving.
    state = {"stopped": False, "unfollowed": False, "failed": False}
    assert reply == {"why": ["no room for /b"], **state}
    conn.close()

    # One that began to write, or stopped the servers and then raised,
    # is not done after it began: `failed`.
    def half_written(model, only=None, said=None):
        said["writing"] = True
        return ["neither checkpoint's"]

    def stopped_then_lost(model, only=None, said=None):
        d.server.stopped = True
        raise RuntimeError("lost a rank")

    d.server.load = half_written
    conn, reply = d.ask(cmd="load", model="/b")
    assert reply["failed"] and not reply["stopped"] and "writing" not in reply
    conn.close()
    d.server.load, said = stopped_then_lost, {}
    assert "lost a rank" in session.change_weights("load", "/b", said)[0]
    assert said["failed"] and said["stopped"] and not said["unfollowed"]
    # Stopped already: a refusal leaves them stopped, and is none of it.
    d.server.load, said = refused, {}
    assert session.change_weights("load", "/b", said) == ["no room for /b"]
    assert said["stopped"] and not said["failed"]
    d.server.stopped = False
    # A server asks for its launch (the API server's /model_weight routes).
    assert session.change_weights("load", "/b", {}) == ["no room for /b"]
    # One rank of the launch has this GPU's weights, of the checkpoint the
    # daemon's rank names.
    mapped, _ = d.ask(cmd="get", gpu=gpu, launch="1_1.0")
    d.locks[0].set_state("serving", model="/c", daemon_pid=41)
    assert session.change_weights("stop", None, {}) == []
    assert told[-1] == ("stop", False)
    assert session.weights_status() == {
        "model_path": "/c",
        "stopped": True,
        "server_not_resumed": False,
        "servers": 1,
        "daemon_pid": 41,
    }
    mapped.close()


@pytest.mark.parametrize("failed, level", [(False, "WARNING"), (True, "ERROR")])
def test_a_change_not_done_is_an_error_only_once_it_began(
    monkeypatch, caplog, failed, level
):
    def change(cmd, model, said):
        said.update(failed=failed)
        return ["why"]

    monkeypatch.setattr(session, "_change", change)
    with caplog.at_level("INFO", logger="atom"):
        assert session.change_weights("load", "/b", {}) == ["why"]
    (record,) = [r for r in caplog.records if "not done" in r.getMessage()]
    assert record.levelname == level


def _served_launch(d, launch, answer):
    """A launch's main process on the daemon ``d``, its servers serving:
    (its connection, the events it was told). It answers each as ``answer``
    (the event) says: why it could not, or None."""
    conn, reply = d.ask(cmd="attach", launch=launch, keys=dict(d.server.keys))
    assert reply["fits"]
    transport._send(conn, {"serves": True, "rewrite": None})
    told = []

    def listen():
        with contextlib.suppress(Exception):  # until the test closes it
            while True:
                event = transport._recv(conn)
                told.append(event["event"])
                transport._send(conn, {"why": answer(event)})

    threading.Thread(target=listen, daemon=True).start()
    return conn, told


def test_a_stop_one_launch_refuses_leaves_every_server_serving(daemons):
    d = daemons("rf", {"gpu_a": ({"key": "a"}, {})})
    busy = lambda event: "a KV transfer is in flight" * (event["event"] == "stop")
    one, told_one = _served_launch(d, "A", lambda event: None)
    two, told_two = _served_launch(d, "B", busy)
    try:
        wait_until(lambda: not d.server.cannot_stop(), "every launch able to stop")
        # The one that stopped for it is told to go on: none is left stopped.
        conn, reply = d.ask(cmd="stop")
        conn.close()
        assert (
            len(reply["why"]) == 1 and "a KV transfer is in flight" in reply["why"][0]
        )
        assert not reply["failed"] and not reply["stopped"]
        assert told_one == told_two == ["stop", "use"] and not d.server.stopped
        # While a stop or a load is under way, another one is not begun.
        assert d.server._changing.acquire(blocking=False)
        conn, reply = d.ask(cmd="load", model="/b")
        conn.close()
        busy = "another stop, load or restore is under way"
        assert reply == {"why": [busy], "busy": True}
        d.server._changing.release()
        # A firm stop stays whatever a server answers, and also with a launch
        # that cannot be told: the weights are not fit to use.
        deaf, reply = d.ask(cmd="attach", launch="C", keys=dict(d.server.keys))
        assert reply["fits"] and d.server.cannot_stop()
        del told_one[:], told_two[:]
        why = d.server.stop(firm=True)
        assert len(why) == 1 and d.server.stopped
        assert told_one == told_two == ["stop"]
        deaf.close()
    finally:
        one.close()
        two.close()


def test_a_change_is_answered_once_another_one_may_begin(daemons, monkeypatch):
    # Whoever is answered may ask again at once: not to be told it is busy.
    d = daemons("an", {"gpu_a": ({"key": "a"}, {})})
    d.server.load = lambda model, only=None, said=None: ["no room"]
    send, busy = transport._send, []

    def answered(conn, message):
        if "why" in message:
            busy.append(d.server._changing.locked())
        send(conn, message)

    monkeypatch.setattr(transport, "_send", answered)
    conn, reply = d.ask(cmd="load", model="/b")
    conn.close()
    assert reply["why"] == ["no room"] and busy == [False]


def test_a_launch_that_does_not_answer_a_stop_in_time_refuses_it(daemons):
    d = daemons("na", {"gpu_a": ({"key": "a"}, {})})
    slow, given_up = [True], threading.Event()

    def late(event):
        if event["event"] == "stop" and slow:
            slow.clear()
            given_up.wait(60)  # until the daemon has given up on it
            return "too late"
        return None

    class Unanswered(queue.Queue):
        """A launch's answers, none of which comes in time until then."""

        def get(self, block=True, timeout=None):
            if not given_up.is_set():
                assert timeout == transport._NOTICE_TIMEOUT_S
                raise queue.Empty  # as once that has run out
            return super().get(block, timeout)

    one, told_one = _served_launch(d, "A", lambda event: None)
    two, _ = _served_launch(d, "B", late)
    try:
        wait_until(lambda: not d.server.cannot_stop(), "every launch able to stop")
        (its,) = [x for x in d.server.launches.values() if x["launch"] == "B"]
        its["replies"] = Unanswered()
        (why,) = d.server.stop()
        # The one that stopped for it goes on: none is left stopped.
        assert f"no answer in {transport._NOTICE_TIMEOUT_S}s" in why
        assert told_one == ["stop", "use"] and not d.server.stopped
        # What it answers later is no answer to the next thing it is told.
        given_up.set()
        wait_until(lambda: its["replies"].qsize() == 2, "its two late answers")
        assert d.server.stop() == [] and d.server.stopped
    finally:
        given_up.set()
        one.close()
        two.close()


def test_a_launch_whose_main_goes_while_it_is_told_to_stop_is_not_stopped(daemons):
    # Its ranks may still run on the weights.
    d = daemons("mg", {"gpu_a": ({"key": "a"}, {})})
    gpu = os.path.basename(d.path)
    mains = []

    def goes(event):
        mains[-1].close()
        raise ConnectionError("gone")  # answers nothing

    mains.append(_served_launch(d, "A", goes)[0])
    rank, _ = d.ask(cmd="get", gpu=gpu, launch="A")
    wait_until(lambda: not d.server.cannot_stop(), "every launch able to stop")
    (why,) = d.server.stop()
    assert "its ranks have not" in why and "cannot be told" in why
    assert not d.server.stopped
    rank.close()
    wait_until(lambda: not d.server._users(), "the daemon without users")
    # With no rank of it left, nothing of it runs on the weights.
    mains.append(_served_launch(d, "B", goes)[0])
    wait_until(lambda: not d.server.cannot_stop(), "every launch able to stop")
    assert d.server.stop() == [] and d.server.stopped


@pytest.mark.parametrize("told", ["use", "undo"])
def test_a_launch_whose_main_goes_at_a_use_or_an_undo_fails_neither(daemons, told):
    # Only a `stop` is refused for it (`_tell_launches`), a rank of it there.
    d = daemons("mu", {"gpu_a": ({"key": "a"}, {})})
    mains = []

    def goes(event):
        if event["event"] == told:
            mains[-1].close()
            raise ConnectionError("gone")  # answers nothing

    mains.append(_served_launch(d, "A", goes)[0])
    rank, _ = d.ask(cmd="get", gpu=os.path.basename(d.path), launch="A")
    try:
        wait_until(lambda: not d.server.cannot_stop(), "every launch able to stop")
        if told == "use":  # as at the end of a load that is done
            assert d.server.stop() == []
            assert d.server.resume(changed=True) == [] and not d.server.stopped
        else:
            assert d.server.undo() == ([], [])
    finally:
        rank.close()


def test_a_stop_refused_while_the_weights_are_stopped_leaves_them_stopped(daemons):
    d = daemons("ss", {"gpu_a": ({"key": "a"}, {})})
    busy = []
    answer = lambda event: "busy" * bool(busy and event["event"] == "stop")
    main, told = _served_launch(d, "A", answer)
    try:
        wait_until(lambda: not d.server.cannot_stop(), "every launch able to stop")
        assert d.server.stop() == [] and d.server.stopped
        busy.append(1)
        (why,) = d.server.stop()
        # The stop before this one stays: its servers are not told to go on.
        assert "busy" in why and d.server.stopped and told == ["stop", "stop"]
    finally:
        main.close()


def test_a_server_that_could_not_go_on_with_other_weights_is_told_again(
    daemons, monkeypatch
):
    d = daemons("ow", {"gpu_a": ({"key": "a"}, {})})
    rank = session._Rank(d.path, "gpu0|0000:00:00", {"rank": 0})
    found = {"socket": d.socket, "paths": [d.path]}
    _opened(monkeypatch, found)
    told, broken = [], [True]

    def use(changed):
        told.append(changed)
        if changed and broken:
            broken.clear()
            raise RuntimeError("kept the old ones")

    assert session._attach(d.socket, [rank], "1_1.0", False) == []
    session.serve_notices(_engines(lambda rewrite, why: None, use))
    wait_until(lambda: not d.server.cannot_stop(), "every launch able to stop")
    assert d.server.stop() == []
    assert "kept the old ones" in d.server.resume(changed=True)[0]
    # Not stopped for others, and `status` says one server is.
    status = session.weights_status()
    assert not status["stopped"] and status["server_not_resumed"]
    # Whatever the next `use` says, its engines hear that they changed.
    assert d.server.resume(changed=False) == [] and not d.server.unfollowed
    assert told[-2:] == [True, True]
    # A server that could not go on and has gone is none to load for.
    broken.append(True)
    assert d.server.resume(changed=True) and d.server.unfollowed
    session.close_session()
    wait_until(lambda: not d.server.unfollowed, "nothing unfollowed")


def test_a_launch_asks_its_own_daemon_until_its_engines_close(daemons, monkeypatch):
    d = daemons("mine", {"gpu_a": ({"key": "a"}, {})})
    other = daemons("other", {"gpu_b": ({"key": "b"}, {})})
    rank = session._Rank(d.path, "gpu0|0000:00:00", {"rank": 0})
    errors, ended = [], []
    monkeypatch.setattr(session.logger, "error", errors.append)
    engines = _engines(lambda rewrite, why: None)

    def tell(cmd, **kw):
        if kw.get("closed"):
            ended.append(server_abort(kw["abort"]))
        return engines(cmd, **kw)

    def serve():
        _opened(monkeypatch, {"socket": d.socket, "paths": [d.path]})
        assert session._attach(d.socket, [rank], "1_1.0", False) == []
        session.serve_notices(tell)
        wait_until(lambda: not d.server.cannot_stop(), "every launch able to stop")
        # Another daemon holds its GPU by now: that one is not this launch's.
        session._session["paths"] = [other.path]

    serve()
    # Its engines closed: the daemon counts it among its servers no more.
    session.close_session()
    wait_until(lambda: not d.server.launches, "the daemon without launches")
    assert session._control is None and session.weights_status() is None
    serve()
    assert session.change_weights("stop", None, {}) == []
    assert d.server.stopped and not other.server.stopped
    assert session.weights_status()["stopped"] and not errors
    assert session.lost() is None and not ended
    # The daemon goes while the server is stopped: it says so, and that
    # it cannot be asked any more.
    d.close()
    for conn in list(d.server.launches):
        conn.shutdown(socket.SHUT_RDWR)
    wait_until(lambda: ended, "the launch to end")
    assert "restart it" in errors[0] and len(errors) == 1
    # No resume will come: its requests end, those that come later too, and
    # /health says why.
    assert ended == [session._ENDED_BY_LOSS] and session.lost() == ended[0]
    assert "does not answer" in session.weights_status()["error"]
    assert "does not answer" in session.change_weights("load", "/b", {})[0]
    assert not other.server.stopped


@pytest.mark.parametrize(
    "case", ["only held", "stopped before", "stopped after", "cannot go on"]
)
def test_a_daemon_that_goes_during_a_restore_leaves_the_launch_as_it_was(
    daemons, monkeypatch, case
):
    d = daemons("held", {"gpu_a": ({"key": "a"}, {})})
    rank = session._Rank(d.path, "gpu0|0000:00:00", {"rank": 0})
    _opened(monkeypatch, {"socket": d.socket, "paths": [d.path]})
    used, ended, warned, broken = [], [], [], []
    monkeypatch.setattr(session.logger, "warning", warned.append)
    monkeypatch.setattr(session.logger, "error", lambda text: None)

    def stop(rewrite, why, undo=False):
        ended.extend([why] * (why is not None))
        return []

    def use(changed):
        used.append(changed)
        if broken:
            raise RuntimeError("its engines have gone")

    assert session._attach(d.socket, [rank], "1_1.0", False) == []
    session.serve_notices(_engines(stop, use))
    wait_until(lambda: not d.server.cannot_stop(), "every launch able to stop")
    if case == "stopped before":  # as a load that failed once it wrote leaves it
        assert d.server.stop() == []
    # A restore holds the engines and has them undo: it has written nothing.
    assert d.server.undo() == ([], []) and session._stopped
    if case == "stopped after":  # the restore found something to write
        assert d.server.stop(restore=True) == []
    del used[:], ended[:]
    broken += [1] * (case == "cannot go on")
    d.close()
    for conn in list(d.server.launches):
        conn.shutdown(socket.SHUT_RDWR)
    if case != "only held":
        # A stop may have had the weights written, or the engines cannot use
        # them again: closed for good.
        wait_until(lambda: ended, "the launch to end")
        assert ended == [session._ENDED_BY_LOSS] and session.lost()
        assert used == [False] * (case == "cannot go on")
        return
    wait_until(lambda: any("serves on" in w for w in warned), "a serves-on warning")
    # In use until then, and as it was: used again, the server is not lost.
    assert used == [False] and not session._stopped and session.lost() is None


def test_a_launch_that_started_its_daemon_attaches_once_its_engines_serve(
    daemons, monkeypatch, caplog
):
    d = daemons("own", {"gpu_a": ({"key": "a"}, {})})
    rank = session._Rank(d.path, "gpu0|0000:00:00", {"rank": 0})
    monkeypatch.setattr(session, "_mine", [])
    # No daemon held its GPU when it looked: it started this one.
    for name, fake in (
        ("daemon_alive", lambda path: False),
        ("uncacheable", lambda key: None),
        ("_spawn_daemon", lambda launch: {"pid": 7, "log": None, "created": 1.0}),
        ("daemon_socket", lambda pid: d.socket),
    ):
        monkeypatch.setattr(session, name, fake)
    found = session._find_or_start([rank], "1_1.0", None)
    assert found["started"] and found["paths"] == [d.path]
    told = []
    stop = lambda rewrite, why: told.append(("stop", rewrite))
    use = lambda changed: told.append(("use", changed))
    # It was no server's until its ranks had its weights: asked now, for
    # its launch.
    _opened(monkeypatch, found)
    # The session stays its engine's.
    assert session.serve_notices(_engines(stop, use))
    assert session._control is not None and told == [("stop", True), ("use", False)]
    assert d.server.users == {"1_1.0": 1}
    wait_until(lambda: not d.server.cannot_stop(), "every launch able to stop")
    assert session.change_weights("stop", None, {}) == [] and d.server.stopped
    # A daemon that does not take it then (here: it holds another shard):
    # said, with why; the launch has none to change, and its engines are
    # asked nothing.
    session.close_session()
    d.close()
    del told[:]
    d = daemons("own2", {"gpu_a": ({"key": "a"}, {})}, keys={"gpu_a": {"rank": 7}})
    _opened(monkeypatch, {**found, "socket": d.socket})
    with caplog.at_level("WARNING", logger="atom"):
        # Closed, and said so: not its engine's to close any more.
        assert session.serve_notices(_engines(stop, use)) is False
    assert "does not take its main process" in caplog.text
    assert "rank: daemon=7 client=0" in caplog.text
    assert session._control is None and session._session is None and not told
    assert session.weights_status() is None


@pytest.mark.parametrize(
    "until_written, then", [(False, "fits"), (True, "fits"), (True, "gone")]
)
def test_only_the_launch_that_started_a_daemon_outwaits_its_first_load(
    monkeypatch, until_written, then
):
    class Conn:
        closed = False

        def close(self):
            self.closed = True

    # What `_answered` returns once it gave up on a daemon that still writes
    # (after its 15 minutes); then the daemon's yes, or no daemon to ask.
    busy, fits = Conn(), Conn()
    answers = [(busy, {"error": "being loaded", "changing": True})]
    answers += [(fits, {"fits": True})]

    def answered(ask):
        if then == "gone" and len(answers) == 1:
            raise ConnectionRefusedError("gone")
        return answers.pop(0)

    monkeypatch.setattr(session, "_answered", answered)
    monkeypatch.setattr(session, "_control", None)
    monkeypatch.setattr(session, "_placement", {})
    why = session._attach("/x/daemon.sock", [], "1_1.0", until_written)
    if not until_written:
        assert why == ["being loaded"] and session._control is None
    elif then == "fits":  # asked again, for as long as it writes
        assert why == [] and session._control is fits and not answers
    else:  # as of any daemon that does not answer: the launch has the reason
        assert why == ["it does not answer: ConnectionRefusedError('gone')"]
        assert session._control is None
    assert busy.closed


@pytest.mark.parametrize("placeholders", [False, True])
@pytest.mark.parametrize("written", [True, False])
def test_a_parallel_first_start_serves_only_on_what_its_daemon_wrote(
    daemons, monkeypatch, placeholders, written
):
    d = daemons("pd", {"gpu_a": ({"key": "a"}, {})})
    rank = session._Rank(d.path, "gpu0|0000:00:00", {"rank": 0})
    monkeypatch.setattr(session, "_mine", [])
    # Not its environment's to say, by now: what its session was opened with.
    monkeypatch.setenv("ATOM_PRELOAD", "1" if placeholders else "parallel")
    for name, fake in (
        ("daemon_alive", lambda path: False),
        ("uncacheable", lambda key: None),
        ("_spawn_daemon", lambda launch: {"pid": 7, "log": None, "created": 1.0}),
        ("daemon_socket", lambda pid: d.socket),
    ):
        monkeypatch.setattr(session, name, fake)
    found = session._find_or_start([rank], "1_1.0", None)
    _opened(monkeypatch, {**found, **({"placeholders": True} if placeholders else {})})
    # Its ranks took the daemon's weights before its main process attaches:
    # only a parallel start's were placeholders. Those not written are stopped
    # for good (daemon._fill), so its attach is refused.
    d.server.stopped = not written
    told, waits, attach = [], [], session._attach
    asked = lambda *a: waits.append(a[-1]) or attach(*a)
    monkeypatch.setattr(session, "_attach", asked)
    use = lambda changed: told.append(("use", changed))
    tell = _engines(lambda *a: told.append("stop"), use)
    if written:
        # Followed as a load is, where any launch has its engines go on.
        assert session.serve_notices(tell) and told == ["stop", ("use", placeholders)]
    elif placeholders:
        with pytest.raises(RuntimeError, match="stopped, until a load") as e:
            session.serve_notices(tell)
        assert "ATOM_PRELOAD=1, or without ATOM_PRELOAD" in str(e.value)
        assert not told and session._control is None
    else:  # its ranks keep what they mapped: said, and it serves
        assert session.serve_notices(tell) is False and not told
    # Only a parallel first start outwaits the 15 minutes any attach is given.
    assert waits == [placeholders]


@pytest.mark.parametrize("placeholders", [False, True])
def test_a_parallel_first_start_whose_engines_cannot_follow_serves_nothing(
    daemons, monkeypatch, placeholders
):
    d = daemons("pr", {"gpu_a": ({"key": "a"}, {})})
    rank = session._Rank(d.path, "gpu0|0000:00:00", {"rank": 0})
    monkeypatch.setattr(session, "_mine", [rank])
    found = {"socket": d.socket, "paths": [d.path], "log": "/d.log"}
    _opened(monkeypatch, {**found, **({"placeholders": True} if placeholders else {})})
    told = []

    def stop(rewrite, why):  # asked whether they could go on with other values
        raise RuntimeError("mono kernels may serve")

    tell = _engines(stop, lambda changed: told.append(("use", changed)))
    if placeholders:
        # What they made of the placeholders is not made again: it must not serve.
        with pytest.raises(RuntimeError, match="mono kernels may serve") as e:
            session.serve_notices(tell)
        assert "a parallel first start" in str(e.value) and not told
    else:  # any other launch serves, and its daemon refuses a load for it
        assert session.serve_notices(tell) and told == [("use", False)]
        wait_until(lambda: d.server.cannot_stop(rewrite=True), "its refusal heard")


@pytest.mark.parametrize("holds_a_gpu", ["no daemon", "another daemon"])
def test_a_launch_whose_daemon_holds_its_gpus_no_more_has_no_daemons_weights(
    daemons, monkeypatch, caplog, holds_a_gpu
):
    d = daemons("un", {"gpu_a": ({"key": "a"}, {}), "gpu_b": ({"key": "b"}, {})})
    ranks = [
        session._Rank(path, f"gpu{i}|0000:0{i}:00", {"rank": i})
        for i, path in enumerate(d.paths.values())
    ]
    lost = ranks[1].path
    alive, state = preload.daemon_alive, preload.daemon_state
    # It found the daemon. Then its ranks could not use its weights and
    # stopped it, or it went after they took them: one of the launch's
    # GPUs is that daemon's no more (the next launch's may hold it by now).
    _opened(monkeypatch, {"socket": d.socket, "paths": [r.path for r in ranks]})
    assert session._attach(d.socket, ranks, "1_1.0", False) == []
    if holds_a_gpu == "no daemon":
        held = lambda path: path != lost and alive(path)
        monkeypatch.setattr(preload, "daemon_alive", held)
    else:
        other = {"socket": "/x/daemon_other.sock"}
        held = lambda path: other if path == lost else state(path)
        monkeypatch.setattr(preload, "daemon_state", held)
    with caplog.at_level("WARNING", logger="atom"):
        assert not session.serve_notices(lambda *a, **kw: pytest.fail("told"))
    # Said, as both: which one it was is in its ranks' logs.
    assert "holds its GPUs no more" in caplog.text
    assert "loaded from disk" in caplog.text and "which they keep" in caplog.text
    # None to ask about: not a daemon that does not answer.
    assert session._control is None and session.weights_status() is None
    assert "ATOM_PRELOAD" in session.change_weights("load", "/b", {})[0]
    wait_until(
        lambda: not d.server.launches, "the daemon without launches"
    )  # nor one of its servers


def test_a_daemon_that_goes_before_it_answers_is_a_failure(cache_dir, monkeypatch):
    main = os.path.join(transport.socket_dir(), "daemon_gone.sock")
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(main)
    listener.listen(2)

    def hang_up():
        conn, _ = listener.accept()
        transport._recv(conn)  # it has the request
        conn.close()

    monkeypatch.setattr(session, "_session", {"socket": main, "paths": ["/x/gpu"]})
    monkeypatch.setattr(session, "_control", listener)  # it has that daemon's
    try:
        # It may have stopped the servers, or begun to write: not a refusal;
        # what becomes of a server stopped then, its health check tells.
        for stopped in (False, True):
            monkeypatch.setattr(session, "_stopped", stopped)
            threading.Thread(target=hang_up, daemon=True).start()
            said: dict = {}
            (why,) = session.change_weights("load", "/b", said)
            assert "gone before it answered" in why
            assert ("was stopped then" in why) == stopped
            assert said == {"failed": True, "stopped": stopped, "unfollowed": False}
    finally:
        listener.close()
    # One that cannot be reached was asked nothing: not a failure.
    said = {}
    assert "does not answer" in session.change_weights("load", "/b", said)[0]
    assert said == {"unreachable": True}


def test_status_asks_the_ranks_that_have_loaded(daemons):
    d = daemons("pg", {"gpu_a": ({"key": "a"}, {1: torch.zeros(4, dtype=torch.uint8)})})
    # Another rank holds its GPU and still loads: it answers nothing yet.
    ours, theirs = multiprocessing.Pipe()
    d.server.add("gpu_b.sock", ours, {"rank": 1})
    said = transport._ping(d.path, timeout=5)
    assert (said["clients"], said["poisoned"]) == (0, 0)
    conn, reply = d.ask(cmd="ping")
    conn.close()
    assert set(reply["clients"]) == {"gpu_a.sock", "gpu_b.sock"}
    assert set(reply["poisoned"]) == {"gpu_a.sock"}
    # Once it has, it is asked too.
    holder, _ = _holder({}, {})
    holder.conn = theirs
    threading.Thread(target=holder.serve, args=(d.stop.is_set,), daemon=True).start()
    d.server.serves("gpu_b.sock")
    conn, reply = d.ask(cmd="ping")
    conn.close()
    assert set(reply["poisoned"]) == {"gpu_a.sock", "gpu_b.sock"}
    holder.lock.release()


def _held_plan(model, buffers=False):
    """How a daemon would hold ``model`` on a device: (the plan of its
    parameters, and with ``buffers`` of its buffers; the tensors they are
    held in by storage)."""
    plan, held = {}, {}

    def hold(tensor):
        held[len(held) + 1] = tensor.detach().clone()
        return {
            "storage": len(held),
            "offset": 0,
            "shape": tuple(tensor.shape),
            "stride": tuple(tensor.stride()),
            "dtype": tensor.dtype,
        }

    for path, mod in model.named_modules():
        params = {
            k: {**hold(p), "grad": False, "replaced": False, "pattrs": {}}
            for k, p in mod._parameters.items()
        }
        if params:
            plan[path] = {"params": params, "buffers": {}, "attrs": {}, "delete": []}
    for path, mod in model.named_modules() if buffers else ():
        for k, b in mod._buffers.items():
            plan[path]["buffers"][k] = hold(b)
    return plan, held


def test_a_load_is_written_where_a_daemon_holds_the_model():
    plan, held = _held_plan(nn.Linear(2, 2))

    def make(meta):
        return held[meta["storage"]]

    model = nn.Linear(2, 2)  # another checkpoint's values
    weight = model.weight.detach().clone()
    assert export.refill(model, plan, make) == 6 * 4
    assert torch.equal(held[1], weight)
    export.install(model, plan, make)
    assert model.weight.data_ptr() == held[1].data_ptr()  # the model holds it now
    assert export.refill(model, plan, make) == 6 * 4  # nothing to copy: it is there
    # A load that leaves anything but other values is refused, saying where.
    with pytest.raises(ValueError, match="weight.*held as"):
        export.refill(nn.Linear(3, 2), plan, make)
    plan[""]["attrs"]["scale"] = ("V", 2.0)
    model.scale = 3.0
    with pytest.raises(ValueError, match="scale"):
        export.refill(model, plan, make)


def test_a_load_writes_the_buffers_a_daemon_holds():
    plan, held = _held_plan(nn.BatchNorm1d(2), buffers=True)
    make = lambda meta: held[meta["storage"]]
    again = nn.BatchNorm1d(2)  # another checkpoint's
    again.running_mean.fill_(3.0)
    mean = plan[""]["buffers"]["running_mean"]["storage"]
    assert not held[mean].eq(3.0).any()
    assert export.refill(again, plan, make) > 0
    assert held[mean].eq(3.0).all()


def _on_meta(model, plan, held):
    model.bias = nn.Parameter(torch.empty(2, device="meta"), requires_grad=False)


def _host_differs(model, plan, held):
    held["host:1"] = torch.zeros(2)
    plan[""]["params"]["bias"]["storage"] = "host:1"
    model.bias.data.fill_(1.0)


@pytest.mark.parametrize(
    "change, why",
    [
        (
            lambda m, plan, held: (
                plan[""]["delete"].append(("attr", "extra")),
                setattr(m, "extra", 1),
            ),
            "extra: there, and not when it was held",
        ),
        (
            lambda m, plan, held: plan[""]["params"].update(weight=None),
            "weight: a parameter on one side only",
        ),
        (
            lambda m, plan, held: plan[""]["buffers"].update(running_var=None),
            "running_var: a buffer on one side only",
        ),
        (_on_meta, "bias: nothing was loaded there"),
        (_host_differs, "bias: a host tensor holds other values"),
        (
            lambda m, plan, held: (
                plan[""]["attrs"].update(names=("C", False, [("V", 1)])),
                setattr(m, "names", [1, 2]),
            ),
            "names: not the 1 items held",
        ),
        (
            lambda m, plan, held: (
                plan[""]["attrs"].update(spec=("D", [("a", ("V", 1))])),
                setattr(m, "spec", {"b": 1}),
            ),
            "spec: other entries than the ones held",
        ),
    ],
)
def test_a_load_that_leaves_anything_but_other_values_is_refused(change, why):
    model = nn.BatchNorm1d(2)
    plan, held = _held_plan(model, buffers=True)
    assert export.refill(model, plan, lambda meta: held[meta["storage"]]) > 0
    change(model, plan, held)
    with pytest.raises(ValueError, match=why):
        export.refill(model, plan, lambda meta: held[meta["storage"]])


def test_an_array_a_load_left_is_compared_by_its_values():
    import numpy as np

    model = nn.Linear(2, 2)
    plan, held = _held_plan(model)
    make = lambda meta: held[meta["storage"]]
    plan[""]["attrs"]["table"] = ("V", np.arange(3))
    model.table = np.arange(3)  # alike, element for element
    assert export.refill(model, plan, make) == 6 * 4
    model.table = np.arange(3) + 1
    with pytest.raises(ValueError, match="table"):
        export.refill(model, plan, make)


def test_a_part_of_a_plan_that_holds_another_parts_object_is_not_installed_alone():
    made = ("O", "types:SimpleNamespace", 0, [("scale", ("V", 2.0))])

    def item(params=None, **attrs):
        return {"params": params or {}, "buffers": {}, "attrs": attrs, "delete": []}

    # Made and held again inside one part: installed by itself.
    whole = {"a": item(method=made), "a.b": item(method=("M", 0))}
    assert export.split_objects(whole) == []
    # Held, in an attribute or a parameter's, where no place of the part makes it.
    assert export.split_objects({"c": item(methods=("C", False, [("M", 0)]))}) == ["c"]
    param = {"storage": 1, "pattrs": {"spec": ("D", [("of", ("M", 0))])}}
    assert export.split_objects({"d": item({"w": param, "gone": None})}) == ["d"]
    device = ("T", {"storage": 1}, [("owner", ("M", 0))])
    assert export.split_objects({"e": item(method=made, table=device)}) == []


def test_the_loaders_names_for_a_parameter_are_not_held():
    # They follow the order its shards are read in, which another load of the
    # model (another checkpoint's shards) need not share.
    def load(last):
        def run(m):
            for p in m.parameters():
                p.data.fill_(1.0)
            setattr(m.weight, LOAD_NAMES_ATTR, ("weight", last))
            m.weight.is_shuffled = True

        return run

    _, exp = _export(nn.Linear(2, 2), load("wq_a"))
    assert set(exp["plan"][""]["params"]["weight"]["pattrs"]) == {"is_shuffled"}
    again = nn.Linear(2, 2)
    load("wkv")(again)
    make, _ = export._maker(exp, torch.device("cpu"))
    assert export.refill(again, exp["plan"], make) == 0  # host tensors, alike


class _Layered(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Parameter(torch.zeros(4))
        self.layers = nn.ModuleList(nn.Linear(2, 2) for _ in range(3))
        self.head = nn.Linear(2, 2)


def test_a_checkpoint_loads_into_held_weights_a_group_at_a_time(monkeypatch):
    daemon = _daemon_module()
    monkeypatch.setattr(daemon, "_GROUP_BYTES", 1)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    served = _Layered()
    # As its processing leaves it: held in another form than it is built in.
    served.layers[2].weight = nn.Parameter(served.layers[2].weight.half())
    plan, held = _held_plan(served)
    with weight_utils.params_on_meta():
        model = _Layered()
    read = model.layers[2].weight  # what the loader fills of that layer
    groups = daemon._Groups(
        model,
        plan,
        lambda meta: held[meta["storage"]],
        torch.device("cpu"),
        weights_iterator=None,
    )
    assert groups.order() == ["", "layers.0", "layers.1", "layers.2"]
    assert groups.of("layers.1.weight") == "layers.1" and groups.of("head.bias") == ""
    # The modules before the first group go with the rest; `head` is after.
    assert [name for name, _ in groups.modules("")] == ["", "layers"]
    assert [name for name, _ in groups.modules("layers.1")] == ["layers.1"]
    # Only that weight takes memory of its own while its group loads.
    assert groups.own_bytes("layers.2") == 16 and groups.own_bytes("layers.0") == 0
    for value, group in enumerate(groups.order()):
        groups.begin(group)
        for _, _, p, _ in groups.params[group]:
            p.data.fill_(float(value))  # the loader writes it
        if group == "layers.0":
            # Loaded where the daemon holds it, and nothing after it is loaded.
            assert model.layers[0].weight.data_ptr() == held[2].data_ptr()
            assert model.layers[1].weight.is_meta
        if group == "layers.2":
            layer = model.layers[2]
            layer.weight = nn.Parameter(layer.weight.half())  # its processing
        groups.end(group)
    groups.write("")
    assert export._leftover_meta(model) == []
    # What was read of it takes no memory once its group is written.
    assert read.numel() == 0 and model.layers[2].weight.numel() == 4
    by_group = {1: 0, 2: 1, 3: 1, 4: 2, 5: 2, 6: 3, 7: 3, 8: 0, 9: 0}
    for storage, value in by_group.items():
        assert held[storage].eq(value).all(), storage
    assert held[6].dtype == torch.float16 and model.layers[2].weight is not None
    assert model.layers[2].weight.data_ptr() == held[6].data_ptr()


def test_the_loader_loads_a_group_of_parameters_at_a_time():
    from atom.model_loader.loading_core import load_weights_into_model

    model = nn.ModuleList(nn.Linear(2, 2) for _ in range(2))
    for p in model.parameters():
        p.data.zero_()
    # A checkpoint's tensors are not grouped by layer.
    names = ["0.weight", "1.weight", "1.bias", "0.bias"]
    shard = {
        n: torch.full_like(model.get_parameter(n), 1.0 + i) for i, n in enumerate(names)
    }
    seen = []

    def weights(path, disable_mmap, wants):
        yield from ((n, t) for n, t in shard.items() if wants(n))

    def groups():
        for layer in ("1.", "0."):
            # Asked for right before its tensors are read.
            seen.append([float(p.detach().sum()) for p in model.parameters()])
            yield (lambda name, layer=layer: name.startswith(layer)), lambda: None

    load_weights_into_model(
        model=model,
        model_name_or_path="<synthetic>",
        hf_config=SimpleNamespace(num_hidden_layers=2),
        default_weight_loader=lambda param, w: param.data.copy_(w),
        fuse_shared_expert=lambda *a: False,
        is_rank0=lambda: True,
        weights_iterator=weights,
        groups=groups(),
    )
    # Layer 1 was whole before anything of layer 0 was read.
    assert seen == [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 8.0, 6.0]]
    assert [float(p.detach().sum()) for p in model.parameters()] == [4.0, 8.0, 8.0, 6.0]


def test_a_module_two_groups_hold_is_processed_with_the_first_only():
    shared = _Halved(2, 2)
    model = nn.ModuleList(nn.ModuleList([shared]) for _ in range(2))

    def weights(path, disable_mmap, wants):
        named = list(model.named_parameters())
        yield from ((n, torch.zeros_like(p)) for n, p in named if wants(n))

    class Units:
        weights_iterator = staticmethod(weights)
        order = staticmethod(lambda: ["0", "1"])
        begin = end = staticmethod(lambda key: None)
        of = staticmethod(lambda name: name[0])
        keeps = staticmethod(lambda name: False)
        modules = staticmethod(lambda key: [(f"{key}.0", shared)])

    load_model = _daemon_module().loader.load_model
    load_model(model, "<none>", SimpleNamespace(num_hidden_layers=2), units=Units())
    assert shared.processed == 1  # its weights are processed already


def test_stopped_weights_no_server_has_are_not_kept(one_gpu_daemon, monkeypatch):
    d = one_gpu_daemon()
    idle, all_serving = threading.Event(), threading.Event()
    all_serving.set()
    d.server.stopped = True
    looks = []
    monkeypatch.setattr(transport.time, "sleep", looks.append)  # between two looks
    d.server.watch_idle(3600, idle.set, all_serving)
    assert idle.wait(30) and looks  # at a look, not after the idle timeout


def test_status_says_when_a_daemons_weights_are_not_in_use(monkeypatch, capsys):
    said: dict = {}
    monkeypatch.setattr(cli, "_ping", lambda path, timeout: {"clients": 1, **said})
    gpus = [("/x/gpu0.sock", {"name": "TP0", "state": "serving", "gpu": "g0"})]
    shown = lambda: cli._status({7: gpus}) or capsys.readouterr().out
    assert "1 server(s) connected; gpu g0" in shown()  # nothing more to say
    notes = {
        "poisoned": "WEIGHTS NOT AS LOADED",
        "stopped": "STOPPED (until a load or a restore)",
        "unfollowed": "A SERVER COULD NOT GO ON",
        "filling": "PLACEHOLDERS (its first load is being written)",
    }
    for flag, note in notes.items():
        said.clear()
        said[flag] = 1
        out = shown()
        assert [n for n in notes.values() if n in out] == [note]


def test_the_tensors_among_a_tensors_attributes_are_held_too():
    packed = ("T", {"storage": 1}, [("scale", ("T", {"storage": 2}))])
    assert [m["storage"] for m in export._metas(packed)] == [1, 2]


def test_a_tensor_loading_made_travels_with_its_attributes():
    weight = torch.arange(4.0)
    weight.is_shuffled = True  # a layout flag, as on a loaded weight
    packed = export._pack((weight, 32), export._Exporter())
    made = export._unpack(packed, lambda meta: weight.clone())
    assert made[0].is_shuffled is True and made[1] == 32
    # A load into what is held checks them: another layout is not written.
    other = torch.arange(4.0)
    other.is_shuffled = False
    with pytest.raises(ValueError, match="is_shuffled"):
        export._rewrite_packed(packed, (other, 32), lambda meta: weight, "fused")
    same = torch.arange(4.0)
    same.is_shuffled = True
    assert export._rewrite_packed(packed, (same, 32), lambda meta: weight, "f") == 0
    # One without any travels as it did.
    assert len(export._pack(torch.zeros(1), export._Exporter())) == 2


def test_the_command_line_does_not_change_weights(cache_dir):
    # A server's /model_weight routes do (`stop` is one of those, no command
    # here); `daemon` is how a launch starts one.
    for argv in (["load", "/b"], ["stop"], ["shutdown", "/b"], ["daemon"]):
        with pytest.raises(SystemExit):
            cli.main(argv)


@pytest.mark.parametrize("asked", [False, True])
def test_the_command_line_runs_a_daemon_with_what_a_launch_recorded(
    cache_dir, monkeypatch, asked
):
    monkeypatch.setenv("ATOM_PRELOAD", "1")
    record = preload._launch_path(preload.record_launch("m", {"tp": 2}, asked))
    ran = []
    with atom_without_aiter() as load:
        daemon = load("atom.model_loader.weight_cache.daemon")
        monkeypatch.setattr(daemon, "run_daemon", lambda *args: ran.append(args))
        assert cli.main(["daemon", record]) == 0
    ((engine, placeholders),) = ran
    assert (engine.model, engine._get_engine_kwargs()) == ("m", {"tp": 2})
    # A parallel first start or not, as the launch recorded it.
    assert placeholders is asked


def test_the_api_server_runs_a_daemon_started_by_hand_without_placeholders(
    monkeypatch,
):
    ran = []
    monkeypatch.setenv("ATOM_PRELOAD", "daemon")
    monkeypatch.setattr(sys, "argv", ["api_server", "--model", "m"])
    monkeypatch.setattr(api_server, "_setup_frontend", lambda args: ran.append("up"))
    with atom_without_aiter() as load:
        daemon = load("atom.model_loader.weight_cache.daemon")
        monkeypatch.setattr(
            daemon,
            "run_daemon",
            lambda engine, placeholders: ran.append((engine.model, placeholders)),
        )
        api_server.main()
    # No launch asked it for a parallel first start; and it serves no requests.
    assert ran == [("m", False)]


def test_what_a_launch_decided_reaches_its_ranks(launch):
    # In its engine's Config, where no engine argument sets it.
    field = {f.name: f for f in dataclasses.fields(Config)}["weight_cache_session"]
    assert field.default is None and not field.init
    config = Config.__new__(Config)  # a real one, with no checkpoint to read
    config.parallel_config = ParallelConfig()
    assert session.open_session(config, "m", {}, False) is True
    # Each engine's processes get a copy of that Config, pickled to them.
    theirs = pickle.loads(pickle.dumps(engine_core_mgr.engine_config(config, 1, 0)))
    assert isinstance(theirs, Config) and theirs is not config
    assert theirs.weight_cache_session == config.weight_cache_session
    assert theirs.weight_cache_session["launch"] == "1_1.0"
    assert theirs.parallel_config.data_parallel_rank == 1


def test_gpus_are_asked_of_another_process(monkeypatch, tmp_path):
    # One identity for each GPU a process started from here sees (none on a
    # host without GPUs).
    assert len(preload.gpu_identities()) == torch.cuda.device_count()
    # What that process prints last is the answer, whatever a hook prints.
    said = SimpleNamespace(returncode=0, stdout='a hook\n["GPU-a|0000:01:00"]\n')
    monkeypatch.setattr(preload.subprocess, "run", lambda *a, **k: said)
    assert preload.gpu_identities() == ["GPU-a|0000:01:00"]
    said.returncode, said.stderr = 1, "no runtime"
    with pytest.raises(RuntimeError, match="no runtime"):
        preload.gpu_identities()
    # A GPU's memory in use, as the kernel counts it for that PCI address.
    assert preload.vram_used("GPU-none|ffff:ff:1f") is None  # no such device
    (tmp_path / "0000:01:00.0").mkdir()
    (tmp_path / "0000:01:00.0" / "mem_info_vram_used").write_text("4096\n")
    monkeypatch.setattr(preload, "PCI_SYSFS_ROOT", tmp_path)
    assert preload.vram_used("GPU-a|0000:01:00") == 4096


def test_a_stopped_daemons_memory_is_waited_for(launch, monkeypatch):
    # The driver frees it after the process has gone.
    used = iter([10, 9, 5, 1])
    monkeypatch.setattr(time, "sleep", lambda s: None)
    preload.await_freed(lambda: next(used, 1), 10, 8, "gpu0")
    assert next(used, None) is None  # until it held 0.9 x 8 less
    preload.await_freed(lambda: pytest.fail("asked"), None, 8, "gpu0")  # not told
    # One stop takes the daemon off both GPUs: what each had in use is read
    # before it, and both are waited for.
    ranks = [session._Rank(_GPUS[i], f"gpu{i}", {}) for i in range(2)]
    did, waited = [], []
    monkeypatch.setattr(session, "vram_used", lambda gpu: did.append(gpu) or 10)
    stop = lambda path: did.append(path) or (7 if path == _GPUS[0] else None)
    monkeypatch.setattr(session, "stop_daemon", stop)
    monkeypatch.setattr(
        session, "await_freed", lambda used, *a: waited.append((used(), *a))
    )
    held = dict.fromkeys(_GPUS, _STATE)
    session._stop_daemon(ranks, held, [], 7, "1_1.0")
    assert did == ["gpu0", "gpu1", *_GPUS, "gpu0", "gpu1"]
    assert waited == [(10, 10, 4, "gpu0"), (10, 10, 4, "gpu1")]
    # No daemon held the GPUs any more: nothing to wait for.
    monkeypatch.setattr(session, "stop_daemon", lambda path: None)
    session._stop_daemon(ranks, held, [], 7, "1_1.0")
    assert len(waited) == 2


def test_a_stopped_daemon_is_waited_for_until_it_is_off_its_gpu(
    stop_fakes, monkeypatch
):
    now, sent = stop_fakes
    state = {"pid": 5, "daemon_pid": 7}
    gone = {}  # when it lets go of the GPU's lock, when its process there exits

    # Its main process gone already: the one on the GPU is waited for all the same.
    def main_gone(pid, sig):
        sent.append((pid, sig))
        raise ProcessLookupError

    monkeypatch.setattr(os, "kill", main_gone)
    monkeypatch.setattr(preload, "daemon_state", lambda path: state)
    monkeypatch.setattr(preload, "_ancestors", lambda pid: [7])
    monkeypatch.setattr(preload, "daemon_alive", lambda path: now[0] <= gone["lock"])
    monkeypatch.setattr(
        preload, "_pid_running", lambda pid, created=None: now[0] <= gone["process"]
    )
    # Its main pid, once both have: whichever is the later.
    for lock, process in ((1, 3), (3, 1)):
        now[0], gone["lock"], gone["process"] = 0.0, lock, process
        assert preload.stop_daemon("/x.sock") == 7 and 3 < now[0] < 4
    # One whose process stays there is an error at the deadline, told once.
    now[0], gone["process"] = 0.0, 1e4
    del sent[:]
    with pytest.raises(RuntimeError, match=r"\(pid 7\) has not .* this GPU 180s"):
        preload.stop_daemon("/x.sock")
    assert sent == [(7, signal.SIGTERM)] and 180 <= now[0] <= 181


def test_a_daemon_that_exits_by_itself_while_it_is_stopped_is_gone(monkeypatch):
    # E.g. one whose load cannot be cached: the launch goes on to a disk load.
    gone = SimpleNamespace(running=iter([True]), alive=iter([True]))
    state = {"pid": _NO_PID, "daemon_pid": _NO_PID}
    monkeypatch.setattr(preload, "daemon_state", lambda path: state)
    monkeypatch.setattr(
        preload, "_pid_running", lambda pid, created=None: next(gone.running, False)
    )
    monkeypatch.setattr(preload, "daemon_alive", lambda path: next(gone.alive, False))
    monkeypatch.setattr(os, "kill", lambda *a: pytest.fail("signalled"))
    assert preload.stop_daemon("/x.sock") is None
    # Still there, in a PID namespace this process does not see: an error.
    gone.running = iter([True])
    monkeypatch.setattr(preload, "daemon_alive", lambda path: True)
    with pytest.raises(RuntimeError, match="PID namespace"):
        preload.stop_daemon("/x.sock")


def test_a_daemon_that_exits_while_asked_who_uses_it_is_gone(cache_dir, monkeypatch):
    path = os.path.join(transport.socket_dir(), "gpu_exit.sock")
    main = os.path.join(transport.socket_dir(), "daemon_exit.sock")
    with open(path + ".state", "w") as f:
        json.dump({"socket": main}, f)
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(main)
    listener.listen(2)

    def hung_up(sock):
        raise ConnectionError("weight cache peer closed the connection")

    monkeypatch.setattr(preload, "_recv", hung_up)
    try:
        monkeypatch.setattr(preload, "daemon_alive", lambda p: False)
        assert preload._hold_unused(path, wait_s=0) == (None, None)
        monkeypatch.setattr(preload, "daemon_alive", lambda p: True)
        assert "could not ask" in preload._hold_unused(path, wait_s=0)[1]
    finally:
        listener.close()


def test_a_server_learns_what_its_daemon_holds_beside_the_weights(loop, client):
    # For the KV budget, which counts only the weights, as a disk load would.
    assert client.daemon_load_extra() == 0
    assert isinstance(_from_cache(client), _Model)
    assert client.daemon_load_extra() == 7 << 20


# --------------------------------------------------------------------------
# Where modules' post_load hooks run (run_post_load_hooks): in the serving
# process after a checkpoint load, a cache hit or a daemon's write, never
# inside the daemon's load, whose process changes are exported to every client.
# --------------------------------------------------------------------------


class _Hooked(nn.Module):
    """A module with a ``post_load`` hook, counting its runs."""

    def __init__(self, config=None):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(2), requires_grad=False)
        self.post_loads = 0

    def post_load(self):
        self.post_loads += 1


def _checkpoint_config(tmp_path):
    return SimpleNamespace(
        model=str(tmp_path),
        hf_config=SimpleNamespace(num_hidden_layers=1),
        load_dummy="empty",
        speculative_config=None,
        weight_cache_session=None,  # its launch has no daemon
    )


def test_the_daemons_load_runs_no_post_load_hook(monkeypatch, tmp_path):
    built = []

    def build(config, model_class, device):
        built.append(_Hooked())
        return built[-1]

    with atom_without_aiter() as load:
        daemon = load("atom.model_loader.weight_cache.daemon")
        monkeypatch.setattr(daemon, "compute_key", lambda config, rank: {})
        monkeypatch.setattr(daemon, "build_model", build)
        loader = daemon._DaemonLoad(0, False)
        model = loader(_checkpoint_config(tmp_path), _Hooked, torch.device("cpu"))
    assert model is built[0]
    assert model.post_loads == 0


@pytest.mark.parametrize("fails", ["build", "load"])
def test_a_drafter_the_daemon_cannot_build_or_load_goes_uncached(
    monkeypatch, tmp_path, caplog, fails
):
    config = _checkpoint_config(tmp_path)
    config.speculative_config = object()

    def broken(*args):
        raise RuntimeError(f"no mtp weights ({args[-1]})")

    steps = {"build": lambda c, d, target, rank: "it", "load": lambda c, drafter: None}
    steps[fails] = broken
    with atom_without_aiter() as load:
        daemon = load("atom.model_loader.weight_cache.daemon")
        monkeypatch.setattr(daemon, "compute_key", lambda config, rank: {})
        monkeypatch.setattr(daemon, "build_model", lambda c, cls, d: _Hooked())
        monkeypatch.setattr(daemon, "worker_process_name", lambda c, rank: "TP0")
        monkeypatch.setattr(daemon, "_build_draft", steps["build"])
        monkeypatch.setattr(daemon, "_load_draft", steps["load"])
        loader = daemon._DaemonLoad(0, False)
        model = loader(config, _Hooked, torch.device("cpu"))
    # The model is held all the same; the servers load that drafter from disk.
    assert model is loader.rec.model and loader.draft is None
    assert "TP0: the drafter is not cached" in caplog.text
    # Its build is given the rank, its load the drafter built.
    assert f"no mtp weights ({0 if fails == 'build' else 'it'})" in caplog.text


def test_a_daemon_holds_the_drafter_it_loaded_for_its_model(monkeypatch, tmp_path):
    config = _checkpoint_config(tmp_path)
    config.speculative_config = object()
    built = []

    def build(config, device, target, rank):
        built.append((target, rank))
        return "its drafter"

    def loaded(config, drafter):
        return "load of", drafter

    with atom_without_aiter() as load:
        daemon = load("atom.model_loader.weight_cache.daemon")
        monkeypatch.setattr(daemon, "compute_key", lambda config, rank: {})
        monkeypatch.setattr(daemon, "build_model", lambda c, cls, d: _Hooked())
        monkeypatch.setattr(daemon, "_build_draft", build)
        monkeypatch.setattr(daemon, "_load_draft", loaded)
        loader = daemon._DaemonLoad(3, False)
        model = loader(config, _Hooked, torch.device("cpu"))
    # What its servers map and a `load` writes: the record of that load, of
    # the drafter built on this rank for the model this load built.
    assert loader.draft == ("load of", "its drafter")
    assert built == [(model, 3)]


def test_a_drafter_is_built_for_its_target_and_loaded_as_built(monkeypatch, tmp_path):
    seen = []
    build = lambda config, device, runner: seen.append((device, runner)) or "it"
    rope = SimpleNamespace(rope_parameters={"mrope_section": [1]})
    with atom_without_aiter() as load:
        daemon = load("atom.model_loader.weight_cache.daemon")
        monkeypatch.setattr(daemon, "construct_drafter", build)
        monkeypatch.setattr(daemon, "get_hf_text_config", lambda hf: rope)
        config = _checkpoint_config(tmp_path)
        config.tensor_parallel_size, config.kv_transfer_config = 4, None
        assert daemon._build_draft(config, "cpu", "target", 2) == "it"
        # A built drafter's load: the one built, not another.
        drafter = SimpleNamespace(model=_Hooked(), load_weights=lambda: {"w"})
        rec = daemon._load_draft(config, drafter)
    # What building a drafter reads from its runner, as ModelRunner sets it.
    ((device, runner),) = seen
    assert device == "cpu" and runner.config is config
    assert (runner.model, runner.rank, runner.world_size) == ("target", 2, 4)
    assert runner.use_mrope and not runner.tokenID_processor.is_pd_producer
    assert rec.model is drafter.model and rec.drafter is drafter
    assert rec.loaded == {"w"} and rec.model.post_loads == 0


def test_a_checkpoint_load_runs_post_load_hooks_once(monkeypatch, tmp_path):
    config = _checkpoint_config(tmp_path)
    with atom_without_aiter() as load:
        model_runner = load("atom.model_engine.model_runner")
        monkeypatch.setattr(model_runner, "build_model", lambda c, cls, d: _Hooked())
        runner = object.__new__(model_runner.ModelRunner)
        runner.rank, runner.rank_name = 0, "TP0"
        model = runner._build_and_load_model(config, _Hooked, torch.device("cpu"))
        assert model.post_loads == 1

        drafter = SimpleNamespace(model=_Hooked(), load_model=lambda target: None)
        monkeypatch.setattr(model_runner, "construct_drafter", lambda c, d, r: drafter)
        runner.config = SimpleNamespace(
            speculative_config=SimpleNamespace(method="mtp")
        )
        runner.device, runner.model = torch.device("cpu"), model
        assert runner._build_and_load_drafter() is drafter
    assert drafter.model.post_loads == 1
    assert model.post_loads == 1  # the target's hooks are not run again


class _HookedModel(_Model):
    def __init__(self, config):
        super().__init__(config)
        self.post_loads = 0

    def post_load(self):
        self.post_loads += 1


class _HookedDrafter(_Drafter):
    def __init__(self, config):
        self.model = _HookedModel(config)


def test_a_cache_hit_runs_post_load_hooks_once(loop, client, monkeypatch):
    monkeypatch.setattr(client, "construct_drafter", lambda c, d, r: _HookedDrafter(c))
    cpu = torch.device("cpu")
    config = _config()
    target = client.load_from_cache(config, _HookedModel, cpu, rank=0)
    assert isinstance(target, _HookedModel) and target.post_loads == 1
    drafter = client.load_drafter_from_cache(config, cpu, None, target, rank=0)
    assert drafter.model.post_loads == 1
    assert target.post_loads == 1


# -- EPLB: its servers move the experts they map -----------------------------


def test_what_eplb_makes_of_the_expert_slots_is_in_the_key(tmp_path, monkeypatch):
    off, on = (_key(tmp_path, monkeypatch, eplb_enable=on) for on in (False, True))
    assert key._diff_key(off, on) == ["options.eplb_enable: daemon=False client=True"]
    # A rank holds that many slots more.
    none, two = (
        _key(
            tmp_path,
            monkeypatch,
            eplb_config=SimpleNamespace(
                num_redundant_experts=n, include_draft_layers=False
            ),
        )
        for n in (0, 2)
    )
    name = "options.eplb_config.num_redundant_experts"
    assert key._diff_key(none, two) == [f"{name}: daemon=0 client=2"]
    # Its servers move the drafter's experts too: a drafter held moved.
    off, on = (
        _key(
            tmp_path,
            monkeypatch,
            eplb_config=SimpleNamespace(
                num_redundant_experts=0, include_draft_layers=flag
            ),
        )
        for flag in (False, True)
    )
    name = "options.eplb_config.include_draft_layers"
    assert key._diff_key(off, on) == [f"{name}: daemon=False client=True"]


def _two_gpu_daemon(daemons, name):
    """A daemon of launches that move their weights, on two GPUs whose
    storages 1-3 and 11-13 hold the layers 3-5: (it, the GPUs' names)."""
    views = [
        {base + i: torch.zeros(4, dtype=torch.uint8) for i in (1, 2, 3)}
        for base in (0, 10)
    ]
    places = [
        {f"layers.{2 + i}.mlp": {base + i} for i in (1, 2, 3)} for base in (0, 10)
    ]
    gpus = {
        "gpu_a": ({"key": "a"}, views[0], places[0]),
        "gpu_b": ({"key": "b"}, views[1], places[1]),
    }
    d = daemons(name, gpus, keys={"gpu_a": {}, "gpu_b": {}}, moves=True)
    return d, [os.path.basename(p) for p in d.paths.values()]


def _ranks(d, launch):
    """The connections a launch's ranks have their weights over, by GPU."""
    return [
        d.ask(p, cmd="get", gpu=os.path.basename(p), launch=launch)[0]
        for p in d.paths.values()
    ]


def _moved(conn, layer, row):
    """A server rank moves a layer's experts and says so, as EPLB does."""
    place = f"layers.{layer}.mlp"
    transport._send(conn, {"moving": {layer: place}})
    transport._send(conn, {"moved": {layer: place}, "rows": {layer: row}})


def test_experts_a_launch_moved_stay_where_it_left_them(daemons):
    d, (a, b) = _two_gpu_daemon(daemons, "ep")
    loads = []
    d.server.load = lambda model, only=None: loads.append((model, only)) or []
    main, reply = d.ask(cmd="attach", launch="A", keys={a: {}, b: {}})
    assert reply == {"fits": True, "placement": {}}
    ranks = _ranks(d, "A")
    # Another launch gets none of them while that one has them.
    for request in ({"cmd": "get", "gpu": a}, {"cmd": "attach", "keys": {}}):
        other, reply = d.ask(launch="B", **request)
        assert "moves the daemon's weights" in reply["error"]
        assert not reply["changing"] and not reply["leaving"]
        other.close()
    for rank in ranks:
        _moved(rank, 3, [1, 0, 1])
    wait_until(
        lambda: len(d.server.placed.get(3, (None, ()))[1]) == 2, "layer 3 placed twice"
    )
    # Its main process has gone, its ranks not yet: one that comes now is
    # told to ask again.
    main.close()
    wait_until(lambda: not d.server.launches, "the daemon without launches")
    early, reply = d.ask(cmd="attach", launch="B", keys={a: {}, b: {}})
    assert reply["leaving"] and "moves the daemon's weights" in reply["error"]
    early.close()
    for rank in ranks:
        rank.close()
    wait_until(lambda: not d.server._users(), "the daemon without users")
    # Nothing is loaded again: the next launch starts from that placement.
    theirs, reply = d.ask(cmd="attach", launch="B", keys={a: {}, b: {}})
    assert reply == {"fits": True, "placement": {3: [1, 0, 1]}} and loads == []
    theirs.close()


def test_layers_a_launch_was_moving_when_it_died_are_loaded_again(daemons):
    d, (a, b) = _two_gpu_daemon(daemons, "ek")
    loads, done = [], threading.Event()

    def load(model, only=None):
        loads.append((model, only))
        done.wait(WAIT_S)
        d.server.settled({"layers.4.mlp", "layers.5.mlp"})  # as `_load` does
        return []

    d.server.load = load
    try:
        on_a, on_b = _ranks(d, "A")
        for rank in (on_a, on_b):
            _moved(rank, 3, [1, 0, 1])
        # Killed while layer 4 moved on one GPU, with layer 5 on the other
        # GPU still where it was: what each said before it died counts.
        _moved(on_a, 4, [0, 0, 1])
        transport._send(on_b, {"moving": {4: "layers.4.mlp"}})
        _moved(on_a, 5, [1, 1, 0])
        on_a.close()
        on_b.close()
        # Those two layers on both GPUs, and a launch that comes meanwhile
        # waits for it.
        wait_until(lambda: loads, "a load")
        assert loads == [(None, {a: {2, 3}, b: {12, 13}})]
        late, reply = d.ask(cmd="attach", launch="B", keys={a: {}, b: {}})
        assert reply["changing"] and "loaded or restored" in reply["error"]
        late.close()
        done.set()
        wait_until(lambda: not d.server._changing.locked(), "the change done")
        # They are where a load leaves them; layer 3 where the launch left it.
        theirs, reply = d.ask(cmd="attach", launch="B", keys={a: {}, b: {}})
        assert reply == {"fits": True, "placement": {3: [1, 0, 1]}}
        theirs.close()
    finally:
        done.set()


def test_a_layer_its_ranks_left_at_different_placements_is_loaded_again(daemons):
    d, (a, b) = _two_gpu_daemon(daemons, "ed")
    loads = []

    def load(model, only=None):
        loads.append((model, only))
        d.server.settled({"layers.4.mlp"})  # as `_load` does
        return []

    d.server.load = load
    on_a, on_b = _ranks(d, "A")
    for rank in (on_a, on_b):
        _moved(rank, 3, [1, 0, 1])
    # Both wrote layer 4, one a step of the rebalance behind the other.
    _moved(on_a, 4, [0, 0, 1])
    _moved(on_b, 4, [0, 1, 0])
    on_a.close()
    on_b.close()
    wait_until(lambda: loads and not d.server._changing.locked(), "a load done")
    # It is neither rank's placement to hand on: loaded again on both GPUs.
    assert loads == [(None, {a: {2}, b: {12}})]
    theirs, reply = d.ask(cmd="attach", launch="B", keys={a: {}, b: {}})
    assert reply == {"fits": True, "placement": {3: [1, 0, 1]}}
    theirs.close()


def test_layers_loaded_again_under_a_stop_leave_the_weights_stopped(daemons):
    d, (a, _) = _two_gpu_daemon(daemons, "es")

    def load(model, only=None):
        d.server.settled({"layers.4.mlp"})
        return d.server.resume(changed=True)  # as `_load` ends

    d.server.load = load
    on_a, on_b = _ranks(d, "A")
    transport._send(on_a, {"moving": {4: "layers.4.mlp"}})
    wait_until(lambda: d.server.moving.get(a), "a layer moving on GPU a")
    d.server.stopped = True  # a `stop`, before the launch went
    on_a.close()
    on_b.close()
    settled = lambda: not (d.server._unsettled() or d.server._changing.locked())
    wait_until(lambda: not d.server._users() and settled(), "no users, all settled")
    assert d.server.stopped  # nobody asked for them to be used


def test_layers_that_could_not_be_loaded_again_stay_marked(daemons, monkeypatch):
    d, (a, b) = _two_gpu_daemon(daemons, "ef")
    errors = []
    monkeypatch.setattr(transport.logger, "error", errors.append)
    d.server.load = lambda model, only=None: ["its checkpoint is gone"]
    # Killed between two ranks' moves of a layer: one has moved its
    # experts, the other has not begun, so no rank's layer is torn.
    on_a, on_b = _ranks(d, "A")
    _moved(on_a, 4, [0, 0, 1])
    on_a.close()
    on_b.close()
    wait_until(lambda: errors, "an error")
    assert "its checkpoint is gone" in errors[0]
    assert d.server._unsettled() and not d.server._changing.locked()
    # No launch takes them as a load leaves them: it is told why, and not
    # to wait, so it replaces the daemon.
    requests = (
        {"cmd": "get", "gpu": a},
        {"cmd": "attach", "keys": {a: {}, b: {}}},
    )
    for request in requests:
        conn, reply = d.ask(launch="B", **request)
        assert "half-moved" in reply["error"]
        assert "its checkpoint is gone" in reply["error"]
        assert not reply["changing"] and not reply["leaving"]
        conn.close()
    # A load that writes them all leaves nothing to keep it closed for.
    d.server.settled(None)
    assert d.server._torn == []
    conn, reply = d.ask(cmd="attach", launch="B", keys={a: {}, b: {}})
    assert reply == {"fits": True, "placement": {}}
    conn.close()


def test_layers_are_not_loaded_again_from_files_that_changed_since(
    daemons, monkeypatch
):
    d, (a, b) = _two_gpu_daemon(daemons, "ec")
    d.server.model = "/c"
    keys, wrote = [{"checkpoint": "c"}] * 2, []

    def write(key, payload, only, ready):
        wrote.append(ready(["some groups"]))
        return only

    daemon = _daemon_module()
    _write_threads(monkeypatch, daemon, write)
    # The files of the checkpoint held were replaced in place: another digest.
    now = {"checkpoint": "c, saved again"}
    launch = lambda args, model: (None, [(0, now), (1, now)], [now] * 2)
    _laid_out(monkeypatch, daemon, launch)
    d.server.load = lambda model, only=None, said=None: daemon._load(
        _HELD, model, d.server, [a, b], keys, [], only, said, fill=None
    )
    errors = []
    monkeypatch.setattr(transport.logger, "error", errors.append)
    # A launch dies as one of its ranks moves a layer's experts.
    on_a, on_b = _ranks(d, "A")
    transport._send(on_a, {"moving": {5: "layers.5.mlp"}})
    wait_until(lambda: d.server.moving.get(a), "a layer moving on GPU a")
    on_a.close()
    on_b.close()
    wait_until(lambda: errors, "an error")
    # That layer from these files beside the others' old values would be
    # served under the new files' key: nothing is written.
    assert "changed on disk" in errors[0] and not wrote
    assert keys == [{"checkpoint": "c"}] * 2
    # No launch takes them, and none waits: the next one replaces the daemon.
    conn, reply = d.ask(cmd="attach", launch="B", keys=dict(d.server.keys))
    assert "changed on disk" in reply["error"] and not reply["changing"]
    conn.close()


def test_torn_layers_no_load_wrote_again_keep_the_weights_closed(daemons):
    d, (a, b) = _two_gpu_daemon(daemons, "es")
    loads = []
    d.server.load = lambda model, only=None: loads.append(only) or []
    # A stop is under way when the launch that was moving them goes: the
    # daemon cannot load them again then, and nothing does later.
    conn, _ = d.ask(cmd="get", gpu=a, launch="A")
    transport._send(conn, {"moving": {4: "layers.4.mlp"}})
    wait_until(lambda: d.server._unsettled(), "an unsettled layer")
    assert d.server._changing.acquire(blocking=False)
    conn.close()
    wait_until(lambda: not d.server._users(), "the daemon without users")
    with d.server._lock:  # it has seen the launch go
        d.server._changing.release()
    conn, reply = d.ask(cmd="attach", launch="B", keys={a: {}, b: {}})
    assert "half-moved" in reply["error"] and not reply["changing"]
    assert not loads
    conn.close()
    # While the launch that moves them has them, they are its own: its
    # main process attaches once its ranks serve, a rebalance or not.
    d.server.settled(None)
    rank, _ = d.ask(cmd="get", gpu=b, launch="C")
    transport._send(rank, {"moving": {5: "layers.5.mlp"}})
    wait_until(lambda: d.server._unsettled(), "an unsettled layer")
    mine, reply = d.ask(cmd="attach", launch="C", keys={a: {}, b: {}})
    assert reply["fits"]
    d.server.stopping = True  # the test's end: nothing to load again
    for conn in (rank, mine):
        conn.close()


def test_a_rank_names_the_experts_it_moves_by_their_place_in_the_loaded_model(
    daemons, client, monkeypatch
):
    d, (a, _) = _two_gpu_daemon(daemons, "ex")
    d.server.load = lambda model, only=None: []
    holder, errors = d.holders["gpu_a"], []
    monkeypatch.setattr(transport.logger, "error", errors.append)
    paths = list(d.paths.values())
    model = nn.Module()
    model.layers = nn.ModuleList(nn.Module() for _ in range(6))
    for layer in model.layers:
        layer.mlp = nn.Linear(1, 1)
    conn, _ = d.ask(paths[0], cmd="get", gpu=a, launch="1_1.0")
    order, send = [], client._send

    def told(sock, said):
        order.append(next(iter(said)))
        send(sock, said)

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: order.append("device"))
    monkeypatch.setattr(client, "_send", told)
    try:
        # As its load makes it, from what the daemon said of the launch before.
        held = client._Experts(conn, model, {"3": [1, 0]})
        assert held.placement == {3: [1, 0]}  # by layer, as EPLB numbers them
        held.moving({4: model.layers[4].mlp})
        wait_until(lambda: holder.moving == {4: {2}}, "layer 2 moving to 4")
        held.moved({4: model.layers[4].mlp}, {4: [0, 0, 1]})
        wait_until(lambda: holder.moved == {2}, "layer 2 moved")
        assert d.server.placed[4][0] == "layers.4.mlp" and not errors
        # Written, the device waited for, before the daemon hears they moved.
        assert order == ["moving", "device", "moved"]
        # Named from another model than the one loaded (a wrapped one), a
        # place is none of the plan's: said once, not taken as "no storage
        # moved".
        wrapped = nn.Module()
        wrapped.model = model
        for _ in range(2):
            client._Experts(conn, wrapped, {}).moving({5: model.layers[5].mlp})
        # Both are in by the time a later one is.
        held.moving({3: model.layers[3].mlp})
        wait_until(lambda: 3 in holder.moving, "a move to 3")
        assert 5 in holder.moving and len(errors) == 1
        assert "'model.layers.5.mlp'" in errors[0]
    finally:
        conn.close()


def test_what_a_load_wrote_is_where_a_load_leaves_it(daemons, monkeypatch, tmp_path):
    d, (a, b) = _two_gpu_daemon(daemons, "st")
    d.server.model = "/c"
    other = str(tmp_path / "d")
    os.mkdir(other)
    keys, loaders, went = [{"checkpoint": "c"}] * 2, [], []

    def write(key, payload, only, ready):
        # A rank says the groups its own storages lie in.
        went.append(ready(only and [f"the group of {sorted(only)}"]))
        return only

    daemon = _daemon_module()
    _write_threads(monkeypatch, daemon, write)
    key_of = lambda model: {"checkpoint": os.path.basename(model)}
    ranks = lambda model: [(0, key_of(model)), (1, key_of(model))]
    launch = lambda args, model: (None, ranks(model), [key_of(model)] * 2)
    _laid_out(monkeypatch, daemon, launch)
    load = lambda model, only=None, said=None: daemon._load(
        _HELD, model, d.server, [a, b], keys, loaders, only, said, fill=None
    )
    d.server.load = load

    def placement():
        """Where the next launch is told the experts are."""
        conn, reply = d.ask(cmd="attach", launch="B", keys=dict(d.server.keys))
        conn.close()
        wait_until(lambda: not d.server._users(), "the daemon without users")
        return reply["placement"]

    # A launch left the experts of two layers elsewhere, and died as one
    # of its ranks began to move a third layer's.
    on_a, on_b = _ranks(d, "A")
    for rank in (on_a, on_b):
        _moved(rank, 3, [1, 0, 1])
        _moved(rank, 4, [0, 0, 1])
    transport._send(on_a, {"moving": {5: "layers.5.mlp"}})
    on_a.close()
    on_b.close()
    # That layer is loaded again by the daemon itself: whole, as a load
    # leaves it, and the next server gets its storages.
    settled = lambda: not (
        d.server._users() or d.server._unsettled() or d.server._changing.locked()
    )
    wait_until(settled, "every layer settled")
    assert not d.holders["gpu_a"].moving
    conn, reply = d.get()
    assert "error" not in reply
    conn.close()
    wait_until(lambda: not d.server._users(), "the daemon without users")
    assert placement() == {3: [1, 0, 1], 4: [0, 0, 1]}
    # Layer 4's storages are written again: it is where a load leaves it.
    assert load(None, {a: {2}, b: {12}}, {}) == []
    assert placement() == {3: [1, 0, 1]}
    # Every rank wrote what any of them named: a group's load may be collective.
    assert went[-2:] == [["the group of [12]", "the group of [2]"]] * 2
    # Another checkpoint is written whole: nothing is known of any layer.
    assert load(other, None, {}) == []
    assert placement() == {} and keys == [{"checkpoint": "d"}] * 2


def test_a_place_of_the_plan_is_another_one_or_below_it():
    below = transport._at_or_below
    # A module's own place, its children's, and what hangs off it ("::").
    for place in ("layers.1", "layers.1.mlp", "layers.1::x"):
        assert below(place, "layers.1")
    assert not below("layers.10.mlp", "layers.1") and not below("layers", "layers.1")


def test_a_daemon_rank_tells_what_is_not_as_its_load_left_it(cache_dir):
    views = {k: torch.full((8,), k, dtype=torch.uint8) for k in (1, 2, 3)}
    places = {"layers.0.mlp": {1}, "layers.1.mlp": {2}, "head": {3}}
    holder, _ = _holder(views, places)
    holder._connected(+1)  # a server has them
    assert holder._differs() == set()
    # Its EPLB fills layer 0's replicas when it starts: as loaded, from there.
    holder._moves({"moving": {0: "layers.0.mlp"}})
    views[1][4:] = 9
    holder._moves({"moved": {0: "layers.0.mlp"}, "initial": True})
    assert holder._differs() == set()
    # It moves layer 1's experts and says so: not as loaded, yet what the next
    # server gets.
    holder._moves({"moving": {1: "layers.1.mlp"}})
    views[2][:4] = 7
    holder._moves({"moved": {1: "layers.1.mlp"}})
    assert holder._differs() == {2} and holder._check() == []
    # A change nobody said anything of is found too, and is no server's to get.
    views[3][0] = 5
    assert holder._differs() == {2, 3} and holder._check() == [3]
    # Written again, those two: all as loaded.
    views[2].fill_(2)
    views[3].fill_(3)
    assert holder._filled("a", "/a", {2, 3}) == []
    assert holder._differs() == set() and holder._check() == []
    holder.lock.release()


def test_a_restore_writes_again_only_what_still_differs():
    daemon = _daemon_module()
    did, differs, failed = [], {"g0": set(), "g1": set()}, []

    def load(model, only=None, said=None):
        did.append(("load", model, only))
        said["bytes_rewritten"] = 8
        return []

    server = SimpleNamespace(
        cannot_stop=lambda rewrite=False: [],
        undo=lambda: (["EPLB"], list(failed)),
        _ask=lambda gpu, what: differs[gpu],
        resume=lambda changed: did.append(("use", changed)) or [],
        stop=lambda firm: did.append(("stop", firm)) or [],
        load=load,
        stopped=False,
    )
    said: dict = {}
    # Undone, and every storage as loaded: the servers go on, nothing written.
    assert daemon._restore(server, ["g0", "g1"], said) == []
    assert did == [("use", False)]
    assert said == {"undone": ["EPLB"], "storages_differed": 0, "bytes_rewritten": 0}
    # One storage still differs: that one is written, on the GPU it is on.
    differs["g1"] = {7}
    assert daemon._restore(server, ["g0", "g1"], said) == []
    assert did[-1] == ("load", None, differs)
    assert (said["storages_differed"], said["bytes_rewritten"]) == (1, 8)
    # A server could not undo: everything is written.
    failed.append("the server of x: no EP group")
    assert daemon._restore(server, ["g0", "g1"], said) == []
    assert did[-1] == ("load", None, None)
    # Refused after an undo that failed: nothing was written, so the weights
    # are not known to be as loaded. No server goes on, and it is said: a
    # failure, also where a `stop` had stopped the servers before.
    server.load = lambda model, only=None, said=None: ["mono kernels"]
    for stopped in (False, True):
        server.stopped, said = stopped, {}
        del did[:]
        why = daemon._restore(server, ["g0", "g1"], said)
        assert why[0] == "the server of x: no EP group" and why[2:] == ["mono kernels"]
        assert "stay stopped until a load" in why[1] and did == [("stop", True)]
        assert said["unfit"] and "writing" not in said
    server.stopped, said = False, {}

    # Written after that undo, and a server could not go on with them: they
    # are as their load left them, so no server is stopped for it.
    def wrote(model, only=None, said=None):
        said["writing"] = True
        return ["the weights are loaded, but a server cannot go on:", "x"]

    server.load = wrote
    why = daemon._restore(server, ["g0", "g1"], {})
    assert why[0] == "the server of x: no EP group" and why[-1] == "x"
    assert did[-1] == ("use", False) and not any("stay stopped" in w for w in why)
    # Refused with everything undone: the servers held for it go on.
    server.load = lambda model, only=None, said=None: ["mono kernels"]
    del failed[:]
    assert daemon._restore(server, ["g0", "g1"], said) == ["mono kernels"]
    assert did[-1] == ("use", False)

    # A rank that has gone when it is asked what differs: said, and the
    # servers held for the undo go on all the same.
    def gone(gpu, what):
        raise EOFError

    server._ask = gone
    del did[:]
    why = daemon._restore(server, ["g0", "g1"], said)
    assert why[-1] == "restore failed: EOFError()" and did == [("use", False)]
    # Unless the undo had failed too.
    failed.append("the server of x: no EP group")
    assert "restore failed: EOFError()" in daemon._restore(server, ["g0", "g1"], said)
    assert did[-1] == ("stop", True)
    del failed[:]

    # Not once a write has stopped the weights: no server goes on with them.
    def stopped_then_lost(model, only=None, said=None):
        server.stopped = True
        raise RuntimeError("lost a rank")

    server._ask, server.load = (lambda gpu, what: differs[gpu]), stopped_then_lost
    del did[:]
    why = daemon._restore(server, ["g0", "g1"], said)
    assert "lost a rank" in why[-1] and did == []


def test_a_restore_that_cannot_undo_leaves_stopped_weights_unfit_too(
    daemons, monkeypatch
):
    views = {1: torch.zeros(4, dtype=torch.uint8)}
    held = {"gpu_a": {"checkpoint": "c"}}
    d = daemons("ru", {"gpu_a": ({"key": {"checkpoint": "c"}}, views)}, keys=held)
    gpu, holder = os.path.basename(d.path), d.holders["gpu_a"]
    keys = [{"checkpoint": "c"}]
    d.server.model = "/c"
    daemon = _daemon_module()
    launch = lambda args, model: (None, [(0, keys[0])], [dict(keys[0])])
    _laid_out(monkeypatch, daemon, launch)
    d.server.load = lambda model, only=None, said=None: daemon._load(
        _HELD, model, d.server, [gpu], keys, [], only, said, fill=None
    )
    d.server.restore = lambda said: daemon._restore(d.server, [gpu], said)
    cannot_undo = lambda event: "no EP group" * (event["event"] == "undo")
    main, told = _served_launch(d, "A", cannot_undo)
    try:
        wait_until(lambda: not d.server.cannot_stop(), "every launch able to stop")
        (its,) = d.server.launches.values()
        its["rewrite"] = "mono kernels keep copies"  # it takes no other weights
        conn, reply = d.ask(cmd="stop")
        conn.close()
        assert reply["why"] == [] and reply["stopped"]
        conn, reply = d.ask(cmd="restore")
        conn.close()
        # The undo failed and the rewrite is refused: not as loaded, so a
        # failure (the route's 500), and no server's to get.
        assert "stay stopped until a load" in reply["why"][1]
        assert reply["failed"] and reply["stopped"]
        wait_until(lambda: holder.poisoned, "the holder poisoned")
        # A load of the checkpoint held is no "nothing to write" then: the
        # servers do not go on with what the undo left.
        conn, reply = d.ask(cmd="load", model="/c")
        conn.close()
        assert "cannot take others" in reply["why"][0] and not reply["failed"]
        assert d.server.stopped and told == ["stop", "undo", "stop"]
    finally:
        main.close()


def test_a_restore_writes_no_group_from_files_that_changed_since(monkeypatch):
    daemon = _daemon_module()
    did, keys = [], [{"checkpoint": "c"}]
    # The files of the checkpoint held were replaced in place: another digest.
    now = {"checkpoint": "c, saved again"}
    launch = lambda args, model: (None, [(0, now)], [now])
    _laid_out(monkeypatch, daemon, launch)
    monkeypatch.setattr(
        daemon.multiprocessing, "get_context", lambda kind: did.append("write")
    )
    server = SimpleNamespace(
        model="/c",
        cannot_stop=lambda rewrite=False: did.append(("asked", rewrite)) or [],
        undo=lambda: ([], []),
        _ask=lambda gpu, what: {7},  # a storage differs from its load
        resume=lambda changed: did.append(("use", changed)) or [],
        stopped=False,
    )
    server.load = lambda model, only=None, said=None: daemon._load(
        _HELD, model, server, ["g0"], keys, [], only, said, fill=None
    )
    said: dict = {}
    # Its group from these files beside the others' old values would be
    # served under the new files' key: refused before anything stops, and the
    # servers held for the undo go on with what they have.
    why = daemon._restore(server, ["g0"], said)
    assert why == ["the checkpoint it holds changed on disk"]
    assert did == [("asked", False)] * 2 + [("use", False)]
    assert "writing" not in said and keys == [{"checkpoint": "c"}]


def test_a_write_process_that_has_gone_is_said_not_waited_for():
    daemon = _daemon_module()
    proc = SimpleNamespace(name="WeightLoad0", exitcode=-9, join=lambda timeout: None)
    # Killed with what it was sent unread: its pipe is reset, not just ended.
    for unread in (False, True):
        ours, theirs = multiprocessing.Pipe()
        if unread:
            ours.send(b"its payload")
        theirs.close()
        assert daemon._loaded([proc], [ours]) == (["WeightLoad0 exited with -9"], [])
        ours.close()


def test_a_load_is_refused_before_a_write_process_starts(monkeypatch, tmp_path):
    daemon = _daemon_module()
    server = SimpleNamespace(cannot_stop=lambda rewrite=False: [], model="/c")
    started = []
    monkeypatch.setattr(
        daemon.multiprocessing, "get_context", lambda kind: started.append(kind)
    )
    # A rank of the daemon has not taken its GPU yet.
    why = daemon._load(None, None, server, ["g0", None], [], [], fill=None)
    assert why == ["the daemon's ranks have not all taken their GPUs yet"]

    # A checkpoint this daemon's launch cannot be laid out for.
    def launch(args, model):
        raise ValueError("no config.json")

    _laid_out(monkeypatch, daemon, launch)
    (why,) = daemon._load(None, str(tmp_path), server, ["g0"], [], [], fill=None)
    assert "cannot be laid out for it" in why and "no config.json" in why

    # Another checkpoint for a launch whose drafter is a checkpoint of its own;
    # the one held, asked by another path, is no other one.
    held = SimpleNamespace(config=SimpleNamespace(speculative_config=_spec(True)))
    keys = [{"checkpoint": "c"}]
    server._ask = lambda gpu, what: False  # nothing of it is poisoned
    server.stopped = server.unfollowed = False
    for found, said in (("d", "a drafter from a checkpoint of its own"), ("c", None)):
        laid = (None, [(0, None)], [{"checkpoint": found}])
        _laid_out(monkeypatch, daemon, lambda args, model, laid=laid: laid)
        why = daemon._load(held, str(tmp_path), server, ["g0"], keys, [], fill=None)
        assert said in why[0] if said else why == []
    assert not started


class _Halved(nn.Linear):
    """A layer whose processing leaves it in another form than it is built in."""

    def process_weights_after_loading(self):
        self.processed = getattr(self, "processed", 0) + 1
        self.weight = nn.Parameter(self.weight.half(), requires_grad=False)


class _Stack(_Layered):
    def __init__(self, config=None):
        super().__init__()
        self.layers[2] = _Halved(2, 2)


def _checkpoint(root, value) -> str:
    """A checkpoint of a `_Stack` whose every tensor holds ``value``."""
    from safetensors.torch import save_file

    root.mkdir()
    tensors = {n: torch.full_like(p, value) for n, p in _Stack().named_parameters()}
    save_file(tensors, str(root / "model.safetensors"))
    return str(root)


@pytest.fixture
def write_process(monkeypatch, tmp_path):
    """One GPU's process of a `load` (`daemon._load_rank`, run here) for a
    daemon rank that holds a loaded `_Stack`, every value 5: its device and
    the daemon's IPC handles replaced; its pipe, the loader and the checkpoint
    (every value 7) real. ``run(only, chosen)``: what it sends, given the
    storages to write again and, as the go, the groups."""
    daemon = _daemon_module()
    served = _Stack()
    served.layers[2].process_weights_after_loading()  # as its load left it
    plan, held = _held_plan(served)
    for tensor in held.values():
        tensor.fill_(5.0)
    w = SimpleNamespace(held=held, models=[], passes=[], free=1 << 40, allocated=0)
    w.model_class, w.daemon = _Stack, daemon
    w.payload = {
        "structure": key.exported_structure(key.structure(_Stack()), {"plan": plan}),
        "export": {"plan": plan},
        "process": {"storages": {}, "host": {}, "changes": []},
        "draft": None,
        # What the held load wrote: every parameter.
        "loaded": sorted(name for name, _ in _Stack().named_parameters()),
    }
    w.config = SimpleNamespace(
        model=_checkpoint(tmp_path / "d", 7.0),
        load_dummy=None,
        hf_config=SimpleNamespace(num_hidden_layers=3),
        speculative_config=None,
        master_addr="127.0.0.1",
        port=8006,
    )
    w.setups = []
    indexed = daemon.wi.indexed_weights_iterator

    def counted(root):
        weights = indexed(root)

        def read(*args):
            w.passes.append(1)
            yield from weights(*args)

        return read

    def get_model(config, device, load):
        w.models.append(load(config, w.model_class, device))

    def maker(export, device):
        # As the real one: only the storages of the export it is given.
        own = {
            meta["storage"]
            for part in export["plan"].values()
            for meta in (*part["params"].values(), *part["buffers"].values())
        }

        def make(meta):
            assert meta["storage"] in own, "a storage of another export"
            return held[meta["storage"]]

        return make, 0

    for name, fake in (
        ("enable_orphan_reaping", lambda: None),
        ("set_process_title", lambda title: None),
        ("worker_process_name", lambda config, rank: f"TP{rank}"),
        ("setup_weight_cache_rank_process", lambda **at: w.setups.append(at)),
        ("tune_gc", lambda: w.setups.append("gc")),
        ("local_device_index", lambda config, rank: rank),
        ("numa_bind_to_node", lambda gpu, what: w.setups.append(("node of", gpu))),
        ("_init_env", lambda config, rank: torch.device("cpu")),
        ("get_model", get_model),
        ("compute_key", lambda config, rank: {"checkpoint": config.model}),
        ("_maker", maker),
        ("_GROUP_BYTES", 1),
    ):
        monkeypatch.setattr(daemon, name, fake)
    monkeypatch.setattr(daemon.wi, "indexed_weights_iterator", counted)
    monkeypatch.setattr(daemon.signal, "pause", lambda: None)  # it has no process
    monkeypatch.setattr(daemon.loader, "MOE_PREPARE_FINALIZE", True)
    monkeypatch.setattr(export, "_STATE", ())  # this process is no daemon's
    for name in ("reset_peak_memory_stats", "synchronize"):
        monkeypatch.setattr(torch.cuda, name, lambda *a: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: w.allocated)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (w.free, 1 << 40))

    def run(only=None, chosen=None):
        ours, theirs = multiprocessing.Pipe()
        for message in (pickle.dumps(w.payload), only, chosen):
            ours.send(message)
        with contextlib.suppress(Exception):  # said on its pipe
            daemon._load_rank(0, w.config, theirs)
        sent = []
        while ours.poll(0):
            sent.append(ours.recv())
        return sent

    w.run = run
    return w


def test_a_write_process_loads_a_checkpoint_where_its_rank_holds_the_model(
    write_process,
):
    w = write_process
    wrote = (None, ({"checkpoint": w.config.model}, None))
    # Ready before any server stops; on the go, the whole checkpoint.
    assert w.run() == [(None, None), wrote]
    assert all(t.eq(7).all() for t in w.held.values())
    # What a rank that holds weights does to itself first, it does too: its
    # rendezvous, its collector, its GPU's memory node.
    rendezvous = {"master_addr": "127.0.0.1", "master_port": "8006"}
    assert w.setups == [rendezvous, "gc", ("node of", 0)]
    (model,) = w.models
    # The model holds what the daemon holds, each layer processed once.
    assert model.layers[2].weight.data_ptr() == w.held[6].data_ptr()
    assert w.held[6].dtype == torch.float16 and model.layers[2].processed == 1
    # Read through its own iterator, a group of modules a pass.
    assert len(w.passes) == 4
    # MoE communication setup is the servers': it has no communicators.
    assert w.daemon.loader.MOE_PREPARE_FINALIZE is False


def test_a_write_process_writes_placeholders_as_a_load_of_the_checkpoint_does(
    write_process,
):
    from safetensors.torch import load_file, save_file

    class Counted(_Stack):  # with a buffer: no parameter, none to write
        def __init__(self, config=None):
            super().__init__()
            self.register_buffer("seen", torch.zeros(1))

    w = write_process
    w.model_class = Counted
    # What a parallel first start's rank holds, and says written: the
    # loader's dummy values, processed as a load processes the checkpoint's.
    config = SimpleNamespace(**vars(w.config))
    rank = w.daemon._DaemonLoad(0, True)
    placeholders = rank(config, Counted, torch.device("cpu"))
    w.payload["loaded"] = sorted(rank.rec.loaded)
    plan, held = _held_plan(placeholders)
    w.held.clear()
    w.held.update(held)
    w.payload["export"] = {"plan": plan}
    built = key.structure(Counted())
    w.payload["structure"] = key.exported_structure(built, {"plan": plan})
    assert placeholders.layers[2].processed == 1
    assert not any(t.eq(7).all() for t in w.held.values())
    wrote = (None, ({"checkpoint": w.config.model}, None))
    assert w.run() == [(None, None), wrote]
    # Held as a load of the checkpoint from disk leaves them.
    direct = Counted()
    w.daemon.load_weights(direct, w.config)
    _, read = _held_plan(direct)
    assert [(t.dtype, t.tolist()) for t in w.held.values()] == [
        (t.dtype, t.tolist()) for t in read.values()
    ]
    # A parameter the checkpoint does not write would keep its placeholder
    # value: the whole write fails.
    path = os.path.join(w.config.model, "model.safetensors")
    tensors = load_file(path)
    del tensors["layers.1.bias"]
    save_file(tensors, path)
    failure, wrote = w.run()[1]
    assert wrote is None and "layers.1.bias: not written" in str(failure)


def test_a_parameter_built_under_two_names_is_written_under_either(
    write_process,
):
    from safetensors.torch import load_file, save_file

    class Tied(_Stack):  # its head under a second name, as tied weights are
        def __init__(self, config=None):
            super().__init__()
            self.out = self.head

    w = write_process
    w.model_class = Tied
    plan = w.payload["export"]["plan"]
    w.payload["structure"] = key.exported_structure(
        key.structure(Tied()), {"plan": plan}
    )
    # A placeholder rank says it written by its first name (`named_parameters`);
    # the checkpoint, and so the loader's record, names it by the other one.
    rank = w.daemon._DaemonLoad(0, True)
    rank(SimpleNamespace(**vars(w.config)), Tied, torch.device("cpu"))
    assert {"head.weight", "out.weight"} & rank.rec.loaded == {"head.weight"}
    w.payload["loaded"] = sorted(rank.rec.loaded)
    path = os.path.join(w.config.model, "model.safetensors")
    tensors = load_file(path)
    tensors["out.weight"] = tensors.pop("head.weight")
    save_file(tensors, path)
    wrote = (None, ({"checkpoint": w.config.model}, None))
    assert w.run() == [(None, None), wrote]
    assert all(t.eq(7).all() for t in w.held.values())


def _draft_model(value, bias=2) -> nn.Module:
    """A drafter's model as a load leaves it, every value ``value``."""
    model = nn.Linear(2, 2)
    model.bias = nn.Parameter(torch.empty(bias))
    for p in model.parameters():
        p.data.fill_(value)
    return model


def _held_drafter(w, monkeypatch) -> set:
    """Give the write process's daemon rank a drafter it holds (every value
    5), from the model's checkpoint, in storages of its own: their keys.
    ``w.draft``: what is built here and what its load leaves (every value 7)."""
    plan, held = _held_plan(_draft_model(5.0))
    for meta in plan[""]["params"].values():
        w.held[100 + meta["storage"]] = held[meta["storage"]]
        meta["storage"] += 100
    storages = dict.fromkeys(k for k in w.held if k >= 100)
    export = {"plan": plan, "storages": storages}
    w.payload["draft"] = {
        "export": export,
        "process": {"storages": {}, "host": {}, "changes": []},
        "structure": key.exported_structure(key.structure(_draft_model(5.0)), export),
        "loaded": ["weight", "bias"],
    }
    w.config.speculative_config = _spec()
    w.draft = SimpleNamespace(
        model=_draft_model(0.0),
        loads=lambda: _draft_model(7.0),
        bytes=0,
        loaded={"weight", "bias"},
        changes=[],
        unshippable=[],
        built=[],
    )

    def build(config, device, target, rank):
        w.draft.built.append(target)
        w.allocated += w.draft.bytes
        return w.draft

    def load(config, drafter):
        return SimpleNamespace(
            model=drafter.loads(),
            loaded=drafter.loaded,
            export={"unshippable": drafter.unshippable},
            process={"changes": drafter.changes},
        )

    monkeypatch.setattr(w.daemon, "_build_draft", build)
    monkeypatch.setattr(w.daemon, "_load_draft", load)
    return set(storages)


def test_a_write_process_writes_the_drafter_the_daemon_holds(
    write_process, monkeypatch
):
    w = write_process
    draft = _held_drafter(w, monkeypatch)
    # The whole checkpoint: its drafter with it, once the model is written.
    assert w.run() == [(None, None), (None, ({"checkpoint": w.config.model}, None))]
    assert all(t.eq(7).all() for t in w.held.values())
    # Built once, for the model this process builds.
    assert w.draft.built == w.models
    # A restore that found only the drafter's storages changed writes those.
    for tensor in w.held.values():
        tensor.fill_(5.0)
    ready, wrote = w.run(only=set(draft), chosen=["<drafter>"])
    assert ready == (None, ["<drafter>"])
    assert wrote == (None, ({"checkpoint": w.config.model}, draft))
    assert {k for k, t in w.held.items() if t.eq(7).all()} == draft
    # One rank's drafter differs: every rank writes its own, with its groups.
    for k in draft:
        w.held[k].fill_(5.0)
    _, wrote = w.run(only={4}, chosen=["layers.1", "<drafter>"])
    assert wrote == (None, ({"checkpoint": w.config.model}, {4, 5} | draft))
    # Asked for a group of the model alone, the drafter stays as it is held.
    for k in draft:
        w.held[k].fill_(5.0)
    wrote = (None, ({"checkpoint": w.config.model}, {4, 5}))
    assert w.run(only={4}, chosen=["layers.1"]) == [(None, ["layers.1"]), wrote]
    assert all(w.held[k].eq(5).all() for k in draft)


def test_a_write_process_says_what_its_drafter_took(write_process, monkeypatch, caplog):
    w = write_process
    _held_drafter(w, monkeypatch)
    w.draft.bytes = 1 << 30
    # What it says it wrote and its peak count the drafter, and what it asked
    # free counts the drafter it had built by then.
    real, peaks = w.daemon.refill, iter([1 << 30, 2 << 30])
    monkeypatch.setattr(
        w.daemon,
        "refill",
        lambda model, plan, make: real(model, plan, make)
        + (3 << 30) * isinstance(model, nn.Linear),
    )
    monkeypatch.setattr(
        torch.cuda, "max_memory_allocated", lambda *a: next(peaks, 2 << 30)
    )
    with caplog.at_level("INFO", logger="atom"):
        assert w.run()[1][0] is None
    assert "TP0: wrote 3.00 GiB into the weights the daemon holds" in caplog.text
    assert "with at most 2.00 GiB of its own (4.00 GiB free asked)" in caplog.text


def test_a_write_process_writes_no_drafter_the_daemon_does_not_hold(write_process):
    w = write_process
    # The servers loaded theirs from disk; one that a load would leave says
    # so itself (`client.disk_drafter_refusal`). The model is written whole.
    w.config.speculative_config = _spec()
    assert w.run() == [(None, None), (None, ({"checkpoint": w.config.model}, None))]
    assert all(t.eq(7).all() for t in w.held.values())


def test_a_write_process_writes_no_drafter_that_is_a_checkpoint_of_its_own(
    write_process, monkeypatch
):
    w = write_process
    # Whether the daemon holds it or not, a group of the model alone is
    # written, and the drafter is neither built nor touched.
    wrote = (None, ({"checkpoint": w.config.model}, {4, 5}))
    w.config.speculative_config = _spec(True)
    assert w.run(only={4}, chosen=["layers.1"]) == [(None, ["layers.1"]), wrote]
    draft = _held_drafter(w, monkeypatch)
    w.config.speculative_config = _spec(True)
    assert w.run(only={4}, chosen=["layers.1"]) == [(None, ["layers.1"]), wrote]
    assert not w.draft.built and all(w.held[k].eq(5).all() for k in draft)
    # A write that would have to write it is refused before any server stops:
    # the whole checkpoint, a restore that found its storages changed.
    for only in (None, {4} | draft):
        ((refusal, wrote),) = w.run(only=only)
        assert "a checkpoint of its own, whose weights a load" in refusal
        assert wrote is None and not w.draft.built


@pytest.mark.parametrize(
    "change, why",
    [
        (lambda d: setattr(d, "loaded", {"weight"}), "bias: not written"),
        (lambda d: d.changes.append(("global", "atom.x", "SET")), "other globals"),
        (lambda d: d.unshippable.append("a host tensor"), "a host tensor"),
    ],
)
def test_a_drafter_whose_load_leaves_other_state_fails_the_write(
    write_process, monkeypatch, change, why
):
    w = write_process
    draft = _held_drafter(w, monkeypatch)
    change(w.draft)
    ready, (failure, wrote) = w.run()
    assert ready == (None, None) and wrote is None
    assert "loading its drafter leaves other state" in failure and why in failure
    # Nothing of it was written: the model is the new checkpoint's by then.
    assert all(w.held[k].eq(5).all() for k in draft)
    assert all(t.eq(7).all() for k, t in w.held.items() if k not in draft)


def test_a_drafter_that_cannot_be_built_is_refused_before_any_server_stops(
    write_process, monkeypatch
):
    w = write_process
    draft = _held_drafter(w, monkeypatch)

    def refuses(config, device, target, rank):
        raise ValueError("a calibration of another checkpoint")

    # What constructing it refuses is said before the write process is ready:
    # no server stops. Also for a write of some groups: another rank's may differ.
    build = w.daemon._build_draft
    monkeypatch.setattr(w.daemon, "_build_draft", refuses)
    for only in (None, {4}, set(draft)):
        ((refusal, wrote),) = w.run(only=only)
        assert "its drafter cannot be built" in refusal and wrote is None
        assert "a calibration of another checkpoint" in refusal
    # So is one that builds otherwise than the one held (the loading code
    # changed since the daemon's load): the write could not fill it.
    monkeypatch.setattr(w.daemon, "_build_draft", build)
    w.draft.model = _draft_model(0.0, bias=3)
    for only in (None, {4}, set(draft)):
        ((refusal, wrote),) = w.run(only=only)
        assert "it builds another drafter than the one held" in refusal
        assert "bias" in refusal and wrote is None
    assert not w.passes and all(t.eq(5).all() for t in w.held.values())


def test_a_drafter_that_cannot_be_loaded_fails_the_write(write_process, monkeypatch):
    w = write_process
    draft = _held_drafter(w, monkeypatch)

    def broken():
        raise RuntimeError("no mtp weights")

    w.draft.loads = broken
    ready, (failure, wrote) = w.run()
    assert ready == (None, None) and wrote is None
    assert "its drafter could not be loaded" in failure and "no mtp weights" in failure
    assert all(w.held[k].eq(5).all() for k in draft)


def test_a_drafter_write_that_fails_is_put_back_by_a_restore(
    write_process, monkeypatch, tmp_path
):
    w = write_process
    draft = _held_drafter(w, monkeypatch)
    # Its load leaves another bias than the one built and held.
    w.draft.loads = lambda: _draft_model(7.0, bias=3)
    ready, (failure, wrote) = w.run()
    assert ready == (None, None) and wrote is None and "bias" in failure
    # Neither checkpoint's now: the model and the drafter's weight are written.
    changed = {k for k, t in w.held.items() if t.eq(7).all()}
    assert changed & draft and changed - draft and draft - changed
    # The restore: what those storages lie in, from the checkpoint held.
    w.config.model = _checkpoint(tmp_path / "held", 5.0)
    w.draft.loads = lambda: _draft_model(5.0)
    groups = ["", "layers.0", "layers.1", "layers.2", "<drafter>"]
    ready, (failure, wrote) = w.run(only=changed, chosen=groups)
    assert ready == (None, groups) and failure is None
    assert wrote[1] == set(w.held) and all(t.eq(5).all() for t in w.held.values())


def test_a_drafter_that_a_write_could_not_follow_is_refused_before_any_server_stops(
    write_process, monkeypatch
):
    w = write_process
    draft = _held_drafter(w, monkeypatch)
    # Its load creates tensors outside its model: a write of it leaves them.
    process = w.payload["draft"]["process"]
    process["storages"] = {200: None}
    for only in (None, {200}, {4} | draft):
        ((refusal, wrote),) = w.run(only=only)
        assert "its drafter creates tensors outside" in refusal and wrote is None
    # A group of the model alone is written all the same.
    assert w.run(only={4}, chosen=["layers.1"])[1][0] is None
    # On the host too.
    process["storages"], process["host"] = {}, {"h": None}
    ((refusal, wrote),) = w.run()
    assert "its drafter creates tensors outside" in refusal and wrote is None
    # Too little memory for it: it loads whole beside the one held, so as much
    # as building it took must still be free, and 2 GiB.
    process["host"] = {}
    w.free, w.draft.bytes = 3 << 30, 2 << 30
    ((refusal, wrote),) = w.run()
    assert "5.00 GiB free" in refusal and "takes about 6.00 GiB" in refusal
    assert wrote is None
    # A smaller one fits, and so does this model without one.
    w.draft.bytes = 1 << 30
    assert w.run()[1][0] is None
    w.payload["draft"], w.config.speculative_config = None, None
    assert w.run()[1][0] is None


def test_a_write_process_writes_only_the_groups_it_is_told(write_process):
    w = write_process
    # A restore found the storage of layers.1's weight changed.
    wrote = (None, ({"checkpoint": w.config.model}, {4, 5}))
    assert w.run(only={4}, chosen=["layers.1"]) == [(None, ["layers.1"]), wrote]
    assert {k for k, t in w.held.items() if t.eq(7).all()} == {4, 5}
    assert all(t.eq(5).all() for k, t in w.held.items() if k not in (4, 5))
    (model,) = w.models
    # The other groups are held as they are: neither loaded nor processed.
    assert model.layers[2].weight.data_ptr() == w.held[6].data_ptr()
    assert not hasattr(model.layers[2], "processed") and len(w.passes) == 1
    # The modules of no group are a group of their own, written alone too.
    ready, (_, (_, rest)) = w.run(only={1, 9}, chosen=[""])
    assert ready == (None, [""]) and rest == {1, 8, 9}
    assert {k for k, t in w.held.items() if t.eq(7).all()} == {1, 4, 5, 8, 9}


def test_a_write_that_leaves_a_parameter_of_its_groups_unwritten_fails(
    write_process, caplog, monkeypatch
):
    from safetensors.torch import load_file, save_file

    w = write_process
    # The loader reports from rank 0.
    rank0 = SimpleNamespace(rank=0)
    monkeypatch.setattr(w.daemon.loader, "get_tp_group", lambda: rank0)
    not_loaded = lambda: [
        r.getMessage() for r in caplog.records if "NOT loaded" in r.getMessage()
    ]
    # The groups it leaves as they are held are not "not loaded".
    failure = w.run(only={4}, chosen=["layers.1"])[1][0]
    assert failure is None and not_loaded() == []
    # A tensor the checkpoint lacks for the group it writes: the old values
    # would stay beside the new ones, so the write fails, where the loader
    # only warns.
    path = os.path.join(w.config.model, "model.safetensors")
    tensors = load_file(path)
    del tensors["layers.1.bias"]
    save_file(tensors, path)
    failure, wrote = w.run(only={4}, chosen=["layers.1"])[1]
    assert "layers.1.bias: not written" in failure and wrote is None
    assert "layers.0" not in failure
    (warned,) = not_loaded()
    assert "'layers.1.bias'" in warned and "layers.0" not in warned


def _combining(config):
    model = _Stack()
    model.layers[0].get_streaming_deferred_modules = list
    return model


def _missing_shard(w):
    index = {"weight_map": {"embed": "model-00002-of-00002.safetensors"}}
    path = os.path.join(w.config.model, "model.safetensors.index.json")
    pathlib.Path(path).write_text(json.dumps(index))


def _split_object(w):
    # What the load made for one layer is held from the next one too.
    plan = w.payload["export"]["plan"]
    plan["layers.0"]["attrs"]["method"] = ("O", "types:SimpleNamespace", 0, [])
    plan["layers.1"]["attrs"]["method"] = ("M", 0)


@pytest.mark.parametrize(
    "change, why",
    [
        (lambda w: setattr(w.config, "load_dummy", "empty"), "dummies"),
        (lambda w: setattr(w, "model_class", lambda c: _Layered()), "another model"),
        (lambda w: setattr(w, "model_class", _combining), "combine each other's"),
        (
            lambda w: w.payload["process"].update(storages={1: None}),
            "outside the model",
        ),
        (
            # One the daemon does not hold either: the whole checkpoint.
            lambda w: setattr(w.config, "speculative_config", _spec(True)),
            "its drafter is a checkpoint of its own",
        ),
        (lambda w: setattr(w, "free", 0), "GiB free on its GPU"),
        (_missing_shard, "is incomplete"),
        (lambda w: os.remove(w.config.model + "/model.safetensors"), "no weights"),
        (_split_object, "held from several groups of modules: ['layers.1']"),
    ],
)
def test_a_write_process_refuses_before_any_server_stops(write_process, change, why):
    w = write_process
    change(w)
    ((refusal, wrote),) = w.run()  # never ready: no server stops for it
    assert refusal.startswith("TP0: ") and why in refusal and wrote is None
    assert all(t.eq(5).all() for t in w.held.values())


def test_a_write_that_leaves_other_state_than_the_held_fails(write_process):
    w = write_process
    # The daemon's load set a global that this one leaves alone.
    w.payload["process"]["changes"] = [("global", "atom.test", "SET_BY_LOAD")]
    ready, (failure, wrote) = w.run()
    assert ready == (None, None) and wrote is None
    assert "other globals" in failure


def test_what_a_write_holds_the_models_load_to(write_process, monkeypatch):
    w = write_process
    # A write of some groups is not held to the globals the whole load
    # changed: some groups' loads leave only some of them.
    w.payload["process"]["changes"] = [("global", "atom.test", "SET_BY_LOAD")]
    wrote = (None, ({"checkpoint": w.config.model}, {4, 5}))
    assert w.run(only={4}, chosen=["layers.1"]) == [(None, ["layers.1"]), wrote]
    # What the load leaves that the daemon cannot hold fails it, and so does
    # a parameter still on meta.
    w.payload["process"]["changes"] = []
    left = {"unshippable": ["a host tensor"], "changes": []}
    monkeypatch.setattr(w.daemon, "process_export", lambda states: left)
    ready, (failure, wrote) = w.run()
    assert ready == (None, None) and wrote is None and "a host tensor" in failure
    left["unshippable"] = []
    monkeypatch.setattr(w.daemon, "_leftover_meta", lambda model: ["layers.0.w"])
    ready, (failure, wrote) = w.run()
    assert ready == (None, None) and wrote is None and "layers.0.w" in failure


def test_a_server_that_takes_no_other_weights_is_refused_before_any_is_written(
    daemons, monkeypatch, tmp_path, caplog
):
    # A server whose runners keep something of the weights elsewhere says so
    # once, when its launch starts to serve (`ModelRunner.other_weights_refusal`).
    views = {k: torch.zeros(4, dtype=torch.uint8) for k in (1, 2)}
    held = {"gpu_a": {"checkpoint": "c"}}
    d = daemons("ot", {"gpu_a": ({"key": "a"}, views)}, keys=held)
    gpu = os.path.basename(d.path)
    rank = session._Rank(d.path, "gpu0|0000:00:00", {"checkpoint": "c"})
    keys = [dict(rank.key)]
    d.server.model = "/c"  # as run_daemon names what it loads
    other = str(tmp_path / "d")
    os.mkdir(other)
    found = {"socket": d.socket, "paths": [d.path]}
    _opened(monkeypatch, found)
    tier = "mono kernels may serve, and keep copies of the weights"
    told, loaders, undo_fails = [], [], []

    def stop(rewrite, why, undo=False):
        told.append("ask" if rewrite else "undo" if undo else ("stop", why))
        if rewrite:
            raise RuntimeError(tier)
        if undo and undo_fails:
            raise RuntimeError("no EP group")
        return ["EPLB: back"] if undo else None

    daemon = _daemon_module()
    key_of = lambda model: {"checkpoint": os.path.basename(model)}
    launch = lambda args, model: (None, [(0, None)], [key_of(model)])
    _laid_out(monkeypatch, daemon, launch)
    d.server.load = lambda model, only=None, said=None: daemon._load(
        _HELD, model, d.server, [gpu], keys, loaders, only, said, fill=None
    )
    d.server.restore = lambda said: daemon._restore(d.server, [gpu], said)
    assert session._attach(d.socket, [rank], "1_1.0", False) == []
    with caplog.at_level("INFO", logger="atom"):
        session.serve_notices(
            _engines(stop, lambda changed: told.append(("use", changed)))
        )
    # Said at its start too, not only to whoever asks for a load later.
    assert f"will refuse a load of other weights: {tier}" in caplog.text
    wait_until(lambda: not d.server.cannot_stop(), "every launch able to stop")
    del told[:]
    # The checkpoint held, with every server serving it: nothing to tell.
    assert session.change_weights("load", "/c", {}) == [] and not told
    # Another checkpoint while it serves: refused, and it serves on.
    why = session.change_weights("load", other, {})
    assert "cannot take others" in why[0] and tier in why[1]
    assert not told and not d.server.stopped
    # After a stop too: it stays stopped, on the weights it had.
    assert session.change_weights("stop", None, {}) == []
    assert tier in session.change_weights("load", other, {})[1]
    assert told == [("stop", session._ENDED_BY_STOP)] and d.server.stopped
    # The checkpoint held needs no write: it serves again.
    assert session.change_weights("load", "/c", {}) == []
    assert told[-1] == ("use", False) and not d.server.stopped
    # A restore that writes nothing passes; one that would write is
    # refused, and the server held for the undo goes on.
    said: dict = {}
    assert session.change_weights("restore", None, said) == []
    views[2][0] = 1
    del told[:]
    why = session.change_weights("restore", None, said)
    assert tier in why[1] and told == ["undo", ("use", False)]
    assert (said["storages_differed"], said["bytes_rewritten"]) == (1, 0)
    # An undo that fails leaves the weights unknown: its servers stay
    # stopped, and a load of the checkpoint held is no way round it: that
    # one would have to write them, which this server cannot take.
    undo_fails.append(1)
    why = session.change_weights("restore", None, said)
    assert said["failed"] and d.server.stopped
    wait_until(lambda: d.holders["gpu_a"].poisoned, "gpu_a's holder poisoned")
    why = session.change_weights("load", "/c", {})
    assert "cannot take others" in why[0] and tier in why[1]
    assert d.server.stopped and told[-1] == ("stop", session._ENDED_BY_STOP)
    # No write process was started, and what is held is as it was.
    assert not loaders and views[2][0] == 1 and keys == [{"checkpoint": "c"}]


def _write_threads(monkeypatch, daemon, write, dies=()):
    """`daemon._load`'s write processes as threads that run `_load_rank`, each
    on an end of its pipe that is its own, as a spawned process has it. The
    load itself (`get_model`) is ``write(key, payload, only, ready)``, for the
    checkpoint that rank's launch key is ``key`` for (the test's launch gives
    a rank its key as its Config): ``ready(needs)`` says it is ready and
    returns the groups to write once the servers are stopped; it returns the
    storages it wrote (None: all). ``dies``: the processes, by name, that
    exit before they read anything. Returns (the names of the processes
    started, ``GPU_PINNED_MIN_XFER_SIZE`` as each saw it at ``start()``), in
    start order."""
    started, pinned_min_xfer = [], []

    class Key(dict):
        """A rank's key as its Config, with the rendezvous its entry reads."""

        master_addr, port = "127.0.0.1", 8006

    class Process:
        pid = exitcode = None  # no process: none to shut down

        def __init__(self, target, args, name):
            rank, key, conn = args
            mine = multiprocessing.connection.Connection(os.dup(conn.fileno()))
            self.name, self.target, self.args = name, target, (rank, Key(key), mine)

        def start(self):
            started.append(self.name)
            pinned_min_xfer.append(os.environ.get("GPU_PINNED_MIN_XFER_SIZE"))
            if self.name in dies:
                self.args[-1].close()
                self.exitcode = 1
            else:
                threading.Thread(target=self.run, daemon=True).start()

        def run(self):
            with contextlib.suppress(Exception):  # said on its pipe
                self.target(*self.args)

        def join(self, timeout=None):
            pass

    def get_model(config, device, load):
        def ready(needs):
            load.conn.send((None, needs))
            return load.conn.recv()

        load.key = dict(config)
        load.wrote = write(load.key, load.held, load.only, ready)

    for name, fake in (
        ("enable_orphan_reaping", lambda: None),
        ("set_process_title", lambda title: None),
        ("worker_process_name", lambda config, rank: f"TP{rank}"),
        ("setup_weight_cache_rank_process", lambda **at: None),
        ("tune_gc", lambda: None),
        ("local_device_index", lambda config, rank: rank),
        ("numa_bind_to_node", lambda gpu, what: None),
        ("_init_env", lambda config, rank: torch.device("cpu")),
        ("get_model", get_model),
    ):
        monkeypatch.setattr(daemon, name, fake)
    monkeypatch.setattr(daemon.signal, "pause", lambda: None)  # it has no process
    # `_load_rank` switches it off for its process.
    monkeypatch.setattr(daemon.loader, "MOE_PREPARE_FINALIZE", True)
    ctx = SimpleNamespace(Pipe=multiprocessing.Pipe, Process=Process)
    monkeypatch.setattr(daemon.multiprocessing, "get_context", lambda kind: ctx)
    return started, pinned_min_xfer


def test_a_load_writes_with_the_servers_stopped_and_they_go_on_with_it(
    daemons, monkeypatch, tmp_path
):
    monkeypatch.delenv("GPU_PINNED_MIN_XFER_SIZE", raising=False)
    views = {k: torch.zeros(4, dtype=torch.uint8) for k in (1, 2)}
    held = {"gpu_a": {"checkpoint": "c"}}
    d = daemons("lw", {"gpu_a": ({"key": {"checkpoint": "c"}}, views)}, keys=held)
    gpu, holder = os.path.basename(d.path), d.holders["gpu_a"]
    rank = session._Rank(d.path, "gpu0|0000:00:00", {"checkpoint": "c"})
    keys = [dict(rank.key)]
    d.server.model = "/c"  # as run_daemon names what it loads
    at_d, at_e = (str(tmp_path / name) for name in "de")
    os.mkdir(at_d), os.mkdir(at_e)
    found = {"socket": d.socket, "paths": [d.path]}
    _opened(monkeypatch, found)
    value = {"c": 0, "d": 7, "e": 9}  # a checkpoint's, in every storage
    told, loaders, fails, died = [], [], [], []

    def stop(rewrite, why, undo=False):
        told.append("undo" if undo else ("stop", why))
        if "stop" in fails and why:
            raise RuntimeError("a KV transfer is in flight")
        return ["EPLB: back"] if undo else None

    def use(changed):
        told.append(("use", changed))
        if "use" in fails and changed:
            raise RuntimeError("kept the old ones")

    def write(key, payload, only, ready):
        if "ready" in fails:
            raise RuntimeError("no room on its GPU")
        told.append(("ready", payload["key"]))
        chosen = ready(None if only is None else ["layers.1"])
        wait_until(
            lambda: holder.poisoned, "the holder poisoned"
        )  # nobody gets them from here on
        told.append(("go", chosen, d.server.stopped))
        for k in sorted(views if only is None else only, reverse=True):
            if "write" in fails and k == 1:
                raise RuntimeError("a shard cannot be read")
            views[k].fill_(value[key["checkpoint"]])
        return only

    daemon = _daemon_module()
    _, pinned_min_xfer = _write_threads(monkeypatch, daemon, write, died)
    key_of = lambda model: {"checkpoint": os.path.basename(model)}
    launch = lambda args, model: (None, [(0, key_of(model))], [key_of(model)])
    _laid_out(monkeypatch, daemon, launch)
    # A launch with a drafter inside the model's checkpoint: laid out and
    # written as any other.
    drafted = SimpleNamespace(config=SimpleNamespace(speculative_config=_spec()))
    d.server.load = lambda model, only=None, said=None: daemon._load(
        drafted, model, d.server, [gpu], keys, loaders, only, said, fill=None
    )
    d.server.restore = lambda said: daemon._restore(d.server, [gpu], said)
    ended, said = ("stop", session._ENDED_BY_LOAD), {}
    assert session._attach(d.socket, [rank], "1_1.0", False) == []
    session.serve_notices(_engines(stop, use))
    wait_until(lambda: not d.server.cannot_stop(), "every launch able to stop")
    del told[:]
    # A write process that exits before it reads what it is sent: said,
    # with nothing left waiting for it, and the servers serve on.
    died.append("WeightLoad0")
    why = session.change_weights("load", at_d, said)
    assert why == ["WeightLoad0 exited with 1"] and not told
    assert not said["failed"] and not d.server._changing.locked()
    # It started with staged pageable copies; the daemon's own environment
    # is as it was.
    assert pinned_min_xfer == [str(4 * 1024 * 1024)]
    assert "GPU_PINNED_MIN_XFER_SIZE" not in os.environ
    del died[:]
    # A write process that cannot get ready: refused, and it serves on.
    fails.append("ready")
    why = session.change_weights("load", at_d, said)
    assert why == ["TP0: RuntimeError('no room on its GPU')"]
    assert not told and not said["failed"] and not said["stopped"]
    # A server that cannot stop for it: refused, nothing is written, and
    # the servers go on with what they have.
    fails[:] = ["stop"]
    why = session.change_weights("load", at_d, said)
    assert "cannot stop using them" in why[0]
    assert "a KV transfer is in flight" in why[1]
    held = ("ready", {"checkpoint": "c"})
    assert told == [held, ended, ("use", False)]
    assert not said["failed"] and not d.server.stopped
    assert all(v.eq(0).all() for v in views.values())
    # Ready first; then the servers stop, and only then is it written.
    del fails[:], told[:]
    assert session.change_weights("load", at_d, said) == []
    assert told == [held, ended, ("go", None, True), ("use", True)]
    assert keys == [key_of(at_d)] and d.server.model == at_d and not loaders
    assert said["bytes_rewritten"] == 8
    assert not said["failed"] and not said["stopped"]
    assert not session._stopped  # its engines follow the daemon again
    assert all(v.eq(7).all() for v in views.values())
    # A launch to come gets them under the other checkpoint's key.
    assert d.server.keys[gpu] == keys[0] and not holder.poisoned
    assert pickle.loads(holder._payload_bytes)["key"] == keys[0]
    # A write that fails after the go: no server goes on, until a load.
    fails.append("write")
    del told[:]
    why = session.change_weights("load", at_e, said)
    assert why[0].startswith("the weights are neither checkpoint's now")
    assert why[1] == "TP0: RuntimeError('a shard cannot be read')"
    assert told == [("ready", keys[0]), ended, ("go", None, True)]
    assert said["failed"] and said["stopped"] and d.server.stopped
    assert [int(v[0]) for v in views.values()] == [7, 9]
    assert keys == [key_of(at_d)] and d.server.model == at_d
    refused, reply = d.get()
    refused.close()
    assert "stopped, until a load" in reply["error"]
    # Tried again on the stopped servers, a write that fails is no
    # refusal either: it wrote.
    del told[:]
    said.clear()
    why = session.change_weights("load", at_e, said)
    assert why[0].startswith("the weights are neither checkpoint's now")
    assert told == [("ready", keys[0]), ("go", None, True)]
    assert said["failed"] and said["stopped"]
    # The checkpoint it held is written again, with no second stop.
    del fails[:], told[:]
    assert session.change_weights("load", at_d, said) == []
    assert told == [("ready", keys[0]), ("go", None, True), ("use", True)]
    assert not said["failed"] and not said["stopped"]
    assert all(v.eq(7).all() for v in views.values())
    # Loaded, but a server cannot go on with it: said, and that server
    # stays stopped until a load of that checkpoint has it try again.
    fails[:] = ["use"]
    del told[:]
    why = session.change_weights("load", at_e, said)
    assert why[0] == "the weights are loaded, but a server cannot go on:"
    assert "kept the old ones" in why[1]
    assert said["failed"] and said["unfollowed"] and not said["stopped"]
    assert keys == [key_of(at_e)] and all(v.eq(9).all() for v in views.values())
    del fails[:], told[:]
    assert session.change_weights("load", at_e, said) == []
    assert told == [("use", True)] and not said["unfollowed"]
    assert session.change_weights("load", at_d, said) == []
    del told[:]
    # A restore writes only the storages that are not as the load left
    # them, with the servers stopped as for a load: told that it restores.
    views[2][0] = 1
    del told[:]
    assert session.change_weights("restore", None, said) == []
    go = ("go", ["layers.1"], True)
    restoring = ("stop", session._ENDED_BY_RESTORE)
    assert told == ["undo", ("ready", keys[0]), restoring, go, ("use", True)]
    assert said["undone"] == ["EPLB: back"]  # what its servers undid
    assert (said["storages_differed"], said["bytes_rewritten"]) == (1, 4)
    assert all(v.eq(7).all() for v in views.values())
    # A write process whose pipe is reset under a restore: the servers
    # held for the undo go on, with what they have.
    views[2][0] = 1
    died.append("WeightLoad0")
    del told[:]
    why = session.change_weights("restore", None, said)
    assert why == ["WeightLoad0 exited with 1"]
    assert told == ["undo", ("use", False)] and not said["failed"]
    assert not d.server.stopped and not d.server._changing.locked()


def test_a_load_ends_and_reaps_its_write_processes_once_the_daemon_stops(
    daemons, monkeypatch
):
    key, made, wrote = {"checkpoint": "c"}, [], []
    held = {"gpu_a": dict(key)}
    d = daemons("ls", {"gpu_a": ({"key": dict(key)}, {})}, keys=held)
    d.server.model = "/c"  # as run_daemon names what it loads
    daemon = _daemon_module()
    write = lambda key, payload, only, ready: wrote.append(ready(None))
    _write_threads(monkeypatch, daemon, write)
    _laid_out(monkeypatch, daemon, lambda held, model: (None, [(0, key)], [dict(key)]))
    ctx = daemon.multiprocessing.get_context("spawn")

    class Started(ctx.Process):
        """A write process with a process to shut down, and what is done to it."""

        pid = 7

        def __init__(self, target, args, name):
            super().__init__(target, args, name)
            self.done = []
            made.append(self)

        def start(self):
            super().start()
            self.done.append("start")

        def is_alive(self):
            return "terminate" not in self.done

        def terminate(self):
            self.done.append("terminate")

        def join(self, timeout=None):
            self.done.append("join")

        def close(self):
            self.done.append("close")

    ctx.Process = Started
    loaders = []
    # The daemon was told to stop as the load's write processes start
    # (`run_daemon` only ends the ones it finds listed): the load goes no
    # further, and ends, waits for and closes each one it started.
    d.server.stopping = True
    gpus = [os.path.basename(d.path)]
    why = daemon._load(_HELD, None, d.server, gpus, [dict(key)], loaders, fill=None)
    assert why == ["the daemon is shutting down"]
    assert [p.name for p in made] == ["WeightLoad0"]
    assert made[0].done == ["start", "terminate", "join", "close"]
    assert not loaders and not wrote and not d.server.stopped


def _parallel_start(daemons, monkeypatch, name, views, write):
    """A parallel first start's daemon as `run_daemon` leaves it: one GPU's
    placeholders (``views``) handed out, its write process a thread doing
    ``write``. Returns (the daemon, its `_fill`, its GPUs, the processes started)."""
    key = {"checkpoint": "c"}
    payload = {"key": dict(key)}
    d = daemons(name, {"gpu_a": (payload, views)}, keys={"gpu_a": dict(key)})
    d.server.model, d.server.filling = "/c", True
    d.server._changing.acquire()  # as `run_daemon` does, for `_fill`
    d.holders["gpu_a"].filling = True
    found = {"socket": d.socket, "paths": [d.path], "log": "/d.log"}
    _opened(monkeypatch, {**found, "placeholders": True})
    daemon = _daemon_module()
    started, _ = _write_threads(monkeypatch, daemon, write)
    _laid_out(monkeypatch, daemon, lambda held, model: (None, [(0, key)], [dict(key)]))
    gpus = [None]
    args = (_HELD, d.server, gpus, [dict(key)], [])
    return d, lambda held_all: daemon._fill(*args, held_all), gpus, started


def test_a_parallel_first_start_serves_once_its_placeholders_are_written(
    daemons, monkeypatch
):
    views = {k: torch.zeros(4, dtype=torch.uint8) for k in (1, 2)}
    told, half, rest = [], threading.Event(), threading.Event()

    def write(key, payload, only, ready):
        told.append(("go", ready(None), d.server.stopped))
        views[1].fill_(7)
        half.set()
        assert rest.wait(WAIT_S)
        views[2].fill_(7)

    d, fill, gpus, started = _parallel_start(daemons, monkeypatch, "pf", views, write)
    holder, held_all = d.holders["gpu_a"], threading.Event()
    gpu = os.path.basename(d.path)
    rank = session._Rank(d.path, "gpu0|0000:00:00", {"checkpoint": "c"})
    monkeypatch.setattr(session, "_mine", [rank])
    # A rank of the launch that started it has them before anything is
    # written: unchecked, and no reason not to write them (its servers start).
    conn, payload = d.ask(cmd="get", gpu=gpu, launch="1_1.0")
    assert payload["key"] == {"checkpoint": "c"} and not holder.poisoned
    filling = threading.Thread(target=fill, args=(held_all,), daemon=True)
    filling.start()
    # Its write processes start while the ranks still load their placeholders,
    # and write nothing before every rank holds its own.
    wait_until(lambda: started, "a write process started")
    assert started == ["WeightLoad0"] and not told
    gpus[0] = gpu
    held_all.set()
    assert half.wait(WAIT_S)
    # Half written, and no server was asked or stopped for it.
    assert told == [("go", None, False)]
    # No other launch gets any of it: it has no session before its main
    # process attaches, which is told to ask again, as while a load writes.
    # So is the main process of the launch that started the daemon.
    attach = {"cmd": "attach", "keys": {gpu: rank.key}}
    for launch in ("0_0.0", "1_1.0"):
        other, reply = d.ask(launch=launch, **attach)
        other.close()
        assert "being stopped, loaded or restored" in reply["error"]
        assert reply["changing"]
    # Its ranks get them still, half written and unchecked.
    late, payload = d.ask(cmd="get", gpu=gpu, launch="1_1.0")
    late.close()
    assert payload["key"] == {"checkpoint": "c"} and not holder.poisoned
    # A ping says that they are still written (`status` shows it).
    pinged, reply = d.ask(cmd="ping")
    pinged.close()
    assert reply["filling"]
    # Nothing else changes the weights meanwhile.
    for cmd in ("stop", "load", "restore"):
        asking, reply = d.ask(cmd=cmd, model="/c")
        asking.close()
        busy = ["another stop, load or restore is under way"]
        assert reply == {"why": busy, "busy": True}
    # Its engines are up: it serves nothing before the checkpoint is written,
    # its own attach asked again like any other.
    asks, answered = [], session._answered
    asked = lambda ask: answered(lambda: asks.append(1) or ask())
    monkeypatch.setattr(session, "_answered", asked)
    use = lambda changed: told.append(("use", changed))
    tell = _engines(lambda *a: told.append("stop"), use)
    serves = threading.Thread(target=session.serve_notices, args=(tell,), daemon=True)
    serves.start()
    wait_until(lambda: len(asks) > 2, "the attach asked again")
    assert len(told) == 1 and serves.is_alive()
    rest.set()
    filling.join(WAIT_S), serves.join(WAIT_S)
    assert not filling.is_alive() and not serves.is_alive()
    # Followed as a load is, where any launch has its engines go on: what its
    # start made of the placeholders goes. Then it hears its daemon as any does.
    assert told[1:] == ["stop", ("use", True)]
    assert session._control is not None
    assert all(v.eq(7).all() for v in views.values())
    assert not (d.server.filling or d.server.stopped)
    assert not d.server._changing.locked()
    # The daemon holds them as one that loaded the checkpoint itself:
    # checked once the server that has them goes.
    conn.close()
    wait_until(lambda: holder.checked == holder.connects, "the holder checked")
    assert not holder.filling and not holder.poisoned
    # A launch that comes once they are written starts as on any daemon.
    session.close_session()
    _opened(monkeypatch, {"socket": d.socket, "paths": [d.path]}, "2_2.0")
    me = client_module._Runner("TP0", d.path, torch.device("cpu"), None)
    its_rank, _ = client_module._fetch(me, "2_2.0")
    del told[:]
    assert session.serve_notices(tell)
    assert told == ["stop", ("use", False)]
    its_rank.close()
    # Placeholders are a first load's: while a `load` writes, the ranks of
    # the launch that started the daemon wait for it as any other's do.
    with d.server._changing:
        waits, reply = d.ask(cmd="get", gpu=gpu, launch="1_1.0")
        waits.close()
    assert reply["changing"]


@pytest.mark.parametrize("fails", ["ready", "write", "rank", "gone"])
def test_a_parallel_first_start_that_is_not_written_serves_nothing(
    daemons, monkeypatch, caplog, fails
):
    views = {1: torch.zeros(4, dtype=torch.uint8)}

    def write(key, payload, only, ready):
        if fails == "ready":
            raise RuntimeError("its weights are dummies (--load_dummy)")
        ready(None)
        views[1][0] = 7
        raise RuntimeError("a shard cannot be read")

    def no_answer(gpu, request, wait_s=-1):
        raise OSError("its rank has gone")

    d, fill, gpus, _ = _parallel_start(daemons, monkeypatch, "pn", views, write)
    holder, held_all = d.holders["gpu_a"], threading.Event()
    gpus[0] = os.path.basename(d.path)
    held_all.set()
    if fails == "gone":
        d.close()  # with the weights as they were then
        why = "holds its GPUs no more"
    else:
        if fails == "rank":
            monkeypatch.setattr(d.server, "_ask", no_answer)
        with caplog.at_level("ERROR", logger="atom"):
            fill(held_all)
        said = {"ready": "its weights are dummies", "write": "a shard cannot be read"}
        # Said in the daemon's log. Placeholders still: stopped for good, and
        # given to no launch, nor to the main process of the one that has them.
        assert said.get(fails, "its rank has gone") in caplog.text
        # One that raised is there with its traceback.
        assert any(r.exc_info for r in caplog.records) == (fails == "rank")
        assert d.server.stopped and not d.server.filling
        assert not d.server._changing.locked()
        wait_until(lambda: holder.poisoned, "the holder poisoned")
        refused, reply = d.get()
        refused.close()
        why = "stopped, until a load"
        assert why in reply["error"]
    told = []
    tell = _engines(lambda *a: told.append("stop"), lambda changed: told.append("use"))
    with pytest.raises(RuntimeError, match="asked for a parallel first start") as e:
        session.serve_notices(tell)
    # Its engines are asked nothing: the launch ends without serving, and
    # says where to look and how to start.
    assert why in str(e.value) and "/d.log" in str(e.value) and not told
    assert "ATOM_PRELOAD=1, or without ATOM_PRELOAD" in str(e.value)


def test_a_fill_that_ends_lets_go_whatever_stopping_the_weights_does(
    daemons, monkeypatch
):
    views = {1: torch.zeros(4, dtype=torch.uint8)}

    def write(key, payload, only, ready):
        raise RuntimeError("no room on its GPU")

    def no_launch(event):  # the stop has stopped the weights by then
        raise OSError("a launch has gone")

    d, fill, gpus, _ = _parallel_start(daemons, monkeypatch, "pe", views, write)
    gpu = gpus[0] = os.path.basename(d.path)
    held_all = threading.Event()
    held_all.set()
    monkeypatch.setattr(d.server, "_tell_launches", no_launch)
    with pytest.raises(OSError):
        fill(held_all)
    # The daemon is no longer busy, and the launch that waits is answered:
    # its attach is refused, the placeholders being stopped for good.
    assert not d.server.filling and not d.server._changing.locked()
    attach = {"cmd": "attach", "launch": "1_1.0", "keys": {gpu: {"checkpoint": "c"}}}
    refused, reply = d.ask(**attach)
    refused.close()
    assert "stopped, until a load" in reply["error"] and not reply["changing"]


def test_a_fill_does_not_wait_for_its_ranks_once_the_daemon_stops(daemons, monkeypatch):
    views = {1: torch.zeros(4, dtype=torch.uint8)}
    wrote = []
    write = lambda key, payload, only, ready: wrote.append(ready(None))
    d, fill, _, started = _parallel_start(daemons, monkeypatch, "ps", views, write)
    # Told to stop as its write processes start: it does not wait for ranks
    # that never hold their placeholders (the event stays unset), and ends
    # as a fill that failed.
    d.server.stopping = True
    filling = threading.Thread(target=fill, args=(threading.Event(),), daemon=True)
    filling.start()
    filling.join(WAIT_S)
    assert not filling.is_alive() and started == ["WeightLoad0"] and not wrote
    assert d.server.stopped and not d.server._changing.locked()


def test_a_launch_waits_for_the_launch_before_it_to_go(daemons, monkeypatch):
    d = daemons("qr", {"gpu_a": ({"key": "a"}, {})}, moves=True)
    gpu = os.path.basename(d.path)
    rank = session._Rank(d.path, "gpu0|0000:00:00", {"rank": 0})
    monkeypatch.setattr(session, "_placement", {})
    main, reply = d.ask(cmd="attach", launch="1_1.0", keys={gpu: rank.key})
    assert reply["fits"]
    its_rank, _ = d.ask(cmd="get", gpu=gpu, launch="1_1.0")
    _moved(its_rank, 3, [1, 0])
    # Restarted at once: its main process has gone, its rank goes once the
    # new launch has been told to ask again.
    main.close()
    wait_until(lambda: not d.server.launches, "the daemon without launches")
    told = _once_told(monkeypatch, "leaving", its_rank.close)
    assert session._attach(d.socket, [rank], "2_2.0", False) == [] and told
    assert session._placement == {3: [1, 0]}  # where its ranks start from


def _once_told(monkeypatch, what: str, then) -> list:
    """Has ``then()`` run once a daemon here answers a request with ``what``
    (to ask again: `transport._answered`). Returns those answers."""
    send, told = transport._send, []

    def answered(conn, message):
        if isinstance(message, dict) and message.get(what):
            told.append(message)
            if len(told) == 1:
                then()  # before it reads the answer: the next one differs
        send(conn, message)

    monkeypatch.setattr(transport, "_send", answered)
    return told


def test_a_launch_and_its_ranks_wait_for_a_load_of_their_daemon(
    daemons, client, monkeypatch
):
    d = daemons("wl", {"gpu_a": ({"key": {"rank": 0}}, {})})
    rank = session._Rank(d.path, "gpu0|0000:00:00", {"rank": 0})
    load = d.server._changing
    told = _once_told(monkeypatch, "changing", load.release)
    assert load.acquire(blocking=False)  # a load under way
    assert session._attach(d.socket, [rank], "1_1.0", False) == [] and len(told) == 1
    # A rank that asks for its weights then is no more refused than its main.
    me = client._Runner("TP0", d.path, torch.device("cpu"), None)
    found = {"launch": "1_1.0", "socket": d.socket, "pid": _NO_PID, "log": None}
    del told[:]
    assert load.acquire(blocking=False)
    sock, payload, reasons = client._probe(me, found, {"rank": 0})
    assert reasons == [] and payload == {"key": {"rank": 0}} and len(told) == 1
    sock.close()
