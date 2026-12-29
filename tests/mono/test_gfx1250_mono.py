# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The gfx1250 DeepSeek-V4.1 single-launch step shipped as prebuilt code objects, on the CPU.

- the prebuilt loader (``atom/mono/runtime/prebuilt_co.py``): manifest and object checks, build-key lookup, refusals;
- ``gfx1250/abi.py``: the layout constants read through the loader, and its refusals;
- the rank-runtime object set: one object serves every rank, per-width / per-KV-format lookup;
- ``gfx1250/config.py``: the KV / index format-pair and TP refusals;
- ``hip_fabric``: fabric-handle support;

The HIP runtime, aiter and the GPU are stubbed or not needed: modules are loaded by path where their package chain needs the full runtime.
The host side on the real stack is tests/compile_only/models/deepseek_v41/test_gfx1250_mono_host.py, the GPU part tests/gpu/models/deepseek_v41/test_gfx1250_mono_gpu.py.
- ``peer_memory``: ``PeerView``'s fabric exchange and close, over a stub ``FabricRuntime`` and a fake gather, and the transport the runner asks for;
- ``dispatch.install_single_step`` (the installed path) and the worker's NUMA-balancing opt-out (syscalls stubbed);
- ``weights.draft``: the two LM head layouts, against an independent unpacking.
"""

import contextlib
import ctypes
import hashlib
import importlib
import importlib.util
import io
import itertools
import json
import os
import struct
import sys
import threading
import time
import types
from concurrent.futures import Future
from unittest import mock

import pytest
import torch

from atom.mono.runtime import hip_fabric as hf
from atom.mono.runtime import prebuilt_co
from atom.mono.runtime.build_gate import elf_refusal
from atom.mono.runtime.consensus import MonoUnsupported


def _stub_config(monkeypatch, tp):
    """``atom.config`` as abi.py reads it: the serving config's TP, or its "config not set" assertion when ``tp`` is None."""

    def current():
        assert tp is not None, "Current atom config is not set"
        return types.SimpleNamespace(tensor_parallel_size=tp)

    monkeypatch.setitem(
        sys.modules,
        "atom.config",
        types.SimpleNamespace(get_current_atom_config=current),
    )


class FakeHip:
    """The HIP calls of a ``Launcher``: records each loaded image and each launch, ``fail`` names a call that errors."""

    def __init__(self):
        self.images, self.launches, self.fail, self.sizes = [], [], None, []

    def _status(self, name):
        return 1 if self.fail == name else 0

    def hipModuleLoadData(self, module, image):
        module._obj.value = 0x1000
        self.images.append(image)
        return self._status("load")

    def hipModuleGetFunction(self, function, module, symbol):
        function._obj.value = 0x2000
        self.symbol = symbol
        return self._status("function")

    def _values(self, params):
        return [ctypes.string_at(p, n) for p, n in zip(params, self.sizes)]

    def hipModuleLaunchKernel(self, function, *args):
        *shape, stream, params, _ = args
        self.launches.append((None, shape, stream, self._values(params)))
        return self._status("launch")

    def hipDrvLaunchKernelEx(self, config, function, params, extra):
        attr = config.attrs[0]
        assert config.num_attrs == 1 and attr.id == 4
        shape = [*config.grid, *config.block, config.smem_dynamic]
        cluster = list(attr.value)[:3]
        self.launches.append((cluster, shape, config.stream, self._values(params)))
        return self._status("launch")

    def hipGetErrorName(self, status):
        return b"hipErrorFake"


@pytest.fixture(autouse=True)
def fake_hip(monkeypatch):
    prebuilt_co._CACHE.clear()
    hip = FakeHip()
    monkeypatch.setattr(prebuilt_co, "_hip", lambda: hip)
    return hip


# ====================================================================================================
# prebuilt loader (atom/mono/runtime/prebuilt_co.py, schema 5)
# ====================================================================================================


LDR_OBJ = b"object bytes"
REAL_HIP = prebuilt_co._hip  # (``fake_hip`` stands in for it in every test)


LDR_KEY = {"tp": 4, "TR": 6, "rank": 0, "part": "target"}


LAUNCH = {
    "symbol": "body_0",
    "grid": [256, 1, 1],
    "block": [512, 1, 1],
    "cluster": [16, 1, 1],
    "smem_dynamic": 4096,
    "params": ["int64", "float", "int64", "int32"],
}


def _entry(name="a", build_key=None, obj=LDR_OBJ, **over):
    """An object's entry as the exporter writes it, less what ``_ldr_write`` fills in (file, sizes, schema, toolchain, abi);
    ``over`` replaces a field, ``None`` removes it."""
    bk = dict(LDR_KEY if build_key is None else build_key)
    ent = {"name": name, "build_key": bk, "_obj": obj}
    ent.update(over)
    return ent


def _ldr_put(dest, ent, index_tp=4):
    """Write ``ent``'s ``.co`` and ``.json`` into ``dest``."""
    ent = dict(ent)
    obj = ent.pop("_obj")
    bk = ent.get("build_key")
    stem = (
        f"{ent['name']}_{prebuilt_co.spec_digest(bk) if isinstance(bk, dict) else 'x'}"
    )
    fill = {
        "schema": 5,
        "kind": "atom-gfx1250-co-object",
        "spec_digest": stem[-10:],
        "file": stem + ".co",
        "co_bytes": len(obj),
        "co_sha256": hashlib.sha256(obj).hexdigest(),
        "launch": LAUNCH,
        "toolchain": {"flydsl_version": "9.9"},
        "target": {"arch": "gfx1250"},
        "abi": {"tp": bk.get("tp", index_tp) if isinstance(bk, dict) else index_tp},
    }
    for k, v in fill.items():
        ent.setdefault(k, v)
    ent = {k: v for k, v in ent.items() if v is not None}
    (dest / (stem + ".co")).write_bytes(obj)
    (dest / (stem + ".json")).write_text(json.dumps(ent))
    return stem


def _ldr_write(tmp_path, objects=None, **over):
    """A schema 5 prebuilt directory in tmp_path with ``objects`` (entries, default one). ``over`` replaces index fields."""
    objects = [_entry()] if objects is None else objects
    tmp_path.mkdir(exist_ok=True)
    for o in objects:
        _ldr_put(tmp_path, o)
    idx = {
        "schema": 5,
        "kind": "atom-gfx1250-co",
        "count": len(objects),
        "toolchain": {"flydsl_version": "9.9"},
        "target": {"arch": "gfx1250"},
        "abi_constants": {"by_tp": {"4": {"tp": 4}}},
    }
    idx.update(over)
    (tmp_path / "index.json").write_text(json.dumps(idx))
    return str(tmp_path)


def _manifest(tmp_path, **over):
    return prebuilt_co.load_manifest(_ldr_write(tmp_path, **over))


def test_manifest_parse(tmp_path):
    man = _manifest(tmp_path)
    assert man.abi_constants == {"by_tp": {"4": {"tp": 4}}}
    assert [o["name"] for o in man.objects] == ["a"]
    assert prebuilt_co.load_manifest(str(tmp_path)) is man


def _tp_manifest(tmp_path, tps, block_tps=None):
    """A manifest with one step object a TP in ``tps`` and an abi block a TP in ``block_tps`` (default: ``tps``)."""
    block_tps = tps if block_tps is None else block_tps
    objs = [_entry(f"o{t}", {**LDR_KEY, "tp": t}) for t in tps]
    objs += [_entry("prep", {"part": "prep", "prep_key": "k", "tp": t}) for t in tps]
    blocks = {str(t): {"tp": t, "dims": {"TP": t}} for t in block_tps}
    return _manifest(tmp_path, objects=objs, abi_constants={"by_tp": blocks})


def test_by_tp_blocks(tmp_path):
    man = _tp_manifest(tmp_path, [4, 8])
    assert man.tps() == [4, 8] and man.has_tp(4) and man.has_tp(8)
    assert man.abi_block(8)["dims"] == {"TP": 8}
    assert man.abi_block(4)["dims"] == {"TP": 4}
    assert man.abi_block(2) is None and not man.has_tp(2)


def test_tp_needs_objects_and_block(tmp_path):
    man = _tp_manifest(tmp_path, [4, 8], block_tps=[4])  # TP8 objects, no TP8 constants
    assert man.tps() == [4, 8] and not man.has_tp(8) and man.has_tp(4)
    d = tmp_path / "b"
    d.mkdir()
    man = _tp_manifest(d, [4], block_tps=[4, 8])  # TP8 constants, no TP8 objects
    assert man.abi_block(8) is not None and not man.has_tp(8)


def _prep(name, tp, key="k"):
    bk = {"part": "prep", "prep_key": key, "xnack_off_codegen": True, "tp": tp}
    return _entry(name, bk)


def test_prep_objects_are_found_per_tp(tmp_path):
    man = _manifest(
        tmp_path,
        objects=[_entry(), _prep("p4", 4), _prep("p8", 8), _prep("q8", 8, "q")],
    )
    assert man.find(part="prep", prep_key="k", tp=8)["name"] == "p8"
    assert man.find(part="prep", prep_key="k", tp=4)["name"] == "p4"
    with pytest.raises(MonoUnsupported):  # the TP4 prep set has no "q"
        man.find(part="prep", prep_key="q", tp=4)


def test_block_must_name_its_tp(tmp_path):
    man = _manifest(
        tmp_path, abi_constants={"by_tp": {"8": {"tp": 4}}}, objects=[_entry()]
    )
    assert man.abi_block(8) is None and man.abi_block(4) is None


@pytest.mark.parametrize(
    "over, match",
    [
        ({"schema": 2}, "schema"),
        ({"kind": "other"}, "kind"),
        ({"target": {"arch": "gfx950"}}, "gfx950"),
        ({"target": {}}, "built for"),
    ],
)
def test_manifest_mismatch_refused(tmp_path, over, match):
    with pytest.raises(MonoUnsupported, match=match):
        _manifest(tmp_path, **over)


def test_no_hip_runtime_refused(tmp_path, monkeypatch):
    def absent():
        raise MonoUnsupported("no HIP runtime in this process")

    monkeypatch.setattr(prebuilt_co, "_hip", absent)
    man = _manifest(tmp_path)
    with pytest.raises(MonoUnsupported, match="load failed: .*no HIP runtime"):
        man.load(man.find(**LDR_KEY))


def test_missing_manifest_refused(tmp_path):
    with pytest.raises(MonoUnsupported, match="no usable"):
        prebuilt_co.load_manifest(str(tmp_path))


def test_corrupt_index_refused(tmp_path):
    (tmp_path / "index.json").write_text("{not json")
    with pytest.raises(MonoUnsupported, match="no usable"):
        prebuilt_co.load_manifest(str(tmp_path))


def test_a_directory_without_an_index_is_refused(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"schema": 1}))
    with pytest.raises(MonoUnsupported, match="no usable"):
        prebuilt_co.load_manifest(str(tmp_path))


def _multi(tmp_path):
    objs = [
        _entry("t6r0"),
        _entry("t6r1", {**LDR_KEY, "rank": 1}),
        _entry("t12r0", {**LDR_KEY, "TR": 12}),
        _entry("d6r0", {**LDR_KEY, "part": "draft"}),
        _entry("p6r0", {**LDR_KEY, "part": "prep"}),
        _entry("p6r0b", {**LDR_KEY, "part": "prep", "prep": "tail"}),
        _entry("p6r0c", {**LDR_KEY, "part": "prep", "prep": "head"}),
        _entry("tp8", {**LDR_KEY, "tp": 8}),
    ]
    return _manifest(tmp_path, objects=objs)


@pytest.mark.parametrize(
    "key, name",
    [
        ({"tp": 4, "TR": 6, "rank": 0, "part": "target"}, "t6r0"),
        ({"tp": 4, "TR": 6, "rank": 1, "part": "target"}, "t6r1"),
        ({"tp": 4, "TR": 12, "rank": 0, "part": "target"}, "t12r0"),
        ({"tp": 4, "TR": 6, "rank": 0, "part": "draft"}, "d6r0"),
        ({"tp": 8, "TR": 6, "rank": 0, "part": "target"}, "tp8"),
        ({"tp": 4, "TR": 6, "rank": 0, "part": "prep", "prep": "tail"}, "p6r0b"),
        ({"tp": 4, "TR": 6, "rank": 0, "part": "prep", "prep": "head"}, "p6r0c"),
    ],
)
def test_find_by_key(tmp_path, key, name):
    assert _multi(tmp_path).find(**key)["name"] == name


@pytest.mark.parametrize(
    "key",
    [
        {"tp": 2, "TR": 6, "rank": 0, "part": "target"},
        {"tp": 4, "TR": 7, "rank": 0, "part": "target"},
        {"tp": 4, "TR": 6, "rank": 3, "part": "target"},
        {"tp": 4, "TR": 6, "rank": 0, "part": "verify"},
        {"tp": 4, "TR": 6, "rank": 0, "part": "target", "extra": "field"},
        {"tp": 4, "TR": 6, "rank": 0, "part": "prep", "prep": "other"},
    ],
)
def test_find_mismatch_refused(tmp_path, key):
    with pytest.raises(MonoUnsupported, match="0 entries"):
        _multi(tmp_path).find(**key)


def test_find_ambiguous_refused(tmp_path):
    man = _multi(tmp_path)
    with pytest.raises(MonoUnsupported, match="3 entries"):
        man.find(tp=4, TR=6, rank=0, part="prep")


def test_find_without_objects_refused(tmp_path):
    with pytest.raises(MonoUnsupported):
        _manifest(tmp_path, objects=[]).find(**LDR_KEY)


def test_find_entry_without_build_key(tmp_path):
    ent = _entry()
    ent["build_key"] = None
    with pytest.raises(MonoUnsupported, match="file name"):
        _manifest(tmp_path, objects=[ent])


def _path(man):
    return os.path.join(man.object_dir(), man.find(**LDR_KEY)["file"])


def _bytes(*values):
    return [bytes(v) for v in values]


@pytest.mark.parametrize("cluster", [[16, 1, 1], None])
def test_load_and_launch(tmp_path, fake_hip, cluster):
    """The .co's bytes reach HIP as they are; a launch is the entry's block, the arguments in order, then the stream."""
    launch = {k: v for k, v in LAUNCH.items() if k != "cluster" or cluster}
    man = _manifest(tmp_path, objects=[_entry(launch=launch)])
    fn = man.load(man.find(**LDR_KEY))
    assert fake_hip.images == [LDR_OBJ] and fake_hip.symbol == b"body_0"
    fake_hip.sizes = [8, 4, 8, 4]
    stream = types.SimpleNamespace(cuda_stream=0x77)
    fn(1 << 40, 0.5, -3, 9, stream)
    # (the storage is reused: nothing of the first call is left)
    fn(5, 2.0, 6, -7, types.SimpleNamespace(cuda_stream=0x88))
    shape = [256, 1, 1, 512, 1, 1, 4096]
    q, f, i = ctypes.c_int64, ctypes.c_float, ctypes.c_int32
    assert fake_hip.launches == [
        (cluster, shape, 0x77, _bytes(q(1 << 40), f(0.5), q(-3), i(9))),
        (cluster, shape, 0x88, _bytes(q(5), f(2.0), q(6), i(-7))),
    ]
    with pytest.raises(struct.error):  # a missing argument launches nothing
        fn(1, 0.5, 2, stream)
    assert len(fake_hip.launches) == 2


def test_launch_error_raises(tmp_path, fake_hip):
    man = _manifest(tmp_path)
    fn = man.load(man.find(**LDR_KEY))
    fake_hip.sizes, fake_hip.fail = [8, 4, 8, 4], "launch"
    with pytest.raises(RuntimeError, match="launch of body_0: hipErrorFake"):
        fn(1, 0.5, 2, 3, types.SimpleNamespace(cuda_stream=0))


def test_code_object_is_the_file(tmp_path):
    man = _manifest(tmp_path)
    got = man.find(**LDR_KEY)
    assert man.code_object(got) == LDR_OBJ
    with pytest.raises(MonoUnsupported, match="No such file"):
        man.code_object({**got, "file": "gone.co"})


def test_load_missing_object_refused(tmp_path, fake_hip):
    man = _manifest(tmp_path)
    os.remove(_path(man))
    with pytest.raises(MonoUnsupported, match="No such file"):
        man.load(man.find(**LDR_KEY))
    assert not fake_hip.images


def test_load_digest_mismatch_refused(tmp_path, fake_hip):
    # an object changed after the index was read: size and sha256 (its .json's) are checked again at load
    man = _manifest(tmp_path)
    ent = man.find(**LDR_KEY)
    with open(_path(man), "wb") as f:
        f.write(b"other bytes, longer")
    with pytest.raises(MonoUnsupported, match="size"):
        man.load(ent)
    with open(_path(man), "wb") as f:
        f.write(b"x" * len(LDR_OBJ))
    with pytest.raises(MonoUnsupported, match="sha256"):
        man.load(ent)
    assert not fake_hip.images


def test_load_abi_block_missing_refused(tmp_path, fake_hip):
    # the entry's abi reference (TP 8) is not in the index's abi_constants
    man = _manifest(tmp_path, objects=[_entry("a", {**LDR_KEY, "tp": 8})])
    with pytest.raises(MonoUnsupported, match="abi block for TP 8"):
        man.load(man.find(**{**LDR_KEY, "tp": 8}))
    assert not fake_hip.images


@pytest.mark.parametrize("call", ["load", "function"])
def test_load_failure_refused(tmp_path, fake_hip, call):
    fake_hip.fail = call
    man = _manifest(tmp_path)
    with pytest.raises(MonoUnsupported, match="load failed: .*hipErrorFake"):
        man.load(man.find(**LDR_KEY))


def test_load_lets_a_bug_raise(tmp_path, fake_hip, monkeypatch):
    def bug(self, elf, launch):
        raise TypeError("a bug")

    monkeypatch.setattr(prebuilt_co.Launcher, "__init__", bug)
    man = _manifest(tmp_path)
    with pytest.raises(TypeError, match="a bug"):
        man.load(man.find(**LDR_KEY))


@pytest.mark.parametrize(
    "library, match",
    [(OSError("bad object"), "bad object"), (object(), "hipModuleLoadData")],
    ids=["unloadable", "no-entry-point"],
)
def test_unusable_hip_runtime_refused(monkeypatch, library, match):
    def load(path):
        if isinstance(library, OSError):
            raise library
        return library

    monkeypatch.setattr(
        "atom.utils.hip_runtime.mapped_libraries", lambda prefix: ["hip"]
    )
    monkeypatch.setattr(prebuilt_co.ctypes, "CDLL", load)
    with pytest.raises(MonoUnsupported, match=match):
        REAL_HIP.__wrapped__()


def _stems(d):
    return sorted(os.path.splitext(f)[0] for f in os.listdir(d) if f.endswith(".co"))


def test_names_are_prefix_and_build_key_digest(tmp_path):
    man = _manifest(tmp_path)
    ent = man.find(**LDR_KEY)
    digest = prebuilt_co.spec_digest(LDR_KEY)
    assert len(digest) == 10 and ent["file"] == f"a_{digest}.co"
    assert os.path.isfile(tmp_path / f"a_{digest}.json")
    # the digest is of the canonical JSON: key order does not matter
    assert prebuilt_co.spec_digest(dict(reversed(list(LDR_KEY.items())))) == digest


def test_index_lists_no_objects_and_finds_by_scan(tmp_path):
    objs = [_entry(f"o{i}", {**LDR_KEY, "rank": i}) for i in range(3)]
    man = _manifest(tmp_path, objects=objs)
    assert "objects" not in man.data and man.data["count"] == 3
    assert sorted(o["name"] for o in man.objects) == ["o0", "o1", "o2"]


def test_load_reads_in_place_without_unpack_or_cache(tmp_path, fake_hip):
    d = _ldr_write(tmp_path)
    before = sorted(os.listdir(d))
    man = prebuilt_co.load_manifest(d)
    ent = man.find(**LDR_KEY)
    man.load(ent)
    assert sorted(os.listdir(d)) == before  # nothing written
    assert fake_hip.images == [LDR_OBJ]


def test_object_without_its_json_refused(tmp_path):
    d = _ldr_write(tmp_path)
    (tmp_path / "stray_0123456789.co").write_bytes(b"x")
    with pytest.raises(MonoUnsupported, match="pair"):
        prebuilt_co.load_manifest(d)


def test_json_without_its_object_refused(tmp_path):
    d = _ldr_write(tmp_path)
    os.remove(tmp_path / (_stems(d)[0] + ".co"))
    with pytest.raises(MonoUnsupported, match="pair"):
        prebuilt_co.load_manifest(d)


def test_count_mismatch_refused(tmp_path):
    with pytest.raises(MonoUnsupported, match="counts 5"):
        _manifest(tmp_path, count=5)


def test_object_size_differs_from_its_json_refused(tmp_path):
    d = _ldr_write(tmp_path)
    (tmp_path / (_stems(d)[0] + ".co")).write_bytes(LDR_OBJ + b"!")
    with pytest.raises(MonoUnsupported, match="size differs"):
        prebuilt_co.load_manifest(d)


@pytest.mark.parametrize(
    "over, match",
    [
        ({"schema": 4}, "schema 5"),
        ({"kind": "other"}, "schema 5"),
        ({"name": "b"}, "file name"),  # name no longer gives the file name
        (
            {"build_key": {**LDR_KEY, "TR": 7}},
            "file name",
        ),  # build key edited, digest stale
        ({"file": "other.co"}, "file name"),
        ({"co_sha256": None}, "co_sha256"),
        ({"co_bytes": None}, "co_sha256"),
        ({"launch": None}, "no usable launch"),
        ({"launch": {**LAUNCH, "grid": [256]}}, "no usable launch"),
        ({"launch": {**LAUNCH, "params": ["int8"]}}, "no usable launch"),
        ({"target": {"arch": "gfx950"}}, "gfx950"),
        ({"abi": None}, "abi reference"),
        ({"abi": {"tp": "4"}}, "abi reference"),
    ],
)
def test_object_json_refused(tmp_path, over, match):
    # the entry is written under the name the unedited one has: the .json's content is what is wrong
    good = _entry()
    stem = f"a_{prebuilt_co.spec_digest(LDR_KEY)}"
    ent = {k: v for k, v in good.items() if k != "_obj"}
    ent.update(
        schema=5,
        kind="atom-gfx1250-co-object",
        file=stem + ".co",
        co_bytes=len(LDR_OBJ),
        co_sha256=hashlib.sha256(LDR_OBJ).hexdigest(),
        launch=LAUNCH,
        toolchain={"flydsl_version": "9.9"},
        target={"arch": "gfx1250"},
        abi={"tp": 4},
    )
    ent.update(over)
    ent = {k: v for k, v in ent.items() if v is not None}
    d = _ldr_write(tmp_path, objects=[])
    (tmp_path / (stem + ".co")).write_bytes(LDR_OBJ)
    (tmp_path / (stem + ".json")).write_text(json.dumps(ent))
    (tmp_path / "index.json").write_text(
        json.dumps(
            {
                **json.loads((tmp_path / "index.json").read_text()),
                "count": 1,
            }
        )
    )
    with pytest.raises(MonoUnsupported, match=match):
        prebuilt_co.load_manifest(d)


def test_loader_reads_no_environment(tmp_path, monkeypatch):
    seen = []

    class Env(dict):
        def __getitem__(self, k):
            seen.append(k)
            return super().__getitem__(k)

        def get(self, k, default=None):
            seen.append(k)
            return super().get(k, default)

        def __contains__(self, k):
            seen.append(k)
            return super().__contains__(k)

    d = _ldr_write(tmp_path)
    monkeypatch.setattr(os, "environ", Env(PATH="/x"))
    man = prebuilt_co.load_manifest(d)
    ent = man.find(**LDR_KEY)
    man.load(ent)
    assert seen == []


def test_shipped_directory_is_consistent():
    # the directory this package ships (real files): every .co / .json pair, digests, sha256 and sizes agree
    here = os.path.join(
        os.path.dirname(prebuilt_co.__file__),
        "..",
        "..",
        "models",
        "deepseek_v41",
        "mono",
        "gfx1250",
        "prebuilt",
    )
    with open(os.path.join(here, "index.json")) as f:
        idx = json.load(f)
    stems = [
        f[:-5] for f in os.listdir(here) if f.endswith(".json") and f != "index.json"
    ]
    assert idx["schema"] == 5 and len(stems) == idx["count"] > 0
    # nothing of the private tree and no exporter error string in the shipped index
    assert not {"private_commit", "tree"} & set(idx.get("source", {}))
    assert not any(str(v).startswith("?") for v in idx["toolchain"].values())
    assert "YF_" not in json.dumps(idx) and "plan_key" not in json.dumps(idx)
    for stem in stems:
        with open(os.path.join(here, stem + ".json")) as f:
            ent = json.load(f)
        o = os.path.join(here, stem + ".co")
        assert "plan_key" not in ent["build_key"] and "YF_" not in json.dumps(ent)
        assert stem == f"{ent['name']}_{prebuilt_co.spec_digest(ent['build_key'])}"
        assert ent["file"] == stem + ".co" and os.path.getsize(o) == ent["co_bytes"]
        assert str(ent["abi"]["tp"]) in idx["abi_constants"]["by_tp"]
        # (reads the file: its size and sha256 are the .json's) an AMDGPU device ELF (EM_AMDGPU 224)
        elf = prebuilt_co.Manifest(here, idx, []).code_object(ent)
        assert elf[:4] == b"\x7fELF" and int.from_bytes(elf[18:20], "little") == 224
        assert elf_refusal([elf]) is None  # no shipped object addresses scratch
        launch = ent["launch"]
        assert launch["params"] and prebuilt_co._launch_ok(launch)
        if ent["build_key"].get("part") in ("target", "draft"):
            assert launch["grid"][0] == 256 and launch["cluster"][0] == 16
            assert launch["block"][0] > 0 and launch["smem_dynamic"] > 0


# ====================================================================================================
# gfx1250/abi.py: constants through the loader, refusals
# ====================================================================================================


ABI_PY = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "atom",
    "models",
    "deepseek_v41",
    "mono",
    "gfx1250",
    "abi.py",
)


ABI_BLOCK = {
    "tp": 4,
    "dims": {"H": 7168, "NL": 40},
    "device": {"RECV_OFF": 64},
    "rows": {"RECV_HALF": 4096},
    "kernels": {
        "step": {
            "STOP_OFF": 128,
            "IXR_OFF": 17,
        },
        "tail": {"TAIL_N": 9},
    },
    "plan": {
        "NL": 3,
        "NDR": 1,
        "lflags": [1, 2, 4],
        "SW": 2,
    },
}


def _write_manifest(tmp_path, block, tps=None):
    # one step object a TP in ``tps`` (default: the TP of a single block, else none), in the shipped layout (schema 5)
    tps = [block["tp"]] if tps is None and block and "tp" in block else (tps or [])
    obj = b"object"
    for t in tps:
        bk = {"tp": t}
        stem = f"o{t}_{prebuilt_co.spec_digest(bk)}"
        (tmp_path / (stem + ".co")).write_bytes(obj)
        (tmp_path / (stem + ".json")).write_text(
            json.dumps(
                {
                    "schema": 5,
                    "kind": "atom-gfx1250-co-object",
                    "name": f"o{t}",
                    "file": stem + ".co",
                    "co_bytes": len(obj),
                    "co_sha256": hashlib.sha256(obj).hexdigest(),
                    "launch": LAUNCH,
                    "toolchain": {"flydsl_version": "9.9"},
                    "target": {"arch": "gfx1250"},
                    "abi": {"tp": t},
                    "build_key": bk,
                }
            )
        )
    index = {
        "schema": 5,
        "kind": "atom-gfx1250-co",
        "count": len(tps),
        "toolchain": {"flydsl_version": "9.9"},
        "target": {"arch": "gfx1250"},
    }
    if block:  # one TP's block, or an already keyed ``by_tp`` table
        keyed = block if "by_tp" in block else {"by_tp": {str(block["tp"]): block}}
        index["abi_constants"] = keyed
    (tmp_path / "index.json").write_text(json.dumps(index))


def _load(tmp_path, monkeypatch, block=ABI_BLOCK, tp=4, manifest=True, tps=None):
    _stub_config(monkeypatch, tp)
    if manifest:
        _write_manifest(tmp_path, block, tps)
    spec = importlib.util.spec_from_file_location("abi_under_test", ABI_PY)
    abi = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(abi)
    monkeypatch.setattr(abi, "PREBUILT_DIR", str(tmp_path))
    return abi


@pytest.fixture
def abi(tmp_path, monkeypatch):
    return _load(tmp_path, monkeypatch)


def test_import_never_fails_without_manifest(tmp_path, monkeypatch):
    mod = _load(tmp_path, monkeypatch, manifest=False)
    assert not mod.available()
    assert "no usable" in mod.unavailable_reason()


def test_deployment_tp(tmp_path, monkeypatch):
    assert _load(tmp_path, monkeypatch, tp=None).TP == 4
    assert _load(tmp_path, monkeypatch, tp=8).TP == 8


def test_constants_sections(abi):
    assert abi.available() and abi.unavailable_reason() == ""
    assert abi.dims.H == 7168 and abi.dims.NL == 40
    assert abi.device.RECV_OFF == 64
    assert abi.plan_constants.SW == 2
    assert abi.K["tail"].TAIL_N == 9
    assert abi.recv_half() == 4096
    assert abi.K["tail"] is abi.K["tail"]


def test_step_derived_forms(abi):
    step = abi.K["step"]
    assert step.stop_off() == 128 and step.stop_off(6) == 128
    assert step.IXR_OFF == 17


def _shipped(monkeypatch, tp):
    """``abi`` and ``buffers`` of this package over its own prebuilt directory, at TP ``tp``."""
    pkg = "atom.models.deepseek_v41.mono.gfx1250"
    # before the stub: the package stays imported, and its config keeps the row limit of the TP it was imported under
    package = importlib.import_module(pkg)
    _stub_config(monkeypatch, tp)
    for name in ("abi", "buffers"):
        path = os.path.join(os.path.dirname(ABI_PY), name + ".py")
        spec = importlib.util.spec_from_file_location(f"{pkg}.{name}", path)
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, mod)
        # ``from <package> import abi`` reads the package's attribute first: this one, not an earlier test's
        monkeypatch.setattr(package, name, mod, raising=False)
        spec.loader.exec_module(mod)
    return (sys.modules[f"{pkg}.{n}"] for n in ("abi", "buffers"))


@pytest.mark.parametrize("tp", [4, 8])
def test_shipped_scratch_holds_the_tag_words(monkeypatch, tp):
    # the objects this package ships keep tag words behind qr8's rows: a buffer of the rows alone is written past its end
    abi, buffers = _shipped(monkeypatch, tp)
    attention = abi.K["attention"]
    size = buffers.scratch_bytes(43)["qr8"]
    assert size == attention.QR8_BYTES > abi.dims.T_MAX * attention.QL


@pytest.mark.parametrize("tp", [4, 8])
def test_shipped_size_table_covers_every_scratch_name(monkeypatch, tp):
    abi, buffers = _shipped(monkeypatch, tp)
    table = abi.constants()["scratch_bytes"]
    for roles in ("FPTRS_ROLE", "ATAB_ROLE", "TPTRS_ROLE", "CTPTRS_ROLE", "LKEYS_ROLE"):
        for name, role in getattr(buffers, roles).items():
            if role == buffers.SCRATCH and name != "engemb":  # bound to the dummy
                assert table[name] > 0, name
    assert set(buffers.scratch_bytes(43)) == set(table) - set(buffers.TABLES_OWN)
    assert set(buffers.TABLES_OWN) <= set(table)


@pytest.mark.parametrize(
    "drop, match",
    [
        (None, "no scratch_bytes table"),
        ("plog", "no size for .'plog'."),  # a buffer the runner allocates
        ("ilog", "no size for .'ilog'."),  # one the step tables allocate
        ("cnt", "no size for .'cnt'."),
    ],
)
def test_an_incomplete_size_table_is_refused(monkeypatch, drop, match):
    abi, buffers = _shipped(monkeypatch, 4)
    block = dict(abi.constants())
    table = block.pop("scratch_bytes")
    if drop:
        block["scratch_bytes"] = {n: b for n, b in table.items() if n != drop}
    monkeypatch.setattr(abi, "_C", block)
    with pytest.raises(MonoUnsupported, match=match):
        buffers.scratch_bytes(43)


def test_a_size_table_of_another_layer_count_is_refused(monkeypatch):
    _, buffers = _shipped(monkeypatch, 4)
    with pytest.raises(MonoUnsupported, match="not for 42 layers"):
        buffers.scratch_bytes(42)


def test_missing_constant_refused(abi):
    with pytest.raises(MonoUnsupported, match=r"dims\.MISSING is not in the manifest"):
        _ = abi.dims.MISSING
    with pytest.raises(MonoUnsupported, match=r"kernels\.tail\.NOPE"):
        _ = abi.K["tail"].NOPE
    with pytest.raises(MonoUnsupported, match=r"plan\.NOPE"):
        _ = abi.plan_constants.NOPE


def test_missing_section_refused(tmp_path, monkeypatch):
    block = {k: v for k, v in ABI_BLOCK.items() if k != "device"}
    mod = _load(tmp_path, monkeypatch, block)
    with pytest.raises(KeyError):
        _ = mod.device.RECV_OFF


def test_missing_kernel_module_refused(abi):
    with pytest.raises(KeyError):
        _ = abi.K["nokernel"].X


def test_abi_missing_manifest_refused(tmp_path, monkeypatch):
    mod = _load(tmp_path, monkeypatch, manifest=False)
    with pytest.raises(MonoUnsupported, match="no usable"):
        _ = mod.dims.H
    with pytest.raises(MonoUnsupported):
        mod.recv_half()


def test_corrupt_manifest_refused(tmp_path, monkeypatch):
    mod = _load(tmp_path, monkeypatch, manifest=False)
    (tmp_path / "index.json").write_text("{nope")
    assert not mod.available()


@pytest.mark.parametrize("block", [None, {}])
def test_no_abi_block_refused(tmp_path, monkeypatch, block):
    mod = _load(tmp_path, monkeypatch, block)
    with pytest.raises(MonoUnsupported, match="no prebuilt objects for TP 4"):
        _ = mod.dims.H


def test_other_tp_refused(tmp_path, monkeypatch):
    mod = _load(tmp_path, monkeypatch, tp=8)
    with pytest.raises(MonoUnsupported, match="no prebuilt objects for TP 8"):
        _ = mod.dims.H
    assert not mod.available()
    assert "the manifest has TP 4" in mod.unavailable_reason()
    assert mod.tp_refusal() == "no prebuilt objects for TP 8 (the manifest has TP 4)"


def test_tp4_only_manifest_serves_tp4(abi):
    assert abi.tp_refusal() is None and abi.tp_refusal(4) is None
    assert "no prebuilt objects for TP 8" in abi.tp_refusal(8)


TP8_BLOCK = {
    **ABI_BLOCK,
    "tp": 8,
    "dims": {"H": 7168, "NL": 40, "TP": 8},
    "rows": {"RECV_HALF": 8192},
}


def test_by_tp_manifest_gives_each_tp_its_block(tmp_path, monkeypatch):
    block = {"by_tp": {"4": ABI_BLOCK, "8": TP8_BLOCK}}
    for tp, half in ((4, 4096), (8, 8192)):
        d = tmp_path / f"tp{tp}"
        d.mkdir()
        mod = _load(d, monkeypatch, block, tp=tp, tps=[4, 8])
        prebuilt_co._CACHE.clear()
        assert mod.tp_refusal() is None and mod.available()
        assert mod.recv_half() == half
        assert mod.dims.H == 7168


def test_by_tp_manifest_without_the_tp_refuses(tmp_path, monkeypatch):
    mod = _load(tmp_path, monkeypatch, {"by_tp": {"4": ABI_BLOCK}}, tp=8, tps=[4])
    assert mod.tp_refusal() == "no prebuilt objects for TP 8 (the manifest has TP 4)"
    with pytest.raises(MonoUnsupported, match="no prebuilt objects for TP 8"):
        mod.recv_half()


def test_tp8_block_without_objects_refuses(tmp_path, monkeypatch):
    mod = _load(
        tmp_path,
        monkeypatch,
        {"by_tp": {"4": ABI_BLOCK, "8": TP8_BLOCK}},
        tp=8,
        tps=[4],
    )
    assert mod.tp_refusal() is not None


def test_tp_refusal_is_not_the_manifests_unreadable_reason(tmp_path, monkeypatch):
    mod = _load(tmp_path, monkeypatch, manifest=False, tp=8)
    assert mod.tp_refusal() is None and not mod.available()


def test_failed_read_not_cached(tmp_path, monkeypatch):
    mod = _load(tmp_path, monkeypatch, manifest=False)
    assert not mod.available()
    _write_manifest(tmp_path, ABI_BLOCK)
    assert mod.available() and mod.dims.H == 7168


def test_reads_no_environment(tmp_path, monkeypatch):
    seen = []

    class Env(dict):
        def __getitem__(self, k):
            seen.append(k)
            return super().__getitem__(k)

        def get(self, k, default=None):
            seen.append(k)
            return super().get(k, default)

        def __contains__(self, k):
            seen.append(k)
            return super().__contains__(k)

    mod = _load(tmp_path, monkeypatch)
    assert (
        mod.available()
    )  # (the manifest is unpacked and read here, which reads the cache location)
    monkeypatch.setattr(os, "environ", Env(PATH="/x"))
    (
        mod.dims.H,
        mod.K["step"].stop_off(),
        mod.recv_half(),
        mod.available(),
    )
    assert seen == []


# ====================================================================================================
# rank-runtime object set: lookup by width / rank / KV format
# ====================================================================================================


GFX_DIR = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "atom",
    "models",
    "deepseek_v41",
    "mono",
    "gfx1250",
)


WIDTHS = list(range(6, 97, 6))


SPLIT4 = [
    54,
    60,
    66,
    78,
    84,
    90,
]  # the target widths whose nreq % 4 != 0 and which have an indexer chain


BASE = {"NL": 40, "ndr": 3, "xnack_off_codegen": True, "index_fp4": True}


def _rr_put(dest, name, bk):
    obj = name.encode()
    stem = f"{name}_{prebuilt_co.spec_digest(bk)}"
    (dest / (stem + ".co")).write_bytes(obj)
    ent = {
        "schema": 5,
        "kind": "atom-gfx1250-co-object",
        "name": name,
        "file": stem + ".co",
        "co_bytes": len(obj),
        "co_sha256": hashlib.sha256(obj).hexdigest(),
        "launch": LAUNCH,
        "toolchain": {"flydsl_version": "9.9"},
        "target": {"arch": "gfx1250"},
        "abi": {"tp": bk["tp"]},
        "build_key": bk,
    }
    (dest / (stem + ".json")).write_text(json.dumps(ent))


def _rankrt_objects():
    """(name, build_key) of the rank-runtime set: no rank in any key."""
    out = []
    for kv in (False, True):
        for tr in WIDTHS:
            for part in ("target", "draft"):
                for shape in (0, 1) if (part == "target" and tr in SPLIT4) else (0,):
                    bk = {
                        "tp": 4,
                        "TR": tr,
                        "trd": tr // 6 * 5,
                        "kv_fp4": kv,
                        "part": part,
                        "rs_shape": shape,
                        **BASE,
                    }
                    out.append(
                        (
                            f"dsv41_tp4_{'' if kv else 'kvbf16_'}tr{tr}_{part}{'_rs1' if shape else ''}",
                            bk,
                        )
                    )
    for part in ("target", "draft"):
        out.append(
            (
                f"dsv41_tp8_kvbf16_tr6_{part}",
                {
                    "tp": 8,
                    "TR": 6,
                    "trd": 5,
                    "kv_fp4": False,
                    "part": part,
                    "rs_shape": 0,
                    **BASE,
                },
            )
        )
    return out


def _rr_write(path, objects, blocks):
    path.mkdir(exist_ok=True)
    for name, bk in objects:
        _rr_put(path, name, bk)
    idx = {
        "schema": 5,
        "kind": "atom-gfx1250-co",
        "count": len(objects),
        "toolchain": {"flydsl_version": "9.9"},
        "target": {"arch": "gfx1250"},
        "abi_constants": {"by_tp": blocks},
    }
    (path / "index.json").write_text(json.dumps(idx))
    return str(path)


def _blocks(split4=None, split8=None):
    p4, p8 = {"NL": 40}, {"NL": 40}
    if split4 is not None:
        p4["rs_split"] = split4
    if split8 is not None:
        p8["rs_split"] = split8
    return {"4": {"tp": 4, "plan": p4}, "8": {"tp": 8, "plan": p8}}


def _rr_abi(monkeypatch, tp, directory):
    _stub_config(monkeypatch, tp)
    spec = importlib.util.spec_from_file_location(
        f"abi_rankrt_{tp}", os.path.join(GFX_DIR, "abi.py")
    )
    abi = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(abi)
    monkeypatch.setattr(abi, "PREBUILT_DIR", directory)
    return abi


def _lookup(man, abi, tr, rank, kv):
    """``SingleStepRunner.prepare``'s lookup: the width's two objects of this rank."""
    key = {
        "tp": abi.TP,
        "TR": tr,
        "NL": 40,
        "ndr": 3,
        "trd": tr // 6 * 5,
        "index_fp4": True,
        "kv_fp4": kv,
        "xnack_off_codegen": True,
    }
    return [
        man.find(part=pt, rs_shape=abi.rs_shape(tr, rank, pt), **key)["name"]
        for pt in ("target", "draft")
    ]


def test_tp4_every_cell_hits_one_object_and_all_are_used(tmp_path, monkeypatch):
    d = _rr_write(
        tmp_path,
        _rankrt_objects(),
        _blocks({"target": SPLIT4, "draft": []}, {"target": [], "draft": []}),
    )
    abi, man = _rr_abi(monkeypatch, 4, d), prebuilt_co.load_manifest(d)
    used = set()
    for kv in (False, True):
        for tr in WIDTHS:
            for rank in range(4):
                names = _lookup(man, abi, tr, rank, kv)
                used.update(names)
                assert names[0].endswith("_rs1") == (
                    tr in SPLIT4 and rank >= (tr // 6) % 4
                )
                assert not names[1].endswith("_rs1")
    assert len(used) == 76 and used == {
        n for n, bk in _rankrt_objects() if bk["tp"] == 4
    }


def test_tp4_second_shape_matches_the_rank_split_row_counts(tmp_path, monkeypatch):
    d = _rr_write(
        tmp_path,
        _rankrt_objects(),
        _blocks({"target": SPLIT4, "draft": []}, {"target": [], "draft": []}),
    )
    abi = _rr_abi(monkeypatch, 4, d)
    for tr in WIDTHS:
        by_shape = {}
        for rank in range(4):
            by_shape.setdefault(abi.rs_shape_of(tr, rank, 4), set()).add(
                abi.rs_rows(tr, rank, 4)[1]
            )
        assert all(len(v) == 1 for v in by_shape.values()), tr  # one row count a shape
        if tr in SPLIT4:
            assert {len(v) for v in by_shape.values()} == {1} and len(by_shape) == 2


def test_tp8_c1_every_rank_hits_the_one_object(tmp_path, monkeypatch):
    d = _rr_write(
        tmp_path,
        _rankrt_objects(),
        _blocks({"target": SPLIT4, "draft": []}, {"target": [], "draft": []}),
    )
    abi, man = _rr_abi(monkeypatch, 8, d), prebuilt_co.load_manifest(d)
    assert abi.rs_shape_of(6, 7, 8) == 1  # the raw split says shape 1 ...
    assert {tuple(_lookup(man, abi, 6, r, False)) for r in range(8)} == {
        ("dsv41_tp8_kvbf16_tr6_target", "dsv41_tp8_kvbf16_tr6_draft")
    }  # ... the table says 0
    with pytest.raises(MonoUnsupported):  # the FP4-KV format is not in the set
        _lookup(man, abi, 6, 0, True)


def test_rank_keyed_set_is_refused(tmp_path, monkeypatch):
    old = [
        (n + f"_r{r}", {**{k: v for k, v in bk.items() if k != "rs_shape"}, "rank": r})
        for n, bk in _rankrt_objects()
        if bk["tp"] == 4
        for r in range(4)
    ]
    # (a) the old manifest: no plan.rs_split
    d = _rr_write(tmp_path / "a", old, _blocks())
    abi, man = _rr_abi(monkeypatch, 4, d), prebuilt_co.load_manifest(d)
    with pytest.raises(MonoUnsupported, match="rs_split"):
        _lookup(man, abi, 6, 0, False)
    # (b) rank-keyed objects under a manifest that has plan.rs_split: no object has an rs_shape
    d = _rr_write(tmp_path / "b", old, _blocks({"target": SPLIT4, "draft": []}))
    abi, man = _rr_abi(monkeypatch, 4, d), prebuilt_co.load_manifest(d)
    for tr, rank in ((6, 0), (54, 3), (96, 2)):
        with pytest.raises(MonoUnsupported, match="0 entries"):
            _lookup(man, abi, tr, rank, False)


def test_missing_second_shape_object_is_refused(tmp_path, monkeypatch):
    objs = [(n, bk) for n, bk in _rankrt_objects() if not n.endswith("tr60_target_rs1")]
    d = _rr_write(tmp_path, objs, _blocks({"target": SPLIT4, "draft": []}))
    abi, man = _rr_abi(monkeypatch, 4, d), prebuilt_co.load_manifest(d)
    assert _lookup(
        man, abi, 60, 0, False
    )  # nreq 10: rank 0 and 1 take the extra request
    with pytest.raises(MonoUnsupported):
        _lookup(man, abi, 60, 2, False)


def _bf16_c1_only():
    return [
        (n, bk)
        for n, bk in _rankrt_objects()
        if bk["tp"] != 4 or bk["kv_fp4"] or bk["TR"] == 6
    ]


WBF = {"bf16": [6], "fp4": WIDTHS}


def _blocks_wbf(tp4_wbf=WBF):
    b = _blocks({"target": SPLIT4, "draft": []}, {"target": [], "draft": []})
    if tp4_wbf is not None:
        b["4"]["widths_by_format"] = tp4_wbf
    return b


def test_format_widths_declared(tmp_path, monkeypatch):
    d = _rr_write(tmp_path, _bf16_c1_only(), _blocks_wbf())
    abi = _rr_abi(monkeypatch, 4, d)
    assert abi.format_widths(False) == frozenset({6})
    assert abi.format_widths(True) == frozenset(WIDTHS)


def test_block_without_a_width_table_is_refused(tmp_path, monkeypatch):
    d = _rr_write(tmp_path, _rankrt_objects(), _blocks_wbf(None))
    abi = _rr_abi(monkeypatch, 4, d)
    with pytest.raises(MonoUnsupported, match="no step widths for KV bf16"):
        abi.format_widths(False)


def test_format_without_declared_widths_is_refused(tmp_path, monkeypatch):
    d = _rr_write(tmp_path, _bf16_c1_only(), _blocks_wbf({"fp4": WIDTHS}))
    abi = _rr_abi(monkeypatch, 4, d)
    with pytest.raises(MonoUnsupported, match="no step widths for KV bf16"):
        abi.format_widths(False)
    assert abi.format_widths(True) == frozenset(WIDTHS)


def test_bf16_tr6_hits_tr12_is_declined_fp4_full_width_hits(tmp_path, monkeypatch):
    d = _rr_write(tmp_path, _bf16_c1_only(), _blocks_wbf())
    abi, man = _rr_abi(monkeypatch, 4, d), prebuilt_co.load_manifest(d)
    for rank in range(4):
        assert _lookup(man, abi, 6, rank, False) == [
            "dsv41_tp4_kvbf16_tr6_target",
            "dsv41_tp4_kvbf16_tr6_draft",
        ]
        for tr in WIDTHS:
            assert len(_lookup(man, abi, tr, rank, True)) == 2
    covered = abi.format_widths(False)
    # the runner's rule (``prepare``): declined = not in the format's set, never looked up; a looked-up TR12 would have found nothing
    assert 6 in covered and 12 not in covered
    with pytest.raises(MonoUnsupported):
        _lookup(man, abi, 12, 0, False)
    assert (
        len([n for n, bk in _bf16_c1_only() if bk["tp"] == 4 and not bk["kv_fp4"]]) == 2
    )


# ====================================================================================================
# gfx1250/config.py: KV / index format pairs and TP refusals
# ====================================================================================================


CONFIG_PY = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "atom",
    "models",
    "deepseek_v41",
    "mono",
    "gfx1250",
    "config.py",
)


PKG = "atom.models.deepseek_v41.mono.gfx1250"


@pytest.fixture
def cfg():
    saved = {}
    try:
        importlib.import_module(PKG)
    except (
        ImportError
    ):  # the package __init__ chain needs the full runtime: stand in for the empty package chain
        parts = PKG.split(".")
        for i in range(2, len(parts) + 1):
            name = ".".join(parts[:i])
            saved[name] = sys.modules.get(name)
            m = types.ModuleType(name)
            m.__path__ = []
            sys.modules[name] = m

    from atom.mono.runtime import deployment

    def stub(name, **attrs):
        saved[name] = sys.modules.get(name)
        sys.modules[name] = types.SimpleNamespace(**attrs)

    stub(f"{PKG}.device_query", blocks_per_cu=None)
    stub(
        f"{PKG}.abi",
        TP=4,
        dims=types.SimpleNamespace(MAX_REQ=16, CL=16),
        tp_refusal=lambda tp=None: None,
        available=lambda: True,
        unavailable_reason=lambda: "",
        format_widths=lambda kv_fp4: frozenset({6}),
    )
    stub(
        "atom.mono.runtime.deployment",
        common_refusals=lambda *a, **k: [],
        cu_mask_variables=deployment.cu_mask_variables,
        first_refusal=lambda checks: next((w for ok, w in checks if not ok), None),
    )
    # ``from pkg import name`` reads the attribute of the parent package first
    pkg = sys.modules[PKG]
    attrs = {name: getattr(pkg, name, None) for name in ("device_query", "abi")}
    for name in attrs:
        setattr(pkg, name, sys.modules[f"{PKG}.{name}"])
    spec = importlib.util.spec_from_file_location(
        "_gfx1250_config_under_test", CONFIG_PY
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    yield mod
    for name, old in attrs.items():
        if old is None:
            delattr(pkg, name)
        else:
            setattr(pkg, name, old)
    for name, old in saved.items():
        if old is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = old


@pytest.mark.parametrize("kv", ["fp4", "bf16"])
def test_supported_pairs_pass(cfg, kv):
    assert cfg.format_pair_refusal(kv, "fp4", "natural") is None


@pytest.mark.parametrize(
    "kv,idx",
    [("bf16", "fp8"), ("fp4", "fp8"), ("fp8", "fp4"), ("fp8", "fp8")],
)
def test_other_pairs_refused_with_a_readable_reason(cfg, kv, idx):
    why = cfg.format_pair_refusal(kv, idx, "natural")
    assert f"kv cache {kv} + index cache {idx}" in why
    assert "no prebuilt objects" in why
    assert "{" not in why


def test_fp4_index_needs_natural_layout(cfg):
    assert "natural" in cfg.format_pair_refusal("fp4", "fp4", "shuffled")
    assert cfg.format_pair_refusal("fp4", "fp4", None) is not None


def test_supported_tps(cfg):
    assert cfg.SUPPORTED_TP == (4, 8)


def _deployment(tp=4):
    return types.SimpleNamespace(
        speculative_config=types.SimpleNamespace(
            method="dspark", num_speculative_tokens=5
        ),
        kv_cache_dtype="fp4",
        index_cache_dtype="fp4",
        index_cache_layout="natural",
        tensor_parallel_size=tp,
        dspark=types.SimpleNamespace(confidence_schedule=False, ragged=False),
    )


def test_tp_without_objects_is_refused_first(cfg, monkeypatch):
    why = "no prebuilt objects for TP 8 (the manifest has TP 4)"
    monkeypatch.setattr(cfg._abi, "tp_refusal", lambda tp=None: why)
    monkeypatch.setattr(cfg, "device_refusal", lambda: "device")
    assert cfg.config_refusal(_deployment(8), None) == why


def test_the_deployments_tp_is_asked(cfg, monkeypatch):
    asked = []
    monkeypatch.setattr(cfg._abi, "tp_refusal", lambda tp=None: asked.append(tp))
    monkeypatch.setattr(cfg, "device_refusal", lambda: None)
    cfg.config_refusal(_deployment(8), None)
    assert asked == [8]


def test_tp_with_objects_is_served(cfg, monkeypatch):
    monkeypatch.setattr(cfg._abi, "tp_refusal", lambda tp=None: None)
    monkeypatch.setattr(cfg, "device_refusal", lambda: None)
    assert cfg.config_refusal(_deployment(8), None) is None


def test_a_kv_format_without_objects_at_the_tp_is_refused(cfg, monkeypatch):
    """TP8 ships BF16 KV objects only: FP4 KV is refused at load, for the native path, not by the runner at startup."""
    abi = _rr_abi(monkeypatch, 8, os.path.join(GFX_DIR, "prebuilt"))
    monkeypatch.setattr(cfg._abi, "format_widths", abi.format_widths)
    monkeypatch.setattr(cfg, "device_refusal", lambda: None)
    config = _deployment(8)
    assert "no step widths for KV fp4" in cfg.config_refusal(config, None)
    config.kv_cache_dtype = "bf16"
    assert cfg.config_refusal(config, None) is None


@pytest.mark.parametrize("seqs", [1, 16, 64])
def test_bf16_kv_is_not_refused_for_max_num_seqs(cfg, monkeypatch, seqs):
    """BF16 KV objects cover TR6 only: a deployment with more request slots (the c1 recipe is max_num_seqs 64, one concurrent request) is
    accepted; the runner declines the wider steps one by one."""
    monkeypatch.setattr(cfg, "device_refusal", lambda: None)
    atom_config = types.SimpleNamespace(
        speculative_config=types.SimpleNamespace(
            method="dspark", num_speculative_tokens=5
        ),
        dspark=types.SimpleNamespace(confidence_schedule=False, ragged=False),
        kv_cache_dtype="bf16",
        index_cache_dtype="fp4",
        index_cache_layout="natural",
        tensor_parallel_size=4,
        max_num_seqs=seqs,
    )
    assert cfg.config_refusal(atom_config, None) is None


def test_cu_mask_variables_names_every_one_set(monkeypatch):
    from atom.mono.runtime import deployment

    for name in deployment.CU_MASK_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    assert deployment.cu_mask_variables() == []
    monkeypatch.setenv("HIP_CU_MASK", "0:0-127")
    monkeypatch.setenv("ROC_GLOBAL_CU_MASK", "")
    monkeypatch.setenv("HSA_CU_MASK", "0:0-191")
    assert deployment.cu_mask_variables() == [
        ("HSA_CU_MASK", "0:0-191"),
        ("HIP_CU_MASK", "0:0-127"),
    ]


@pytest.mark.parametrize("name", ["HSA_CU_MASK", "ROC_GLOBAL_CU_MASK", "HIP_CU_MASK"])
def test_every_cu_mask_variable_refuses_the_step(cfg, monkeypatch, name):
    from atom.mono.runtime import deployment

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for other in deployment.CU_MASK_VARIABLES:
        monkeypatch.delenv(other, raising=False)
    assert cfg.device_refusal() is None
    monkeypatch.setenv(name, "  ")
    assert cfg.device_refusal() is None
    monkeypatch.setenv(name, "0:0-191")
    assert cfg.device_refusal().startswith(f"{name}=0:0-191 ")


# ====================================================================================================
# hip_fabric: fabric-handle support
# ====================================================================================================


def _fake_hip_ipc(monkeypatch, lib):
    import types

    mod = types.ModuleType("atom.mono.runtime.hip_ipc")

    class HipRuntime:
        def library(self):
            if isinstance(lib, Exception):
                raise lib
            return lib

    mod.HipRuntime = HipRuntime
    monkeypatch.setitem(sys.modules, "atom.mono.runtime.hip_ipc", mod)


class _Lib:
    pass


_FABRIC_SYMS = (
    "hipMemCreate",
    "hipMemExportToShareableHandle",
    "hipMemImportFromShareableHandle",
    "hipMemAddressReserve",
    "hipMemMap",
    "hipMemSetAccess",
)


def test_fabric_supported_all_symbols(monkeypatch):
    lib = _Lib()
    for n in _FABRIC_SYMS:
        setattr(lib, n, lambda *a: 0)
    _fake_hip_ipc(monkeypatch, lib)
    assert hf.fabric_supported() is True


@pytest.mark.parametrize("missing", _FABRIC_SYMS)
def test_fabric_supported_missing_symbol(monkeypatch, missing):
    lib = _Lib()
    for n in _FABRIC_SYMS:
        if n != missing:
            setattr(lib, n, lambda *a: 0)
    _fake_hip_ipc(monkeypatch, lib)
    assert hf.fabric_supported() is False


def test_fabric_supported_no_library_is_not_an_error(monkeypatch):
    _fake_hip_ipc(monkeypatch, OSError("libamdhip64.so not found"))
    assert hf.fabric_supported() is False


def test_peer_memory_refusals_multinode_needs_fabric_buffers(monkeypatch):
    from types import SimpleNamespace as NS

    from atom.mono.runtime import deployment

    monkeypatch.setattr(deployment, "_fabric_supported", lambda: True)
    one_node = NS(is_multinode_tp=False)
    two_nodes = NS(is_multinode_tp=True)
    assert all(h for h, _ in deployment.peer_memory_refusals(one_node))
    # IPC-only buffers cannot reach another node, whatever the HIP library exports
    assert not all(h for h, _ in deployment.peer_memory_refusals(two_nodes))
    assert all(h for h, _ in deployment.peer_memory_refusals(two_nodes, True))
    monkeypatch.setattr(deployment, "_fabric_supported", lambda: False)
    assert not all(h for h, _ in deployment.peer_memory_refusals(two_nodes, True))


# ====================================================================================================
# peer_memory: the fabric exchange (ranks on several hosts)
# ====================================================================================================


class _Fabric:
    """``FabricRuntime`` stand-in for rank 0 of 3: peer ``r``'s handle maps at ``0x1000 * (r + 1)``."""

    def __init__(self, fail_allocate=False, fail_open=None):
        self.fail_allocate, self.fail_open, self.closed = fail_allocate, fail_open, []

    def allocate(self, nbytes):
        if self.fail_allocate:
            raise RuntimeError("out of fabric memory")
        return hf.FabricMapping(va=0x1000, size=nbytes, mem_handle=1)

    def export_handle(self, mapping):
        return b"rank0"

    def open_handle(self, handle, size):
        if handle == self.fail_open:
            raise RuntimeError("import refused")
        return hf.FabricMapping(
            va=0x1000 * (int(handle[-1:]) + 1), size=size, mem_handle=2
        )

    def close_mapping(self, mapping):
        self.closed.append(mapping.va)


def _fabric_view(monkeypatch, fabric, alloc_error=None, open_error=None):
    """``PeerView`` over ``fabric``; ``alloc_error`` / ``open_error`` are what peer rank 2 reports in the two gathers."""
    import torch.distributed as dist

    from atom.mono.runtime import peer_memory

    cuda = types.SimpleNamespace(current_device=lambda: 0, synchronize=lambda d: None)
    host_torch = types.SimpleNamespace(
        cuda=cuda,
        device=lambda *a: torch.device("cpu"),
        tensor=torch.tensor,
        int64=torch.int64,
    )
    monkeypatch.setattr(peer_memory, "torch", host_torch)
    monkeypatch.setattr(peer_memory, "FabricRuntime", lambda: fabric)
    rounds = []

    def gather(out, obj, group=None):
        rounds.append(obj)
        if len(rounds) == 1:  # (local error, (handle, size))
            out[:] = [obj, (None, (b"rank1", 64)), (alloc_error, (b"rank2", 64))]
        else:  # local open error
            out[:] = [obj, None, open_error]

    monkeypatch.setattr(dist, "all_gather_object", gather)
    monkeypatch.setattr(dist, "barrier", lambda group=None: None)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    return peer_memory.PeerView(
        None, rank=0, npes=3, group="g", transport="fabric", fabric_nbytes=64
    )


def test_fabric_peer_view_maps_every_peer_and_close_unmaps_them(monkeypatch):
    fabric = _Fabric()
    view = _fabric_view(monkeypatch, fabric)
    assert view.addresses.tolist() == [0x1000, 0x2000, 0x3000]
    assert fabric.closed == []
    view.close()
    view.close()
    assert fabric.closed == [0x2000, 0x3000]  # the remote ones, once each


@pytest.mark.parametrize(
    "fail, peer, why, closed",
    [
        (
            {"fail_allocate": True},
            {},
            "allocation/export failed: rank 0: RuntimeError: out of fabric memory",
            [],
        ),
        (
            {},
            {"alloc_error": "OSError: no heap"},
            "allocation/export failed: rank 2: OSError: no heap",
            [],
        ),
        (
            {"fail_open": b"rank2"},
            {},
            "open failed: rank 0: RuntimeError: import refused",
            [0x2000],
        ),
        (
            {},
            {"open_error": "OSError: no route"},
            "open failed: rank 2: OSError: no route",
            [0x2000, 0x3000],
        ),
    ],
)
def test_a_fabric_failure_on_any_rank_refuses_and_unmaps(
    monkeypatch, fail, peer, why, closed
):
    fabric = _Fabric(**fail)
    with pytest.raises(MonoUnsupported) as refused:
        _fabric_view(monkeypatch, fabric, **peer)
    assert str(refused.value) == f"peer memory fabric {why}"
    assert fabric.closed == closed


# ====================================================================================================
# dispatch: the installed step, and the worker's NUMA-balancing opt-out
# ====================================================================================================


def test_install_wraps_opts_out_of_numa_and_installs_the_decode_round(monkeypatch):
    from atom.models.deepseek_v41.mono.gfx1250 import dispatch

    class Round:  # the real one's module imports Triton
        def __init__(self, hook, builder):
            self.hook, self.builder = hook, builder

    stub = types.ModuleType("atom.models.deepseek_v41.mono.gfx1250.round")
    stub.SingleStepRound = Round
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
    opted, rounds = [], []
    monkeypatch.setattr(dispatch, "opt_out_of_numa_balancing", opted.append)
    model = torch.nn.Linear(1, 1)
    builder = types.SimpleNamespace(
        single_step_planned=True,
        use_decode_round=rounds.append,
        engram=types.SimpleNamespace(host=types.SimpleNamespace(overlap=object())),
    )

    wrapped = dispatch.install_single_step(model, object(), None, builder)

    assert isinstance(wrapped, dispatch.SingleStepModel) and wrapped.model is model
    assert wrapped._builder is builder
    assert opted == ["gfx1250 single step"]
    (installed,) = rounds
    assert isinstance(installed, Round)
    assert installed.hook is wrapped and installed.builder is builder


@pytest.mark.parametrize(
    "engram",
    [None, types.SimpleNamespace(host=types.SimpleNamespace(overlap=None))],
)
def test_install_is_an_error_without_the_engram_staging(engram):
    """A rank that could not page-lock its tables: the step reads the staging's snapshot at its first decode."""
    from atom.models.deepseek_v41.mono.gfx1250 import dispatch

    builder = types.SimpleNamespace(single_step_planned=True, engram=engram)
    with pytest.raises(RuntimeError, match="no Engram staging.*ATOM_MONO_ENABLE=0"):
        dispatch.install_single_step(torch.nn.Linear(1, 1), object(), None, builder)


@pytest.mark.parametrize(
    "drafter, off, device, planned",
    [
        (None, True, None, True),
        # an armed lossless drafter: the launch drafts and verifies inside the kernel and publishes no q
        (types.SimpleNamespace(lossless=object()), True, None, False),
        (None, False, None, False),  # a host that is not xnack-off: no object runs
        (None, True, "device holds 192 of the step's 256 CTAs", False),
    ],
)
def test_the_verdict_takes_every_refusal_that_needs_no_cache(
    monkeypatch, drafter, off, device, planned
):
    from atom.models.deepseek_v41.mono import gfx1250

    monkeypatch.setattr(gfx1250, "enabled", lambda: True)
    monkeypatch.setattr(gfx1250, "config_refusal", lambda cfg, dims: None)
    monkeypatch.setattr(gfx1250.xnack, "xnack_off_codegen", lambda: off)
    manifest = types.SimpleNamespace(
        objects=[{"build_key": {"xnack_off_codegen": True}}]
    )
    monkeypatch.setattr(
        gfx1250.prebuilt_co, "load_manifest", lambda directory: manifest
    )
    parallel_state = types.ModuleType("aiter.dist.parallel_state")
    parallel_state.get_tp_group = lambda: types.SimpleNamespace(
        cpu_group=None, world_size=1
    )
    monkeypatch.setitem(sys.modules, parallel_state.__name__, parallel_state)
    asked = []
    monkeypatch.setattr(
        gfx1250, "step_objects_refusal", lambda *args: asked.append(args) or device
    )
    monkeypatch.setattr(
        gfx1250.torch.cuda, "get_device_properties", lambda index: "props"
    )
    monkeypatch.setattr(gfx1250.torch.cuda, "current_device", lambda: 0)
    config = types.SimpleNamespace(
        tensor_parallel_size=4, kv_cache_dtype="fp4", load_dummy=None
    )
    assert gfx1250.single_step_planned(config, drafter) is planned
    assert asked in ([], [(manifest, 4, True, "props")])


@pytest.mark.parametrize(
    "switch, load_dummy, why",
    [
        (None, None, None),
        ("ATOM_ENGRAM_UVA", None, "no Engram staging"),
        ("ATOM_ENGRAM_OVERLAP", None, "no Engram staging"),
        (None, "dummy", "dummy weights"),
    ],
)
def test_a_deployment_without_the_engram_staging_is_refused(
    monkeypatch, switch, load_dummy, why
):
    from atom.models.deepseek_v41.mono import gfx1250

    monkeypatch.setattr(gfx1250, "config_refusal", lambda cfg, dims: None)
    for name in ("ATOM_ENGRAM_UVA", "ATOM_ENGRAM_OVERLAP"):
        monkeypatch.setenv(name, "0" if name == switch else "1")
    refused = gfx1250.refusal(types.SimpleNamespace(load_dummy=load_dummy))
    assert refused is None if why is None else why in refused


@pytest.mark.parametrize(
    "switch, spans, refused",
    [("1", True, True), ("1", False, False), ("0", True, False)],
)
def test_over_nodes_the_lossless_switch_refuses_a_draft_that_did_not_arm(
    monkeypatch, switch, spans, refused
):
    """The workers' host memory follows the switch there (``config.keeps_gtt_over_nodes``): served, the step would run on
    userptr."""
    from atom.models.deepseek_v41.mono import gfx1250

    monkeypatch.setattr(gfx1250, "config_refusal", lambda cfg, dims: None)
    for name in ("ATOM_ENGRAM_UVA", "ATOM_ENGRAM_OVERLAP"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", switch)
    config = types.SimpleNamespace(load_dummy=None, is_multinode_tp=spans)
    why = gfx1250.refusal(config, types.SimpleNamespace(lossless=None))
    assert "lossless" in why if refused else why is None


@pytest.fixture
def numa(monkeypatch):
    """The opt-out on a balancing x86_64 host; ``run(policy)`` with the thread's memory policy, the syscalls recorded."""
    from atom.models.deepseek_v41.mono.gfx1250 import numa_opt_out

    host = types.SimpleNamespace(balancing="1\n", arch="x86_64", errno=0, calls=[])
    monkeypatch.setattr(numa_opt_out.platform, "machine", lambda: host.arch)
    monkeypatch.setattr(
        numa_opt_out,
        "open",
        lambda path: io.StringIO(host.balancing),
        raising=False,
    )
    monkeypatch.setattr(numa_opt_out.ctypes, "get_errno", lambda: host.errno)

    def run(policy=0):
        def syscall(nr, *args):
            host.calls.append(nr)
            if host.errno:
                return -1
            if nr == 239:  # get_mempolicy writes the mode through its first argument
                args[0]._obj.value = policy
            else:
                host.calls.append(args[0].value)
            return 0

        monkeypatch.setattr(
            numa_opt_out.ctypes,
            "CDLL",
            lambda *a, **k: types.SimpleNamespace(syscall=syscall),
        )
        return numa_opt_out.opt_out_of_numa_balancing("test")

    host.run = run
    return host


def test_numa_opt_out_sets_local_over_the_default_policy_only(numa):
    assert numa.run(policy=0) is True
    assert numa.calls == [239, 238, 4]  # get, set, MPOL_LOCAL
    numa.calls.clear()
    assert numa.run(policy=2) is False  # an operator's policy is kept
    assert numa.calls == [239]


@pytest.mark.parametrize("change", [{"balancing": "0\n"}, {"arch": "riscv64"}])
def test_numa_opt_out_is_a_no_op_without_balancing_or_on_another_arch(numa, change):
    vars(numa).update(change)
    assert numa.run() is False
    assert numa.calls == []


def test_numa_opt_out_refused_by_seccomp_only_warns(numa, caplog):
    numa.errno = 1
    with caplog.at_level("WARNING", logger="atom"):
        assert numa.run() is False
    assert "CAP_SYS_NICE" in caplog.text


# ====================================================================================================
# weights.draft: the LM head layouts
# ====================================================================================================


@pytest.fixture
def draft():
    # (its one import from ``planes``, whose chain needs aiter, is not used by the head layouts)
    planes = types.ModuleType("atom.models.deepseek_v41.mono.gfx1250.weights.planes")
    planes.checkpoint_weight = None
    name = "atom.models.deepseek_v41.mono.gfx1250.weights.draft"
    with mock.patch.dict(sys.modules, {planes.__name__: planes}):
        sys.modules.pop(name, None)
        yield importlib.import_module(name)


def _head_shard(v, h):
    """``[v][h]`` bf16 whose 32-column blocks span many binades, with the blocks a code or a clamp can get wrong."""
    g = torch.Generator().manual_seed(0)
    scale = 2.0 ** torch.randint(-12, 8, (v, h // 32), generator=g).float()
    w = torch.randn(v, h, generator=g) * scale.repeat_interleave(32, 1)
    w[3] = 0.0  # a zero row
    w[5, 0:32] = 1e-3
    w[5, 7] = -3e4  # one large value among small ones
    w[6, 32:64] = 0.0
    w[6, 40] = 448.0  # exactly the top of code 127
    w[6, 64:96] = -896.0  # exactly the top of code 128
    return w.bfloat16()


def _unpack_head(packed, v, h):
    """``_tile_head``'s docstring read back: the values ``[v][h]`` and each element's code."""
    tiles = packed.reshape(v // 16, h // 128, 2112)
    q = torch.zeros(v, h, dtype=torch.uint8)
    code = torch.zeros(v, h, dtype=torch.int32)
    for t in range(v // 16):
        for s in range(h // 128):
            b = tiles[t, s]
            for lane in range(32):
                for c in range(4):
                    col = s * 128 + lane // 16 * 16 + c * 32
                    at = lane * 64 + c * 16
                    q[t * 16 + lane % 16, col : col + 16] = b[at : at + 16]
            for row in range(16):
                for block in range(4):
                    col = s * 128 + block * 32
                    code[t * 16 + row, col : col + 32] = int(b[2048 + row * 4 + block])
    value = q.view(torch.float8_e4m3fn).float()
    return value * torch.exp2((code - 127).float()), code


def test_tile_head_dequantizes_to_the_head_within_e4m3_rounding(draft):
    v, h = 32, 256
    w = _head_shard(v, h)
    out = torch.full((v // 16, h // 128 * 2112), 0xAA, dtype=torch.uint8)
    packed = draft._tile_head(w, out=out)
    assert packed is out and torch.equal(packed, draft._tile_head(w))
    got, code = _unpack_head(packed, v, h)
    x = w.float()
    unit = torch.exp2((code - 127).float())
    # E4M3: half an ulp is |x| / 16 for normals, 2^-10 units below them
    assert ((got - x).abs() <= torch.maximum(x.abs() / 16, unit / 1024)).all()
    # the smallest code that holds its block: the scaled maximum is in (224, 448];
    # an all-zero block takes code 127
    amax = x.reshape(v, h // 32, 32).abs().amax(-1)
    block_code = code.reshape(v, h // 32, 32)[..., 0]
    top = amax / unit.reshape(v, h // 32, 32)[..., 0]
    assert ((top > 224) & (top <= 448))[amax > 0].all()
    assert (block_code[amax == 0] == 127).all()
    assert (got[3] == 0).all()
    assert got[5, 7] == pytest.approx(-3e4, rel=1 / 16)
    assert got[6, 40] == 448 and (got[6, 64:96] == -896).all()


def test_tile_head_past_one_tile_chunk(draft):
    v, h = 16 * 257, 128
    w = torch.randn(v, h, generator=torch.Generator().manual_seed(1)).bfloat16()
    assert torch.equal(draft._tile_head(w)[256:], draft._tile_head(w[256 * 16 :]))
    assert torch.equal(
        draft._tile_head_bf16(w)[256:], draft._tile_head_bf16(w[256 * 16 :])
    )


def test_tile_head_bf16_is_a_reshape_of_the_head(draft):
    v, h = 32, 64
    w = torch.arange(v * h).reshape(v, h).bfloat16()
    out = draft._tile_head_bf16(w)
    assert out.shape == (v // 16, h // 32, 2, 16, 16)
    for t, k, half in itertools.product(range(v // 16), range(h // 32), range(2)):
        col = k * 32 + half * 16
        assert torch.equal(out[t, k, half], w[t * 16 : t * 16 + 16, col : col + 16])


# ====================================================================================================
# runner: a stop is final
# ====================================================================================================

GFX1250 = "atom.models.deepseek_v41.mono.gfx1250"
GFX1250_DIR = os.path.join(os.path.dirname(__file__), "..", "..", *GFX1250.split("."))


def _load_by_path(name, filename):
    spec = importlib.util.spec_from_file_location(name, filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def runner_mod(monkeypatch):
    """``gfx1250/runner.py`` over stand-ins for every module that needs aiter, the manifest or a GPU."""

    def stub(name, **attrs):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    for name in ("aiter", "aiter.dist"):
        stub(name, __path__=[])
    stub(
        "aiter.dist.parallel_state",
        get_tensor_model_parallel_rank=None,
        get_tensor_model_parallel_world_size=None,
        get_tp_group=None,
    )
    stub("atom.model_engine.output_transfer", attach_host_mirror=None)
    stub(
        "atom.model_ops.engram.device.staging",
        EngramStagedRows=type("EngramStagedRows", (), {}),
        EngramStaging=None,
    )
    abi = stub(
        f"{GFX1250}.abi",
        TP=4,
        dims=types.SimpleNamespace(TP=4, SERVE_MAX_ROWS=96),
        device=types.SimpleNamespace(WMAP_OFF=8192, WMAP_BYTES=65536),
        K={"step": types.SimpleNamespace(IXR_BYTES=0)},
        recv_half=lambda: 0,
    )
    stub(
        GFX1250,
        __path__=[],
        abi=abi,
        buffers=stub(f"{GFX1250}.buffers"),
        xnack=stub(f"{GFX1250}.xnack"),
    )
    stub(
        f"{GFX1250}.config",
        MAX_REQUESTS=16,
        NDR=3,
        NL=40,
        ROWS_PER_REQ=6,
        SPEC_TOKENS=5,
    )
    stub(f"{GFX1250}.device_query", entry_symbol=None)
    stub(f"{GFX1250}.inputs", StepInputs=object, forced_acceptance_words=None)
    stub(f"{GFX1250}.tables", StepTables=None)
    stub("atom.mono.runtime.peer_memory", SymmetricPeerBuffer=None)
    stub(
        "atom.utils.forward_context",
        RoundService=types.SimpleNamespace(DEVICE="device"),
        get_forward_context=None,
    )
    monkeypatch.setitem(
        sys.modules,
        f"{GFX1250}.poll_watch",
        _load_by_path(
            f"{GFX1250}.poll_watch", os.path.join(GFX1250_DIR, "poll_watch.py")
        ),
    )
    mod = _load_by_path(
        "_gfx1250_runner_under_test", os.path.join(GFX1250_DIR, "runner.py")
    )
    monkeypatch.setattr(mod, "_stop_area_live", lambda runner: [0] * 18)
    monkeypatch.setattr(mod, "_poll_expiry_report", lambda *a, **k: None)
    return mod


class _LaunchStream:
    """The launches' stream: ``issued`` what was queued on it, ``idle`` set once it has run, ``drains`` the number of
    launches each drain's event was recorded behind."""

    def __init__(self):
        self.issued, self.drains, self.idle = [], [], threading.Event()
        self.draining = threading.Event()


def _stoppable_runner(mod, monkeypatch, stream):
    """A runner with what ``launch`` (TP4: deferred readout), ``launch_draft`` and ``_stop_run`` read."""

    class DrainEvent:
        def record(self, st=None):
            stream.drains.append(len(stream.issued))

        def query(self):
            stream.draining.set()
            return stream.idle.is_set()

    nothing = lambda *a, **k: None
    cuda = types.SimpleNamespace(
        is_current_stream_capturing=lambda: False,
        current_stream=lambda: stream,
        device=lambda *a: contextlib.nullcontext(),
        stream=lambda *a: contextlib.nullcontext(),
        Stream=lambda: types.SimpleNamespace(synchronize=nothing),
        Event=DrainEvent,
    )
    host_torch = types.SimpleNamespace(
        cuda=cuda,
        int32=torch.int32,
        tensor=lambda *a, **k: types.SimpleNamespace(pin_memory=nothing),
    )
    monkeypatch.setattr(mod, "torch", host_torch)

    class Stop:
        device = None

        def __getitem__(self, index):
            return types.SimpleNamespace(copy_=nothing)

    r = object.__new__(mod.SingleStepRunner)
    r.rank, r._stop, r._launch_stream = 0, Stop(), stream
    r._is_stopped, r._stopping_thread = False, None
    r._stop_claim, r._stop_drained = threading.Lock(), threading.Event()
    r._blocked_call, r._draft_pending, r._out_slot = (0.0, "", 0), None, 1
    r.verify_ready = types.SimpleNamespace(synchronize=nothing)
    r._prepare_before_wait = lambda *a: (None, None, "key")
    r._sampling_publish = r._device_inputs = r._wait_stop_ready = nothing
    r._fast, r._graphs, r._seen = {6: ("target", "draft")}, {}, {}
    r._eng_rows = r._eng_staged = None
    r._has_pending_advance = r._has_unread_timestamps = False
    r._ev_verify = types.SimpleNamespace(record=nothing)
    r._qrow_next = 0
    r._recent_launches, r._code_end_rows, r._num_rotation_changes = (), None, 0
    r._reported_hint_expiries = r._reported_tag_waits = r._reported_tag_checks = 0
    r._englook_set = False
    r._stop_host = torch.zeros(16, dtype=torch.int32)
    r._launch_args = lambda: ()
    r._call_launcher = lambda rows, part, fn, args: stream.issued.append(fn)
    return r


def _launch(runner):
    context = types.SimpleNamespace(
        attn_metadata=types.SimpleNamespace(served_by_round=None)
    )
    runner.launch(torch.zeros(6, dtype=torch.int32), context, batch=None)


class _EndsFuture(contextlib.AbstractContextManager):
    """Ends ``future`` with what the block raised, or None."""

    def __init__(self, future):
        self.future = future

    def __exit__(self, kind, raised, traceback):
        if raised is None:
            self.future.set_result(None)
        else:
            self.future.set_exception(raised)
        return True  # the future holds it


def _in_thread(call, *args):
    """``call(*args)`` started on its own daemon thread (a hung call never holds
    the process back, as an executor's worker would); the future ends with what
    it raised."""
    future = Future()

    def run():
        with _EndsFuture(future):
            call(*args)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, future


def test_a_launch_woken_by_the_watch_threads_stop_issues_nothing_and_waits(
    runner_mod, monkeypatch
):
    """TP4: the main thread waits for the previous launch, the watch thread stops and drains; the woken launch queues
    nothing and raises only once that drain is over."""
    stream = _LaunchStream()
    runner = _stoppable_runner(runner_mod, monkeypatch, stream)
    watch = []

    def wait_for_the_previous_launch():
        runner._blocked_call = (
            time.perf_counter() - 100,
            runner_mod._WATCHED_WAITS[0],
            6,
        )
        watch.append(_in_thread(runner._blocked_watch, 0.0))
        assert stream.draining.wait(5)  # the watch thread's drain has begun

    runner.verify_ready.synchronize = wait_for_the_previous_launch
    main, launched = _in_thread(_launch, runner)
    main.join(0.3)
    assert main.is_alive() and not launched.done()  # behind the first drain
    assert stream.issued == []
    stream.idle.set()
    main.join(5)
    watch[0][0].join(5)
    assert not main.is_alive() and watch[0][1].exception(0) is None
    assert "nothing more is launched" in str(launched.exception(0))
    assert stream.issued == [] and stream.drains == [0, 0]


def test_a_second_stop_waits_for_the_first_ones_drain(runner_mod, monkeypatch):
    """Two threads stop: the second drains nothing and does not return while the first one's drain is blocked, then
    drains once more behind it."""
    stream = _LaunchStream()
    runner = _stoppable_runner(runner_mod, monkeypatch, stream)
    first, first_done = _in_thread(runner._stop_run, "first")
    assert stream.draining.wait(5)
    second, second_done = _in_thread(runner._stop_run, "second")
    second.join(0.3)
    assert second.is_alive() and first.is_alive()
    assert stream.drains == [0]  # the first one's only
    stream.idle.set()
    for thread, done in ((first, first_done), (second, second_done)):
        thread.join(5)
        assert not thread.is_alive() and done.exception(0) is None
    assert stream.drains == [0, 0]


def test_a_stop_during_a_launch_is_drained_again_behind_what_it_queued(
    runner_mod, monkeypatch
):
    """The watch thread's stop lands after the launch passed its check: the deferred readout's own stop drains again,
    behind the launch just issued, and no draft follows."""
    stream = _LaunchStream()
    stream.idle.set()
    runner = _stoppable_runner(runner_mod, monkeypatch, stream)

    def issue(rows, part, fn, args):
        watch, stopped = _in_thread(runner._stop_run, "watch")
        watch.join(5)
        assert not watch.is_alive() and stopped.exception(0) is None
        stream.issued.append(fn)
        runner._stop_host[0] = 1  # the STOP the readout then sees

    runner._call_launcher = issue
    with pytest.raises(RuntimeError, match="a device poll timed out"):
        _launch(runner)
    assert stream.issued == ["target"] and stream.drains == [0, 1]
    assert runner._draft_pending is None


@pytest.mark.parametrize(
    "ticks, unread, later_step, raises",
    [
        (20 * 10**8, True, False, True),
        (20 * 10**8, True, True, False),
        (20 * 10**8, False, False, False),
        (4 * 10**5, True, False, False),
    ],
)
def test_ids_of_a_step_over_the_time_bound_are_not_handed_out(
    runner_mod, monkeypatch, ticks, unread, later_step, raises
):
    """A poll that timed out without a STOP is known by the step's GPU time only: checked at the hand-out too, once the
    stamps' own copy has landed, unless a later served step's launch has checked it (its own stamps are then the unread
    ones) or the stamps were read already.
    """
    stream = _LaunchStream()
    stream.idle.set()
    runner = _stoppable_runner(runner_mod, monkeypatch, stream)
    runner._guard = types.SimpleNamespace(
        handed_out=lambda deferred: None, pending=[0] if later_step else []
    )
    monkeypatch.setattr(runner_mod, "_sample_clock_offset", lambda *a: None)
    runner._timestamps_host = torch.tensor([100, 200, 300])
    runner._has_unread_timestamps = unread
    waits = []

    def stamps_land():
        waits.append(1)
        runner._timestamps_host[2] = 100 + ticks

    runner._wait_stop_ready = stamps_land
    if raises:
        with pytest.raises(RuntimeError, match="its outputs are invalid"):
            runner.settle_outputs(deferred=True)
        assert runner._is_stopped
    else:
        runner.settle_outputs(deferred=True)
        assert runner._has_unread_timestamps is later_step
    assert len(waits) == (unread and not later_step)


def test_a_capture_does_not_change_the_stream_a_stop_drains(runner_mod, monkeypatch):
    """The replay runs on the launches' stream, not on the one its graph was captured on."""
    runner = _stoppable_runner(runner_mod, monkeypatch, _LaunchStream())
    del runner._call_launcher  # the method itself
    launches_stream = runner._launch_stream
    runner_mod.torch.cuda.is_current_stream_capturing = lambda: True
    runner._first_launches = set()
    runner._call_launcher(6, 0, lambda *a: None, ("capture stream",))
    assert runner._launch_stream is launches_stream


def test_no_launch_and_no_draft_after_a_stop(runner_mod, monkeypatch):
    stream = _LaunchStream()
    stream.idle.set()
    runner = _stoppable_runner(runner_mod, monkeypatch, stream)
    runner._stop_run("test")
    runner._draft_pending = ("draft", (), 6)
    with pytest.raises(RuntimeError, match="nothing more is launched"):
        runner.launch_draft()
    with pytest.raises(RuntimeError, match="nothing more is launched"):
        _launch(runner)
    assert stream.issued == []


def test_a_stop_from_inside_its_own_stop_returns(runner_mod, monkeypatch):
    stream = _LaunchStream()
    stream.idle.set()
    runner = _stoppable_runner(runner_mod, monkeypatch, stream)

    def read(r):
        r._stop_run("from inside the stop")
        return [0] * 18

    monkeypatch.setattr(runner_mod, "_stop_area_live", read)
    thread, stopped = _in_thread(runner._stop_run, "test")
    thread.join(5)
    assert not thread.is_alive() and stopped.exception(0) is None
    assert stream.drains == [0]


@pytest.mark.parametrize("first_finishes", [False, True])
def test_a_second_stop_ends_the_process_rather_than_wait_or_tear_down(
    runner_mod, monkeypatch, first_finishes
):
    """The first stop never finishes, or what was queued since never drains: the process exits, bounded."""
    stream = _LaunchStream()
    runner = _stoppable_runner(runner_mod, monkeypatch, stream)
    runner._stopping_thread = -1  # another thread's stop
    if first_finishes:
        runner._stop_drained.set()
    monkeypatch.setattr(runner_mod, "STOP_DRAIN_S", 0.1)

    def leave(code):
        raise SystemExit(code)

    monkeypatch.setattr(runner_mod, "os", types.SimpleNamespace(_exit=leave))
    with pytest.raises(SystemExit):
        runner._stop_run("second")


# ====================================================================================================
# runner: the peer transport is the deployment's
# ====================================================================================================


@pytest.mark.parametrize("multinode, transport", [(False, "ipc"), (True, "fabric")])
def test_the_runner_maps_its_peers_by_the_deployment(
    runner_mod, monkeypatch, multinode, transport
):
    """``SingleStepRunner.__init__`` over stand-ins, up to the peer buffer it makes."""

    class Mapped(Exception):
        pass

    device = mock.MagicMock()
    device.zeros.return_value.numel.return_value = 0
    peer = mock.Mock(side_effect=Mapped)
    for name, value in {
        "torch": device,
        "abi": mock.MagicMock(K={"attention": types.SimpleNamespace(KG_RING=1)}),
        "buffers": types.SimpleNamespace(
            T_MAX=12,
            check_catalog=lambda k: [],
            scratch_bytes=lambda layers: {"outh": 0},
        ),
        "prebuilt_co": mock.Mock(),
        "xnack": mock.Mock(),
        "get_tensor_model_parallel_world_size": lambda: runner_mod.TP,
        "get_tensor_model_parallel_rank": lambda: 0,
        "get_tp_group": mock.Mock(),
        "forced_acceptance_words": lambda rates: None,
        "SymmetricPeerBuffer": peer,
    }.items():
        monkeypatch.setattr(runner_mod, name, value)
    cache = mock.Mock()
    cache.geometry = types.SimpleNamespace(index_fp4=False, kv_dtype="bf16")
    cache.geometry.window = lambda layer, pages: types.SimpleNamespace(ring_slots=1)
    atom_config = types.SimpleNamespace(
        is_multinode_tp=multinode, speculative_config=None
    )
    with pytest.raises(Mapped):
        runner_mod.SingleStepRunner(None, None, atom_config, cache)
    assert peer.call_args.kwargs["transport"] == transport


def test_a_peer_view_takes_a_named_transport_only():
    from atom.mono.runtime import peer_memory

    with (
        mock.patch.object(peer_memory, "torch"),
        pytest.raises(ValueError, match="'ipc' or 'fabric'"),
    ):
        peer_memory.PeerView(None, transport=None)


# ====================================================================================================
# poll_watch: the token ids of a step whose STOP word is set are never handed out
# ====================================================================================================


class _SlotEvent:
    """A CUDA event stand-in that counts its waits."""

    def __init__(self):
        self.waits = 0

    def record(self):
        pass

    def synchronize(self):
        self.waits += 1


def _stop_words(generation=0, rank=0, site=0):
    """The STOP area (int32 [16]): [0] the STOP word, [4 + rank] the site + 1 that rank stopped at."""
    words = torch.zeros(16, dtype=torch.int32)
    words[0] = generation
    if generation:
        words[4 + rank] = site + 1
    return words


@pytest.fixture
def poll_watch():
    return _load_by_path(
        "_gfx1250_poll_watch_under_test", os.path.join(GFX1250_DIR, "poll_watch.py")
    )


def _guard(poll_watch, num_slots=4, tp_size=4):
    slots = [
        (torch.zeros(16, dtype=torch.int32), _SlotEvent()) for _ in range(num_slots)
    ]
    return poll_watch.OutputGuard(2, tp_size, slots)


@pytest.mark.parametrize("tp_size", [4, 8])
def test_the_timeout_names_the_site_of_every_tp_rank(poll_watch, tp_size):
    guard = _guard(poll_watch, tp_size=tp_size)
    words = _stop_words(3, rank=tp_size - 1, site=9)
    words[4] = 2  # rank 0 stopped at site 1
    guard.start(words)
    with pytest.raises(poll_watch.StepTimeout, match=f"0: 1, {tp_size - 1}: 9" + r"\}"):
        guard.handed_out(deferred=False)


@pytest.mark.parametrize("next_served", [False, True])
def test_a_deferred_step_that_timed_out_raises_at_the_hand_out_of_its_ids(
    poll_watch, next_served
):
    guard = _guard(poll_watch)
    guard.handed_out(deferred=True)  # forward 0: nothing handed out yet
    guard.start(_stop_words(3, rank=1, site=6))  # forward 1 timed out a poll
    guard.handed_out(deferred=True)  # forward 1 hands out forward 0's ids
    if next_served:  # a clean forward 2 does not mask forward 1's reading
        guard.start(_stop_words())
    with pytest.raises(poll_watch.StepTimeout, match="generation 0x3, rank 2.*1: 6"):
        guard.handed_out(deferred=True)  # forward 1's ids


def test_without_deferral_the_step_that_just_ran_is_settled_at_its_hand_out(
    poll_watch,
):
    guard = _guard(poll_watch)
    guard.start(_stop_words(3))
    with pytest.raises(poll_watch.StepTimeout):
        guard.handed_out(deferred=False)


def test_a_full_ring_settles_its_oldest_reading(poll_watch):
    guard = _guard(poll_watch, num_slots=2)
    events = [event for _, event in guard.free]
    for _ in range(3):
        guard.start(_stop_words())  # the third finds no free slot
    assert [event.waits for event in events] == [1, 0]
    assert len(guard.pending) == 2

    guard = _guard(poll_watch, num_slots=1)
    guard.start(_stop_words(3))
    with pytest.raises(poll_watch.StepTimeout):
        guard.start(_stop_words())


def test_a_clean_run_never_raises_and_no_reading_is_waited_for_early(poll_watch):
    guard = _guard(poll_watch)
    events = [event for _, event in guard.free]
    for _ in range(6):
        guard.start(_stop_words())
        guard.handed_out(deferred=True)
    # a step's reading is waited for at the hand-out after its own: the newest one is still pending
    assert len(guard.pending) == 1
    assert sum(event.waits for event in events) == 5
