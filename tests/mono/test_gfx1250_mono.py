# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The gfx1250 DeepSeek-V4.1 single-launch step shipped as prebuilt code objects, on the CPU.

- the prebuilt loader (``atom/mono/runtime/prebuilt_co.py``): manifest and object checks, build-key lookup, refusals;
- ``gfx1250/abi.py``: the layout constants read through the loader, and its refusals;
- the rank-runtime object set: one object serves every rank, per-width / per-KV-format lookup;
- ``gfx1250/config.py``: the KV / index format-pair and TP refusals;
- ``hip_fabric``: the peer transport choice (one host IPC, several hosts fabric handles) and fabric-handle support;
- the xnack-off code-generation choice (needs torch; skipped without it).

FlyDSL, aiter and the GPU are stubbed or not needed: modules are loaded by path where their package chain needs the full runtime.
"""

import hashlib
import importlib
import importlib.util
import json
import os
import sys
import types
from types import SimpleNamespace
from unittest import mock

import pytest

from atom.mono.runtime import hip_fabric as hf
from atom.mono.runtime import prebuilt_co
from atom.mono.runtime.consensus import MonoUnsupported


def _has_gpu() -> bool:
    """A GPU the stack can open (these tests import kernels that need a device driver)."""
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


needs_gpu = pytest.mark.skipif(not _has_gpu(), reason="needs a GPU (Triton/aiter kernels)")

ENV = "LLVM_GFX1250_ANY_XNACK_CODEGEN"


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


# tests that import the real stack (aiter, the gfx1250 modules) take one of these: aiter probes flydsl, so it must not be a stand-in
REAL_STACK = ("host", "xnack", "real_stack")


@pytest.fixture
def real_stack():
    pytest.importorskip("torch")


@pytest.fixture(autouse=True)
def fake_flydsl(request, monkeypatch):
    prebuilt_co._CACHE.clear()
    loaded = []
    if any(name in request.fixturenames for name in REAL_STACK):
        return loaded
    compiler = types.SimpleNamespace(
        load_module=lambda p: loaded.append(p) or ("module", p)
    )
    monkeypatch.setitem(
        sys.modules,
        "flydsl",
        types.SimpleNamespace(__version__="9.9", compiler=compiler),
    )
    monkeypatch.setitem(sys.modules, "flydsl.compiler", compiler)
    return loaded


# ====================================================================================================
# prebuilt loader (atom/mono/runtime/prebuilt_co.py, schema 4)
# ====================================================================================================


LDR_OBJ = b"object bytes"


LDR_KEY = {"tp": 4, "TR": 6, "rank": 0, "part": "target"}


def _entry(name="a", build_key=None, obj=LDR_OBJ, **over):
    """An object's entry as the exporter writes it, less what ``_ldr_write`` fills in (file, sizes, schema, toolchain, abi);
    ``over`` replaces a field, ``None`` removes it."""
    bk = dict(LDR_KEY if build_key is None else build_key)
    ent = {"name": name, "build_key": bk, "gate": {"build_gate": "pass"}, "_obj": obj}
    ent.update(over)
    return ent


def _ldr_put(dest, ent, index_tp=4):
    """Write ``ent``'s ``.o`` and ``.json`` into ``dest``."""
    ent = dict(ent)
    obj = ent.pop("_obj")
    bk = ent.get("build_key")
    stem = (
        f"{ent['name']}_{prebuilt_co.spec_digest(bk) if isinstance(bk, dict) else 'x'}"
    )
    fill = {
        "schema": 4,
        "kind": "atom-gfx1250-co-object",
        "spec_digest": stem[-10:],
        "file": stem + ".o",
        "o_bytes": len(obj),
        "o_sha256": hashlib.sha256(obj).hexdigest(),
        "toolchain": {"flydsl_version": "9.9"},
        "target": {"arch": "gfx1250"},
        "abi": {"tp": bk.get("tp", index_tp) if isinstance(bk, dict) else index_tp},
    }
    for k, v in fill.items():
        ent.setdefault(k, v)
    ent = {k: v for k, v in ent.items() if v is not None}
    (dest / (stem + ".o")).write_bytes(obj)
    (dest / (stem + ".json")).write_text(json.dumps(ent))
    return stem


def _ldr_write(tmp_path, objects=None, **over):
    """A schema 4 prebuilt directory in tmp_path with ``objects`` (entries, default one). ``over`` replaces index fields."""
    objects = [_entry()] if objects is None else objects
    tmp_path.mkdir(exist_ok=True)
    for o in objects:
        _ldr_put(tmp_path, o)
    idx = {
        "schema": 4,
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


def _tp_manifest(tmp_path, tps, block_tps=None, by_tp=True):
    """A manifest with one step object a TP in ``tps`` and an abi block a TP in ``block_tps`` (default: ``tps``)."""
    block_tps = tps if block_tps is None else block_tps
    objs = [_entry(f"o{t}", {**LDR_KEY, "tp": t}) for t in tps]
    objs.append(
        _entry("prep", {"part": "prep", "prep_key": "k"})
    )  # (a prep object has no tp)
    blocks = {str(t): {"tp": t, "dims": {"TP": t}} for t in block_tps}
    ac = {"by_tp": blocks} if by_tp else blocks[str(block_tps[0])]
    return _manifest(tmp_path, objects=objs, abi_constants=ac)


def test_single_block_serves_its_tp_only(tmp_path):
    man = _tp_manifest(tmp_path, [4], by_tp=False)
    assert man.tps() == [4]
    assert man.has_tp(4) and not man.has_tp(8)
    assert man.abi_block(4) == {"tp": 4, "dims": {"TP": 4}}
    assert man.abi_block(8) is None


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


def _prep(name, tp=None, key="k"):
    bk = {"part": "prep", "prep_key": key, "xnack_off_codegen": True}
    if tp is not None:
        bk["tp"] = tp
    return _entry(name, bk)


def test_prep_scope_without_tp_on_prep_objects(tmp_path):
    man = _manifest(tmp_path, objects=[_entry(), _prep("p")])
    assert man.prep_scope(4) == {}
    assert man.find(part="prep", prep_key="k", **man.prep_scope(4))["name"] == "p"


def test_prep_objects_are_found_per_tp(tmp_path):
    man = _manifest(
        tmp_path,
        objects=[_entry(), _prep("p4", 4), _prep("p8", 8), _prep("q8", 8, "q")],
    )
    assert man.prep_scope(8) == {"tp": 8}
    assert man.find(part="prep", prep_key="k", **man.prep_scope(8))["name"] == "p8"
    assert man.find(part="prep", prep_key="k", **man.prep_scope(4))["name"] == "p4"
    with pytest.raises(MonoUnsupported):  # the TP4 prep set has no "q"
        man.find(part="prep", prep_key="q", **man.prep_scope(4))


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
        ({"toolchain": {"flydsl_version": "1.0"}}, "flydsl"),
        ({"toolchain": {}}, "flydsl"),
        ({"target": {"arch": "gfx950"}}, "gfx950"),
        ({"target": {}}, "built for"),
    ],
)
def test_manifest_mismatch_refused(tmp_path, over, match):
    with pytest.raises(MonoUnsupported, match=match):
        _manifest(tmp_path, **over)


def test_flydsl_absent_refused(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "flydsl", None)
    with pytest.raises(MonoUnsupported, match="flydsl"):
        _manifest(tmp_path)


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


@pytest.mark.parametrize(
    "gate", [{"build_gate": "scratch"}, {"build_gate": "fail"}, {}, None]
)
def test_gate_refused(tmp_path, gate):
    man = _manifest(tmp_path)
    ent = _entry()
    ent["gate"] = gate
    with pytest.raises(MonoUnsupported, match="build gate"):
        man.gate(ent)


def test_gate_missing_refused(tmp_path):
    man = _manifest(tmp_path)
    ent = _entry()
    del ent["gate"]
    with pytest.raises(MonoUnsupported, match="build gate"):
        man.gate(ent)


def test_gate_pass(tmp_path):
    man = _manifest(tmp_path)
    man.gate(man.find(**LDR_KEY))


def _path(man):
    return os.path.join(man.object_dir(), man.find(**LDR_KEY)["file"])


def test_load_ok(tmp_path, fake_flydsl):
    man = _manifest(tmp_path)
    assert man.load(man.find(**LDR_KEY)) == ("module", _path(man))
    assert fake_flydsl == [_path(man)]


def test_load_missing_object_refused(tmp_path, fake_flydsl):
    man = _manifest(tmp_path)
    os.remove(_path(man))
    with pytest.raises(MonoUnsupported, match="missing"):
        man.load(man.find(**LDR_KEY))
    assert not fake_flydsl


def test_load_digest_mismatch_refused(tmp_path, fake_flydsl):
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
    assert not fake_flydsl


def test_load_abi_block_missing_refused(tmp_path, fake_flydsl):
    # the entry's abi reference (TP 8) is not in the index's abi_constants
    man = _manifest(tmp_path, objects=[_entry("a", {**LDR_KEY, "tp": 8})])
    with pytest.raises(MonoUnsupported, match="abi block for TP 8"):
        man.load(man.find(**{**LDR_KEY, "tp": 8}))
    assert not fake_flydsl


def test_load_failure_refused(tmp_path, monkeypatch):
    def boom(path):
        raise RuntimeError("bad triple")

    monkeypatch.setattr(sys.modules["flydsl.compiler"], "load_module", boom)
    man = _manifest(tmp_path)
    with pytest.raises(MonoUnsupported, match="load failed: RuntimeError: bad triple"):
        man.load(man.find(**LDR_KEY))


def test_source_present(monkeypatch):
    assert prebuilt_co.source_present("json")
    assert not prebuilt_co.source_present("no_such_pkg_1217")
    assert not prebuilt_co.source_present("no_such_pkg_1217.sub")
    assert not prebuilt_co.source_present("")


def _stems(d):
    return sorted(os.path.splitext(f)[0] for f in os.listdir(d) if f.endswith(".o"))


def test_names_are_prefix_and_build_key_digest(tmp_path):
    man = _manifest(tmp_path)
    ent = man.find(**LDR_KEY)
    digest = prebuilt_co.spec_digest(LDR_KEY)
    assert len(digest) == 10 and ent["file"] == f"a_{digest}.o"
    assert os.path.isfile(tmp_path / f"a_{digest}.json")
    # the digest is of the canonical JSON: key order does not matter
    assert prebuilt_co.spec_digest(dict(reversed(list(LDR_KEY.items())))) == digest


def test_index_lists_no_objects_and_finds_by_scan(tmp_path):
    objs = [_entry(f"o{i}", {**LDR_KEY, "rank": i}) for i in range(3)]
    man = _manifest(tmp_path, objects=objs)
    assert "objects" not in man.data and man.data["count"] == 3
    assert sorted(o["name"] for o in man.objects) == ["o0", "o1", "o2"]


def test_load_reads_in_place_without_unpack_or_cache(tmp_path, fake_flydsl):
    d = _ldr_write(tmp_path)
    before = sorted(os.listdir(d))
    man = prebuilt_co.load_manifest(d)
    ent = man.find(**LDR_KEY)
    man.gate(ent)
    man.load(ent)
    assert sorted(os.listdir(d)) == before  # nothing written
    assert fake_flydsl == [os.path.join(d, ent["file"])]


def test_object_without_its_json_refused(tmp_path):
    d = _ldr_write(tmp_path)
    (tmp_path / "stray_0123456789.o").write_bytes(b"x")
    with pytest.raises(MonoUnsupported, match="pair"):
        prebuilt_co.load_manifest(d)


def test_json_without_its_object_refused(tmp_path):
    d = _ldr_write(tmp_path)
    os.remove(tmp_path / (_stems(d)[0] + ".o"))
    with pytest.raises(MonoUnsupported, match="pair"):
        prebuilt_co.load_manifest(d)


def test_count_mismatch_refused(tmp_path):
    with pytest.raises(MonoUnsupported, match="counts 5"):
        _manifest(tmp_path, count=5)


def test_object_size_differs_from_its_json_refused(tmp_path):
    d = _ldr_write(tmp_path)
    (tmp_path / (_stems(d)[0] + ".o")).write_bytes(LDR_OBJ + b"!")
    with pytest.raises(MonoUnsupported, match="size differs"):
        prebuilt_co.load_manifest(d)


@pytest.mark.parametrize(
    "over, match",
    [
        ({"schema": 3}, "schema 4"),
        ({"kind": "other"}, "schema 4"),
        ({"name": "b"}, "file name"),  # name no longer gives the file name
        (
            {"build_key": {**LDR_KEY, "TR": 7}},
            "file name",
        ),  # build key edited, digest stale
        ({"file": "other.o"}, "file name"),
        ({"o_sha256": None}, "o_sha256"),
        ({"o_bytes": None}, "o_sha256"),
        ({"toolchain": {"flydsl_version": "1.0"}}, "flydsl"),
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
        schema=4,
        kind="atom-gfx1250-co-object",
        file=stem + ".o",
        o_bytes=len(LDR_OBJ),
        o_sha256=hashlib.sha256(LDR_OBJ).hexdigest(),
        toolchain={"flydsl_version": "9.9"},
        target={"arch": "gfx1250"},
        abi={"tp": 4},
    )
    ent.update(over)
    ent = {k: v for k, v in ent.items() if v is not None}
    d = _ldr_write(tmp_path, objects=[])
    (tmp_path / (stem + ".o")).write_bytes(LDR_OBJ)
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
    man.gate(ent)
    man.load(ent)
    prebuilt_co.source_present("json")
    assert seen == []


def test_shipped_directory_is_consistent():
    # the directory this package ships (real files, no flydsl): every .o / .json pair, digests, sha256 and sizes agree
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
    assert idx["schema"] == 4 and len(stems) == idx["count"] > 0
    # nothing of the private tree and no exporter error string in the shipped index
    assert not {"private_commit", "tree"} & set(idx.get("source", {}))
    assert not any(str(v).startswith("?") for v in idx["toolchain"].values())
    assert "YF_" not in json.dumps(idx) and "plan_key" not in json.dumps(idx)
    for stem in stems:
        with open(os.path.join(here, stem + ".json")) as f:
            ent = json.load(f)
        o = os.path.join(here, stem + ".o")
        assert "plan_key" not in ent["build_key"] and "YF_" not in json.dumps(ent)
        assert stem == f"{ent['name']}_{prebuilt_co.spec_digest(ent['build_key'])}"
        assert ent["file"] == stem + ".o" and os.path.getsize(o) == ent["o_bytes"]
        assert prebuilt_co._digest(o, "sha256") == ent["o_sha256"]
        assert str(ent["abi"]["tp"]) in idx["abi_constants"]["by_tp"]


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
        "step": {"STOP_OFF": 128, "plog_extra_by_rows": {"6": 3, "12": 5}},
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
    # one step object a TP in ``tps`` (default: the TP of a single block, else none), in the shipped layout (schema 4)
    tps = [block["tp"]] if tps is None and block and "tp" in block else (tps or [])
    obj = b"object"
    for t in tps:
        bk = {"tp": t}
        stem = f"o{t}_{prebuilt_co.spec_digest(bk)}"
        (tmp_path / (stem + ".o")).write_bytes(obj)
        (tmp_path / (stem + ".json")).write_text(
            json.dumps(
                {
                    "schema": 4,
                    "kind": "atom-gfx1250-co-object",
                    "name": f"o{t}",
                    "file": stem + ".o",
                    "o_bytes": len(obj),
                    "o_sha256": hashlib.sha256(obj).hexdigest(),
                    "toolchain": {"flydsl_version": "9.9"},
                    "target": {"arch": "gfx1250"},
                    "abi": {"tp": t},
                    "build_key": bk,
                }
            )
        )
    index = {
        "schema": 4,
        "kind": "atom-gfx1250-co",
        "count": len(tps),
        "toolchain": {"flydsl_version": "9.9"},
        "target": {"arch": "gfx1250"},
    }
    if block is not None:
        index["abi_constants"] = block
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
    assert abi.WP.SW == 2
    assert abi.K["tail"].TAIL_N == 9
    assert abi.recv_half() == 4096
    assert abi.K["tail"] is abi.K["tail"]


def test_step_derived_forms(abi):
    step = abi.K["step"]
    assert step.stop_off() == 128 and step.stop_off(6) == 128
    assert step.plog_extra(12) == 5 and step.plog_extra("6") == 3
    assert step.IXR_OFF is None
    with pytest.raises(MonoUnsupported, match="plog_extra_by_rows"):
        step.plog_extra(7)
    # past the widest listed width (a TP8 table lists only 6 rows): its entry
    assert step.plog_extra(96) == 5


def test_step_plog_extra_single_width(tmp_path, monkeypatch):
    block = json.loads(json.dumps(ABI_BLOCK))
    block["kernels"]["step"]["plog_extra_by_rows"] = {"6": 3}
    step = _load(tmp_path, monkeypatch, block).K["step"]
    assert step.plog_extra(6) == 3 and step.plog_extra(48) == 3


def test_step_ixr_off_present(tmp_path, monkeypatch):
    block = json.loads(json.dumps(ABI_BLOCK))
    block["kernels"]["step"]["IXR_OFF"] = 17
    assert _load(tmp_path, monkeypatch, block).K["step"].IXR_OFF == 17


def test_missing_constant_refused(abi):
    with pytest.raises(MonoUnsupported, match=r"dims\.MISSING is not in the manifest"):
        _ = abi.dims.MISSING
    with pytest.raises(MonoUnsupported, match=r"kernels\.tail\.NOPE"):
        _ = abi.K["tail"].NOPE
    with pytest.raises(MonoUnsupported, match=r"plan\.NOPE"):
        _ = abi.WP.NOPE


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
    (dest / (stem + ".o")).write_bytes(obj)
    ent = {
        "schema": 4,
        "kind": "atom-gfx1250-co-object",
        "name": name,
        "file": stem + ".o",
        "o_bytes": len(obj),
        "o_sha256": hashlib.sha256(obj).hexdigest(),
        "toolchain": {"flydsl_version": "9.9"},
        "target": {"arch": "gfx1250"},
        "abi": {"tp": bk["tp"]},
        "build_key": bk,
        "gate": {"build_gate": "pass"},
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
        "schema": 4,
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


def test_format_widths_absent_means_every_width(tmp_path, monkeypatch):
    d = _rr_write(tmp_path, _rankrt_objects(), _blocks_wbf(None))
    assert _rr_abi(monkeypatch, 4, d).format_widths(False) is None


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
    )
    stub(
        "atom.mono.runtime.deployment",
        common_refusals=lambda *a, **k: [],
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


# ====================================================================================================
# hip_fabric: transport choice and fabric-handle support
# ====================================================================================================


def _group(hosts):
    """Fake group: every rank's gathered host id is the matching entry of ``hosts``."""

    def gather(out, obj, group=None):
        out[:] = hosts

    return gather


def test_one_host_many_visible_devices_is_ipc():
    assert hf.probe_transport(4, "g", gather=_group(["h0"] * 4)) == "ipc"


def test_one_host_one_visible_device_per_rank_is_ipc():
    # per-rank CUDA_VISIBLE_DEVICES: device_count()==1 on every rank, same host (the old heuristic chose fabric)
    assert hf.probe_transport(8, "g", gather=_group(["h0"] * 8)) == "ipc"


def test_two_hosts_is_fabric():
    assert (
        hf.probe_transport(8, "g", gather=_group(["h0"] * 4 + ["h1"] * 4)) == "fabric"
    )


def test_explicit_overrides_and_skips_gather():
    def boom(*a, **k):
        raise AssertionError("no collective with an explicit transport")

    assert hf.probe_transport(8, "g", "ipc", gather=boom) == "ipc"
    assert hf.probe_transport(2, "g", "fabric", gather=boom) == "fabric"
    assert hf.probe_transport(1, None, gather=boom) == "ipc"
    with pytest.raises(ValueError):
        hf.choose_transport(["h0"], "rdma")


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


# ====================================================================================================
# xnack-off code generation
# ====================================================================================================


@pytest.fixture
def xnack():
    pytest.importorskip("torch")
    return pytest.importorskip("atom.models.deepseek_v41.mono.gfx1250.xnack")


@pytest.fixture
def device(monkeypatch, xnack):
    torch = pytest.importorskip("torch")

    def set_arch(arch="gfx1250"):
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda i: SimpleNamespace(gcnArchName=arch),
        )

    monkeypatch.delenv(ENV, raising=False)
    set_arch()
    return set_arch


def _param(monkeypatch, tmp_path, text, xnack):
    p = tmp_path / (
        "noretry" if text is not None else "absent"
    )  # None: the file does not exist
    if text is not None:
        p.write_text(text)
    monkeypatch.setattr(xnack, "NORETRY_PARAM", str(p))


@pytest.mark.parametrize(
    "text, off",
    [
        ("-1\n", True),
        ("1\n", True),
        ("0\n", False),
        ("garbage\n", False),
        ("", False),
        (None, False),
    ],
)
def test_xnack_off_follows_the_noretry_parameter(
    monkeypatch, tmp_path, device, xnack, text, off
):
    _param(monkeypatch, tmp_path, text, xnack)
    assert xnack.xnack_off_codegen() is off


def test_an_xnack_plus_device_keeps_the_default_codegen(
    monkeypatch, tmp_path, device, xnack
):
    device("gfx1250:xnack+")
    _param(monkeypatch, tmp_path, "-1\n", xnack)
    assert xnack.xnack_off_codegen() is False


def test_a_stale_setting_is_cleared_where_the_driver_retries(
    monkeypatch, tmp_path, device, xnack
):
    _param(monkeypatch, tmp_path, "0\n", xnack)
    assert xnack.xnack_off_codegen() is False


def test_codegen_sets_the_variable_only_around_the_builds(monkeypatch, xnack):
    monkeypatch.delenv(ENV, raising=False)
    with xnack.codegen(True):
        assert os.environ[ENV] == "0"
    assert ENV not in os.environ
    monkeypatch.setenv(ENV, "0")  # a stale setting is cleared inside, restored after
    with xnack.codegen(False):
        assert ENV not in os.environ
    assert os.environ[ENV] == "0"


def test_noretry_parameter_reader(monkeypatch, tmp_path, xnack):
    _param(monkeypatch, tmp_path, " -1 \n", xnack)
    assert xnack._amdgpu_noretry() == -1
    _param(monkeypatch, tmp_path, None, xnack)
    assert xnack._amdgpu_noretry() is None


def test_tp_follows_the_serving_config_set_in_atom(real_stack):
    import atom.config as atom_config_mod

    abi_name = "atom.models.deepseek_v41.mono.gfx1250.abi"
    saved = atom_config_mod._current_atom_config
    try:
        for tp in (4, 8):
            atom_config_mod.set_current_atom_config(
                SimpleNamespace(tensor_parallel_size=tp)
            )
            assert importlib.reload(importlib.import_module(abi_name)).TP == tp
        atom_config_mod._current_atom_config = None
        assert importlib.reload(importlib.import_module(abi_name)).TP == 4
    finally:
        atom_config_mod._current_atom_config = saved
        importlib.reload(importlib.import_module(abi_name))


@needs_gpu
def test_group32_unaligned_n_is_zero_padded_and_sliced(monkeypatch, real_stack):
    """A preshuffled 32x32 group32 FP8 weight whose N the GEMM cannot tile (gfx1250: N % 128, V4.1-Flash's shared gate_up at
    TP8: 576) runs padded with zero rows and returns the real N columns; a weight the GEMM tiles is passed as it is.
    """
    torch = pytest.importorskip("torch")
    blockscale = pytest.importorskip("atom.model_ops.blockscale")
    k = 256

    def call(n, align, group_rows=32, preshuffled=True, batched=False):
        seen = {}

        def run(x, w, xs, ws, dtype, isBpreshuffled, split_k):
            seen.update(w=w, ws=ws)
            return (
                torch.arange(x.shape[0] * w.shape[0], dtype=torch.float32)
                .view(x.shape[0], w.shape[0])
                .to(dtype)
            )

        monkeypatch.setattr(blockscale, "_aiter_fp8_gemm", run)
        monkeypatch.setattr(blockscale, "_preshuffled_n_align", lambda: align)
        w8 = torch.randint(1, 120, (n, k), dtype=torch.uint8)
        ws = torch.randint(
            100, 130, (-(-n // group_rows), k // 32), dtype=torch.uint8
        ).view(torch.float8_e8m0fnu)
        x = torch.zeros((2, 3, k) if batched else (3, k), dtype=torch.float8_e4m3fn)
        xs = torch.zeros(x.shape[:-1] + (k // 32,), dtype=torch.float8_e8m0fnu)
        y = blockscale.native_quant_linear(
            x,
            w8.view(torch.float8_e4m3fn),
            ws,
            x_scale=xs,
            weight_group_rows=group_rows,
            weight_preshuffled=preshuffled,
        )
        return y, seen, w8, ws

    for batched in (False, True):
        y, seen, w8, ws = call(576, 128, batched=batched)
        assert seen["w"].shape == (640, k) and seen["ws"].shape == (20, k // 32)
        assert torch.equal(seen["w"].view(torch.uint8)[:576], w8)
        assert not seen["w"].view(torch.uint8)[576:].any()
        assert torch.equal(seen["ws"].view(torch.uint8)[:18], ws.view(torch.uint8))
        assert not seen["ws"].view(torch.uint8)[18:].any()
        assert y.shape[-1] == 576 and y.is_contiguous()
        rows = y.numel() // 576
        ref = torch.arange(rows * 640, dtype=torch.float32).view(rows, 640)[:, :576]
        assert torch.equal(y.reshape(rows, 576).float(), ref.to(torch.bfloat16).float())
    for n, align, group_rows, preshuffled in (
        (1152, 128, 32, True),
        (576, 1, 32, True),
        (576, 128, 1, True),
        (576, 128, 32, False),
    ):
        y, seen, _, _ = call(n, align, group_rows, preshuffled)
        assert seen["w"].shape == (n, k) and y.shape == (3, n)


# ====================================================================================================
# host side of the single-launch step: deployment gate, device admission, dispatch routing, round, sampling columns
# (needs torch; the modules are imported inside the `host` fixture)
# ====================================================================================================


def _atom_config(**overrides):
    fields = {
        "tensor_parallel_size": 4,
        "enable_expert_parallel": False,
        "enable_dp_attention": False,
        "parallel_config": SimpleNamespace(data_parallel_size=1),
        "pipeline_parallel_size": 1,
        "decode_context_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "is_multinode_tp": False,
        "enable_tbo": False,
        "enable_tbo_decode": False,
        "compilation_config": SimpleNamespace(level=0),
        "kv_cache_dtype": "fp4",
        "index_cache_dtype": "fp4",
        "index_cache_layout": "natural",
        "speculative_config": SimpleNamespace(
            method="dspark", num_speculative_tokens=5
        ),
        "dspark": SimpleNamespace(confidence_schedule=False, ragged=False),
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


@pytest.fixture
def host(monkeypatch):
    torch = pytest.importorskip("torch")
    from torch import nn

    from atom.models.deepseek_v41.mono import gfx1250
    from atom.models.deepseek_v41.mono.gfx1250 import config, dispatch
    from atom.models.deepseek_v41.mono.gfx1250 import device_query as gate_query
    from atom.models.deepseek_v41.mono.kernels.dims import Dims
    from atom.mono.runtime import deployment

    real_device_refusal = config.device_refusal
    # the deployment tests must not depend on the GPU they run on: the device gate stands down
    monkeypatch.setattr(deployment, "_gfx", lambda: "gfx1250")
    monkeypatch.setattr(deployment, "is_vllm", lambda: False)
    monkeypatch.setattr(deployment, "is_sglang", lambda: False)
    monkeypatch.setattr(deployment, "_takes_weight_updates", lambda c: False)
    monkeypatch.setattr(deployment, "_uses_tr_hybrid", lambda c: False)
    monkeypatch.setattr(deployment, "pcp_group_size_of", lambda c: 1)
    monkeypatch.setenv("ATOM_MONO_CHECK", "0")
    monkeypatch.delenv("HSA_CU_MASK", raising=False)
    monkeypatch.setattr(config, "device_refusal", lambda *args, **kwargs: None)
    return SimpleNamespace(
        torch=torch,
        nn=nn,
        gfx1250=gfx1250,
        config=config,
        dispatch=dispatch,
        gate_query=gate_query,
        Dims=Dims,
        real_device_refusal=real_device_refusal,
    )


def test_the_supported_deployments_are_served_and_others_refused(host):
    config, Dims = host.config, host.Dims
    for change in (
        {},
        {"kv_cache_dtype": "bf16"},
        {"tensor_parallel_size": 8},
    ):
        assert config.config_refusal(_atom_config(**change), Dims) is None
    spec = SimpleNamespace
    for change, why in (
        ({"kv_cache_dtype": "fp8"}, "kv cache fp8"),
        ({"index_cache_dtype": "fp8"}, "index cache fp8"),
        (
            {"speculative_config": spec(method="mtp", num_speculative_tokens=5)},
            "speculative method mtp",
        ),
        (
            {"speculative_config": spec(method="dspark", num_speculative_tokens=3)},
            "DSpark block size",
        ),
        ({"speculative_config": None}, "speculative method None"),
        ({"enable_expert_parallel": True}, "expert parallel"),
        ({"pipeline_parallel_size": 2}, "PP > 1"),
        (
            {"dspark": spec(confidence_schedule=True, ragged=True)},
            "DSpark confidence schedule",
        ),
        (
            {"dspark": spec(confidence_schedule=False, ragged=True)},
            "DSpark ragged verify",
        ),
    ):
        assert why in config.config_refusal(_atom_config(**change), Dims)


def test_config_refusal_ends_with_the_device(host, monkeypatch):
    why = "device holds 192 of the step's 256 CTAs"
    monkeypatch.setattr(host.config, "device_refusal", lambda: why)
    assert host.config.config_refusal(_atom_config(), host.Dims) == why
    # the deployment's own refusals come first
    assert "kv cache fp8" in host.config.config_refusal(
        _atom_config(kv_cache_dtype="fp8"), host.Dims
    )


def gate_props(cus=256, arch="gfx1250:sramecc+:xnack-", warp=32):
    return SimpleNamespace(
        gcnArchName=arch,
        multi_processor_count=cus,
        warp_size=warp,
        pci_domain_id=4,
        pci_bus_id=1,
        pci_device_id=0,
    )


def fake_elf(isa="gfx1250", wave=32, symbol="step_kernel"):
    """The metadata bytes a code object carries that the gate reads (msgpack str / fixint values after their keys)."""
    target = f"amdgcn-amd-amdhsa--{isa}:sramecc+:xnack-".encode()
    sym = f"{symbol}.kd".encode()
    return (
        b"\x7fELF"
        + b"amdhsa.target"
        + bytes([0xD9, len(target)])
        + target
        + b".wavefront_size"
        + bytes([wave])
        + b".symbol"
        + bytes([0xD9, len(sym)])
        + sym
    )


def resident(per_cu):
    return lambda elf, symbol, threads, dyn_smem: per_cu


def one(elf=None, grid=256, cluster=16):
    return [(elf or fake_elf(), "step_kernel", grid, 256, 315920, cluster)]


def test_a_code_object_names_its_isa_and_wave(host):
    assert host.gate_query.code_object_target(fake_elf()) == ("gfx1250", 32)
    assert host.gate_query.code_object_target(fake_elf("gfx1250-strict", 64)) == (
        "gfx1250-strict",
        64,
    )
    assert host.gate_query.code_object_target(b"\x7fELF") == (None, None)
    assert host.gate_query.entry_symbol(fake_elf(symbol="k")) == "k"


UNSAID = b"\x7fELF.symbol\xa1k"  # a code object whose metadata names no ISA / wave: judged by occupancy alone


@pytest.mark.parametrize(
    "props, elf, per_cu, why",
    [
        (gate_props(), None, 1, None),  # a whole GPU
        (gate_props(cus=192), None, 1, ("192 of the step's 256 CTAs", "handoff")),
        (
            gate_props(cus=255),
            None,
            1,
            ("240 of the step's 256",),
        ),  # 15 whole clusters of 16
        (gate_props(cus=128), None, 2, None),  # more CTAs a CU make up for fewer CUs
        (gate_props(cus=128), None, 1, ()),
        (gate_props(), None, 0, ("0 of the step's 256",)),
        (
            gate_props(arch="gfx1250-strict"),
            None,
            1,
            ("built for gfx1250", "gfx1250-strict"),
        ),  # an A0
        (gate_props(cus=192, arch="gfx1250-strict"), None, 1, ("gfx1250-strict",)),
        (
            gate_props(arch="gfx950:sramecc+:xnack-"),
            None,
            1,
            ("built for gfx1250", "gfx950"),
        ),
        (
            gate_props(arch="gfx1250:sramecc-:xnack+"),
            None,
            1,
            None,
        ),  # a features suffix is not another ISA
        (gate_props(warp=64), None, 1, ()),
        (gate_props(), fake_elf(wave=64), 1, ()),
        (gate_props(), UNSAID, 1, None),
        (gate_props(cus=192), UNSAID, 1, ()),
    ],
)
def test_admission(host, props, elf, per_cu, why):
    got = host.config.admission_refusal(one(elf), props, resident(per_cu))
    if why is None:
        assert got is None
    else:
        assert got is not None and all(w in got for w in why)


def test_every_kernel_is_asked_and_a_load_failure_refuses(host):
    seen = []

    def per_cu(elf, symbol, threads, dyn_smem):
        seen.append((symbol, threads, dyn_smem))
        return 1

    both = one() + [(fake_elf(), "draft_kernel", 256, 256, 1000, 16)]
    assert host.config.admission_refusal(both, gate_props(), per_cu) is None
    assert seen == [("step_kernel", 256, 315920), ("draft_kernel", 256, 1000)]

    def fail(*args):
        raise RuntimeError("hipModuleLoadData: error 209")

    why = host.config.admission_refusal(one(), gate_props(), fail)
    assert why is not None and "cannot load step_kernel" in why and "209" in why


@pytest.mark.parametrize(
    "gpu, mask, refused",
    [(True, "0:0-191", True), (True, "  ", False), (False, "0:0-191", False)],
)
def test_a_cu_mask_in_the_environment_refuses(host, monkeypatch, gpu, mask, refused):
    monkeypatch.setattr(host.torch.cuda, "is_available", lambda: gpu)
    monkeypatch.setenv("HSA_CU_MASK", mask)
    why = host.real_device_refusal()
    assert (
        (why is not None and f"HSA_CU_MASK={mask}" in why) if refused else why is None
    )


class _Lazy:
    """LazyRunner stand-in: records the widths it was asked to make ready."""

    def __init__(self, create, name):
        self.asked = []
        self.runner = object()

    def ready(self, rows):
        self.asked.append(rows)
        return True


class _Runner:
    def __init__(self, ok=True):
        self.ok = ok
        self.steps, self.forgot = 0, []

    def precheck(self, batch, forward_context):
        return self.ok

    def run_step(self, input_ids, running_bs, forward_context, batch):
        self.steps += 1

    def draft_ids(self, bs):
        return ("kernel", bs)

    def forget_drafts(self, req_ids):
        self.forgot += list(req_ids)


class _Drafter:
    def __init__(self):
        self.kv = 0

    def compute_draft_kv(self, *args, **kwargs):
        self.kv += 1

    def propose(self, *args, next_token_ids, **kwargs):
        return "production"


def _batch(**kw):
    return SimpleNamespace(
        **{
            "structured_requests": None,
            "any_logprobs": False,
            "required_channel": None,
            "total_seqs_num": 8,
            "req_ids": [f"r{i}" for i in range(8)],
            **kw,
        }
    )


@pytest.fixture
def served(host, monkeypatch):
    """A SingleStepModel over a stand-in runner, with a drafter; a decode-verify forward context."""
    nn = host.nn

    class Inner(nn.Module):
        def forward(self, input_ids, positions, inputs_embeds=None):
            return ("inner", input_ids, inputs_embeds)

        def compute_logits(self, hidden_states):
            return hidden_states

    fc = SimpleNamespace(spec_decode_metadata=object())
    monkeypatch.setattr(host.dispatch, "get_forward_context", lambda: fc)
    monkeypatch.setattr(host.dispatch, "LazyRunner", _Lazy)
    drafter = _Drafter()
    model = host.dispatch.SingleStepModel(Inner(), drafter, _atom_config())
    model._single.runner = _Runner()
    return SimpleNamespace(
        model=model, drafter=drafter, runner=model._single.runner, fc=fc
    )


def test_only_whole_request_widths_are_ready_and_the_forward_is_the_production_one(
    served, host
):
    config, model = host.config, served.model
    for rows in range(config.MAX_ROWS + 7):
        ok = model.step_ready(rows)
        assert ok == (
            0 < rows <= config.MAX_ROWS and rows % config.ROWS_PER_REQ == 0
        ), rows
    ids = host.torch.arange(6)
    assert model(ids, ids)[0] == "inner"
    assert model.compute_logits(3) == 3
    model.model.extra = 7
    assert model.extra == 7


def test_a_decode_verify_step_is_served_or_takes_the_production_path(served):
    m, fc = served.model, served.fc
    assert m.single_step_runner(_batch(), 48) is served.runner
    for batch in (
        _batch(structured_requests=[1]),
        _batch(any_logprobs=True),
        _batch(required_channel=0),
    ):
        assert m.single_step_runner(batch, 48) is None
    served.runner.ok = False  # a request shape the kernel refuses
    assert m.single_step_runner(_batch(), 48) is None
    served.runner.ok = True
    fc.spec_decode_metadata = None  # a step without drafts
    assert m.single_step_runner(_batch(), 48) is None


def test_a_served_step_drafts_from_the_kernel_and_a_production_step_from_the_drafter(
    served,
):
    import torch

    m, drafter, runner = served.model, served.drafter, served.runner
    assert m.step_override(torch.zeros(48), 8, _batch()) is runner
    assert runner.steps == 1
    drafter.compute_draft_kv()
    assert drafter.kv == 0
    assert drafter.propose(next_token_ids=torch.zeros(8)) == ("kernel", 8)
    assert runner.forgot == []
    # a step not 6 rows a request (ragged, or cudagraph padded) is not served
    assert m.step_override(torch.zeros(42), 8, _batch()) is None
    assert m.step_override(torch.zeros(48), 7, _batch(total_seqs_num=7)) is None
    assert runner.steps == 1
    # a prefill (production forward) keeps the running requests' kernel q
    m(torch.zeros(3, dtype=torch.long), torch.zeros(3, dtype=torch.long))
    assert drafter.propose(next_token_ids=torch.zeros(1)) == "production"
    assert runner.forgot == []
    # a production decode step (logprobs): its requests' kept q no longer match their drafts
    batch = _batch(any_logprobs=True, total_seqs_num=1, req_ids=["a", "b"])
    assert m.step_override(torch.zeros(6), 1, batch) is None
    drafter.compute_draft_kv()
    assert drafter.kv == 1
    assert drafter.propose(next_token_ids=torch.zeros(1)) == "production"
    assert runner.forgot == ["a"]
    # a constrained replay declines the drafts served before it
    batch = _batch(
        structured_requests=[1], total_seqs_num=1, req_ids=["current", "other"]
    )
    assert m.step_override(torch.zeros(48), 8, batch) is None
    assert drafter.propose(next_token_ids=torch.zeros(1)) == "production"
    assert runner.forgot == ["a", "current"]


def test_install_keeps_the_model_where_the_step_is_off_or_refused(host, monkeypatch):
    monkeypatch.setenv("ATOM_MONO_ENABLE", "0")
    assert not host.gfx1250.enabled()
    inner = host.nn.Linear(1, 1)
    out = host.dispatch.install_single_step(
        inner, _atom_config(kv_cache_dtype="fp8"), drafter=None
    )
    assert out is inner
    # an armed lossless drafter: the launch drafts and verifies inside the kernel and publishes no q
    monkeypatch.setattr(host.dispatch, "refusal", lambda cfg: None)
    assert (
        host.dispatch.install_single_step(
            inner, _atom_config(), SimpleNamespace(lossless=object())
        )
        is inner
    )


@needs_gpu
def test_mono_dispatch_routes_to_the_single_launch_when_enabled(host, monkeypatch):
    pytest.importorskip("aiter")
    from atom.models.deepseek_v41.mono import dispatch as mono_dispatch

    monkeypatch.setattr(host.gfx1250, "enabled", lambda: True)
    seen = {}

    def install(model, cfg, drafter):
        seen["args"] = (model, cfg, drafter)
        return "single"

    monkeypatch.setattr(host.dispatch, "install_single_step", install)
    cfg = _atom_config()
    assert (
        mono_dispatch.install_mono_decode("m", cfg, "d", metadata_builder=None)
        == "single"
    )
    assert seen["args"] == ("m", cfg, "d")


def test_the_single_step_model_settles_through_its_runner(host):
    model = host.dispatch.SingleStepModel.__new__(host.dispatch.SingleStepModel)
    calls = []
    model._single = SimpleNamespace(runner=SimpleNamespace(settle_outputs=calls.append))
    model.settle_outputs(True)
    model._single = SimpleNamespace(runner=None)  # no runner yet: nothing to settle
    model.settle_outputs(False)
    assert calls == [True]


def test_round_does_not_serve_a_cudagraph_padded_step(host):
    """3 requests under capture sizes [1, 2, 4] run as running_bs = 4 (running_tokens 24) while the step's input_ids hold the 3
    requests' 18 rows; step_override then takes the production path, so the round must not have laid the step out for the launch
    alone."""
    import numpy as np

    from atom.utils.forward_context import RoundService

    # round.py reads two table constants from tables.py, whose import chain needs the GPU build of the quantization kernels:
    # a stand-in module with the values the step's bounds use
    stub = types.ModuleType("atom.models.deepseek_v41.mono.gfx1250.tables")
    stub.BCOLS, stub.ILW = 1 << 14, 1 << 20
    with mock.patch.dict(sys.modules, {stub.__name__: stub}):
        sys.modules.pop("atom.models.deepseek_v41.mono.gfx1250.round", None)
        from atom.models.deepseek_v41.mono.gfx1250.round import SingleStepRound
    sys.modules.pop("atom.models.deepseek_v41.mono.gfx1250.round", None)

    rnd = object.__new__(SingleStepRound)
    rnd.hook = SimpleNamespace(ready=lambda rows: 0 < rows <= 24)
    rnd.device = None
    rnd.builder = SimpleNamespace(
        cache=SimpleNamespace(geometry=SimpleNamespace(block_size=16))
    )
    batch = SimpleNamespace(
        any_logprobs=False,
        is_dummy_run=False,
        total_seqs_num=3,
        total_seqs_num_prefill=0,
        structured_requests=None,
        required_channel=None,
        multimodal_data=None,
        replaying=None,
        top_ks=np.full(8, -1),
    )
    spans = [SimpleNamespace(end=100)] * 3
    kw = {
        "max_q_len": 6,
        "decode": True,
        "tentative": True,
        "is_prefill": False,
        "resumes": None,
        "image_rows": False,
    }
    assert rnd.service(batch, spans, 4, 24, **kw) is RoundService.NONE
    assert rnd.service(batch, spans, 3, 18, **kw) is RoundService.LEAN


@needs_gpu
def test_sampling_columns_take_the_runners_greedy_test_and_clamp(host):
    """A request's greedy flag is ``is_greedy``, a sampled one's inverse temperature the fp32 reciprocal of ModelRunner's clamp on
    both sides of ``SAMPLER_EPS``; greedy requests and rows past the batch read 1."""
    import numpy as np

    inputs = pytest.importorskip("atom.models.deepseek_v41.mono.gfx1250.inputs")
    from atom.sampling_params import SAMPLER_EPS, is_greedy

    eps = np.float32(SAMPLER_EPS)
    temps = np.array(
        [0.0, 1e-12, eps, np.nextafter(eps, np.float32(1)), 1e-7, 0.7], np.float32
    )
    top_ps = np.full(len(temps), 0.9, np.float32)
    sp = inputs.static_sampling_columns(temps, top_ps)
    rows = len(temps) * host.config.ROWS_PER_REQ
    clamped = np.maximum(temps, eps).astype(np.float32)
    greedy = is_greedy(temps)
    assert greedy.tolist() == [True, True, True, False, False, False]
    inv_t = np.where(greedy, np.float32(1), np.float32(1) / clamped)
    per_row = np.repeat(np.arange(len(temps)), host.config.ROWS_PER_REQ)
    assert np.array_equal(sp[:rows, 0], inv_t[per_row])
    assert np.array_equal(sp[:rows, 4], inv_t[per_row])
    assert np.array_equal(sp[:rows, 1], np.where(greedy, 1.0, top_ps)[per_row])
    assert np.array_equal(sp.view(np.int32)[:rows, 3], greedy[per_row])
    assert (sp[rows:, [0, 1, 4]] == 1).all() and (
        sp.view(np.int32)[rows:, 3] == 1
    ).all()


def test_custom_gather_ok_follows_the_communicator():
    from types import SimpleNamespace as NS

    from atom.mono.runtime.collectives import custom_gather_ok

    def group(ca):
        return NS(device_communicator=NS(ca_comm=ca))

    def comm(disabled=False, fits=True):
        return NS(disabled=disabled, should_custom_ag=lambda t: fits)

    payload = object()
    assert custom_gather_ok(group(comm()), payload)
    assert custom_gather_ok(group(comm()))
    assert not custom_gather_ok(group(None), payload)
    assert not custom_gather_ok(NS(device_communicator=None), payload)
    assert not custom_gather_ok(group(comm(disabled=True)), payload)
    assert not custom_gather_ok(group(comm(fits=False)), payload)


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
