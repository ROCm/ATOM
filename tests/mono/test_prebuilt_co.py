# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""atom/mono/runtime/prebuilt_co.py (schema 4: loose <name>_<digest>.o + .json beside index.json): checks, build-key lookup,
digests, refusals (CPU only, flydsl stubbed)."""

import hashlib
import json
import os
import sys
import types

import pytest

from atom.mono.runtime import prebuilt_co
from atom.mono.runtime.consensus import MonoUnsupported

OBJ = b"object bytes"
KEY = {"tp": 4, "TR": 6, "rank": 0, "part": "target"}


def _entry(name="a", build_key=None, obj=OBJ, **over):
    """An object's entry as the exporter writes it, less what ``_write`` fills in (file, sizes, schema, toolchain, abi);
    ``over`` replaces a field, ``None`` removes it."""
    bk = dict(KEY if build_key is None else build_key)
    ent = {"name": name, "build_key": bk, "gate": {"build_gate": "pass"}, "_obj": obj}
    ent.update(over)
    return ent


def _put(dest, ent, index_tp=4):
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


def _write(tmp_path, objects=None, **over):
    """A schema 4 prebuilt directory in tmp_path with ``objects`` (entries, default one). ``over`` replaces index fields."""
    objects = [_entry()] if objects is None else objects
    tmp_path.mkdir(exist_ok=True)
    for o in objects:
        _put(tmp_path, o)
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


@pytest.fixture(autouse=True)
def fake_flydsl(monkeypatch):
    prebuilt_co._CACHE.clear()
    loaded = []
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


def _manifest(tmp_path, **over):
    return prebuilt_co.load_manifest(_write(tmp_path, **over))


# manifest


def test_manifest_parse(tmp_path):
    man = _manifest(tmp_path)
    assert man.abi_constants == {"by_tp": {"4": {"tp": 4}}}
    assert [o["name"] for o in man.objects] == ["a"]
    assert prebuilt_co.load_manifest(str(tmp_path)) is man


def _tp_manifest(tmp_path, tps, block_tps=None, by_tp=True):
    """A manifest with one step object a TP in ``tps`` and an abi block a TP in ``block_tps`` (default: ``tps``)."""
    block_tps = tps if block_tps is None else block_tps
    objs = [_entry(f"o{t}", {**KEY, "tp": t}) for t in tps]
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


# find


def _multi(tmp_path):
    objs = [
        _entry("t6r0"),
        _entry("t6r1", {**KEY, "rank": 1}),
        _entry("t12r0", {**KEY, "TR": 12}),
        _entry("d6r0", {**KEY, "part": "draft"}),
        _entry("p6r0", {**KEY, "part": "prep"}),
        _entry("p6r0b", {**KEY, "part": "prep", "prep": "tail"}),
        _entry("p6r0c", {**KEY, "part": "prep", "prep": "head"}),
        _entry("tp8", {**KEY, "tp": 8}),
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
        _manifest(tmp_path, objects=[]).find(**KEY)


def test_find_entry_without_build_key(tmp_path):
    ent = _entry()
    ent["build_key"] = None
    with pytest.raises(MonoUnsupported, match="file name"):
        _manifest(tmp_path, objects=[ent])


# gate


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
    man.gate(man.find(**KEY))


# load


def _path(man):
    return os.path.join(man.object_dir(), man.find(**KEY)["file"])


def test_load_ok(tmp_path, fake_flydsl):
    man = _manifest(tmp_path)
    assert man.load(man.find(**KEY)) == ("module", _path(man))
    assert fake_flydsl == [_path(man)]


def test_load_missing_object_refused(tmp_path, fake_flydsl):
    man = _manifest(tmp_path)
    os.remove(_path(man))
    with pytest.raises(MonoUnsupported, match="missing"):
        man.load(man.find(**KEY))
    assert not fake_flydsl


def test_load_digest_mismatch_refused(tmp_path, fake_flydsl):
    # an object changed after the index was read: size and sha256 (its .json's) are checked again at load
    man = _manifest(tmp_path)
    ent = man.find(**KEY)
    with open(_path(man), "wb") as f:
        f.write(b"other bytes, longer")
    with pytest.raises(MonoUnsupported, match="size"):
        man.load(ent)
    with open(_path(man), "wb") as f:
        f.write(b"x" * len(OBJ))
    with pytest.raises(MonoUnsupported, match="sha256"):
        man.load(ent)
    assert not fake_flydsl


def test_load_abi_block_missing_refused(tmp_path, fake_flydsl):
    # the entry's abi reference (TP 8) is not in the index's abi_constants
    man = _manifest(tmp_path, objects=[_entry("a", {**KEY, "tp": 8})])
    with pytest.raises(MonoUnsupported, match="abi block for TP 8"):
        man.load(man.find(**{**KEY, "tp": 8}))
    assert not fake_flydsl


def test_load_failure_refused(tmp_path, monkeypatch):
    def boom(path):
        raise RuntimeError("bad triple")

    monkeypatch.setattr(sys.modules["flydsl.compiler"], "load_module", boom)
    man = _manifest(tmp_path)
    with pytest.raises(MonoUnsupported, match="load failed: RuntimeError: bad triple"):
        man.load(man.find(**KEY))


# source_present


def test_source_present(monkeypatch):
    assert prebuilt_co.source_present("json")
    assert not prebuilt_co.source_present("no_such_pkg_1217")
    assert not prebuilt_co.source_present("no_such_pkg_1217.sub")
    assert not prebuilt_co.source_present("")


# layout (schema 4)


def _stems(d):
    return sorted(os.path.splitext(f)[0] for f in os.listdir(d) if f.endswith(".o"))


def test_names_are_prefix_and_build_key_digest(tmp_path):
    man = _manifest(tmp_path)
    ent = man.find(**KEY)
    digest = prebuilt_co.spec_digest(KEY)
    assert len(digest) == 10 and ent["file"] == f"a_{digest}.o"
    assert os.path.isfile(tmp_path / f"a_{digest}.json")
    # the digest is of the canonical JSON: key order does not matter
    assert prebuilt_co.spec_digest(dict(reversed(list(KEY.items())))) == digest


def test_index_lists_no_objects_and_finds_by_scan(tmp_path):
    objs = [_entry(f"o{i}", {**KEY, "rank": i}) for i in range(3)]
    man = _manifest(tmp_path, objects=objs)
    assert "objects" not in man.data and man.data["count"] == 3
    assert sorted(o["name"] for o in man.objects) == ["o0", "o1", "o2"]


def test_load_reads_in_place_without_unpack_or_cache(tmp_path, fake_flydsl):
    d = _write(tmp_path)
    before = sorted(os.listdir(d))
    man = prebuilt_co.load_manifest(d)
    ent = man.find(**KEY)
    man.gate(ent)
    man.load(ent)
    assert sorted(os.listdir(d)) == before  # nothing written
    assert fake_flydsl == [os.path.join(d, ent["file"])]


def test_object_without_its_json_refused(tmp_path):
    d = _write(tmp_path)
    (tmp_path / "stray_0123456789.o").write_bytes(b"x")
    with pytest.raises(MonoUnsupported, match="pair"):
        prebuilt_co.load_manifest(d)


def test_json_without_its_object_refused(tmp_path):
    d = _write(tmp_path)
    os.remove(tmp_path / (_stems(d)[0] + ".o"))
    with pytest.raises(MonoUnsupported, match="pair"):
        prebuilt_co.load_manifest(d)


def test_count_mismatch_refused(tmp_path):
    with pytest.raises(MonoUnsupported, match="counts 5"):
        _manifest(tmp_path, count=5)


def test_object_size_differs_from_its_json_refused(tmp_path):
    d = _write(tmp_path)
    (tmp_path / (_stems(d)[0] + ".o")).write_bytes(OBJ + b"!")
    with pytest.raises(MonoUnsupported, match="size differs"):
        prebuilt_co.load_manifest(d)


@pytest.mark.parametrize(
    "over, match",
    [
        ({"schema": 3}, "schema 4"),
        ({"kind": "other"}, "schema 4"),
        ({"name": "b"}, "file name"),  # name no longer gives the file name
        (
            {"build_key": {**KEY, "TR": 7}},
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
    stem = f"a_{prebuilt_co.spec_digest(KEY)}"
    ent = {k: v for k, v in good.items() if k != "_obj"}
    ent.update(
        schema=4,
        kind="atom-gfx1250-co-object",
        file=stem + ".o",
        o_bytes=len(OBJ),
        o_sha256=hashlib.sha256(OBJ).hexdigest(),
        toolchain={"flydsl_version": "9.9"},
        target={"arch": "gfx1250"},
        abi={"tp": 4},
    )
    ent.update(over)
    ent = {k: v for k, v in ent.items() if v is not None}
    d = _write(tmp_path, objects=[])
    (tmp_path / (stem + ".o")).write_bytes(OBJ)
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

    d = _write(tmp_path)
    monkeypatch.setattr(os, "environ", Env(PATH="/x"))
    man = prebuilt_co.load_manifest(d)
    ent = man.find(**KEY)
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
