# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Rank-runtime prebuilt step objects (CPU only): one object serves every rank, found by ``rs_shape`` instead of the rank.

A synthetic schema 4 set in the exporter's rank-runtime layout (TP4: 38 objects a KV format = 16 target + 16 draft widths + the 6
second-shape target widths; TP8 c1: TR 6, BF16 KV) is looked up exactly as ``SingleStepRunner.prepare`` does: every (TR, rank,
part, kv) of TP4 and the TP8 c1 point hits exactly one object, every object is referenced, and a set built one a rank is refused.
"""

import hashlib
import importlib.util
import json
import os
import pathlib
import sys
import types

import pytest

from atom.mono.runtime import prebuilt_co
from atom.mono.runtime.consensus import MonoUnsupported

GFX = os.path.join(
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


@pytest.fixture(autouse=True)
def fake_flydsl(monkeypatch):
    prebuilt_co._CACHE.clear()
    monkeypatch.setitem(sys.modules, "flydsl", types.SimpleNamespace(__version__="9.9"))


def _put(dest, name, bk):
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


def _write(path, objects, blocks):
    path.mkdir(exist_ok=True)
    for name, bk in objects:
        _put(path, name, bk)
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


def _abi(monkeypatch, tp, directory):
    monkeypatch.setitem(
        sys.modules,
        "atom.config",
        types.SimpleNamespace(
            peek_current_atom_config=lambda: types.SimpleNamespace(
                tensor_parallel_size=tp
            )
        ),
    )
    spec = importlib.util.spec_from_file_location(
        f"abi_rankrt_{tp}", os.path.join(GFX, "abi.py")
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
    d = _write(
        tmp_path,
        _rankrt_objects(),
        _blocks({"target": SPLIT4, "draft": []}, {"target": [], "draft": []}),
    )
    abi, man = _abi(monkeypatch, 4, d), prebuilt_co.load_manifest(d)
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
    d = _write(
        tmp_path,
        _rankrt_objects(),
        _blocks({"target": SPLIT4, "draft": []}, {"target": [], "draft": []}),
    )
    abi = _abi(monkeypatch, 4, d)
    for tr in WIDTHS:
        by_shape = {}
        for rank in range(4):
            by_shape.setdefault(abi.rs_shape_of(tr, rank, 4), set()).add(
                abi.rs_rows(tr, rank, 4)[1]
            )
        assert all(len(v) == 1 for v in by_shape.values()), tr  # one row count a shape
        if tr in SPLIT4:
            assert {len(v) for v in by_shape.values()} == {1} and len(by_shape) == 2
        # (outside plan.rs_split the table says shape 0, the raw split may say 1 where the object has no indexer chain)


def test_tp8_c1_every_rank_hits_the_one_object(tmp_path, monkeypatch):
    d = _write(
        tmp_path,
        _rankrt_objects(),
        _blocks({"target": SPLIT4, "draft": []}, {"target": [], "draft": []}),
    )
    abi, man = _abi(monkeypatch, 8, d), prebuilt_co.load_manifest(d)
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
    d = _write(tmp_path / "a", old, _blocks())
    abi, man = _abi(monkeypatch, 4, d), prebuilt_co.load_manifest(d)
    with pytest.raises(MonoUnsupported, match="rs_split"):
        _lookup(man, abi, 6, 0, False)
    # (b) rank-keyed objects under a manifest that has plan.rs_split: no object has an rs_shape
    d = _write(tmp_path / "b", old, _blocks({"target": SPLIT4, "draft": []}))
    abi, man = _abi(monkeypatch, 4, d), prebuilt_co.load_manifest(d)
    for tr, rank in ((6, 0), (54, 3), (96, 2)):
        with pytest.raises(MonoUnsupported, match="0 entries"):
            _lookup(man, abi, tr, rank, False)


def test_missing_second_shape_object_is_refused(tmp_path, monkeypatch):
    objs = [(n, bk) for n, bk in _rankrt_objects() if not n.endswith("tr60_target_rs1")]
    d = _write(tmp_path, objs, _blocks({"target": SPLIT4, "draft": []}))
    abi, man = _abi(monkeypatch, 4, d), prebuilt_co.load_manifest(d)
    assert _lookup(
        man, abi, 60, 0, False
    )  # nreq 10: rank 0 and 1 take the extra request
    with pytest.raises(MonoUnsupported):
        _lookup(man, abi, 60, 2, False)


def test_host_passes_rotated_receive_list_and_rank_table_value():
    """The kernel's one build serves every rank: its receive list is rotated by the host (recv0 = this rank's) and the rank is a
    value in the fp table (ATAB "rank"), not a kernel argument (text check: the runner and tables cannot be imported on a CPU box).
    """
    run = pathlib.Path(GFX, "runner.py").read_text()
    tab = pathlib.Path(GFX, "tables.py").read_text()
    buf = pathlib.Path(GFX, "buffers.py").read_text()
    assert "self.recv[(self.rank + k) % TP] for k in range(TP)" in run
    assert "*self._recv_rot[:4]," in run
    # v2: the launch arguments are the unchanged list; the rank is not one of them
    la = run[run.index("def _launch_args"):]
    la = la[: la.index("\n    def ")]
    assert "self.rank" not in la and "self._rot," in la
    assert (
        "rs_shape=abi.rs_shape(rows, self.rank, pt)" in run
        and "rank=self.rank, **key" not in run
    )
    assert "self.recv[(self.rank + d) % n_] for d in range(n_)" in tab
    assert 'rv["rank"] = self.rank' in tab and 'k not in ("kv", "rank")' in tab
    assert '"rank": VALUE' in buf
    assert 'if "rank" not in M.ATAB' in tab   # a set from the kernel-argument layout is refused
    # the same rotation, evaluated: recv0 is the rank's own buffer, every rank appears once (TP4 and TP8, a fp table's recv4..7 too)
    for tp in (4, 8):
        recv = [100 + i for i in range(tp)]
        for rank in range(tp):
            rot = [recv[(rank + d) % tp] for d in range(tp)]
            assert rot[0] == recv[rank] and sorted(rot) == recv


# per-format width coverage: BF16 KV objects are TR6 only, FP4 KV all widths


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
    d = _write(tmp_path, _bf16_c1_only(), _blocks_wbf())
    abi = _abi(monkeypatch, 4, d)
    assert abi.format_widths(False) == frozenset({6})
    assert abi.format_widths(True) == frozenset(WIDTHS)


def test_format_widths_absent_means_every_width(tmp_path, monkeypatch):
    d = _write(tmp_path, _rankrt_objects(), _blocks_wbf(None))
    assert _abi(monkeypatch, 4, d).format_widths(False) is None


def test_format_without_declared_widths_is_refused(tmp_path, monkeypatch):
    d = _write(tmp_path, _bf16_c1_only(), _blocks_wbf({"fp4": WIDTHS}))
    abi = _abi(monkeypatch, 4, d)
    with pytest.raises(MonoUnsupported, match="no step widths for KV bf16"):
        abi.format_widths(False)
    assert abi.format_widths(True) == frozenset(WIDTHS)


def test_bf16_tr6_hits_tr12_is_declined_fp4_full_width_hits(tmp_path, monkeypatch):
    d = _write(tmp_path, _bf16_c1_only(), _blocks_wbf())
    abi, man = _abi(monkeypatch, 4, d), prebuilt_co.load_manifest(d)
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


def test_runner_declines_uncovered_width_step_by_step():
    """Text check (the runner cannot be imported on a CPU box): bootstrap prepares the covered widths only, ``prepare`` declines the rest
    with False (the dispatch's ``step_ready`` then takes the native path) and logs once.
    """
    run = pathlib.Path(GFX, "runner.py").read_text()
    assert "abi.format_widths(self.kv_fp4)" in run
    assert "if self._widths is None or rows in self._widths:" in run
    assert "if self._widths is not None and rows not in self._widths:" in run
    assert run.count("self._declined_logged = True") == 1
