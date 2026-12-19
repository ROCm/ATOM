# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx1250/abi.py: constants read through the prebuilt loader (manifest), refusals (CPU only; loaded by path, atom.config stubbed)."""

import hashlib
import importlib.util
import json
import os
import sys
import types

import pytest

from atom.mono.runtime import prebuilt_co
from atom.mono.runtime.consensus import MonoUnsupported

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

BLOCK = {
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


@pytest.fixture(autouse=True)
def fake_flydsl(tmp_path, monkeypatch):
    # the constants come through the prebuilt loader, which checks the FlyDSL version the manifest names
    prebuilt_co._CACHE.clear()
    monkeypatch.setitem(sys.modules, "flydsl", types.SimpleNamespace(__version__="9.9"))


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


def _load(tmp_path, monkeypatch, block=BLOCK, tp=4, manifest=True, tps=None):
    cfg = None if tp is None else types.SimpleNamespace(tensor_parallel_size=tp)
    monkeypatch.setitem(
        sys.modules,
        "atom.config",
        types.SimpleNamespace(peek_current_atom_config=lambda: cfg),
    )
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


def test_step_ixr_off_present(tmp_path, monkeypatch):
    block = json.loads(json.dumps(BLOCK))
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
    block = {k: v for k, v in BLOCK.items() if k != "device"}
    mod = _load(tmp_path, monkeypatch, block)
    with pytest.raises(KeyError):
        _ = mod.device.RECV_OFF


def test_missing_kernel_module_refused(abi):
    with pytest.raises(KeyError):
        _ = abi.K["nokernel"].X


def test_missing_manifest_refused(tmp_path, monkeypatch):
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
    **BLOCK,
    "tp": 8,
    "dims": {"H": 7168, "NL": 40, "TP": 8},
    "rows": {"RECV_HALF": 8192},
}


def test_by_tp_manifest_gives_each_tp_its_block(tmp_path, monkeypatch):
    block = {"by_tp": {"4": BLOCK, "8": TP8_BLOCK}}
    for tp, half in ((4, 4096), (8, 8192)):
        d = tmp_path / f"tp{tp}"
        d.mkdir()
        mod = _load(d, monkeypatch, block, tp=tp, tps=[4, 8])
        prebuilt_co._CACHE.clear()
        assert mod.tp_refusal() is None and mod.available()
        assert mod.recv_half() == half
        assert mod.dims.H == 7168


def test_by_tp_manifest_without_the_tp_refuses(tmp_path, monkeypatch):
    mod = _load(tmp_path, monkeypatch, {"by_tp": {"4": BLOCK}}, tp=8, tps=[4])
    assert mod.tp_refusal() == "no prebuilt objects for TP 8 (the manifest has TP 4)"
    with pytest.raises(MonoUnsupported, match="no prebuilt objects for TP 8"):
        mod.recv_half()


def test_tp8_block_without_objects_refuses(tmp_path, monkeypatch):
    mod = _load(
        tmp_path, monkeypatch, {"by_tp": {"4": BLOCK, "8": TP8_BLOCK}}, tp=8, tps=[4]
    )
    assert mod.tp_refusal() is not None


def test_tp_refusal_is_not_the_manifests_unreadable_reason(tmp_path, monkeypatch):
    mod = _load(tmp_path, monkeypatch, manifest=False, tp=8)
    assert mod.tp_refusal() is None and not mod.available()


def test_failed_read_not_cached(tmp_path, monkeypatch):
    mod = _load(tmp_path, monkeypatch, manifest=False)
    assert not mod.available()
    _write_manifest(tmp_path, BLOCK)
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
