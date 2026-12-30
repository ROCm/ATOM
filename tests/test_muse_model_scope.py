# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU tests for the ATOM -> aiter model-scope hook.

The hook calls ``AITER_CONFIGS.set_model_key("muse_spark_open")`` /
``AITER_CONFIGS.set_model_key(None)`` and only when the Muse family directory
exists.  No matching family directory (or an aiter without the model-key
hook) is a no-op that keeps legacy tables.
"""

import logging
import sys
import types
from pathlib import Path
from types import SimpleNamespace

from atom.model_engine import aiter_model_scope as ams


class _FakeAiterConfigs:
    def __init__(self, cleared=("bf16_tuned_gemm",)):
        self.calls = []
        self.key = None
        self.cleared = list(cleared)

    def set_model_key(self, key):
        self.calls.append(key)
        self.key = key
        return list(self.cleared) if key is not None else []

    @property
    def model_key(self):
        return self.key


def _install_fake_aiter(monkeypatch, configs, root=None):
    aiter_pkg = types.ModuleType("aiter")
    aiter_pkg.__path__ = []
    jit_pkg = types.ModuleType("aiter.jit")
    jit_pkg.__path__ = []
    core_mod = types.ModuleType("aiter.jit.core")
    if configs is not None:
        core_mod.AITER_CONFIGS = configs
    if root is not None:
        core_mod.AITER_ROOT_DIR = str(root)
    aiter_pkg.jit = jit_pkg
    jit_pkg.core = core_mod
    monkeypatch.setitem(sys.modules, "aiter", aiter_pkg)
    monkeypatch.setitem(sys.modules, "aiter.jit", jit_pkg)
    monkeypatch.setitem(sys.modules, "aiter.jit.core", core_mod)
    return core_mod


def _family_dir(tmp_path, token="muse_spark_open", csv_name=None):
    models = tmp_path / "aiter" / "configs" / "model_configs" / "models" / token
    models.mkdir(parents=True)
    (models / (csv_name or f"{token}_bf16_tuned_gemm.csv")).write_text(
        "gfx,cu_num,M,N,K,libtype\n", encoding="utf-8"
    )
    return tmp_path


def _muse_hf_config(model_type="muse_spark"):
    return SimpleNamespace(
        model_type=model_type,
        architectures=["MuseSparkForConditionalGeneration"],
    )


def test_candidates_alias_muse_family():
    cands = ams.model_scope_candidates(_muse_hf_config())
    assert "muse_spark_open" in cands
    assert ams.model_scope_candidates(_muse_hf_config("muse_spark_text"))[0] == (
        "muse_spark_text"
    )
    assert "muse_spark_open" in ams.model_scope_candidates(
        _muse_hf_config("muse_spark_text")
    )


def test_resolve_model_scope_key_needs_bf16_family_table(tmp_path):
    assert (
        ams.resolve_model_scope_key(_muse_hf_config(), aiter_root=tmp_path)[0] is None
    )
    root = _family_dir(tmp_path)
    key, detail = ams.resolve_model_scope_key(_muse_hf_config(), aiter_root=root)
    assert key == "muse_spark_open"
    assert "muse_spark_open" in detail["candidates"]
    # Untuned-only or unrelated tables do not activate the family scope.
    empty = tmp_path / "empty"
    _family_dir(empty, csv_name="muse_spark_open_bf16_tuned_gemm_untuned.csv")
    assert ams.resolve_model_scope_key(_muse_hf_config(), aiter_root=empty)[0] is None


def test_resolve_model_scope_key_uses_aiter_root_dir(tmp_path, monkeypatch):
    root = _family_dir(tmp_path)
    _install_fake_aiter(monkeypatch, _FakeAiterConfigs(), root=root)
    key, detail = ams.resolve_model_scope_key(_muse_hf_config())
    assert key == "muse_spark_open"
    assert detail["models_dir"].endswith("model_configs/models")


def test_apply_model_scope_calls_aiter_configs_set_model_key(
    tmp_path, monkeypatch, caplog
):
    root = _family_dir(tmp_path)
    configs = _FakeAiterConfigs()
    _install_fake_aiter(monkeypatch, configs)
    monkeypatch.setattr(ams, "_APPLIED_KEY", None)
    caplog.set_level(logging.INFO, logger="atom.model_engine.aiter_model_scope")

    info = ams.apply_model_scope(_muse_hf_config(), aiter_root=root)
    assert info["applied"] is True
    assert info["model_key"] == "muse_spark_open"
    assert info["cleared"] == ["bf16_tuned_gemm"]
    assert configs.calls == ["muse_spark_open"]
    assert configs.model_key == "muse_spark_open"
    assert ams._APPLIED_KEY == "muse_spark_open"
    assert "[aiter-model-scope] scoped bf16 tuned config -> muse_spark_open" in (
        caplog.text
    )

    # A draft without a family directory keeps the target scope already applied.
    draft = SimpleNamespace(model_type="muse_spark_draft", architectures=[])
    info = ams.apply_model_scope(draft, aiter_root=root)
    assert info["applied"] is False
    assert info["reason"] == "no_scoped_family_dir_keep_existing_scope"
    assert info["existing_model_key"] == "muse_spark_open"
    assert configs.calls == ["muse_spark_open"]

    reset = ams.reset_model_scope()
    assert reset["applied"] is False and reset["model_key"] is None
    assert configs.calls == ["muse_spark_open", None]
    assert configs.model_key is None
    assert ams._APPLIED_KEY is None


def test_apply_model_scope_without_family_dir_is_noop(tmp_path, monkeypatch):
    configs = _FakeAiterConfigs()
    _install_fake_aiter(monkeypatch, configs)
    monkeypatch.setattr(ams, "_APPLIED_KEY", None)
    info = ams.apply_model_scope(_muse_hf_config(), aiter_root=tmp_path)
    assert info["applied"] is False
    assert info["reason"] == "no_scoped_family_dir"
    assert configs.calls == []


def test_apply_model_scope_without_aiter_is_noop(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "aiter", None)
    monkeypatch.setitem(sys.modules, "aiter.jit.core", None)
    monkeypatch.setattr(ams, "_APPLIED_KEY", None)
    info = ams.apply_model_scope(_muse_hf_config(), aiter_root=tmp_path)
    assert info["applied"] is False
    assert info["reason"].startswith("aiter_import_failed:")
    reset = ams.reset_model_scope()
    assert reset["applied"] is False
    assert reset["reason"].startswith("reset_failed:")


def test_apply_model_scope_without_set_model_key_is_noop(tmp_path, monkeypatch):
    _install_fake_aiter(monkeypatch, object())
    monkeypatch.setattr(ams, "_APPLIED_KEY", None)
    info = ams.apply_model_scope(_muse_hf_config(), aiter_root=tmp_path)
    assert info["applied"] is False
    assert info["reason"] == "aiter_set_model_key_unavailable"


def test_apply_model_scope_set_model_key_failure_is_warning_noop(
    tmp_path, monkeypatch, caplog
):
    class _BoomConfigs(_FakeAiterConfigs):
        def set_model_key(self, key):
            raise RuntimeError("scope exploded")

    root = _family_dir(tmp_path)
    configs = _BoomConfigs()
    _install_fake_aiter(monkeypatch, configs)
    monkeypatch.setattr(ams, "_APPLIED_KEY", None)
    caplog.set_level(logging.WARNING, logger="atom.model_engine.aiter_model_scope")

    info = ams.apply_model_scope(_muse_hf_config(), aiter_root=root)
    assert info["applied"] is False
    assert info["reason"] == "set_model_key_failed:RuntimeError:scope exploded"
    assert ams._APPLIED_KEY is None
    assert "set_model_key('muse_spark_open') failed" in caplog.text


def test_hook_uses_simplified_aiter_configs_api():
    source = Path(ams.__file__).read_text(encoding="utf-8")
    assert "AITER_CONFIGS" in source
    assert "set_model_key" in source
    assert "aiter.ops.flydsl" not in source


def test_muse_spark_imports_without_flydsl(monkeypatch):
    from aiter_stub import atom_under_stubs

    with atom_under_stubs() as load:
        for name in list(sys.modules):
            if name == "flydsl" or name.startswith("flydsl."):
                monkeypatch.delitem(sys.modules, name, raising=False)
        monkeypatch.setitem(sys.modules, "flydsl", None)
        module = load("atom.models.muse_spark.model")
        assert hasattr(module, "MuseSparkForConditionalGeneration")
