# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`ATOM_EXTENSIONS` in vLLM, SGLang, and RTP-LLM plugin mode (runs in CPU CI)."""

import hashlib
import importlib.abc
import importlib.machinery
import os
import sys
import types

import pytest

from atom import extensions


class _StopAfterExtensions(RuntimeError):
    """Sentinel raised by stubbed downstream config/loader calls after hooks run."""


@pytest.fixture(autouse=True)
def clean_extension_state(monkeypatch):
    from atom.plugin import prepare as plugin_prepare

    monkeypatch.setattr(extensions, "_loaded", {})
    monkeypatch.setattr(extensions, "_factors", {})
    monkeypatch.setattr(extensions, "_keyed", False)
    from atom.plugin.sglang import register as sgl_reg
    from atom.plugin.vllm import register as vllm_reg

    monkeypatch.setattr(vllm_reg, "_PATCHED_VLLM_HASH_CLS", None)
    monkeypatch.setattr(sgl_reg, "_PATCHED_SGLANG_HASH_CLS", None)
    monkeypatch.setattr(
        plugin_prepare, "_CURRENT_FRAMEWORK", plugin_prepare._CURRENT_FRAMEWORK
    )
    # Record original presence/values inside pytest's monkeypatch so teardown
    # restores both initially present AND initially absent env vars (even when
    # production code mutates os.environ directly during a test).
    for name in ("ATOM_EXTENSIONS", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
        if name in os.environ:
            monkeypatch.delenv(name)
        else:
            monkeypatch.setenv(name, "")
            os.environ.pop(name, None)


def _point(name, fn, version="1.0"):
    dist = types.SimpleNamespace(version=version)
    return types.SimpleNamespace(
        name=name, value=f"pkg:{name}", dist=dist, load=lambda: fn
    )


def _installed(monkeypatch, *points):
    monkeypatch.setattr(extensions, "_entry_points", lambda: list(points))


def _load_fake_extensions(monkeypatch, *points, order: str | None = None):
    """Reset process extension state and load *points* through the real
    ``extensions.load_extensions()`` path."""
    monkeypatch.setattr(extensions, "_loaded", {})
    monkeypatch.setattr(extensions, "_factors", {})
    monkeypatch.setattr(extensions, "_keyed", False)
    _installed(monkeypatch, *points)
    names = order if order is not None else ",".join(p.name for p in points)
    monkeypatch.setenv("ATOM_EXTENSIONS", names)
    extensions.load_extensions()


def _stub_package(monkeypatch, prefix: str, make_attr):
    """Install a temporary MetaPathFinder for ``<prefix>`` and ``<prefix>.*``."""

    def _stub_getattr(attr):
        if attr.startswith("__") and attr.endswith("__"):
            raise AttributeError(attr)
        return make_attr(attr)

    class _PkgStubLoader(importlib.abc.Loader):
        def create_module(self, spec):
            mod = types.ModuleType(spec.name)
            mod.__path__ = []
            mod.__getattr__ = _stub_getattr
            monkeypatch.setitem(sys.modules, spec.name, mod)
            return mod

        def exec_module(self, module):
            pass

    class _PkgStubFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname == prefix or fullname.startswith(f"{prefix}."):
                return importlib.machinery.ModuleSpec(
                    fullname, _PkgStubLoader(), is_package=True
                )
            return None

    monkeypatch.setattr(sys, "meta_path", [_PkgStubFinder(), *sys.meta_path])


def _register_fake_installer(monkeypatch, arch: str, fn):
    from atom.models import registry

    mod_name = f"_fake_ext_installer_{arch}"
    mod = types.ModuleType(mod_name)
    mod.install = fn
    monkeypatch.setitem(sys.modules, mod_name, mod)
    monkeypatch.setitem(registry.mono_decode_installers, arch, f"{mod_name}.install")
    return f"{mod_name}.install"


def _stub_loader(monkeypatch, recorded_loads):
    loader_mod = types.ModuleType("atom.model_loader.loader")

    class _FakeWeightsMapper:
        def __init__(self, *args, **kwargs):
            pass

    def fake_load(*, model, config, **kwargs):
        recorded_loads.append((model, config, kwargs))
        return {"loaded.weight"}

    loader_mod.WeightsMapper = _FakeWeightsMapper
    loader_mod.load_model = lambda *args, **kwargs: None
    loader_mod.load_model_in_plugin_mode = fake_load
    monkeypatch.setitem(sys.modules, "atom.model_loader.loader", loader_mod)


def _install_fake_sglang_inductor(monkeypatch):
    class FakeInductorAdaptor:
        def compute_hash(self) -> str:
            return "abcdef0123"

        def initialize_cache(
            self, cache_dir: str, disable_cache: bool = False, prefix: str = ""
        ) -> None:
            if not disable_cache:
                os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(
                    cache_dir, "inductor"
                )
                os.environ["TRITON_CACHE_DIR"] = os.path.join(cache_dir, "triton")

    fake_sglang = types.ModuleType("sglang")
    fake_sglang.__path__ = []
    fake_srt = types.ModuleType("sglang.srt")
    fake_srt.__path__ = []
    fake_comp = types.ModuleType("sglang.srt.compilation")
    fake_comp.__path__ = []
    fake_iface = types.ModuleType("sglang.srt.compilation.compiler_interface")
    fake_iface.InductorAdaptor = FakeInductorAdaptor
    monkeypatch.setitem(sys.modules, "sglang", fake_sglang)
    monkeypatch.setitem(sys.modules, "sglang.srt", fake_srt)
    monkeypatch.setitem(sys.modules, "sglang.srt.compilation", fake_comp)
    monkeypatch.setitem(
        sys.modules, "sglang.srt.compilation.compiler_interface", fake_iface
    )
    return FakeInductorAdaptor


# -- vLLM plugin mode ----------------------------------------------------------------


def test_vllm_compile_hash_patch_keys_extensions_and_forwards_args(monkeypatch):
    from atom.plugin.vllm import register as vllm_reg

    seen_args = []

    class FakeVllmConfig:
        def compute_hash(self, include_version: bool = True) -> str:
            seen_args.append(include_version)
            return "0123456789" if include_version else "9876543210"

    fake_vllm = types.ModuleType("vllm")
    fake_vllm_config = types.ModuleType("vllm.config")
    fake_vllm_config.VllmConfig = FakeVllmConfig
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.config", fake_vllm_config)

    cfg = FakeVllmConfig()
    orig_compute_hash = FakeVllmConfig.compute_hash
    assert cfg.compute_hash() == "0123456789"
    assert cfg.compute_hash(include_version=False) == "9876543210"

    # Flag-off through real register_model() leaves VllmConfig.compute_hash untouched.
    monkeypatch.setattr(vllm_reg, "disable_vllm_plugin", False)
    monkeypatch.setattr(vllm_reg, "_set_plugin_mode", lambda: None)
    monkeypatch.setattr(
        "atom.plugin.vllm.kimi_k3_kda_autotune_patch.apply_vllm_kimi_k3_kda_autotune_patch",
        lambda: (_ for _ in ()).throw(_StopAfterExtensions("stop")),
    )
    with pytest.raises(_StopAfterExtensions):
        vllm_reg.register_model()
    assert FakeVllmConfig.compute_hash is orig_compute_hash

    # With extensions enabled, register_model() patches VllmConfig.compute_hash once.
    _installed(monkeypatch, _point("a", lambda: None), _point("b", lambda: None))
    monkeypatch.setenv("ATOM_EXTENSIONS", "a,b")
    with pytest.raises(_StopAfterExtensions):
        vllm_reg.register_model()
    wrapped = FakeVllmConfig.compute_hash
    assert wrapped is not orig_compute_hash
    vllm_reg._install_vllm_compile_hash_patch()
    assert FakeVllmConfig.compute_hash is wrapped

    h_ab = cfg.compute_hash()
    h_ab_nov = cfg.compute_hash(include_version=False)
    h_ab_pos = cfg.compute_hash(False)
    assert len(h_ab) == 10 and h_ab != "0123456789"
    assert len(h_ab_nov) == 10 and h_ab_nov not in ("9876543210", h_ab)
    assert h_ab_pos == h_ab_nov
    assert seen_args[-1] is False

    # Reversed load order produces a distinct cache key and hash.
    _load_fake_extensions(
        monkeypatch, _point("a", lambda: None), _point("b", lambda: None), order="b,a"
    )
    h_ba = cfg.compute_hash()
    assert h_ba != h_ab

    # Pure version bump (same extension set & order) produces a distinct hash.
    _load_fake_extensions(
        monkeypatch,
        _point("a", lambda: None, version="2.0"),
        _point("b", lambda: None),
    )
    h_ver = cfg.compute_hash()

    # Different compile-cache factors published via set_compile_cache_factor()
    # produce distinct hashes.
    _load_fake_extensions(
        monkeypatch,
        _point(
            "a",
            lambda: extensions.set_compile_cache_factor("a", "recipe-a"),
            version="2.0",
        ),
        _point("b", lambda: None),
    )
    h_fa = cfg.compute_hash()
    _load_fake_extensions(
        monkeypatch,
        _point(
            "a",
            lambda: extensions.set_compile_cache_factor("a", "recipe-b"),
            version="2.0",
        ),
        _point("b", lambda: None),
    )
    h_fb = cfg.compute_hash()
    assert len({h_ab, h_ba, h_ver, h_fa, h_fb}) == 5


# -- SGLang plugin mode --------------------------------------------------------------


def test_sglang_scope_compile_cache_uses_torch_default_dir_and_is_idempotent(
    monkeypatch, tmp_path
):
    from atom.plugin.sglang import register as sgl_reg

    _install_fake_sglang_inductor(monkeypatch)
    default_dir = str(tmp_path / "torch_default_inductor")
    monkeypatch.setattr(
        "torch._inductor.runtime.cache_dir_utils.default_cache_dir",
        lambda: default_dir,
    )

    # Flag-off: no extensions loaded -> env untouched.
    sgl_reg._scope_sglang_compile_cache()
    assert "TORCHINDUCTOR_CACHE_DIR" not in os.environ

    # Extension loaded with TORCHINDUCTOR_CACHE_DIR unset -> derives from default_cache_dir().
    _installed(
        monkeypatch,
        _point("a", lambda: extensions.set_compile_cache_factor("a", "r1")),
    )
    monkeypatch.setenv("ATOM_EXTENSIONS", "a")
    extensions.load_extensions()

    sgl_reg._scope_sglang_compile_cache()
    scoped = os.environ["TORCHINDUCTOR_CACHE_DIR"]
    assert os.path.dirname(scoped) == default_dir
    tag1 = os.path.basename(scoped)
    assert tag1.startswith("ext_") and len(tag1) == 14

    # Calling again does not double-append.
    sgl_reg._scope_sglang_compile_cache()
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == scoped

    # Different factor published via load_extensions() produces a distinct cache tag.
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", default_dir)
    _load_fake_extensions(
        monkeypatch,
        _point("a", lambda: extensions.set_compile_cache_factor("a", "r2")),
    )
    sgl_reg._scope_sglang_compile_cache()
    tag2 = os.path.basename(os.environ["TORCHINDUCTOR_CACHE_DIR"])
    assert tag2.startswith("ext_") and tag2 != tag1


def test_sglang_compile_hash_patch_isolates_inductor_and_triton_caches(
    monkeypatch, tmp_path
):
    from atom.plugin.sglang import register as sgl_reg

    FakeInductorAdaptor = _install_fake_sglang_inductor(monkeypatch)
    adaptor = FakeInductorAdaptor()
    orig_compute_hash = FakeInductorAdaptor.compute_hash

    sgl_reg._scope_sglang_compile_cache()
    assert FakeInductorAdaptor.compute_hash is orig_compute_hash
    assert adaptor.compute_hash() == "abcdef0123"

    _installed(
        monkeypatch,
        _point("a", lambda: extensions.set_compile_cache_factor("a", "r1")),
    )
    monkeypatch.setenv("ATOM_EXTENSIONS", "a")
    extensions.load_extensions()

    ext_tag = (
        "ext_"
        + hashlib.md5(
            str(("extensions", extensions.compile_cache_key())).encode(),
            usedforsecurity=False,
        ).hexdigest()[:10]
    )
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / ext_tag))

    sgl_reg._scope_sglang_compile_cache()
    patched = FakeInductorAdaptor.compute_hash
    assert patched is not orig_compute_hash
    sgl_reg._scope_sglang_compile_cache()
    assert FakeInductorAdaptor.compute_hash is patched

    h1 = adaptor.compute_hash()
    assert len(h1) == 10 and h1 != "abcdef0123"
    adaptor.initialize_cache(str(tmp_path / h1))
    inductor_1 = os.environ["TORCHINDUCTOR_CACHE_DIR"]
    triton_1 = os.environ["TRITON_CACHE_DIR"]

    _load_fake_extensions(
        monkeypatch,
        _point("a", lambda: extensions.set_compile_cache_factor("a", "r2")),
    )
    h2 = adaptor.compute_hash()
    assert len(h2) == 10 and h2 not in ("abcdef0123", h1)
    adaptor.initialize_cache(str(tmp_path / h2))
    inductor_2 = os.environ["TORCHINDUCTOR_CACHE_DIR"]
    triton_2 = os.environ["TRITON_CACHE_DIR"]

    assert inductor_2 != inductor_1
    assert triton_2 != triton_1


def test_sglang_compile_hash_patch_fails_loudly_if_inductor_adaptor_missing(
    monkeypatch,
):
    """Do not silently skip piecewise cache keying when an extension is loaded."""
    from atom.plugin.sglang import register as sgl_reg

    monkeypatch.setitem(sys.modules, "sglang.srt.compilation.compiler_interface", None)
    _installed(
        monkeypatch,
        _point("a", lambda: extensions.set_compile_cache_factor("a", "r1")),
    )
    monkeypatch.setenv("ATOM_EXTENSIONS", "a")
    extensions.load_extensions()

    with pytest.raises(ImportError):
        sgl_reg._scope_sglang_compile_cache()


def test_sglang_register_plugin_sets_framework_before_loading_extensions(
    monkeypatch, tmp_path
):
    from atom.plugin import prepare as plugin_prepare
    from atom.plugin.sglang import register as sgl_reg

    observed_sglang = []

    def ext_load():
        observed_sglang.append(plugin_prepare.is_sglang())
        extensions.set_compile_cache_factor("probe_ext", "r1")

    _stub_sglang_modules(monkeypatch)
    _install_fake_sglang_inductor(monkeypatch)
    base = str(tmp_path / "inductor")
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", base)
    _installed(monkeypatch, _point("probe_ext", ext_load))
    monkeypatch.setenv("ATOM_EXTENSIONS", "probe_ext")
    monkeypatch.setattr(sgl_reg, "setup_sglang_plugin_process", lambda *_a, **_kw: None)
    monkeypatch.setattr(sgl_reg, "_aiter_gpu_archs", lambda: None)
    monkeypatch.setattr(
        sgl_reg,
        "_install_model_config_quant_patch",
        lambda: (_ for _ in ()).throw(_StopAfterExtensions("stop after cache scope")),
    )

    with pytest.raises(_StopAfterExtensions):
        sgl_reg.register_plugin()
    assert observed_sglang == [True]
    scoped = os.environ["TORCHINDUCTOR_CACHE_DIR"]
    assert os.path.dirname(scoped) == base
    assert os.path.basename(scoped).startswith("ext_")


# -- RTP-LLM & shared prepare_model --------------------------------------------------


def test_rtpllm_prepare_model_loads_extensions_before_config_translation(monkeypatch):
    from atom.plugin import prepare as plugin_prepare

    called = []
    _installed(monkeypatch, _point("rtp_ext", lambda: called.append("loaded")))
    monkeypatch.setenv("ATOM_EXTENSIONS", "rtp_ext")
    monkeypatch.setattr(
        "atom.plugin.config.generate_atom_config_for_plugin_mode",
        lambda *_a, **_kw: (_ for _ in ()).throw(_StopAfterExtensions("stop")),
    )

    with pytest.raises(_StopAfterExtensions):
        plugin_prepare.prepare_model(config=object(), engine="rtpllm")
    assert called == ["loaded"]
    assert plugin_prepare.is_rtpllm()


def test_sglang_prepare_model_scopes_compile_cache(monkeypatch, tmp_path):
    """Exercise atom.plugin.sglang.prepare.prepare_model directly (not only legacy prepare)."""
    from aiter_stub import atom_under_stubs

    _stub_sglang_modules(monkeypatch)
    _install_fake_sglang_inductor(monkeypatch)
    base = str(tmp_path / "inductor")
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", base)
    _installed(
        monkeypatch,
        _point("sgl_ext", lambda: extensions.set_compile_cache_factor("sgl_ext", "r1")),
    )
    monkeypatch.setenv("ATOM_EXTENSIONS", "sgl_ext")

    with atom_under_stubs() as load_mod:
        sgl_prep = load_mod("atom.plugin.sglang.prepare")
        monkeypatch.setattr(
            "atom.plugin.config.generate_atom_config_for_plugin_mode",
            lambda *_a, **_kw: (_ for _ in ()).throw(_StopAfterExtensions("stop")),
        )
        with pytest.raises(_StopAfterExtensions):
            sgl_prep.prepare_model(
                config=types.SimpleNamespace(architectures=["Qwen3ForCausalLM"])
            )

    scoped = os.environ["TORCHINDUCTOR_CACHE_DIR"]
    assert os.path.dirname(scoped) == base
    assert os.path.basename(scoped).startswith("ext_")


def test_legacy_prepare_model_scopes_sglang_compile_cache(monkeypatch, tmp_path):
    from aiter_stub import atom_under_stubs

    _install_fake_sglang_inductor(monkeypatch)
    base = str(tmp_path / "inductor")
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", base)
    _installed(
        monkeypatch,
        _point("sgl_ext", lambda: extensions.set_compile_cache_factor("sgl_ext", "r1")),
    )
    monkeypatch.setenv("ATOM_EXTENSIONS", "sgl_ext")

    with atom_under_stubs() as load_mod:
        plugin_prepare = load_mod("atom.plugin.prepare")
        monkeypatch.setattr(
            "atom.plugin.config.generate_atom_config_for_plugin_mode",
            lambda *_a, **_kw: (_ for _ in ()).throw(_StopAfterExtensions("stop")),
        )
        with pytest.raises(_StopAfterExtensions):
            plugin_prepare.prepare_model(config=object(), engine="sglang")
    scoped = os.environ["TORCHINDUCTOR_CACHE_DIR"]
    assert os.path.dirname(scoped) == base
    assert os.path.basename(scoped).startswith("ext_")


# -- Post-load extension installer contract & wrapper behaviour ----------------------


def test_load_and_install_model_in_plugin_mode_contract(monkeypatch):
    from atom.plugin.prepare import load_and_install_model_in_plugin_mode

    loads = []
    _stub_loader(monkeypatch, loads)
    installed_calls = []

    def fake_installer(model, config, drafter, *, metadata_builder=None):
        installed_calls.append((model, config, drafter, metadata_builder))
        return ("wrapped", model)

    _register_fake_installer(monkeypatch, "FakeArch", fake_installer)
    cfg = types.SimpleNamespace(
        hf_config=types.SimpleNamespace(architectures=["FakeArch"])
    )
    model = object()

    # No extension loaded -> loads weights, leaves model untouched.
    loaded, out = load_and_install_model_in_plugin_mode(model, cfg, prefix="model.")
    assert loaded == {"loaded.weight"} and out is model and installed_calls == []

    # Target model -> installer runs on install_target and returns wrapped model.
    _load_fake_extensions(monkeypatch, _point("plugin_poc", lambda: None))
    outer = object()
    loaded, out = load_and_install_model_in_plugin_mode(
        outer,
        cfg,
        install_target=model,
        prefix="",
    )
    assert loaded == {"loaded.weight"} and out == ("wrapped", model)
    assert loads[-1][0] is outer
    assert installed_calls == [(model, cfg, None, None)]

    # allow_replace=False refuses loudly when installer returns a different instance.
    with pytest.raises(RuntimeError, match="cannot replace its model instance"):
        load_and_install_model_in_plugin_mode(
            outer, cfg, install_target=model, allow_replace=False, prefix=""
        )


def test_install_extension_model_skips_builtin_native_installer(monkeypatch):
    from atom.models import registry
    from atom.plugin.prepare import install_extension_model

    arch = "DeepseekV41ForCausalLM"
    native_qualname = registry._BUILTIN_MONO_DECODE_INSTALLERS[arch]
    monkeypatch.setitem(registry.mono_decode_installers, arch, native_qualname)

    def _boom(*_a, **_kw):
        raise AssertionError("built-in native mono installer must not run")

    monkeypatch.setattr("atom.utils.resolve_obj_by_qualname", lambda q: _boom)
    _load_fake_extensions(
        monkeypatch, _point("unrelated_ext", lambda: None, version="0.1.0")
    )
    model = object()
    cfg = types.SimpleNamespace(hf_config=types.SimpleNamespace(architectures=[arch]))

    assert install_extension_model(model, cfg) is model


def test_vllm_wrapper_load_weights_replaces_model_and_skips_drafts(monkeypatch):
    """Exercise real ATOMModelBase and ATOMForConditionalGeneration load_weights
    (loader stubbed) and confirm forward reaches the installed model while drafts skip.
    """
    from aiter_stub import atom_under_stubs

    loads = []
    _stub_loader(monkeypatch, loads)
    calls = []

    class WrappedModel:
        def __init__(self, inner):
            self.inner = inner

        def __call__(self, *args, **kwargs):
            return ("from-installed", args)

    def fake_installer(model, config, drafter, *, metadata_builder=None):
        calls.append((model, config, drafter, metadata_builder))
        return WrappedModel(model)

    _register_fake_installer(monkeypatch, "FakeVllmArch", fake_installer)
    _load_fake_extensions(monkeypatch, _point("plugin_poc", lambda: None))

    def _stub_getattr(attr):
        if attr.startswith("__") and attr.endswith("__"):
            raise AttributeError(attr)
        return type(attr, (), {})

    # Minimal vllm stubs so atom.plugin.vllm.model_wrapper imports on CPU CI.
    fake_vllm = types.ModuleType("vllm")
    fake_vllm.__path__ = []
    for name in (
        "vllm.config",
        "vllm.distributed",
        "vllm.forward_context",
        "vllm.model_executor",
        "vllm.model_executor.layers",
        "vllm.model_executor.layers.logits_processor",
        "vllm.model_executor.models",
        "vllm.model_executor.models.interfaces",
        "vllm.model_executor.models.interfaces_base",
        "vllm.model_executor.models.utils",
        "vllm.multimodal",
        "vllm.multimodal.inputs",
        "vllm.sequence",
    ):
        mod = types.ModuleType(name)
        mod.__path__ = []
        mod.__getattr__ = _stub_getattr
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)

    with atom_under_stubs() as load_mod:
        mw = load_mod("atom.plugin.vllm.model_wrapper")

    cfg = types.SimpleNamespace(
        hf_config=types.SimpleNamespace(architectures=["FakeVllmArch"]),
        speculative_config=None,
    )
    builder = object()
    orig_model = types.SimpleNamespace(name="orig")

    # 1. ATOMModelBase target path: replaces self.model and passes self._metadata_builder.
    owner = types.SimpleNamespace(
        model=orig_model,
        atom_config=cfg,
        model_arch="FakeVllmArch",
        _is_standalone_draft=False,
        is_spec_draft_model=False,
        is_eagle3_draft_model=False,
        is_mtp=False,
        is_eagle3=False,
        _metadata_builder=builder,
    )
    owner._load_and_install_model = types.MethodType(
        mw.ATOMModelBase._load_and_install_model, owner
    )
    loaded = mw.ATOMModelBase.load_weights(owner, [])
    assert loaded == {"loaded.weight"}
    assert isinstance(owner.model, WrappedModel) and owner.model.inner is orig_model
    assert owner.model("x") == ("from-installed", ("x",))
    assert calls == [(orig_model, cfg, None, builder)]

    # 2a. Standalone draft skips installer.
    calls.clear()
    draft_orig = types.SimpleNamespace(name="draft")
    draft_owner = types.SimpleNamespace(
        model=draft_orig,
        atom_config=cfg,
        vllm_config=types.SimpleNamespace(
            speculative_config=types.SimpleNamespace(
                model="/tmp/draft",
                draft_model_config=types.SimpleNamespace(
                    hf_config=cfg.hf_config, model="/tmp/draft"
                ),
            )
        ),
        model_arch="FakeVllmArch",
        _is_standalone_draft=True,
        is_spec_draft_model=True,
        is_eagle3_draft_model=False,
        _metadata_builder=None,
    )
    draft_owner._load_and_install_model = types.MethodType(
        mw.ATOMModelBase._load_and_install_model, draft_owner
    )
    mw.ATOMModelBase.load_weights(draft_owner, [])
    assert draft_owner.model is draft_orig and calls == []

    # 2b. MTP draft (model_arch in _MTP_DRAFT_MODEL_ARCHES) also skips installer.
    calls.clear()
    mtp_arch = next(iter(mw._MTP_DRAFT_MODEL_ARCHES))
    _register_fake_installer(monkeypatch, mtp_arch, fake_installer)
    mtp_cfg = types.SimpleNamespace(
        hf_config=types.SimpleNamespace(architectures=[mtp_arch]),
        speculative_config=None,
    )
    mtp_orig = types.SimpleNamespace(name="mtp")
    mtp_owner = types.SimpleNamespace(
        model=mtp_orig,
        atom_config=mtp_cfg,
        model_arch=mtp_arch,
        _is_standalone_draft=False,
        is_spec_draft_model=True,
        is_eagle3_draft_model=False,
        _metadata_builder=None,
    )
    mtp_owner._load_and_install_model = types.MethodType(
        mw.ATOMModelBase._load_and_install_model, mtp_owner
    )
    mw.ATOMModelBase.load_weights(mtp_owner, [])
    assert mtp_owner.model is mtp_orig and calls == []

    # 3. ATOMForConditionalGeneration (shared by kimi_k3, kimi_k25, qwen3_5 VLMs):
    # real nn.Module replacement snapshots AFTER load_weights so parameters rebound
    # during loading (e.g. online quant replacing weight & adding weight_scale) are
    # remapped accurately by identity without marking uninitialized params as loaded.
    import torch
    from torch import nn

    class InnerLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Parameter(torch.zeros(2))
            self.weight = nn.Parameter(torch.zeros(2))
            self.uninit = nn.Parameter(torch.zeros(2))

        def load_weights(self, weights):
            del weights
            # Simulate online quant rebinding weight and adding a new scale param.
            self.weight = nn.Parameter(torch.ones(2))
            self.weight_scale = nn.Parameter(torch.ones(1))
            return {"model.embed", "model.weight", "model.weight_scale"}

    class ModuleWrapper(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            return ("wrapped-module", x)

    _register_fake_installer(
        monkeypatch,
        "FakeVllmModuleArch",
        lambda m, c, d, *, metadata_builder=None: ModuleWrapper(m),
    )
    mod_cfg = types.SimpleNamespace(
        hf_config=types.SimpleNamespace(architectures=["FakeVllmModuleArch"]),
        speculative_config=None,
    )

    class OuterVLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = InnerLM()
            self.atom_config = mod_cfg
            self._metadata_builder = None
            self.is_spec_draft_model = False
            self.is_mtp = False
            self.is_eagle3 = False

    vlm_owner = OuterVLM()
    vlm_owner._load_and_install_model = types.MethodType(
        mw.ATOMModelBase._load_and_install_model, vlm_owner
    )
    loaded = mw.ATOMForConditionalGeneration.load_weights(vlm_owner, [])
    assert isinstance(vlm_owner.model, ModuleWrapper)
    assert vlm_owner.model("img") == ("wrapped-module", "img")
    # Strict vLLM loader check: original + rebound + newly added parameters all remap
    # to model.inner.*, while genuinely uninitialized parameter stays absent.
    all_names = {n for n, _ in vlm_owner.named_parameters()}
    assert loaded == {
        "model.inner.embed",
        "model.inner.weight",
        "model.inner.weight_scale",
    }
    assert all_names - loaded == {"model.inner.uninit"}

    # 3b. In-place child wrapping (returns same top-level model) also remaps
    # moved parameters accurately without marking uninitialized ones as loaded.
    class ProjWrapper(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

    def inplace_child_wrap(m, c, d, *, metadata_builder=None):
        m.proj = ProjWrapper(m.proj)
        return m

    _register_fake_installer(monkeypatch, "FakeVllmInPlaceChild", inplace_child_wrap)
    inplace_cfg = types.SimpleNamespace(
        hf_config=types.SimpleNamespace(architectures=["FakeVllmInPlaceChild"]),
        speculative_config=None,
    )

    class ChildLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(2, 2, bias=False)
            self.uninit = nn.Parameter(torch.zeros(2))

        def load_weights(self, weights):
            del weights
            return {"model.proj.weight"}

    class OuterChildVLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = ChildLM()
            self.atom_config = inplace_cfg
            self._metadata_builder = None
            self.is_spec_draft_model = False
            self.is_mtp = False
            self.is_eagle3 = False

    child_owner = OuterChildVLM()
    child_owner._load_and_install_model = types.MethodType(
        mw.ATOMModelBase._load_and_install_model, child_owner
    )
    orig_child_lm = child_owner.model
    loaded_child = mw.ATOMForConditionalGeneration.load_weights(child_owner, [])
    assert child_owner.model is orig_child_lm
    assert loaded_child == {"model.proj.inner.weight"}
    assert {n for n, _ in child_owner.named_parameters()} - loaded_child == {
        "model.uninit"
    }

    # 3c. ATOMForConditionalGeneration respects is_spec_draft_model=True and skips installer.
    vlm_draft = OuterChildVLM()
    vlm_draft.is_spec_draft_model = True
    vlm_draft._load_and_install_model = types.MethodType(
        mw.ATOMModelBase._load_and_install_model, vlm_draft
    )
    orig_proj = vlm_draft.model.proj
    mw.ATOMForConditionalGeneration.load_weights(vlm_draft, [])
    assert vlm_draft.model.proj is orig_proj

    # 4. V4.1 proxy reads through single handle `proxy.atom_v41_owner.model`:
    # run the real ATOMModelBase.__init__ (so production sets proxy.atom_v41_owner),
    # replace wrapper.model via _load_and_install_model, then run the real
    # AtomDeepseekV41ProxyMetadataBuilder._build_and_attach and assert it stages
    # the installed replacement model rather than the pre-install model.
    class _VllmStubMeta(type):
        def __getattr__(cls, name):
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            return name

    _stub_package(
        monkeypatch,
        "vllm",
        lambda attr: _VllmStubMeta(attr, (), {"__init__": lambda self, *a, **kw: None}),
    )
    offload_mod = types.ModuleType("atom.plugin.vllm.kv_transfer.offload_config")
    offload_mod.remember_page_geometry = lambda cfg: None
    monkeypatch.setitem(
        sys.modules, "atom.plugin.vllm.kv_transfer.offload_config", offload_mod
    )
    v41_bridge = load_mod("atom.plugin.vllm.deepseek_v41_bridge")
    staged_models = []
    bound_models = []
    v41_proxy = types.SimpleNamespace(_atom_v4_profiling_kv_cache=False)
    v41_hf_cfg = types.SimpleNamespace(architectures=["DeepseekV41ForCausalLM"])
    v41_atom_cfg = types.SimpleNamespace(
        hf_config=v41_hf_cfg,
        quant_config=types.SimpleNamespace(
            remap_layer_name=lambda *a, **kw: None,
            apply_exclude_name_mapping=lambda *a, **kw: None,
            apply_default_exclude_layers=lambda *a, **kw: None,
        ),
    )
    v41_orig_model = nn.Linear(2, 2, bias=False)
    v41_orig_model.atom_config = v41_atom_cfg
    v41_installed_model = nn.Linear(2, 2, bias=False)
    v41_builder_sentinel = object()
    v41_installer_builders = []
    _register_fake_installer(
        monkeypatch,
        "DeepseekV41ForCausalLM",
        lambda m, c, d, *, metadata_builder=None: (
            v41_installer_builders.append(metadata_builder),
            v41_installed_model,
        )[1],
    )
    v41_overrides_mod = types.ModuleType("atom.plugin.vllm.v41_core_overrides")
    v41_overrides_mod.apply_v41_eager_break = lambda *a, **kw: None
    v41_overrides_mod.install_vllm_engram_staging = lambda *a, **kw: None
    monkeypatch.setitem(
        sys.modules, "atom.plugin.vllm.v41_core_overrides", v41_overrides_mod
    )
    v41_plat_mod = types.ModuleType("atom.plugin.vllm.platform")
    v41_plat_mod.enforce_deepseek_v41_constraints = lambda *a, **kw: None
    monkeypatch.setitem(sys.modules, "atom.plugin.vllm.platform", v41_plat_mod)
    v41_rt_mod = types.ModuleType("atom.plugin.vllm.vllm_runtime")
    v41_rt_mod.graphs_enabled = lambda *a, **kw: False
    monkeypatch.setitem(sys.modules, "atom.plugin.vllm.vllm_runtime", v41_rt_mod)
    monkeypatch.setattr(
        v41_bridge, "register_deepseek_v41_proxy_layer", lambda *a, **kw: None
    )
    monkeypatch.setattr(
        v41_bridge,
        "make_deepseek_v41_metadata_builder",
        lambda *a, **kw: v41_builder_sentinel,
    )
    monkeypatch.setattr(
        mw, "_maybe_register_v41_state_checkpoints", lambda *a, **kw: None
    )
    monkeypatch.setattr(
        mw, "generate_atom_config_for_plugin_mode", lambda cfg: v41_atom_cfg
    )
    monkeypatch.setattr(mw, "_prepare_env", lambda *a, **kw: None)
    monkeypatch.setattr(
        mw, "_get_atom_model_cls", lambda arch: (lambda cfg: v41_orig_model)
    )
    monkeypatch.setattr(
        mw, "_patch_required_act_dtype_post_load_hooks", lambda *a, **kw: 0
    )
    monkeypatch.setattr(mw, "get_pp_group", lambda: None)
    monkeypatch.setattr(mw, "get_tp_group", lambda: None)
    monkeypatch.setattr(
        mw.ATOMModelBase, "_register_indexer_caches_with_vllm", lambda self: None
    )
    v41_cfg = types.SimpleNamespace(
        model_config=types.SimpleNamespace(
            architectures=["DeepseekV41ForCausalLM"],
            hf_config=v41_hf_cfg,
            dtype=torch.float32,
            multimodal_config=None,
        ),
        speculative_config=None,
        cache_config=types.SimpleNamespace(),
        device_config=types.SimpleNamespace(device=torch.device("cpu")),
        parallel_config=types.SimpleNamespace(),
        quant_config=None,
        compilation_config=types.SimpleNamespace(
            static_forward_context={
                v41_bridge.ATOM_DEEPSEEK_V41_PROXY_LAYER_NAME: v41_proxy
            }
        ),
    )
    v41_wrapper = mw.ATOMModelBase(vllm_config=v41_cfg)
    assert v41_proxy.atom_v41_owner is v41_wrapper
    v41_wrapper._load_and_install_model(lambda: {"model.weight"})
    assert v41_wrapper.model is v41_installed_model
    assert v41_installer_builders == [v41_builder_sentinel]
    monkeypatch.setattr(
        v41_bridge, "snapshot_v41_batch", lambda _, page_group=None: object()
    )
    monkeypatch.setattr(
        v41_bridge,
        "bind_deepseek_v41_proxy_cache",
        lambda m, b, *_a: (bound_models.append((b, m)), True)[1],
    )
    monkeypatch.setattr(
        v41_bridge, "_v41_store_last_steps_decode_keeps", lambda *_: None
    )
    monkeypatch.setattr(
        v41_bridge,
        "_v41_stage_outside_forward",
        lambda b, m, *_a, **_kw: (staged_models.append((b, m)), object())[1],
    )
    monkeypatch.setattr(
        v41_bridge, "_v41_state_checkpoints_around_forward", lambda *_: None
    )
    v41_bridge.AtomDeepseekV41ProxyMetadataBuilder._build_and_attach(
        types.SimpleNamespace(vllm_config=v41_cfg),
        types.SimpleNamespace(),
        capturing=False,
    )
    assert bound_models == [(v41_builder_sentinel, v41_installed_model)]
    assert staged_models == [(v41_builder_sentinel, v41_installed_model)]
    assert staged_models[0][1] is not v41_orig_model

    # 5. EAGLE3 target re-runs _enable_eagle3_target_interface and refreshes
    # real _expose_spec_decode_attrs(refresh=True) on replacement (updating lm_head),
    # and MTP target refreshes lm_head even on in-place head swap.
    class EagleModel(nn.Module):
        def __init__(self, tag):
            super().__init__()
            self.tag = tag
            self.w = nn.Parameter(torch.zeros(2))
            self.lm_head = nn.Linear(2, 2, bias=False)

        def set_aux_hidden_state_layers(self, layers):
            return (self.tag, layers)

        def get_eagle3_aux_hidden_state_layers(self):
            return (1, 2)

    orig_eagle = EagleModel("orig")
    installed_eagle = EagleModel("installed")
    _register_fake_installer(
        monkeypatch,
        "FakeVllmEagleArch",
        lambda m, c, d, *, metadata_builder=None: installed_eagle,
    )
    eagle_cfg = types.SimpleNamespace(
        hf_config=types.SimpleNamespace(architectures=["FakeVllmEagleArch"])
    )
    eagle_owner = types.SimpleNamespace(
        model=orig_eagle,
        atom_config=eagle_cfg,
        _metadata_builder=None,
        model_arch="FakeVllmEagleArch",
        supports_eagle3=True,
        is_eagle3=True,
        is_mtp=False,
        is_spec_draft_model=False,
        is_dspark=False,
        lm_head=orig_eagle.lm_head,
        _WEIGHT_SHARED_ATTRS=mw.ATOMModelBase._WEIGHT_SHARED_ATTRS,
        _INNER_MODEL_ATTRS=mw.ATOMModelBase._INNER_MODEL_ATTRS,
        set_aux_hidden_state_layers=orig_eagle.set_aux_hidden_state_layers,
    )
    eagle_owner._inner_model_chain = types.MethodType(
        mw.ATOMModelBase._inner_model_chain, eagle_owner
    )
    eagle_owner._expose_spec_decode_attrs = types.MethodType(
        mw.ATOMModelBase._expose_spec_decode_attrs, eagle_owner
    )
    eagle_owner._enable_eagle3_target_interface = types.MethodType(
        mw.ATOMModelBase._enable_eagle3_target_interface, eagle_owner
    )
    eagle_owner._resolve_eagle3_aux_hidden_state_layers = lambda: (1, 2)
    mw.ATOMModelBase._load_and_install_model(eagle_owner, lambda: {"model.w"})
    assert eagle_owner.model is installed_eagle
    assert eagle_owner.set_aux_hidden_state_layers.__self__ is installed_eagle
    assert eagle_owner.lm_head is installed_eagle.lm_head
    assert eagle_owner.lm_head is not orig_eagle.lm_head

    # 5b. MTP target with nested inner backbone: initial _expose_spec_decode_attrs
    # mirrors inner.embed_tokens onto outer model as a non-module alias; an in-place
    # installer wrapping lm_head (reusing the loaded Parameter) and swapping
    # inner.embed_tokens must refresh BOTH aliases and keep the loaded weight record,
    # while a fresh uninitialized parameter at the same name is NOT falsely marked loaded.
    class InnerBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Linear(2, 2, bias=False)

    class NestedMtpModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = InnerBackbone()
            self.lm_head = nn.Linear(2, 2, bias=False)

    class ReusingHead(nn.Module):
        def __init__(self, weight_param: nn.Parameter):
            super().__init__()
            self.weight = weight_param

    new_mtp_embed = nn.Linear(2, 2, bias=False)
    reused_heads: list[nn.Module] = []

    def inplace_mtp_head(m, c, d, *, metadata_builder=None):
        m.model.embed_tokens = new_mtp_embed
        wrapped = ReusingHead(m.lm_head.weight)
        reused_heads.append(wrapped)
        m.lm_head = wrapped
        return m

    _register_fake_installer(monkeypatch, "FakeVllmMtpTarget", inplace_mtp_head)
    mtp_t_model = NestedMtpModel()
    mtp_t_owner = types.SimpleNamespace(
        model=mtp_t_model,
        atom_config=types.SimpleNamespace(
            hf_config=types.SimpleNamespace(architectures=["FakeVllmMtpTarget"])
        ),
        _metadata_builder=None,
        model_arch="FakeVllmMtpTarget",
        supports_eagle3=False,
        is_eagle3=False,
        is_mtp=True,
        is_spec_draft_model=False,
        is_dspark=False,
        _WEIGHT_SHARED_ATTRS=mw.ATOMModelBase._WEIGHT_SHARED_ATTRS,
        _INNER_MODEL_ATTRS=mw.ATOMModelBase._INNER_MODEL_ATTRS,
    )
    mtp_t_owner._inner_model_chain = types.MethodType(
        mw.ATOMModelBase._inner_model_chain, mtp_t_owner
    )
    mtp_t_owner._expose_spec_decode_attrs = types.MethodType(
        mw.ATOMModelBase._expose_spec_decode_attrs, mtp_t_owner
    )
    # Initial mirror (as __init__ runs) puts stale non-module aliases on model & owner.
    mtp_t_owner._expose_spec_decode_attrs()
    assert mtp_t_model.embed_tokens is not new_mtp_embed
    remapped_mtp = mw.ATOMModelBase._load_and_install_model(
        mtp_t_owner, lambda: {"model.lm_head.weight"}
    )
    assert mtp_t_owner.lm_head is reused_heads[0]
    assert mtp_t_model.embed_tokens is new_mtp_embed
    assert remapped_mtp == {"model.lm_head.weight"}

    # Strict identity check: replacing lm_head with a fresh uninitialized Parameter
    # at the same name must NOT falsely mark it loaded.
    _register_fake_installer(
        monkeypatch,
        "FakeVllmMtpFreshUninit",
        lambda m, c, d, *, metadata_builder=None: (
            setattr(m, "lm_head", nn.Linear(2, 2, bias=False)),
            m,
        )[1],
    )
    fresh_owner = types.SimpleNamespace(
        model=NestedMtpModel(),
        atom_config=types.SimpleNamespace(
            hf_config=types.SimpleNamespace(architectures=["FakeVllmMtpFreshUninit"])
        ),
        _metadata_builder=None,
        is_spec_draft_model=False,
        is_mtp=False,
        is_eagle3=False,
    )
    assert (
        mw.ATOMModelBase._load_and_install_model(
            fresh_owner, lambda: {"model.lm_head.weight"}
        )
        == set()
    )

    # 5c. DeepSeek-V4 style inner.embed -> model.embedding and inner.head -> model.lm_head -> self.lm_head refresh.
    class V4HeadBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Linear(2, 2, bias=False)
            self.head = nn.Linear(2, 2, bias=False)

    class V4HeadModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = V4HeadBackbone()

    new_v4_embed = nn.Linear(2, 2, bias=False)
    new_v4_head = nn.Linear(2, 2, bias=False)

    def swap_v4_embed_and_head(m, c, d, *, metadata_builder=None):
        m.model.embed = new_v4_embed
        m.model.head = new_v4_head
        return m

    _register_fake_installer(monkeypatch, "FakeVllmV4Head", swap_v4_embed_and_head)
    v4h_model = V4HeadModel()
    v4h_owner = types.SimpleNamespace(
        model=v4h_model,
        atom_config=types.SimpleNamespace(
            hf_config=types.SimpleNamespace(architectures=["FakeVllmV4Head"])
        ),
        _metadata_builder=None,
        model_arch="FakeVllmV4Head",
        supports_eagle3=False,
        is_eagle3=False,
        is_mtp=True,
        is_spec_draft_model=False,
        is_dspark=False,
        _WEIGHT_SHARED_ATTRS=mw.ATOMModelBase._WEIGHT_SHARED_ATTRS,
        _INNER_MODEL_ATTRS=mw.ATOMModelBase._INNER_MODEL_ATTRS,
    )
    v4h_owner._inner_model_chain = types.MethodType(
        mw.ATOMModelBase._inner_model_chain, v4h_owner
    )
    v4h_owner._expose_spec_decode_attrs = types.MethodType(
        mw.ATOMModelBase._expose_spec_decode_attrs, v4h_owner
    )
    v4h_owner._expose_spec_decode_attrs()
    assert v4h_model.embedding is not new_v4_embed
    assert v4h_owner.lm_head is not new_v4_head
    mw.ATOMModelBase._load_and_install_model(
        v4h_owner, lambda: {"model.model.head.weight"}
    )
    assert v4h_model.embedding is new_v4_embed
    assert v4h_model.lm_head is new_v4_head
    assert v4h_owner.lm_head is new_v4_head

    # 6. DeepSeek-V4 proxy._atom_v4_bind reads self.model dynamically so
    # post-load model replacement binds the installed model, not the pre-install one.
    bound_v4_models = []
    v4_proxy = types.SimpleNamespace()
    v4_hf_cfg = types.SimpleNamespace(architectures=["DeepseekV4ForCausalLM"])
    v4_atom_cfg = types.SimpleNamespace(
        hf_config=v4_hf_cfg,
        quant_config=types.SimpleNamespace(
            remap_layer_name=lambda *a, **kw: None,
            apply_exclude_name_mapping=lambda *a, **kw: None,
            apply_default_exclude_layers=lambda *a, **kw: None,
        ),
    )
    v4_orig_model = nn.Linear(2, 2, bias=False)
    v4_orig_model.atom_config = v4_atom_cfg
    v4_installed_model = nn.Linear(2, 2, bias=False)
    _register_fake_installer(
        monkeypatch,
        "DeepseekV4ForCausalLM",
        lambda m, c, d, *, metadata_builder=None: v4_installed_model,
    )
    v4_bridge_mod = types.ModuleType("atom.plugin.vllm.deepseek_v4_bridge")
    v4_bridge_mod.ATOM_DEEPSEEK_V4_PROXY_LAYER_NAME = "v4_proxy"
    v4_bridge_mod.check_deepseek_v4_model_runner = lambda *a, **kw: None
    v4_bridge_mod.deepseek_v4_draft_proxy_layer_name = lambda *a, **kw: "v4_draft"
    v4_bridge_mod.register_deepseek_v4_proxy_layer = lambda *a, **kw: v4_proxy
    v4_bridge_mod.bind_deepseek_v4_proxy_cache_views = (
        lambda model, cfg, name: bound_v4_models.append((model, name))
    )
    monkeypatch.setitem(
        sys.modules, "atom.plugin.vllm.deepseek_v4_bridge", v4_bridge_mod
    )
    v4_ckpt_mod = types.ModuleType("atom.plugin.vllm.deepseek_v4_state_checkpoint")
    v4_ckpt_mod.deepseek_v4_state_checkpoints_on = lambda *a, **kw: False
    v4_ckpt_mod.deepseek_v4_state_checkpoint_copy_funcs = lambda *a, **kw: None
    v4_ckpt_mod.register_deepseek_v4_state_checkpoint_layers = lambda *a, **kw: None
    monkeypatch.setitem(
        sys.modules, "atom.plugin.vllm.deepseek_v4_state_checkpoint", v4_ckpt_mod
    )
    offload_mod = types.ModuleType("atom.plugin.vllm.kv_transfer.offload_config")
    offload_mod.remember_page_geometry = lambda cfg: None
    monkeypatch.setitem(
        sys.modules, "atom.plugin.vllm.kv_transfer.offload_config", offload_mod
    )
    monkeypatch.setattr(
        mw, "generate_atom_config_for_plugin_mode", lambda cfg: v4_atom_cfg
    )
    monkeypatch.setattr(mw, "_maybe_set_v4_expert_dtype", lambda *a, **kw: None)
    monkeypatch.setattr(mw, "_prepare_env", lambda *a, **kw: None)
    monkeypatch.setattr(
        mw, "_get_atom_model_cls", lambda arch: (lambda cfg: v4_orig_model)
    )
    monkeypatch.setattr(
        mw, "_patch_required_act_dtype_post_load_hooks", lambda *a, **kw: 0
    )
    monkeypatch.setattr(mw, "get_pp_group", lambda: None)
    monkeypatch.setattr(mw, "get_tp_group", lambda: None)
    monkeypatch.setattr(
        mw.ATOMModelBase, "_register_indexer_caches_with_vllm", lambda self: None
    )
    v4_vllm_cfg = types.SimpleNamespace(
        model_config=types.SimpleNamespace(
            architectures=["DeepseekV4ForCausalLM"],
            hf_config=v4_hf_cfg,
            dtype=torch.float32,
            multimodal_config=None,
        ),
        speculative_config=None,
        cache_config=types.SimpleNamespace(),
        device_config=types.SimpleNamespace(device=torch.device("cpu")),
        parallel_config=types.SimpleNamespace(),
        quant_config=None,
        compilation_config=types.SimpleNamespace(static_forward_context={}),
    )
    v4_wrapper = mw.ATOMModelBase(vllm_config=v4_vllm_cfg)
    assert v4_wrapper.model is v4_orig_model
    v4_wrapper._load_and_install_model(lambda: {"model.weight"})
    assert v4_wrapper.model is v4_installed_model
    v4_proxy._atom_v4_bind()
    assert bound_v4_models == [(v4_installed_model, "v4_proxy")]


def test_vllm_standalone_eagle3_draft_config_is_not_pp_split(monkeypatch):
    """The real ATOMModelBase.__init__ standalone-draft branch flags the draft's
    Config, so its compile key does not split the draft's one layer by the
    target's VLLM_PP_LAYER_PARTITION, which would raise at its first compile."""
    import torch
    from aiter_stub import atom_under_stubs
    from conftest import atom_config_double

    from atom.config import Config
    from atom.plugin.config import PluginConfig

    class _VllmStubMeta(type):
        def __getattr__(cls, name):
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            return name

    _stub_package(
        monkeypatch,
        "vllm",
        lambda attr: _VllmStubMeta(attr, (), {"__init__": lambda self, *a, **kw: None}),
    )
    # vLLM tags the drafter's compile: `_select_model_arch` reads it here.
    import vllm.compilation

    backends = types.ModuleType("vllm.compilation.backends")
    backends.model_tag = "eagle_head"
    monkeypatch.setattr(vllm.compilation, "backends", backends, raising=False)
    offload_mod = types.ModuleType("atom.plugin.vllm.kv_transfer.offload_config")
    offload_mod.remember_page_geometry = lambda cfg: None
    monkeypatch.setitem(
        sys.modules, "atom.plugin.vllm.kv_transfer.offload_config", offload_mod
    )
    with atom_under_stubs() as load_mod:
        mw = load_mod("atom.plugin.vllm.model_wrapper")

    vllm_parallel = types.SimpleNamespace(
        pipeline_parallel_size=2, compute_hash=lambda: "vllm-parallel"
    )
    quant = types.SimpleNamespace(
        remap_layer_name=lambda *a, **kw: None,
        apply_exclude_name_mapping=lambda *a, **kw: None,
        apply_default_exclude_layers=lambda *a, **kw: None,
        compute_hash=lambda: "quant",
    )
    # What `_generate_atom_config_from_vllm_config` returns: vLLM's
    # parallel_config, the target's hf_config until the wrapper swaps it.
    monkeypatch.setattr(
        mw,
        "_generate_atom_config_from_vllm_config",
        lambda cfg: atom_config_double(
            parallel_config=cfg.parallel_config,
            quant_config=quant,
            plugin_config=PluginConfig(is_plugin_mode=True, is_vllm=True),
        ),
    )
    monkeypatch.setattr(mw, "_prepare_env", lambda *a, **kw: None)

    class _Built(Exception):
        pass

    built = []

    def _draft_model(atom_config, **kwargs):
        built.append(atom_config)
        raise _Built

    monkeypatch.setattr(mw, "_get_atom_model_cls", lambda arch: _draft_model)
    draft_hf = types.SimpleNamespace(
        num_hidden_layers=1, architectures=["Eagle3LlamaForCausalLM"]
    )
    target_hf = types.SimpleNamespace(
        num_hidden_layers=61, architectures=["LlamaForCausalLM"]
    )
    vllm_cfg = types.SimpleNamespace(
        model_config=types.SimpleNamespace(
            architectures=["LlamaForCausalLM"],
            hf_config=target_hf,
            get_num_layers=lambda parallel_config: 31,
        ),
        speculative_config=types.SimpleNamespace(
            method="eagle3",
            draft_model_config=types.SimpleNamespace(
                architectures=["Eagle3LlamaForCausalLM"], hf_config=draft_hf
            ),
        ),
        cache_config=types.SimpleNamespace(),
        device_config=types.SimpleNamespace(device=torch.device("cpu")),
        parallel_config=vllm_parallel,
        quant_config=None,
        compilation_config=types.SimpleNamespace(static_forward_context={}),
    )
    with pytest.raises(_Built):
        mw.ATOMModelBase(vllm_config=vllm_cfg)

    (draft_config,) = built
    assert draft_config.hf_config is draft_hf
    assert draft_config.plugin_config.vllm_standalone_draft
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "30,31")
    seen = []
    real_md5 = hashlib.md5

    def spy(data, **kwargs):
        seen.append(data.decode())
        return real_md5(data, **kwargs)

    monkeypatch.setattr(hashlib, "md5", spy)
    Config.compute_hash(draft_config)
    assert "'pp_layers'" not in seen[-1]


def _stub_sglang_modules(monkeypatch):
    """Install a temporary MetaPathFinder for ``sglang.*`` so SGLang model
    wrappers import cleanly on CPU CI without leaking stubs after the test."""
    _stub_package(
        monkeypatch,
        "sglang",
        lambda attr: type(attr, (), {"__post_init__": lambda self: None}),
    )


def test_sglang_wrappers_load_weights_install_on_forward_target(monkeypatch):
    """Exercise the REAL load_weights methods of SGLang wrappers (loader stubbed):
    - base_model_wrapper replaces self.model and rebinds logits_head/skip_all_gather/TBO;
    - qwen4_exp keeps non-registering _atom_lm, runs in-place installers, and refuses replacements;
    - kimi_k25 passes language_model._atom_lm (not outer wrapper) and keeps non-registering alias;
    - qwen3_5 runs in-place installers inside plugin_runtime_scope and refuses replacements.
    """
    from aiter_stub import atom_under_stubs

    from atom.plugin import prepare as plugin_prepare

    loads = []
    _stub_loader(monkeypatch, loads)
    _stub_sglang_modules(monkeypatch)
    _load_fake_extensions(monkeypatch, _point("plugin_poc", lambda: None))

    sglang_seen = []

    class ReplacedLM:
        def __init__(self, inner):
            self.inner = inner
            self.model = types.SimpleNamespace(tag="replaced_inner_model")
            self.lm_head = types.SimpleNamespace(tag="replaced_lm_head")
            self.start_layer = 2
            self.end_layer = 18

        def __call__(self, *args, **kwargs):
            return ("installed_lm_called", args)

    def replacing_installer(model, config, drafter, *, metadata_builder=None):
        sglang_seen.append(plugin_prepare.is_sglang())
        return ReplacedLM(model)

    _register_fake_installer(monkeypatch, "FakeSglArch", replacing_installer)
    cfg = types.SimpleNamespace(
        hf_config=types.SimpleNamespace(architectures=["FakeSglArch"]),
        enable_dp_attention=False,
    )

    with atom_under_stubs() as load_mod:
        base_mod = load_mod("atom.plugin.sglang.models.base_model_wrapper")
        q4_mod = load_mod("atom.plugin.sglang.models.qwen4_exp")
        k25_mod = load_mod("atom.plugin.sglang.models.kimi_k25")
        q35_mod = load_mod("atom.plugin.sglang.models.qwen3_5")

    # 1. _AtomCausalLMBaseForSglang.load_weights: target replaces self.model,
    # refreshes logits_head and atom_tbo_wrapper.
    orig_base = types.SimpleNamespace(
        tag="orig_base", lm_head=types.SimpleNamespace(tag="orig_head")
    )
    tbo_rebuilt = []
    monkeypatch.setattr(
        base_mod,
        "SGLangPluginUBatchWrapper",
        lambda m: (tbo_rebuilt.append(m), types.SimpleNamespace(model=m))[1],
    )
    rebuilt_processors = []
    created_processors = []

    def make_logits_proc(config, *, skip_all_gather):
        rebuilt_processors.append(skip_all_gather)
        proc = object()
        created_processors.append(proc)
        return proc

    monkeypatch.setattr(base_mod, "LogitsProcessor", make_logits_proc)
    orig_proc = object()
    base_owner = types.SimpleNamespace(
        config=types.SimpleNamespace(),
        model=orig_base,
        logits_head=orig_base.lm_head,
        logits_processor=orig_proc,
        _logits_skip_all_gather=True,
        atom_tbo_wrapper=types.SimpleNamespace(model=orig_base),
        atom_config=cfg,
        model_arch="FakeSglArch",
        _is_mtp_draft=False,
    )
    base_owner._resolve_logits_head = types.MethodType(
        base_mod._AtomCausalLMBaseForSglang._resolve_logits_head, base_owner
    )
    base_owner._rebind_logits_head = types.MethodType(
        base_mod._AtomCausalLMBaseForSglang._rebind_logits_head, base_owner
    )
    loaded = base_mod._AtomCausalLMBaseForSglang.load_weights(base_owner, [])
    assert loaded == {"loaded.weight"}
    assert isinstance(base_owner.model, ReplacedLM)
    assert base_owner.model("tok") == ("installed_lm_called", ("tok",))
    assert base_owner.logits_head is base_owner.model.lm_head
    assert base_owner.start_layer == 2 and base_owner.end_layer == 18
    assert base_owner._logits_skip_all_gather is False
    assert rebuilt_processors == [False]
    assert base_owner.logits_processor is created_processors[-1]
    assert base_owner.logits_processor is not orig_proc
    assert base_owner.atom_tbo_wrapper.model is base_owner.model
    assert tbo_rebuilt == [base_owner.model]
    assert sglang_seen == [True]

    # 1b. When the installed model keeps the same head kind (skip_all_gather
    # unchanged), LogitsProcessor is NOT rebuilt.
    rebuilt_processors.clear()
    same_kind_proc = base_owner.logits_processor
    same_kind_owner = types.SimpleNamespace(
        config=types.SimpleNamespace(),
        model=orig_base,
        logits_head=orig_base.lm_head,
        logits_processor=same_kind_proc,
        _logits_skip_all_gather=False,
        atom_tbo_wrapper=None,
        atom_config=cfg,
        model_arch="FakeSglArch",
        _is_mtp_draft=False,
    )
    same_kind_owner._resolve_logits_head = types.MethodType(
        base_mod._AtomCausalLMBaseForSglang._resolve_logits_head, same_kind_owner
    )
    same_kind_owner._rebind_logits_head = types.MethodType(
        base_mod._AtomCausalLMBaseForSglang._rebind_logits_head, same_kind_owner
    )
    base_mod._AtomCausalLMBaseForSglang.load_weights(same_kind_owner, [])
    assert rebuilt_processors == []
    assert same_kind_owner.logits_processor is same_kind_proc
    assert same_kind_owner.logits_head is same_kind_owner.model.lm_head

    # 1c. When the installed model switches to compute_logits (skip_all_gather
    # flips False -> True), LogitsProcessor IS rebuilt with skip_all_gather=True.
    rebuilt_processors.clear()
    created_processors.clear()
    compute_logits_model = types.SimpleNamespace(compute_logits=lambda h: h)
    _register_fake_installer(
        monkeypatch,
        "FakeSglComputeLogits",
        lambda m, c, d, *, metadata_builder=None: compute_logits_model,
    )
    cl_cfg = types.SimpleNamespace(
        hf_config=types.SimpleNamespace(architectures=["FakeSglComputeLogits"]),
        enable_dp_attention=False,
    )
    cl_orig_proc = object()
    cl_owner = types.SimpleNamespace(
        config=types.SimpleNamespace(),
        model=orig_base,
        logits_head=orig_base.lm_head,
        logits_processor=cl_orig_proc,
        _logits_skip_all_gather=False,
        atom_tbo_wrapper=None,
        atom_config=cl_cfg,
        model_arch="FakeSglComputeLogits",
        _is_mtp_draft=False,
    )
    cl_owner._resolve_logits_head = types.MethodType(
        base_mod._AtomCausalLMBaseForSglang._resolve_logits_head, cl_owner
    )
    cl_owner._rebind_logits_head = types.MethodType(
        base_mod._AtomCausalLMBaseForSglang._rebind_logits_head, cl_owner
    )
    base_mod._AtomCausalLMBaseForSglang.load_weights(cl_owner, [])
    assert cl_owner._logits_skip_all_gather is True
    assert rebuilt_processors == [True]
    assert cl_owner.logits_processor is created_processors[-1]
    assert cl_owner.logits_processor is not cl_orig_proc

    # 1d. enable_dp_attention=True forces skip_all_gather=True even with plain lm_head.
    dp_owner = types.SimpleNamespace(
        model_arch="FakeSglArch",
        atom_config=types.SimpleNamespace(enable_dp_attention=True),
    )
    head_dp, skip_dp = base_mod._AtomCausalLMBaseForSglang._resolve_logits_head(
        dp_owner, orig_base
    )
    assert head_dp is orig_base.lm_head and skip_dp is True

    # 2. Qwen4ExpForConditionalGeneration.load_weights with real nn.Module:
    # (a) Flag-off keeps _atom_lm as a non-registering __dict__ alias (no duplicate _modules/state_dict).
    from torch import nn

    class FakeAtomLM(nn.Module):
        def __init__(self, tag):
            super().__init__()
            self.model = nn.Linear(2, 2, bias=False)
            self.lm_head = nn.Linear(2, 2, bias=False)
            self.visual = nn.Linear(2, 2, bias=False)
            self.tag = tag
            self.__dict__["language_model"] = self

    class FakeQ4Wrapper(nn.Module):
        def __init__(self, atom_lm, atom_config):
            super().__init__()
            self.atom_config = atom_config
            self.model = atom_lm.model
            self.lm_head = atom_lm.lm_head
            self.visual = atom_lm.visual
            self.__dict__["_atom_lm"] = atom_lm

    _load_fake_extensions(monkeypatch)
    orig_q4_lm = FakeAtomLM("orig_q4")
    q4_flag_off = FakeQ4Wrapper(orig_q4_lm, cfg)
    q4_flag_off._mirror_atom_lm = types.MethodType(
        q4_mod.Qwen4ExpForConditionalGeneration._mirror_atom_lm, q4_flag_off
    )
    before_keys = set(q4_flag_off.state_dict().keys())
    before_mods = set(q4_flag_off._modules.keys())
    q4_mod.Qwen4ExpForConditionalGeneration.load_weights(q4_flag_off, [])
    assert "_atom_lm" not in q4_flag_off._modules
    assert set(q4_flag_off._modules.keys()) == before_mods
    assert set(q4_flag_off.state_dict().keys()) == before_keys

    # (b) With extension loaded: in-place installer runs inside plugin_runtime_scope
    # keeping _atom_lm as a non-registering alias and syncing model, lm_head, and visual;
    # returning a different instance refuses loudly at startup (allow_replace=False).
    _load_fake_extensions(monkeypatch, _point("plugin_poc", lambda: None))
    sglang_seen.clear()
    new_model = nn.Linear(2, 2, bias=False)
    new_head = nn.Linear(2, 2, bias=False)
    new_visual = nn.Linear(2, 2, bias=False)

    def inplace_q4_installer(m, c, d, *, metadata_builder=None):
        sglang_seen.append(plugin_prepare.is_sglang())
        m.model = new_model
        m.lm_head = new_head
        m.visual = new_visual
        return m

    _register_fake_installer(monkeypatch, "FakeSglQ4InPlace", inplace_q4_installer)
    q4_inplace_cfg = types.SimpleNamespace(
        hf_config=types.SimpleNamespace(architectures=["FakeSglQ4InPlace"])
    )
    q4_orig = FakeAtomLM("orig_q4_2")
    q4_owner = FakeQ4Wrapper(q4_orig, q4_inplace_cfg)
    q4_owner._mirror_atom_lm = types.MethodType(
        q4_mod.Qwen4ExpForConditionalGeneration._mirror_atom_lm, q4_owner
    )
    loaded = q4_mod.Qwen4ExpForConditionalGeneration.load_weights(q4_owner, [])
    assert loaded == {"loaded.weight"}
    assert "_atom_lm" not in q4_owner._modules
    assert q4_owner._atom_lm is q4_orig
    assert q4_owner.model is new_model
    assert q4_owner.lm_head is new_head
    assert q4_owner.visual is new_visual
    assert sglang_seen == [True]

    new_q4_lm = FakeAtomLM("new_q4")
    _register_fake_installer(
        monkeypatch,
        "FakeSglQ4Mod",
        lambda m, c, d, *, metadata_builder=None: (
            sglang_seen.append(plugin_prepare.is_sglang()),
            new_q4_lm,
        )[1],
    )
    q4_cfg = types.SimpleNamespace(
        hf_config=types.SimpleNamespace(architectures=["FakeSglQ4Mod"])
    )
    q4_replace_owner = FakeQ4Wrapper(FakeAtomLM("orig_q4_3"), q4_cfg)
    with pytest.raises(RuntimeError, match="cannot replace its model instance"):
        q4_mod.Qwen4ExpForConditionalGeneration.load_weights(q4_replace_owner, [])

    # 3. KimiK25ForConditionalGeneration.load_weights: passes language_model._atom_lm
    # (not the outer wrapper) and preserves non-registering alias on language_model.
    class FakeK25Lang(nn.Module):
        def __init__(self, atom_lm):
            super().__init__()
            self.model = atom_lm.model
            self.lm_head = atom_lm.lm_head
            self.__dict__["_atom_lm"] = atom_lm

    sglang_seen.clear()
    k25_received = []
    orig_k25_lm = FakeAtomLM("orig_k25")
    _register_fake_installer(
        monkeypatch,
        "FakeSglK25Mod",
        lambda m, c, d, *, metadata_builder=None: (
            k25_received.append(m),
            sglang_seen.append(plugin_prepare.is_sglang()),
            new_q4_lm,
        )[2],
    )
    k25_cfg = types.SimpleNamespace(
        hf_config=types.SimpleNamespace(architectures=["FakeSglK25Mod"])
    )
    k25_lang = FakeK25Lang(orig_k25_lm)
    k25_owner = types.SimpleNamespace(
        atom_config=k25_cfg,
        language_model=k25_lang,
        hf_to_atom_mapper=None,
    )
    loaded = k25_mod.KimiK25ForConditionalGeneration.load_weights(k25_owner, [])
    assert loaded == {"loaded.weight"}
    assert k25_received == [orig_k25_lm]
    assert "_atom_lm" not in k25_lang._modules
    assert k25_lang._atom_lm is new_q4_lm
    assert k25_lang.model is new_q4_lm.model
    assert k25_lang.lm_head is new_q4_lm.lm_head
    assert sglang_seen == [True]

    # 4. _Qwen3_5ConditionalGenerationSglangBase._load_weights_in_plugin_mode:
    # in-place installer succeeds inside plugin_runtime_scope; replacement refuses.
    in_place_hits = []

    def inplace_installer(model, config, drafter, *, metadata_builder=None):
        in_place_hits.append(plugin_prepare.is_sglang())
        model.patched = True
        return model

    _register_fake_installer(monkeypatch, "FakeQ35InPlace", inplace_installer)
    q35_cfg_ok = types.SimpleNamespace(
        hf_config=types.SimpleNamespace(architectures=["FakeQ35InPlace"])
    )
    q35_lm = types.SimpleNamespace(patched=False, model=object(), lm_head=object())
    q35_owner_ok = types.SimpleNamespace(
        atom_config=q35_cfg_ok,
        model=types.SimpleNamespace(_atom_lm=q35_lm, model=None),
        lm_head=None,
    )
    loaded = (
        q35_mod._Qwen3_5ConditionalGenerationSglangBase._load_weights_in_plugin_mode(
            q35_owner_ok
        )
    )
    assert loaded == {"loaded.weight"}
    assert q35_lm.patched is True and in_place_hits == [True]
    assert q35_owner_ok.model.model is q35_lm.model
    assert q35_owner_ok.lm_head is q35_lm.lm_head

    q35_owner_replace = types.SimpleNamespace(
        atom_config=cfg,
        model=types.SimpleNamespace(_atom_lm=types.SimpleNamespace()),
    )
    with pytest.raises(RuntimeError, match="cannot replace its model instance"):
        q35_mod._Qwen3_5ConditionalGenerationSglangBase._load_weights_in_plugin_mode(
            q35_owner_replace
        )


@pytest.mark.parametrize("target", ["glm5", "qwen3_5", "qwen4_exp"])
def test_rtpllm_target_wrapper_installs_before_weight_injection_and_refuses_replacement(
    monkeypatch, target
):
    """Exercise real RTP-LLM _create_python_model for glm5, qwen3_5, and qwen4_exp:
    - in-place installer runs BEFORE projection/global weight publication;
    - replacement instance refuses loudly at startup (allow_replace=False)."""
    import torch
    from aiter_stub import atom_under_stubs

    def _stub_getattr(attr):
        if attr.startswith("__") and attr.endswith("__"):
            raise AttributeError(attr)
        if attr in ("_model_factory", "_hf_architecture_2_ft"):
            return {}
        if attr == "W":
            return types.SimpleNamespace(
                embedding="emb",
                lm_head="lm_head",
                final_ln_gamma="final_ln_gamma",
            )
        if attr.startswith("register_"):
            return lambda *a, **kw: (
                a[0] if len(a) == 1 and callable(a[0]) else (lambda fn: fn)
            )
        return type(attr, (), {"__init__": lambda self, *a, **kw: None})

    class _RtpStubLoader(importlib.abc.Loader):
        def create_module(self, spec):
            mod = types.ModuleType(spec.name)
            mod.__path__ = []
            mod.__getattr__ = _stub_getattr
            monkeypatch.setitem(sys.modules, spec.name, mod)
            return mod

        def exec_module(self, module):
            pass

    class _RtpStubFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname == "rtp_llm" or fullname.startswith("rtp_llm."):
                return importlib.machinery.ModuleSpec(
                    fullname, _RtpStubLoader(), is_package=True
                )
            return None

    monkeypatch.setattr(sys, "meta_path", [_RtpStubFinder(), *sys.meta_path])
    loads = []
    _stub_loader(monkeypatch, loads)
    _load_fake_extensions(monkeypatch, _point("plugin_poc", lambda: None))

    events = []
    arch_inplace = f"FakeRtp_{target}_InPlace"
    arch_replace = f"FakeRtp_{target}_Replace"

    def inplace_rtp(m, c, d, *, metadata_builder=None):
        events.append(("install", m))
        m.installed = True
        return m

    _register_fake_installer(monkeypatch, arch_inplace, inplace_rtp)
    _register_fake_installer(
        monkeypatch, arch_replace, lambda m, c, d, *, metadata_builder=None: object()
    )
    rtp_cfg = types.SimpleNamespace(
        hf_config=types.SimpleNamespace(architectures=[arch_inplace])
    )
    fake_emb = torch.nn.Parameter(torch.ones(2))
    fake_lm_head = torch.nn.Parameter(torch.ones(2))
    fake_norm = torch.nn.Parameter(torch.ones(2))
    fake_layer_norm = torch.nn.Parameter(torch.ones(2))
    fake_atom_model = types.SimpleNamespace(
        atom_config=rtp_cfg,
        installed=False,
        to=lambda dev: fake_atom_model,
        modules=list,
        parameters=lambda: iter([fake_emb]),
        named_parameters=lambda **_kw: [
            ("model.embed_tokens.weight", fake_emb),
            ("lm_head.weight", fake_lm_head),
            ("model.norm.weight", fake_norm),
            ("model.layers.0.input_layernorm.weight", fake_layer_norm),
        ],
    )

    saved_modules = set(sys.modules)
    prev_device = torch.get_default_device()
    try:
        with atom_under_stubs() as load_mod:
            mod = load_mod(f"atom.plugin.rtpllm.models.{target}")
            monkeypatch.setattr(
                "atom.plugin.prepare.prepare_model",
                lambda config, engine: fake_atom_model,
            )
            rt_name = {
                "glm5": "_ATOMGlm5MoeRuntime",
                "qwen3_5": "_ATOMQwen35MoeRuntime",
                "qwen4_exp": "_ATOMQwen4ExpRuntime",
            }[target]
            monkeypatch.setattr(
                mod,
                rt_name,
                lambda **kw: types.SimpleNamespace(atom_model=kw["atom_model"]),
            )
            if target == "qwen3_5":
                monkeypatch.setattr(mod, "apply_qwen3_next_rtpllm_patch", lambda: None)
                attn_mod = types.ModuleType("atom.plugin.rtpllm.attention_backend")
                attn_mod.apply_attention_gdn_rtpllm_patch = lambda: None
                attn_mod.apply_attention_mha_rtpllm_patch = lambda: None
                monkeypatch.setitem(
                    sys.modules, "atom.plugin.rtpllm.attention_backend", attn_mod
                )
            elif target == "qwen4_exp":
                topk_mod = types.ModuleType("atom.plugin.rtpllm.utils.topk_compat")
                topk_mod.install_rtp_topk_compat = lambda: None
                monkeypatch.setitem(
                    sys.modules, "atom.plugin.rtpllm.utils.topk_compat", topk_mod
                )
                monkeypatch.setattr(
                    sys.modules["atom.model_loader.loader"],
                    "WeightsMapper",
                    lambda **kw: types.SimpleNamespace(**kw),
                    raising=False,
                )

            weight_obj = types.SimpleNamespace(
                set_global_weight=lambda k, p: events.append(
                    ("global", k, fake_atom_model.installed)
                )
            )
            owner = types.SimpleNamespace(
                _is_external_plugin_mode=lambda: True,
                device="cpu",
                model_config=types.SimpleNamespace(
                    compute_dtype=torch.float32,
                    data_type=torch.float32,
                    atom_qwen4_exp_mtp_target=False,
                    atom_qwen4_exp_prefix_cache_enabled=False,
                ),
                parallelism_config=None,
                weight=weight_obj,
                max_generate_batch_size=1,
                fmha_config=None,
                hw_kernel_config=None,
                device_resource_config=None,
                _make_glm5_hf_mapper=lambda: None,
                _make_qwen35_hf_mapper=lambda: None,
                _mark_standalone_shared_experts=lambda m: None,
                _assert_norm_weights_loaded=lambda m: events.append(("norm", m)),
                _inject_rtp_projection_weights=lambda m: events.append(
                    ("inject", m.installed)
                ),
            )
            target_cls = next(
                v
                for v in vars(mod).values()
                if isinstance(v, type)
                and v.__module__ == mod.__name__
                and "_create_python_model" in v.__dict__
            )
            rt = target_cls._create_python_model(owner)
            assert (
                rt.atom_model is fake_atom_model and fake_atom_model.installed is True
            )
            if target == "glm5":
                assert events == [
                    ("norm", fake_atom_model),
                    ("install", fake_atom_model),
                    ("inject", True),
                ]
            elif target == "qwen3_5":
                assert events[0] == ("install", fake_atom_model)
                assert all(e[0] == "global" and e[2] is True for e in events[1:])
                assert len(events) >= 3
            else:
                assert events == [
                    ("install", fake_atom_model),
                    ("global", "emb", True),
                    ("global", "lm_head", True),
                ]

            # Replacement instance refuses loudly at startup.
            fake_atom_model.atom_config = types.SimpleNamespace(
                hf_config=types.SimpleNamespace(architectures=[arch_replace])
            )
            with pytest.raises(RuntimeError, match="cannot replace its model instance"):
                target_cls._create_python_model(owner)
    finally:
        torch.set_default_device(
            None if prev_device == torch.device("cpu") else prev_device
        )
        for name in list(sys.modules):
            if name not in saved_modules and name.startswith("atom.mono"):
                sys.modules.pop(name, None)
