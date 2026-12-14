# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`ATOM_EXTENSIONS` in vLLM, SGLang, and RTP-LLM plugin mode (no host-repo edits)."""

import ast
import os
import sys
import types
from pathlib import Path

import pytest
import torch

from atom import extensions

ROOT = Path(__file__).resolve().parents[2] / "atom"


@pytest.fixture(autouse=True)
def clean_extension_state(monkeypatch):
    from atom.plugin import prepare as plugin_prepare

    monkeypatch.setattr(extensions, "_loaded", {})
    monkeypatch.setattr(extensions, "_factors", {})
    monkeypatch.setattr(extensions, "_keyed", False)
    monkeypatch.setattr(
        plugin_prepare, "_CURRENT_FRAMEWORK", plugin_prepare._CURRENT_FRAMEWORK
    )
    monkeypatch.delenv("ATOM_EXTENSIONS", raising=False)
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)


def _point(name, fn, version="1.0"):
    dist = types.SimpleNamespace(version=version)
    return types.SimpleNamespace(
        name=name, value=f"pkg:{name}", dist=dist, load=lambda: fn
    )


def _installed(monkeypatch, *points):
    monkeypatch.setattr(extensions, "_entry_points", lambda: list(points))


# -- vLLM plugin mode ----------------------------------------------------------------


def test_vllm_compile_hash_patch_keys_extensions_without_touching_flag_off(monkeypatch):
    from atom.plugin.vllm import register as vllm_reg

    class FakeVllmConfig:
        def compute_hash(self) -> str:
            return "0123456789"

    fake_vllm = types.ModuleType("vllm")
    fake_vllm_config = types.ModuleType("vllm.config")
    fake_vllm_config.VllmConfig = FakeVllmConfig
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.config", fake_vllm_config)

    cfg = FakeVllmConfig()
    assert cfg.compute_hash() == "0123456789"

    # Install once; idempotent if called again.
    vllm_reg._install_vllm_compile_hash_patch()
    wrapped = FakeVllmConfig.compute_hash
    vllm_reg._install_vllm_compile_hash_patch()
    assert FakeVllmConfig.compute_hash is wrapped

    # With no extensions or factors, hash stays unchanged.
    assert cfg.compute_hash() == "0123456789"

    # Loaded extension name, version, and factor each produce a distinct 10-char hex hash.
    extensions._loaded["ext"] = "1.0"
    h1 = cfg.compute_hash()
    assert len(h1) == 10 and h1 != "0123456789"

    extensions._loaded["ext"] = "2.0"
    h2 = cfg.compute_hash()
    assert len(h2) == 10 and h2 not in ("0123456789", h1)

    extensions._loaded["ext"] = "1.0"
    extensions._factors["ext"] = "recipe-a"
    h3 = cfg.compute_hash()
    assert len(h3) == 10 and h3 not in ("0123456789", h1, h2)

    extensions._factors["ext"] = "recipe-b"
    h4 = cfg.compute_hash()
    assert len(h4) == 10 and h4 not in ("0123456789", h1, h2, h3)


# -- SGLang plugin mode --------------------------------------------------------------


def test_sglang_scope_compile_cache_noop_when_unset_and_idempotent_when_loaded(
    monkeypatch, tmp_path
):
    from atom.plugin.sglang import register as sgl_reg

    base = str(tmp_path / "inductor")
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", base)

    # No loaded extensions -> env untouched.
    sgl_reg._scope_sglang_compile_cache()
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == base

    # Extension loaded with a factor -> appends deterministic ext_<10hex> dir.
    _installed(
        monkeypatch,
        _point("a", lambda: extensions.set_compile_cache_factor("a", "r1")),
    )
    monkeypatch.setenv("ATOM_EXTENSIONS", "a")
    extensions.load_extensions()

    sgl_reg._scope_sglang_compile_cache()
    scoped = os.environ["TORCHINDUCTOR_CACHE_DIR"]
    assert os.path.dirname(scoped) == base
    tag1 = os.path.basename(scoped)
    assert tag1.startswith("ext_") and len(tag1) == 14

    # Calling again (e.g. in prepare_model or spawned worker) does not double-append.
    sgl_reg._scope_sglang_compile_cache()
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == scoped

    # Different factor produces a different cache tag.
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", base)
    monkeypatch.setattr(extensions, "_keyed", False)
    monkeypatch.setattr(extensions, "_factors", {"a": "r2"})
    sgl_reg._scope_sglang_compile_cache()
    tag2 = os.path.basename(os.environ["TORCHINDUCTOR_CACHE_DIR"])
    assert tag2.startswith("ext_") and tag2 != tag1


def test_sglang_compile_hash_patch_isolates_inductor_and_triton_caches(
    monkeypatch, tmp_path
):
    """Piecewise SGLang compilation overrides both TORCHINDUCTOR_CACHE_DIR and
    TRITON_CACHE_DIR from `InductorAdaptor.compute_hash()`. Folding extension
    factors into `compute_hash()` isolates both cache directories."""
    from atom.plugin.sglang import register as sgl_reg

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
    fake_srt = types.ModuleType("sglang.srt")
    fake_comp = types.ModuleType("sglang.srt.compilation")
    fake_iface = types.ModuleType("sglang.srt.compilation.compiler_interface")
    fake_iface.InductorAdaptor = FakeInductorAdaptor
    monkeypatch.setitem(sys.modules, "sglang", fake_sglang)
    monkeypatch.setitem(sys.modules, "sglang.srt", fake_srt)
    monkeypatch.setitem(sys.modules, "sglang.srt.compilation", fake_comp)
    monkeypatch.setitem(
        sys.modules, "sglang.srt.compilation.compiler_interface", fake_iface
    )

    adaptor = FakeInductorAdaptor()
    orig_compute_hash = FakeInductorAdaptor.compute_hash

    # Flag-off: no extensions loaded -> InductorAdaptor untouched.
    sgl_reg._scope_sglang_compile_cache()
    assert FakeInductorAdaptor.compute_hash is orig_compute_hash
    assert adaptor.compute_hash() == "abcdef0123"

    # Spawned worker inheriting an already-tagged TORCHINDUCTOR_CACHE_DIR before
    # InductorAdaptor has been patched must still patch compute_hash.
    _installed(
        monkeypatch,
        _point("a", lambda: extensions.set_compile_cache_factor("a", "r1")),
    )
    monkeypatch.setenv("ATOM_EXTENSIONS", "a")
    extensions.load_extensions()

    import hashlib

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

    # Different extension factor -> distinct hash, Inductor dir, and Triton dir.
    monkeypatch.setattr(extensions, "_keyed", False)
    monkeypatch.setattr(extensions, "_factors", {"a": "r2"})
    h2 = adaptor.compute_hash()
    assert len(h2) == 10 and h2 not in ("abcdef0123", h1)
    adaptor.initialize_cache(str(tmp_path / h2))
    inductor_2 = os.environ["TORCHINDUCTOR_CACHE_DIR"]
    triton_2 = os.environ["TRITON_CACHE_DIR"]

    assert inductor_2 != inductor_1
    assert triton_2 != triton_1


# -- RTP-LLM plugin mode -------------------------------------------------------------


def test_rtpllm_prepare_model_loads_extensions_before_arch_lookup(monkeypatch):
    from atom.plugin import prepare as plugin_prepare

    called = []
    _installed(monkeypatch, _point("rtp_ext", lambda: called.append("loaded")))
    monkeypatch.setenv("ATOM_EXTENSIONS", "rtp_ext")

    # Passes engine="rtpllm" so the RTP-LLM branch is reached and fails on the dummy
    # config only after load_extensions() has already run.
    with pytest.raises(Exception):  # noqa: B017
        plugin_prepare.prepare_model(config=object(), engine="rtpllm")
    assert called == ["loaded"]
    assert plugin_prepare.is_rtpllm()


def test_legacy_prepare_model_scopes_sglang_compile_cache(monkeypatch, tmp_path):
    from atom.plugin import prepare as plugin_prepare

    base = str(tmp_path / "inductor")
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", base)
    _installed(
        monkeypatch,
        _point("sgl_ext", lambda: extensions.set_compile_cache_factor("sgl_ext", "r1")),
    )
    monkeypatch.setenv("ATOM_EXTENSIONS", "sgl_ext")

    # Fails later when translating the dummy config, after scoping TORCHINDUCTOR_CACHE_DIR.
    with pytest.raises(Exception):  # noqa: B017
        plugin_prepare.prepare_model(config=object(), engine="sglang")
    scoped = os.environ["TORCHINDUCTOR_CACHE_DIR"]
    assert os.path.dirname(scoped) == base
    assert os.path.basename(scoped).startswith("ext_")


def test_apply_extension_model_installer_runs_only_when_extensions_loaded(monkeypatch):
    from atom.models import registry
    from atom.plugin.prepare import apply_extension_model_installer

    called = []

    def fake_installer(model, config, drafter, *, metadata_builder=None):
        called.append((model, config, drafter, metadata_builder))
        return ("wrapped", model)

    mod = types.ModuleType("_fake_ext_installer_mod")
    mod.install = fake_installer
    monkeypatch.setitem(sys.modules, "_fake_ext_installer_mod", mod)
    monkeypatch.setitem(
        registry.mono_decode_installers, "FakeArch", "_fake_ext_installer_mod.install"
    )
    cfg = types.SimpleNamespace(
        hf_config=types.SimpleNamespace(architectures=["FakeArch"])
    )
    model = object()
    builder = object()

    # No extension loaded -> untouched, installer not called.
    assert (
        apply_extension_model_installer(model, cfg, metadata_builder=builder) is model
    )
    assert called == []

    # Extension loaded -> installer runs and replaces model.
    extensions._loaded["plugin_poc"] = "0.0.0"
    got = apply_extension_model_installer(model, cfg, metadata_builder=builder)
    assert got == ("wrapped", model)
    assert called == [(model, cfg, None, builder)]


# -- entry-point wiring (source check) -----------------------------------------------


@pytest.mark.parametrize(
    ("rel_path", "func_name"),
    [
        ("plugin/vllm/register.py", "register_model"),
        ("plugin/sglang/register.py", "register_plugin"),
        ("plugin/sglang/prepare.py", "prepare_model"),
        ("plugin/prepare.py", "prepare_model"),
    ],
)
def test_plugin_mode_entrypoints_call_load_extensions(rel_path, func_name):
    tree = ast.parse((ROOT / rel_path).read_text(encoding="utf-8"))
    func = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == func_name
    )
    calls = [ast.unparse(n) for n in ast.walk(func) if isinstance(n, ast.Call)]
    assert "extensions.load_extensions()" in calls, (rel_path, func_name)


def _install_fake_breakable(monkeypatch):
    break_calls = []

    def fake_eager_break(fn):
        def wrapped(*args, **kwargs):
            # Mirror vLLM's weak-ref restriction: float8_e8m0fnu must not cross
            # the break boundary raw.
            for val in (*args, *kwargs.values()):
                if isinstance(val, torch.Tensor):
                    assert val.dtype != torch.float8_e8m0fnu
            break_calls.append(fn.__name__)
            return fn(*args, **kwargs)

        return wrapped

    fake_breakable = types.ModuleType("vllm.compilation.breakable_cudagraph")
    fake_breakable.eager_break_during_capture = fake_eager_break
    fake_comp = types.ModuleType("vllm.compilation")
    fake_comp.breakable_cudagraph = fake_breakable
    fake_vllm = types.ModuleType("vllm")
    fake_vllm.compilation = fake_comp
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.compilation", fake_comp)
    monkeypatch.setitem(
        sys.modules, "vllm.compilation.breakable_cudagraph", fake_breakable
    )
    return break_calls


def test_apply_v41_eager_break_preserves_independent_custom_attention(monkeypatch):
    """An independent replacement Attention class (e.g. `Dep8Attention` with a
    custom `wqb_rope_fq` path) keeps its own `forward` wrapped in an eager break
    instead of being clobbered with native `_forward`."""
    from aiter_stub import atom_without_aiter

    with atom_without_aiter() as load:
        overrides = load("atom.plugin.vllm.v41_core_overrides")

    break_calls = _install_fake_breakable(monkeypatch)
    seen = []

    class Dep8Attention:
        def __init__(self):
            self.wqb_rope_fq = True

        def _forward_wqb_rope(self, hidden):
            return hidden * 3.0 + 1.0

        def forward(
            self,
            hidden,
            hidden_scale,
            cache,
            step,
            rope,
            queries=None,
            *,
            hidden_fp8=None,
        ):
            seen.append(
                (
                    hidden_scale.dtype if hidden_scale is not None else None,
                    step,
                    hidden_fp8,
                )
            )
            out = self._forward_wqb_rope(hidden) if self.wqb_rope_fq else hidden
            if queries is not None:
                return out[..., : queries.rows.numel(), :]
            return out

    assert overrides.apply_v41_eager_break(True, attention_cls=Dep8Attention) is True
    assert overrides._EAGER_BREAK_MARKER in Dep8Attention.__dict__
    assert Dep8Attention.forward is not overrides._forward
    assert overrides.apply_v41_eager_break(True, attention_cls=Dep8Attention) is False

    attn = Dep8Attention()
    hidden = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]], dtype=torch.bfloat16)
    hidden_scale = torch.full((1, 2, 1), 127, dtype=torch.uint8).view(
        torch.float8_e8m0fnu
    )
    hidden_fp8 = torch.zeros_like(hidden)
    frozen_step = object()
    live_step = object()
    cache = types.SimpleNamespace(current_step=live_step)

    out = attn.forward(
        hidden, hidden_scale, cache, frozen_step, None, hidden_fp8=hidden_fp8
    )
    assert break_calls == ["_run_custom_forward"]
    assert seen == [(torch.float8_e8m0fnu, live_step, hidden_fp8)]
    assert torch.equal(out, hidden * 3.0 + 1.0)

    # Simulate a CUDA-graph replay after `cache.current_step` advances: the captured
    # `_run_custom_forward` still receives `frozen_step`, but resolves `live_step_2`.
    live_step_2 = object()
    cache.current_step = live_step_2
    Dep8Attention._atom_v41_custom_forward(
        attn,
        out,
        hidden,
        hidden_scale.view(torch.uint8),
        cache,
        frozen_step,
        None,
        None,
        hidden_fp8,
        hidden_scale_dtype=torch.float8_e8m0fnu,
    )
    assert seen[-1] == (torch.float8_e8m0fnu, live_step_2, hidden_fp8)

    queries = types.SimpleNamespace(rows=torch.tensor([0]))
    q_out = attn.forward(
        hidden, None, types.SimpleNamespace(), frozen_step, None, queries
    )
    assert q_out.shape == (1, 1, 2)
    assert torch.equal(q_out, (hidden * 3.0 + 1.0)[..., :1, :])


def test_apply_v41_eager_break_handles_native_attention_and_subclasses(monkeypatch):
    """Native `Attention` keeps the fine-grained `_attend_block` + `_forward`
    break; a subclass without a `forward` override is skipped cleanly; a subclass
    that overrides `forward` is NOT falsely skipped by inheriting the base class's
    marker and keeps its own `forward` inside an eager break."""
    from aiter_stub import atom_without_aiter

    with atom_without_aiter() as load:
        overrides = load("atom.plugin.vllm.v41_core_overrides")

    break_calls = _install_fake_breakable(monkeypatch)

    class Attention:
        def forward(
            self,
            hidden,
            hidden_scale,
            cache,
            step,
            rope,
            queries=None,
            *,
            hidden_fp8=None,
        ):
            return hidden

    Attention.__module__ = "atom.models.deepseek_v41.attention"
    Attention.__qualname__ = "Attention"
    Attention.forward.__module__ = "atom.models.deepseek_v41.attention"
    Attention.forward.__qualname__ = "Attention.forward"

    fake_attn_mod = types.ModuleType("atom.models.deepseek_v41.attention")
    fake_attn_mod.Attention = Attention
    monkeypatch.setitem(
        sys.modules, "atom.models.deepseek_v41.attention", fake_attn_mod
    )

    # 1. Native Attention gets the fine-grained _attend_block + _forward break.
    assert overrides.apply_v41_eager_break(True) is True
    assert overrides._EAGER_BREAK_MARKER in Attention.__dict__
    assert Attention.forward is overrides._forward
    assert overrides.apply_v41_eager_break(True, attention_cls=Attention) is False

    # 2. Subclass that does NOT override forward already inherits _forward -> skipped.
    class SubNoOverride(Attention):
        pass

    assert overrides.apply_v41_eager_break(True, attention_cls=SubNoOverride) is False
    assert overrides._EAGER_BREAK_MARKER not in SubNoOverride.__dict__
    assert SubNoOverride.forward is overrides._forward

    # 3. Subclass that overrides forward inherits the marker via getattr(), so the
    # own-class __dict__ check must still install an eager break preserving its override.
    override_calls = []

    class SubWithOverride(Attention):
        def forward(
            self,
            hidden,
            hidden_scale,
            cache,
            step,
            rope,
            queries=None,
            *,
            hidden_fp8=None,
        ):
            override_calls.append(step)
            return hidden + 5.0

    assert getattr(SubWithOverride, overrides._EAGER_BREAK_MARKER, False) is True
    assert overrides._EAGER_BREAK_MARKER not in SubWithOverride.__dict__
    assert overrides.apply_v41_eager_break(True, attention_cls=SubWithOverride) is True
    assert overrides._EAGER_BREAK_MARKER in SubWithOverride.__dict__
    assert SubWithOverride.forward is not overrides._forward
    assert overrides.apply_v41_eager_break(True, attention_cls=SubWithOverride) is False

    hidden = torch.tensor([[2.0, 4.0]], dtype=torch.bfloat16)
    step = object()
    out = SubWithOverride().forward(hidden, None, types.SimpleNamespace(), step, None)
    assert break_calls == ["_run_custom_forward"]
    assert override_calls == [step]
    assert torch.equal(out, hidden + 5.0)

    # 4. Subclass inheriting an already-patched custom forward without overriding is
    # skipped; a subclass overriding with `@functools.wraps(Parent.forward)` must NOT
    # be skipped even if functools.wraps copies attributes from Parent.forward.
    import functools

    class CustomSubNoOverride(SubWithOverride):
        pass

    assert (
        overrides.apply_v41_eager_break(True, attention_cls=CustomSubNoOverride)
        is False
    )

    wrapped_calls = []

    class CustomSubWithWrapsOverride(SubWithOverride):
        @functools.wraps(SubWithOverride.forward)
        def forward(
            self,
            hidden,
            hidden_scale,
            cache,
            step,
            rope,
            queries=None,
            *,
            hidden_fp8=None,
        ):
            wrapped_calls.append(step)
            return hidden + 9.0

    assert (
        overrides.apply_v41_eager_break(True, attention_cls=CustomSubWithWrapsOverride)
        is True
    )
    assert (
        overrides.apply_v41_eager_break(True, attention_cls=CustomSubWithWrapsOverride)
        is False
    )
    break_calls.clear()
    out2 = CustomSubWithWrapsOverride().forward(
        hidden, None, types.SimpleNamespace(), step, None
    )
    assert break_calls == ["_run_custom_forward"]
    assert wrapped_calls == [step]
    assert torch.equal(out2, hidden + 9.0)
