# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU pins for SGLang 1.0.0 spec-decode shims.

- The DSV4 draft-extend wrapper forwards ``iteration_ids`` (MiniMax-M3 EAGLE3
  raised ``TypeError`` before this).
- GLM-5.2 / DeepSeek-V4 backend shims expose ``attn_backends`` without a
  self-reference, so SGLang 1.0.0's ``_window_metadata_builders`` terminates.

Runs without SGLang: the SGLang and ATOM modules these files import are
stubbed, the real source is loaded from disk.
"""

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
SGLANG_BACKEND_DIR = REPO / "atom" / "plugin" / "sglang" / "attention_backend"


def _stub_module(name: str, **attrs) -> types.ModuleType:
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    return mod


def _torch_usable() -> bool:
    try:
        import torch  # noqa: F401
    except Exception:  # noqa: BLE001 - missing CUDA runtime libs (CPU host)
        return False
    return True


def _torch_stub() -> types.ModuleType:
    """Import-time stand-in: every attribute resolves to a dummy class."""
    mod = _stub_module("torch")
    mod.__getattr__ = lambda name: type(
        name, (), {"__init__": lambda self, *a, **k: None}
    )
    return mod


def _graph_runner_cls(name: str) -> type:
    """CUDA-graph runner stand-in; the DSV4 patch wraps ``can_run``."""
    methods = {
        "can_run": lambda self, forward_batch: False,
        "replay": lambda self, forward_batch: None,
        "execute": lambda self, forward_batch: None,
        "capture": lambda self: None,
    }
    return type(name, (), methods)


def _install_sglang_stubs(monkeypatch, worker_cls=None):
    base_attn = type("AttentionBackend", (), {})
    stubs = {}
    if not _torch_usable():
        stubs["torch"] = _torch_stub()
        # atom.config pulls in transformers, which needs a working torch.
        stubs["atom.config"] = _stub_module("atom.config", Config=object)
    stubs.update(
        {
            "sglang": _stub_module("sglang"),
            "sglang.srt": _stub_module("sglang.srt"),
            "sglang.srt.layers": _stub_module("sglang.srt.layers"),
            "sglang.srt.layers.attention": _stub_module("sglang.srt.layers.attention"),
            "sglang.srt.layers.attention.base_attn_backend": _stub_module(
                "sglang.srt.layers.attention.base_attn_backend",
                AttentionBackend=base_attn,
            ),
            "sglang.srt.model_executor": _stub_module("sglang.srt.model_executor"),
            "sglang.srt.model_executor.runner": _stub_module(
                "sglang.srt.model_executor.runner",
                DecodeCudaGraphRunner=_graph_runner_cls("DecodeCudaGraphRunner"),
            ),
            "sglang.srt.speculative": _stub_module("sglang.srt.speculative"),
            "sglang.srt.speculative.eagle_draft_cuda_graph_runner": _stub_module(
                "sglang.srt.speculative.eagle_draft_cuda_graph_runner",
                EAGLEDraftCudaGraphRunner=_graph_runner_cls(
                    "EAGLEDraftCudaGraphRunner"
                ),
            ),
            "sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner": _stub_module(
                "sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner",
                EAGLEDraftExtendCudaGraphRunner=_graph_runner_cls(
                    "EAGLEDraftExtendCudaGraphRunner"
                ),
            ),
            "sglang.srt.speculative.eagle_worker_v2": _stub_module(
                "sglang.srt.speculative.eagle_worker_v2",
                EagleDraftWorker=worker_cls,
            ),
            "atom.plugin.sglang.glm52_dsa_bridge": _stub_module(
                "atom.plugin.sglang.glm52_dsa_bridge",
                GLM52_GRAPH_SEQ_LEN_CAPACITY=4096,
            ),
            # Imported inside the DSV4 patch; needs the real SGLang forward context.
            "atom.plugin.sglang.deepseek_v41_bridge": _stub_module(
                "atom.plugin.sglang.deepseek_v41_bridge",
                _is_v41_runner=lambda _runner: False,
            ),
            "atom.plugin.sglang.runtime.context": _stub_module(
                "atom.plugin.sglang.runtime.context",
                is_draft_extend_mode=lambda *_a, **_k: False,
            ),
        }
    )
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return stubs


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _walk_step_backends(backend, limit: int = 64) -> list:
    """Mirror SGLang's recursive walk of ``attn_backends``; bounded so a
    self-reference fails the test instead of hanging the suite."""
    out = []
    stack = [backend]
    while stack:
        if len(out) > limit:
            raise AssertionError("attn_backends walk does not terminate")
        node = stack.pop()
        children = getattr(node, "attn_backends", None)
        if children:
            stack.extend(children)
        else:
            out.append(node)
    return out


# ---------------------------------------------------------------------------
# Backend shims: attn_backends must not self-reference.
# ---------------------------------------------------------------------------


def test_glm52_backend_step_proxy_terminates(monkeypatch):
    _install_sglang_stubs(monkeypatch)
    mod = _load(
        "test_glm52_dsa_backend_shim",
        SGLANG_BACKEND_DIR / "glm52_dsa_backend.py",
    )
    runner = SimpleNamespace(
        device="cpu", token_to_kv_pool=object(), req_to_token_pool=object()
    )
    backend = mod.ATOMGLM52DSABackendForSgl(runner)
    assert len(backend.attn_backends) == 1
    proxy = backend.attn_backends[0]
    assert proxy is not backend
    assert proxy.attn_backends is None
    leaves = _walk_step_backends(backend)
    assert leaves == [proxy]


def test_glm52_step_proxy_delegates_attributes(monkeypatch):
    _install_sglang_stubs(monkeypatch)
    mod = _load(
        "test_glm52_dsa_backend_shim_delegate",
        SGLANG_BACKEND_DIR / "glm52_dsa_backend.py",
    )
    runner = SimpleNamespace(
        device="cpu", token_to_kv_pool=object(), req_to_token_pool=object()
    )
    backend = mod.ATOMGLM52DSABackendForSgl(runner)
    proxy = backend.attn_backends[0]
    sentinel = object()
    proxy.forward_metadata = sentinel
    assert backend.forward_metadata is sentinel
    assert proxy.forward_metadata is sentinel


def test_dsv4_backend_step_proxies_terminate(monkeypatch):
    _install_sglang_stubs(monkeypatch)
    mod = _load(
        "test_deepseek_v4_backend_shim",
        SGLANG_BACKEND_DIR / "deepseek_v4_backend.py",
    )
    runner = SimpleNamespace(
        device="cpu", token_to_kv_pool=object(), req_to_token_pool=object()
    )
    backend = mod.ATOMDeepseekV4BackendForSgl(runner, speculative_num_steps=3)
    assert len(backend.attn_backends) == 3
    assert all(step.attn_backends is None for step in backend.attn_backends)
    leaves = _walk_step_backends(backend)
    assert len(leaves) == 3


# ---------------------------------------------------------------------------
# DSV4 draft-extend wrapper forwards iteration_ids to SGLang 1.0.0.
# ---------------------------------------------------------------------------


def _worker_class(seen: dict, *, decode_signature: str):
    """A fake ``EagleDraftWorker`` whose ``_draft_extend_for_decode`` records
    the keywords it receives. ``decode_signature`` picks the SGLang shape."""

    class EagleDraftWorker:
        def draft_forward(self, *args, **kwargs):
            return None

        def init_cuda_graphs(self):
            return None

    if decode_signature == "1.0.0":

        def _draft_extend_for_decode(self, batch, batch_result, *, iteration_ids=None):
            seen["iteration_ids"] = iteration_ids
            return "ok"

    elif decode_signature == "0.5.x":

        def _draft_extend_for_decode(self, batch, batch_result, *, kv_loc_plan=None):
            seen["kv_loc_plan"] = kv_loc_plan
            return "ok"

    else:
        raise AssertionError(decode_signature)

    EagleDraftWorker._draft_extend_for_decode = _draft_extend_for_decode
    return EagleDraftWorker


def _patch_dsv4(monkeypatch, worker_cls):
    _install_sglang_stubs(monkeypatch, worker_cls=worker_cls)
    register = _load(
        "test_register_dsv4_spec_patch", REPO / "atom" / "plugin" / "register.py"
    )
    register._patch_sglang_dsv4_spec_cuda_graph()
    return worker_cls


def test_dsv4_draft_extend_forwards_iteration_ids_on_1_0_0(monkeypatch):
    seen: dict = {}
    worker_cls = _patch_dsv4(monkeypatch, _worker_class(seen, decode_signature="1.0.0"))
    worker = worker_cls()
    plan = object()
    assert worker._draft_extend_for_decode(None, None, iteration_ids=plan) == "ok"
    assert seen["iteration_ids"] is plan


def test_dsv4_draft_extend_accepts_iteration_ids_keyword_without_error(monkeypatch):
    seen: dict = {}
    worker_cls = _patch_dsv4(monkeypatch, _worker_class(seen, decode_signature="1.0.0"))
    worker = worker_cls()
    # The exact call SGLang 1.0.0 makes must not raise TypeError.
    worker._draft_extend_for_decode(None, None, iteration_ids=None)
    assert seen["iteration_ids"] is None


def test_dsv4_draft_extend_still_forwards_kv_loc_plan_on_0_5x(monkeypatch):
    seen: dict = {}
    worker_cls = _patch_dsv4(monkeypatch, _worker_class(seen, decode_signature="0.5.x"))
    worker = worker_cls()
    plan = object()
    worker._draft_extend_for_decode(None, None, kv_loc_plan=plan)
    assert seen["kv_loc_plan"] is plan
