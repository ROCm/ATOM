# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU contracts for selector binding and hook isolation with test doubles."""

import ast
import hashlib
import importlib.metadata
import os
import sys
from pathlib import Path
from types import CodeType, FunctionType, SimpleNamespace

import pytest
import torch

from atom.plugin.sglang.patches import qwen4_exp_target_argmax_patch as patch

# A small external caller lets CPU CI exercise isolation without installing
# SGLang or copying its verification algorithm into ATOM's test tree.
_CALLER = """def eagle_sample(verify_input, batch, logits_output, grammar_mask=None,
                 uno_target_max_top_k=None, *, watermark_state=None,
                 watermark_full_mask=True):
    logits = transform(logits_output.next_token_logits)
    ids = torch.argmax(logits, dim=-1)
    return verify_tree_greedy_func(ids)
"""


@pytest.fixture(autouse=True)
def aiter_arch_contract(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "aiter.jit.utils.chip_info",
        SimpleNamespace(get_gfx_runtime=lambda: "gfx942"),
    )


@pytest.fixture
def external_caller(tmp_path, monkeypatch):
    path = tmp_path / "eagle_fixture.py"
    path.write_text(_CALLER)
    namespace = {
        "torch": torch,
        "_is_hip": True,
        "transform": lambda logits: logits,
        "verify_tree_greedy_func": lambda ids: ids,
    }
    # This source is the fixed external caller fixture above.
    exec(compile(_CALLER, str(path), "exec"), namespace)  # noqa: S102
    monkeypatch.setattr(
        patch, "_EAGLE_SOURCE_SHA256", hashlib.sha256(_CALLER.encode()).hexdigest()
    )
    return namespace["eagle_sample"], namespace


def test_private_globals_keep_late_bindings_and_cloned_logits(external_caller):
    original, namespace = external_caller
    private = patch._specialize_eagle_sample(original)
    assert private is not None
    logits = torch.tensor([[1.0, 2.0]])
    seen = []

    def transform(value):
        namespace["verify_tree_greedy_func"] = lambda ids: ids + 10
        return value.clone().flip(-1)

    def select(value, dim=-1):
        seen.append(value)
        return torch.argmax(value, dim=dim)

    namespace["transform"] = transform
    private.__globals__.torch_view.argmax = select
    real_argmax = torch.argmax
    got = private(None, None, SimpleNamespace(next_token_logits=logits))
    assert got.tolist() == [10]
    assert seen[0].data_ptr() != logits.data_ptr()
    assert torch.equal(seen[0], torch.tensor([[2.0, 1.0]]))
    assert torch.equal(logits, torch.tensor([[1.0, 2.0]]))
    assert torch.argmax is real_argmax and namespace["torch"] is torch


def test_private_exception_does_not_change_torch(external_caller):
    original, namespace = external_caller
    private = patch._specialize_eagle_sample(original)
    real_argmax = torch.argmax

    def fail(*args, **kwargs):
        raise RuntimeError("selector failed")

    private.__globals__.torch_view.argmax = fail
    with pytest.raises(RuntimeError, match="selector failed"):
        private(None, None, SimpleNamespace(next_token_logits=torch.ones(1, 2)))
    assert torch.argmax is real_argmax and namespace["torch"] is torch
    assert original(
        None, None, SimpleNamespace(next_token_logits=torch.ones(1, 2))
    ).tolist() == [0]


@pytest.mark.parametrize(
    "change", ["source", "code", "defaults", "wrapper", "signature"]
)
def test_unaudited_function_is_rejected(external_caller, monkeypatch, change):
    original, _ = external_caller
    if change == "source":
        monkeypatch.setattr(patch, "_EAGLE_SOURCE_SHA256", "unreviewed")
    elif change == "code":
        original.__code__ = (lambda *args, **kwargs: None).__code__
    elif change == "defaults":
        original.__defaults__ = (None, 1)
    elif change == "wrapper":
        original.__wrapped__ = lambda: None
    else:
        original.__signature__ = "unknown signature"
    assert patch._specialize_eagle_sample(original) is None


@pytest.fixture
def registered_hook(external_caller, monkeypatch):
    """Record the external registration API; no fake atom/config modules."""
    original, namespace = external_caller
    records = {}
    registry = SimpleNamespace(_hooks=records, _patched=set())
    around_type = object()

    def register(target, hook, kind):
        records.setdefault(target, []).append((kind, hook, None))

    registry.register = register
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.plugins.hook_registry",
        SimpleNamespace(
            HookRegistry=registry, HookType=SimpleNamespace(AROUND=around_type)
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.speculative",
        SimpleNamespace(
            eagle_utils=SimpleNamespace(eagle_sample=original, _is_hip=True)
        ),
    )
    monkeypatch.setattr(patch, "_registered", False)
    monkeypatch.setattr(patch.qwen4_exp_rocm_patch, "_qwen4_exp_loaded", False)
    patch.register_qwen4_exp_target_argmax()
    assert len(records[patch._TARGET]) == 1
    registry._patched.add(patch._TARGET)
    verify = SimpleNamespace(tree_topk=1)
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_idle=lambda: False),
        sampling_info=SimpleNamespace(is_all_greedy=True),
    )
    output = SimpleNamespace(
        next_token_logits=torch.tensor([[1.0, 2.0]]).as_subclass(_CudaInputOnCPU)
    )
    monkeypatch.setitem(
        sys.modules,
        "aiter",
        SimpleNamespace(topk_select=lambda value, k, tie: torch.topk(value, k, dim=-1)),
    )
    return (
        original,
        namespace,
        registry,
        records[patch._TARGET][0][1],
        verify,
        batch,
        output,
    )


def test_registration_precedes_model_recognition_and_is_idempotent(
    registered_hook, monkeypatch
):
    original, _, registry, hook, verify, batch, output = registered_hook
    selected = []

    def select(logits, dim=-1, **kwargs):
        selected.append(True)
        return torch.argmax(logits, dim=dim)

    monkeypatch.setattr(patch, "greedy_target_ids", select)
    assert hook(original, verify, batch, output).tolist() == [1]
    assert selected == []
    patch.qwen4_exp_rocm_patch.note_qwen4_exp_loaded()
    assert hook(original, verify, batch, output).tolist() == [1]
    assert selected == [True]
    patch.register_qwen4_exp_target_argmax()
    assert len(registry._hooks[patch._TARGET]) == 1


@pytest.mark.parametrize(
    "reason",
    [
        "idle",
        "sampling",
        "tree",
        "wrapper",
        "body",
    ],
)
def test_hook_falls_back_without_selector(registered_hook, monkeypatch, reason):
    original, _namespace, _registry, hook, verify, batch, output = registered_hook
    monkeypatch.setattr(patch.qwen4_exp_rocm_patch, "_qwen4_exp_loaded", True)

    def unexpected(*args, **kwargs):
        raise AssertionError("fallback must not call AITER")

    monkeypatch.setattr(patch, "greedy_target_ids", unexpected)
    if reason == "idle":
        batch.forward_mode.is_idle = lambda: True
    elif reason == "sampling":
        batch.sampling_info.is_all_greedy = False
    elif reason == "tree":
        verify.tree_topk = 2
    elif reason == "wrapper":

        def wrapper(*args, **kwargs):
            return original(*args, **kwargs)

        assert hook(wrapper, verify, batch, output).tolist() == [1]
        return
    else:
        original.__code__ = (lambda *args, **kwargs: torch.tensor([1])).__code__
    assert hook(original, verify, batch, output).tolist() == [1]


class _CudaInputOnCPU(torch.Tensor):
    """Only the routing metadata is CUDA; no GPU behavior is simulated here."""

    @property
    def is_cuda(self):
        return True


def test_selector_calls_existing_aiter_api_and_returns_int64():
    logits = torch.zeros(2, 8192).as_subclass(_CudaInputOnCPU)
    calls = []

    def topk_select(value, k, *, tie):
        calls.append((value, k, tie))
        return torch.empty(2, 1), torch.tensor([[7], [3]], dtype=torch.int32)

    got = patch.greedy_target_ids(logits, _topk_select=topk_select)
    assert len(calls) == 1 and calls[0][0] is logits and calls[0][1:] == (1, "low")
    assert got.dtype == torch.int64 and got.shape == (2,) and got.tolist() == [7, 3]


@pytest.mark.parametrize("kind", ["cpu", "dtype", "rank", "empty", "stride", "dim"])
def test_selector_unsupported_input_keeps_torch(kind):
    logits = torch.randn(4, 8192).as_subclass(_CudaInputOnCPU)
    dim = -1
    if kind == "cpu":
        logits = torch.randn(4, 8192)
    elif kind == "dtype":
        logits = logits.to(torch.bfloat16)
    elif kind == "rank":
        logits = logits.unsqueeze(0)
    elif kind == "empty":
        logits = logits[:0]
    elif kind == "stride":
        logits = logits[::2]
    else:
        dim = 0

    def unexpected(*args, **kwargs):
        raise AssertionError("unsupported input reached AITER")

    assert torch.equal(
        patch.greedy_target_ids(logits, dim=dim, _topk_select=unexpected),
        torch.argmax(logits, dim=dim),
    )


def test_registry_reset_does_not_reinstall_existing_wrapper(registered_hook):
    _, _, registry, _, _, _, _ = registered_hook
    # SGLang reset clears its tables, not functions that apply_hooks installed.
    # The ATOM startup entry point must not add a second wrapper after a reset.
    registry._hooks.clear()
    registry._patched.clear()
    patch.register_qwen4_exp_target_argmax()
    assert not registry._hooks


@pytest.mark.parametrize(
    "body",
    [
        "global state\nstate = 1",
        "global state\ndel state",
        "def nested():\n    global state\n    state = 1\nnested()",
        "def nested():\n    global state\n    del state\nnested()",
    ],
)
def test_private_body_cannot_write_module_globals(tmp_path, monkeypatch, body):
    source = _CALLER.replace(
        "    logits = transform",
        "    " + body.replace("\n", "\n    ") + "\n    logits = transform",
    )
    path = tmp_path / "eagle_global_writer.py"
    path.write_text(source)
    state = object()
    namespace = {"torch": torch, "state": state}
    # The fixed cases above are source fixtures, never an executed EAGLE call.
    exec(compile(source, str(path), "exec"), namespace)  # noqa: S102
    monkeypatch.setattr(
        patch, "_EAGLE_SOURCE_SHA256", hashlib.sha256(source.encode()).hexdigest()
    )
    assert patch._specialize_eagle_sample(namespace["eagle_sample"]) is None
    assert namespace["state"] is state


@pytest.mark.parametrize("missing", ["_patched", "_hooks"])
def test_registration_with_missing_hook_state(external_caller, monkeypatch, missing):
    original, _ = external_caller

    def unexpected(*args, **kwargs):
        raise AssertionError("unknown hook state must keep upstream")

    registry = SimpleNamespace(_hooks={}, _patched=set(), register=unexpected)
    eagle_utils = SimpleNamespace(eagle_sample=original, _is_hip=True)
    delattr(registry, missing)
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.plugins.hook_registry",
        SimpleNamespace(
            HookRegistry=registry, HookType=SimpleNamespace(AROUND=object())
        ),
    )
    monkeypatch.setitem(
        sys.modules, "sglang.srt.speculative", SimpleNamespace(eagle_utils=eagle_utils)
    )
    monkeypatch.setattr(patch, "_registered", False)
    patch.register_qwen4_exp_target_argmax()


@pytest.mark.parametrize("missing", ["_is_hip", "eagle_sample"])
def test_registration_requires_eagle_utils_names(external_caller, monkeypatch, missing):
    original, _ = external_caller
    eagle_utils = SimpleNamespace(eagle_sample=original, _is_hip=True)
    delattr(eagle_utils, missing)
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.plugins.hook_registry",
        SimpleNamespace(
            HookRegistry=SimpleNamespace(_hooks={}, _patched=set()),
            HookType=SimpleNamespace(AROUND=object()),
        ),
    )
    monkeypatch.setitem(
        sys.modules, "sglang.srt.speculative", SimpleNamespace(eagle_utils=eagle_utils)
    )
    monkeypatch.setattr(patch, "_registered", False)
    with pytest.raises(AttributeError):
        patch.register_qwen4_exp_target_argmax()


def test_supported_sglang_eagle_body_matches_pin():
    """Audit installed/explicit SGLang source without importing its GPU modules."""
    explicit = os.environ.get("ATOM_TEST_SGLANG_EAGLE_SOURCE")
    if explicit:
        path = Path(explicit)
    else:
        try:
            distribution = importlib.metadata.distribution("sglang")
        except importlib.metadata.PackageNotFoundError:
            pytest.skip("SGLang source unavailable; set ATOM_TEST_SGLANG_EAGLE_SOURCE")
        path = Path(distribution.locate_file("sglang/srt/speculative/eagle_utils.py"))
    _assert_eagle_source_is_audited(path)


def _assert_eagle_source_is_audited(path):
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "eagle_sample"
    ]
    assert len(nodes) == 1 and not nodes[0].decorator_list
    body = "".join(
        source.splitlines(keepends=True)[nodes[0].lineno - 1 : nodes[0].end_lineno]
    )
    assert hashlib.sha256(body.encode()).hexdigest() == patch._EAGLE_SOURCE_SHA256
    module = compile(
        source, str(path), "exec", dont_inherit=True, optimize=sys.flags.optimize
    )
    code = next(
        value
        for value in module.co_consts
        if isinstance(value, CodeType) and value.co_name == "eagle_sample"
    )
    # Compile-only audit: no dependency module or model code executes.
    # Globals only need names the specialize gate inspects; the body is not run.
    original = FunctionType(
        code,
        {"torch": torch, "sampling_argmax": torch.argmax},
        "eagle_sample",
        (None, None),
    )
    original.__kwdefaults__ = {
        "watermark_state": None,
        "watermark_full_mask": True,
        "simulated_acc_len": None,
        "simulated_acc_len_rng": None,
        "sparse_bonus_argmax": False,
        "local_keys": None,
    }
    assert patch._specialize_eagle_sample(original) is not None


def test_changed_source_does_not_satisfy_pin(external_caller, tmp_path):
    # external_caller binds the original source pin; keep it while changing the body.
    path = tmp_path / "changed_eagle.py"
    path.write_text(
        _CALLER.replace(
            "    ids = torch.argmax",
            "    logits = logits.clone()\n    ids = torch.argmax",
        )
    )
    with pytest.raises(AssertionError):
        _assert_eagle_source_is_audited(path)


def test_registered_arch_and_selector_are_resolved_once(registered_hook, monkeypatch):
    original, _, _, hook, verify, batch, output = registered_hook
    monkeypatch.setattr(patch.qwen4_exp_rocm_patch, "_qwen4_exp_loaded", True)
    queries, selected = [], []

    def arch():
        queries.append(True)
        return "gfx942"

    def select(value, k, *, tie):
        selected.append((k, tie))
        return torch.topk(value, k, dim=-1)

    def unexpected(*args, **kwargs):
        raise AssertionError("steady-state call repeated architecture/import lookup")

    monkeypatch.setitem(
        sys.modules, "aiter.jit.utils.chip_info", SimpleNamespace(get_gfx_runtime=arch)
    )
    monkeypatch.setitem(sys.modules, "aiter", SimpleNamespace(topk_select=select))
    assert hook(original, verify, batch, output).tolist() == [1]
    monkeypatch.setitem(
        sys.modules,
        "aiter.jit.utils.chip_info",
        SimpleNamespace(get_gfx_runtime=unexpected),
    )
    monkeypatch.setitem(sys.modules, "aiter", SimpleNamespace(topk_select=unexpected))
    assert hook(original, verify, batch, output).tolist() == [1]
    assert queries == [True] and selected == [(1, "low"), (1, "low")]


def test_gfx942_binds_sampling_argmax_override(registered_hook, monkeypatch):
    """1.0.0 eagle_sample loads ``sampling_argmax``; gfx942 must override it."""
    original, _, _, hook, verify, batch, output = registered_hook
    monkeypatch.setattr(patch.qwen4_exp_rocm_patch, "_qwen4_exp_loaded", True)
    selected = []

    def select(value, k, *, tie):
        selected.append((k, tie))
        return torch.topk(value, k, dim=-1)

    monkeypatch.setitem(sys.modules, "aiter", SimpleNamespace(topk_select=select))
    assert hook(original, verify, batch, output).tolist() == [1]
    private = next(
        cell.cell_contents
        for cell in hook.__closure__
        if isinstance(cell.cell_contents, FunctionType)
        and isinstance(cell.cell_contents.__globals__, patch._EagleGlobals)
    )
    g = private.__globals__
    assert g.sampling_argmax_override is not None
    assert g["sampling_argmax"] is g.sampling_argmax_override
    ids = g["sampling_argmax"](
        torch.tensor([[0.1, 0.9, 0.2]]).as_subclass(_CudaInputOnCPU)
    )
    assert ids.tolist() == [1]
    assert selected == [(1, "low"), (1, "low")]


def test_registered_unsupported_arch_uses_original_body(registered_hook, monkeypatch):
    original, _, _, hook, verify, batch, output = registered_hook
    monkeypatch.setattr(patch.qwen4_exp_rocm_patch, "_qwen4_exp_loaded", True)
    queries = []

    def arch():
        queries.append(True)
        return "gfx950"

    def unexpected(*args, **kwargs):
        raise AssertionError("unsupported architecture entered private EAGLE body")

    monkeypatch.setitem(
        sys.modules, "aiter.jit.utils.chip_info", SimpleNamespace(get_gfx_runtime=arch)
    )
    monkeypatch.setattr(patch._EagleGlobals, "__getitem__", unexpected)
    for _ in range(2):
        assert hook(original, verify, batch, output).tolist() == [1]
    assert queries == [True]


def test_plugin_entry_point_registers_target_argmax():
    # CPU CI has no SGLang. Check the real entry point's unconditional wiring
    # without importing its unrelated optional runtime dependencies.
    source = Path(__file__).resolve().parents[1] / "atom/plugin/sglang/register.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    entry = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "register_plugin"
    )
    target = "register_qwen4_exp_target_argmax"
    imports = [
        index
        for index, node in enumerate(entry.body)
        if isinstance(node, ast.ImportFrom)
        and node.level == 0
        and node.module == "atom.plugin.sglang.patches.qwen4_exp_target_argmax_patch"
        and any(name.name == target and name.asname is None for name in node.names)
    ]
    calls = [
        index
        for index, node in enumerate(entry.body)
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == target
        and not node.value.args
        and not node.value.keywords
    ]
    assert len(imports) == len(calls) == 1
    assert imports[0] < calls[0]
