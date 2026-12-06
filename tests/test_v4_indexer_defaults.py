# SPDX-License-Identifier: MIT

import ast
import importlib.util
import sys
from copy import copy
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from transformers import PretrainedConfig

import atom.config as config_module
from atom.config import CompilationConfig, Config, SpeculativeConfig

_V4_KERNELS_INIT = (
    Path(__file__).resolve().parents[1] / "atom/model_ops/v4_kernels/__init__.py"
)


class _GfxProbe:
    def __init__(self, gfx: str):
        self.gfx = gfx
        self.calls = 0

    def __call__(self) -> str:
        self.calls += 1
        return self.gfx


def _install_chip_info_stub(monkeypatch, get_gfx, asm_supported: bool = True) -> None:
    aiter = ModuleType("aiter")
    aiter.__path__ = []
    jit = ModuleType("aiter.jit")
    jit.__path__ = []
    utils = ModuleType("aiter.jit.utils")
    utils.__path__ = []
    chip_info = ModuleType("aiter.jit.utils.chip_info")
    chip_info.get_gfx = get_gfx
    chip_info.get_gfx_runtime = get_gfx
    # False stands for MI450 A0, where aiter refuses its gfx1250 B0+ ASM.
    asm_guard = ModuleType("aiter.jit.utils.asm_guard")
    asm_guard.is_gfx1250_asm_supported = lambda: asm_supported

    aiter.jit = jit
    jit.utils = utils
    utils.chip_info = chip_info
    utils.asm_guard = asm_guard
    monkeypatch.setitem(sys.modules, "aiter", aiter)
    monkeypatch.setitem(sys.modules, "aiter.jit", jit)
    monkeypatch.setitem(sys.modules, "aiter.jit.utils", utils)
    monkeypatch.setitem(sys.modules, "aiter.jit.utils.chip_info", chip_info)
    monkeypatch.setitem(sys.modules, "aiter.jit.utils.asm_guard", asm_guard)


def _load_v4_kernels(monkeypatch, gfx: str):
    import atom.model_ops as model_ops_package

    probe = _GfxProbe(gfx)
    _install_chip_info_stub(monkeypatch, probe)

    tree = ast.parse(
        _V4_KERNELS_INIT.read_text(encoding="utf-8"),
        filename=str(_V4_KERNELS_INIT),
    )
    package_prefix = "atom.model_ops.v4_kernels."
    for node in tree.body:
        if not isinstance(node, ast.ImportFrom):
            continue
        module_name = node.module or ""
        if not module_name.startswith(package_prefix):
            continue
        stub = ModuleType(module_name)
        for imported in node.names:
            setattr(stub, imported.name, object())
        monkeypatch.setitem(sys.modules, module_name, stub)

    module_name = "atom.model_ops.v4_kernels"
    spec = importlib.util.spec_from_file_location(
        module_name,
        _V4_KERNELS_INIT,
        submodule_search_locations=[str(_V4_KERNELS_INIT.parent)],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    monkeypatch.setattr(model_ops_package, "v4_kernels", module, raising=False)
    spec.loader.exec_module(module)
    return module, probe


def _make_config(
    monkeypatch,
    *,
    gfx: str = "gfx950",
    architectures: list[str] | None = None,
    asm_supported: bool = True,
    **overrides,
):
    hf_config = PretrainedConfig(
        architectures=(
            ["DeepseekV4ForCausalLM"] if architectures is None else architectures
        ),
        max_position_embeddings=8192,
    )
    monkeypatch.setattr(
        config_module,
        "get_hf_config",
        lambda _model, trust_remote_code=False: hf_config,
    )
    monkeypatch.setattr(config_module, "get_generation_config", lambda _model: None)
    monkeypatch.setattr(
        config_module,
        "QuantizationConfig",
        lambda *_args, **_kwargs: SimpleNamespace(exclude_layers=[]),
    )
    monkeypatch.setattr(
        config_module,
        "is_plugin_mode",
        lambda: overrides.get("plugin_config") is not None,
    )

    probe = _GfxProbe(gfx)
    _install_chip_info_stub(monkeypatch, probe, asm_supported)
    # a V4 asking for fp8 KV is probed for its arch (the fp8 -> bf16 fallback), which
    # the tests of the indexer default's own probing leave out of their counts
    kv = "bf16" if architectures is None or "Llama" not in architectures[0] else "fp8"
    config = Config(
        model="test-model",
        torch_profiler_dir=None,
        compilation_config=CompilationConfig(level=0, use_cudagraph=False),
        **{"kv_cache_dtype": kv, **overrides},
    )
    config.quant_config = None
    return config, probe


@pytest.mark.parametrize(
    "gfx, asm_supported, kv",
    [
        ("gfx950", True, "fp8"),
        ("gfx1250", True, "fp8"),
        # MI450 A0: aiter's fp8 (2buff) decode is B0+ ASM only (ATOM #4121).
        ("gfx1250", False, "bf16"),
        ("gfx942", True, "bf16"),
    ],
)
def test_v4_fp8_kv_is_settled_by_config_with_the_arch_aiter_serves_it_on(
    monkeypatch, gfx, asm_supported, kv
):
    """aiter's V4 fp8 (2buff) KV runs on gfx950 / gfx1250 B0+ only; elsewhere `Config`
    makes the KV bf16 itself, so a speculative draft resolved after it (it shares the
    target's pool) is not left asking for fp8 against a bf16 pool."""
    monkeypatch.setattr(SpeculativeConfig, "_resolve_synthetic_acceptance", lambda s: 0)
    spec = SpeculativeConfig(
        method="dspark",
        model="draft",
        num_speculative_tokens=3,
        draft_model_hf_config=PretrainedConfig(architectures=["DeepseekV4DSparkModel"]),
    )
    config, _ = _make_config(
        monkeypatch,
        gfx=gfx,
        asm_supported=asm_supported,
        kv_cache_dtype="fp8",
        speculative_config=spec,
    )

    assert config.kv_cache_dtype == kv
    assert spec.draft_kv_dtype == kv


def test_v4_fp8_fallback_is_not_applied_under_a_plugin(monkeypatch):
    config, probe = _make_config(
        monkeypatch,
        gfx="gfx942",
        kv_cache_dtype="fp8",
        plugin_config=SimpleNamespace(is_vllm=False, vllm_config=None),
    )

    assert config.kv_cache_dtype == "fp8"
    assert probe.calls == 0


@pytest.mark.parametrize("gfx", ["gfx950", "gfx1250", "future_gfx"])
def test_native_v4_defaults_indexer_to_fp4(monkeypatch, gfx):
    config, probe = _make_config(monkeypatch, gfx=gfx)

    assert config.index_cache_dtype == "fp4"
    assert config.kv_cache_block_size == 256
    assert probe.calls == 2


def test_native_v4_defaults_indexer_to_fp8_on_gfx942(monkeypatch):
    config, probe = _make_config(monkeypatch, gfx="gfx942")

    assert config.index_cache_dtype == "fp8"
    assert probe.calls == 1


@pytest.mark.parametrize("integration", ["plugin", "transfer"])
def test_v4_integrations_without_fp4_layout_default_to_fp8(monkeypatch, integration):
    overrides = {}
    if integration == "plugin":
        overrides["plugin_config"] = SimpleNamespace(
            is_vllm=False,
            vllm_config=None,
        )
    else:
        overrides["kv_transfer_config"] = {"kv_role": "producer"}

    config, probe = _make_config(monkeypatch, **overrides)

    assert config.index_cache_dtype == "fp8"
    assert probe.calls == 0


@pytest.mark.parametrize("requested", ["bf16", "fp8", "fp4"])
@pytest.mark.parametrize("gfx", ["gfx942", "gfx950"])
def test_v4_preserves_explicit_indexer_dtype(monkeypatch, requested, gfx):
    config, probe = _make_config(
        monkeypatch,
        gfx=gfx,
        index_cache_dtype=requested,
    )

    assert config.index_cache_dtype == requested
    assert probe.calls == int(requested == "fp4")


def test_non_v4_indexer_defaults_to_kv_cache_dtype(monkeypatch):
    config, probe = _make_config(
        monkeypatch,
        architectures=["LlamaForCausalLM"],
    )

    assert config.index_cache_dtype == config.kv_cache_dtype == "fp8"
    assert probe.calls == 0


@pytest.mark.parametrize(
    "architecture",
    ["DeepseekV4ForCausalLM", "DeepseekV4MTPModel", "DeepseekV4DSparkModel"],
)
@pytest.mark.parametrize("gfx", ["gfx950", "gfx1250"])
@pytest.mark.parametrize("backend", ["opus", "flydsl"])
def test_v4_layout_snapshot_keys_page_and_compile_caches(
    monkeypatch, architecture, gfx, backend
):
    from atom.kv_transfer.offload.config import build_page_namespace

    monkeypatch.setenv("ATOM_V4_UNIFIED_MQA", backend)
    config, _ = _make_config(
        monkeypatch, gfx=gfx, architectures=[architecture], index_cache_dtype="fp4"
    )
    expected = (
        "fp4-gfx1250-natural"
        if gfx == "gfx1250"
        else "fp4-gfx950-opus" if backend == "opus" else "fp4-gfx950-preshuffle"
    )
    assert config.index_cache_layout == expected
    offload = SimpleNamespace(chunk_size=8192)
    namespace = build_page_namespace(config, offload, 4)
    compile_hash = config.compute_hash()
    # Old persisted FP4 pages did not identify their physical layout.
    legacy = copy(config)
    legacy.index_cache_layout = None
    assert build_page_namespace(legacy, offload, 4) != namespace

    monkeypatch.setenv("ATOM_V4_UNIFIED_MQA", "flydsl" if backend == "opus" else "opus")
    assert build_page_namespace(config, offload, 4) == namespace
    assert config.compute_hash() == compile_hash
    other, _ = _make_config(
        monkeypatch, gfx=gfx, architectures=[architecture], index_cache_dtype="fp4"
    )
    same_layout = gfx == "gfx1250"
    assert (build_page_namespace(other, offload, 4) == namespace) is same_layout
    assert (other.compute_hash() == compile_hash) is same_layout


@pytest.mark.parametrize(
    ("gfx", "expected"),
    [("gfx942", False), ("gfx950", True), ("gfx1250", True)],
)
def test_fp4_indexer_runtime_predicate(monkeypatch, caplog, gfx, expected):
    v4_kernels, probe = _load_v4_kernels(monkeypatch, gfx)

    with caplog.at_level("WARNING", logger="atom"):
        enabled = v4_kernels.fp4_indexer_enabled("fp4", warn=True)

    assert enabled is expected
    assert probe.calls == 1
    assert ("unsupported" in caplog.text) is (not expected)


def test_non_fp4_indexer_predicate_does_not_query_arch(monkeypatch):
    v4_kernels, probe = _load_v4_kernels(monkeypatch, "gfx950")

    assert not v4_kernels.fp4_indexer_enabled("fp8")
    assert probe.calls == 0


@pytest.mark.parametrize(
    "gfx,backend,dtype,expected",
    [
        ("gfx950", "flydsl", "fp4", "fp4_gfx950_flydsl"),
        ("gfx950", "opus", "fp4", "fp4_gfx950_opus"),
        ("gfx1250", "opus", "fp4", "fp4"),
        ("gfx950", "flydsl", "fp8", "fp8_per_row"),
        ("gfx950", "opus", "fp8", "fp8_per_row"),
        ("gfx942", "flydsl", "fp4", "fp8_per_row"),
    ],
)
def test_indexer_initializes_compressor_writer_layout(
    monkeypatch, gfx, backend, dtype, expected
):
    """Plugins and graph tracing need the writer mode before cache binding."""
    from atom.model_ops.attentions.pool_layout import v4_pool_fields

    v4_kernels, _ = _load_v4_kernels(monkeypatch, gfx)
    config = SimpleNamespace(
        max_model_len=64,
        index_cache_dtype=dtype,
        index_cache_layout=v4_pool_fields.fp4_indexer_layout_for_arch(
            gfx, backend=backend
        ),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    path = _V4_KERNELS_INIT.parents[2] / "models/deepseek_v4/__init__.py"
    tree = ast.parse(path.read_text(), filename=str(path))
    indexer = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "Indexer"
    )
    # Run the actual constructor, isolating projections and unrelated GPU
    # forward methods so this regression also runs in CPU-only CI.
    indexer.body = [
        node
        for node in indexer.body
        if isinstance(node, ast.FunctionDef) and node.name == "__init__"
    ]
    namespace = dict(
        vars(v4_pool_fields),
        nn=torch.nn,
        torch=torch,
        DeepseekV4Args=SimpleNamespace,
        ReplicatedLinear=lambda *args, **kwargs: torch.nn.Identity(),
        Compressor=lambda *args, **kwargs: SimpleNamespace(),
        get_current_atom_config=lambda: config,
        fp4_indexer_enabled=v4_kernels.fp4_indexer_enabled,
        get_gfx_runtime=lambda: gfx,
        # A later environment change must not reinterpret the allocated cache.
        envs=SimpleNamespace(
            ATOM_V4_UNIFIED_MQA="flydsl" if backend == "opus" else "opus"
        ),
        NATURAL="natural",
        MFMA="mfma",
        PRESHUFFLE="preshuffle",
    )
    exec(  # noqa: S102 -- execute only the checked-in constructor AST
        compile(ast.Module(body=[indexer], type_ignores=[]), str(path), "exec"),
        namespace,
    )
    args = SimpleNamespace(
        dim=16,
        index_n_heads=64,
        index_head_dim=128,
        rope_head_dim=64,
        index_topk=16,
        q_lora_rank=8,
        quant_config=None,
    )
    module = namespace["Indexer"](args, prefix="layers.0.attn.indexer")

    assert module.quant_mode == expected
    assert module.compressor.quant_mode == expected
    assert config.compilation_config.static_forward_context[module.prefix] is module
