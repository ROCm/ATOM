# SPDX-License-Identifier: MIT

from __future__ import annotations

import subprocess
import sys
import textwrap

_PROBE_SETUP = """
import importlib
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "tests"))
from aiter_stub import atom_under_stubs

targets = {
    "aiter.ops.triton.conv.block_local_dynamic_conv1d",
    "aiter.ops.unified_attention",
}
adapters = {
    "atom.model_ops.dflash2_conv",
    "atom.model_ops.dflash2_attention",
}
real_import_module = importlib.import_module

def install_stub(name, *, package=False, **attributes):
    module = types.ModuleType(name)
    if package:
        module.__path__ = []
    module.__dict__.update(attributes)
    sys.modules[name] = module
    parent_name, _, child_name = name.rpartition(".")
    if parent_name in sys.modules:
        setattr(sys.modules[parent_name], child_name, module)
    return module

class Registration:
    def __init__(self, qualname):
        self.module_name, self.class_name = qualname.split(":", 1)

class ModelRegistry:
    models = {}

    @classmethod
    def register_model(cls, architecture, qualname):
        cls.models[architecture] = Registration(qualname)

    @classmethod
    def _try_load_model_cls(cls, architecture):
        registration = cls.models[architecture]
        module = importlib.import_module(registration.module_name)
        return getattr(module, registration.class_name)

def cache_probe(*args, **kwargs):
    return ModelRegistry._try_load_model_cls(*args, **kwargs)

cache_probe.cache_clear = lambda: None

def install_vllm_stubs():
    install_stub("vllm", package=True)
    install_stub(
        "vllm.config",
        package=True,
        CacheConfig=type("CacheConfig", (), {}),
        VllmConfig=type("VllmConfig", (), {}),
    )
    install_stub(
        "vllm.config.compilation",
        CUDAGraphMode=type("CUDAGraphMode", (), {}),
    )
    for name in (
        "vllm.model_executor",
        "vllm.model_executor.layers",
        "vllm.model_executor.layers.quantization",
        "vllm.model_executor.models",
        "vllm.attention",
    ):
        install_stub(name, package=True)
    install_stub(
        "vllm.model_executor.layers.quantization.base_config",
        QuantizationConfig=type("QuantizationConfig", (), {}),
    )
    install_stub(
        "vllm.model_executor.models.qwen3_dflash2",
        DFlash2Qwen3DecoderLayer=type("DFlash2Qwen3DecoderLayer", (), {}),
        DFlash2Qwen3ForCausalLM=type("DFlash2Qwen3ForCausalLM", (), {}),
        DFlash2Qwen3Model=type("DFlash2Qwen3Model", (), {}),
        DFlashGroupedConv=type("DFlashGroupedConv", (), {}),
    )
    install_stub(
        "vllm.model_executor.models.utils",
        maybe_prefix=lambda prefix, name: f"{prefix}.{name}" if prefix else name,
    )
    install_stub(
        "vllm.model_executor.models.registry",
        ModelRegistry=ModelRegistry,
        _try_load_model_cls=cache_probe,
        _try_inspect_model_cls=cache_probe,
    )
    attention = type("Attention", (), {})
    install_stub(
        "vllm.attention.layer",
        Attention=attention,
        MLAAttention=attention,
    )

def patch_unrelated_register_installers(plugin_register):
    plugin_register._set_plugin_mode = lambda: None
    plugin_register._install_shared_vllm_patches = lambda: None
    plugin_register._patch_vllm_harmony_parser_manager = lambda: None
    plugin_register._patch_vllm_attention_process_weights_after_loading = (
        lambda _attention: None
    )
    plugin_register.apply_vllm_spec_decode_patch = lambda: None
    installers = {
        "atom.plugin.vllm.kimi_k3_kda_autotune_patch": (
            "apply_vllm_kimi_k3_kda_autotune_patch",
        ),
        "atom.plugin.vllm.deepseek_v41_state_reserve_patch": (
            "apply_vllm_v41_state_reserve_patch",
        ),
        "atom.plugin.vllm.scheduler": ("apply_vllm_v41_local_hit_cap_patch",),
        "atom.plugin.vllm.deepseek_v4_cudagraph_patch": (
            "apply_vllm_v4_breakable_cudagraph_opt_out",
            "apply_vllm_v4_prefill_not_uniform_patch",
        ),
        "atom.plugin.vllm.deepseek_v4_state_checkpoint": (
            "apply_vllm_v4_prefix_install",
        ),
        "atom.plugin.vllm.deepseek_v41_state_checkpoint": (
            "apply_vllm_v41_prefix_install",
        ),
        "atom.plugin.vllm.gdn_backend": ("register_gdn_attention_backend",),
        "atom.plugin.vllm.dspark_dcp_patch": (
            "apply_vllm_dspark_dcp_config_patch",
        ),
        "atom.plugin.vllm.cudagraph_memory_profiler_patch": (
            "apply_vllm_cudagraph_memory_profiler_patch",
        ),
        "atom.plugin.vllm.graph_capture_patch": ("apply_graph_capture_patch",),
        "atom.plugin.vllm.mori_patch": ("apply_vllm_mori_patch",),
        "atom.plugin.vllm.qwen35_attention_patch": (
            "apply_qwen35_vllm_attention_patch",
        ),
        "atom.plugin.vllm.req_id_passthrough_patch": (
            "apply_vllm_req_id_passthrough_patch",
        ),
        "atom.plugin.vllm.v41_speculative": (
            "patch_v41_speculative_commit",
            "patch_v41_speculative_scheduling",
        ),
    }
    for module_name, function_names in installers.items():
        install_stub(
            module_name,
            **{function_name: (lambda: None) for function_name in function_names},
        )

def guarded_import_module(name, package=None):
    if name in targets:
        raise ImportError(f"simulated transitive AIter failure in {name}")
    return real_import_module(name, package)

importlib.import_module = guarded_import_module
"""


def _run_probe(body: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(_PROBE_SETUP + body)],
        check=False,
        capture_output=True,
        text=True,
    )


def test_native_llama_qwen_registry_discovery_does_not_import_dflash_adapters():
    result = _run_probe("""
install_stub("atom.models.llama", LlamaForCausalLM=object())
install_stub("atom.models.qwen3", Qwen3ForCausalLM=object())
registry = real_import_module("atom.models.registry")
for architecture in ("LlamaForCausalLM", "Qwen3ForCausalLM"):
    qualname = registry.support_model_arch_dict[architecture]
    module_name, class_name = qualname.rsplit(".", 1)
    implementation = real_import_module(module_name)
    assert getattr(implementation, class_name) is not None
assert adapters.isdisjoint(sys.modules)
""")
    assert result.returncode == 0, result.stderr


def test_vllm_llama_registry_discovery_does_not_import_dflash_adapters():
    result = _run_probe("""
install_vllm_stubs()
install_stub(
    "atom.plugin.vllm.model_wrapper",
    ATOMForCausalLM=object(),
    ATOMMoEForCausalLM=object(),
)
with atom_under_stubs() as load:
    plugin_register = load("atom.plugin.vllm.register")
    patch_unrelated_register_installers(plugin_register)
    plugin_register.register_model()
    for architecture in ("LlamaForCausalLM", "Qwen3ForCausalLM"):
        assert ModelRegistry._try_load_model_cls(architecture) is not None
    dflash = ModelRegistry.models["DFlash2DraftModel"]
    assert dflash.module_name == "atom.plugin.vllm.models.dflash2"
    assert "atom.plugin.vllm.models.dflash2" not in sys.modules
    assert adapters.isdisjoint(sys.modules)
assert "atom.plugin.vllm.register" not in sys.modules
""")
    assert result.returncode == 0, result.stderr


def test_native_dflash_selection_surfaces_transitive_aiter_failure():
    result = _run_probe("""
with atom_under_stubs() as load:
    try:
        drafter = load("atom.spec_decode.drafter")
        from atom.utils import resolve_obj_by_qualname
        resolve_obj_by_qualname(
            drafter.support_draft_model_arch_dict["DFlash2DraftModel"]
        )
    except ImportError as error:
        assert str(error) == (
            "simulated transitive AIter failure in "
            "aiter.ops.unified_attention"
        )
    else:
        raise AssertionError("DFlash selection hid the transitive AIter failure")
assert "atom.models.qwen38.dflash2" not in sys.modules
assert adapters.isdisjoint(sys.modules)
""")
    assert result.returncode == 0, result.stderr


def test_plugin_dflash_selection_surfaces_transitive_aiter_failure():
    result = _run_probe("""
install_vllm_stubs()
install_stub(
    "atom.plugin.vllm.model_wrapper",
    ATOMForCausalLM=object(),
    ATOMMoEForCausalLM=object(),
)
with atom_under_stubs() as load:
    plugin_register = load("atom.plugin.vllm.register")
    patch_unrelated_register_installers(plugin_register)
    plugin_register.register_model()
    assert "atom.plugin.vllm.models.dflash2" not in sys.modules
    try:
        ModelRegistry._try_load_model_cls("DFlash2DraftModel")
    except ImportError as error:
        assert str(error) == (
            "simulated transitive AIter failure in "
            "aiter.ops.triton.conv.block_local_dynamic_conv1d"
        )
    else:
        raise AssertionError("DFlash selection hid the transitive AIter failure")
assert "atom.plugin.vllm.models.dflash2" not in sys.modules
assert adapters.isdisjoint(sys.modules)
""")
    assert result.returncode == 0, result.stderr
