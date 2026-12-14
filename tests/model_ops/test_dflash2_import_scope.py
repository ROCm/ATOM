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
