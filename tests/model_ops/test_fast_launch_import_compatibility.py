# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Check actual fast-launch consumers in fresh CPU import processes."""

import importlib.abc
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

FAST_MODULE = "aiter.ops.triton.utils.fast_launch"
TARGETS = {
    "atom.model_ops.attention_gdn": [
        ("_fused_gdn_gating", "fused_gdn_gating_kernel"),
    ],
    "atom.model_ops.fla_ops.l2norm": [
        ("_l2norm_fwd2", "l2norm_fwd_kernel2"),
    ],
    "atom.model_ops.layernorm": [
        ("_fused_qk_norm_single", "_fused_qk_norm_single_kernel"),
    ],
    "atom.model_ops.mamba_ops.causal_conv1d": [
        ("_causal_conv1d_metadata", "_causal_conv1d_metadata_kernel"),
        ("_causal_conv1d_fwd", "_causal_conv1d_fwd_kernel"),
    ],
    "atom.model_ops.qwen4_exp.ops.gated": [
        ("_gated_pointwise", "_gated_pointwise_kernel"),
        ("_sigmoid_rmsnorm_quant", "_sigmoid_rmsnorm_quant_kernel"),
        ("_sigmoid_mul_quant", "_sigmoid_mul_quant_kernel"),
    ],
    "atom.model_ops.qwen4_exp.ops.hc_fused": [
        ("_hc_gated_mean_tiled", "_hc_gated_mean_tiled_kernel"),
        ("_hc_gated_mean_quant", "_hc_gated_mean_quant_kernel"),
        ("_hc_combine_norm", "_hc_combine_norm_kernel"),
        ("_hc_combine_norm_rows", "_hc_combine_norm_rows_kernel"),
    ],
    "atom.model_ops.qwen4_exp.ops.qsa": [
        ("_qsa_compressed_slots", "_qsa_compressed_slots_kernel"),
        ("_qsa_mrope", "_qsa_mrope_kernel"),
        ("_qsa_store_rows", "_qsa_store_rows_kernel"),
        ("_qsa_compress_groups", "_qsa_compress_groups_kernel"),
        ("_expand_selected", "_expand_selected_groups"),
        ("_scorer_mfma", "_qsa_paged_mqa_logits_mfma_kernel"),
        ("_scorer_stacked", "_qsa_paged_mqa_logits_stacked_kernel"),
        ("_sparse_paged_gqa", "_qsa_sparse_paged_gqa_kernel"),
    ],
}
MODES = (
    "available",
    "missing_module",
    "missing_symbol",
    "import_error",
    "import_runtime_error",
    "factory_import_error",
)


class _FailingImport(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, error):
        self.error = error

    def find_spec(self, fullname, path, target=None):
        if fullname == FAST_MODULE:
            return importlib.util.spec_from_loader(fullname, self)
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        raise self.error("fast-launch module initialization failed")


class _RecordedLaunch:
    def __init__(self, kernel, options):
        self.kernel = kernel
        self.options = options

    def __getitem__(self, grid):
        return self.kernel[grid]


class _ProbeKernel:
    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            return grid, args, kwargs

        return launch


def _check_mode(mode):
    from aiter_stub import atom_under_stubs

    def supplied_fast_launch(kernel, **options):
        assert options == {"by_specialization": True}
        if mode == "factory_import_error":
            raise ImportError("fast-launch factory failed")
        return _RecordedLaunch(kernel, options)

    bound = 0
    import_failures = 0
    finder = None
    with atom_under_stubs() as load:
        # Exercise native Python import failures, not a MagicMock that invents
        # fast_launch when the old AITER module does not export that symbol.
        if mode == "missing_module":
            sys.modules[FAST_MODULE] = None
        elif mode in ("import_error", "import_runtime_error"):
            error = ImportError if mode == "import_error" else RuntimeError
            finder = _FailingImport(error)
            sys.meta_path.insert(0, finder)
        else:
            supplied = ModuleType(FAST_MODULE)
            if mode != "missing_symbol":
                supplied.fast_launch = supplied_fast_launch
            sys.modules[FAST_MODULE] = supplied
        try:
            for name, bindings in TARGETS.items():
                if mode in ("import_runtime_error", "factory_import_error"):
                    error = (
                        RuntimeError if mode == "import_runtime_error" else ImportError
                    )
                    message = (
                        "fast-launch module initialization failed"
                        if mode == "import_runtime_error"
                        else "fast-launch factory failed"
                    )
                    with pytest.raises(error, match=message):
                        load(name)
                    import_failures += 1
                    continue
                module = load(name)
                assert (
                    Path(module.__file__)
                    .resolve()
                    .is_relative_to(Path(__file__).resolve().parents[2])
                )
                for launcher_name, kernel_name in bindings:
                    launcher = getattr(module, launcher_name)
                    kernel = getattr(module, kernel_name)
                    if mode == "available":
                        assert module.fast_launch is supplied_fast_launch
                        assert launcher.kernel is kernel
                        assert launcher.options == {"by_specialization": True}
                    else:
                        assert launcher is kernel
                    bound += 1
                probe, token, value = _ProbeKernel(), object(), object()
                launcher = module.fast_launch(probe, by_specialization=True)
                if mode != "available":
                    assert launcher is probe
                grid, positional, keywords = launcher[(3,)](token, option=value)
                assert grid == (3,) and positional == (token,)
                assert keywords == {"option": value}
        finally:
            if finder is not None:
                sys.meta_path.remove(finder)
    expected_error = mode in ("import_runtime_error", "factory_import_error")
    assert bound == (0 if expected_error else 20)
    assert import_failures == (7 if expected_error else 0)
    print(
        json.dumps(
            {"mode": mode, "bindings": bound, "propagated_errors": import_failures}
        )
    )


@pytest.mark.parametrize("mode", MODES)
def test_fast_launch_import_compatibility(mode):
    # A fresh interpreter makes every consumer execute its module-level
    # imports; another test cannot satisfy this from a cached model module.
    repo = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        (str(repo), str(repo / "tests"), env.get("PYTHONPATH", ""))
    )
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), mode],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout.splitlines()[-1])["mode"] == mode


if __name__ == "__main__":
    _check_mode(sys.argv[1])
