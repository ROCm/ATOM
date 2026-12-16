# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Run the Lumen MoE entry tests on CPU with the CI Megatron Core wheel.

The wheel excludes the training CLI. Keep the real Core routing and context
parallel helpers, but isolate import-time GPU kernels in this process.
"""

import sys
from pathlib import Path
from types import ModuleType

import pytest


def _unused(*args, **kwargs):
    raise AssertionError("unexpected training or GPU operation in CPU test")


def _stub(name, **attrs):
    module = ModuleType(name)
    vars(module).update(attrs)
    sys.modules[name] = module
    return module


def main():
    from atomrl.lumen.models import megatron_patches
    from megatron.core import utils as core_utils

    megatron_patches.install_all = lambda: None
    utils = _stub(
        "megatron.training.utils",
        get_ltor_masks_and_position_ids=_unused,
        is_first_or_last_pipeline_stage=_unused,
    )
    legacy_cp = sys.argv[1:] == ["--legacy-cp"]
    if legacy_cp:
        # Exercise the training-only layout even on the current CI wheel.
        vars(core_utils).pop("get_batch_on_this_cp_rank", None)
    has_core_cp = hasattr(core_utils, "get_batch_on_this_cp_rank")
    if not has_core_cp:
        # On older releases the training stub must also expose this symbol
        # when collecting model tests outside the dedicated legacy case.
        utils.get_batch_on_this_cp_rank = _unused
    _stub(
        "megatron.training",
        get_args=_unused,
        get_timers=_unused,
        get_tokenizer=_unused,
        print_rank_0=print,
        utils=utils,
    )
    _stub("megatron.training.arguments", core_transformer_config_from_args=_unused)
    _stub(
        "atomrl.lumen.ops.quantize",
        convert_from_mxfp8=_unused,
        convert_to_mxfp8=_unused,
        dequant_fp8_tensorwise_impl=_unused,
        quant_fp8_blockwise_impl=_unused,
        quant_fp8_blockwise_segment_m_impl=_unused,
        quant_fp8_tensorwise_impl=_unused,
    )
    _stub("atomrl.lumen.modules.attention_megatron", LumenDotProductAttention=_unused)
    _stub("atomrl.lumen.modules.attention_mla", LumenDotProductAttentionMLA=_unused)
    _stub("atomrl.lumen.models.dsv4.megatron.spec", get_dsv4_spec=_unused)
    _stub("atomrl.lumen.modules.cross_entropy", lumen_parallel_cross_entropy=_unused)
    root = Path(__file__).parent
    entries = "models/test_megatron.py::test_sft_and_qwen_moe_entries"
    cases = [
        "patches/test_moe_training.py",
        "patches/test_megatron_import_patches.py",
        "models/test_expert_balance.py",
        "models/test_megatron.py::TestPatchCrossEntropy::test_patches_idempotently",
        "models/test_megatron.py::test_dsv4_moe_patch_runs_after_model_construction",
        "models/test_megatron.py::test_provider_applies_moe_options_to_final_experts",
    ]
    if legacy_cp:
        cases = [entries]
    elif has_core_cp:
        cases.append(entries)
    return pytest.main(
        ["-q", "-p", "no:cacheprovider", *(str(root / case) for case in cases)]
    )


if __name__ == "__main__":
    raise SystemExit(main())
