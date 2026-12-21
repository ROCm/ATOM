# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from types import SimpleNamespace

from atomrl.engine.inference.atom_fp8_moe_sync import _patch_reload_policy


def test_reload_patch_forwards_draft_parameter_filter():
    seen = []

    class Policy:
        def _unreloadable_params(self, allowed_param_ids=None):
            seen.append(allowed_param_ids)
            return []

        def _sync_target_model(self):
            return SimpleNamespace(named_modules=lambda: [])

    _patch_reload_policy(SimpleNamespace(ReloadPolicyMixin=Policy))
    allowed = {1, 2}

    assert Policy()._unreloadable_params(allowed) == []
    assert seen == [allowed]
