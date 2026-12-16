# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""PAGE midstep checkpoints: the runner's attention builder (which imports
aiter) stages the coordinator's copy budget. The coordinator's side is
tests/test_gdn_midstep_checkpoints.py.

`backends` is imported inside the test: aiter probes the GPU arch at import,
so a module-level import would fail collection on a host without a visible
GPU."""

from types import SimpleNamespace


class TestPagedMidstep:
    def test_the_runner_stages_the_same_budget(self, monkeypatch):
        from atom.model_ops.attentions import backends

        sized = []
        monkeypatch.setattr(
            backends, "DescriptorStaging", lambda n, device: sized.append(n)
        )
        monkeypatch.setattr(backends, "checkpoint_copy_ops_per_batch", lambda n: 7 * n)
        builder = SimpleNamespace(
            _checkpoint_copy_plan=lambda: SimpleNamespace(num_spans=2),
            _checkpoint_descriptor_device=lambda: "cpu",
            model_runner=SimpleNamespace(config=SimpleNamespace(max_num_seqs=3)),
        )
        backends.AttentionMetadataBuilder._checkpoint_staging(builder)
        assert sized == [7 * 3 * 2]  # budget x spans per copy
