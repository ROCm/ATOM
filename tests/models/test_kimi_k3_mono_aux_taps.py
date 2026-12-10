# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K3 mono owes the DSpark drafter its aux hidden states.

The drafter taps target layers with forward hooks on ``layers[lid]``. A mono
step calls that module on NEITHER path -- the kernels replace it, and the
fallback calls forward directly -- so no hook fires and the
drafter would draft from whatever the last production step left behind. K3 mono
requires DSpark, so that is every armed deployment.
"""

from types import SimpleNamespace

import pytest
import torch
from conftest import require_gpu_stack

from atom.mono.runtime.aux_taps import AuxTaps

require_gpu_stack("flydsl", reason="importing the K3 mono runner needs FlyDSL")
# the runner imports `aiter.dist.parallel_state` at module scope, so FlyDSL
# alone is not enough to collect this file -- the same guard
# `test_minimax_m3_mono_dispatch.py` puts before its own runner import.
require_gpu_stack("aiter", reason="the K3 mono runner imports aiter.dist")

from atom.models.kimi_k3.mono.runner import K3MonoDecodeRunner
from atom.spec_decode.dspark_proposer import DSparkProposer

HIDDEN, ROWS = 8, 4


class _Layer:
    """Only what the tap needs: K3's own reconstruction of the post-layer
    hidden state, which is `KimiDecoderLayer.aux_hidden_state` verbatim."""

    @staticmethod
    def aux_hidden_state(output):
        prefix_sum, *pendings, _block_residual = output
        if prefix_sum is None:
            return None
        for pending in pendings:
            if pending is not None:
                prefix_sum = prefix_sum + pending
        return prefix_sum


def _runner(tapped, *, mono):
    """A runner stubbed down to `_layer` and the tap it owes, bound with the
    K3 drafter's extract."""
    runner = object.__new__(K3MonoDecodeRunner)
    runner.aux = AuxTaps(
        tuple(tapped),
        tuple(torch.zeros(ROWS, HIDDEN) for _ in tapped),
        DSparkProposer._extract_layer_hidden,
    )
    runner.inner = SimpleNamespace(layers={i: _Layer() for i in range(4)})
    out = (torch.full((ROWS, HIDDEN), 2.0), torch.full((ROWS, HIDDEN), 3.0), None)
    if mono:
        runner._k1 = lambda *a, **k: None
        runner._k2 = lambda launchers, step, plan, core, prefix, blocks, post: out[1]
    else:
        runner._fallback = lambda *a, **k: out
    return runner, out


def _drive(runner, *, layer_id, mono, prefix):
    plan = SimpleNamespace(mono=mono, ffn_only=False, layer_id=layer_id)
    return runner._layer(None, (ROWS, 1), plan, None, prefix, None, None, None, None)


@pytest.mark.parametrize("mono", [True, False])
def test_a_tapped_layer_records_its_settled_hidden_state(mono):
    """`prefix + add`, the same tensor the drafter's hook would have recorded."""
    runner, out = _runner([1], mono=mono)
    _drive(runner, layer_id=1, mono=mono, prefix=out[0])
    assert torch.equal(runner.aux.buffers[0], torch.full((ROWS, HIDDEN), 5.0))


@pytest.mark.parametrize("mono", [True, False])
def test_an_untapped_layer_leaves_every_buffer_alone(mono):
    runner, out = _runner([1], mono=mono)
    _drive(runner, layer_id=2, mono=mono, prefix=out[0])
    assert torch.equal(runner.aux.buffers[0], torch.zeros(ROWS, HIDDEN))


def test_the_right_buffer_is_written():
    """Buffers are positional: tap order, not layer id."""
    runner, out = _runner([0, 3], mono=True)
    _drive(runner, layer_id=3, mono=True, prefix=out[0])
    assert torch.equal(runner.aux.buffers[0], torch.zeros(ROWS, HIDDEN))
    assert torch.equal(runner.aux.buffers[1], torch.full((ROWS, HIDDEN), 5.0))


def test_a_block_write_layer_records_nothing():
    """The drafter's hook treats a None reconstruction as nothing to
    record, so mono must leave the buffer as it was rather than write zeros."""
    runner, _ = _runner([1], mono=False)
    runner.aux.buffers[0].fill_(7.0)
    runner._fallback = lambda *a, **k: (None, torch.ones(ROWS, HIDDEN), None)
    _drive(runner, layer_id=1, mono=False, prefix=torch.zeros(ROWS, HIDDEN))
    assert torch.equal(runner.aux.buffers[0], torch.full((ROWS, HIDDEN), 7.0))


@pytest.mark.parametrize("mono", [True, False])
def test_the_drafters_extract_gets_the_layer_return_and_the_block_bank(mono):
    """The tap is the drafter's own extract, the function its hook runs, on
    ``(prefix, add, add2, blocks)`` -- the layer's return layout, with mono's
    slot stack as the bank."""
    runner, out = _runner([1], mono=mono)
    blocks = torch.full((ROWS, 3, HIDDEN), 4.0)
    seen = []

    def extract(output, layer):
        seen.append((output, layer))
        return output[0] + output[-1][:, 0]

    runner.aux = AuxTaps(runner.aux.layer_ids, runner.aux.buffers, extract)
    plan = SimpleNamespace(mono=mono, ffn_only=False, layer_id=1)
    runner._layer(None, (ROWS, 1), plan, None, out[0], blocks, None, None, None)
    ((output, layer),) = seen
    assert len(output) == 4 and output[1] is out[1] and output[3] is blocks
    assert layer is runner.inner.layers[1]
    assert torch.equal(runner.aux.buffers[0], torch.full((ROWS, HIDDEN), 6.0))


def test_the_drafters_extract_is_not_called_for_an_untapped_layer():
    runner, out = _runner([1], mono=True)
    called = []
    runner.aux = AuxTaps(
        runner.aux.layer_ids, runner.aux.buffers, lambda o, l: called.append(o)
    )
    _drive(runner, layer_id=2, mono=True, prefix=out[0])
    assert not called
