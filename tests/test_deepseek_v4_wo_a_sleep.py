# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The mxscale BMM's view of wo_a across a level-2 sleep.

Sleep discards every parameter and wake reallocates it, so a view taken of the
old weight would read the old bytes -- and a graph recaptured from it before
the next sync would keep reading them after the sync wrote the new ones.
"""

import pytest

# DeepseekV4Attention's import chain pulls AITER (GPU-only), as in
# test_deepseek_v4_wo_a_dequant.py.
pytest.importorskip("aiter", reason="needs the AITER GPU kernel library")

import torch
from torch import nn

from atom.rollout.memory_manager import MemoryManagerMixin

_G, _N, _K = 2, 128, 128


def _attention():
    from atom.models import deepseek_v4

    v4 = deepseek_v4.DeepseekV4Attention

    class WoA(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(
                torch.full((_G * _N, _K), 2.0).to(torch.float8_e4m3fn),
                requires_grad=False,
            )
            self.weight_scale = nn.Parameter(
                torch.ones(_G * _N // 128, _K // 128), requires_grad=False
            )

    class Attention(nn.Module):
        _wo_a_weight_view = v4._wo_a_weight_view
        release_weight_memory = v4.release_weight_memory
        resume_weight_memory = v4.resume_weight_memory
        finish_weight_sync = v4.finish_weight_sync

        def __init__(self):
            super().__init__()
            self.wo_a = WoA()
            self.layer_id = 0
            self.n_local_groups = _G
            self.o_lora_rank = _N
            # What process_weights_after_loading leaves on the mxscale path.
            self._wo_a_mxscale = True
            self._wo_a_w_fp8 = self._wo_a_weight_view()
            self._wo_a_w_scale = deepseek_v4._wo_a_block_scale_to_e8m0(
                self.wo_a.weight_scale.data, _G
            )

    return Attention(), deepseek_v4._wo_a_block_scale_to_e8m0


class _Runner(MemoryManagerMixin):
    def __init__(self, model):
        self.model = model
        self.device = torch.device("cpu")
        self.enforce_eager = True
        self.label = "test"


@pytest.fixture(autouse=True)
def _no_device_sync(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)


def _sync(attention, value, scale):
    attention.wo_a.weight.data.copy_(
        torch.full((_G * _N, _K), value).to(torch.float8_e4m3fn)
    )
    attention.wo_a.weight_scale.data.fill_(scale)
    attention.finish_weight_sync()


def test_sleep_lets_the_discarded_weight_go():
    attention, _ = _attention()
    _Runner(attention)._release_weights()

    assert attention._wo_a_w_fp8 is None


def test_a_graph_recaptured_before_the_sync_reads_the_synced_weight():
    attention, to_e8m0 = _attention()
    runner = _Runner(attention)
    runner._release_weights()
    runner._resume_weights()
    # Waking the KV pool with the weights recaptures here, before the sync.
    recaptured = attention._wo_a_w_fp8

    _sync(attention, 4.0, 2.0)

    expected = torch.full((_G, _N, _K), 4.0).to(torch.float8_e4m3fn)
    assert torch.equal(recaptured.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(
        attention._wo_a_w_scale,
        to_e8m0(torch.full((_G * _N // 128, _K // 128), 2.0), _G),
    )


def test_a_sync_into_a_weight_the_bmm_does_not_read_is_refused():
    attention, _ = _attention()
    attention.wo_a.weight.data = torch.empty_like(attention.wo_a.weight.data)

    with pytest.raises(RuntimeError, match="resume_weight_memory"):
        _sync(attention, 4.0, 2.0)
