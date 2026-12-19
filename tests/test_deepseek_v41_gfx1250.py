# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The gfx1250 DeepSeek-V4.1 single-launch decode step on the CPU (no GPU):
- which deployments and which steps it takes;
- its kernel's per-step arithmetic (kernels/index_plan.py, moe_plan.py) and counter / LDS layout (layout.py), run on
  Python ints through a plain-integer stand-in for FlyDSL's traced Int32 (no FlyDSL, no aiter needed).
The gfx950 mono dispatch routing to it (needs aiter) and its step kernel traced through FlyDSL are checked in
tests/gpu/test_deepseek_v41_gfx1250.py; the served deployment (`atom_config`) and the gate stand-down both modules'
`cpu` fixtures apply are in tests/deepseek_v41_gfx1250_deployment.py.
"""

import sys
import types
from types import SimpleNamespace as NS
from unittest import mock

import pytest
import torch
from deepseek_v41_gfx1250_deployment import atom_config, stand_down_device_gate
from torch import nn

from atom.models.deepseek_v41.mono import gfx1250
from atom.models.deepseek_v41.mono.gfx1250 import config, dispatch
from atom.models.deepseek_v41.mono.gfx1250 import device_query as gate_query
from atom.models.deepseek_v41.mono.kernels.dims import Dims

# the device gate, before the fixture `cpu` stands it down for the deployment tests (they must not depend on the GPU they run on)
real_device_refusal = config.device_refusal


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    stand_down_device_gate(monkeypatch)


def test_the_supported_deployment_is_not_refused():
    assert config.config_refusal(atom_config(), Dims) is None


@pytest.mark.parametrize(
    "change",
    [
        {"kv_cache_dtype": "fp4"},
        {
            "kv_cache_dtype": "fp4",
            "index_cache_dtype": "fp4",
            "index_cache_layout": "natural",
        },
        {"index_cache_dtype": "fp4", "index_cache_layout": "natural"},
    ],
)
def test_the_fp4_caches_are_served(change):
    # FP4 KV: E2M1 main rows, MXFP8 window rings (planar sources); FP4 index: the natural layout
    assert config.config_refusal(atom_config(**change), Dims) is None


@pytest.mark.parametrize(
    "change, why",
    [
        ({"tensor_parallel_size": 8}, "TP 8"),
        ({"kv_cache_dtype": "fp8"}, "kv cache fp8"),
        ({"index_cache_dtype": "fp4"}, "index cache fp4"),
        (
            {"speculative_config": NS(method="mtp", num_speculative_tokens=5)},
            "speculative method mtp",
        ),
        (
            {"speculative_config": NS(method="dspark", num_speculative_tokens=3)},
            "DSpark block size",
        ),
        ({"speculative_config": None}, "speculative method None"),
        ({"enable_expert_parallel": True}, "expert parallel"),
        ({"pipeline_parallel_size": 2}, "PP > 1"),
        (
            {"dspark": NS(confidence_schedule=True, ragged=True)},
            "DSpark confidence schedule",
        ),
        (
            {"dspark": NS(confidence_schedule=False, ragged=True)},
            "DSpark ragged verify",
        ),
    ],
)
def test_other_deployments_are_refused(change, why):
    assert why in config.config_refusal(atom_config(**change), Dims)


def test_the_arch_refusal_of_the_gfx950_kernels_does_not_apply():
    # the shared refusals reject every arch but gfx950; the single launch is gfx1250 code
    assert config.config_refusal(atom_config(), Dims) is None


# --- the device gate: what the device and the built code objects say, not constants -------------------------------------


def gate_props(cus=256, arch="gfx1250:sramecc+:xnack-", warp=32):
    return NS(
        gcnArchName=arch,
        multi_processor_count=cus,
        warp_size=warp,
        pci_domain_id=4,
        pci_bus_id=1,
        pci_device_id=0,
    )


def fake_elf(isa="gfx1250", wave=32, symbol="step_kernel"):
    """The metadata bytes a code object carries that the gate reads (msgpack str / fixint values after their keys)."""
    target = f"amdgcn-amd-amdhsa--{isa}:sramecc+:xnack-".encode()
    sym = f"{symbol}.kd".encode()
    return (
        b"\x7fELF"
        + b"amdhsa.target"
        + bytes([0xD9, len(target)])
        + target
        + b".wavefront_size"
        + bytes([wave])
        + b".symbol"
        + bytes([0xD9, len(sym)])
        + sym
    )


def resident(per_cu):
    return lambda elf, symbol, threads, dyn_smem: per_cu


def one(elf=None, grid=256, cluster=16):
    return [(elf or fake_elf(), "step_kernel", grid, 256, 315920, cluster)]


def test_a_code_object_names_its_isa_and_wave():
    assert gate_query.code_object_target(fake_elf()) == ("gfx1250", 32)
    assert gate_query.code_object_target(fake_elf("gfx1250-strict", 64)) == (
        "gfx1250-strict",
        64,
    )
    assert gate_query.code_object_target(b"\x7fELF") == (None, None)
    assert gate_query.entry_symbol(fake_elf(symbol="k")) == "k"


UNSAID = b"\x7fELF.symbol\xa1k"  # a code object whose metadata names no ISA / wave: judged by occupancy alone


@pytest.mark.parametrize(
    "props, elf, per_cu, why",
    [
        (gate_props(), None, 1, None),  # a whole GPU
        (gate_props(cus=192), None, 1, ("192 of the step's 256 CTAs", "handoff")),
        (
            gate_props(cus=255),
            None,
            1,
            ("240 of the step's 256",),
        ),  # 15 whole clusters of 16
        (gate_props(cus=128), None, 2, None),  # more CTAs a CU make up for fewer CUs
        (gate_props(cus=128), None, 1, ()),
        (gate_props(), None, 0, ("0 of the step's 256",)),
        (
            gate_props(arch="gfx1250-strict"),
            None,
            1,
            ("built for gfx1250", "gfx1250-strict"),
        ),  # an A0
        (gate_props(cus=192, arch="gfx1250-strict"), None, 1, ("gfx1250-strict",)),
        (
            gate_props(arch="gfx950:sramecc+:xnack-"),
            None,
            1,
            ("built for gfx1250", "gfx950"),
        ),
        (
            gate_props(arch="gfx1250:sramecc-:xnack+"),
            None,
            1,
            None,
        ),  # a features suffix is not another ISA
        (gate_props(warp=64), None, 1, ()),
        (gate_props(), fake_elf(wave=64), 1, ()),
        (gate_props(), UNSAID, 1, None),
        (gate_props(cus=192), UNSAID, 1, ()),
    ],
)
def test_admission(props, elf, per_cu, why):
    got = config.admission_refusal(one(elf), props, resident(per_cu))
    if why is None:
        assert got is None
    else:
        assert got is not None and all(w in got for w in why)


def test_every_kernel_is_asked_and_a_load_failure_refuses():
    seen = []

    def per_cu(elf, symbol, threads, dyn_smem):
        seen.append((symbol, threads, dyn_smem))
        return 1

    both = one() + [(fake_elf(), "draft_kernel", 256, 256, 1000, 16)]
    assert config.admission_refusal(both, gate_props(), per_cu) is None
    assert seen == [("step_kernel", 256, 315920), ("draft_kernel", 256, 1000)]

    def fail(*args):
        raise RuntimeError("hipModuleLoadData: error 209")

    why = config.admission_refusal(one(), gate_props(), fail)
    assert why is not None and "cannot load step_kernel" in why and "209" in why


@pytest.mark.parametrize(
    "gpu, mask, refused",
    [(True, "0:0-191", True), (True, "  ", False), (False, "0:0-191", False)],
)
def test_a_cu_mask_in_the_environment_refuses(monkeypatch, gpu, mask, refused):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: gpu)
    monkeypatch.setenv("HSA_CU_MASK", mask)
    why = real_device_refusal()
    assert (
        (why is not None and f"HSA_CU_MASK={mask}" in why) if refused else why is None
    )


def test_config_refusal_ends_with_the_device(monkeypatch):
    why = "device holds 192 of the step's 256 CTAs"
    monkeypatch.setattr(config, "device_refusal", lambda: why)
    assert config.config_refusal(atom_config(), Dims) == why
    # the deployment's own refusals come first
    assert "TP 8" in config.config_refusal(atom_config(tensor_parallel_size=8), Dims)


class _Lazy:
    """LazyRunner stand-in: records the widths it was asked to make ready."""

    def __init__(self, create, name):
        self.asked = []
        self.runner = object()

    def ready(self, rows):
        self.asked.append(rows)
        return True


class _Inner(nn.Module):
    def forward(self, input_ids, positions, inputs_embeds=None):
        return ("inner", input_ids, inputs_embeds)

    def compute_logits(self, hidden_states):
        return hidden_states


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setattr(dispatch, "LazyRunner", _Lazy)

    return dispatch.SingleStepModel(_Inner(), drafter=None, atom_config=atom_config())


@pytest.mark.parametrize(
    "rows",
    range(config.ROWS_PER_REQ, config.MAX_ROWS + 1, config.ROWS_PER_REQ),
)
def test_every_whole_request_width_up_to_eight_requests_is_served(model, rows):
    assert model.step_ready(rows)
    assert model._single.asked == [rows]


@pytest.mark.parametrize("rows", [0, 1, 5, 7, 13, 47, 54, 96])
def test_other_widths_take_the_production_path(model, rows):
    assert not model.step_ready(rows)
    assert model._single.asked == []


def test_the_forward_is_the_production_one(model):
    ids = torch.arange(6)
    assert model(ids, ids)[0] == "inner"
    assert model.compute_logits(3) == 3


def test_the_wrapper_forwards_the_model_attributes(model):
    model.model.extra = 7
    assert model.extra == 7


def test_off_when_mono_is_switched_off(monkeypatch):
    monkeypatch.setenv("ATOM_MONO_ENABLE", "0")
    assert not gfx1250.enabled()


def test_a_refused_deployment_keeps_the_model(monkeypatch):
    inner = nn.Linear(1, 1)
    out = dispatch.install_single_step(
        inner, atom_config(kv_cache_dtype="fp8"), drafter=None
    )
    assert out is inner


def test_lossless_sampling_keeps_the_model(monkeypatch):
    """The single launch drafts and verifies inside the kernel and publishes
    no q, so an armed lossless drafter keeps the production model."""
    monkeypatch.setattr(dispatch, "refusal", lambda cfg: None)
    inner = nn.Linear(1, 1)
    drafter = NS(lossless=object())
    assert dispatch.install_single_step(inner, atom_config(), drafter) is inner


class _Runner:
    def __init__(self, ok=True):
        self.ok = ok

    def precheck(self, batch, forward_context):
        return self.ok


def _batch(**kw):
    return NS(
        **{
            "structured_requests": None,
            "any_logprobs": False,
            "required_channel": None,
            "total_seqs_num": 8,
            "req_ids": [f"r{i}" for i in range(8)],
            **kw,
        }
    )


@pytest.fixture
def verify_step(monkeypatch):
    fc = NS(spec_decode_metadata=object())
    monkeypatch.setattr(dispatch, "get_forward_context", lambda: fc)
    return fc


def test_a_decode_verify_step_is_served(model, verify_step):
    model._single.runner = _Runner()
    assert model.single_step_runner(_batch(), 48) is model._single.runner


@pytest.mark.parametrize(
    "batch",
    [
        _batch(structured_requests=[1]),
        _batch(any_logprobs=True),
        _batch(required_channel=0),
    ],
)
def test_steps_needing_logits_take_the_production_path(model, verify_step, batch):
    model._single.runner = _Runner()
    assert model.single_step_runner(batch, 48) is None


def test_a_step_without_drafts_takes_the_production_path(model, verify_step):
    verify_step.spec_decode_metadata = None
    model._single.runner = _Runner()
    assert model.single_step_runner(_batch(), 48) is None


def test_a_request_shape_the_kernel_refuses_takes_the_production_path(
    model, verify_step
):
    model._single.runner = _Runner(ok=False)
    assert model.single_step_runner(_batch(), 48) is None


class _ServingRunner(_Runner):
    def __init__(self):
        super().__init__()
        self.steps, self.forgot = 0, []

    def run_step(self, input_ids, running_bs, forward_context, batch):
        self.steps += 1

    def draft_ids(self, bs):
        return ("kernel", bs)

    def forget_drafts(self, req_ids):
        self.forgot += list(req_ids)


class _Drafter:
    def __init__(self):
        self.kv = 0

    def compute_draft_kv(self, *args, **kwargs):
        self.kv += 1

    def propose(self, *args, next_token_ids, **kwargs):
        return "production"


@pytest.fixture
def served(verify_step, monkeypatch):
    monkeypatch.setattr(dispatch, "LazyRunner", _Lazy)
    drafter = _Drafter()
    m = dispatch.SingleStepModel(_Inner(), drafter, atom_config())
    m._single.runner = _ServingRunner()
    return m, drafter


def test_a_served_step_drafts_from_the_kernel(served):
    m, drafter = served
    runner = m._single.runner
    assert m.step_override(torch.zeros(48), 8, _batch()) is runner
    assert runner.steps == 1
    drafter.compute_draft_kv()
    assert drafter.kv == 0
    assert drafter.propose(next_token_ids=torch.zeros(8)) == ("kernel", 8)
    assert runner.forgot == []


def test_a_step_with_fewer_rows_than_6_a_request_is_not_served(served):
    m, _ = served
    # 8 requests in 42 rows (a ragged or confidence-scheduled verify): the launch reads 6 rows a request
    assert m.step_override(torch.zeros(42), 8, _batch()) is None
    assert m._single.runner.steps == 0


def test_a_padded_step_is_not_served(served):
    m, _ = served
    # input_ids not 6 rows a request (a padded or ragged step): the launch would misread them
    assert m.step_override(torch.zeros(48), 7, _batch(total_seqs_num=7)) is None
    assert m.step_override(torch.zeros(42), 8, _batch()) is None
    assert m._single.runner.steps == 0


def test_a_production_step_drafts_from_the_drafter(served):
    m, drafter = served
    runner = m._single.runner
    batch = _batch(any_logprobs=True, total_seqs_num=1, req_ids=["a", "b"])
    assert m.step_override(torch.zeros(6), 1, batch) is None
    assert runner.steps == 0
    drafter.compute_draft_kv()
    assert drafter.kv == 1
    assert drafter.propose(next_token_ids=torch.zeros(1)) == "production"
    assert runner.forgot == [
        "a"
    ]  # this batch's requests: their kept q no longer match their drafts


def test_a_constrained_replay_declines_previous_served_drafts(served):
    m, drafter = served
    runner = m._single.runner
    assert m.step_override(torch.zeros(48), 8, _batch()) is runner
    batch = _batch(
        structured_requests=[1], total_seqs_num=1, req_ids=["current", "other"]
    )
    assert m.step_override(torch.zeros(48), 8, batch) is None
    drafter.compute_draft_kv()
    assert drafter.kv == 1
    assert drafter.propose(next_token_ids=torch.zeros(1)) == "production"
    assert runner.steps == 1
    assert runner.forgot == ["current"]


def test_a_prefill_keeps_the_running_requests_kernel_q(served):
    m, drafter = served
    runner = m._single.runner
    m.step_override(torch.zeros(48), 8, _batch())  # a served decode step
    m(
        torch.zeros(3, dtype=torch.long), torch.zeros(3, dtype=torch.long)
    )  # then a prefill (production forward)
    assert drafter.propose(next_token_ids=torch.zeros(1)) == "production"
    assert (
        runner.forgot == []
    )  # the new request has no kept q; the running ones keep theirs


def test_round_does_not_serve_a_cudagraph_padded_step():
    """c4 12-03: 3 requests under capture sizes [1, 2, 4] run as running_bs = 4 (running_tokens 24) while the step's input_ids hold
    the 3 requests' 18 rows; step_override then takes the production path, so the round must not have laid the step out for the
    launch alone (served_by_round -> "a step the decode round gave the launch was not served").
    """
    import numpy as np

    from atom.utils.forward_context import RoundService

    # round.py reads two table constants from tables.py, whose import chain needs the GPU build of the quantization kernels
    # (no GPU on the CPU test host): a stand-in module with the values the step's bounds use.
    stub = types.ModuleType("atom.models.deepseek_v41.mono.gfx1250.tables")
    stub.BCOLS, stub.ILW = 1 << 14, 1 << 20
    with mock.patch.dict(sys.modules, {stub.__name__: stub}):
        sys.modules.pop("atom.models.deepseek_v41.mono.gfx1250.round", None)
        from atom.models.deepseek_v41.mono.gfx1250.round import SingleStepRound
    sys.modules.pop("atom.models.deepseek_v41.mono.gfx1250.round", None)

    rnd = object.__new__(SingleStepRound)
    rnd.hook = NS(ready=lambda rows: 0 < rows <= 24)
    rnd.device = None
    rnd.builder = NS(cache=NS(geometry=NS(block_size=16)))
    batch = NS(
        any_logprobs=False,
        is_dummy_run=False,
        total_seqs_num=3,
        total_seqs_num_prefill=0,
        structured_requests=None,
        required_channel=None,
        multimodal_data=None,
        replaying=None,
        top_ks=np.full(8, -1),
    )
    spans = [NS(end=100)] * 3
    kw = {
        "max_q_len": 6,
        "decode": True,
        "tentative": True,
        "is_prefill": False,
        "resumes": None,
        "image_rows": False,
    }
    assert (
        rnd.service(batch, spans, 4, 24, **kw) is RoundService.NONE
    )  # padded: 18 launch rows, 24 running tokens
    assert (
        rnd.service(batch, spans, 3, 18, **kw) is RoundService.LEAN
    )  # unpadded (capture sizes cover 3): the launch serves it


def test_the_single_step_model_settles_through_its_runner():
    model = dispatch.SingleStepModel.__new__(dispatch.SingleStepModel)
    calls = []
    model._single = NS(runner=NS(settle_outputs=calls.append))
    model.settle_outputs(True)
    model._single = NS(runner=None)  # no runner yet: nothing to settle
    model.settle_outputs(False)
    assert calls == [True]
