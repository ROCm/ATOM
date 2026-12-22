# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The gfx1250 DeepSeek-V4.1 single-launch step's host side on the real aiter stack, without a GPU: the xnack-off
object choice, the TP the step follows, the deployment gate, device admission, dispatch and round.
"""

import importlib
import importlib.util
import sys
import types
from types import SimpleNamespace
from unittest import mock

import pytest

from atom.mono.runtime import prebuilt_co


def atom_config(**overrides):
    fields = {
        "tensor_parallel_size": 4,
        "enable_expert_parallel": False,
        "enable_dp_attention": False,
        "parallel_config": SimpleNamespace(data_parallel_size=1),
        "pipeline_parallel_size": 1,
        "decode_context_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "is_multinode_tp": False,
        "enable_tbo": False,
        "enable_tbo_decode": False,
        "compilation_config": SimpleNamespace(level=0),
        "kv_cache_dtype": "fp4",
        "index_cache_dtype": "fp4",
        "index_cache_layout": "natural",
        "speculative_config": SimpleNamespace(
            method="dspark", num_speculative_tokens=5
        ),
        "dspark": SimpleNamespace(confidence_schedule=False, ragged=False),
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def make_host(monkeypatch):
    """The gfx1250 host modules with the deployment probes pinned (the real aiter stack)."""
    import torch
    from torch import nn

    from atom.models.deepseek_v41.mono import gfx1250
    from atom.models.deepseek_v41.mono.gfx1250 import config, dispatch
    from atom.models.deepseek_v41.mono.gfx1250 import device_query as gate_query
    from atom.models.deepseek_v41.mono.kernels.dims import Dims
    from atom.mono.runtime import deployment, prebuilt_co

    # these tests read the shipped manifest's constants whatever FlyDSL the image carries: the loader's own
    # toolchain refusal is tested in tests/mono (a fake FlyDSL), not here
    monkeypatch.setattr(prebuilt_co, "_check_toolchain", lambda path, data: None)
    real_device_refusal = config.device_refusal
    # the deployment tests must not depend on the GPU they run on: the device gate stands down
    monkeypatch.setattr(deployment, "_gfx", lambda: "gfx1250")
    monkeypatch.setattr(deployment, "is_vllm", lambda: False)
    monkeypatch.setattr(deployment, "is_sglang", lambda: False)
    monkeypatch.setattr(deployment, "_takes_weight_updates", lambda c: False)
    monkeypatch.setattr(deployment, "_uses_tr_hybrid", lambda c: False)
    monkeypatch.setattr(deployment, "pcp_group_size_of", lambda c: 1)
    monkeypatch.delenv("HSA_CU_MASK", raising=False)
    monkeypatch.setattr(config, "device_refusal", lambda *args, **kwargs: None)
    return SimpleNamespace(
        torch=torch,
        nn=nn,
        gfx1250=gfx1250,
        config=config,
        dispatch=dispatch,
        gate_query=gate_query,
        Dims=Dims,
        real_device_refusal=real_device_refusal,
    )


@pytest.fixture
def host(monkeypatch):
    return make_host(monkeypatch)


@pytest.fixture(autouse=True)
def _fresh_loader_cache():
    prebuilt_co._CACHE.clear()


# ====================================================================================================
# xnack-off code generation
# ====================================================================================================


@pytest.fixture
def xnack():
    from atom.models.deepseek_v41.mono.gfx1250 import xnack

    return xnack


@pytest.fixture
def device(monkeypatch, xnack):
    import torch

    def set_arch(arch="gfx1250"):
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda i: SimpleNamespace(gcnArchName=arch),
        )

    set_arch()
    return set_arch


def _param(monkeypatch, tmp_path, text, xnack):
    p = tmp_path / (
        "noretry" if text is not None else "absent"
    )  # None: the file does not exist
    if text is not None:
        p.write_text(text)
    monkeypatch.setattr(xnack, "NORETRY_PARAM", str(p))


@pytest.mark.parametrize(
    "text, off",
    [
        ("-1\n", True),
        ("1\n", True),
        ("0\n", False),
        ("garbage\n", False),
        ("", False),
        (None, False),
    ],
)
def test_xnack_off_follows_the_noretry_parameter(
    monkeypatch, tmp_path, device, xnack, text, off
):
    _param(monkeypatch, tmp_path, text, xnack)
    assert xnack.xnack_off_codegen() is off


def test_an_xnack_plus_device_keeps_the_default_codegen(
    monkeypatch, tmp_path, device, xnack
):
    device("gfx1250:xnack+")
    _param(monkeypatch, tmp_path, "-1\n", xnack)
    assert xnack.xnack_off_codegen() is False


def test_a_stale_setting_is_cleared_where_the_driver_retries(
    monkeypatch, tmp_path, device, xnack
):
    _param(monkeypatch, tmp_path, "0\n", xnack)
    assert xnack.xnack_off_codegen() is False


def test_a_host_that_is_not_xnack_off_finds_no_object_and_says_why(xnack):
    from atom.mono.runtime.consensus import MonoUnsupported

    class Co:
        def find(self, **key):
            raise MonoUnsupported(f"0 entries for {key}")

    with pytest.raises(MonoUnsupported, match="need xnack-off code generation"):
        xnack.find_object(Co(), False, part="target")
    with pytest.raises(
        MonoUnsupported
    ) as ex:  # an xnack-off host's refusal is the loader's own
        xnack.find_object(Co(), True, part="target")
    assert "xnack-off code generation" not in str(ex.value)


def test_noretry_parameter_reader(monkeypatch, tmp_path, xnack):
    _param(monkeypatch, tmp_path, " -1 \n", xnack)
    assert xnack._amdgpu_noretry() == -1
    _param(monkeypatch, tmp_path, None, xnack)
    assert xnack._amdgpu_noretry() is None


def test_tp_follows_the_serving_config_set_in_atom():
    import atom.config as atom_config_mod

    abi_name = "atom.models.deepseek_v41.mono.gfx1250.abi"
    saved = atom_config_mod._current_atom_config
    try:
        for tp in (4, 8):
            atom_config_mod.set_current_atom_config(
                SimpleNamespace(tensor_parallel_size=tp)
            )
            assert importlib.reload(importlib.import_module(abi_name)).TP == tp
        atom_config_mod._current_atom_config = None
        assert importlib.reload(importlib.import_module(abi_name)).TP == 4
    finally:
        atom_config_mod._current_atom_config = saved
        importlib.reload(importlib.import_module(abi_name))


# ====================================================================================================
# host side of the single-launch step: deployment gate, device admission, dispatch routing, round
# ====================================================================================================


def test_the_supported_deployments_are_served_and_others_refused(host):
    config, Dims = host.config, host.Dims
    for change in (
        {},
        {"kv_cache_dtype": "bf16"},
        {"tensor_parallel_size": 8},
    ):
        assert config.config_refusal(atom_config(**change), Dims) is None
    spec = SimpleNamespace
    for change, why in (
        ({"kv_cache_dtype": "fp8"}, "kv cache fp8"),
        ({"index_cache_dtype": "fp8"}, "index cache fp8"),
        (
            {"speculative_config": spec(method="mtp", num_speculative_tokens=5)},
            "speculative method mtp",
        ),
        (
            {"speculative_config": spec(method="dspark", num_speculative_tokens=3)},
            "DSpark block size",
        ),
        ({"speculative_config": None}, "speculative method None"),
        ({"enable_expert_parallel": True}, "expert parallel"),
        ({"pipeline_parallel_size": 2}, "PP > 1"),
        (
            {"dspark": spec(confidence_schedule=True, ragged=True)},
            "DSpark confidence schedule",
        ),
        (
            {"dspark": spec(confidence_schedule=False, ragged=True)},
            "DSpark ragged verify",
        ),
    ):
        assert why in config.config_refusal(atom_config(**change), Dims)


def test_config_refusal_ends_with_the_device(host, monkeypatch):
    why = "device holds 192 of the step's 256 CTAs"
    monkeypatch.setattr(host.config, "device_refusal", lambda: why)
    assert host.config.config_refusal(atom_config(), host.Dims) == why
    # the deployment's own refusals come first
    assert "kv cache fp8" in host.config.config_refusal(
        atom_config(kv_cache_dtype="fp8"), host.Dims
    )


def gate_props(cus=256, arch="gfx1250:sramecc+:xnack-", warp=32):
    return SimpleNamespace(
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


def test_a_code_object_names_its_isa_and_wave(host):
    assert host.gate_query.code_object_target(fake_elf()) == ("gfx1250", 32)
    assert host.gate_query.code_object_target(fake_elf("gfx1250-strict", 64)) == (
        "gfx1250-strict",
        64,
    )
    assert host.gate_query.code_object_target(b"\x7fELF") == (None, None)
    assert host.gate_query.entry_symbol(fake_elf(symbol="k")) == "k"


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
def test_admission(host, props, elf, per_cu, why):
    got = host.config.admission_refusal(one(elf), props, resident(per_cu))
    if why is None:
        assert got is None
    else:
        assert got is not None and all(w in got for w in why)


def test_every_kernel_is_asked_and_a_load_failure_refuses(host):
    seen = []

    def per_cu(elf, symbol, threads, dyn_smem):
        seen.append((symbol, threads, dyn_smem))
        return 1

    both = one() + [(fake_elf(), "draft_kernel", 256, 256, 1000, 16)]
    assert host.config.admission_refusal(both, gate_props(), per_cu) is None
    assert seen == [("step_kernel", 256, 315920), ("draft_kernel", 256, 1000)]

    def fail(*args):
        raise RuntimeError("hipModuleLoadData: error 209")

    why = host.config.admission_refusal(one(), gate_props(), fail)
    assert why is not None and "cannot load step_kernel" in why and "209" in why


@pytest.mark.parametrize(
    "gpu, mask, refused",
    [(True, "0:0-191", True), (True, "  ", False), (False, "0:0-191", False)],
)
def test_a_cu_mask_in_the_environment_refuses(host, monkeypatch, gpu, mask, refused):
    monkeypatch.setattr(host.torch.cuda, "is_available", lambda: gpu)
    monkeypatch.setenv("HSA_CU_MASK", mask)
    why = host.real_device_refusal()
    assert (
        (why is not None and f"HSA_CU_MASK={mask}" in why) if refused else why is None
    )


class _Lazy:
    """LazyRunner stand-in: records the widths it was asked to make ready."""

    def __init__(self, create, name):
        self.asked = []
        self.runner = object()

    def ready(self, rows):
        self.asked.append(rows)
        return True


class _Runner:
    def __init__(self, ok=True):
        self.ok = ok
        self.steps, self.forgot = 0, []

    def precheck(self, batch, forward_context):
        return self.ok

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


def _batch(**kw):
    return SimpleNamespace(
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
def served(host, monkeypatch):
    """A SingleStepModel over a stand-in runner, with a drafter; a decode-verify forward context."""
    nn = host.nn

    class Inner(nn.Module):
        def forward(self, input_ids, positions, inputs_embeds=None):
            return ("inner", input_ids, inputs_embeds)

        def compute_logits(self, hidden_states):
            return hidden_states

    fc = SimpleNamespace(spec_decode_metadata=object())
    monkeypatch.setattr(host.dispatch, "get_forward_context", lambda: fc)
    monkeypatch.setattr(host.dispatch, "LazyRunner", _Lazy)
    drafter = _Drafter()
    model = host.dispatch.SingleStepModel(Inner(), drafter, atom_config())
    model._single.runner = _Runner()
    return SimpleNamespace(
        model=model, drafter=drafter, runner=model._single.runner, fc=fc
    )


def test_only_whole_request_widths_are_ready_and_the_forward_is_the_production_one(
    served, host
):
    config, model = host.config, served.model
    for rows in range(config.MAX_ROWS + 7):
        ok = model.step_ready(rows)
        assert ok == (
            0 < rows <= config.MAX_ROWS and rows % config.ROWS_PER_REQ == 0
        ), rows
    ids = host.torch.arange(6)
    assert model(ids, ids)[0] == "inner"
    assert model.compute_logits(3) == 3
    model.model.extra = 7
    assert model.extra == 7


def test_a_decode_verify_step_is_served_or_takes_the_production_path(served):
    m, fc = served.model, served.fc
    assert m.single_step_runner(_batch(), 48) is served.runner
    for batch in (
        _batch(structured_requests=[1]),
        _batch(any_logprobs=True),
        _batch(required_channel=0),
    ):
        assert m.single_step_runner(batch, 48) is None
    served.runner.ok = False  # a request shape the kernel refuses
    assert m.single_step_runner(_batch(), 48) is None
    served.runner.ok = True
    fc.spec_decode_metadata = None  # a step without drafts
    assert m.single_step_runner(_batch(), 48) is None


def test_a_served_step_drafts_from_the_kernel_and_a_production_step_from_the_drafter(
    served,
):
    import torch

    m, drafter, runner = served.model, served.drafter, served.runner
    assert m.step_override(torch.zeros(48), 8, _batch()) is runner
    assert runner.steps == 1
    drafter.compute_draft_kv()
    assert drafter.kv == 0
    assert drafter.propose(next_token_ids=torch.zeros(8)) == ("kernel", 8)
    assert runner.forgot == []
    # a step not 6 rows a request (ragged, or cudagraph padded) is not served
    assert m.step_override(torch.zeros(42), 8, _batch()) is None
    assert m.step_override(torch.zeros(48), 7, _batch(total_seqs_num=7)) is None
    assert runner.steps == 1
    # a prefill (production forward) keeps the running requests' kernel q
    m(torch.zeros(3, dtype=torch.long), torch.zeros(3, dtype=torch.long))
    assert drafter.propose(next_token_ids=torch.zeros(1)) == "production"
    assert runner.forgot == []
    # a production decode step (logprobs): its requests' kept q no longer match their drafts
    batch = _batch(any_logprobs=True, total_seqs_num=1, req_ids=["a", "b"])
    assert m.step_override(torch.zeros(6), 1, batch) is None
    drafter.compute_draft_kv()
    assert drafter.kv == 1
    assert drafter.propose(next_token_ids=torch.zeros(1)) == "production"
    assert runner.forgot == ["a"]
    # a constrained replay declines the drafts served before it
    batch = _batch(
        structured_requests=[1], total_seqs_num=1, req_ids=["current", "other"]
    )
    assert m.step_override(torch.zeros(48), 8, batch) is None
    assert drafter.propose(next_token_ids=torch.zeros(1)) == "production"
    assert runner.forgot == ["a", "current"]


def test_install_keeps_the_model_where_the_step_is_off_or_refused(host, monkeypatch):
    monkeypatch.setenv("ATOM_MONO_ENABLE", "0")
    assert not host.gfx1250.enabled()
    inner = host.nn.Linear(1, 1)
    out = host.dispatch.install_single_step(
        inner, atom_config(kv_cache_dtype="fp8"), drafter=None
    )
    assert out is inner
    # an armed lossless drafter: the launch drafts and verifies inside the kernel and publishes no q
    monkeypatch.setattr(host.gfx1250, "config_refusal", lambda cfg, dims: None)
    assert (
        host.dispatch.install_single_step(
            inner, atom_config(), SimpleNamespace(lossless=object())
        )
        is inner
    )


def test_the_single_step_model_settles_through_its_runner(host):
    model = host.dispatch.SingleStepModel.__new__(host.dispatch.SingleStepModel)
    calls = []
    model._single = SimpleNamespace(runner=SimpleNamespace(settle_outputs=calls.append))
    model.settle_outputs(True)
    model._single = SimpleNamespace(runner=None)  # no runner yet: nothing to settle
    model.settle_outputs(False)
    assert calls == [True]


def test_round_does_not_serve_a_cudagraph_padded_step(host):
    """3 requests under capture sizes [1, 2, 4] run as running_bs = 4 (running_tokens 24) while the step's input_ids hold the 3
    requests' 18 rows; step_override then takes the production path, so the round must not have laid the step out for the launch
    alone."""
    import numpy as np

    from atom.utils.forward_context import RoundService

    # round.py reads two table constants from tables.py, whose import chain needs the GPU build of the quantization kernels:
    # a stand-in module with the values the step's bounds use
    stub = types.ModuleType("atom.models.deepseek_v41.mono.gfx1250.tables")
    stub.BCOLS, stub.ILW = 1 << 14, 1 << 20
    with mock.patch.dict(sys.modules, {stub.__name__: stub}):
        sys.modules.pop("atom.models.deepseek_v41.mono.gfx1250.round", None)
        from atom.models.deepseek_v41.mono.gfx1250.round import SingleStepRound
    sys.modules.pop("atom.models.deepseek_v41.mono.gfx1250.round", None)

    rnd = object.__new__(SingleStepRound)
    rnd.hook = SimpleNamespace(ready=lambda rows: 0 < rows <= 24)
    rnd.device = None
    rnd.builder = SimpleNamespace(
        cache=SimpleNamespace(geometry=SimpleNamespace(block_size=16))
    )
    batch = SimpleNamespace(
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
    spans = [SimpleNamespace(end=100)] * 3
    kw = {
        "max_q_len": 6,
        "decode": True,
        "tentative": True,
        "is_prefill": False,
        "resumes": None,
        "image_rows": False,
    }
    assert rnd.service(batch, spans, 4, 24, **kw) is RoundService.NONE
    assert rnd.service(batch, spans, 3, 18, **kw) is RoundService.LEAN


def test_round_hands_an_unserved_device_round_step_to_the_production_path(host):
    """A device-round step past the index bound (TP4: ILW 524288; a 524207-token prompt's decode crosses it) is decided before
    the layout: the forward is no device-round step (the runner takes the previous verdict on the host), the round serves
    nothing, and ``service`` does not raise."""
    import numpy as np

    from atom.utils.forward_context import RoundService

    stub = types.ModuleType("atom.models.deepseek_v41.mono.gfx1250.tables")
    stub.BCOLS, stub.ILW = 524288 // 16, 524288
    with mock.patch.dict(sys.modules, {stub.__name__: stub}):
        sys.modules.pop("atom.models.deepseek_v41.mono.gfx1250.round", None)
        from atom.models.deepseek_v41.mono.gfx1250.round import SingleStepRound
    sys.modules.pop("atom.models.deepseek_v41.mono.gfx1250.round", None)

    state = SimpleNamespace(on=False, first=False, advance_from="anchors")

    def consumes(batch, max_q_len):
        state.on = True
        return True

    rnd = object.__new__(SingleStepRound)
    rnd.hook = SimpleNamespace(ready=lambda rows: True)
    rnd.model = SimpleNamespace(single_runner=object())
    rnd.device = SimpleNamespace(state=state, consumes=consumes)
    rnd.builder = SimpleNamespace(
        cache=SimpleNamespace(geometry=SimpleNamespace(block_size=16))
    )

    def batch(context):
        return SimpleNamespace(
            any_logprobs=False,
            is_dummy_run=False,
            total_seqs_num=2,
            total_seqs_num_prefill=0,
            structured_requests=None,
            required_channel=None,
            multimodal_data=None,
            replaying=None,
            top_ks=np.full(8, -1),
            context_lens=np.array([100, context]),
        )

    kw = {
        "max_q_len": 6,
        "decode": True,
        "tentative": True,
        "is_prefill": False,
        "resumes": None,
        "image_rows": False,
    }
    spans = [SimpleNamespace(end=524288)] * 2

    # inside the bound: the device round stays on and serves
    assert rnd.consumes_device_verdict(batch(524288 - 6), 6)
    assert rnd.service(batch(524288 - 6), spans, 2, 12, **kw) is RoundService.DEVICE

    # one row past it: no device-round step, the production path
    state.advance_from = "anchors"
    assert not rnd.consumes_device_verdict(batch(524288 - 5), 6)
    assert not state.on and not state.first and state.advance_from is None
    spans = [SimpleNamespace(end=524288 + 1)] * 2
    assert rnd.service(batch(524288 - 5), spans, 2, 12, **kw) is RoundService.NONE


def _round_class():
    """``SingleStepRound`` imported with the tables module stubbed (as above)."""
    stub = types.ModuleType("atom.models.deepseek_v41.mono.gfx1250.tables")
    stub.BCOLS, stub.ILW = 524288 // 16, 524288
    with mock.patch.dict(sys.modules, {stub.__name__: stub}):
        sys.modules.pop("atom.models.deepseek_v41.mono.gfx1250.round", None)
        from atom.models.deepseek_v41.mono.gfx1250.round import SingleStepRound
    sys.modules.pop("atom.models.deepseek_v41.mono.gfx1250.round", None)
    return SingleStepRound


def test_round_lays_out_with_the_runners_advances(host):
    """The device round's ``laid_out`` gets the runner's ``advances`` as the in-launch check (the launch's preparation advances
    the positions itself); with no runner yet it gets None; with no device round nothing is laid out.
    """
    calls = []
    device = SimpleNamespace(
        laid_out=lambda metadata, in_launch: calls.append((metadata, in_launch))
    )
    runner = SimpleNamespace(advances=lambda anchors, requests: True)
    rnd = object.__new__(_round_class())
    rnd.model = SimpleNamespace(single_runner=runner)
    rnd.device = device
    rnd.laid_out("md")
    assert calls == [("md", runner.advances)]
    rnd.model = SimpleNamespace(single_runner=None)
    rnd.laid_out("md2")
    assert calls[-1] == ("md2", None)
    rnd.device = None
    rnd.laid_out("md3")
    assert len(calls) == 2


def test_launch_watch_follows_a_live_runner_and_ends_with_it(host, monkeypatch):
    """The launch watch thread checks the runner every period while it lives, holds no strong reference between checks and
    returns once the runner is gone."""
    import gc
    import weakref

    from atom.models.deepseek_v41.mono.gfx1250 import runner as runner_mod

    noted = []  # what each check was handed (no reference to the runner kept)

    class Fake:
        def _blocked_watch(self, was):
            noted.append(was)
            return was + 1.0

    held = [Fake()]
    ref = weakref.ref(held[0])
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 3:  # the runner is dropped while the watch sleeps
            held.clear()
            gc.collect()
            assert ref() is None

    monkeypatch.setattr(runner_mod.time, "sleep", sleep)
    runner_mod._launch_watch(ref)  # returns: the referent is dead
    assert sleeps == [5.0, 5.0, 5.0]
    assert noted == [0.0, 1.0]  # checked while alive, the result carried forward
    assert ref() is None


# ====================================================================================================
# Engram's TP reassembly and the peer embedding under the single-launch step
# ====================================================================================================


def test_the_step_is_not_planned_where_the_gfx1250_package_is_absent(monkeypatch):
    from atom.model_ops.attentions.deepseek_v41 import backend

    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: (
            None if name == "atom.models.deepseek_v41.mono.gfx1250" else real(name, *a)
        ),
    )
    runner = SimpleNamespace(config=SimpleNamespace(), drafter=None)
    assert backend._single_step_planned(runner) is False


def test_a_peer_embedding_over_a_fabric_group_is_refused(monkeypatch):
    import torch

    from atom.model_ops import peer_embedding

    monkeypatch.setattr(
        peer_embedding, "probe_transport", lambda ranks, group: "fabric"
    )
    monkeypatch.setattr(
        peer_embedding,
        "PeerView",
        mock.Mock(side_effect=AssertionError("mapped before the refusal")),
    )
    embed = SimpleNamespace(
        weight=torch.zeros(4, 8, dtype=torch.bfloat16), tp_size=2, tp_rank=0
    )
    with pytest.raises(peer_embedding.MonoUnsupported, match="not fabric allocations"):
        peer_embedding.PeerEmbedding(embed, group=object())


@pytest.mark.parametrize("flag", [True, False])
def test_engram_uva_hands_its_flag_to_the_staging(monkeypatch, flag):
    import torch

    from atom.model_ops.engram.device import runtime

    made = []

    class Staging:
        def __init__(self, uva, side_stream_collective=True):
            made.append((uva, side_stream_collective))

    monkeypatch.setenv("ATOM_ENGRAM_OVERLAP", "1")
    monkeypatch.setattr(runtime, "EngramStaging", Staging)
    monkeypatch.setattr(runtime.EngramHashTables, "from_mapping", lambda m, d: None)
    monkeypatch.setattr(runtime, "UvaGather", lambda tables, device: None)
    host = SimpleNamespace(
        prefetcher=SimpleNamespace(_hash_mapping=None, _tables={1: None}),
        device=torch.device("cpu"),
        layer_ids=[1],
        max_num_tokens=4,
    )
    uva = runtime.EngramUva(host, 2, side_stream_collective=flag)
    assert made == [(uva, flag)]
    # the constructor's default stays the side-stream collective
    made.clear()
    uva = runtime.EngramUva(host, 2)
    assert made == [(uva, True)]


@pytest.mark.parametrize("flag", [True, False])
def test_the_engram_preparer_passes_its_flag_to_the_uva_lookup(monkeypatch, flag):
    import contextlib

    import transformers

    from atom.model_loader import deepseek_v41 as loader
    from atom.model_ops.engram import mapping
    from atom.model_ops.engram.device import runtime

    hosts = []

    class Host:
        def __init__(self, prefetcher, *args, device_lookup=None):
            self.device_lookup = device_lookup
            hosts.append(self)

        def shutdown(self):
            pass

    engram_config = SimpleNamespace(
        num_hash_heads=2, head_dim=8, compressed_vocab_size=16
    )
    monkeypatch.setattr(
        loader, "engram_tables", lambda d, c: contextlib.nullcontext(None)
    )
    monkeypatch.setattr(
        transformers,
        "AutoTokenizer",
        SimpleNamespace(from_pretrained=lambda *a, **k: None),
    )
    monkeypatch.setattr(
        mapping,
        "EngramConfig",
        SimpleNamespace(from_hf=lambda cfg: engram_config),
    )
    monkeypatch.setattr(mapping, "CompressedTokenizer", lambda *a, **k: None)
    monkeypatch.setattr(mapping, "NgramHashMapping", lambda *a, **k: None)
    monkeypatch.setattr(runtime, "EngramPrefetcher", lambda *a: None)
    monkeypatch.setattr(runtime, "EngramHost", Host)
    config = SimpleNamespace(to_dict=dict)
    runtime.EngramInputPreparer.from_checkpoint(
        "dir", config, 4, "cpu", side_stream_collective=flag
    )
    lookup = hosts[0].device_lookup
    assert lookup.func is runtime.EngramUva
    assert lookup.keywords == {"side_stream_collective": flag}


@pytest.mark.parametrize("planned", [True, False])
def test_the_builder_declines_the_side_stream_collective_when_a_step_is_planned(
    monkeypatch, planned
):
    from atom.model_ops.attentions.deepseek_v41 import backend

    got = {}
    preparer = mock.Mock()
    preparer.from_checkpoint.side_effect = lambda *a, **k: got.update(k) or "engram"
    geometry = SimpleNamespace(
        index_fp4=False,
        compress_ratios=[],
        window_fp8=False,
        ring_slots=1,
        layer_ratios=[],
    )
    runner = SimpleNamespace(
        block_size=64,
        forward_vars={"positions": SimpleNamespace()},
        config=SimpleNamespace(
            hf_config=SimpleNamespace(engram_layer_ids=[1]),
            speculative_config=None,
            kv_cache_dtype="fp4",
            index_cache_dtype="bf16",
            index_cache_layout="natural",
            enable_tbo=False,
            load_dummy=False,
            gpu_memory_utilization=0.9,
            model="m",
        ),
    )

    def common_init(self, model_runner):
        self.max_bs, self.max_num_batched_tokens = 2, 12
        self.device, self.block_table_cols = "cpu", 4

    builder_cls = backend.DeepseekV41MetadataBuilder
    monkeypatch.setattr(backend.CommonAttentionBuilder, "__init__", common_init)
    monkeypatch.setattr(
        backend.DeepseekV4AttentionMetadataBuilder,
        "_state_slot_buffers",
        lambda *a, **k: {},
    )
    monkeypatch.setattr(backend, "build_v41_pool_geometry", lambda *a, **k: geometry)
    for name in ("_compress_plan_buffers", "_visible_buffers", "_engram_rows_buffer"):
        monkeypatch.setattr(builder_cls, name, staticmethod(lambda *a, **k: {}))
    monkeypatch.setattr(builder_cls, "_page_bound", lambda self, u: 1)
    monkeypatch.setattr(
        backend,
        "ScoreWorkspace",
        lambda *a, **k: SimpleNamespace(packed=True, capacity=1),
    )
    monkeypatch.setattr(backend, "local_model_dir", lambda m: "dir")
    monkeypatch.setattr(backend, "EngramInputPreparer", preparer)
    monkeypatch.setattr(backend, "_single_step_planned", lambda r: planned)
    builder_cls(runner)
    assert got == {"side_stream_collective": not planned}
