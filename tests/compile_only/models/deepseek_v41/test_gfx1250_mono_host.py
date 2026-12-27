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
        "lora_config": None,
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
    from atom.mono.runtime import deployment

    real_device_refusal = config.device_refusal
    # the deployment tests must not depend on the GPU they run on: the device gate stands down
    monkeypatch.setattr(deployment, "_gfx", lambda: "gfx1250")
    monkeypatch.setattr(deployment, "_fabric_supported", lambda: True)
    monkeypatch.setattr(deployment, "is_vllm", lambda: False)
    monkeypatch.setattr(deployment, "is_sglang", lambda: False)
    monkeypatch.setattr(deployment, "_takes_weight_updates", lambda c: False)
    monkeypatch.setattr(deployment, "_uses_tr_hybrid", lambda c: False)
    monkeypatch.setattr(deployment, "pcp_group_size_of", lambda c: 1)
    for name in deployment.CU_MASK_VARIABLES:
        monkeypatch.delenv(name, raising=False)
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
        {"tensor_parallel_size": 8, "is_multinode_tp": True},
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
        ({"is_multinode_tp": True}, "TP group spans nodes"),
        (
            {"dspark": spec(confidence_schedule=True, ragged=True)},
            "DSpark confidence schedule",
        ),
        (
            {"dspark": spec(confidence_schedule=False, ragged=True)},
            "DSpark ragged verify",
        ),
        ({"lora_config": spec(rank=16, alpha=32)}, "LoRA adapters"),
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


def test_a_deployment_is_admitted_by_its_own_step_objects(host, monkeypatch):
    """The verdict asks about every width of the deployment's TP and KV format; scratch is asked of its TP's
    preparation objects too, the CTAs they need resident are not."""

    def entry(name, part, tp=4, kv_fp4=True):
        key = {"part": part, "tp": tp}
        if part != "prep":
            key["kv_fp4"] = kv_fp4
        launch = {
            "grid": [256, 1, 1],
            "block": [512, 1, 1],
            "smem_dynamic": 1000,
            "cluster": [16, 1, 1],
        }
        return {"name": name, "build_key": key, "launch": launch}

    manifest = SimpleNamespace(
        objects=[
            entry("t6", "target"),
            entry("d6", "draft"),
            entry("bf16", "target", kv_fp4=False),
            entry("tp8", "target", tp=8),
            entry("prep4", "prep"),
            entry("prep8", "prep", tp=8),
        ],
        code_object=lambda ent: ent["name"],
    )
    monkeypatch.setattr(host.config._query, "entry_symbol", lambda elf: f"sym-{elf}")
    scratch = {}
    monkeypatch.setattr(
        host.config,
        "elf_refusal",
        lambda elfs: next((scratch[e] for e in elfs if e in scratch), None),
    )
    asked = []
    monkeypatch.setattr(
        host.config, "admission_refusal", lambda binaries, props: asked.extend(binaries)
    )
    host.config.step_objects_refusal(manifest, 4, True, "props")
    assert asked == [
        ("t6", "sym-t6", 256, 512, 1000, 16),
        ("d6", "sym-d6", 256, 512, 1000, 16),
    ]

    # another deployment's object that addresses scratch says nothing about this one; its own refuses it, unasked
    asked.clear()
    scratch["bf16"] = "bf16 needs 12 B of scratch a lane"
    scratch["prep8"] = "prep8 needs 12 B of scratch a lane"
    assert host.config.step_objects_refusal(manifest, 4, True, "props") is None
    for own in ("d6", "prep4"):
        asked.clear()
        scratch[own] = f"{own} needs 12 B of scratch a lane"
        why = host.config.step_objects_refusal(manifest, 4, True, "props")
        assert why == scratch.pop(own) and asked == []


@pytest.mark.parametrize("name", ["HSA_CU_MASK", "ROC_GLOBAL_CU_MASK", "HIP_CU_MASK"])
@pytest.mark.parametrize(
    "gpu, mask, refused",
    [(True, "0:0-191", True), (True, "  ", False), (False, "0:0-191", False)],
)
def test_a_cu_mask_in_the_environment_refuses(
    host, monkeypatch, name, gpu, mask, refused
):
    monkeypatch.setattr(host.torch.cuda, "is_available", lambda: gpu)
    monkeypatch.setenv(name, mask)
    why = host.real_device_refusal()
    assert (why is not None and f"{name}={mask}" in why) if refused else why is None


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

    fc = SimpleNamespace(
        spec_decode_metadata=object(),
        context=SimpleNamespace(is_prefill=False),
        attn_metadata=None,
    )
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
    assert not m._told_padded
    assert m.step_override(torch.zeros(42), 8, _batch()) is None
    assert m._told_padded  # (said once in the log)
    assert m.step_override(torch.zeros(48), 7, _batch(total_seqs_num=7)) is None
    assert runner.steps == 1
    # a prefill (production forward) keeps the running requests' kernel q
    served.fc.context.is_prefill = True
    m(torch.zeros(3, dtype=torch.long), torch.zeros(3, dtype=torch.long))
    served.fc.context.is_prefill = False
    assert drafter.propose(next_token_ids=torch.zeros(1)) == "production"
    assert runner.forgot == []
    # a production decode step (logprobs): its requests' kept q no longer match their drafts
    batch = _batch(any_logprobs=True, total_seqs_num=1, req_ids=["a", "b"])
    assert m.step_override(torch.zeros(6), 1, batch) is None
    drafter.compute_draft_kv()
    assert drafter.kv == 1
    assert drafter.propose(next_token_ids=torch.zeros(1)) == "production"
    assert runner.forgot == ["a"]
    # an eager decode the step declined: its forward keeps the batch, so those requests' kept q are dropped
    runner.forgot.clear()
    batch = _batch(any_logprobs=True, total_seqs_num=1, req_ids=["e"])
    assert m.step_override(torch.zeros(6), 1, batch) is None
    m(torch.zeros(6, dtype=torch.long), torch.zeros(6, dtype=torch.long))
    assert drafter.propose(next_token_ids=torch.zeros(1)) == "production"
    assert runner.forgot == ["e"]
    runner.forgot[:] = ["a"]
    # a constrained replay declines the drafts served before it
    batch = _batch(
        structured_requests=[1], total_seqs_num=1, req_ids=["current", "other"]
    )
    assert m.step_override(torch.zeros(48), 8, batch) is None
    assert drafter.propose(next_token_ids=torch.zeros(1)) == "production"
    assert runner.forgot == ["a", "current"]


def test_install_keeps_the_model_where_the_step_is_not_planned(host, monkeypatch):
    monkeypatch.setenv("ATOM_MONO_ENABLE", "0")
    assert not host.gfx1250.enabled()
    assert not host.gfx1250.single_step_planned(atom_config())
    inner = host.nn.Linear(1, 1)
    out = host.dispatch.install_single_step(
        inner,
        atom_config(),
        None,
        SimpleNamespace(single_step_planned=False),
    )
    assert out is inner


def test_a_refusal_after_planning_is_an_error(served, host):
    """The Engram staging was laid out for the step: a runner or preparation refusal does not fall back."""
    model = served.model

    def refuse(*args):
        raise host.dispatch.MonoUnsupported("window ring 7 slots")

    model._single = SimpleNamespace(
        start=lambda cache: True, runner=SimpleNamespace(prepare_startup=refuse)
    )
    metadata = SimpleNamespace(cache=None)
    with pytest.raises(RuntimeError, match="window ring 7 slots.*ATOM_MONO_ENABLE=0"):
        model.startup(None, metadata)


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
        sys.modules.pop("atom.models.deepseek_v41.mono.gfx1250.step_shape", None)
        from atom.models.deepseek_v41.mono.gfx1250.round import SingleStepRound
    sys.modules.pop("atom.models.deepseek_v41.mono.gfx1250.round", None)

    rnd = object.__new__(SingleStepRound)
    rnd.hook = SimpleNamespace(ready=lambda rows: 0 < rows <= 24)
    rnd.device = None
    rnd.builder = SimpleNamespace(
        cache=SimpleNamespace(geometry=SimpleNamespace(block_size=16)),
        model_runner=SimpleNamespace(capture_sizes=[4, 3, 2, 1]),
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
        context_lens=np.full(3, 100),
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
    # more requests than the largest graph capture size: the step runs eagerly, unpadded, and the launch serves it
    rnd.builder.model_runner.capture_sizes = [2, 1]
    assert rnd.service(batch, spans, 3, 18, **kw) is RoundService.LEAN
    # no graph capture at all (the runner's [0])
    rnd.builder.model_runner.capture_sizes = [0]
    assert rnd.service(batch, spans, 3, 18, **kw) is RoundService.LEAN


def test_round_queues_the_draft_after_the_previous_draft_ids_copy(host):
    """The draft launch rewrites the buffer the previous step's draft ids are copied from: the stream waits for that copy first
    (``ModelRunner.propose_draft_token_ids`` waits only after the commit hook that queues the launch).
    """
    stub = types.ModuleType("atom.models.deepseek_v41.mono.gfx1250.tables")
    stub.BCOLS, stub.ILW = 1 << 14, 1 << 20
    with mock.patch.dict(sys.modules, {stub.__name__: stub}):
        sys.modules.pop("atom.models.deepseek_v41.mono.gfx1250.round", None)
        sys.modules.pop("atom.models.deepseek_v41.mono.gfx1250.step_shape", None)
        from atom.models.deepseek_v41.mono.gfx1250 import round as rounds
    sys.modules.pop("atom.models.deepseek_v41.mono.gfx1250.round", None)

    order = []
    rnd = object.__new__(rounds.SingleStepRound)
    rnd.device = None
    rnd.model = SimpleNamespace(
        single_runner=SimpleNamespace(
            launch_draft=lambda: order.append("draft"),
            committed_in_kernel=lambda anchors: False,
        )
    )
    rnd.builder = SimpleNamespace(
        model_runner=SimpleNamespace(
            tokenID_processor=SimpleNamespace(
                await_draft_ids_copy=lambda stream: order.append(("wait", stream))
            )
        )
    )
    cuda = SimpleNamespace(current_stream=lambda: "main")
    with mock.patch.object(rounds, "torch", SimpleNamespace(cuda=cuda)):
        assert rnd.committed(SimpleNamespace(), None) is False
    assert order == [("wait", "main"), "draft"]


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
        sys.modules.pop("atom.models.deepseek_v41.mono.gfx1250.step_shape", None)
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
        cache=SimpleNamespace(geometry=SimpleNamespace(block_size=16)),
        model_runner=SimpleNamespace(capture_sizes=[2, 1]),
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


def test_a_prefilled_request_drops_its_kernel_q():
    """A request preempted after the last launch and prefilled again has the production drafter's drafts: the launch
    must not verify them against the q it kept. The prefill batch's requests are dropped before its forward, the mixed
    batch's decode requests and the other running requests are not."""
    rnd = object.__new__(_round_class())
    dropped = []
    rnd.model = SimpleNamespace(
        single_runner=SimpleNamespace(forget_drafts=dropped.extend)
    )
    rnd.device = None

    def batch(ids, prefills):
        return SimpleNamespace(req_ids=ids, total_seqs_num_prefill=prefills)

    assert not rnd.consumes_device_verdict(batch([1, 2], 0), 6)
    assert dropped == []
    rnd.consumes_device_verdict(batch([7, 8], 2), 900)
    assert dropped == [7, 8]
    rnd.consumes_device_verdict(batch([9, 1, 2], 1), 900)
    assert dropped == [7, 8, 9]
    # before the runner exists there is nothing kept
    rnd.model = SimpleNamespace(single_runner=None)
    assert not rnd.consumes_device_verdict(batch([7], 1), 900)


def _round_class():
    """``SingleStepRound`` imported with the tables module stubbed (as above)."""
    stub = types.ModuleType("atom.models.deepseek_v41.mono.gfx1250.tables")
    stub.BCOLS, stub.ILW = 524288 // 16, 524288
    with mock.patch.dict(sys.modules, {stub.__name__: stub}):
        sys.modules.pop("atom.models.deepseek_v41.mono.gfx1250.round", None)
        sys.modules.pop("atom.models.deepseek_v41.mono.gfx1250.step_shape", None)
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


# ====================================================================================================
# Engram's TP reassembly and the peer embedding under the single-launch step
# ====================================================================================================


def test_a_peer_embedding_over_a_multinode_group_is_refused(monkeypatch):
    import torch

    from atom.model_ops import peer_embedding

    monkeypatch.setattr(
        peer_embedding,
        "get_current_atom_config",
        lambda: SimpleNamespace(is_multinode_tp=True),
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
        def __init__(self, uva, private_tp_collective=True):
            made.append((uva, private_tp_collective))

    monkeypatch.setenv("ATOM_ENGRAM_OVERLAP", "1")
    monkeypatch.setattr(runtime, "EngramStaging", Staging)
    monkeypatch.setattr(runtime.EngramHashTables, "from_mapping", lambda m, d: None)
    monkeypatch.setattr(
        runtime,
        "UvaGather",
        lambda tables, device, *, head_start, local_heads, total_heads: None,
    )
    host = SimpleNamespace(
        prefetcher=SimpleNamespace(_hash_mapping=None, _tables={1: None}),
        device=torch.device("cpu"),
        layer_ids=[1],
        max_num_tokens=4,
        head_start=0,
        local_heads=1,
        total_heads=1,
    )
    uva = runtime.EngramUva(host, 2, private_tp_collective=flag)
    assert made == [(uva, flag)]
    # the constructor's default stays the private TP collective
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
        "dir", config, 4, "cpu", private_tp_collective=flag
    )
    lookup = hosts[0].device_lookup
    assert lookup.func is runtime.EngramUva
    assert lookup.keywords == {"private_tp_collective": flag}


def test_the_step_shape_is_one_check_before_and_after_the_layout(host):
    """``step_shape_refusal``: the request count, top-k, the index bound and the block table, from the batch alone (the
    verify rows past its token count) and from the laid-out spans."""
    import numpy as np

    stub = types.ModuleType("atom.models.deepseek_v41.mono.gfx1250.tables")
    stub.BCOLS, stub.ILW = 64, 1024
    name = "atom.models.deepseek_v41.mono.gfx1250.step_shape"
    with mock.patch.dict(sys.modules, {stub.__name__: stub}):
        sys.modules.pop(name, None)
        from atom.models.deepseek_v41.mono.gfx1250.step_shape import step_shape_refusal
    sys.modules.pop(name, None)

    def batch(context, requests=2, top_k=-1):
        return SimpleNamespace(
            total_seqs_num=requests,
            top_ks=np.full(requests, top_k),
            context_lens=np.full(requests, context),
        )

    def spans(end):
        return [SimpleNamespace(end=end)]

    assert step_shape_refusal(batch(1018), 16) is None
    assert step_shape_refusal(batch(1019), 16) == "index bound 1025 > 1024"
    assert step_shape_refusal(batch(1019), 16, spans(1019)) is None
    assert step_shape_refusal(batch(1), 16, spans(1025)) == "index bound 1025 > 1024"
    assert step_shape_refusal(batch(1), 8, spans(513)) == "block table 2 x 65"
    assert step_shape_refusal(batch(1, top_k=5), 16) == "top_k"
    for requests in (0, host.config.MAX_REQUESTS + 1):
        assert step_shape_refusal(batch(1, requests), 16).startswith("request count")


def test_round_reads_the_widths_the_runner_recorded(host):
    """Empty without a runner, else the runner's set; no width is prepared to answer."""
    hook_class = _round_class().__init__.__globals__["_Hook"]
    widths = frozenset({6, 12})
    model = SimpleNamespace(single_runner=None)
    hook = hook_class(model)
    assert hook.served_widths == frozenset()
    model.single_runner = SimpleNamespace(served_widths=widths)
    assert hook.served_widths is widths
