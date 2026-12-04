# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The gfx1250 DeepSeek-V4.1 single-launch decode step on the CPU (no GPU):
- which deployments and which steps it takes (needs aiter, skipped without it);
- its kernel's per-step arithmetic (kernels/index_plan.py, moe_plan.py) and counter / LDS layout (layout.py), run on
  Python ints through a plain-integer stand-in for FlyDSL's traced Int32 (no FlyDSL, no aiter needed).
"""

import importlib.util
import random
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import pytest
import torch
from aiter_stub import importable
from torch import nn

from atom.models.deepseek_v41.mono import gfx1250
from atom.models.deepseek_v41.mono.gfx1250 import config, dispatch
from atom.models.deepseek_v41.mono.gfx1250 import device_query as gate_query
from atom.models.deepseek_v41.mono.gfx1250.kernels import dims as step_dims
from atom.models.deepseek_v41.mono.gfx1250.poll_watch import (
    OutputGuard,
    PollWatch,
    StepTimeout,
)
from atom.models.deepseek_v41.mono.kernels.dims import Dims
from atom.mono.runtime import deployment

try:  # the gfx950 mono dispatch (its draft runner) needs aiter
    from atom.models.deepseek_v41.mono import dispatch as mono_dispatch
except ImportError:
    mono_dispatch = None

# the device gate, before the fixture below stands it down for the deployment tests (they must not depend on the GPU they run on)
real_device_refusal = config.device_refusal

needs_aiter = pytest.mark.skipif(
    mono_dispatch is None, reason="atom.models.deepseek_v41.mono.dispatch needs aiter"
)


def atom_config(**overrides):
    fields = {
        "tensor_parallel_size": 4,
        "enable_expert_parallel": False,
        "enable_dp_attention": False,
        "parallel_config": NS(data_parallel_size=1),
        "pipeline_parallel_size": 1,
        "decode_context_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "is_multinode_tp": False,
        "enable_tbo": False,
        "enable_tbo_decode": False,
        "compilation_config": NS(level=0),
        "kv_cache_dtype": "bf16",
        "index_cache_dtype": "fp8",
        "speculative_config": NS(method="dspark", num_speculative_tokens=5),
        "dspark": NS(confidence_schedule=False, ragged=False),
    }
    fields.update(overrides)
    return NS(**fields)


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(deployment, "_gfx", lambda: "gfx1250")
    monkeypatch.setattr(deployment, "is_vllm", lambda: False)
    monkeypatch.setattr(deployment, "is_sglang", lambda: False)
    monkeypatch.setattr(deployment, "_takes_weight_updates", lambda c: False)
    monkeypatch.setattr(deployment, "_uses_tr_hybrid", lambda c: False)
    monkeypatch.setattr(deployment, "pcp_group_size_of", lambda c: 1)
    monkeypatch.setenv("ATOM_MONO_CHECK", "0")
    monkeypatch.delenv("HSA_CU_MASK", raising=False)
    monkeypatch.setattr(config, "device_refusal", lambda *args, **kwargs: None)


def test_the_supported_deployment_is_not_refused():
    assert config.config_refusal(atom_config(), Dims) is None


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


def test_a_whole_gpu_is_admitted():
    assert config.admission_refusal(one(), gate_props(), resident(1)) is None


def test_192_cus_refuse():
    why = config.admission_refusal(one(), gate_props(cus=192), resident(1))
    assert why is not None and "192 of the step's 256 CTAs" in why
    assert "handoff" in why


def test_a_cu_count_off_the_cluster_size_refuses():
    # 255 CUs: 15 whole clusters of 16 = 240 resident CTAs
    why = config.admission_refusal(one(), gate_props(cus=255), resident(1))
    assert why is not None and "240 of the step's 256" in why


def test_more_ctas_a_cu_make_up_for_fewer_cus():
    assert config.admission_refusal(one(), gate_props(cus=128), resident(2)) is None
    assert config.admission_refusal(one(), gate_props(cus=128), resident(1)) is not None


def test_a_zero_occupancy_refuses():
    why = config.admission_refusal(one(), gate_props(), resident(0))
    assert why is not None and "0 of the step's 256" in why


def test_a_device_of_another_isa_refuses():
    for arch in ("gfx1250-strict", "gfx950:sramecc+:xnack-", "gfx942"):
        why = config.admission_refusal(one(), gate_props(arch=arch), resident(1))
        assert (
            why is not None and "built for gfx1250" in why and arch.split(":")[0] in why
        )


def test_a_features_suffix_is_not_another_isa():
    props = gate_props(arch="gfx1250:sramecc-:xnack+")
    assert config.admission_refusal(one(), props, resident(1)) is None


def test_a_wave_width_mismatch_refuses():
    assert config.admission_refusal(one(), gate_props(warp=64), resident(1)) is not None
    assert (
        config.admission_refusal(one(fake_elf(wave=64)), gate_props(), resident(1))
        is not None
    )


def test_a_code_object_that_does_not_say_is_judged_by_occupancy():
    elf = b"\x7fELF.symbol\xa1k"
    assert config.admission_refusal(one(elf), gate_props(), resident(1)) is None
    assert config.admission_refusal(one(elf), gate_props(cus=192), resident(1))


def test_a_runtime_that_cannot_load_the_code_object_refuses():
    def fail(*args):
        raise RuntimeError("hipModuleLoadData: error 209")

    why = config.admission_refusal(one(), gate_props(), fail)
    assert why is not None and "cannot load step_kernel" in why and "209" in why


def test_every_kernel_is_asked():
    seen = []

    def per_cu(elf, symbol, threads, dyn_smem):
        seen.append((symbol, threads, dyn_smem))
        return 1

    both = one() + [(fake_elf(), "draft_kernel", 256, 256, 1000, 16)]
    assert config.admission_refusal(both, gate_props(), per_cu) is None
    assert seen == [("step_kernel", 256, 315920), ("draft_kernel", 256, 1000)]


def test_an_a0_by_hsa_revision_is_refused_at_any_cu_count():
    why = real_device_refusal(gate_props(cus=256), revision=0)
    assert why is not None and "A0" in why and "B0 only" in why


def test_a_b0_or_an_unknown_revision_passes():
    assert real_device_refusal(gate_props(), revision=1) is None
    assert real_device_refusal(gate_props(), revision=None) is None


def test_the_revision_comes_from_the_hsa_agent(monkeypatch):
    monkeypatch.setattr(gate_query, "asic_revision", lambda props: 0)
    assert "A0" in real_device_refusal(gate_props())


def test_hsa_that_cannot_be_loaded_says_nothing(monkeypatch):
    def no_lib(names):
        raise OSError("no hsa")

    monkeypatch.setattr(gate_query, "_load", no_lib)
    assert gate_query.asic_revision(gate_props()) is None


def test_a_cu_mask_in_the_environment_refuses(monkeypatch):
    monkeypatch.setenv("HSA_CU_MASK", "0:0-191")
    why = real_device_refusal(gate_props(), revision=1)
    assert why is not None and "HSA_CU_MASK=0:0-191" in why


def test_a_blank_cu_mask_does_not_refuse(monkeypatch):
    monkeypatch.setenv("HSA_CU_MASK", "  ")
    assert real_device_refusal(gate_props(), revision=1) is None


def test_no_gpu_no_device_refusal(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert real_device_refusal() is None


def test_config_refusal_ends_with_the_device(monkeypatch):
    why = "device holds 192 of the step's 256 CTAs"
    monkeypatch.setattr(config, "device_refusal", lambda: why)
    assert config.config_refusal(atom_config(), Dims) == why
    # the deployment's own refusals come first
    assert "TP 8" in config.config_refusal(atom_config(tensor_parallel_size=8), Dims)


def test_the_gate_reads_the_launchs_geometry():
    assert (step_dims.CTAS, step_dims.CL) == (256, 16)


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


@needs_aiter
def test_mono_dispatch_routes_to_the_single_launch_when_enabled(monkeypatch):
    monkeypatch.setattr(gfx1250, "enabled", lambda: True)
    seen = {}

    def install(model, cfg, drafter):
        seen["args"] = (model, cfg, drafter)
        return "single"

    monkeypatch.setattr(dispatch, "install_single_step", install)
    cfg = atom_config()
    assert mono_dispatch.install_mono_decode("m", cfg, "d", metadata_builder=None) == (
        "single"
    )
    assert seen["args"] == ("m", cfg, "d")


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


def test_check_mode_never_serves(model, verify_step, monkeypatch):
    monkeypatch.setenv("ATOM_MONO_CHECK", "1")
    model._single.runner = _Runner()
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


# --- the kernel's per-step arithmetic on Python ints ----------------------------------------------------------------
KERNELS = (
    Path(__file__).resolve().parents[1]
    / "atom/models/deepseek_v41/mono/gfx1250/kernels"
)


class B:
    """A traced comparison's stand-in: ``.select`` and the bitwise and / or the kernel code uses."""

    def __init__(self, v):
        self.v = bool(v)

    def select(self, a, b):
        return a if self.v else b

    def __and__(self, o):
        return B(self.v and bool(o))

    def __or__(self, o):
        return B(self.v or bool(o))

    def __bool__(self):
        return self.v


class Z(int):
    """A traced Int32's stand-in: arithmetic stays Z, comparisons give B; ``//`` and ``%`` only on non-negative
    operands (where Python's floor and the device's truncation agree)."""

    def _w(f):
        return lambda a, b: Z(f(int(a), int(b)))

    __add__, __radd__ = _w(int.__add__), _w(int.__radd__)
    __sub__, __rsub__ = _w(int.__sub__), _w(int.__rsub__)
    __mul__, __rmul__ = _w(int.__mul__), _w(int.__rmul__)

    def __floordiv__(a, b):
        assert int(a) >= 0 and int(b) > 0, (a, b)
        return Z(int(a) // int(b))

    def __mod__(a, b):
        assert int(a) >= 0 and int(b) > 0, (a, b)
        return Z(int(a) % int(b))

    __lt__ = lambda a, b: B(int(a) < int(b))
    __le__ = lambda a, b: B(int(a) <= int(b))
    __gt__ = lambda a, b: B(int(a) > int(b))
    __ge__ = lambda a, b: B(int(a) >= int(b))
    __eq__ = lambda a, b: B(int(a) == int(b))
    __hash__ = int.__hash__


def load(name):
    """kernels/<name>.py with its FlyDSL names (``fx``, ``I32``) bound to the integer stand-in."""
    stub = {}  # without FlyDSL (CI): a stand-in, only while the file loads
    if not importable("flydsl"):
        fl = types.ModuleType("flydsl")
        fl.expr = types.ModuleType("flydsl.expr")
        fl.expr.Int32 = Z
        stub = {"flydsl": fl, "flydsl.expr": fl.expr}
    spec = importlib.util.spec_from_file_location(
        f"gfx1250_{name}", KERNELS / f"{name}.py"
    )
    m = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, stub):
        spec.loader.exec_module(m)
    if hasattr(m, "fx"):
        m.fx = NS(
            max=lambda a, b: Z(max(int(a), int(b))),
            min=lambda a, b: Z(min(int(a), int(b))),
            Int32=Z,
        )
        m.I32 = Z
    return m


IP, MP, LY = load("index_plan"), load("moe_plan"), load("layout")


# --- index_plan ---------------------------------------------------------------------------------------------------
KINDS = {"sel": (IP.KSEL, IP.SEG // IP.KSEL), "blk": (IP.KBLK, IP.SEG // IP.KBLK)}
EDGES = [0, 1, 7, 8, 9, IP.TOPK - 1, IP.TOPK, IP.TOPK + 1, IP.SEG - 1, IP.SEG, IP.SEG + 1, 2 * IP.SEG,
         16384, 16385, 26624, 65535, 65536, 131072, 1 << 20]  # fmt: skip


def bounds():
    rng = random.Random(0)
    return EDGES + [rng.randrange(0, 1 << 20) for _ in range(200)]


def outputs(n, lev, j, k, fan):
    """Reference: the values list j at level lev holds (its inputs, kept to k)."""
    if lev == 0:
        return min(max(n - j * IP.SEG, 0), IP.SEG)
    kids = range(j * fan, min((j + 1) * fan, int(IP.lists(Z(n), lev - 1, fan))))
    return sum(min(outputs(n, lev - 1, c, k, fan), k) for c in kids)


@pytest.mark.parametrize("kind", KINDS)
def test_tree_inputs(kind):
    k, fan = KINDS[kind]
    for n in bounds():
        for lev in range(IP.NLMAX + 1):
            nl = int(IP.lists_rt(Z(n), Z(lev), Z(fan)))
            assert nl == int(IP.lists(Z(n), lev, fan))
            for j in {0, max(nl - 1, 0)}:
                if j < nl:
                    assert int(
                        IP.list_inputs_rt(Z(n), Z(lev), Z(j), Z(k), Z(fan))
                    ) == outputs(n, lev, j, k, fan), (n, lev, j)


@pytest.mark.parametrize("kind", KINDS)
def test_task_counts(kind):
    _, fan = KINDS[kind]
    for n in bounds():
        counts = [
            int(IP.list_count_rt(Z(n), Z(lev), Z(fan))) for lev in range(IP.NLMAX + 1)
        ]
        assert counts[0] == max(int(IP.lists(Z(n), 0, fan)), 1)
        for lev in range(1, IP.NLMAX + 1):
            below = int(IP.lists(Z(n), lev - 1, fan))
            assert counts[lev] == (int(IP.lists(Z(n), lev, fan)) if below > 1 else 0)
        if n <= (1 << 20) // (
            8 if kind == "blk" else 1
        ):  # NLMAX levels reach one list (blk: blocks of a 1M bound)
            assert int(IP.lists(Z(n), IP.NLMAX, fan)) <= 1


def rx(bd, cand):
    kept = IP.rx_kept(Z(bd))
    last = Z(cand[max(int(kept) - 1, 0)]) if int(kept) else Z(0)
    return int(kept), int(IP.rx_context(kept, last, Z(bd)))


def test_reindex_key_rows_past_16384():
    """A REINDEX token keeps <= 2048 candidate blocks (<= 16384 compacted columns) but their real rows run to its bound:
    the key row is clamped to the bound, not to the compacted count (the bug fixed 2026-11-09).
    """
    rng = random.Random(1)
    for bd in [100, 16383, 16384, 16385, 18053, 26624, 65536]:
        nblk = -(-bd // 8)
        cand = sorted(rng.sample(range(nblk), min(nblk, IP.NCAND)))
        kept, cx = rx(bd, cand)
        assert kept == min(nblk, IP.NCAND) and cx <= IP.NCAND * 8
        for col in range(0, cx, 7):
            krow = cand[col // 8] * 8 + col % 8
            row = int(IP.key_row(Z(krow), Z(bd)))
            assert row == min(krow, bd - 1) and row < bd
            if krow < bd:
                assert row == krow
        if bd > 16384:  # the old clamp (to cx - 1) would move some real rows
            assert any(cand[c // 8] * 8 + c % 8 > cx - 1 for c in range(cx))


def test_reindex_context():
    """The compacted columns: every kept block's 8 rows but the last block's rows past the bound."""
    for bd in [0, 1, 8, 9, 100, 16384, 20000]:
        nblk = -(-bd // 8)
        cand = list(range(nblk))[-IP.NCAND :]
        kept, cx = rx(bd, cand)
        exp = (
            0 if not kept else (kept - 1) * 8 + min(max(bd - cand[kept - 1] * 8, 0), 8)
        )
        assert cx == exp


@pytest.mark.parametrize("TR", [6, 12, 18, 24, 30, 36, 42, 48])
def test_score_split(TR):
    sub = IP.score_sub(TR, 256)
    assert 1 <= sub <= IP.SUB and (TR * -(-16 // sub) <= 256 or sub == IP.SUB)
    tcols = sub * IP.CHUNK
    for cx in bounds():
        tasks = int(IP.score_tasks(Z(cx), Z(tcols)))
        if cx <= IP.TOPK:
            assert tasks == 0
        else:
            assert tasks * tcols >= cx > (tasks - 1) * tcols


# --- moe_plan -----------------------------------------------------------------------------------------------------
NUG, CTAS, WAVES = 18, 256, 8


def assigned(nch, U):
    ndc = MP.dedicated_ctas(nch, NUG)
    CR = CTAS - ndc
    stripe = MP.striped(nch)
    seen = []
    for b in range(CR):
        u0, u1 = MP.block_lo(b, U, CR), MP.block_lo(b + 1, U, CR)
        for w in range(WAVES):
            wu = u0 + w
            for it in range(max(MP.unit_iters(stripe, U, CR, b, w, u1, wu), 0)):
                seen.append(MP.unit_of(stripe, it, CR, b, w, wu))
    return seen


@pytest.mark.parametrize("nch", [1, 2, 3])
@pytest.mark.parametrize(
    "U", [0, 1, 17, 18 * 6, 2034, 2048, 2049, 2600, 18 * (288 + 16)]
)
def test_units_once(nch, U):
    seen = assigned(nch, U)
    assert sorted(seen) == list(range(U))


def test_schedules():
    assert [MP.striped(n) for n in (1, 2, 3)] == [False, False, True]
    assert [MP.sh_early(n) for n in (1, 2, 3)] == [False, False, MP.SH_EARLY]
    assert MP.dedicated_ctas(3, NUG) == 0  # wide: the shared UG runs early in the front
    assert MP.dedicated_ctas(1, NUG) == NUG  # narrow: one shared unit a dedicated CTA
    assert MP.dedicated_ctas(2, NUG) == 2 * NUG


# --- layout -------------------------------------------------------------------------------------------------------
def test_layer_slots_disjoint():
    used = {}
    for name, (off, nb) in LY.layer_slots().items():
        assert off % 4 == 0 and off + nb <= LY.LAYER_BYTES, name
        for b in range(off, off + nb, 4):
            assert b not in used, (name, used.get(b))
            used[b] = name


def test_tail_slots_ordered():
    seq = [
        LY.HEAD,
        LY.HEAD_DONE,
        LY.SAMPLE,
        LY.VERIFY_DONE,
        LY.DRAFT_HEAD_DONE,
        LY.MARKOV,
        LY.DRAFT_STATE,
        LY.DRAFT_FRONT,
        LY.TARGET_STATE,
        LY.TARGET_FRONT,
    ]
    assert seq == sorted(seq) and len(set(seq)) == len(seq)


def test_lds_regions():
    assert LY.TP_PAYLOAD < LY.FRONT_LDS < LY.RKEEP


def test_the_step_kernel_traces_on_several_threads_at_once(monkeypatch):
    """Four ranks' target kernels traced at once on four threads, compile-only for gfx1250 (``ARCH`` and FlyDSL's own
    ``FLYDSL_GPU_ARCH``, which it reads in place of the device: the host's GPU is not a gfx1250): every trace counts
    its poll timeouts through its own kernel's counter, and no IR value of one trace reaches another (a module-level
    counter pointer failed this: 'operand from a different MLIRContext', or an LLVM abort).
    """
    pytest.importorskip("flydsl")
    monkeypatch.setenv("ARCH", "gfx1250")
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx1250")
    from atom.models.deepseek_v41.mono.gfx1250.kernels import device as hx
    from atom.models.deepseek_v41.mono.gfx1250.kernels import step
    from atom.mono.runtime.compile import compile_only

    seen, errors = {}, {}
    counter = hx._counter

    def traced_counter():  # each thread's view of the counter while its trace emits the timeout checks
        ptr = counter()
        seen.setdefault(threading.get_ident(), set()).add(ptr is not None)
        return ptr

    monkeypatch.setattr(hx, "_counter", traced_counter)

    def build(rank):
        try:
            launcher = step.build(6, rank, part="target", trd=5)[0]
            launcher(0, 0, 0, 0, 0, 0, 1.0, 0, 0)
        except Exception as error:  # noqa: BLE001 - reported below, per rank
            errors[rank] = error

    threads = [threading.Thread(target=build, args=(rank,)) for rank in range(4)]
    # one scope for every thread: scoped_env is for one thread at a time
    with compile_only():
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert not errors, errors
    assert len(seen) == 4 and all(v == {True} for v in seen.values()), seen
    assert (
        hx._counter() is None
    )  # cleared at the end of this thread's traces (none ran here)


class _Event:
    def __init__(self, done=True):
        self.done, self.recorded = done, 0

    def query(self):
        return self.done

    def record(self):
        self.recorded += 1


def test_a_poll_timeout_raises_instead_of_going_on():
    buf, event = torch.zeros(2, dtype=torch.int32), _Event()
    watch = PollWatch(3, buf, event)
    clean, timed_out = torch.tensor([0, 0], dtype=torch.int32), torch.tensor(
        [2, 5], dtype=torch.int32
    )
    watch.check(clean)  # the first launch: a copy is started
    assert watch.pending and event.recorded == 1
    watch.check(clean)  # its copy is clean: another is started, nothing raised
    assert event.recorded == 2
    watch.check(timed_out)  # the clean copy is read, the next copy is the timed-out one
    with pytest.raises(StepTimeout, match="2 poll timeouts.*rank 3.*site 5"):
        watch.check(timed_out)
    assert watch.seen == 2
    # the same count is not a new timeout
    watch.check(timed_out)
    watch.check(timed_out)


def test_a_copy_not_yet_done_is_left_for_the_next_launch():
    buf, event = torch.zeros(2, dtype=torch.int32), _Event(done=False)
    watch = PollWatch(0, buf, event)
    watch.check(torch.zeros(2, dtype=torch.int32))
    watch.check(
        torch.zeros(2, dtype=torch.int32)
    )  # still pending: not read, not re-copied
    assert event.recorded == 1
    buf.copy_(torch.tensor([9, 1], dtype=torch.int32))  # the copy lands
    event.done = True
    with pytest.raises(StepTimeout):
        watch.check(torch.zeros(2, dtype=torch.int32))


class _SlotEvent(_Event):
    """An event whose copy lands (``bufs``'s slot gets ``counter``) when it is waited for."""

    def __init__(self):
        super().__init__(done=False)
        self.waits = 0

    def synchronize(self):
        self.waits += 1


def _guard(n_slots=4, rank=2):
    slots = [(torch.zeros(2, dtype=torch.int32), _SlotEvent()) for _ in range(n_slots)]
    return OutputGuard(rank, slots)


CLEAN = torch.tensor([0, 0], dtype=torch.int32)
TIMED_OUT = torch.tensor([3, 7], dtype=torch.int32)


def test_a_deferred_step_is_settled_at_the_next_hand_out_served_or_not():
    guard = _guard()
    guard.handed_out(
        deferred=True
    )  # forward 0: nothing handed out yet, nothing pending
    guard.start(TIMED_OUT)  # forward 1: a served step that timed out a poll
    # forward 1's own hand-out gives the ids of forward 0: not this step's
    guard.handed_out(deferred=True)
    # forward 2 is not served (no start): the hand-out of forward 1's ids is where it must be caught
    with pytest.raises(StepTimeout, match="3 poll timeouts.*rank 2.*site 7"):
        guard.handed_out(deferred=True)


def test_a_served_step_after_a_timed_out_one_does_not_hide_it():
    guard = _guard()
    guard.handed_out(True)
    guard.start(TIMED_OUT)
    guard.handed_out(True)
    guard.start(
        CLEAN
    )  # forward 2 served, clean: it must not wait for, or mask, forward 1's reading
    with pytest.raises(StepTimeout):
        guard.handed_out(True)


def test_a_clean_run_never_raises_and_a_served_step_is_not_waited_for_early():
    guard = _guard()
    events = [ev for _, ev in guard.free]
    for _ in range(6):
        guard.start(CLEAN)
        guard.handed_out(deferred=True)
    # a step's own reading is only waited for at the hand-out after its own: the newest one is still pending
    assert len(guard.pending) == 1
    assert sum(e.waits for e in events) == 5


def test_without_deferral_the_step_that_just_ran_is_settled_at_its_hand_out():
    guard = _guard()
    guard.start(TIMED_OUT)
    with pytest.raises(StepTimeout):
        guard.handed_out(deferred=False)


def test_a_full_ring_settles_its_oldest_reading():
    guard = _guard(n_slots=2)
    guard.start(CLEAN)
    guard.start(CLEAN)
    guard.start(CLEAN)  # no free slot: the oldest is waited for first
    assert len(guard.pending) == 2


def test_a_step_override_model_has_nothing_to_settle_by_default():
    from atom.mono.runtime.step_override import StepOverrideModel

    assert StepOverrideModel().settle_outputs(True) is None
    assert StepOverrideModel().settle_outputs(False) is None


def test_the_single_step_model_settles_through_its_runner():
    model = dispatch.SingleStepModel.__new__(dispatch.SingleStepModel)
    calls = []
    model._single = NS(runner=NS(settle_outputs=calls.append))
    model.settle_outputs(True)
    model._single = NS(runner=None)  # no runner yet: nothing to settle
    model.settle_outputs(False)
    assert calls == [True]
