# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The ``sdpa`` switch maps onto the existing SDPA switches, which behave as on main.

Runs on CPU. ``LumenConfig.enable`` is driven with recording stand-ins for the
hf_patch entry points (the real module needs AITER); hf_patch itself is unchanged.
"""

from __future__ import annotations

import dataclasses
import inspect
import logging
import sys
import types
import warnings

import pytest
import torch
from atomrl.lumen.config import LumenConfig

from atomrl.lumen import sdpa_switches as sw

# main 1eed915de, recorded with recording stand-ins for the hf_patch entry points:
# (hf_attn_patch, dit_sdpa_efficient, dit_sdpa_triton_forward), each None when not
# passed -> ((hf_attn_patch, dit_sdpa_efficient, dit_sdpa_triton_forward,
# has_any_features) after construction, hf_patch calls of enable()), or the error.
# With the real hf_patch, (True, True, True) then fails on the mode lock, on main
# and here alike.
MAIN = {
    (None, None, None): ((False, False, False, False), ()),
    (None, None, False): ((False, False, False, False), ()),
    (None, None, True): ("error", "ValueError"),
    (None, False, None): ((False, False, False, False), ()),
    (None, False, False): ((False, False, False, False), ()),
    (None, False, True): ("error", "ValueError"),
    (None, True, None): ((False, True, False, True), ("prefer_efficient_backend",)),
    (None, True, False): ((False, True, False, True), ("prefer_efficient_backend",)),
    (None, True, True): (
        (False, True, True, True),
        ("prefer_efficient_backend", "install_triton_forward"),
    ),
    (False, None, None): ((False, False, False, False), ()),
    (False, None, False): ((False, False, False, False), ()),
    (False, None, True): ("error", "ValueError"),
    (False, False, None): ((False, False, False, False), ()),
    (False, False, False): ((False, False, False, False), ()),
    (False, False, True): ("error", "ValueError"),
    (False, True, None): ((False, True, False, True), ("prefer_efficient_backend",)),
    (False, True, False): ((False, True, False, True), ("prefer_efficient_backend",)),
    (False, True, True): (
        (False, True, True, True),
        ("prefer_efficient_backend", "install_triton_forward"),
    ),
    (True, None, None): ((True, False, False, True), ("patch_sdpa",)),
    (True, None, False): ((True, False, False, True), ("patch_sdpa",)),
    (True, None, True): ("error", "ValueError"),
    (True, False, None): ((True, False, False, True), ("patch_sdpa",)),
    (True, False, False): ((True, False, False, True), ("patch_sdpa",)),
    (True, False, True): ("error", "ValueError"),
    (True, True, None): (
        (True, True, False, True),
        ("patch_sdpa", "prefer_efficient_backend"),
    ),
    (True, True, False): (
        (True, True, False, True),
        ("patch_sdpa", "prefer_efficient_backend"),
    ),
    (True, True, True): (
        (True, True, True, True),
        ("patch_sdpa", "prefer_efficient_backend", "install_triton_forward"),
    ),
}

# sdpa value -> the existing switches it equals (a MAIN key).
EQUIVALENT = {
    "torch": (None, None, None),
    "torch_efficient": (None, True, None),
    "triton_fwd": (None, True, True),
    "lumen": (True, None, None),
}

NAMES = ("hf_attn_patch", "dit_sdpa_efficient", "dit_sdpa_triton_forward")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv(sw.ENV_SDPA, raising=False)
    monkeypatch.delenv(sw.ENV_DISABLE_HF_ATTN_PATCH, raising=False)


@pytest.fixture
def hooks(monkeypatch):
    """Recording stand-ins for the hf_patch entry points ``LumenConfig.enable`` calls."""
    calls = []
    stub = types.ModuleType("atomrl.lumen.ops.attention.hf_patch")
    stub.patch_sdpa = lambda: calls.append("patch_sdpa")
    stub.prefer_efficient_backend = lambda: calls.append("prefer_efficient_backend")
    stub.install_triton_forward = lambda min_seq=1024: calls.append(
        "install_triton_forward"
    )
    pkg = types.ModuleType("atomrl.lumen.ops.attention")
    pkg.hf_patch = stub
    monkeypatch.setitem(sys.modules, pkg.__name__, pkg)
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
    # The quantization config imports AITER; these tests never quantize.
    monkeypatch.setattr(
        LumenConfig,
        "quant_config",
        property(lambda self: types.SimpleNamespace(is_quantized=False)),
    )
    stub.calls = calls
    return stub


def _kwargs(combo):
    return {n: v for n, v in zip(NAMES, combo) if v is not None}


def _outcome(hooks, **kwargs):
    hooks.calls.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        try:
            cfg = LumenConfig(scaling="none", **kwargs)
            attrs = (
                cfg.hf_attn_patch,
                cfg.dit_sdpa_efficient,
                cfg.dit_sdpa_triton_forward,
                cfg.has_any_features,
            )
            cfg.enable(torch.nn.Identity())
        except ValueError:
            return ("error", "ValueError")
    return (attrs, tuple(hooks.calls))


# --- LumenConfig ----------------------------------------------------------------------


@pytest.mark.parametrize("combo", list(MAIN))
def test_existing_switches_behave_as_on_main(hooks, combo):
    # No warnings either: _outcome turns any warning into an error.
    assert _outcome(hooks, **_kwargs(combo)) == MAIN[combo]


@pytest.mark.parametrize("value", sw.SDPA_VALUES)
def test_sdpa_values_equal_the_existing_switches(hooks, value):
    assert _outcome(hooks, sdpa=value) == MAIN[EQUIVALENT[value]]


@pytest.mark.parametrize("value", sw.SDPA_VALUES)
def test_sdpa_with_its_own_existing_switches_is_accepted(hooks, value):
    kwargs = dict(zip(NAMES, sw.SWITCHES[value]))
    assert _outcome(hooks, sdpa=value, **kwargs) == MAIN[EQUIVALENT[value]]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sdpa": "torch", "hf_attn_patch": True},
        {"sdpa": "torch", "dit_sdpa_efficient": True},
        {"sdpa": "lumen", "dit_sdpa_efficient": True},
        {"sdpa": "lumen", "hf_attn_patch": True, "dit_sdpa_efficient": True},
        {"sdpa": "torch_efficient", "dit_sdpa_triton_forward": True},
        {"sdpa": "triton_fwd", "dit_sdpa_efficient": True},
        {"sdpa": "triton_fwd", "hf_attn_patch": True},
        {
            "sdpa": "torch_efficient",
            "dit_sdpa_triton_forward": True,
            "dit_sdpa_efficient": True,
        },
        {"sdpa": "flash"},
        {"sdpa": "dit"},
    ],
)
def test_contradictions_and_unknown_values_are_refused(kwargs):
    with pytest.raises(ValueError):
        LumenConfig(scaling="none", **kwargs)


def test_existing_switches_stay_constructor_parameters():
    # spec_distill_trainer passes hf_attn_patch only if LumenConfig takes it.
    params = inspect.signature(LumenConfig.__init__).parameters
    for name in (*NAMES, "sdpa"):
        assert name in params


def test_existing_switches_leave_sdpa_unset():
    assert LumenConfig(scaling="none", hf_attn_patch=True).sdpa is None


@pytest.mark.parametrize("value", sw.SDPA_VALUES)
def test_replace_and_asdict_round_trip(value):
    cfg = LumenConfig(scaling="none", sdpa=value)
    again = dataclasses.replace(cfg, lora_rank=0)
    assert again.sdpa == value
    assert dataclasses.asdict(again)["hf_attn_patch"] == (value == "lumen")


@pytest.mark.parametrize("spelling", ["Lumen", " lumen ", "LUMEN"])
def test_explicit_sdpa_is_normalized_like_the_environment(hooks, spelling):
    cfg = LumenConfig(scaling="none", sdpa=spelling)
    assert cfg.sdpa == "lumen"
    assert _outcome(hooks, sdpa=spelling) == MAIN[EQUIVALENT["lumen"]]


@pytest.mark.parametrize("blank", ["", " "])
def test_blank_explicit_sdpa_is_unset(hooks, blank):
    assert LumenConfig(scaling="none", sdpa=blank).sdpa is None
    assert _outcome(hooks, sdpa=blank) == MAIN[(None, None, None)]


# --- LUMEN_SDPA ------------------------------------------------------------------------


@pytest.mark.parametrize("value", sw.SDPA_VALUES)
def test_environment_sets_sdpa_when_nothing_else_does(hooks, monkeypatch, value):
    monkeypatch.setenv(sw.ENV_SDPA, value)
    assert _outcome(hooks) == MAIN[EQUIVALENT[value]]


@pytest.mark.parametrize("combo", [c for c in MAIN if any(c)])
def test_existing_switch_that_is_on_wins_over_the_environment(
    hooks, monkeypatch, combo
):
    monkeypatch.setenv(sw.ENV_SDPA, "lumen")
    assert _outcome(hooks, **_kwargs(combo)) == MAIN[combo]


def test_explicit_sdpa_wins_over_the_environment(hooks, monkeypatch):
    monkeypatch.setenv(sw.ENV_SDPA, "lumen")
    assert _outcome(hooks, sdpa="torch") == MAIN[EQUIVALENT["torch"]]


def test_empty_environment_value_is_unset(hooks, monkeypatch):
    monkeypatch.setenv(sw.ENV_SDPA, " ")
    assert _outcome(hooks) == MAIN[(None, None, None)]


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"hf_attn_patch": True},
        {"dit_sdpa_efficient": True},
        {"hf_attn_patch": True, "dit_sdpa_efficient": True},
        {"sdpa": "torch"},
    ],
)
def test_bad_environment_value_is_refused(monkeypatch, kwargs):
    monkeypatch.setenv(sw.ENV_SDPA, "dit")
    with pytest.raises(ValueError, match=sw.ENV_SDPA):
        LumenConfig(scaling="none", **kwargs)


@pytest.mark.parametrize("value", sw.SDPA_VALUES)
def test_environment_value_is_not_kept_as_explicit(monkeypatch, value):
    monkeypatch.setenv(sw.ENV_SDPA, value)
    cfg = LumenConfig(scaling="none")
    assert cfg.sdpa is None
    again = dataclasses.replace(cfg, lora_rank=0)
    assert again._sdpa_source == sw.SOURCE_ENV
    assert (
        again.hf_attn_patch,
        again.dit_sdpa_efficient,
        again.dit_sdpa_triton_forward,
    ) == sw.SWITCHES[value]


def test_replace_after_environment_follows_existing_switch_rules(monkeypatch):
    # Megatron replaces the from_args config; turning on another switch afterwards
    # is not an sdpa conflict, since sdpa was never set.
    monkeypatch.setenv(sw.ENV_SDPA, "lumen")
    cfg = dataclasses.replace(LumenConfig(scaling="none"), dit_sdpa_efficient=True)
    assert (cfg.hf_attn_patch, cfg.dit_sdpa_efficient) == (True, True)


# --- Logging ---------------------------------------------------------------------------


def _sdpa_lines(caplog):
    return [r.message for r in caplog.records if "Lumen SDPA" in r.message]


@pytest.mark.parametrize("combo", [c for c in MAIN if MAIN[c][0] != "error"])
def test_existing_switches_log_as_on_main(hooks, caplog, combo):
    with caplog.at_level(logging.INFO, logger="atomrl.lumen.config"):
        LumenConfig(scaling="none", **_kwargs(combo)).enable(torch.nn.Identity())
    assert _sdpa_lines(caplog) == []


@pytest.mark.parametrize(
    "kwargs, env, line",
    [
        ({"hf_attn_patch": True}, "lumen", f"sdpa=lumen (env {sw.ENV_SDPA})"),
        (
            {"hf_attn_patch": True},
            "torch",
            f"sdpa=lumen (existing switches; {sw.ENV_SDPA}=torch ignored)",
        ),
        (
            {"hf_attn_patch": True, "dit_sdpa_efficient": True},
            "lumen",
            f"sdpa={sw.UNNAMED} (existing switches; {sw.ENV_SDPA}=lumen ignored)",
        ),
        ({}, "torch", f"sdpa=torch (env {sw.ENV_SDPA})"),
    ],
)
def test_environment_with_existing_switches_logs(
    hooks, caplog, monkeypatch, kwargs, env, line
):
    monkeypatch.setenv(sw.ENV_SDPA, env)
    with caplog.at_level(logging.INFO, logger="atomrl.lumen.config"):
        LumenConfig(scaling="none", **kwargs).enable(torch.nn.Identity())
    assert _sdpa_lines(caplog) == [f"> Lumen SDPA: {line}"]


@pytest.mark.parametrize("value", sw.SDPA_VALUES)
def test_replace_after_environment_logs_the_environment(
    hooks, caplog, monkeypatch, value
):
    monkeypatch.setenv(sw.ENV_SDPA, value)
    cfg = dataclasses.replace(LumenConfig(scaling="none"), lora_rank=0)
    with caplog.at_level(logging.INFO, logger="atomrl.lumen.config"):
        cfg.enable(torch.nn.Identity())
    assert _sdpa_lines(caplog) == [f"> Lumen SDPA: sdpa={value} (env {sw.ENV_SDPA})"]


def test_sdpa_logs_its_value_and_source(hooks, caplog, monkeypatch):
    with caplog.at_level(logging.INFO, logger="atomrl.lumen.config"):
        LumenConfig(scaling="none", sdpa="triton_fwd").enable(torch.nn.Identity())
        monkeypatch.setenv(sw.ENV_SDPA, "lumen")
        LumenConfig(scaling="none").enable(torch.nn.Identity())
    assert _sdpa_lines(caplog) == [
        "> Lumen SDPA: sdpa=triton_fwd (explicit)",
        f"> Lumen SDPA: sdpa=lumen (env {sw.ENV_SDPA})",
    ]


# --- from_args -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "args, combo",
    [
        # DeepSpeed llama2 pretrain: parser.set_defaults(hf_attn_patch=True)
        ({"hf_attn_patch": True}, (True, None, None)),
        # DeepSpeed llama31 pretrain: hf_attn_patch=False
        ({"hf_attn_patch": False}, (None, None, None)),
        ({"lumen_dit_sdpa_efficient": True}, (None, True, None)),
        (
            {"lumen_dit_sdpa_efficient": True, "lumen_dit_sdpa_triton_forward": True},
            (None, True, True),
        ),
        ({"lumen_sdpa": "lumen"}, (True, None, None)),
        ({"lumen_sdpa": "triton_fwd"}, (None, True, True)),
        ({"lumen_sdpa": "lumen", "hf_attn_patch": True}, (True, None, None)),
        ({"lumen_sdpa": ""}, (None, None, None)),
        # FSDP and Megatron parsers have none of these attributes
        ({"lumen_attn_backend": "aiter_asm_fp8"}, (None, None, None)),
        ({}, (None, None, None)),
    ],
)
def test_from_args(hooks, args, combo):
    hooks.calls.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cfg = LumenConfig.from_args(types.SimpleNamespace(**args))
        cfg.scaling = "none"
        cfg.enable(torch.nn.Identity())
    assert tuple(hooks.calls) == MAIN[combo][1]


def test_from_args_refuses_contradictions():
    with pytest.raises(ValueError):
        LumenConfig.from_args(
            types.SimpleNamespace(lumen_sdpa="torch", hf_attn_patch=True)
        )


def test_attn_backend_is_mains():
    cfg = LumenConfig.from_args(
        types.SimpleNamespace(lumen_attn_backend="aiter_asm_fp8")
    )
    assert cfg.attn_backend == "aiter_asm_fp8"
    assert LumenConfig().attn_backend == "auto"


# --- Callers that build LumenConfig directly -------------------------------------------


@pytest.mark.parametrize(
    "patches, combo",
    [
        # lumen/examples/perf-veomni/train_dit_lumen.py maps LUMEN_PATCH entries to
        # dit_sdpa_efficient / dit_sdpa_triton_forward (ladder.sh L3, L4, L5+).
        ((), (None, False, False)),
        (("sdpa_efficient",), (None, True, False)),
        (("sdpa_efficient", "attn_triton_fwd"), (None, True, True)),
        (("attn_triton_fwd",), (None, False, True)),
    ],
)
def test_perf_veomni_entries(hooks, patches, combo):
    kwargs = {
        "dit_sdpa_efficient": "sdpa_efficient" in patches,
        "dit_sdpa_triton_forward": "attn_triton_fwd" in patches,
    }
    assert _outcome(hooks, **kwargs) == MAIN[combo]


@pytest.mark.parametrize("on", [True, False])
def test_spec_distill_and_qwen3_examples(hooks, on):
    # spec_distill_trainer (SDDD quantization.training.hf_attn_patch) and the qwen3
    # FSDP examples (hf_attn_patch=args.aiter_attn)
    kwargs = {"lumen_norm": False, "lumen_linear": False, "hf_attn_patch": on}
    assert _outcome(hooks, **kwargs) == MAIN[(on, None, None)]


# --- AtomRL's FSDP engine --------------------------------------------------------------


def _main_rl_lumen_route(env):
    # main: os.environ.get("LUMEN_DISABLE_HF_ATTN_PATCH", "0") != "1", read at the
    # model-load patch and for LumenConfig(hf_attn_patch=...).
    return env.get(sw.ENV_DISABLE_HF_ATTN_PATCH, "0") != "1"


RL_ENVS = [
    {},
    {sw.ENV_DISABLE_HF_ATTN_PATCH: "1"},
    {sw.ENV_DISABLE_HF_ATTN_PATCH: "0"},
    {sw.ENV_DISABLE_HF_ATTN_PATCH: ""},
    {sw.ENV_DISABLE_HF_ATTN_PATCH: "true"},
]


@pytest.mark.parametrize("env", RL_ENVS)
def test_rl_route_is_mains_without_lumen_sdpa(env):
    assert sw.rl_lumen_route(env) == _main_rl_lumen_route(env)


@pytest.mark.parametrize(
    "env, lumen",
    [
        ({sw.ENV_SDPA: "torch"}, False),
        ({sw.ENV_SDPA: "lumen"}, True),
        ({sw.ENV_SDPA: "torch", sw.ENV_DISABLE_HF_ATTN_PATCH: "1"}, False),
        ({sw.ENV_SDPA: "torch", sw.ENV_DISABLE_HF_ATTN_PATCH: "0"}, False),
        ({sw.ENV_SDPA: "lumen", sw.ENV_DISABLE_HF_ATTN_PATCH: "0"}, True),
    ],
)
def test_rl_route_with_lumen_sdpa(env, lumen):
    assert sw.rl_lumen_route(env) is lumen


@pytest.mark.parametrize(
    "env",
    [
        {sw.ENV_SDPA: "lumen", sw.ENV_DISABLE_HF_ATTN_PATCH: "1"},
        {sw.ENV_SDPA: "triton_fwd"},
        {sw.ENV_SDPA: "torch_efficient"},
    ],
)
def test_rl_route_refuses(env):
    with pytest.raises(ValueError):
        sw.rl_lumen_route(env)


class _StopLoading(Exception):
    pass


@pytest.mark.parametrize("env", RL_ENVS)
def test_rl_model_load_patch_matches_main(monkeypatch, env):
    fsdp_backend = pytest.importorskip("atomrl.engine.training.fsdp_backend")
    transformers = pytest.importorskip("transformers")
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    patched = []
    monkeypatch.setattr(
        fsdp_backend, "_patch_hf_attention_with_lumen", lambda: patched.append(1)
    )
    monkeypatch.setattr(fsdp_backend, "_install_packing_attention", lambda: None)

    def stop(*args, **kwargs):
        raise _StopLoading

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", stop)
    with pytest.raises(_StopLoading):
        fsdp_backend._load_hf_model("unused")
    assert bool(patched) == _main_rl_lumen_route(env)


@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("env", RL_ENVS)
def test_rl_lumen_config_matches_main(monkeypatch, env, fp8):
    fsdp_backend = pytest.importorskip("atomrl.engine.training.fsdp_backend")
    import atomrl.lumen.config as lumen_config

    monkeypatch.delenv("ATOMRL_CONSISTENT", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    built = []

    class Recorder:
        def __init__(self, **kwargs):
            built.append(kwargs)

        def enable(self, model):
            return None, model

    monkeypatch.setattr(lumen_config, "LumenConfig", Recorder)
    fsdp_backend._apply_lumen_fp8(
        torch.nn.Linear(2, 2), {"lumen_norm": True, "fp8": fp8}
    )
    (kwargs,) = built
    assert kwargs["hf_attn_patch"] is _main_rl_lumen_route(env)
    assert "sdpa" not in kwargs


RL_SDPA_ENVS = [
    ({sw.ENV_SDPA: "torch"}, False),
    ({sw.ENV_SDPA: "lumen"}, True),
    ({sw.ENV_SDPA: "torch", sw.ENV_DISABLE_HF_ATTN_PATCH: "1"}, False),
    ({sw.ENV_SDPA: "lumen", sw.ENV_DISABLE_HF_ATTN_PATCH: "0"}, True),
]

RL_REFUSED_ENVS = [
    {sw.ENV_SDPA: "lumen", sw.ENV_DISABLE_HF_ATTN_PATCH: "1"},
    {sw.ENV_SDPA: "triton_fwd"},
    {sw.ENV_SDPA: "torch_efficient"},
    {sw.ENV_SDPA: "bogus"},
]


def _record_lumen_config(monkeypatch):
    import atomrl.lumen.config as lumen_config

    built = []

    class Recorder:
        def __init__(self, **kwargs):
            built.append(kwargs)

        def enable(self, model):
            return None, model

    monkeypatch.setattr(lumen_config, "LumenConfig", Recorder)
    return built


@pytest.mark.parametrize("env, lumen", RL_SDPA_ENVS)
def test_rl_call_sites_follow_lumen_sdpa(monkeypatch, env, lumen):
    fsdp_backend = pytest.importorskip("atomrl.engine.training.fsdp_backend")
    transformers = pytest.importorskip("transformers")
    monkeypatch.delenv("ATOMRL_CONSISTENT", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    patched = []
    monkeypatch.setattr(
        fsdp_backend, "_patch_hf_attention_with_lumen", lambda: patched.append(1)
    )
    monkeypatch.setattr(fsdp_backend, "_install_packing_attention", lambda: None)

    def stop(*args, **kwargs):
        raise _StopLoading

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", stop)
    with pytest.raises(_StopLoading):
        fsdp_backend._load_hf_model("unused")
    assert bool(patched) is lumen

    built = _record_lumen_config(monkeypatch)
    fsdp_backend._apply_lumen_fp8(torch.nn.Linear(2, 2), {"lumen_norm": True})
    (kwargs,) = built
    assert kwargs["hf_attn_patch"] is lumen


@pytest.mark.parametrize("env", RL_REFUSED_ENVS)
def test_rl_refusals_are_not_swallowed(monkeypatch, env):
    # TinyLM and models passed in from outside never go through _load_hf_model,
    # so apply_lumen_optimizations must refuse on its own.
    fsdp_backend = pytest.importorskip("atomrl.engine.training.fsdp_backend")
    monkeypatch.delenv("ATOMRL_CONSISTENT", raising=False)
    monkeypatch.delenv("ATOMRL_FP8_VIA_VERL", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    built = _record_lumen_config(monkeypatch)
    backend = fsdp_backend.FSDP2Backend
    tiny = backend.build_model("", {"use_tiny_lm": True})
    for model in (tiny, torch.nn.Linear(2, 2)):
        with pytest.raises(ValueError, match=sw.ENV_SDPA):
            backend.apply_lumen_optimizations(model, {"lumen_norm": True})
    assert built == []


@pytest.mark.parametrize("value", sw.RL_SDPA_VALUES)
def test_rl_lumen_sdpa_logs(hooks, caplog, monkeypatch, value):
    # What _apply_lumen_fp8 builds under LUMEN_SDPA.
    monkeypatch.setenv(sw.ENV_SDPA, value)
    cfg = LumenConfig(scaling="none", hf_attn_patch=sw.rl_lumen_route())
    with caplog.at_level(logging.INFO, logger="atomrl.lumen.config"):
        cfg.enable(torch.nn.Identity())
    assert _sdpa_lines(caplog) == [f"> Lumen SDPA: sdpa={value} (env {sw.ENV_SDPA})"]
