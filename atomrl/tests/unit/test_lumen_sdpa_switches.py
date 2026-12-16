# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""``sdpa`` dispatches as main's SDPA switches did; the removed ones are refused.

Runs on CPU. ``LumenConfig.enable`` is driven with recording stand-ins for the
hf_patch entry points (the real module needs AITER); hf_patch itself is unchanged.
Main's ``dit_sdpa_efficient`` / ``dit_sdpa_triton_forward`` are spelled here as
perf-veomni now spells them (``sdpa_switches.from_dit_switches``).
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

# main (recorded on 1eed915de, the same on feab9d729) with recording stand-ins for
# the hf_patch entry points:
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

# The one difference from main: hf_attn_patch=True together with
# dit_sdpa_efficient=True (sdpa torch_efficient / triton_fwd) is refused.
REFUSED_HERE = {c for c in MAIN if c[0] and c[1]}

# sdpa value -> main's switches it equals (a MAIN key).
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
    """Main's switches ``combo`` in this tree's spelling."""
    hf, efficient, triton_forward = combo
    kwargs = {} if hf is None else {"hf_attn_patch": hf}
    sdpa = sw.from_dit_switches(bool(efficient), bool(triton_forward))
    if sdpa is not None:
        kwargs["sdpa"] = sdpa
    return kwargs


def _route(cfg):
    # main's (hf_attn_patch, dit_sdpa_efficient, dit_sdpa_triton_forward) for the route
    s = cfg._sdpa
    return (s == "lumen", s in ("torch_efficient", "triton_fwd"), s == "triton_fwd")


def _outcome(hooks, combo=None, **kwargs):
    hooks.calls.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        try:
            if combo is not None:
                kwargs.update(_kwargs(combo))
            cfg = LumenConfig(scaling="none", **kwargs)
            attrs = (*_route(cfg), cfg.has_any_features)
            cfg.enable(torch.nn.Identity())
        except ValueError:
            return ("error", "ValueError")
    return (attrs, tuple(hooks.calls))


def _main_summary(combo):
    """main's ``LumenConfig enabled`` line for ``combo`` (format and scaling as here)."""
    (hf, efficient, triton_forward, _), _ = MAIN[combo]
    names = [name for name, on in zip(NAMES, (hf, efficient, triton_forward)) if on]
    return (
        "> LumenConfig enabled ("
        + ", ".join(["format=fp8_e4m3", "scaling=none", *names])
        + ")"
    )


# --- LumenConfig ----------------------------------------------------------------------


@pytest.mark.parametrize("combo", list(MAIN))
def test_main_switches_dispatch_as_on_main(hooks, combo):
    # No warnings either: _outcome turns any warning into an error.
    expected = ("error", "ValueError") if combo in REFUSED_HERE else MAIN[combo]
    assert _outcome(hooks, combo) == expected


@pytest.mark.parametrize("value", sw.SDPA_VALUES)
def test_sdpa_values_equal_mains_switches(hooks, value):
    assert _outcome(hooks, sdpa=value) == MAIN[EQUIVALENT[value]]


def test_sdpa_lumen_with_hf_attn_patch_is_accepted(hooks):
    assert (
        _outcome(hooks, sdpa="lumen", hf_attn_patch=True) == MAIN[EQUIVALENT["lumen"]]
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sdpa": "torch", "hf_attn_patch": True},
        {"sdpa": "torch_efficient", "hf_attn_patch": True},
        {"sdpa": "triton_fwd", "hf_attn_patch": True},
        {"sdpa": "flash"},
        {"sdpa": "dit"},
    ],
)
def test_contradictions_and_unknown_values_are_refused(kwargs):
    with pytest.raises(ValueError):
        LumenConfig(scaling="none", **kwargs)


def test_triton_forward_without_efficient_is_refused_with_mains_text():
    with pytest.raises(ValueError) as exc:
        sw.from_dit_switches(False, True)
    assert str(exc.value) == (
        "dit_sdpa_triton_forward requires dit_sdpa_efficient so its "
        "forward uses the matching efficient backward"
    )


def test_constructor_parameters():
    # spec_distill_trainer passes hf_attn_patch only if LumenConfig takes it.
    params = inspect.signature(LumenConfig.__init__).parameters
    assert "hf_attn_patch" in params and "sdpa" in params
    assert not set(sw.REMOVED_FIELDS) & set(params)
    names = {f.name for f in dataclasses.fields(LumenConfig)}
    assert not set(sw.REMOVED_FIELDS) & names


@pytest.mark.parametrize(
    "kwargs, use",
    [
        ({"dit_sdpa_efficient": True}, 'sdpa="torch_efficient"'),
        (
            {"dit_sdpa_efficient": True, "dit_sdpa_triton_forward": True},
            'sdpa="triton_fwd"',
        ),
        ({"dit_sdpa_triton_forward": True}, 'sdpa="triton_fwd"'),
        ({"dit_sdpa_efficient": False}, 'sdpa="torch"'),
    ],
)
def test_removed_fields_are_refused_everywhere(kwargs, use):
    with pytest.raises(TypeError, match=f"use {use}"):
        LumenConfig(scaling="none", **kwargs)
    with pytest.raises(ValueError, match=f"use {use}"):
        LumenConfig.from_dict({"scaling": "none", **kwargs})
    args = {f"lumen_{k}": v for k, v in kwargs.items()}
    with pytest.raises(ValueError, match=f"use {use}"):
        LumenConfig.from_args(types.SimpleNamespace(**args))


def test_unset_removed_args_are_ignored():
    cfg = LumenConfig.from_args(
        types.SimpleNamespace(
            lumen_dit_sdpa_efficient=None, lumen_dit_sdpa_triton_forward=None
        )
    )
    assert cfg._sdpa == "torch"


def test_from_dict_still_ignores_other_unknown_keys():
    assert LumenConfig.from_dict({"scaling": "none", "unknown": 1})._sdpa == "torch"


def test_existing_switches_leave_sdpa_unset():
    cfg = LumenConfig(scaling="none", hf_attn_patch=True)
    assert cfg.sdpa is None
    assert cfg._sdpa == "lumen"


@pytest.mark.parametrize("value", sw.SDPA_VALUES)
def test_replace_and_asdict_round_trip(value):
    cfg = LumenConfig(scaling="none", sdpa=value)
    again = dataclasses.replace(cfg, lora_rank=0)
    assert again.sdpa == value
    assert again._sdpa == value
    plain = dataclasses.asdict(again)
    assert plain["sdpa"] == value
    assert not set(sw.REMOVED_FIELDS) & set(plain)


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


@pytest.mark.parametrize("value", sw.SDPA_VALUES)
def test_hf_attn_patch_wins_over_the_environment(hooks, monkeypatch, value):
    monkeypatch.setenv(sw.ENV_SDPA, value)
    assert _outcome(hooks, hf_attn_patch=True) == MAIN[(True, None, None)]


@pytest.mark.parametrize(
    "build, change, combo",
    [
        ({}, {"hf_attn_patch": True}, (True, None, None)),
        ({"hf_attn_patch": True}, {"hf_attn_patch": False}, (False, None, None)),
        ({}, {"sdpa": "triton_fwd"}, (None, True, True)),
        ({"sdpa": "lumen"}, {"sdpa": None}, (None, None, None)),
    ],
)
def test_fields_changed_after_construction_decide(hooks, build, change, combo):
    # main read hf_attn_patch (and the dit fields) in enable(), not at construction.
    hooks.calls.clear()
    cfg = LumenConfig(scaling="none", **build)
    for name, value in change.items():
        setattr(cfg, name, value)
    assert (*_route(cfg), cfg.has_any_features) == MAIN[combo][0]
    cfg.enable(torch.nn.Identity())
    assert tuple(hooks.calls) == MAIN[combo][1]


def test_explicit_sdpa_wins_over_the_environment(hooks, monkeypatch):
    monkeypatch.setenv(sw.ENV_SDPA, "lumen")
    assert _outcome(hooks, sdpa="torch") == MAIN[EQUIVALENT["torch"]]


def test_empty_environment_value_is_unset(hooks, monkeypatch):
    monkeypatch.setenv(sw.ENV_SDPA, " ")
    assert _outcome(hooks) == MAIN[(None, None, None)]


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"hf_attn_patch": True}, {"sdpa": "torch"}, {"sdpa": "torch_efficient"}],
)
def test_bad_environment_value_is_refused(monkeypatch, kwargs):
    monkeypatch.setenv(sw.ENV_SDPA, "dit")
    with pytest.raises(ValueError, match=sw.ENV_SDPA):
        LumenConfig(scaling="none", **kwargs)


@pytest.mark.parametrize("value", sw.SDPA_VALUES)
def test_environment_value_is_not_kept_as_explicit(monkeypatch, value):
    monkeypatch.setenv(sw.ENV_SDPA, value)
    cfg = LumenConfig(scaling="none")
    assert (cfg.sdpa, cfg.hf_attn_patch) == (None, False)
    again = dataclasses.replace(cfg, lora_rank=0)
    assert again._sdpa_source == sw.SOURCE_ENV
    assert again._sdpa == value


def test_replace_after_environment_takes_an_explicit_value(monkeypatch):
    # Megatron replaces the from_args config; sdpa set afterwards is not a conflict.
    monkeypatch.setenv(sw.ENV_SDPA, "lumen")
    cfg = dataclasses.replace(LumenConfig(scaling="none"), sdpa="torch_efficient")
    assert cfg._sdpa == "torch_efficient"


# --- Logging ---------------------------------------------------------------------------


def _lines(caplog, text):
    return [r.message for r in caplog.records if text in r.message]


@pytest.mark.parametrize(
    "combo", [c for c in MAIN if c not in REFUSED_HERE and MAIN[c][0] != "error"]
)
def test_logs_are_mains(hooks, caplog, combo):
    with caplog.at_level(logging.INFO, logger="atomrl.lumen.config"):
        LumenConfig(scaling="none", **_kwargs(combo)).enable(torch.nn.Identity())
    assert _lines(caplog, "Lumen SDPA") == []
    assert _lines(caplog, "LumenConfig enabled") == [_main_summary(combo)]


@pytest.mark.parametrize("value", sw.SDPA_VALUES)
def test_explicit_sdpa_logs_mains_summary(hooks, caplog, value):
    with caplog.at_level(logging.INFO, logger="atomrl.lumen.config"):
        LumenConfig(scaling="none", sdpa=value).enable(torch.nn.Identity())
    assert _lines(caplog, "Lumen SDPA") == []
    assert _lines(caplog, "LumenConfig enabled") == [_main_summary(EQUIVALENT[value])]


@pytest.mark.parametrize(
    "kwargs, env, line",
    [
        ({"hf_attn_patch": True}, "lumen", f"sdpa=lumen (env {sw.ENV_SDPA})"),
        (
            {"hf_attn_patch": True},
            "torch",
            f"sdpa=lumen (hf_attn_patch; {sw.ENV_SDPA}=torch ignored)",
        ),
        ({}, "torch", f"sdpa=torch (env {sw.ENV_SDPA})"),
        ({}, "triton_fwd", f"sdpa=triton_fwd (env {sw.ENV_SDPA})"),
        (
            {"sdpa": "torch_efficient"},
            "lumen",
            f"sdpa=torch_efficient (explicit; {sw.ENV_SDPA}=lumen ignored)",
        ),
    ],
)
def test_environment_logs_its_source(hooks, caplog, monkeypatch, kwargs, env, line):
    monkeypatch.setenv(sw.ENV_SDPA, env)
    with caplog.at_level(logging.INFO, logger="atomrl.lumen.config"):
        LumenConfig(scaling="none", **kwargs).enable(torch.nn.Identity())
    assert _lines(caplog, "Lumen SDPA") == [f"> Lumen SDPA: {line}"]


@pytest.mark.parametrize("value", sw.SDPA_VALUES)
def test_replace_after_environment_logs_the_environment(
    hooks, caplog, monkeypatch, value
):
    monkeypatch.setenv(sw.ENV_SDPA, value)
    cfg = dataclasses.replace(LumenConfig(scaling="none"), lora_rank=0)
    with caplog.at_level(logging.INFO, logger="atomrl.lumen.config"):
        cfg.enable(torch.nn.Identity())
    assert _lines(caplog, "Lumen SDPA") == [
        f"> Lumen SDPA: sdpa={value} (env {sw.ENV_SDPA})"
    ]


# --- from_args -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "args, combo",
    [
        # DeepSpeed llama2 pretrain: parser.set_defaults(hf_attn_patch=True)
        ({"hf_attn_patch": True}, (True, None, None)),
        # DeepSpeed llama31 pretrain: hf_attn_patch=False
        ({"hf_attn_patch": False}, (None, None, None)),
        ({"lumen_sdpa": "lumen"}, (True, None, None)),
        ({"lumen_sdpa": "torch_efficient"}, (None, True, None)),
        ({"lumen_sdpa": "triton_fwd"}, (None, True, True)),
        ({"lumen_sdpa": "lumen", "hf_attn_patch": True}, (True, None, None)),
        ({"lumen_sdpa": ""}, (None, None, None)),
        # FSDP and Megatron parsers have none of these attributes
        ({"lumen_attn_backend": "aiter_asm_fp8"}, (None, None, None)),
        ({}, (None, None, None)),
    ],
)
@pytest.mark.parametrize("megatron", [False, True])
def test_from_args(hooks, args, combo, megatron):
    hooks.calls.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cfg = LumenConfig.from_args(types.SimpleNamespace(**args))
        if megatron:
            cfg = dataclasses.replace(cfg, lora_rank=0)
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
        # lumen/examples/perf-veomni/train_dit_lumen.py: LUMEN_PATCH entries
        # sdpa_efficient / attn_triton_fwd (ladder.sh L4, L5+), which main passed
        # as dit_sdpa_efficient / dit_sdpa_triton_forward.
        ((), (None, False, False)),
        (("sdpa_efficient",), (None, True, False)),
        (("sdpa_efficient", "attn_triton_fwd"), (None, True, True)),
        (("attn_triton_fwd",), (None, False, True)),
    ],
)
def test_perf_veomni_entries(hooks, patches, combo):
    hooks.calls.clear()
    try:
        sdpa = sw.from_dit_switches(
            "sdpa_efficient" in patches, "attn_triton_fwd" in patches
        )
    except ValueError:
        assert MAIN[combo] == ("error", "ValueError")
        return
    assert _outcome(hooks, sdpa=sdpa) == MAIN[combo]


def test_perf_veomni_script_spells_sdpa():
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[2]
    script = root / "lumen/examples/perf-veomni/train_dit_lumen.py"
    if not script.exists():
        pytest.skip("perf-veomni example not in this checkout")
    text = script.read_text()
    assert "sdpa_switches.from_dit_switches(" in text
    assert not any(name + "=" in text for name in sw.REMOVED_FIELDS)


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
    assert _lines(caplog, "Lumen SDPA") == [
        f"> Lumen SDPA: sdpa={value} (env {sw.ENV_SDPA})"
    ]
