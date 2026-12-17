# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""``sdpa_route`` dispatches as main's SDPA switches did; the removed ones are refused.

Runs on CPU. ``LumenConfig.enable`` is driven with recording stand-ins for the
hf_patch entry points (the real module needs AITER); hf_patch itself is unchanged.
Main's ``dit_sdpa_efficient`` / ``dit_sdpa_triton_forward`` are spelled here with
``sdpa_route``, as perf-veomni now does; main's ``hf_attn_patch`` is passed as is.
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

# main, recorded with recording stand-ins for the hf_patch entry points:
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

# main's dit switches are now spelled with sdpa_route, so with an explicit
# hf_attn_patch they mix the two switch systems and are refused.
REFUSED_HERE = {c for c in MAIN if c[0] is not None and (c[1] or c[2])}

# sdpa_route value -> main's switches it equals (a MAIN key).
EQUIVALENT = {
    "torch": (None, None, None),
    "torch_efficient": (None, True, None),
    "triton_fwd": (None, True, True),
    "lumen": (True, None, None),
}

NAMES = ("hf_attn_patch", "dit_sdpa_efficient", "dit_sdpa_triton_forward")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv(sw.ENV_ROUTE, raising=False)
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
    if triton_forward:
        kwargs["sdpa_route"] = "triton_fwd"
    elif efficient:
        kwargs["sdpa_route"] = "torch_efficient"
    return kwargs


def _route(cfg):
    # main's (hf_attn_patch, dit_sdpa_efficient, dit_sdpa_triton_forward) for the route
    s = cfg._resolve().route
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


# dit_sdpa_triton_forward without dit_sdpa_efficient has no sdpa_route spelling.
REPRESENTABLE = [c for c in MAIN if not (c[2] and not c[1])]


@pytest.mark.parametrize("combo", REPRESENTABLE)
def test_main_switches_dispatch_as_on_main(hooks, combo):
    # No warnings either: _outcome turns any warning into an error.
    expected = ("error", "ValueError") if combo in REFUSED_HERE else MAIN[combo]
    assert _outcome(hooks, combo) == expected


@pytest.mark.parametrize("value", sw.ROUTES)
def test_routes_equal_mains_switches(hooks, value):
    assert _outcome(hooks, sdpa_route=value) == MAIN[EQUIVALENT[value]]


@pytest.mark.parametrize("value", sw.ROUTES)
@pytest.mark.parametrize("on", [True, False])
def test_route_with_hf_attn_patch_is_refused_even_when_they_agree(value, on):
    with pytest.raises(ValueError, match="not both"):
        LumenConfig(scaling="none", sdpa_route=value, hf_attn_patch=on)


@pytest.mark.parametrize("value", ["flash", "dit"])
def test_unknown_routes_are_refused(value):
    with pytest.raises(ValueError):
        LumenConfig(scaling="none", sdpa_route=value)


def test_constructor_parameters():
    # spec_distill_trainer passes hf_attn_patch only if LumenConfig takes it.
    params = inspect.signature(LumenConfig.__init__).parameters
    assert "hf_attn_patch" in params and "sdpa_route" in params
    assert not set(sw.REMOVED_FIELDS) & set(params)
    names = {f.name for f in dataclasses.fields(LumenConfig)}
    assert not set(sw.REMOVED_FIELDS) & names


def test_hf_attn_patch_defaults_to_not_given():
    cfg = LumenConfig(scaling="none")
    assert cfg.hf_attn_patch is None
    assert not cfg.hf_attn_patch
    assert cfg.sdpa_route_source == sw.SOURCE_DEFAULT


@pytest.mark.parametrize(
    "kwargs, source",
    [
        ({}, sw.SOURCE_DEFAULT),
        ({"hf_attn_patch": True}, sw.SOURCE_LEGACY),
        ({"hf_attn_patch": False}, sw.SOURCE_LEGACY),
        ({"sdpa_route": "torch"}, sw.SOURCE_SDPA_ROUTE),
    ],
)
def test_sdpa_route_source(kwargs, source):
    assert LumenConfig(scaling="none", **kwargs).sdpa_route_source == source


@pytest.mark.parametrize(
    "kwargs, use",
    [
        ({"dit_sdpa_efficient": True}, 'sdpa_route="torch_efficient"'),
        (
            {"dit_sdpa_efficient": True, "dit_sdpa_triton_forward": True},
            'sdpa_route="triton_fwd"',
        ),
        ({"dit_sdpa_triton_forward": True}, 'sdpa_route="triton_fwd"'),
        ({"dit_sdpa_efficient": False}, 'sdpa_route="torch"'),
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
    assert cfg._resolve().route == "torch"


def test_from_dict_still_ignores_other_unknown_keys():
    cfg = LumenConfig.from_dict({"scaling": "none", "unknown": 1})
    assert cfg._resolve().route == "torch"


@pytest.mark.parametrize("value", sw.ROUTES)
def test_replace_and_asdict_round_trip(value):
    cfg = LumenConfig(scaling="none", sdpa_route=value)
    again = dataclasses.replace(cfg, lora_rank=0)
    assert again.sdpa_route == value
    assert again._resolve().route == value
    plain = dataclasses.asdict(again)
    assert plain["sdpa_route"] == value
    assert plain["hf_attn_patch"] is None
    assert not set(sw.REMOVED_FIELDS) & set(plain)


@pytest.mark.parametrize("spelling", ["Lumen", " lumen ", "LUMEN"])
def test_explicit_route_is_normalized_like_the_environment(hooks, spelling):
    cfg = LumenConfig(scaling="none", sdpa_route=spelling)
    assert cfg.sdpa_route == "lumen"
    assert _outcome(hooks, sdpa_route=spelling) == MAIN[EQUIVALENT["lumen"]]


@pytest.mark.parametrize("blank", ["", " "])
def test_blank_explicit_route_is_unset(hooks, blank):
    cfg = LumenConfig(scaling="none", sdpa_route=blank)
    assert cfg.sdpa_route is None
    assert cfg.sdpa_route_source == sw.SOURCE_DEFAULT
    assert _outcome(hooks, sdpa_route=blank) == MAIN[(None, None, None)]


@pytest.mark.parametrize(
    "build, change, combo",
    [
        ({}, {"hf_attn_patch": True}, (True, None, None)),
        ({"hf_attn_patch": True}, {"hf_attn_patch": False}, (False, None, None)),
        ({"hf_attn_patch": True}, {"hf_attn_patch": None}, (None, None, None)),
        ({}, {"sdpa_route": "triton_fwd"}, (None, True, True)),
        ({"sdpa_route": "lumen"}, {"sdpa_route": None}, (None, None, None)),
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


def test_mixing_after_construction_is_refused_at_enable(hooks):
    cfg = LumenConfig(scaling="none", sdpa_route="lumen")
    cfg.hf_attn_patch = True
    with pytest.raises(ValueError, match="not both"):
        cfg.enable(torch.nn.Identity())


# --- LUMEN_SDPA_ROUTE ------------------------------------------------------------------


@pytest.mark.parametrize("value", sw.ROUTES)
def test_environment_decides_when_nothing_is_given(hooks, monkeypatch, value):
    monkeypatch.setenv(sw.ENV_ROUTE, value)
    assert LumenConfig(scaling="none").sdpa_route_source == sw.SOURCE_ENV
    assert _outcome(hooks) == MAIN[EQUIVALENT[value]]


@pytest.mark.parametrize("value", sw.ROUTES)
@pytest.mark.parametrize(
    "kwargs",
    [
        {"hf_attn_patch": True},
        {"hf_attn_patch": False},
    ],
)
def test_environment_with_an_old_switch_is_refused(monkeypatch, value, kwargs):
    monkeypatch.setenv(sw.ENV_ROUTE, value)
    with pytest.raises(ValueError, match=f"not both.*unset {sw.ENV_ROUTE}"):
        LumenConfig(scaling="none", **kwargs)


def test_mixed_error_names_what_to_drop(monkeypatch):
    monkeypatch.setenv(sw.ENV_ROUTE, "lumen")
    with pytest.raises(ValueError) as exc:
        LumenConfig(scaling="none", hf_attn_patch=False)
    assert str(exc.value).startswith(f"{sw.ENV_ROUTE}=lumen and hf_attn_patch=False")
    assert f"unset {sw.ENV_ROUTE}, or stop passing hf_attn_patch" in str(exc.value)
    with pytest.raises(ValueError) as exc:
        LumenConfig(scaling="none", sdpa_route="lumen", hf_attn_patch=True)
    assert "pass only one of sdpa_route and hf_attn_patch" in str(exc.value)


def test_explicit_route_wins_over_the_environment(hooks, monkeypatch):
    monkeypatch.setenv(sw.ENV_ROUTE, "lumen")
    cfg = LumenConfig(scaling="none", sdpa_route="torch")
    assert cfg.sdpa_route_source == sw.SOURCE_SDPA_ROUTE
    assert _outcome(hooks, sdpa_route="torch") == MAIN[EQUIVALENT["torch"]]


def test_empty_environment_value_is_unset(hooks, monkeypatch):
    monkeypatch.setenv(sw.ENV_ROUTE, " ")
    assert LumenConfig(scaling="none", hf_attn_patch=True).sdpa_route_source == (
        sw.SOURCE_LEGACY
    )
    assert _outcome(hooks) == MAIN[(None, None, None)]


@pytest.mark.parametrize("kwargs", [{}, {"sdpa_route": "torch"}])
def test_bad_environment_value_is_refused(monkeypatch, kwargs):
    monkeypatch.setenv(sw.ENV_ROUTE, "dit")
    with pytest.raises(ValueError, match=sw.ENV_ROUTE):
        LumenConfig(scaling="none", **kwargs)


@pytest.mark.parametrize("value", sw.ROUTES)
def test_environment_value_is_not_stored(monkeypatch, value):
    monkeypatch.setenv(sw.ENV_ROUTE, value)
    cfg = LumenConfig(scaling="none")
    assert (cfg.sdpa_route, cfg.hf_attn_patch) == (None, None)
    again = dataclasses.replace(cfg, lora_rank=0)
    assert again.sdpa_route_source == sw.SOURCE_ENV
    assert again._resolve().route == value


# --- Logging ---------------------------------------------------------------------------


def _lines(caplog, text):
    return [r.message for r in caplog.records if text in r.message]


@pytest.mark.parametrize(
    "combo",
    [c for c in REPRESENTABLE if c not in REFUSED_HERE and MAIN[c][0] != "error"],
)
def test_logs_are_mains(hooks, caplog, combo):
    kwargs = _kwargs(combo)
    with caplog.at_level(logging.INFO, logger="atomrl.lumen.config"):
        LumenConfig(scaling="none", **kwargs).enable(torch.nn.Identity())
    # sdpa_route (here: main's dit switches) adds its source line before the summary.
    expected = [_main_summary(combo)]
    if "sdpa_route" in kwargs:
        route = kwargs["sdpa_route"]
        expected.insert(0, f"> Lumen SDPA route: sdpa_route={route} (explicit)")
    assert [r.message for r in caplog.records] == expected


@pytest.mark.parametrize("value", sw.ROUTES)
def test_explicit_route_logs_its_source_and_mains_summary(hooks, caplog, value):
    with caplog.at_level(logging.INFO, logger="atomrl.lumen.config"):
        LumenConfig(scaling="none", sdpa_route=value).enable(torch.nn.Identity())
    assert _lines(caplog, "Lumen SDPA route") == [
        f"> Lumen SDPA route: sdpa_route={value} (explicit)"
    ]
    assert _lines(caplog, "LumenConfig enabled") == [_main_summary(EQUIVALENT[value])]


@pytest.mark.parametrize("value", sw.ROUTES)
def test_environment_logs_its_source(hooks, caplog, monkeypatch, value):
    monkeypatch.setenv(sw.ENV_ROUTE, value)
    cfg = dataclasses.replace(LumenConfig(scaling="none"), lora_rank=0)
    with caplog.at_level(logging.INFO, logger="atomrl.lumen.config"):
        cfg.enable(torch.nn.Identity())
    assert _lines(caplog, "Lumen SDPA route") == [
        f"> Lumen SDPA route: sdpa_route={value} (env {sw.ENV_ROUTE})"
    ]


# --- from_args -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "args, combo",
    [
        # DeepSpeed llama2 pretrain: parser.set_defaults(hf_attn_patch=True)
        ({"hf_attn_patch": True}, (True, None, None)),
        # DeepSpeed llama31 pretrain: set_defaults(hf_attn_patch=False); --no-hf-attn-patch
        ({"hf_attn_patch": False}, (False, None, None)),
        ({"lumen_sdpa_route": "lumen"}, (True, None, None)),
        ({"lumen_sdpa_route": "torch_efficient"}, (None, True, None)),
        ({"lumen_sdpa_route": "triton_fwd"}, (None, True, True)),
        ({"lumen_sdpa_route": ""}, (None, None, None)),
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


@pytest.mark.parametrize("on", [True, False])
def test_deepspeed_from_args_with_the_environment_is_refused(monkeypatch, on):
    # DeepSpeed's parser always sets hf_attn_patch, so it is an old-switch entry point.
    monkeypatch.setenv(sw.ENV_ROUTE, "lumen")
    with pytest.raises(ValueError, match=f"unset {sw.ENV_ROUTE}"):
        LumenConfig.from_args(types.SimpleNamespace(hf_attn_patch=on))


@pytest.mark.parametrize("on", [True, False])
def test_from_args_refuses_both_switches(on):
    with pytest.raises(ValueError, match="not both"):
        LumenConfig.from_args(
            types.SimpleNamespace(lumen_sdpa_route="lumen", hf_attn_patch=on)
        )


def test_attn_backend_is_mains():
    cfg = LumenConfig.from_args(
        types.SimpleNamespace(lumen_attn_backend="aiter_asm_fp8")
    )
    assert cfg.attn_backend == "aiter_asm_fp8"
    assert LumenConfig().attn_backend == "auto"


# --- Callers that build LumenConfig directly -------------------------------------------


def _perf_veomni_file(name):
    import pathlib

    path = (
        pathlib.Path(__file__).resolve().parents[2]
        / "lumen/examples/perf-veomni"
        / name
    )
    if not path.exists():
        pytest.skip("perf-veomni example not in this checkout")
    return path.read_text()


def test_perf_veomni_passes_its_sdpa_route_entry():
    # LUMEN_PATCH=...,sdpa_route=torch_efficient (L4) / sdpa_route=triton_fwd (L5+),
    # main's sdpa_efficient / sdpa_efficient,attn_triton_fwd; the dispatch is
    # test_routes_equal_mains_switches.
    text = _perf_veomni_file("train_dit_lumen.py")
    assert "sdpa_route=_SDPA_ROUTE," in text
    assert '"sdpa_efficient": "sdpa_route=torch_efficient"' in text
    assert '"attn_triton_fwd": "sdpa_route=triton_fwd"' in text
    assert not any(name + "=" in text for name in sw.REMOVED_FIELDS)


def _run_perf_veomni(monkeypatch, hooks, patch):
    """Import train_dit_lumen with LUMEN_PATCH=patch and build a stand-in model."""
    import importlib
    import pathlib

    here = pathlib.Path(__file__).resolve().parents[2] / "lumen/examples/perf-veomni"
    if not (here / "train_dit_lumen.py").exists():
        pytest.skip("perf-veomni example not in this checkout")

    class DiTTrainer:
        def _build_model(self):
            pass

    for name in ("veomni", "veomni.trainer"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    trainer = types.ModuleType("veomni.trainer.dit_trainer")
    trainer.DiTTrainer = DiTTrainer
    monkeypatch.setitem(sys.modules, trainer.__name__, trainer)
    hooks.stats = dict
    monkeypatch.setenv("LUMEN_PATCH", patch)
    monkeypatch.delenv("LUMEN_TIME_VAE", raising=False)
    monkeypatch.delenv("LUMEN_BATCH_HASH", raising=False)
    monkeypatch.syspath_prepend(str(here))
    monkeypatch.delitem(sys.modules, "train_dit_lumen", raising=False)
    module = importlib.import_module("train_dit_lumen")
    hooks.calls.clear()
    module._install_hook()
    model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    DiTTrainer._build_model(
        types.SimpleNamespace(base=types.SimpleNamespace(model=model))
    )
    hooks.module = module
    return tuple(hooks.calls)


@pytest.mark.parametrize(
    "patch, combo",
    [
        # ladder.sh L4 / L5 against main's sdpa_efficient / sdpa_efficient,attn_triton_fwd
        ("sdpa_route=torch_efficient", (None, True, None)),
        ("sdpa_route=triton_fwd", (None, True, True)),
        ("sdpa_route=TRITON_FWD", (None, True, True)),
        ("sdpa_route=torch", (None, None, None)),
    ],
)
def test_perf_veomni_entries_dispatch_as_mains(monkeypatch, hooks, patch, combo):
    assert _run_perf_veomni(monkeypatch, hooks, patch) == MAIN[combo][1]


@pytest.mark.parametrize(
    "patch, message",
    [
        ("sdpa_efficient", "use sdpa_route=torch_efficient"),
        ("sdpa_efficient,attn_triton_fwd", "use sdpa_route=triton_fwd"),
        ("attn_triton_fwd", "use sdpa_route=triton_fwd"),
        ("sdpa_route=torch,sdpa_route=lumen", "more than one sdpa_route= entry"),
        ("sdpa_route=flash", "is not one of"),
    ],
)
def test_perf_veomni_refuses_old_and_bad_entries(monkeypatch, hooks, patch, message):
    with pytest.raises(SystemExit, match=message):
        _run_perf_veomni(monkeypatch, hooks, patch)


@pytest.mark.parametrize(
    "patch, env, reported",
    [
        # route from LUMEN_SDPA_ROUTE with a Lumen feature entry only
        ("rmsnorm_fuse", "triton_fwd", True),
        ("sdpa_route=triton_fwd", None, True),
        ("sdpa_route=torch_efficient", None, False),
        # the entry wins over the environment
        ("sdpa_route=torch_efficient", "triton_fwd", False),
    ],
)
def test_perf_veomni_reports_the_resolved_route(
    monkeypatch, hooks, capsys, patch, env, reported
):
    rmsnorm = types.ModuleType("atomrl.lumen.ops.normalization.rmsnorm")
    rmsnorm.patch_diffusers_rmsnorm = lambda *a, **k: True
    rmsnorm.diffusers_rmsnorm_stats = dict
    normalization = types.ModuleType("atomrl.lumen.ops.normalization")
    normalization.rmsnorm = rmsnorm
    monkeypatch.setitem(sys.modules, normalization.__name__, normalization)
    monkeypatch.setitem(sys.modules, rmsnorm.__name__, rmsnorm)
    if env is not None:
        monkeypatch.setenv(sw.ENV_ROUTE, env)
    _run_perf_veomni(monkeypatch, hooks, patch)
    capsys.readouterr()
    hooks.module._report_backends()
    assert ("sdpa routing:" in capsys.readouterr().out) is reported


def test_perf_veomni_ladder_uses_sdpa_route():
    text = _perf_veomni_file("ladder.sh")
    assert "sdpa_efficient" not in text and "attn_triton_fwd" not in text
    assert "sdpa_route=torch_efficient" in text and "sdpa_route=triton_fwd" in text


@pytest.mark.parametrize("on", [True, False])
def test_spec_distill_and_qwen3_examples(hooks, on):
    # spec_distill_trainer passes bool(quantization.training.hf_attn_patch); the
    # qwen3 FSDP examples pass hf_attn_patch=args.aiter_attn (store_true).
    kwargs = {"lumen_norm": False, "lumen_linear": False, "hf_attn_patch": on}
    assert _outcome(hooks, **kwargs) == MAIN[(on, None, None)]


@pytest.mark.parametrize("on", [True, False])
def test_spec_distill_and_qwen3_with_the_environment_are_refused(monkeypatch, on):
    monkeypatch.setenv(sw.ENV_ROUTE, "torch")
    with pytest.raises(ValueError, match="not both"):
        LumenConfig(scaling="none", lumen_norm=False, hf_attn_patch=on)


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
def test_rl_route_is_mains_without_the_environment(env):
    assert sw.rl_lumen_route(env) == _main_rl_lumen_route(env)


@pytest.mark.parametrize(
    "env, lumen",
    [
        ({sw.ENV_ROUTE: "torch"}, False),
        ({sw.ENV_ROUTE: "lumen"}, True),
        ({sw.ENV_ROUTE: "torch", sw.ENV_DISABLE_HF_ATTN_PATCH: "0"}, False),
        ({sw.ENV_ROUTE: "lumen", sw.ENV_DISABLE_HF_ATTN_PATCH: "0"}, True),
    ],
)
def test_rl_route_with_the_environment(env, lumen):
    assert sw.rl_lumen_route(env) is lumen


@pytest.mark.parametrize(
    "env",
    [
        {sw.ENV_ROUTE: "lumen", sw.ENV_DISABLE_HF_ATTN_PATCH: "1"},
        {sw.ENV_ROUTE: "torch", sw.ENV_DISABLE_HF_ATTN_PATCH: "1"},
        {sw.ENV_ROUTE: "triton_fwd"},
        {sw.ENV_ROUTE: "torch_efficient"},
    ],
)
def test_rl_route_refuses(env):
    with pytest.raises(ValueError):
        sw.rl_lumen_route(env)


def test_rl_mixed_error_names_what_to_unset():
    env = {sw.ENV_ROUTE: "torch", sw.ENV_DISABLE_HF_ATTN_PATCH: "1"}
    with pytest.raises(ValueError, match="not both") as exc:
        sw.rl_lumen_route(env)
    assert f"unset {sw.ENV_DISABLE_HF_ATTN_PATCH}" in str(exc.value)
    assert f"unset {sw.ENV_ROUTE}" in str(exc.value)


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
    assert "sdpa_route" not in kwargs


RL_ROUTE_ENVS = [
    ({sw.ENV_ROUTE: "torch"}, False),
    ({sw.ENV_ROUTE: "lumen"}, True),
    ({sw.ENV_ROUTE: "torch", sw.ENV_DISABLE_HF_ATTN_PATCH: "0"}, False),
    ({sw.ENV_ROUTE: "lumen", sw.ENV_DISABLE_HF_ATTN_PATCH: "0"}, True),
]

RL_REFUSED_ENVS = [
    {sw.ENV_ROUTE: "lumen", sw.ENV_DISABLE_HF_ATTN_PATCH: "1"},
    {sw.ENV_ROUTE: "torch", sw.ENV_DISABLE_HF_ATTN_PATCH: "1"},
    {sw.ENV_ROUTE: "triton_fwd"},
    {sw.ENV_ROUTE: "torch_efficient"},
    {sw.ENV_ROUTE: "bogus"},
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


@pytest.mark.parametrize("env, lumen", RL_ROUTE_ENVS)
def test_rl_call_sites_follow_the_environment(hooks, monkeypatch, env, lumen):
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
    # LumenConfig reads LUMEN_SDPA_ROUTE itself, so it reports env as the source.
    assert "hf_attn_patch" not in kwargs and "sdpa_route" not in kwargs
    cfg = LumenConfig(scaling="none", lumen_norm=False)
    assert cfg.sdpa_route_source == sw.SOURCE_ENV
    assert (cfg._resolve().route == "lumen") is lumen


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
        with pytest.raises(ValueError, match=sw.ENV_ROUTE):
            backend.apply_lumen_optimizations(model, {"lumen_norm": True})
    assert built == []


@pytest.mark.parametrize("value", sw.RL_ROUTES)
def test_rl_environment_logs(hooks, caplog, monkeypatch, value):
    # What _apply_lumen_fp8 builds under LUMEN_SDPA_ROUTE (no hf_attn_patch).
    monkeypatch.setenv(sw.ENV_ROUTE, value)
    cfg = LumenConfig(scaling="none")
    with caplog.at_level(logging.INFO, logger="atomrl.lumen.config"):
        cfg.enable(torch.nn.Identity())
    assert _lines(caplog, "Lumen SDPA route") == [
        f"> Lumen SDPA route: sdpa_route={value} (env {sw.ENV_ROUTE})"
    ]
