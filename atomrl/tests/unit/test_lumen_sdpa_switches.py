# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""SDPA backend switches: the former spellings dispatch exactly as on main.

Runs on CPU. ``hf_patch`` is loaded on its own under a stand-in
``atomrl.lumen.ops.attention`` (the real package needs AITER); ``LumenConfig`` is
driven with recording stand-ins for the hf_patch entry points.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import inspect
import itertools
import logging
import math
import sys
import types
import warnings
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from atomrl.lumen.config import LumenConfig

from atomrl.lumen import sdpa_switches as sw

HF_PATCH = Path(__file__).parents[2] / "atomrl/lumen/ops/attention/hf_patch.py"

ENV = (
    sw.ENV_SDPA_ROUTE,
    sw.ENV_SDPA_BACKWARD,
    sw.ENV_SDPA_TRITON_FORWARD_MIN_SEQ,
    sw.ENV_ATTN_BACKEND,
    sw.ENV_ATTN_KERNEL_BACKEND,
    sw.ENV_DISABLE_HF_ATTN_PATCH,
)

# main 1eed915de, recorded with recording stand-ins for the hf_patch entry points:
# (hf_attn_patch, dit_sdpa_efficient, dit_sdpa_triton_forward), each None when not
# passed -> ((hf_attn_patch, dit_sdpa_efficient, dit_sdpa_triton_forward,
# has_any_features) after construction, hf_patch calls of enable()), or the error.
# (True, True, True) passes enable() with stand-ins; with the real hf_patch it then
# fails on main's mode lock, and here it is a defined combination (see below).
MAIN_LEGACY = {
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

# main's hf_patch._BACKEND_ALIASES, verbatim.
MAIN_SDPA_ROUTE_BACKENDS = {
    "": "auto",
    "auto": "auto",
    "csrc": "aiter_csrc",
    "aiter_csrc": "aiter_csrc",
    "opus": "aiter_opus",
    "aiter_opus": "aiter_opus",
    "triton": "aiter_triton",
    "aiter_triton": "aiter_triton",
}

# main's lumen.models.megatron._BACKEND_MAP, verbatim.
MAIN_MEGATRON_BACKENDS = {
    "auto": ("aiter_csrc", "aiter_triton_fp8"),
    "triton": ("aiter_triton", "aiter_triton_fp8"),
    "csrc": ("aiter_csrc", "aiter_csrc_fp8"),
    "asm": ("aiter_csrc", "aiter_asm_fp8"),
    "opus": ("aiter_opus", "aiter_triton_fp8"),
}

# LUMEN_ATTN_BACKEND values the launch scripts on main export or pass on.
SCRIPT_ATTN_BACKENDS = (
    "auto",  # examples/DAPO/run_dapo.sh
    "csrc",  # lumen/examples/llama2, qwen3-30b-a3b
    "aiter_csrc",  # lumen/examples/llama31
    "aiter_asm_fp8",  # lumen/examples/llama2, llama31 (MI355X)
    "aiter_triton_fp8",  # lumen/examples/llama2/run_finetune.sh
    "aiter_csrc_fp8",  # lumen/examples/llama2/run_finetune.sh
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def hooks(monkeypatch):
    """Recording stand-ins for the hf_patch entry points ``LumenConfig.enable`` calls."""
    calls = []
    stub = types.ModuleType("atomrl.lumen.ops.attention.hf_patch")
    stub.min_seq = []

    def install_triton_forward(min_seq=1024):
        calls.append("install_triton_forward")
        stub.min_seq.append(min_seq)

    stub.patch_sdpa = lambda: calls.append("patch_sdpa")
    stub.prefer_efficient_backend = lambda: calls.append("prefer_efficient_backend")
    stub.install_triton_forward = install_triton_forward
    pkg = types.ModuleType("atomrl.lumen.ops.attention")
    pkg.hf_patch = stub
    monkeypatch.setitem(sys.modules, "atomrl.lumen.ops.attention", pkg)
    monkeypatch.setitem(sys.modules, "atomrl.lumen.ops.attention.hf_patch", stub)
    # The quantization config imports AITER; these tests never quantize.
    monkeypatch.setattr(
        LumenConfig,
        "quant_config",
        property(lambda self: types.SimpleNamespace(is_quantized=False)),
    )
    stub.calls = calls
    return stub


def _enable(**kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        cfg = LumenConfig(scaling="none", **kwargs)
    attrs = (
        cfg.hf_attn_patch,
        cfg.dit_sdpa_efficient,
        cfg.dit_sdpa_triton_forward,
        cfg.has_any_features,
    )
    cfg.enable(torch.nn.Identity())
    return cfg, attrs


def _legacy_kwargs(h, e, t):
    names = ("hf_attn_patch", "dit_sdpa_efficient", "dit_sdpa_triton_forward")
    return {n: v for n, v in zip(names, (h, e, t)) if v is not None}


def _new_kwargs(h, e, t):
    kwargs = {}
    if h is not None:
        kwargs["sdpa_route"] = "lumen" if h else "none"
    if e is not None:
        kwargs["sdpa_backward"] = "efficient" if e else "default"
    if t is not None:
        kwargs["sdpa_triton_forward_min_seq"] = 1024 if t else 0
    return kwargs


def _outcome(hooks, kwargs):
    hooks.calls.clear()
    try:
        _, attrs = _enable(**kwargs)
    except ValueError:
        return ("error", "ValueError")
    return (attrs, tuple(hooks.calls))


# --- LumenConfig: the former fields against main -------------------------------------


@pytest.mark.parametrize("combo", list(MAIN_LEGACY))
def test_former_fields_enable_the_same_routes_as_main(hooks, combo):
    assert _outcome(hooks, _legacy_kwargs(*combo)) == MAIN_LEGACY[combo]


@pytest.mark.parametrize("combo", list(MAIN_LEGACY))
def test_new_fields_enable_the_same_routes_as_the_former(hooks, combo):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert _outcome(hooks, _new_kwargs(*combo)) == MAIN_LEGACY[combo]


def test_former_triton_forward_keeps_its_1024_threshold(hooks):
    _enable(dit_sdpa_efficient=True, dit_sdpa_triton_forward=True)
    _enable(sdpa_backward="efficient", sdpa_triton_forward_min_seq=2048)
    assert hooks.min_seq == [1024, 2048]


@pytest.mark.parametrize(
    "kwargs, field",
    [
        ({"hf_attn_patch": True}, "sdpa_route"),
        ({"hf_attn_patch": False}, "sdpa_route"),
        ({"dit_sdpa_efficient": True}, "sdpa_backward"),
        ({"dit_sdpa_triton_forward": False}, "sdpa_triton_forward_min_seq"),
    ],
)
def test_former_fields_warn(kwargs, field):
    with pytest.warns(DeprecationWarning, match=field):
        LumenConfig(scaling="none", **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sdpa_route": "lumen", "hf_attn_patch": False},
        {"sdpa_route": "none", "hf_attn_patch": True},
        {"sdpa_backward": "efficient", "dit_sdpa_efficient": False},
        {"sdpa_backward": "default", "dit_sdpa_efficient": True},
        {"sdpa_triton_forward_min_seq": 1024, "dit_sdpa_triton_forward": False},
        {"sdpa_triton_forward_min_seq": 0, "dit_sdpa_triton_forward": True},
        {"sdpa_route": "dit"},
        {"sdpa_backward": "flash"},
        {"sdpa_triton_forward_min_seq": -1},
        {"attn_backend": "cudnn"},
    ],
)
def test_conflicting_or_unknown_values_are_refused(kwargs):
    with pytest.raises(ValueError):
        LumenConfig(scaling="none", **kwargs)


def test_former_fields_read_as_the_equivalent_booleans():
    cfg = LumenConfig(
        scaling="none",
        sdpa_route="lumen",
        sdpa_backward="efficient",
        sdpa_triton_forward_min_seq=4096,
    )
    assert (cfg.hf_attn_patch, cfg.dit_sdpa_efficient, cfg.dit_sdpa_triton_forward) == (
        True,
        True,
        True,
    )


def test_replace_and_asdict_round_trip_without_warnings():
    cfg = LumenConfig(scaling="none", sdpa_route="lumen", sdpa_backward="efficient")
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        again = dataclasses.replace(cfg, lora_rank=0)
    assert again.sdpa_route == "lumen" and again.sdpa_backward == "efficient"
    assert dataclasses.asdict(again)["hf_attn_patch"] is True


def test_former_fields_stay_constructor_parameters():
    # spec_distill_trainer passes hf_attn_patch only if LumenConfig takes it.
    params = inspect.signature(LumenConfig.__init__).parameters
    for name in ("hf_attn_patch", "dit_sdpa_efficient", "dit_sdpa_triton_forward"):
        assert name in params


# --- Precedence: explicit > environment > default -------------------------------------


@pytest.mark.parametrize(
    "env, kwargs, expected",
    [
        ({}, {}, ("none", "default", 0)),
        ({sw.ENV_SDPA_ROUTE: "lumen"}, {}, ("lumen", "default", 0)),
        ({sw.ENV_SDPA_ROUTE: "lumen"}, {"sdpa_route": "none"}, ("none", "default", 0)),
        (
            {sw.ENV_SDPA_ROUTE: "lumen"},
            {"hf_attn_patch": False},
            ("none", "default", 0),
        ),
        ({sw.ENV_SDPA_BACKWARD: "efficient"}, {}, ("none", "efficient", 0)),
        (
            {sw.ENV_SDPA_BACKWARD: "efficient"},
            {"dit_sdpa_efficient": False},
            ("none", "default", 0),
        ),
        ({sw.ENV_SDPA_TRITON_FORWARD_MIN_SEQ: "2048"}, {}, ("none", "default", 2048)),
        (
            {sw.ENV_SDPA_TRITON_FORWARD_MIN_SEQ: "2048"},
            {"sdpa_triton_forward_min_seq": 0},
            ("none", "default", 0),
        ),
    ],
)
def test_precedence(monkeypatch, env, kwargs, expected):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        cfg = LumenConfig(scaling="none", **kwargs)
    assert (
        cfg.sdpa_route,
        cfg.sdpa_backward,
        cfg.sdpa_triton_forward_min_seq,
    ) == expected


@pytest.mark.parametrize(
    "name, value",
    [
        (sw.ENV_SDPA_ROUTE, "dit"),
        (sw.ENV_SDPA_BACKWARD, "flash"),
        (sw.ENV_SDPA_TRITON_FORWARD_MIN_SEQ, "long"),
        (sw.ENV_ATTN_BACKEND, "cudnn"),
    ],
)
def test_bad_environment_values_are_refused(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        LumenConfig(scaling="none")


def test_unset_environment_matches_main_defaults():
    cfg = LumenConfig(scaling="none")
    assert (cfg.sdpa_route, cfg.sdpa_backward, cfg.attn_backend) == (
        "none",
        "default",
        "auto",
    )


# --- attn_backend ----------------------------------------------------------------------


def test_backend_tables_are_mains():
    assert sw.SDPA_ROUTE_BACKENDS == MAIN_SDPA_ROUTE_BACKENDS
    assert sw.ATTN_BACKEND_KERNELS == MAIN_MEGATRON_BACKENDS


@pytest.mark.parametrize("value", SCRIPT_ATTN_BACKENDS)
def test_script_backend_names_are_accepted(monkeypatch, value):
    assert LumenConfig(scaling="none", attn_backend=value).attn_backend == value
    monkeypatch.setenv(sw.ENV_ATTN_BACKEND, value)
    assert LumenConfig(scaling="none").attn_backend == value


def test_every_megatron_kernel_is_a_backend_name():
    for pair in MAIN_MEGATRON_BACKENDS.values():
        for kernel in pair:
            assert kernel in sw.ATTN_BACKEND_NAMES


def test_explicit_backend_wins_over_the_environment(monkeypatch):
    monkeypatch.setenv(sw.ENV_ATTN_BACKEND, "csrc")
    assert LumenConfig(scaling="none", attn_backend="opus").attn_backend == "opus"


def test_kernel_probe_order_reads_as_on_main(monkeypatch):
    assert sw.attn_kernel_backend() == "auto"
    monkeypatch.setenv(sw.ENV_ATTN_KERNEL_BACKEND, "triton")
    assert sw.attn_kernel_backend() == "triton"


# --- from_args: Megatron, FSDP and DeepSpeed launchers ---------------------------------


@pytest.mark.parametrize(
    "args, expected",
    [
        # DeepSpeed llama2 pretrain: parser.set_defaults(hf_attn_patch=True)
        ({"hf_attn_patch": True}, ("lumen", "default", 0, "auto")),
        # DeepSpeed llama31 pretrain: hf_attn_patch=False
        ({"hf_attn_patch": False}, ("none", "default", 0, "auto")),
        # Megatron after resolve_attn_backend rewrites args.lumen_attn_backend
        (
            {"lumen_attn_backend": "aiter_asm_fp8"},
            ("none", "default", 0, "aiter_asm_fp8"),
        ),
        ({"lumen_attn_backend": "auto"}, ("none", "default", 0, "auto")),
        # FSDP parsers have none of these attributes
        ({}, ("none", "default", 0, "auto")),
        (
            {"lumen_dit_sdpa_efficient": True, "lumen_dit_sdpa_triton_forward": True},
            ("none", "efficient", 1024, "auto"),
        ),
        (
            {
                "lumen_sdpa_route": "lumen",
                "lumen_sdpa_backward": "efficient",
                "lumen_sdpa_triton_forward_min_seq": 4096,
            },
            ("lumen", "efficient", 4096, "auto"),
        ),
    ],
)
def test_from_args(args, expected):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        cfg = LumenConfig.from_args(types.SimpleNamespace(**args))
    assert (
        cfg.sdpa_route,
        cfg.sdpa_backward,
        cfg.sdpa_triton_forward_min_seq,
        cfg.attn_backend,
    ) == expected


def test_from_args_refuses_conflicting_spellings():
    args = types.SimpleNamespace(lumen_sdpa_route="none", hf_attn_patch=True)
    with pytest.raises(ValueError):
        LumenConfig.from_args(args)


# --- Callers that build LumenConfig directly -------------------------------------------


@pytest.mark.parametrize(
    "patches, calls",
    [
        # lumen/examples/perf-veomni/ladder.sh rungs; train_dit_lumen.py maps the
        # entries to dit_sdpa_efficient / dit_sdpa_triton_forward.
        ((), ()),
        (("sdpa_efficient",), ("prefer_efficient_backend",)),
        (
            ("sdpa_efficient", "attn_triton_fwd"),
            ("prefer_efficient_backend", "install_triton_forward"),
        ),
    ],
)
def test_perf_veomni_entries(hooks, patches, calls):
    hooks.calls.clear()
    _enable(
        dit_sdpa_efficient="sdpa_efficient" in patches,
        dit_sdpa_triton_forward="attn_triton_fwd" in patches,
    )
    assert tuple(hooks.calls) == calls


def test_perf_veomni_triton_entry_alone_is_refused_as_on_main(hooks):
    with pytest.raises(ValueError):
        _enable(dit_sdpa_efficient=False, dit_sdpa_triton_forward=True)


@pytest.mark.parametrize("hf_attn_patch", [True, False])
def test_spec_distill_draft_model(hooks, hf_attn_patch):
    # trainer/spec_distill_trainer.py: SDDD YAML quantization.training.hf_attn_patch
    hooks.calls.clear()
    _enable(lumen_norm=False, lumen_linear=False, hf_attn_patch=hf_attn_patch)
    assert tuple(hooks.calls) == (("patch_sdpa",) if hf_attn_patch else ())


def test_startup_line_names_each_switch_and_its_source(hooks, monkeypatch, caplog):
    monkeypatch.setenv(sw.ENV_ATTN_BACKEND, "csrc")
    with caplog.at_level(logging.INFO, logger="atomrl.lumen.config"):
        _enable(hf_attn_patch=True)
    line = next(r.message for r in caplog.records if "Lumen SDPA:" in r.message)
    assert "sdpa_route=lumen (hf_attn_patch)" in line
    assert "sdpa_backward=default (default)" in line
    assert "sdpa_triton_forward_min_seq=0 (default)" in line
    assert f"attn_backend=csrc (env {sw.ENV_ATTN_BACKEND})" in line


# --- AtomRL's FSDP engine --------------------------------------------------------------


def _main_rl_lumen_route(env):
    # main: hf_attn_patch = os.environ.get("LUMEN_DISABLE_HF_ATTN_PATCH", "0") != "1",
    # and the model-load patch runs unless that variable is "1".
    return env.get(sw.ENV_DISABLE_HF_ATTN_PATCH, "0") != "1"


RL_ENVS = [
    {},
    {sw.ENV_DISABLE_HF_ATTN_PATCH: "1"},
    {sw.ENV_DISABLE_HF_ATTN_PATCH: "0"},
    {sw.ENV_DISABLE_HF_ATTN_PATCH: ""},
    {sw.ENV_DISABLE_HF_ATTN_PATCH: "true"},
]


@pytest.mark.parametrize("env", RL_ENVS)
def test_rl_route_matches_main(env):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        route = sw.rl_sdpa_route(env)
    assert (route == "lumen") == _main_rl_lumen_route(env)


@pytest.mark.parametrize(
    "env, expected",
    [
        ({sw.ENV_SDPA_ROUTE: "none"}, "none"),
        ({sw.ENV_SDPA_ROUTE: "lumen"}, "lumen"),
        ({sw.ENV_SDPA_ROUTE: "none", sw.ENV_DISABLE_HF_ATTN_PATCH: "1"}, "none"),
        ({sw.ENV_SDPA_ROUTE: "lumen", sw.ENV_DISABLE_HF_ATTN_PATCH: "0"}, "lumen"),
    ],
)
def test_rl_route_new_variable(env, expected):
    assert sw.rl_sdpa_route(env) == expected


@pytest.mark.parametrize(
    "env",
    [
        {sw.ENV_SDPA_ROUTE: "lumen", sw.ENV_DISABLE_HF_ATTN_PATCH: "1"},
        {sw.ENV_SDPA_ROUTE: "none", sw.ENV_DISABLE_HF_ATTN_PATCH: "0"},
        {sw.ENV_SDPA_ROUTE: "dit"},
    ],
)
def test_rl_route_refuses_conflicts(env):
    with pytest.raises(ValueError):
        sw.rl_sdpa_route(env)


def test_rl_former_variable_warns():
    with pytest.warns(DeprecationWarning, match=sw.ENV_SDPA_ROUTE):
        sw.rl_sdpa_route({sw.ENV_DISABLE_HF_ATTN_PATCH: "1"})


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
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        with pytest.raises(_StopLoading):
            fsdp_backend._load_hf_model("unused")
    assert bool(patched) == _main_rl_lumen_route(env)


@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("env", RL_ENVS)
def test_rl_lumen_config_route_matches_main(monkeypatch, env, fp8):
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
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        fsdp_backend._apply_lumen_fp8(
            torch.nn.Linear(2, 2), {"lumen_norm": True, "fp8": fp8}
        )
    (kwargs,) = built
    assert "hf_attn_patch" not in kwargs and "attn_backend" not in kwargs
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        hf_attn_patch = LumenConfig(sdpa_route=kwargs["sdpa_route"]).hf_attn_patch
    assert hf_attn_patch == _main_rl_lumen_route(env)


# --- hf_patch: one SDPA entry, per-call dispatch --------------------------------------


class _Shape:
    """Duck-typed tensor: what the dispatch reads, without CUDA."""

    def __init__(self, *, b=1, h=4, s=1024, d=128, dtype=torch.bfloat16, cuda=True):
        self.shape = (b, h, s, d)
        self.dtype = dtype
        self.is_cuda = cuda

    def dim(self):
        return len(self.shape)


def _main_dit_eligible(q, k, v, attn_mask, dropout_p, is_causal, enable_gqa, min_seq):
    # main's hf_patch._dit_eligible, verbatim except for the threshold argument.
    return (
        attn_mask is None
        and dropout_p == 0.0
        and not is_causal
        and not enable_gqa
        and q.dim() == 4
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.shape[-1] == k.shape[-1] == v.shape[-1] == 128
        and q.shape[1] == k.shape[1] == v.shape[1]
        and q.shape[2] >= min_seq
        and q.is_cuda
    )


def _main_dispatch(mode, min_seq, call):
    # main: one mode at a time; "lumen" takes every call, "dit" the eligible ones.
    if mode == "lumen":
        return "lumen"
    if mode == "dit" and _main_dit_eligible(*call, min_seq):
        return "triton"
    return "stock"


def _calls():
    for mask, dropout, causal, gqa, dtype, d, kv_heads, s, cuda in itertools.product(
        (None, "mask"),
        (0.0, 0.1),
        (False, True),
        (False, True),
        (torch.bfloat16, torch.float16, torch.float32),
        (128, 64),
        (4, 2),
        (8, 1023, 1024, 2048, 4096),
        (True, False),
    ):
        q = _Shape(s=s, d=d, dtype=dtype, cuda=cuda)
        k = v = _Shape(h=kv_heads, s=s, d=d, dtype=dtype, cuda=cuda)
        yield (q, k, v, mask, dropout, causal, gqa)


@pytest.fixture
def hf_patch(monkeypatch):
    """hf_patch loaded on its own, with a stand-in Lumen attention and Triton forward."""
    seen = []
    torch_sdpa = F.scaled_dot_product_attention

    def attention(q, k, v, **kwargs):
        seen.append(("lumen", kwargs))
        out = torch_sdpa(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=kwargs["bias"],
            dropout_p=kwargs["dropout_p"],
            is_causal=kwargs["causal"],
            scale=kwargs["softmax_scale"],
        )
        return out.transpose(1, 2) * 2

    def flash_attn_func(q, k, v, **kwargs):
        seen.append(("triton", kwargs))
        out = torch_sdpa(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            scale=kwargs["softmax_scale"],
        ).transpose(1, 2)
        return out * 3, torch.zeros(1)

    pkg = types.ModuleType("atomrl.lumen.ops.attention")
    pkg.attention = attention
    monkeypatch.setitem(sys.modules, pkg.__name__, pkg)
    for name in (
        "aiter",
        "aiter.ops",
        "aiter.ops.triton",
        "aiter.ops.triton.attention",
    ):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    mha = types.ModuleType("aiter.ops.triton.attention.mha")
    mha.flash_attn_func = flash_attn_func
    monkeypatch.setitem(sys.modules, mha.__name__, mha)
    spec = importlib.util.spec_from_file_location(f"{pkg.__name__}.hf_patch", HF_PATCH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, spec.name, module)
    module.seen = seen
    module.torch_sdpa = torch_sdpa
    yield module
    module.uninstall_sdpa_patch()
    F.scaled_dot_product_attention = torch_sdpa


@pytest.mark.parametrize(
    "mode, min_seq",
    [(None, 1024), ("lumen", 1024), ("dit", 1024), ("dit", 2048)],
)
def test_dispatch_matches_main_modes(hf_patch, mode, min_seq):
    if mode == "lumen":
        hf_patch.patch_sdpa()
    elif mode == "dit":
        hf_patch.install_triton_forward(min_seq)
    for call in _calls():
        assert hf_patch.dispatch_decision(*call) == _main_dispatch(mode, min_seq, call)


def test_both_routes_dispatch_triton_first_then_lumen(hf_patch):
    # Refused by main's mode lock; defined now.
    hf_patch.patch_sdpa()
    hf_patch.install_triton_forward(1024)
    for call in _calls():
        expected = "triton" if _main_dit_eligible(*call, 1024) else "lumen"
        assert hf_patch.dispatch_decision(*call) == expected


def test_install_is_idempotent_and_keeps_later_wrappers(hf_patch):
    hf_patch.patch_sdpa()
    entry = F.scaled_dot_product_attention
    assert entry is hf_patch.lumen_sdpa
    hf_patch.patch_hf_sdpa()
    hf_patch.install_triton_forward()
    assert F.scaled_dot_product_attention is entry


def test_uninstall_restores_pytorch(hf_patch):
    hf_patch.install_triton_forward()
    hf_patch.uninstall_triton_forward()
    assert F.scaled_dot_product_attention is hf_patch.torch_sdpa
    hf_patch.patch_sdpa()
    hf_patch.uninstall_triton_forward()  # main: a no-op in lumen mode
    assert F.scaled_dot_product_attention is hf_patch.lumen_sdpa
    hf_patch.uninstall_sdpa_patch()
    assert F.scaled_dot_product_attention is hf_patch.torch_sdpa


def test_lumen_route_backend_names_are_mains(hf_patch, monkeypatch):
    for raw, backend in MAIN_SDPA_ROUTE_BACKENDS.items():
        monkeypatch.setenv(sw.ENV_ATTN_BACKEND, raw)
        assert hf_patch._resolve_backend() == backend
    for raw in ("aiter_asm_fp8", "asm", "cudnn"):
        monkeypatch.setenv(sw.ENV_ATTN_BACKEND, raw)
        with pytest.raises(ValueError):
            hf_patch._resolve_backend()


def _qkv(s=16, d=8, dtype=torch.float32):
    torch.manual_seed(0)
    return tuple(torch.randn(2, 3, s, d, dtype=dtype) for _ in range(3))


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"is_causal": True},
        {"scale": 0.3},
        {"attn_mask": torch.randn(16, 16)},
        {"enable_gqa": True},
    ],
)
def test_lumen_route_output_is_bit_identical_to_mains(hf_patch, kwargs):
    q, k, v = _qkv()
    hf_patch.patch_sdpa()
    got = F.scaled_dot_product_attention(q, k, v, **kwargs)
    # main's _lumen_sdpa: transpose in, Lumen attention, transpose out; enable_gqa dropped.
    want = (
        sys.modules["atomrl.lumen.ops.attention"]
        .attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            dropout_p=0.0,
            softmax_scale=kwargs.get("scale"),
            causal=kwargs.get("is_causal", False),
            bias=kwargs.get("attn_mask"),
            backend_type="auto",
        )
        .transpose(1, 2)
    )
    assert torch.equal(got, want)
    assert hf_patch.get_sdpa_patch_calls() == 1


@pytest.mark.parametrize("kwargs", [{}, {"is_causal": True}, {"scale": 0.3}])
def test_stock_path_is_bit_identical_to_pytorch(hf_patch, kwargs):
    q, k, v = _qkv()
    hf_patch.install_triton_forward()
    stock = hf_patch.stats()["stock"]
    got = F.scaled_dot_product_attention(
        q, k, v, **kwargs
    )  # CPU: never the Triton path
    assert torch.equal(got, hf_patch.torch_sdpa(q, k, v, **kwargs))
    assert hf_patch.stats()["stock"] == stock + 1


@pytest.mark.parametrize("scale", [None, 0.3])
def test_triton_path_runs_mains_forward_without_grad(hf_patch, monkeypatch, scale):
    q, k, v = _qkv(s=1024, d=128, dtype=torch.bfloat16)
    hf_patch.install_triton_forward()
    # CPU tensors never qualify; drop only the CUDA test to reach the Triton forward.
    monkeypatch.setattr(
        hf_patch,
        "_dit_eligible",
        lambda q, k, v, *a: _main_dit_eligible(
            _Shape(h=q.shape[1], s=q.shape[2], d=q.shape[3], dtype=q.dtype),
            k,
            v,
            *a,
            1024,
        ),
    )
    routed = hf_patch.stats()["routed"]
    with torch.no_grad():
        got = F.scaled_dot_product_attention(q, k, v, scale=scale)
    softmax_scale = scale if scale is not None else 1.0 / math.sqrt(128)
    want = hf_patch._triton_forward(q, k, v, softmax_scale)[0]
    assert torch.equal(got, want)
    assert hf_patch.stats()["routed"] == routed + 1
    assert hf_patch.seen[-1] == (
        "triton",
        {
            "dropout_p": 0.0,
            "softmax_scale": softmax_scale,
            "causal": False,
            "return_lse": True,
            "backend": "triton",
        },
    )
