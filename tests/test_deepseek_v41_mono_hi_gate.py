# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``ATOM_DSV41_MONO_HI`` (``mono/hi_gate.py``): "0" (the default) is off, with one info line; "1" serves exactly the
supported deployment and refuses every other loudly. The decision reads the configuration, the environment and the
device properties only: no hi module is imported.

The configuration is ATOM's own ``Config`` of the served command line (serve_v41.sh's arguments, the InferenceX
recipe at TP4, and the same at TP2 and TP8), built the way ``LLMEngine`` builds it, so the gate sees every value ATOM
settles on (its overrides included: V4.1's 128-token KV page whatever ``--block-size`` asks); each refusal case changes
one of those fields.

What only the loaded model shows is refused at install (``hi_dispatch.install_hi``): every rank's check agreed over
the TP group before anything is built, so one rank refusing turns the hi path off on every rank.
"""

import argparse
import copy
import logging
import re
import sys
from dataclasses import fields
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from aiter_stub import atom_without_aiter

from atom.models.deepseek_v41.mono import hi_gate
from atom.mono.runtime.consensus import MonoUnsupported
from atom.utils import envs

FIXTURES = Path(__file__).parent / "models" / "deepseek_v41" / "fixtures"
# a runner's staging buffers as ATOM's mono install reads them
_STAGED = {
    "outputs": None,
    "temperatures": SimpleNamespace(gpu=None),
    "top_ps": SimpleNamespace(gpu=None),
    "input_ids": SimpleNamespace(gpu=None),
}
# a metadata builder whose runner stages them
BUILDER = SimpleNamespace(model_runner=SimpleNamespace(forward_vars=_STAGED))
# serve_v41.sh's ATOM arguments (the InferenceX dsv41flash recipe at TP4) but the model path and the server's own
CAPTURE = "[" + ",".join(map(str, [*range(1, 33), 48, 64, 128])) + "]"
SERVED_ARGS = (
    "--trust-remote-code --tensor-parallel-size 4 --kv_cache_dtype bf16 --index-cache-dtype fp4 "
    "--gpu-memory-utilization 0.9 --max-num-seqs 128 --max-num-batched-tokens 16384 --attn-prefill-chunk-size 16384 "
    "--enable_prefix_caching --block-size 16 --state-checkpoint-interval-tokens 8192 --level 3 --cudagraph-mode FULL "
    f"--cudagraph-capture-sizes {CAPTURE} --method dspark --num-speculative-tokens 5"
)
# the same recipe at TP2 (the InferenceX dsv41flash TP2 point)
SERVED_ARGS_TP2 = SERVED_ARGS.replace(
    "--tensor-parallel-size 4", "--tensor-parallel-size 2"
)
# ... and at TP8 (one MI355X node)
SERVED_ARGS_TP8 = SERVED_ARGS.replace(
    "--tensor-parallel-size 4", "--tensor-parallel-size 8"
)


def _atom_config(args: str = SERVED_ARGS):
    """ATOM's ``Config`` of a server command line over the V4.1-Flash fixture: ``EngineArgs`` parsed as the server
    parses it, then ``Config`` built from its engine kwargs as ``LLMEngine`` builds it (every override applied).
    """
    with atom_without_aiter() as load:
        config = load("atom.config")
        arg_utils = load("atom.model_engine.arg_utils")
        parser = argparse.ArgumentParser()
        arg_utils.EngineArgs.add_cli_args(parser)
        ns, _ = parser.parse_known_args(["--model", str(FIXTURES), *args.split()])
        engine = arg_utils.EngineArgs.from_cli_args(ns)
        names = {f.name for f in fields(config.Config)}
        kwargs = engine._get_engine_kwargs()
        return config.Config(
            engine.model, **{k: v for k, v in kwargs.items() if k in names}
        )


@pytest.fixture(scope="module")
def served():
    return _atom_config()


@pytest.fixture(scope="module")
def served_tp2():
    return _atom_config(SERVED_ARGS_TP2)


@pytest.fixture(scope="module")
def served_tp8():
    return _atom_config(SERVED_ARGS_TP8)


@pytest.fixture(autouse=True)
def fresh_log_once(monkeypatch):
    """Each test sees its own lines: ``log_once`` logs a line once a process."""
    monkeypatch.setattr(hi_gate, "_LOGGED", set())


def _config(served, **over):
    """``served`` (ATOM's ``Config`` of the served command line) with ``over`` changed (``hf``: hf_config fields)."""
    cfg = copy.copy(served)
    hf = over.pop("hf", None)
    if hf:
        cfg.hf_config = copy.copy(served.hf_config)
        for k, v in hf.items():
            setattr(cfg.hf_config, k, v)
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


def _drafter(lossless=None):
    return SimpleNamespace(
        model=SimpleNamespace(block_backbone=None), lossless=lossless
    )


def _builder(uva=True, overlap=True, engram=True):
    if not engram:
        return SimpleNamespace(engram=None)
    host = SimpleNamespace(uva=uva, overlap=object() if overlap else None)
    return SimpleNamespace(engram=SimpleNamespace(host=host))


@pytest.fixture
def mi355x(monkeypatch):
    """A whole MI355X, FlyDSL installed, the defaults' environment."""
    monkeypatch.setattr(hi_gate, "_device", lambda: ("gfx950", 256))
    monkeypatch.setattr(
        hi_gate.importlib.util,
        "find_spec",
        lambda name: object() if name == "flydsl" else None,
    )
    monkeypatch.delenv("ATOM_DSV41_MONO_HI", raising=False)


@pytest.fixture
def hi_on(mi355x, monkeypatch):
    """``mi355x`` with the hi path asked for (``ATOM_DSV41_MONO_HI=1``)."""
    monkeypatch.setenv("ATOM_DSV41_MONO_HI", "1")


def test_the_default_is_off(mi355x, served, caplog):
    """Off unless asked for: even the deployment the hi path serves keeps ATOM's mono path."""
    assert envs.ATOM_DSV41_MONO_HI == "0" and hi_gate.mode() == "0"
    assert hi_gate.refusal(served, _drafter(), _builder(), 0) == ""
    with caplog.at_level(logging.INFO, logger="atom"):
        assert not hi_gate.decide(served, _drafter(), _builder(), 0)
    assert [r.getMessage() for r in caplog.records] == [
        "V4.1 mono hi off: ATOM_DSV41_MONO_HI=0"
    ]


def test_on_serves_the_served_command_line(hi_on, served, caplog):
    before = set(sys.modules)
    with caplog.at_level(logging.INFO, logger="atom"):
        assert hi_gate.decide(served, _drafter(), _builder(), 0) is True
    assert not caplog.records
    # deciding imports nothing of the hi path
    assert not [m for m in set(sys.modules) - before if ".mono.hi" in m]


def test_on_serves_the_served_command_line_at_tp2(hi_on, served_tp2, caplog):
    """The same recipe at ``--tensor-parallel-size 2``: served (32 heads, 1152-wide expert slices and 64,640 vocab rows
    a rank: the package's TP2 programs), nothing of the hi path imported to decide it.
    """
    assert served_tp2.tensor_parallel_size == 2 and 2 in hi_gate.SERVED_TPS
    before = set(sys.modules)
    with caplog.at_level(logging.INFO, logger="atom"):
        assert hi_gate.decide(served_tp2, _drafter(), _builder(), 0) is True
    assert not caplog.records
    assert not [m for m in set(sys.modules) - before if ".mono.hi" in m]


def test_on_serves_the_served_command_line_at_tp8(hi_on, served_tp8, caplog):
    """The same recipe at ``--tensor-parallel-size 8``: served (8 heads, 288-wide expert slices and 16,160 vocab rows a
    rank: the package's TP8 programs), nothing of the hi path imported to decide it.
    """
    assert served_tp8.tensor_parallel_size == 8 and 8 in hi_gate.SERVED_TPS
    before = set(sys.modules)
    with caplog.at_level(logging.INFO, logger="atom"):
        assert hi_gate.decide(served_tp8, _drafter(), _builder(), 0) is True
    assert not caplog.records
    assert not [m for m in set(sys.modules) - before if ".mono.hi" in m]


@pytest.mark.parametrize("tp", [1, 3, 16])
def test_only_the_served_tp_sizes_are_served(mi355x, served, tp):
    """TP2, TP4 and TP8 (``SERVED_TPS``); any other size is refused."""
    assert hi_gate.SERVED_TPS == (2, 4, 8)
    cfg = _config(served, tensor_parallel_size=tp)
    assert hi_gate.refusal(cfg, _drafter(), _builder(), 0) == (
        f"TP{tp} (the hi path serves TP2 / TP4 / TP8)"
    )


@pytest.mark.parametrize("tp", [2, 4, 8])
def test_the_gate_reads_the_values_atom_settled_on(served, served_tp2, served_tp8, tp):
    """Every configuration field the gate reads, as ATOM's ``Config`` holds it for the served command line: the value
    the hook and ATOM's cache use (``--block-size 16`` becomes V4.1's 128-token page), at every served TP size.
    """
    served = {2: served_tp2, 4: served, 8: served_tp8}[tp]
    assert served.kv_cache_block_size == hi_gate.BLOCK_SIZE == 128
    assert (
        served.tensor_parallel_size,
        served.kv_cache_dtype,
        served.index_cache_dtype,
    ) == (tp, "bf16", "fp4")
    assert {
        k: getattr(served.hf_config, k) for k in hi_gate.GEOMETRY
    } == hi_gate.GEOMETRY
    spec = served.speculative_config
    assert (
        spec.method,
        spec.num_speculative_tokens,
        served.hf_config.dspark_block_size,
    ) == ("dspark", 5, 5)
    assert served.max_model_len <= hi_gate.MAX_CTX and not served.kv_transfer_config


@pytest.mark.parametrize("block", [1, 16, 64, 256])
def test_any_block_size_flag_takes_atoms_v41_page(mi355x, block):
    """ATOM lays V4.1's KV out in 128-token pages whatever ``--block-size`` asks: served either way."""
    cfg = _atom_config(SERVED_ARGS.replace("--block-size 16", f"--block-size {block}"))
    assert cfg.kv_cache_block_size == 128
    assert hi_gate.refusal(cfg, _drafter(), _builder(), 0) == ""


UNSUPPORTED = {
    "TP1": ({"tensor_parallel_size": 1}, {}, "TP1"),
    "TP16": ({"tensor_parallel_size": 16}, {}, "TP16"),
    "DP attention": ({}, {"dp_ranks": 2}, "DP attention"),
    "fp8 KV": ({"kv_cache_dtype": "fp8"}, {}, "kv_cache_dtype fp8"),
    "fp8 index cache": ({"index_cache_dtype": "fp8"}, {}, "index-cache-dtype fp8"),
    "gfx1250's FP4 index layout": (
        {"index_cache_layout": "natural"},
        {},
        "FP4 index cache layout natural",
    ),
    "another KV page": (
        {"kv_cache_block_size": 256},
        {},
        "KV cache pages of 256 tokens",
    ),
    "no MTP": ({"speculative_config": None}, {"drafter": None}, "no DSpark draft"),
    "another drafter": (
        {
            "speculative_config": SimpleNamespace(
                method="eagle3", num_speculative_tokens=3
            )
        },
        {},
        "no DSpark draft",
    ),
    "DSpark without the block draft": (
        {},
        {"drafter": SimpleNamespace(model=object())},
        "block draft",
    ),
    "3 drafts": (
        {
            "speculative_config": SimpleNamespace(
                method="dspark", num_speculative_tokens=3
            )
        },
        {},
        "3 speculative tokens",
    ),
    "other geometry": ({"hf": {"hidden_size": 7168}}, {}, "geometry"),
    "context past the bucket": ({"max_model_len": 2 * 1048576}, {}, "context bucket"),
    "P/D": ({"kv_transfer_config": {"kv_role": "kv_consumer"}}, {}, "KV transfer"),
    "no metadata builder": ({}, {"builder": None}, "metadata builder"),
    "no Engram": ({}, {"builder": _builder(engram=False)}, "Engram runtime"),
    "Engram without UVA": ({}, {"builder": _builder(uva=False)}, "UVA"),
    "Engram without overlap staging": (
        {},
        {"builder": _builder(overlap=False)},
        "overlap",
    ),
}


@pytest.mark.parametrize("tp", [2, 4, 8])
@pytest.mark.parametrize("case", sorted(UNSUPPORTED))
def test_on_refuses_any_other_deployment(
    hi_on, served, served_tp2, served_tp8, case, tp
):
    over, args, why = UNSUPPORTED[case]
    base = {2: served_tp2, 4: served, 8: served_tp8}[tp]
    call = {"drafter": _drafter(), "builder": _builder(), "dp_ranks": 0, **args}
    with pytest.raises(RuntimeError, match=re.escape(why)):
        hi_gate.decide(
            _config(base, **over), call["drafter"], call["builder"], call["dp_ranks"]
        )


@pytest.mark.parametrize(
    "device, why",
    [
        (("gfx942", 304), "gfx942"),
        (("gfx950", 128), "128 CUs"),
        (("gfx1250", 256), "gfx1250"),
    ],
)
def test_on_refuses_other_gpus(hi_on, served, monkeypatch, device, why):
    monkeypatch.setattr(hi_gate, "_device", lambda: device)
    assert why in hi_gate.refusal(served, _drafter(), _builder(), 0)
    with pytest.raises(RuntimeError, match=re.escape(why)):
        hi_gate.decide(served, _drafter(), _builder(), 0)


def test_refused_without_flydsl(mi355x, served, monkeypatch):
    monkeypatch.setattr(hi_gate.importlib.util, "find_spec", lambda name: None)
    assert "FlyDSL" in hi_gate.refusal(served, _drafter(), _builder(), 0)


def test_lossless_sampling_is_refused(hi_on, served):
    """The hi block draft is greedy and publishes no q, so a step it served
    would leave the q slots lossless sampling claimed holding another draft's
    q: an armed lossless drafter is refused."""
    assert hi_gate.refusal(served, _drafter(), _builder(), 0) == ""
    why = hi_gate.refusal(served, _drafter(lossless=object()), _builder(), 0)
    assert "lossless speculative sampling" in why
    with pytest.raises(RuntimeError, match="lossless speculative sampling"):
        hi_gate.decide(served, _drafter(lossless=object()), _builder(), 0)


@pytest.mark.parametrize("tp", [2, 4, 8])
@pytest.mark.parametrize("layout", hi_gate.INDEX_LAYOUTS)
def test_both_gfx950_fp4_index_layouts_are_served(
    mi355x, served, served_tp2, served_tp8, layout, tp
):
    """ATOM's FP4 index plane in either gfx950 layout (``ATOM_V4_UNIFIED_MQA``: opus -> mfma, flydsl ->
    preshuffle): the hi programs address both, at every served TP size."""
    cfg = _config(
        {2: served_tp2, 4: served, 8: served_tp8}[tp], index_cache_layout=layout
    )
    assert hi_gate.refusal(cfg, _drafter(), _builder(), 0) == ""


def test_off(mi355x, served, monkeypatch, caplog):
    monkeypatch.setenv("ATOM_DSV41_MONO_HI", "0")
    with caplog.at_level(logging.INFO, logger="atom"):
        assert not hi_gate.decide(served, _drafter(), _builder(), 0)
    assert [r.getMessage() for r in caplog.records] == [
        "V4.1 mono hi off: ATOM_DSV41_MONO_HI=0"
    ]


def test_forced(mi355x, served, served_tp2, served_tp8, monkeypatch):
    monkeypatch.setenv("ATOM_DSV41_MONO_HI", "1")
    assert hi_gate.decide(served, _drafter(), _builder(), 0)
    assert hi_gate.decide(served_tp2, _drafter(), _builder(), 0)
    assert hi_gate.decide(served_tp8, _drafter(), _builder(), 0)
    with pytest.raises(RuntimeError, match="TP16"):
        hi_gate.decide(
            _config(served, tensor_parallel_size=16), _drafter(), _builder(), 0
        )


def test_an_unknown_mode_is_an_error(mi355x, served, monkeypatch):
    monkeypatch.setenv("ATOM_DSV41_MONO_HI", "yes")
    with pytest.raises(ValueError, match="one of 1, 0"):
        hi_gate.decide(served, _drafter(), _builder(), 0)


@pytest.mark.parametrize(
    "over, why",
    [
        ({"enable_tbo": True}, "two-batch overlap"),
        ({"enable_tbo_decode": True}, "two-batch overlap"),
        ({"hf": {"vocab_size": 102400}}, "geometry"),
        ({"hf": {"rms_norm_eps": 1e-6}}, "geometry"),
        ({"hf": {"sliding_window": 256}}, "geometry"),
        ({"hf": {"dspark_target_layer_ids": [36, 37, 38, 39]}}, "geometry"),
        ({"hf": {"engram_max_ngram_size": 3}}, "geometry"),
    ],
)
def test_the_loaded_models_assumptions_are_the_gates(mi355x, served, over, why):
    """What the hi programs assume of the model and the engine, answered before anything is built: the verify head's
    vocabulary, the norms' eps, the window, the draft's taps, the Engram's n-grams; no two-batch overlap.
    """
    assert why in hi_gate.refusal(_config(served, **over), _drafter(), _builder(), 0)


def test_triton_moe_is_refused(hi_on, served, monkeypatch):
    """``ATOM_USE_TRITON_MOE=1`` (recipes/DeepSeek-V4.md) lays the routed experts out for Triton, not the gfx950 FlyDSL
    layout the hi path reads: refused."""
    monkeypatch.setenv("ATOM_USE_TRITON_MOE", "1")
    assert "ATOM_USE_TRITON_MOE" in hi_gate.refusal(served, _drafter(), _builder(), 0)
    with pytest.raises(RuntimeError, match="ATOM_USE_TRITON_MOE"):
        hi_gate.decide(served, _drafter(), _builder(), 0)


@pytest.fixture
def dispatch_module(monkeypatch):
    """``mono.dispatch`` (AITER stood in for where it cannot run: its verify head reaches ``pcp_utils``) with ATOM's
    own mono runners (FlyDSL kernels) stood in for: loaded fresh, dropped after."""
    import types

    from aiter_stub import _drop

    name = "atom.models.deepseek_v41.mono.dispatch"
    saved = sys.modules.get(name)
    for mod, cls, plan in (
        ("runner", "V41MonoDecodeRunner", "target_plan"),
        ("draft_runner", "DraftMonoRunner", "draft_plan"),
    ):
        stub = types.ModuleType(f"atom.models.deepseek_v41.mono.{mod}")
        setattr(stub, cls, object)
        # the deployment's plan, made at install: its name stands for it
        setattr(stub, plan, lambda *a, name=plan: name)
        monkeypatch.setitem(sys.modules, stub.__name__, stub)
    _drop(name)
    try:
        with atom_without_aiter() as load:
            yield load(name)
    finally:
        _drop(name)
        if saved is not None:
            sys.modules[name] = saved


@pytest.mark.parametrize("hi_serves", [True, False])
def test_an_atom_kernel_refusal_leaves_the_hi_path_alone(
    mi355x, served, monkeypatch, dispatch_module, hi_serves
):
    """ATOM's own kernels' refusal (``atom_refusal``) turns ATOM's mono decode
    off alone: the hi path still serves where it does, the model stays as it
    was where it does not."""
    dispatch = dispatch_module
    stub = ModuleType("atom.models.deepseek_v41.mono.hi_dispatch")
    stub.install_hi = lambda *a: "hi mono"
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
    monkeypatch.setattr(dispatch, "config_refusal", lambda cfg: None)
    monkeypatch.setattr(dispatch, "atom_refusal", lambda cfg: "EPLB")
    monkeypatch.setattr(dispatch, "dp_attention_ranks", lambda cfg: 0)
    monkeypatch.setattr(dispatch.hi_gate, "decide", lambda *a: hi_serves)
    monkeypatch.setattr(dispatch, "MonoDecodeModel", lambda *a: "atom mono")
    got = dispatch.install_mono_decode("model", served, None, metadata_builder=BUILDER)
    assert got == ("hi mono" if hi_serves else "model")


def test_a_model_the_hi_path_does_not_serve_is_an_error(
    hi_on, served, monkeypatch, dispatch_module
):
    """A mismatch only the loaded model shows (``MonoUnsupported`` from ``install_hi``, e.g. the routed experts outside
    the gfx950 FlyDSL layout): ``install_mono_decode`` raises it."""
    import types

    dispatch = dispatch_module

    def install_hi(*a, **k):
        raise MonoUnsupported("routed experts not in the gfx950 FlyDSL layout")

    stub = types.ModuleType("atom.models.deepseek_v41.mono.hi_dispatch")
    stub.install_hi = install_hi
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
    monkeypatch.setattr(dispatch, "config_refusal", lambda cfg: None)
    monkeypatch.setattr(dispatch, "atom_refusal", lambda cfg: None)
    monkeypatch.setattr(dispatch, "dp_attention_ranks", lambda cfg: 0)
    monkeypatch.setattr(dispatch.hi_gate, "decide", lambda *a: True)
    monkeypatch.setattr(dispatch, "MonoDecodeModel", lambda *a, **k: "atom mono")
    monkeypatch.setattr(dispatch, "indexer_enabled", lambda *a, **k: False)
    # (resolving the runner's qualname would import it here, logging its own lines)
    monkeypatch.setattr(dispatch, "_takes_weight_updates", lambda cfg: False)
    with pytest.raises(MonoUnsupported, match="FlyDSL layout"):
        dispatch.install_mono_decode("model", served, None, metadata_builder=BUILDER)


@pytest.mark.parametrize("rank, logged", [(0, 1), (1, 0), (3, 0)])
def test_a_deployments_line_is_logged_once(monkeypatch, caplog, rank, logged):
    """``log_once``: the lines every rank would log alike (the gate's "hi off", the install's) come
    from rank 0 only, each line once a process (another argument is another line)."""
    import torch.distributed as dist

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: rank)
    with caplog.at_level(logging.INFO, logger="atom"):
        for why in ("why", "why", "other"):
            hi_gate.log_once(logging.INFO, "V4.1 mono hi off: %s", why)
    assert [r.getMessage() for r in caplog.records] == (
        ["V4.1 mono hi off: why", "V4.1 mono hi off: other"] if logged else []
    )


# ---- the install's refusals, agreed over the TP group (``hi_dispatch.install_hi``)


@pytest.fixture
def hi_dispatch_module(monkeypatch):
    """``mono.hi_dispatch`` (Triton stood in for where AITER is missing) with ATOM's own mono runners stood in for:
    loaded fresh, dropped after; this process is TP rank 1 of 4 (``_tp``)."""
    import types

    from aiter_stub import _drop

    names = [f"atom.models.deepseek_v41.mono.{m}" for m in ("hi_dispatch", "dispatch")]
    saved = {name: sys.modules.get(name) for name in names}
    for mod, cls, plan in (
        ("runner", "V41MonoDecodeRunner", "target_plan"),
        ("draft_runner", "DraftMonoRunner", "draft_plan"),
    ):
        stub = types.ModuleType(f"atom.models.deepseek_v41.mono.{mod}")
        setattr(stub, cls, object)
        # the deployment's plan, made at install: its name stands for it
        setattr(stub, plan, lambda *a, name=plan: name)
        monkeypatch.setitem(sys.modules, stub.__name__, stub)
    for name in names:
        _drop(name)
    try:
        with atom_without_aiter() as load:
            module = load(names[0])
            monkeypatch.setattr(module, "_tp", lambda: ("tp cpu group", 4, 1))
            yield module
    finally:
        for name in names:
            _drop(name)
            if saved[name] is not None:
                sys.modules[name] = saved[name]


def _install_world(hi_dispatch, monkeypatch, *, local=None, others=(None, None, None)):
    """``install_hi``'s collaborators recorded in ``log``: this rank's check (raising ``local`` when given), the
    agreement's gather (the other ranks' reports ``others``: 0, 2, 3) and every build step.
    """
    import torch.distributed as dist

    log = []

    def check(model, atom_config, engram, draft, tp, rank):
        log.append(("check", tp, rank))
        if local is not None:
            raise local

    def gather(reports, report, group=None):
        log.append(("agree", report, group))
        reports[:] = [others[0], report, *others[1:]]

    def built(name):
        def step(*a, **k):
            log.append(name)
            return SimpleNamespace(
                eng={},
                bind_draft=lambda d: log.append("bind_draft"),
                # the weight-update audit of what the hook bound
                audit_weights=lambda draft: log.append("audit"),
                derived=None,
            )

        return step

    monkeypatch.setattr(hi_dispatch.hi_runner, "check", check)
    monkeypatch.setattr(dist, "all_gather_object", gather)
    monkeypatch.setattr(hi_dispatch.hi_runner, "install", built("hi layers"))
    monkeypatch.setattr(hi_dispatch.hi_round, "install", built("round"))
    monkeypatch.setattr(hi_dispatch, "HiDraftModel", built("draft model"))
    monkeypatch.setattr(hi_dispatch, "HiDecodeModel", built("decode model"))
    draft = SimpleNamespace(block_backbone=None)
    drafter = SimpleNamespace(model=draft)
    builder = SimpleNamespace(
        engram=SimpleNamespace(mapping=None, host=None),
        # ATOM's mono path takes the forward's output buffer and the step's
        # staged temperatures from it
        model_runner=SimpleNamespace(forward_vars=_STAGED),
        use_decode_round=lambda rnd: log.append("use round"),
    )
    cfg = SimpleNamespace(
        max_model_len=4096, index_cache_dtype="fp4", index_cache_layout=None
    )
    return log, (object(), cfg, drafter, builder, "target_plan", "draft_plan"), draft


@pytest.mark.parametrize(
    "local, others, why",
    [
        # this rank's own expert shard (a rank-local data check)
        (
            "padding",
            (None, None, None),
            (
                "refused at install: rank 1: MonoUnsupported: V4.1 mono hi weights: a routed expert's padding scale "
                "code is 255 (E8M0 NaN)"
            ),
        ),
        # another rank's; this one passed
        (
            None,
            (None, "MonoUnsupported: Engram host shard", None),
            "refused at install: rank 2: MonoUnsupported: Engram host shard",
        ),
        # any failure of the check is a refusal every rank takes (alone, it would leave the others waiting)
        (
            "oom",
            (None, None, None),
            "refused at install: rank 1: RuntimeError: out of memory",
        ),
    ],
)
def test_one_rank_refusing_at_install_refuses_on_every_rank_before_anything_is_built(
    hi_dispatch_module, monkeypatch, local, others, why
):
    """``install_hi``: this rank's check, then every rank's verdict agreed (one gather, this rank's report in it),
    then the build. One rank refusing raises ``MonoUnsupported`` on every rank, naming it, before the first
    collective of the build and before anything is built or allocated (no peer group, no packed weight); the draft
    model is left as it was."""
    error = {
        "padding": MonoUnsupported(
            "V4.1 mono hi weights: a routed expert's padding scale code is 255 (E8M0 NaN)"
        ),
        "oom": RuntimeError("out of memory"),
        None: None,
    }[local]
    log, args, draft = _install_world(
        hi_dispatch_module, monkeypatch, local=error, others=others
    )
    with pytest.raises(MonoUnsupported) as raised:
        hi_dispatch_module.install_hi(*args)
    assert str(raised.value) == why
    report = None if error is None else f"{type(error).__name__}: {error}"
    assert log == [("check", 4, 1), ("agree", report, "tp cpu group")]
    assert args[2].model is draft


def test_at_tp2_the_other_ranks_refusal_refuses_here(hi_dispatch_module, monkeypatch):
    """A TP2 group (this process rank 1 of 2): the check runs at TP2, the one other rank's refusal is agreed and
    raised here before anything is built, so both ranks fall back."""
    monkeypatch.setattr(hi_dispatch_module, "_tp", lambda: ("tp cpu group", 2, 1))
    log, args, draft = _install_world(
        hi_dispatch_module, monkeypatch, others=("MonoUnsupported: shard",)
    )
    with pytest.raises(MonoUnsupported) as raised:
        hi_dispatch_module.install_hi(*args)
    assert str(raised.value) == "refused at install: rank 0: MonoUnsupported: shard"
    assert log == [("check", 2, 1), ("agree", None, "tp cpu group")]
    assert args[2].model is draft


def test_at_tp8_one_other_ranks_refusal_refuses_here(hi_dispatch_module, monkeypatch):
    """A TP8 group (this process rank 1 of 8): the check runs at TP8, rank 6's refusal is agreed and raised here
    before anything is built, so every rank falls back."""
    monkeypatch.setattr(hi_dispatch_module, "_tp", lambda: ("tp cpu group", 8, 1))
    others = (None,) * 5 + ("MonoUnsupported: shard", None)  # ranks 0, 2 .. 7
    log, args, draft = _install_world(hi_dispatch_module, monkeypatch, others=others)
    with pytest.raises(MonoUnsupported) as raised:
        hi_dispatch_module.install_hi(*args)
    assert str(raised.value) == "refused at install: rank 6: MonoUnsupported: shard"
    assert log == [("check", 8, 1), ("agree", None, "tp cpu group")]
    assert args[2].model is draft


def test_every_rank_passing_builds_after_the_agreement(hi_dispatch_module, monkeypatch):
    """Every rank's check passed: the build follows the agreement; the decode round goes to V4.1's metadata builder
    (``use_decode_round``) last, before the model is wrapped."""
    log, args, _ = _install_world(hi_dispatch_module, monkeypatch)
    hi_dispatch_module.install_hi(*args)
    assert log == [("check", 4, 1), ("agree", None, "tp cpu group"), "hi layers", "draft model", "bind_draft",
                   "audit", ("agree", None, "tp cpu group"), "round", "use round", "decode model"]  # fmt: skip


def test_a_refusal_on_another_rank_is_an_error_here(
    hi_on, served, monkeypatch, hi_dispatch_module
):
    """Through ``install_mono_decode``: a refusal agreed at install (here another rank's) raises on this rank too, as
    on every other rank, naming the rank and its reason, the draft model left as it was.
    """
    dispatch = sys.modules["atom.models.deepseek_v41.mono.dispatch"]
    _, args, draft = _install_world(
        hi_dispatch_module, monkeypatch, others=("MonoUnsupported: shard", None, None)
    )
    monkeypatch.setattr(dispatch, "config_refusal", lambda cfg: None)
    monkeypatch.setattr(dispatch, "atom_refusal", lambda cfg: None)
    monkeypatch.setattr(dispatch, "dp_attention_ranks", lambda cfg: 0)
    monkeypatch.setattr(dispatch.hi_gate, "decide", lambda *a: True)
    monkeypatch.setattr(dispatch, "indexer_enabled", lambda *a, **k: False)
    monkeypatch.setattr(dispatch, "_takes_weight_updates", lambda cfg: False)
    model, cfg, drafter, builder, *_ = args
    with pytest.raises(
        MonoUnsupported, match="refused at install: rank 0: MonoUnsupported: shard"
    ):
        dispatch.install_mono_decode(model, cfg, drafter, metadata_builder=builder)
    assert drafter.model is draft


# ---- rollout weight updates


def _v41_atom_config(**overrides):
    mode = SimpleNamespace(uses_tr_hybrid=lambda: False)
    fields = {
        "tensor_parallel_size": 4,
        "enable_expert_parallel": False,
        "enable_dp_attention": False,
        "parallel_config": SimpleNamespace(data_parallel_size=1),
        "pipeline_parallel_size": 1,
        "is_multinode_tp": False,
        "decode_context_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "enable_tbo": False,
        "enable_tbo_decode": False,
        "eplb_enable": False,
        "compilation_config": SimpleNamespace(level=0, cudagraph_mode=mode),
        "kv_cache_dtype": "bf16",
        "index_cache_dtype": "fp8",
        "index_cache_layout": None,
        "speculative_config": SimpleNamespace(
            method="dspark", num_speculative_tokens=5
        ),
        "dspark": SimpleNamespace(confidence_schedule=False, ragged=False),
        "hf_config": SimpleNamespace(
            architectures=["DeepseekV41ForCausalLM"],
            sliding_window=128,
            index_topk=512,
            candidate_topk_blocks=2048,
            candidate_block_size=8,
            index_n_heads=32,
            index_head_dim=128,
            fp4ptpc=False,
            compress_ratios=[0, 0] + [2] * 18 + [1] * 20 + [0] * 3,
            candidate_source_layer_id=20,
            engram_layer_ids=[1, 14],
        ),
        "max_model_len": 1 << 20,
        "load_dummy": None,
        "runner_qualname": "atom.rollout.model_runner_ext.RLHFModelRunner",
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def test_v41_gfx950_audits_weight_updates_and_gfx1250_keeps_the_refusal(monkeypatch):
    """V4.1 gfx950 answers the shared "rollout weight updates" refusal with its bind-time audit (``weight_refresh``)
    and keeps refusing a runner whose sleep would move what mono binds; gfx1250 keeps the shared refusal.
    """
    from atom.mono.runtime import deployment

    monkeypatch.setattr(deployment, "is_vllm", lambda: False)
    monkeypatch.setattr(deployment, "is_sglang", lambda: False)
    monkeypatch.setattr(deployment, "_takes_weight_updates", lambda c: True)
    monkeypatch.setattr(deployment, "_gfx", lambda: "gfx950")
    monkeypatch.setenv("ATOM_MONO_ENABLE", "1")
    monkeypatch.setenv("ATOM_DSV41_SIDE_STREAMS", "0")
    with atom_without_aiter() as load:
        v41 = load("atom.models.deepseek_v41.mono.config")
        gfx1250 = load("atom.models.deepseek_v41.mono.gfx1250.config")
        dims = load("atom.models.deepseek_v41.mono.kernels.dims").Dims
        # the imports bound their own references to the deployment's function
        monkeypatch.setattr(
            load("atom.mono.runtime.deployment"),
            "_takes_weight_updates",
            lambda c: True,
        )
        monkeypatch.setattr(v41, "_takes_weight_updates", lambda c: True)
        config = _v41_atom_config(sleep_keeps_memory_resident=True, enforce_eager=False)
        assert v41.config_refusal(config) is None
        # a runner whose sleep would move what mono binds keeps mono off
        assert "sleep_keeps_memory_resident" in v41.config_refusal(_v41_atom_config())
        # the shared refusal itself stands for a model that does not audit
        shared = deployment.first_refusal(
            deployment.common_refusals(config, dims, (4,))
        )
        assert shared.startswith("rollout weight updates")
        assert gfx1250.config_refusal(config, dims).startswith("rollout weight updates")


@pytest.mark.parametrize(
    "changed, keeps",
    [
        ({}, True),
        ({"gfx": "gfx950"}, False),
        ({"mono": "0"}, False),
        ({"tensor_parallel_size": 4}, False),
        ({"tensor_parallel_size": 2}, False),  # a TP the manifest does not hold
        ({"kv_cache_dtype": "fp4"}, False),  # no TP8 objects in this KV format
        ({"index_cache_dtype": "fp8"}, False),  # V4.1's default
        ({"speculative_config": None}, False),
        ({"block": 3}, False),
        ({"dspark": SimpleNamespace(confidence_schedule=True, ragged=False)}, False),
        ({"dspark": SimpleNamespace(confidence_schedule=False, ragged=True)}, False),
        ({"load_dummy": "zero"}, False),
        ({"ATOM_ENGRAM_UVA": "0"}, False),
        ({"ATOM_ENGRAM_OVERLAP": "0"}, False),
        ({"ATOM_SPEC_LOSSLESS_SAMPLING": "1"}, False),
        ({"HSA_CU_MASK": "0:0-191"}, False),
        ({"ROC_GLOBAL_CU_MASK": "0xffff"}, False),
        ({"HIP_CU_MASK": "0:0-191"}, False),
        ({"noretry": "-1"}, True),  # the driver's own default
        ({"noretry": "0"}, False),
        ({"noretry": None}, False),  # no such parameter on this host
    ],
)
def test_only_a_group_the_gfx1250_step_serves_keeps_gtt_over_nodes(
    monkeypatch, tmp_path, changed, keeps
):
    """The engine asks through the registry, no deployment set in its process, against the shipped manifest."""
    changed = dict(changed)
    gfx = changed.pop("gfx", "gfx1250")
    monkeypatch.setenv("ATOM_MONO_ENABLE", changed.pop("mono", "1"))
    for name, default in (
        ("ATOM_ENGRAM_UVA", "1"),
        ("ATOM_ENGRAM_OVERLAP", "1"),
        ("ATOM_SPEC_LOSSLESS_SAMPLING", "0"),
    ):
        monkeypatch.setenv(name, changed.pop(name, default))
    for name in ("HSA_CU_MASK", "ROC_GLOBAL_CU_MASK", "HIP_CU_MASK"):
        monkeypatch.setenv(name, changed.pop(name, ""))
    noretry = changed.pop("noretry", "1")
    if noretry is not None:
        (tmp_path / "noretry").write_text(noretry)
    fields = {
        "tensor_parallel_size": 8,
        "is_multinode_tp": True,
        "index_cache_dtype": "fp4",
        "index_cache_layout": "natural",
        "speculative_config": SimpleNamespace(
            method="dspark", num_speculative_tokens=changed.pop("block", 5)
        ),
    } | changed
    with atom_without_aiter() as load:
        registry = load("atom.models.registry")
        deployment = load("atom.mono.runtime.deployment")
        for name, value in (
            ("is_vllm", False),
            ("is_sglang", False),
            ("_fabric_supported", True),
            ("_gfx", gfx),
        ):
            monkeypatch.setattr(deployment, name, lambda value=value: value)
        monkeypatch.setattr(deployment, "_takes_weight_updates", lambda c: False)
        chip_info = load("aiter.jit.utils.chip_info")
        monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: gfx)
        xnack = load("atom.models.deepseek_v41.mono.gfx1250.xnack")
        monkeypatch.setattr(xnack, "NORETRY_PARAM", str(tmp_path / "noretry"))
        assert registry.keeps_gtt_over_nodes(_v41_atom_config(**fields)) is keeps


# ---- the rollout sync through V4.1's routing wrapper


def _updater(model):
    import torch
    from conftest import atom_config_double

    from atom.rollout.weight_updater import WeightUpdaterMixin
    from atom.utils.selector import Family

    class _Updater(WeightUpdaterMixin):
        device = torch.device("cpu")
        label = "test"
        rank = 0
        world_size = 1
        config = atom_config_double()
        attn_family = Family.MHA

        def clear_kv_cache(self):
            pass

    updater = _Updater()
    updater._init_weight_updater()
    updater.model = model
    return updater


def _block_model():
    import torch
    from torch import nn

    model = nn.Module()
    model.block = nn.Module()
    model.block.w = nn.Parameter(
        torch.arange(32, dtype=torch.float32).view(4, 8), False
    )
    return model


def test_the_rollout_sync_rebuilds_through_the_v41_wrapper(dispatch_module):
    """The rollout sync (``weight_updater``) through V4.1's own routing wrapper (``MonoDecodeModel``): the parameters
    under the model's names (``_orig_mod``), and once the sync has written, the wrapper's ``after_weight_update()``:
    every derived weight rebuilt in place."""
    import torch

    model = _block_model()
    derived = dispatch_module.DerivedWeights(models=(model,))
    packed = (model.block.w.detach().t() * 2).contiguous()
    derived.register(
        "packed w",
        (model.block.w,),
        {"w.p": packed},
        lambda: packed.copy_(model.block.w.detach().t() * 2),
    )
    # the deployment's plan: only kept at construction (routing reads it per step)
    wrapper = dispatch_module.MonoDecodeModel(
        model, None, SimpleNamespace(), None, None, derived=derived
    )
    updater = _updater(wrapper)
    assert updater._sync_target_model() is model
    assert "block.w" in updater._get_param_to_module_mapping()
    address = packed.data_ptr()

    updater.update_weights([("block.w", torch.full((4, 8), 5.0))])

    assert packed.data_ptr() == address
    assert torch.equal(packed, torch.full((8, 4), 10.0))


def test_a_sync_of_the_draft_rebuilds_through_the_v41_draft_wrapper(dispatch_module):
    """A sync of the draft's own parameters (the updater with V4.1's draft wrapper, ``MonoDraftModel``, as its
    model): the draft's names (``_orig_mod``), and the wrapper's ``after_weight_update()`` rebuilds the shared
    registry in place."""
    import torch

    draft = _block_model()
    # (a DSpark draft that has built none of its own copies of the weights)
    draft.rebuild_weight_copies, draft.built_copy = list, lambda name, kind: None
    derived = dispatch_module.DerivedWeights(models=(draft,))
    packed = (draft.block.w.detach().t() * 2).contiguous()
    derived.register(
        "draft packed w",
        (draft.block.w,),
        {"w.p": packed},
        lambda: packed.copy_(draft.block.w.detach().t() * 2),
    )
    # the draft's plan: only its request count is read at construction
    plan = SimpleNamespace(max_rows=6, block_rows=6)
    wrapper = dispatch_module.MonoDraftModel(draft, plan, derived)
    updater = _updater(wrapper)
    assert updater._sync_target_model() is draft
    address = packed.data_ptr()

    updater.update_weights([("block.w", torch.full((4, 8), 3.0))])

    assert packed.data_ptr() == address
    assert torch.equal(packed, torch.full((8, 4), 6.0))


def test_a_model_without_mono_takes_the_sync_unchanged():
    import torch

    model = _block_model()
    _updater(model).update_weights([("block.w", torch.zeros(4, 8))])
    assert torch.equal(model.block.w, torch.zeros(4, 8))
