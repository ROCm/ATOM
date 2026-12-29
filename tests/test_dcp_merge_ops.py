# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""DCP support code that needs neither Triton nor AITER: the QREP config gate,
per-layer QREP eligibility and its wiring at the q_proj producers, and the DCP
persistence predicates.

The two config-side pieces DCP query replication (QREP) rests on:

  * ``DCPConfig`` / ``qrep_unsupported_reason`` -- parsing and feasibility gating
  * ``q_proj_is_qrep_widened`` / ``qrep_enabled_for_layer`` -- which layers take it

The merge-path ops of ``atom/model_ops/dcp_ops.py``, the QREP row view
(``ColumnParallelLinear.make_row_view``) and the gathered query-head width
tables of ``atom/model_ops/attention_mla.py`` import Triton and AITER: they
are checked in tests/gpu/test_dcp_merge_ops.py. Only the arguments the LSE
correction passes to its kernel are checked here, against stand-ins.
"""

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

# atom.config and atom.distributed.dcp_utils both import cleanly without
# triton/aiter, so the tests below run on the CPU gate.
from atom.config import (
    DCPConfig,
    q_proj_has_row_sliceable_scale,
    q_proj_is_qrep_widened,
    qrep_enabled_for_layer,
    qrep_for_step,
    qrep_unsupported_reason,
)
from atom.distributed.dcp_utils import (
    mla_dcp_decode_is_persistent,
    mla_dcp_sparse_prefill_is_persistent,
    mla_dcp_sparse_prefill_kv_splits,
    mla_dcp_sparse_prefill_mode,
    mla_dcp_sparse_prefill_uses_nonps,
)

# ══════════════════════════════════════════ DCPConfig + the QREP gate (CPU) ══
#
# DCPConfig parsing and the DCP query-replication (QREP) gate.
# QREP now defaults to ON, which changes what a missing test costs: a refactor
# that quietly disables it produces no error and no visible symptom -- just a
# slower server. That already happened: a merge re-parented the gate under
# `if dcp_config.interleave_size > 1`, so with the default interleave_size=1
# QREP was force-disabled in every ordinary configuration while the log blamed
# `dcp <= 1`. It went unnoticed through a full day of benchmarking. Hence the
# two guards below: the gate must key off the DCP size and NOT interleave_size,
# and the shipped default must stay on.
#
# These need neither a GPU nor dcp_ops, so they are the DCP tests the CPU gate
# actually runs.


# ─────────────────────────────────────────────────────────── DCPConfig parsing ──


def test_defaults():
    cfg = DCPConfig()
    assert cfg.interleave_size == 1
    # Deliberately pinned: both ship enabled. Flipping either default is a
    # product decision, so it should require editing a test that says so.
    # It also decides what "pass nothing" means for an A/B control arm, which
    # is the way a default flip silently turns a comparison into a no-op.
    assert cfg.enable_query_replication is True
    assert cfg.enable_project_before_merge is True
    # auto: Config resolves it to the mailbox where validated, else a2a. Pinned
    # because it also decides what an A/B control arm gets when it passes
    # nothing: a control arm must now pass "a2a" explicitly.
    assert cfg.comm_backend == "auto"


def test_from_dict_parses_both_keys():
    cfg = DCPConfig.from_dict(
        {
            "interleave_size": 16,
            "enable_query_replication": False,
            "enable_project_before_merge": False,
            "comm_backend": "a2a",
        }
    )
    assert cfg.interleave_size == 16
    assert cfg.enable_query_replication is False
    assert cfg.enable_project_before_merge is False
    assert cfg.comm_backend == "a2a"


def test_from_dict_empty_and_none_give_defaults():
    for arg in (None, {}):
        cfg = DCPConfig.from_dict(arg)
        assert (
            cfg.interleave_size,
            cfg.enable_query_replication,
            cfg.enable_project_before_merge,
            cfg.comm_backend,
        ) == (1, True, True, "auto")


def test_from_dict_coerces_types():
    """JSON is permissive; the dataclass should not be."""
    cfg = DCPConfig.from_dict(
        {
            "interleave_size": "8",
            "enable_query_replication": 0,
            "enable_project_before_merge": 0,
        }
    )
    assert cfg.interleave_size == 8 and isinstance(cfg.interleave_size, int)
    assert cfg.enable_query_replication is False
    assert cfg.enable_project_before_merge is False


def test_from_dict_rejects_unknown_key():
    """Typos must fail loudly -- a silently ignored key reads as 'it did not work'."""
    with pytest.raises(ValueError, match="Unknown --dcp-config key"):
        DCPConfig.from_dict({"interleve_size": 4})


def test_from_dict_rejects_the_old_flag_name():
    """`enable_dcp_query_replication` was the pre-DCPConfig top-level flag.

    Anyone carrying an old command line should get an error naming the supported
    keys, not a server that silently ignores the setting.
    """
    with pytest.raises(ValueError, match="enable_dcp_query_replication"):
        DCPConfig.from_dict({"enable_dcp_query_replication": True})


def test_comm_backend_rejects_unknown_value():
    """A typo here would silently keep the default backend, so it must raise."""
    with pytest.raises(AssertionError, match="comm_backend"):
        DCPConfig.from_dict({"comm_backend": "all2all"})


def test_interleave_size_must_be_positive():
    with pytest.raises(AssertionError, match="interleave_size"):
        DCPConfig.from_dict({"interleave_size": 0})


# ────────────────────────────────────────────────────────────────── QREP gate ──


@pytest.mark.parametrize(
    "dcp, mxfp4, expected",
    [
        (8, False, None),  # the ordinary case: supported
        (2, False, None),
        (1, False, "decode_context_parallel_size <= 1 (no DCP group)"),
        (8, True, "fp4 (mxfp4) BMM weights"),
        # dcp is checked first: with no DCP group the other reasons are moot.
        (1, True, "decode_context_parallel_size <= 1 (no DCP group)"),
    ],
)
def test_gate_truth_table(dcp, mxfp4, expected):
    assert qrep_unsupported_reason(dcp, mxfp4) == expected


def test_gate_takes_no_interleave_input():
    """The gate must not be able to see the KV interleave granularity.

    ⚠️ Scope, stated plainly: this checks the FUNCTION, not the call site. The
    merge bug lived at the call site (the gate was nested inside an
    ``if interleave_size > 1`` branch in ``Config.__post_init__``), and **this
    test would not catch that recurring** -- covering it would mean building a
    real Config, which needs a model directory and an HF config. What this does
    buy: interleave can no longer reach the decision *through the signature*, so
    re-coupling the two requires deliberately passing it in, and the docstring
    on `qrep_unsupported_reason` says not to.
    """
    params = inspect.signature(qrep_unsupported_reason).parameters
    assert "interleave" not in " ".join(params), (
        "the QREP gate must not depend on the KV interleave granularity; "
        f"got parameters {list(params)}"
    )


@pytest.mark.parametrize(
    "qrep, seg, prefill, prefill_qrep, expected",
    [
        (True, False, False, False, True),  # decode: always, when the layer has QREP
        (True, False, False, True, True),
        (True, False, True, False, False),  # sparse prefill: gathers by default
        (True, False, True, True, True),  # ... and replicates under the env
        (True, True, False, False, False),  # seg: q_out is per-rank sized
        (True, True, True, True, False),
        (False, False, False, False, False),  # no QREP on the layer: never
        (False, False, True, True, False),
    ],
)
def test_qrep_for_step_truth_table(qrep, seg, prefill, prefill_qrep, expected):
    assert qrep_for_step(qrep, seg, prefill, prefill_qrep) is expected


@pytest.mark.parametrize(
    "env, dcp, heads, fp8, gfx950, page, mbt, expected",
    [
        ("1", 4, 64, True, True, "1", 16384, True),  # tp4/dcp4: the one shape it serves
        ("1", 8, 64, True, True, "1", 16384, True),  # tp8/dcp8, 8 heads a rank
        ("1", 4, 64, True, True, "1", 32768, True),  # largest step budget it takes
        ("1", 4, 64, True, True, "1", 65536, False),  # more q rows than it takes
        ("0", 4, 64, True, True, "1", 16384, False),  # opt-in only
        ("1", 1, 64, True, True, "1", 16384, False),  # no DCP group
        ("1", 2, 32, True, True, "1", 16384, False),  # kernel is gqa64 only
        ("1", 4, 128, True, True, "1", 16384, False),
        ("1", 4, 64, False, True, "1", 16384, False),  # bf16 q/KV
        ("1", 4, 64, True, False, "1", 16384, False),  # not gfx950
        ("1", 4, 64, True, True, "16", 16384, False),  # paged MLA
    ],
)
def test_sparse_prefill_nonps_gate(
    monkeypatch, env, dcp, heads, fp8, gfx950, page, mbt, expected
):
    from atom.distributed import dcp_utils

    monkeypatch.setenv("ATOM_DCP_SPARSE_PREFILL_NONPS", env)
    monkeypatch.setenv("ATOM_MLA_PAGE_SIZE", page)
    monkeypatch.setattr(dcp_utils, "_runs_on_gfx950", lambda: gfx950)
    assert mla_dcp_sparse_prefill_uses_nonps(dcp, heads, fp8, mbt) is expected


@pytest.mark.parametrize("arch,expected", [("gfx950", True), ("gfx1250", False)])
def test_sparse_prefill_nonps_asks_the_gpu_it_runs_on(monkeypatch, arch, expected):
    """Not whether DCP decode runs persistent: gfx1250 PS1 does, and its
    non-persistent kernel takes 64-token pages only."""
    import sys
    import types

    for parent in ("aiter", "aiter.jit", "aiter.jit.utils"):
        if parent not in sys.modules:  # CPU runner: no aiter
            monkeypatch.setitem(sys.modules, parent, types.ModuleType(parent))
    chip_info = types.ModuleType("aiter.jit.utils.chip_info")
    chip_info.get_gfx_runtime = lambda: arch
    monkeypatch.setitem(sys.modules, "aiter.jit.utils.chip_info", chip_info)
    monkeypatch.setenv("ATOM_DCP_SPARSE_PREFILL_NONPS", "1")
    monkeypatch.setenv("ATOM_MLA_PAGE_SIZE", "1")
    assert mla_dcp_sparse_prefill_uses_nonps(4, 64, True, 16384) is expected


def test_sparse_prefill_nonps_is_on_by_default(monkeypatch):
    from atom.distributed import dcp_utils

    monkeypatch.delenv("ATOM_DCP_SPARSE_PREFILL_NONPS", raising=False)
    monkeypatch.setenv("ATOM_MLA_PAGE_SIZE", "1")
    monkeypatch.setattr(dcp_utils, "_runs_on_gfx950", lambda: True)
    assert mla_dcp_sparse_prefill_uses_nonps(4, 64, True, 16384)


@pytest.mark.parametrize("persistent, width", [(True, 64), (False, 128)])
def test_sparse_prefill_nonps_overrides_mode_and_width(persistent, width):
    """The non-persistent gqa64 kernel runs non-persistent at exactly 64, whatever
    the persistent table and the non-persistent pad table would pick; off, both
    pass through untouched."""
    assert mla_dcp_sparse_prefill_mode(True, persistent, width) == (False, 64)
    assert mla_dcp_sparse_prefill_mode(False, persistent, width) == (persistent, width)


@pytest.mark.parametrize("dcp", [2, 4, 8])
def test_sparse_prefill_nonps_runs_one_split(dcp):
    """One split for the non-persistent kernel, whose multi-split calls need
    total_q * splits <= 32768 -- a full 16K step at the default splits would
    exceed it."""
    assert mla_dcp_sparse_prefill_kv_splits(True, dcp) == 1
    assert 16384 * mla_dcp_sparse_prefill_kv_splits(True, dcp) <= 32768
    assert mla_dcp_sparse_prefill_kv_splits(False, dcp) == max(2, 16 // dcp)
    assert 16384 * mla_dcp_sparse_prefill_kv_splits(False, 4) > 32768


def test_gate_reason_is_human_readable():
    """The reason string is logged verbatim; it should name the actual cause."""
    reason = qrep_unsupported_reason(1, False)
    assert "decode_context_parallel_size" in reason


def test_gate_does_not_look_at_speculative_config():
    """QREP's provenance of q_out is invisible to both verify-path consumers
    (`cprr` and the sparse indexer's candidate exchange), so speculative decode
    never needed this gate. Pin it at the signature, not a value assertion --
    a re-added `speculative_config` keyword-with-default would pass a value
    check again but not this one, same as `test_gate_takes_no_interleave_input`.
    """
    params = inspect.signature(qrep_unsupported_reason).parameters
    assert not any(
        "spec" in p for p in params
    ), f"the QREP gate must not key off the speculative config; got {list(params)}"


# ─────────────────────────────────────── per-layer QREP eligibility (CPU) ──
#
# `q_proj_is_qrep_widened` keeps layers that never opted into QREP (eagle3 /
# DSpark drafts, GLM-5.3's `_ZeroRopePad`) on the AllGather path instead of
# misreading a narrow q as the wide QREP layout. It and `qrep_enabled_for_layer`
# live in atom.config, not atom.model_ops.attention_mla, so these tests run on
# the CPU-only CI gate instead of being silently skipped there.


class _FakeLinear:
    def __init__(self, out_features, in_features=8, effective_tp_overridden=False):
        self.weight = torch.empty(out_features, in_features)
        self.effective_tp_overridden = effective_tp_overridden


class _NoWeight:
    """Stand-in for `_ZeroRopePad`: wraps a linear but exposes no `.weight`."""

    def __init__(self, inner):
        self.inner = inner


def test_q_proj_is_qrep_widened_true_when_shard_matches():
    q_proj = _FakeLinear(
        out_features=64 * 128, effective_tp_overridden=True
    )  # qrep_num_heads * qk_head_dim
    assert q_proj_is_qrep_widened(q_proj, qrep_num_heads=64, qk_head_dim=128)


def test_q_proj_is_qrep_widened_false_for_plain_per_rank_shard():
    """The un-widened case: e.g. an eagle3 / DSpark draft's own q_proj, built
    without `qrep_tp_override`, still at the plain `num_heads/tp` width."""
    q_proj = _FakeLinear(out_features=8 * 128)  # num_local_heads * qk_head_dim
    assert not q_proj_is_qrep_widened(q_proj, qrep_num_heads=64, qk_head_dim=128)


def test_q_proj_is_qrep_widened_false_when_no_weight_attr():
    """GLM-5.3's `_ZeroRopePad` wraps its inner Linear without exposing
    `.weight` on itself -- must fall back cleanly, not raise."""
    q_proj = _NoWeight(_FakeLinear(out_features=8 * 128, effective_tp_overridden=True))
    assert not q_proj_is_qrep_widened(q_proj, qrep_num_heads=64, qk_head_dim=128)


def test_q_proj_is_qrep_widened_false_when_shape_matches_but_not_overridden():
    """The tp == dcp degeneracy: qrep_tp_override's override_tp_size becomes
    tp // dcp == 1 there, a no-op, so a QREP-widened q_proj and a plain
    ReplicatedLinear that was never sharded at all end up the same width --
    shape alone can't tell them apart. Provenance can: only a layer that
    actually went through LinearBase's override path sets
    `effective_tp_overridden`.
    """
    q_proj = _FakeLinear(out_features=64 * 128)  # right shape, wrong provenance
    assert not q_proj_is_qrep_widened(q_proj, qrep_num_heads=64, qk_head_dim=128)


def test_qrep_enabled_for_layer_is_the_and_not_just_the_helper():
    """Pins the `and`, not just `q_proj_is_qrep_widened` -- a weakened or
    dropped `and` at the call site would leave every helper test green while
    re-enabling QREP for unwired layers.
    """
    widened = _FakeLinear(out_features=64 * 128, effective_tp_overridden=True)
    narrow = _FakeLinear(out_features=8 * 128)
    assert qrep_enabled_for_layer(True, widened, qrep_num_heads=64, qk_head_dim=128)
    assert not qrep_enabled_for_layer(
        False, widened, qrep_num_heads=64, qk_head_dim=128
    ), "must not enable QREP just because q_proj happens to be wide enough"
    assert not qrep_enabled_for_layer(
        True, narrow, qrep_num_heads=64, qk_head_dim=128
    ), "must not enable QREP for a layer whose q_proj was never widened"


class _FakeQuantType:
    """Stand-in for a pybind11-bound aiter QuantType member: has a `.name`."""

    def __init__(self, name):
        self.name = name


def test_q_proj_has_row_sliceable_scale_true_when_no_quant_type():
    """Unquantized (e.g. bf16), no `quant_type` attribute at all: safe."""
    q_proj = _FakeLinear(out_features=64 * 128, effective_tp_overridden=True)
    assert q_proj_has_row_sliceable_scale(q_proj)


def test_q_proj_has_row_sliceable_scale_true_for_safe_quant_types():
    for name in ("No", "per_Tensor", "per_1x128", "per_Token"):
        q_proj = _FakeLinear(out_features=64 * 128, effective_tp_overridden=True)
        q_proj.quant_type = _FakeQuantType(name)
        assert q_proj_has_row_sliceable_scale(
            q_proj
        ), f"{name} should be safe to row-slice"


def test_q_proj_has_row_sliceable_scale_false_for_mxfp4_per_1x32():
    """The is_quark_static_mxfp4 gap: the env-var mxfp4 gate says nothing
    about a specific layer's actual quant type. A genuinely mxfp4-quantized
    q_proj (per_1x32) isn't one make_row_view can row-slice.
    """
    q_proj = _FakeLinear(out_features=64 * 128, effective_tp_overridden=True)
    q_proj.quant_type = _FakeQuantType("per_1x32")
    assert not q_proj_has_row_sliceable_scale(q_proj)


def test_q_proj_has_row_sliceable_scale_false_before_weight_scale_exists():
    """The online-quant-streaming timing gap this check used to miss: a
    layer built with `source_quant_dtype` set (LinearBase.__init__) defers
    creating `weight_scale` to `process_weights_after_loading`, well after
    MLAAttention.__init__ runs -- so `q_proj` here has no `weight_scale`
    attribute yet, even though `quant_type` (set unconditionally at
    construction) already says `per_1x32`. Reading the absent `weight_scale`
    as "safe" would enable QREP on a layer that raises the first time
    prefill actually row-slices its real, later-built scale.
    """
    q_proj = _FakeLinear(out_features=64 * 128, effective_tp_overridden=True)
    q_proj.quant_type = _FakeQuantType("per_1x32")
    assert not hasattr(q_proj, "weight_scale")
    assert not q_proj_has_row_sliceable_scale(q_proj)


def test_qrep_enabled_for_layer_falls_back_when_scale_not_row_sliceable():
    q_proj = _FakeLinear(out_features=64 * 128, effective_tp_overridden=True)
    q_proj.quant_type = _FakeQuantType("per_1x32")
    assert not qrep_enabled_for_layer(
        True, q_proj, qrep_num_heads=64, qk_head_dim=128
    ), "a widened q_proj whose scale can't be row-sliced must still fall back"


_ATTENTION_MLA_PATH = (
    Path(__file__).resolve().parent.parent / "atom" / "model_ops" / "attention_mla.py"
)


def test_mlaattention_init_actually_calls_qrep_enabled_for_layer():
    """Pins the real call site, not just the functions it calls.

    Every test above exercises `qrep_enabled_for_layer` / `q_proj_is_qrep_widened`
    / `q_proj_has_row_sliceable_scale` directly -- none of them would notice if
    `MLAAttention.__init__`'s own `self.qrep_enabled = qrep_enabled_for_layer(...)`
    were changed to pass the wrong arguments, hardcode a value, or call
    something else entirely. Read by `ast` on the source text, not by
    importing: `attention_mla.py` needs triton/aiter at module scope, so this
    stays on the CPU gate like the rest of this file's QREP coverage.
    """
    tree = ast.parse(_ATTENTION_MLA_PATH.read_text(encoding="utf-8"))
    calls = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "qrep_enabled_for_layer"
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Attribute)
        and node.targets[0].attr == "qrep_enabled"
    ]
    assert len(calls) == 1, (
        "expected exactly one `self.qrep_enabled = qrep_enabled_for_layer(...)` "
        f"assignment in attention_mla.py; found {len(calls)}"
    )
    (call,) = calls
    assert (
        not call.keywords
    ), "expected qrep_enabled_for_layer's call site to use positional args"

    def _name(node):
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            return f"{node.value.id}.{node.attr}"
        return None

    arg_names = [_name(arg) for arg in call.args]
    assert arg_names == [
        "wants_qrep",
        "self.q_proj",
        "self.qrep_num_heads",
        "self.qk_head_dim",
    ], f"qrep_enabled_for_layer's call site changed shape: got {arg_names}"


def test_rebuild_sparse_dcp_persistent_metadata_call_sites_use_their_own_width():
    """Decode and folded prefill rebuild with their own query widths."""
    tree = ast.parse(_ATTENTION_MLA_PATH.read_text(encoding="utf-8"))
    by_enclosing_func = {}
    for func in ast.walk(tree):
        if not isinstance(func, ast.FunctionDef):
            continue
        for node in ast.walk(func):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "_rebuild_sparse_dcp_persistent_metadata"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "self"
            ):
                by_enclosing_func[func.name] = ast.unparse(node.args[6])
    assert by_enclosing_func == {
        "_sparse_dcp_decode_work_buffers": "self.dcp_kernel_num_heads",
        "_forward_prefill_mla": "q.shape[1]",
    }, (
        "a _rebuild_sparse_dcp_persistent_metadata call site is passing the "
        f"wrong gathered_num_heads (7th positional arg): got {by_enclosing_func}"
    )


@pytest.mark.parametrize("cache_dtype", ["bf16", "fp8"])
def test_builder_preallocates_a_fallback_set_for_decode_and_verify(
    monkeypatch, cache_dtype
):
    """The real __init__ sizes one fallback set covering decode and verify.

    CPU stand-ins replace host pinning, AITER sizing and the prefill warmups;
    the stand-in sizes are fake, so this checks coverage, not AITER's sizes.
    """
    from aiter_stub import atom_under_stubs

    with atom_under_stubs() as load:
        m = load("atom.model_ops.attentions.aiter_mla")

    class Buffer:
        def __init__(self, *size, dtype=torch.int32, **_):
            self.cpu = torch.zeros(*size, dtype=dtype)
            self.gpu, self.np = self.cpu.clone(), self.cpu.numpy()

        def copy_to_gpu(self, *_, **__):
            return self.gpu

    def base_init(self, runner):
        self.model_runner, self.device = runner, runner.device
        self.max_bs = runner.max_bs
        self.max_num_batched_tokens = runner.max_num_batched_tokens
        self.num_attention_heads = 12
        self.max_num_blocks_per_seq = self.block_table_cols = 128
        self.cp_kv_cache_interleave_size = 1

    monkeypatch.setenv("ATOM_MLA_PAGE_SIZE", "1")
    monkeypatch.setenv("ATOM_MLA_KV_SHUFFLED", "0")
    monkeypatch.setattr(m.CommonAttentionBuilder, "__init__", base_init)
    dtype = torch.float8_e4m3fn if cache_dtype == "fp8" else torch.bfloat16
    for name, value in {
        "get_dcp_world_size": lambda: 8,
        "get_dcp_rank": lambda: 0,
        "mla_dense_min_query_heads": lambda *a: 12,
        "mla_dcp_persistent_width": lambda *a, **k: 96,
        "mla_dcp_kernel_num_heads": lambda *a, **k: 96,
        "sparse_indexer_fp4_enabled": lambda *a, **k: False,
        "Fp4LaunchStorages": lambda *a: None,
        "CpuGpuBuffer": Buffer,
        "kv_cache_torch_dtype": lambda _: dtype,
        "mla_dcp_sparse_prefill_uses_nonps": lambda *a: False,
        "_decode_groups": lambda *a: 16,
        # Verify sets are per token: make them larger than the decode set.
        "get_mla_metadata_info_v1": lambda bs, q, h, *a, **k: [
            ((bs * q * h + 1,), torch.int32)
        ]
        * 6,
    }.items():
        monkeypatch.setattr(m, name, value, raising=False)
    cls = m.AiterMLAMetadataBuilder
    monkeypatch.setattr(cls, "_warm_dcp_sparse_prefill_kv", lambda self: None)
    monkeypatch.setattr(cls, "_concat_prefill_scored", lambda self: False)
    monkeypatch.setattr(cls, "_publishes_decode_index_rows", lambda self: False)
    monkeypatch.setattr(cls, "_resolve_dcp_sparse_prefill_mode", lambda s, d: None)
    from conftest import atom_config_double

    # Every Config field __init__ may read, at its real default.
    cfg = atom_config_double(
        hf_config=SimpleNamespace(
            num_attention_heads=96,
            index_topk=2048,
            index_n_heads=32,
            index_head_dim=128,
        ),
        max_model_len=16384,
        max_num_batched_tokens=16,
        kv_cache_dtype=cache_dtype,
        index_cache_dtype="fp8",
        attn_prefill_chunk_size=0,
        speculative_config=None,
        enable_tbo=False,
        enable_tbo_decode=False,
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    runner = SimpleNamespace(
        config=cfg,
        block_size=128,
        device=torch.device("cpu"),
        max_num_batched_tokens=16,
        max_bs=4,
        num_spec_tokens=3,
        has_mla_indexer=True,
        forward_vars={},
    )
    builder = cls(runner)
    assert builder.sparse_dcp_metadata_rebuild
    var = runner.forward_vars
    for name in m.PERSISTENT_WORK_BUFFERS:
        fallback = var[f"sparse_dcp_fallback_{name}"]
        for prefix in ("", "sparse_mtp_"):
            assert fallback.numel() >= var[prefix + name].numel(), (prefix, name)
            assert fallback.dtype == var[prefix + name].dtype
    # __init__ also publishes the set, with the q_len=1 work-indptr prefix.
    published = builder.sparse_dcp_fallback
    assert published[1].numel() == 17
    for name, tensor in zip(m.PERSISTENT_WORK_BUFFERS, published):
        assert tensor.data_ptr() == var[f"sparse_dcp_fallback_{name}"].data_ptr()


# ──────────────── QREP wiring at the q_proj producers (CPU, source-level) ──
#
# Pins the other half of the safety net above: models that are SUPPOSED to
# get QREP actually pass `qrep_tp_override` into q_proj. Nothing else covers
# this -- dropping the override from a draft model leaves every other test
# green, with only a silently-lost AllGather saving as the symptom. Read
# from source (ast), not by constructing a layer, which would need a GPU
# and put this in the GPU suite, off the CPU gate.

_ATOM_MODELS = Path(__file__).resolve().parent.parent / "atom" / "models"

# Query projections here must carry qrep_tp_override. Each entry is the path
# relative to ``atom/models/``, not a bare file name: a model that is a package
# names its module ``model.py``, so bare names collapse every such model onto
# one ambiguous ``"model.py"`` key.
_QREP_WIRED_MODELS = (
    "deepseek_v2.py",  # DeepSeek V2/V3/V3.2 and GLM-5.2 (GlmMoeDsaForCausalLM)
    "kimi_k3/model.py",  # Kimi-K3 target
    "kimi_k3_dspark.py",  # DSpark draft for Kimi-K3
    "eagle3_deepseek_mla.py",  # eagle3 MLA draft
)

# MLA models that deliberately do NOT wire QREP, with the reason. A newly added
# MLA model has to land in one list or the other -- that is what the census
# below forces, so "nobody remembered the override" cannot pass silently.
_QREP_UNWIRED_MODELS = {
    "glm5_next.py": (
        "GLM-5.3-Flash wraps q_proj in _ZeroRopePad, which hardcodes the "
        "per-rank head count and exposes no .weight for the width check to see "
        "through; wiring it takes three coordinated changes, not the one-line "
        "override."
    ),
}


def _q_proj_linear_calls(path):
    """Every ``self.q_proj``/``self.q_b_proj = <Linear>(...)`` in the module,
    each paired with its enclosing function (typically ``__init__``).

    The enclosing function is returned alongside the call so the override-name
    lookup below can be scoped to it, instead of the whole module: two
    unrelated classes in the same file binding the same variable name to two
    different things must not let one satisfy the other.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = []
    for func in ast.walk(tree):
        if not isinstance(func, ast.FunctionDef):
            continue
        for node in ast.walk(func):
            if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
                continue
            for target in node.targets:
                if (
                    isinstance(target, ast.Attribute)
                    and target.attr in ("q_proj", "q_b_proj")
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "self"
                ):
                    found.append((target.attr, node.value, node.lineno, func))
    return found


def _qrep_override_names(scope):
    """Local names bound to ``qrep_tp_override(...)`` within `scope`.

    `scope` is a function node, not the whole module -- two unrelated classes
    binding the same variable name must not let one satisfy the other.
    Matches both spellings (`**qrep_tp_override(tp)` inline, or bound to a
    name first) since pinning only the inline form would pass just one of
    the four wired models.
    """
    names = set()
    for node in ast.walk(scope):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "qrep_tp_override"
        ):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return names


def _passes_qrep_override(call, override_names):
    """Whether the call gets `qrep_tp_override`'s kwargs, inline or via a name."""
    for kw in call.keywords:
        if kw.arg is not None:
            continue
        v = kw.value
        if (
            isinstance(v, ast.Call)
            and isinstance(v.func, ast.Name)
            and v.func.id == "qrep_tp_override"
        ):
            return True
        if isinstance(v, ast.Name) and v.id in override_names:
            return True
    return False


def test_qrep_override_names_is_scoped_to_the_enclosing_function():
    """A name bound in one function must not satisfy a call in another.

    This used to be checked module-globally (any name ever bound to
    `qrep_tp_override(...)` anywhere in the file passed at any q_proj call
    on any branch), which a coincidental variable-name collision across two
    unrelated classes/functions in the same file could fool.
    """
    source = """
def build_wired(tp_size):
    q_qrep_override = qrep_tp_override(tp_size)
    self.q_proj = ColumnParallelLinear(**q_qrep_override)

def build_unwired(tp_size):
    q_qrep_override = some_other_thing(tp_size)
    self.q_proj = ColumnParallelLinear(**q_qrep_override)
"""
    tree = ast.parse(source)
    functions = {f.name: f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)}

    def _q_proj_call(func):
        for node in ast.walk(func):
            if (
                isinstance(node, ast.Assign)
                and isinstance(node.value, ast.Call)
                and isinstance(node.targets[0], ast.Attribute)
                and node.targets[0].attr == "q_proj"
            ):
                return node.value
        raise AssertionError("no q_proj assignment found")

    wired_call = _q_proj_call(functions["build_wired"])
    unwired_call = _q_proj_call(functions["build_unwired"])

    assert _passes_qrep_override(
        wired_call, _qrep_override_names(functions["build_wired"])
    )
    assert not _passes_qrep_override(
        unwired_call, _qrep_override_names(functions["build_unwired"])
    ), "a same-named variable bound in a DIFFERENT function must not pass"

    # Confirms the scoping above is actually doing the work: checked against
    # the whole module's bound names instead, the same call incorrectly
    # passes, because build_wired's binding is visible module-wide.
    assert _passes_qrep_override(unwired_call, _qrep_override_names(tree)), (
        "sanity check failed -- if this now also fails, the synthetic source "
        "above no longer reproduces the module-wide false pass this test "
        "guards against"
    )


@pytest.mark.parametrize("filename", _QREP_WIRED_MODELS)
def test_q_proj_producers_pass_qrep_tp_override(filename):
    """Both target models and both speculative drafts must widen q_proj.

    The drafts are the ones with no other coverage at all: a draft builds its
    own q_proj independently of the target, so forgetting the override there
    costs the AllGather saving for those layers while every functional test
    still passes.
    """
    path = _ATOM_MODELS / filename
    calls = _q_proj_linear_calls(path)
    assert calls, f"{filename}: no self.q_proj/self.q_b_proj assignment found"
    missing = [
        f"{filename}:{lineno} (self.{attr})"
        for attr, call, lineno, func in calls
        if not _passes_qrep_override(call, _qrep_override_names(func))
    ]
    assert not missing, (
        "query projections built without qrep_tp_override -- MLAAttention will "
        "fall back to AllGather Q for their layers: " + ", ".join(missing)
    )


def _builds_mla_modules(path):
    """Whether this file constructs an ``MLAModules(...)``, robust to aliasing.

    A real check (import-tracked name, actually called), not a literal
    substring match on ``"MLAModules("`` -- which an aliased import
    (``import ... as MM``) would evade, and a comment merely mentioning the
    name would falsely trip.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    local_names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").endswith(
            "attention_mla"
        ):
            local_names.update(
                alias.asname or alias.name
                for alias in node.names
                if alias.name == "MLAModules"
            )
    if not local_names:
        return False
    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in local_names
        for node in ast.walk(tree)
    )


def test_every_mla_model_has_an_explicit_qrep_decision():
    """A new MLA model must be classified, not silently left unwired.

    `rglob`, not `glob`: a non-recursive scan would miss an MLA model added
    under a subpackage (`atom/models/<family>/...`), the direction some of
    `atom/model_ops/` already organizes new code in.

    Models are keyed by their path relative to `atom/models/`. `path.name`
    would key every packaged model as `model.py`, so the first one to land
    there would satisfy the census for all of them.
    """
    producers = {
        path.relative_to(_ATOM_MODELS).as_posix()
        for path in _ATOM_MODELS.rglob("*.py")
        if _builds_mla_modules(path)
    }
    undecided = producers - set(_QREP_WIRED_MODELS) - set(_QREP_UNWIRED_MODELS)
    assert not undecided, (
        "these models build an MLA q_proj but are in neither the QREP-wired "
        f"list nor the documented-unwired list: {sorted(undecided)}. Add "
        "qrep_tp_override to the query projection, or record why it cannot be "
        "wired in _QREP_UNWIRED_MODELS."
    )


# ───────────────────────────────────────────── DCP persistence predicates ──


def test_sparse_prefill_persistence_does_not_look_at_dtype():
    """Was gated on KV cache dtype (fp8-only); see
    mla_dcp_sparse_prefill_is_persistent's docstring for why that gate was
    wrong. A value assertion would not catch a dtype parameter re-added as an
    optional keyword with a default; pin the decoupling at the signature
    instead.
    """
    params = inspect.signature(mla_dcp_sparse_prefill_is_persistent).parameters
    assert not any("dtype" in p or "kv_cache" in p for p in params), (
        "the DCP sparse-prefill persistence predicate must not key off KV "
        f"cache dtype; got parameters {list(params)}"
    )


@pytest.mark.parametrize(
    "dcp,q,causal,cp_world_size",
    [(8, 1, True, 1), (8, 8, True, 8), (8, 8, False, 1), (1, 8, True, 1)],
    ids=["one_row", "causal_verify", "draft_block", "no_dcp"],
)
def test_dcp_decode_call_is_the_one_forward_makes(dcp, q, causal, cp_world_size):
    """Only a causal multi-row decode takes the round-robin kernel; aiter routes
    gfx1250 to the asm table (no kernel) for cp_world_size > 1 without it."""
    from atom.distributed.dcp_utils import mla_dcp_decode_call

    call = mla_dcp_decode_call(dcp, q, causal)
    assert call["cp_world_size"] == cp_world_size
    assert call["cp_round_robin"] is (cp_world_size > 1)
    assert call["causal"] is causal and call["return_lse"] is True


@pytest.mark.parametrize(
    "supported,backend,expected",
    [
        (True, "asm", True),
        (False, "asm", False),
        (None, "flydsl_ps1", True),
        # A failed asm query is not a yes.
        (None, "asm", False),
    ],
)
@pytest.mark.parametrize("kv_cache_dtype", ["fp8", "bf16"])
def test_dcp_persistent_supported_reads_aiters_answer(
    monkeypatch, supported, backend, expected, kv_cache_dtype
):
    import enum
    import sys
    import types

    from atom.distributed.dcp_utils import dcp_persistent_supported

    class MlaBackend(str, enum.Enum):
        ASM = "asm"
        FLYDSL_PS1 = "flydsl_ps1"

    calls = []

    def get_mla_decode_shape_support(*args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(supported=supported, backend=MlaBackend(backend))

    fp8 = object()
    aiter = types.ModuleType("aiter")
    aiter.dtypes = SimpleNamespace(fp8=fp8)
    ops = types.ModuleType("aiter.ops")
    attention = types.ModuleType("aiter.ops.attention")
    attention.MlaBackend = MlaBackend
    attention.get_mla_decode_shape_support = get_mla_decode_shape_support
    for name, module in (
        ("aiter", aiter),
        ("aiter.ops", ops),
        ("aiter.ops.attention", attention),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setenv("ATOM_MLA_PAGE_SIZE", "1")

    assert dcp_persistent_supported(64, kv_cache_dtype, 8) is expected
    dtype = fp8 if kv_cache_dtype == "fp8" else torch.bfloat16
    assert calls == [
        (
            (64, 1, dtype, dtype),
            {
                "persistent": True,
                "page_size": 1,
                # A one-row decode passes no round-robin arguments.
                "return_lse": True,
                "causal": True,
                "cp_world_size": 1,
                "cp_round_robin": False,
            },
        )
    ]


@pytest.mark.parametrize("dcp_world_size", [1, 2, 8])
@pytest.mark.parametrize("dcp_persistent_supported", [False, True])
@pytest.mark.parametrize("sparse_metadata_rebuild", [False, True])
def test_sparse_prefill_persistence_is_decodes_with_is_sparse_true(
    dcp_world_size, dcp_persistent_supported, sparse_metadata_rebuild
):
    """`mla_dcp_sparse_prefill_is_persistent` is a thin `is_sparse=True` call
    into `mla_dcp_decode_is_persistent`, not a second copy of its body --
    pins that the delegation actually agrees with the general function
    across the inputs that matter, not just that it happens to today by
    construction.
    """
    assert mla_dcp_sparse_prefill_is_persistent(
        dcp_world_size,
        dcp_persistent_supported,
        sparse_metadata_rebuild=sparse_metadata_rebuild,
    ) == mla_dcp_decode_is_persistent(
        True,
        dcp_world_size,
        dcp_persistent_supported,
        sparse_metadata_rebuild=sparse_metadata_rebuild,
    )


def test_decode_is_persistent_false_below_dcp_2():
    assert not mla_dcp_decode_is_persistent(
        False, 1, True, sparse_metadata_rebuild=True
    )


def test_decode_is_persistent_sparse_requires_metadata_rebuild():
    """Dense decode (`is_sparse=False`) never looks at `sparse_metadata_rebuild`
    at all; sparse decode is unconditionally non-persistent without it."""
    assert mla_dcp_decode_is_persistent(False, 8, True, sparse_metadata_rebuild=False)
    assert not mla_dcp_decode_is_persistent(
        True, 8, True, sparse_metadata_rebuild=False
    )
    assert mla_dcp_decode_is_persistent(True, 8, True, sparse_metadata_rebuild=True)


def test_decode_is_persistent_requires_platform_support():
    assert not mla_dcp_decode_is_persistent(
        False, 8, False, sparse_metadata_rebuild=True
    )


def test_cached_correction_launch_passes_the_constexpr_slots(monkeypatch):
    """The launcher of a compiled kernel parses its constexpr arguments too
    (Triton 3.6 raises without them), so a layer's cached launch passes the
    full signature, as the first launch does."""
    with atom_without_aiter() as load:
        dcp_ops = load("atom.model_ops.dcp_ops")
    params = list(inspect.signature(dcp_ops._correct_attn_cp_out_kernel).parameters)
    launches = []

    class _Launcher:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launches.append((self.name, grid, args, kwargs))
                return _Launcher("cached")

            return launch

    monkeypatch.setattr(dcp_ops, "_correct_attn_cp_out_kernel", _Launcher("jit"))
    ctx = dcp_ops.CPTritonContext()
    for batch in (1, 3):
        dcp_ops.correct_attn_out(
            torch.zeros(batch, 16, 512), torch.zeros(2, batch, 16), 1, ctx=ctx
        )

    assert [(name, grid) for name, grid, _, _ in launches] == [
        ("jit", (1, 16, 1)),
        ("cached", (3, 16, 1)),
    ]
    assert params[-2:] == ["HEAD_DIM", "N_ROUNDED"]
    for _, _, args, kwargs in launches:
        assert not kwargs and len(args) == len(params) and args[-2:] == (512, 2)
