# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The V4 shared expert's gate_up GEMM with the SwiGLU and the MXFP8 quant
for w2 in its epilogue.

Whether an expert may take it (`Expert._gate_up_silu_applies`) is decided once at
construction, from the configuration and the gate_up weight shape; only such
an expert gets `_forward_gate_up_silu` as its forward, every other one keeps
the plain forward unchanged. The fused forward branches on nothing that
depends on the row count: it calls the functional op
`torch.ops.aiter.v4_shared_gate_up_silu_forward`, whose eager body
(`Expert.gate_up_silu_forward`) picks the fused kernel or the plain forward
from the real row count. The tests check what the body hands AITER and w2,
that it reads x's MXFP8 pair from a caller that holds it instead of quantizing
x again, that everything else keeps the plain forward, and that a fullgraph
compile of the expert traced once still makes the right choice for every later
row count."""

import importlib
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

# Imported before any test swaps in the AITER / Triton stand-ins: torch.compile
# loads it lazily, and it inspects Triton types at import.
import torch.utils.flop_counter

INTER, DIM = 64, 256
# w2's output on the fused GEMM's pair (the AITER stand-in: codes 1, scale
# bytes 2) and on the plain forward's BF16 activation.
FUSED, PLAIN = INTER + 2 * (INTER // 32), -1


class _W2:
    """w2: the attributes `Expert` reads off it, its calls recorded, and a
    [m, dim] BF16 output that tells which input it got: the byte sum of an
    MXFP8 pair, or `PLAIN` for a BF16 activation it quantizes itself."""

    native_a8_group_rows = 32
    runs_bf16 = False
    quant_type = SimpleNamespace(value="per_1x32")
    weight = torch.zeros(DIM, INTER, dtype=torch.float8_e4m3fn)

    def __init__(self):
        self.calls = []

    def __call__(self, act, x_scale=None):
        self.calls.append((act, x_scale))
        if x_scale is None:
            return torch.full((act.shape[0], DIM), PLAIN, dtype=torch.bfloat16)
        codes = act.view(torch.uint8).to(torch.float32).sum(-1, keepdim=True)
        scales = x_scale.view(torch.uint8).to(torch.float32).sum(-1, keepdim=True)
        return (codes + scales).to(torch.bfloat16).expand(-1, DIM)


class _GateUp(SimpleNamespace):
    """gate_up_proj: the weight attributes, called through `fn` (set by a
    test that runs the plain forward)."""

    def __call__(self, x, **kwargs):
        return self.fn(x, **kwargs)


@pytest.fixture
def atom_config(atom_modules):
    config = importlib.import_module("atom.config")
    custom = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={})
    )
    with config.use_custom_atom_config(custom):
        yield custom


def _pair(m):
    """x's MXFP8 pair as a caller that holds it (the FFN seam) passes it."""
    return {
        "x_fp8": torch.zeros(m, DIM, dtype=torch.float8_e4m3fn),
        "x_scale": torch.zeros(m, DIM // 32, dtype=torch.float8_e8m0fnu),
    }


def _expert(
    monkeypatch,
    atom_modules,
    *,
    limit=10.0,
    stored_preshuffled=True,
    group=32,
    fused_act=False,
    w2_group=32,
    prefix="layers.0.ffn.shared_experts",
):
    v4 = atom_modules.deepseek_v4
    expert = v4.Expert.__new__(v4.Expert)
    torch.nn.Module.__init__(expert)
    weight = torch.zeros(2 * INTER, DIM, dtype=torch.float8_e4m3fn)
    expert.gate_up_proj = _GateUp(
        weight=weight,
        weight_scale=torch.zeros(4, 8, dtype=torch.float8_e8m0fnu),
        native_a8_group_rows=group,
        quant_type="per_1x32",
        runs_bf16=False,
    )
    expert.w2 = _W2() if w2_group == 32 else MagicMock(native_a8_group_rows=None)
    expert.swiglu_limit = limit
    expert.use_fused_clamp_act_mul = fused_act
    monkeypatch.setattr(
        v4, "weight_is_stored_preshuffled", lambda *a, **k: stored_preshuffled
    )
    if expert._gate_up_silu_applies():  # as Expert.__init__ sets it up
        expert.prefix = prefix
        config = importlib.import_module("atom.config").get_current_atom_config()
        config.compilation_config.static_forward_context[prefix] = expert
        expert.forward = expert._forward_gate_up_silu
    return expert


@pytest.fixture
def flydsl(monkeypatch, atom_modules):
    """AITER as the expert sees it: tiles up to 4096 rows; the functional op
    records its arguments and returns filled outputs."""
    calls = {"supported": True, "runs": [], "shapes": []}
    module = ModuleType("aiter.ops.flydsl.batched_gemm_a8w8_gfx1250")
    op_module = ModuleType("aiter.ops.batched_gemm_op_a8w8")

    def supported(n2, k):
        calls["supported_shape"] = (n2, k)
        return calls["supported"]

    def kernel_for(m, n2, k):
        calls["shapes"].append((m, n2, k))
        return f"tile{m}" if 1 <= m <= 4096 else None

    def gate_up_silu_mxfp8_32(xq, wq, xs, ws, limit):
        m, inter = xq.shape[0], wq.shape[0] // 2
        act = torch.full((m, inter), 1, dtype=torch.uint8).view(torch.float8_e4m3fn)
        act_scale = torch.full((m, inter // 32), 2, dtype=torch.uint8).view(
            torch.float8_e8m0fnu
        )
        calls["runs"].append((xq, wq, xs, ws, limit, act, act_scale))
        return act, act_scale

    module.gate_up_silu_supported = supported
    module.gate_up_silu_kernel_for = kernel_for
    op_module.gate_up_silu_mxfp8_32 = gate_up_silu_mxfp8_32
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setitem(sys.modules, op_module.__name__, op_module)
    v4 = atom_modules.deepseek_v4
    monkeypatch.setattr(v4, "get_gfx_runtime", lambda: "gfx1250")
    blockscale = importlib.import_module("atom.model_ops.blockscale")

    def quantize_fp8(x):
        calls.setdefault("quantized", []).append(x)
        out = (
            torch.full(x.shape, 3, dtype=torch.uint8).view(torch.float8_e4m3fn),
            torch.full((*x.shape[:-1], x.shape[-1] // 32), 4, dtype=torch.uint8).view(
                torch.float8_e8m0fnu
            ),
        )
        calls.setdefault("quantized_out", []).append(out)
        return out

    monkeypatch.setattr(blockscale, "quantize_fp8", quantize_fp8)
    return calls


@pytest.fixture
def unfused(monkeypatch, atom_modules):
    """The plain forward's gate_up and silu_and_mul, recorded; as on gfx1250,
    no `silu_and_mul_mxfp8`."""
    calls = {"gate_up": [], "gate_up_read": [], "silu": []}

    def gate_up(x, x_scale=None):
        calls["gate_up"].append(x.shape[0])
        calls["gate_up_read"].append((x.dtype, x_scale is not None))
        return torch.zeros(x.shape[0], 2 * INTER, dtype=torch.bfloat16)

    def silu_and_mul(out, x, limit):
        calls["silu"].append((x.shape[0], limit))

    v4 = atom_modules.deepseek_v4
    monkeypatch.setattr(v4, "aiter_silu_and_mul", silu_and_mul)
    monkeypatch.setattr(v4, "silu_and_mul_mxfp8_available", lambda: False)
    calls["gate_up_fn"] = gate_up
    return calls


@pytest.fixture
def cpu_op(atom_modules):
    """A CPU kernel for the op (production registers CUDA only), dispatching
    to this window's module so it reads this window's forward context."""
    ops = importlib.import_module("atom.model_ops.module_dispatch_ops")
    lib = torch.library.Library("aiter", "IMPL")
    lib.impl(
        "v4_shared_gate_up_silu_forward",
        lambda x, x_fp8, x_scale, name: ops.v4_shared_gate_up_silu_forward(
            x, x_fp8, x_scale, name
        ),
        "CPU",
    )
    yield
    lib._destroy()


def test_fused_rows_feed_w2_the_epilogue_quant(
    monkeypatch, atom_modules, flydsl, atom_config
):
    expert = _expert(monkeypatch, atom_modules)
    assert "forward" in vars(expert)
    assert flydsl["supported_shape"] == (2 * INTER, DIM)
    x = torch.zeros(3, DIM, dtype=torch.bfloat16)
    out = expert.gate_up_silu_forward(x)
    xq, wq, xs, ws, limit, act, act_scale = flydsl["runs"][-1]
    # AITER gets quantize_fp8(x): the e4m3 rows and their E8M0 scales.
    assert flydsl["quantized"] == [x]
    x_fp8, x_scale = flydsl["quantized_out"][-1]
    assert xq is x_fp8 and xs is x_scale
    assert xq.dtype == torch.float8_e4m3fn and xq.shape == (3, DIM)
    assert xs.dtype == torch.float8_e8m0fnu and xs.shape == (3, DIM // 32)
    assert wq is expert.gate_up_proj.weight
    assert ws is expert.gate_up_proj.weight_scale
    assert limit == 10.0
    assert flydsl["shapes"][-1] == (3, 2 * INTER, DIM)
    # w2 gets the epilogue's pair as it is; its output is the expert's.
    ((w2_act, w2_scale),) = expert.w2.calls
    assert w2_act is act and w2_scale is act_scale
    assert act.shape == (3, INTER) and act.dtype == torch.float8_e4m3fn
    assert act_scale.shape == (3, INTER // 32)
    assert act_scale.dtype == torch.float8_e8m0fnu
    assert out.shape == (3, DIM) and torch.all(out == FUSED)


def test_fused_rows_read_the_callers_mxfp8_pair(
    monkeypatch, atom_modules, flydsl, atom_config
):
    """A caller holding x's MXFP8 pair (the FFN seam's) hands it to the fused
    GEMM: x is not quantized a second time."""
    expert = _expert(monkeypatch, atom_modules)
    x = torch.zeros(3, DIM, dtype=torch.bfloat16)
    pair = _pair(3)
    out = expert.gate_up_silu_forward(x, **pair)
    xq, _wq, xs, _ws, _limit, act, act_scale = flydsl["runs"][-1]
    assert xq is pair["x_fp8"] and xs is pair["x_scale"]
    assert "quantized" not in flydsl
    ((w2_act, w2_scale),) = expert.w2.calls
    assert w2_act is act and w2_scale is act_scale
    assert torch.all(out == FUSED)


@pytest.mark.parametrize("pair", [False, True])
@pytest.mark.parametrize("m", [0, 5000])  # an idle DEP rank, a prefill chunk
def test_other_rows_run_the_plain_forward(
    monkeypatch, atom_modules, flydsl, atom_config, m, pair
):
    """Rows the kernel table leaves run `Expert.forward` itself, with the
    caller's MXFP8 pair when there is one; nothing is quantized here."""
    expert = _expert(monkeypatch, atom_modules)
    plain = MagicMock(return_value="plain")
    monkeypatch.setattr(atom_modules.deepseek_v4.Expert, "forward", plain)
    x = torch.zeros(m, DIM, dtype=torch.bfloat16)
    seam = _pair(m) if pair else {"x_fp8": None, "x_scale": None}
    assert expert.gate_up_silu_forward(x, **seam) == "plain"
    args, kwargs = plain.call_args
    assert len(args) == 5 and not kwargs
    assert args[0] is expert and args[1] is x and args[2] is None  # no gate
    assert args[3] is seam["x_fp8"] and args[4] is seam["x_scale"]
    assert flydsl["shapes"] == [(m, 2 * INTER, DIM)]
    assert not flydsl["runs"] and "quantized" not in flydsl and not expert.w2.calls


@pytest.mark.parametrize("pair", [False, True])
def test_traced_forward_picks_per_runtime_rows(
    monkeypatch, atom_modules, flydsl, unfused, atom_config, cpu_op, pair
):
    """A fused expert called as a module (so through the forward chosen at
    construction), compiled once with fullgraph and dynamic shapes, then
    replayed: the first (warmup-sized) row count runs the plain forward and
    later ones still get their own kernel, all through one graph. With x's
    MXFP8 pair from the caller, either GEMM reads it and x is never quantized
    here."""
    expert = _expert(monkeypatch, atom_modules)
    expert.gate_up_proj.fn = unfused["gate_up_fn"]
    assert atom_config.compilation_config.static_forward_context[expert.prefix] is (
        expert
    )
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    torch._dynamo.reset()
    compiled = torch.compile(expert, fullgraph=True, dynamic=True, backend=backend)
    for m in (5000, 3, 1345, 4096):
        seam = _pair(m) if pair else {}
        y = compiled(torch.zeros(m, DIM, dtype=torch.bfloat16), **seam)
        assert y.shape == (m, DIM)
        if m > 4096:
            # The plain forward: gate_up, silu_and_mul, w2 on the activation.
            assert unfused["gate_up"][-1] == m and flydsl["runs"] == []
            read = (torch.float8_e4m3fn, True) if pair else (torch.bfloat16, False)
            assert unfused["gate_up_read"][-1] == read
            assert unfused["silu"][-1] == (m, 10.0)
            assert torch.all(y == PLAIN)
        else:
            assert flydsl["runs"][-1][0].shape[0] == m
            assert flydsl["shapes"][-1] == (m, 2 * INTER, DIM)
            assert torch.all(y == FUSED)
            if pair:  # the launch read the caller's codes and scales
                xq, _wq, xs = flydsl["runs"][-1][:3]
                assert xq.data_ptr() == seam["x_fp8"].data_ptr()
                assert xs.data_ptr() == seam["x_scale"].data_ptr()
    assert len(graphs) == 1
    # quantize_fp8 ran on x only where no pair came with it (the fused rows).
    assert len(flydsl.get("quantized", [])) == (0 if pair else 3)
    torch._dynamo.reset()


def test_gated_forward_keeps_the_unfused_path(
    monkeypatch, atom_modules, flydsl, atom_config
):
    """`forward(x, weights=...)` (a gated expert) never takes the fused path:
    the epilogue has no per-row gate."""
    expert = _expert(monkeypatch, atom_modules)
    assert "forward" in vars(expert)
    expert.gate_up_proj = MagicMock(return_value=torch.zeros(3, 2 * INTER))
    monkeypatch.setattr(
        atom_modules.deepseek_v4, "aiter_silu_and_mul", lambda out, x, limit: None
    )
    expert.w2 = MagicMock(return_value="out", native_a8_group_rows=32)
    x = torch.zeros(3, DIM, dtype=torch.bfloat16)
    weights = torch.ones(3, 1, dtype=torch.bfloat16)
    assert expert.forward(x, weights=weights) == "out"
    assert not flydsl["runs"] and not flydsl["shapes"]
    expert.gate_up_proj.assert_called_once_with(x)


@pytest.mark.parametrize(
    "change",
    [
        {"limit": 0.0},
        {"stored_preshuffled": False},
        {"group": None},
        {"group": 1},  # native 1x32 FP8: not shuffled at load
        {"fused_act": True},
        {"w2_group": None},
        {"unsupported_shape": True},
    ],
)
def test_ineligible_experts_keep_the_unfused_path(
    monkeypatch, atom_modules, flydsl, atom_config, change
):
    if change.pop("unsupported_shape", False):
        flydsl["supported"] = False  # e.g. a sharded TP4 shared expert
    expert = _expert(monkeypatch, atom_modules, **change)
    assert "prefix" not in vars(expert)
    assert not atom_config.compilation_config.static_forward_context
    # It runs the plain forward (main's body), with no per-call check.
    assert "forward" not in vars(expert)


def test_other_inputs_keep_the_unfused_path(
    monkeypatch, atom_modules, flydsl, atom_config
):
    v4 = atom_modules.deepseek_v4
    expert = _expert(monkeypatch, atom_modules)
    assert "forward" in vars(expert)
    expert.gate_up_proj = MagicMock(return_value=torch.zeros(3, 2 * INTER))
    monkeypatch.setattr(v4, "aiter_silu_and_mul", lambda out, x, limit: None)
    expert.w2 = MagicMock(return_value="out", native_a8_group_rows=32)
    assert expert.forward(torch.zeros(3, DIM)) == "out"  # fp32 rows
    assert not flydsl["runs"] and not flydsl["shapes"]
    monkeypatch.setattr(v4, "get_gfx_runtime", lambda: "gfx950")
    assert "forward" not in vars(_expert(monkeypatch, atom_modules))


@pytest.mark.parametrize("arch", ["gfx950", "gfx1250"])
def test_init_decides_and_registers(
    monkeypatch, atom_modules, flydsl, atom_config, arch
):
    """`Expert.__init__` queries the architecture and AITER's shape support
    once and registers a fused expert for the op; forward queries neither
    (the op body, not forward, asks the kernel table about the row count)."""
    v4 = atom_modules.deepseek_v4
    queries = []

    def gfx():
        queries.append(arch)
        return arch

    def linear(*args, **kwargs):
        return SimpleNamespace(
            weight=torch.zeros(2 * INTER, DIM, dtype=torch.float8_e4m3fn),
            weight_scale=torch.zeros(4, 8, dtype=torch.float8_e8m0fnu),
            native_a8_group_rows=32,
            quant_type="per_1x32",
            input_size=INTER,
        )

    monkeypatch.setattr(v4, "get_gfx_runtime", gfx)
    monkeypatch.setattr(v4, "MergedColumnParallelLinear", linear)
    monkeypatch.setattr(v4, "RowParallelLinear", linear)
    monkeypatch.setattr(v4, "shared_expert_fused_act_enabled", lambda width: False)
    monkeypatch.setattr(v4, "weight_is_stored_preshuffled", lambda *a, **k: True)
    expert = v4.Expert(DIM, INTER, swiglu_limit=10.0, prefix="m.shared_experts")
    assert queries == [arch]
    fused = arch == "gfx1250"
    assert ("prefix" in vars(expert)) == fused
    registry = atom_config.compilation_config.static_forward_context
    assert (registry.get("m.shared_experts") is expert) == fused
    assert ("supported_shape" in flydsl) == fused
    # Only a fused expert gets the fused forward; the others keep the plain
    # (main's) forward with no per-call check.
    assert ("forward" in vars(expert)) == fused
    if fused:
        assert expert.forward == expert._forward_gate_up_silu


@pytest.mark.parametrize("m", [0, 3, 5000])
def test_op_fake_shapes_and_dtypes(atom_modules, m):
    """The op's fake (what torch.compile traces with) returns the expert's
    output: [m, dim] in x's dtype on x's device, through the registered op
    under FakeTensorMode, with and without x's MXFP8 pair."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    importlib.import_module("atom.model_ops.module_dispatch_ops")
    op = torch.ops.aiter.v4_shared_gate_up_silu_forward
    x = torch.zeros(m, DIM, dtype=torch.bfloat16)
    pair = _pair(m)
    with FakeTensorMode() as mode:
        fx = mode.from_tensor(x)
        fx_fp8 = mode.from_tensor(pair["x_fp8"])
        fx_scale = mode.from_tensor(pair["x_scale"])
        for seam in ((None, None), (fx_fp8, fx_scale)):
            out = op(fx, *seam, "unused")
            assert out.shape == (m, DIM) and out.dtype == torch.bfloat16
            assert out.device == x.device


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


class _Adaptable(torch.nn.Module):
    """A linear as `attach_shared_expert_lora` and `Expert` read it, on one
    rank. Its own output is zero, so all that comes out is its adapter's."""

    native_a8_group_rows = 32
    runs_bf16 = False
    quant_type = SimpleNamespace(value="per_1x32")
    tp_rank, tp_size, tp_dim, reduce_results = 0, 1, 0, False

    def __init__(self, rows, cols):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.zeros(rows, cols, dtype=torch.float8_e4m3fn), requires_grad=False
        )
        self.weight_scale = torch.zeros(4, 8, dtype=torch.float8_e8m0fnu)
        self.input_size, self.output_size = cols, rows
        self.output_sizes = self._ckpt_output_sizes = [rows // 2] * 2

    def forward(self, x, x_scale=None):
        return torch.zeros(x.shape[0], self.output_size, dtype=torch.bfloat16)


W1, W2, W3 = (f"ffn.shared_experts.{w}" for w in ("w1", "w2", "w3"))


@pytest.mark.parametrize("m", [3, 5000])  # the fused GEMM has a tile, or none
@pytest.mark.parametrize("targets", [(W1, W3), (W1, W3, W2), (W2,)])
def test_an_adapter_is_added_at_every_row_count(
    monkeypatch, atom_modules, flydsl, unfused, atom_config, cpu_op, targets, m
):
    """The fused GEMM reads gate_up's weight and no adapter, so a LoRA adapter
    on w1 / w3 takes the expert off it for every row count. One on w2 alone does
    not: the expert calls w2 itself on either path."""
    lora = importlib.import_module("atom.models.deepseek_v41.lora")
    expert = _expert(monkeypatch, atom_modules)
    assert "forward" in vars(expert)
    expert.gate_up_proj = _Adaptable(2 * INTER, DIM)
    expert.w2 = _Adaptable(DIM, INTER)
    rank, scale = 4, 0.5
    lora.attach_shared_expert_lora(expert, targets, rank, scale)
    for linear in (expert.gate_up_proj, expert.w2):
        if hasattr(linear, "lora_A"):
            linear.lora_A.weight.fill_(1)
            linear.lora_B.weight.fill_(1)
    fused, activated = [], []

    def ones_mxfp8(xq, wq, xs, ws, limit):
        fused.append(xq.shape[0])
        rows = (xq.shape[0], INTER)
        unit = torch.full((rows[0], INTER // 32), 127, dtype=torch.uint8)
        return torch.ones(rows).to(torch.float8_e4m3fn), unit.view(torch.float8_e8m0fnu)

    def ones(out, x, limit):
        activated.append(x.clone())
        out.fill_(1)

    op_module = sys.modules["aiter.ops.batched_gemm_op_a8w8"]
    monkeypatch.setattr(op_module, "gate_up_silu_mxfp8_32", ones_mxfp8)
    monkeypatch.setattr(atom_modules.deepseek_v4, "aiter_silu_and_mul", ones)

    out = expert(torch.ones(m, DIM, dtype=torch.bfloat16))

    if W1 in targets or m > 4096:
        assert not fused and len(activated) == 1
        # gate_up holds w1's and w3's factors, stacked: twice the rank.
        gate_up = scale * DIM * 2 * rank if W1 in targets else 0
        assert torch.all(activated[0] == gate_up)
    else:
        assert fused == [m] and not activated
    assert out.shape == (m, DIM)
    assert torch.all(out == (scale * INTER * rank if W2 in targets else 0))
