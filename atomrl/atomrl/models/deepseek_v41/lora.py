# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""LoRA adapters on DeepSeek-V4.1's attention and shared expert.

The base weights stay frozen as loaded from the release. An adapted projection adds
``scale * B(A(x))``, ``A`` [rank, in] and ``B`` [out, rank], ``scale = alpha / rank``; ``B``
starts at zero, so until the first update an adapted model computes what the base does, bit
for bit. The adapter reads what the base GEMM reads: where the base quantizes its input to FP8
(``QLinear.act_fp8``), the adapter takes the same quantized input. That is what a rollout
engine whose fused kernels hand the projection an MXFP8 input can give the adapter, and it
makes a merged weight compute what base and adapter do, up to its BF16 rounding.

Targets are named as in the released checkpoint, relative to a layer. ``attn.wo_a`` maps head
group g through rows [g * o_lora_rank, (g + 1) * o_lora_rank) of its weight; its adapter splits
``B`` the same way, so ``B @ A`` is an ordinary delta of ``wo_a.weight``. The shared expert is
either the reference ``Expert`` (``w1`` / ``w3`` / ``w2``) or Megatron's ``SharedExpertMLP``,
whose ``linear_fc1`` holds ``w1`` and ``w3`` stacked; each of the two gets an adapter of its
own, so both layouts export the same tensors.

``ffn.experts``, the routed experts, is not among the default targets: see `RoutedExpertLoRA`.
"""

from __future__ import annotations

import math
import re
import zlib
from collections.abc import Iterator
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from atomrl.models.deepseek_v41 import ops
from atomrl.models.deepseek_v41.model import GroupedLinear

ATTENTION_TARGETS = ("attn.wq_a", "attn.wkv", "attn.wq_b", "attn.wo_a", "attn.wo_b")
SHARED_EXPERT_TARGETS = (
    "ffn.shared_experts.w1",
    "ffn.shared_experts.w3",
    "ffn.shared_experts.w2",
)
TARGETS = ATTENTION_TARGETS + SHARED_EXPERT_TARGETS
ROUTED_EXPERTS = "ffn.experts"


@dataclass(frozen=True)
class LoRASpec:
    """Which linears take adapters, and of what size: ``rank``, ``alpha``, ``targets`` (default
    all of `TARGETS`; `ROUTED_EXPERTS` may be added), ``layers`` -- the model's layers [first, end) that carry
    adapters (default every layer) -- and ``merge`` -- whether a weight sync sends the base with
    the adapter merged in (any rollout engine takes it) or the adapter alone (the engine must
    apply adapters itself). The routed experts' adapters never merge: their base is FP4.
    """

    rank: int
    alpha: float
    targets: tuple[str, ...] = TARGETS
    merge: bool = True
    layers: tuple[int, int] | None = None

    def __post_init__(self):
        if self.rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {self.rank}")
        unknown = sorted(set(self.targets) - {*TARGETS, ROUTED_EXPERTS})
        if unknown or not self.targets:
            raise ValueError(
                f"LoRA targets {unknown or '(none)'}: choose from {[*TARGETS, ROUTED_EXPERTS]}"
            )
        if len(set(self.targets)) != len(self.targets):
            raise ValueError(f"LoRA targets {list(self.targets)} name one twice")
        if ROUTED_EXPERTS in self.targets and self.merge:
            raise ValueError(
                f"LoRA on {ROUTED_EXPERTS} needs merge: false -- a merged sync would requantize every "
                "adapted expert to FP4"
            )
        if self.layers is not None and not (
            len(self.layers) == 2 and 0 <= self.layers[0] < self.layers[1]
        ):
            raise ValueError(
                f"LoRA layers must be [first, end) with 0 <= first < end, got {self.layers}"
            )

    @property
    def scale(self) -> float:
        return self.alpha / self.rank

    def adapts(self, layer: int) -> bool:
        return self.layers is None or self.layers[0] <= layer < self.layers[1]

    @classmethod
    def from_config(cls, cfg: dict | None) -> LoRASpec | None:
        """None when LoRA is off: no config, or rank 0."""
        if not cfg or not int(cfg.get("rank", 0)):
            return None
        targets, layers = cfg.get("targets"), cfg.get("layers")
        return cls(
            int(cfg["rank"]),
            float(cfg.get("alpha", cfg["rank"])),
            TARGETS if targets is None else tuple(targets),
            bool(cfg.get("merge", True)),
            None if layers is None else tuple(int(x) for x in layers),
        )


def _initial_a(rank: int, in_features: int, key: str) -> Tensor:
    g = torch.Generator().manual_seed(zlib.crc32(key.encode()))
    return (torch.rand(rank, in_features, generator=g) * 2 - 1) * (
        1.0 / math.sqrt(in_features)
    )


class LoRA(nn.Module):
    """``A`` is drawn as ``kaiming_uniform_(a=sqrt(5))`` draws it, U(-1/sqrt(in), 1/sqrt(in)),
    from a generator seeded by `key`: every data-parallel replica of a layer must start from the
    same adapter, and nothing broadcasts parameters at initialization."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        scale: float,
        key: str,
        *,
        dtype,
        device,
    ):
        super().__init__()
        self.scale = scale
        self.lora_A = nn.Linear(
            in_features, rank, bias=False, dtype=dtype, device=device
        )
        self.lora_B = nn.Linear(
            rank, out_features, bias=False, dtype=dtype, device=device
        )
        with torch.no_grad():
            self.lora_A.weight.copy_(_initial_a(rank, in_features, key))
            self.lora_B.weight.zero_()

    def forward(self, x: Tensor) -> Tensor:
        return self.lora_B(self.lora_A(x)) * self.scale

    def delta(self) -> Tensor:
        """The weight delta [out, in] in fp32."""
        return (self.lora_B.weight.float() @ self.lora_A.weight.float()) * self.scale


def _add(module: nn.Module, args, out: Tensor) -> Tensor:
    x = args[0]
    if getattr(module, "act_fp8", False):
        x = ops.straight_through(x, ops.fp8_fake_quant(x.detach(), 32, pow2_scale=True))
    return out + module.lora(x)


def _add_grouped(module: GroupedLinear, args, out: Tensor) -> Tensor:
    lora = module.lora
    t = lora.lora_A(args[0])  # [b, s, groups, rank]
    b = lora.lora_B.weight.view(module.groups, module.rows, -1)
    return out + torch.einsum("bsgk,grk->bsgr", t, b) * lora.scale


def _add_fc1(module: nn.Module, args, out):
    x, (y, bias) = args[0], out
    parts = [m(x) if m is not None else None for m in (module.lora_w1, module.lora_w3)]
    half = y.size(-1) // 2
    gate = y[..., :half] if parts[0] is None else y[..., :half] + parts[0]
    up = y[..., half:] if parts[1] is None else y[..., half:] + parts[1]
    return torch.cat([gate, up], dim=-1), bias


def _add_fc2(module: nn.Module, args, out):
    y, bias = out
    return y + module.lora(args[0]), bias


def _lora_for(
    linear: nn.Module, in_features: int, out_features: int, spec: LoRASpec, key: str
) -> LoRA:
    w = linear.weight
    return LoRA(
        in_features,
        out_features,
        spec.rank,
        spec.scale,
        key,
        dtype=w.dtype,
        device=w.device,
    )


def _attach_linear(linear: nn.Linear, spec: LoRASpec, key: str) -> None:
    out_features, in_features = linear.weight.shape
    linear.lora = _lora_for(linear, in_features, out_features, spec, key)
    linear.register_forward_hook(
        _add_grouped if isinstance(linear, GroupedLinear) else _add
    )


def _attach_megatron_shared(
    shared: nn.Module, wanted: set[str], spec: LoRASpec, layer: str
) -> None:
    fc1, fc2 = shared.linear_fc1, shared.linear_fc2
    inter2, dim = fc1.weight.shape
    for w in ("w1", "w3"):
        key = f"layers.{layer}.ffn.shared_experts.{w}"
        setattr(
            fc1,
            f"lora_{w}",
            _lora_for(fc1, dim, inter2 // 2, spec, key) if w in wanted else None,
        )
    if fc1.lora_w1 is not None or fc1.lora_w3 is not None:
        fc1.register_forward_hook(_add_fc1)
    if "w2" in wanted:
        key = f"layers.{layer}.ffn.shared_experts.w2"
        fc2.lora = _lora_for(fc2, fc2.weight.shape[1], fc2.weight.shape[0], spec, key)
        fc2.register_forward_hook(_add_fc2)


def _segment_offsets(splits, device) -> Tensor | None:
    """`torch._grouped_mm`'s ``offs`` for rows in segments of `splits` -- each segment's end, int32 on
    `device` -- or None off the GPU. Copied from pinned memory without blocking: the rows per expert
    are on the host already, and a blocking copy would wait for the experts' GEMMs queued before it.
    """
    if device.type != "cuda":
        return None
    ends = torch.as_tensor(splits, dtype=torch.int64).cumsum(0).to(torch.int32)
    return ends.pin_memory().to(device, non_blocking=True)


def _in_place(out: Tensor) -> bool:
    """Whether a delta may go into `out` in place: not while autograd records and `out` is a view.
    TE's grouped linear returns one from a custom Function, and with a frozen base under a frozen
    input the view needs no gradient itself, but the delta does; autograd refuses both in place.
    """
    return not (torch.is_grad_enabled() and out._is_view())


def _segment_mm(x: Tensor, w: Tensor, splits, offs: Tensor | None) -> Tensor:
    """Rows of `x` [n, k] in consecutive segments of `splits`, segment e times `w[e]` [k, m]: one
    grouped GEMM on the GPU, a loop over the segments elsewhere (the CPU and float64 reference).
    """
    if offs is not None and x.dtype == torch.bfloat16:
        return torch._grouped_mm(x, w, offs=offs)
    return torch.cat([rows @ w[e] for e, rows in enumerate(x.split(list(splits)))])


class RoutedExpertLoRA(nn.Module):
    """LoRA on a layer's routed experts as verl #8403 trains them (Megatron-Lite's
    ``SharedOuterExpertLoRA``): the factor on the model-width side of each projection is one per
    layer, shared by every expert -- gate_up's ``A`` [rank, dim], down's ``B`` [dim, rank] -- and the
    one on the expert side is each expert's own -- gate_up's ``B`` [2 * inter, rank] (gate rows over
    up rows, as ``linear_fc1`` stacks them), down's ``A`` [rank, inter], stacked over the local
    experts. The deltas add to the grouped linears' outputs: gate_up's before the SwiGLU, down's
    from the input ``linear_fc2`` takes, the activation already weighted by the routing.

    Each delta is one GEMM on the shared factor and one grouped GEMM over the experts' segments of
    rows, written into the grouped linear's output in place where autograd allows it (not on the
    view TE returns while it records); the scale goes on the [rows, rank] product. The shared factors are replicated like any dense parameter; the stacked ones are
    expert parameters (``allreduce`` as the experts' weights have it), reduced over the
    expert-data-parallel group. ``A``s are drawn as `LoRA` draws its ``A``, from a key holding the
    global expert index, so every replica of an expert starts alike.
    """

    def __init__(
        self,
        n_local: int,
        dim: int,
        inter: int,
        spec: LoRASpec,
        *,
        prefix: str,
        offset: int,
        dtype,
        device,
        allreduce: bool = True,
    ):
        super().__init__()
        self.scale, self.prefix, self.offset = spec.scale, prefix, offset
        a = _initial_a(spec.rank, dim, f"{prefix}.lora_gate_up_A")
        self.fc1_lora_a = nn.Parameter(a.to(dtype=dtype, device=device))
        self.fc2_lora_b = nn.Parameter(
            torch.zeros(dim, spec.rank, dtype=dtype, device=device)
        )
        self.fc1_lora_b = nn.Parameter(
            torch.zeros(n_local, 2 * inter, spec.rank, dtype=dtype, device=device)
        )
        down = [
            _initial_a(spec.rank, inter, f"{prefix}.{offset + k}.lora_down_A")
            for k in range(n_local)
        ]
        self.fc2_lora_a = nn.Parameter(torch.stack(down).to(dtype=dtype, device=device))
        for p in (self.fc1_lora_b, self.fc2_lora_a):
            p.allreduce = allreduce

    def per_expert(self) -> list[tuple[Tensor, Tensor]]:
        """(gate_up ``B``, down ``A``) of each local expert."""
        return list(zip(self.fc1_lora_b.unbind(0), self.fc2_lora_a.unbind(0)))

    def attach(self, experts: nn.Module) -> None:
        experts.lora = self
        experts.linear_fc1.register_forward_hook(self._add_fc1)
        experts.linear_fc2.register_forward_hook(self._add_fc2)

    def _add_fc1(self, _module, args, out):
        x, splits = args[:2]
        u = (x @ self.fc1_lora_a.t()) * self.scale
        delta = _segment_mm(
            u,
            self.fc1_lora_b.transpose(1, 2),
            splits,
            _segment_offsets(splits, x.device),
        )
        y = out[0].add_(delta) if _in_place(out[0]) else out[0] + delta
        return (y, *out[1:])

    def _add_fc2(self, _module, args, out):
        h, splits = args[:2]
        v = (
            _segment_mm(
                h,
                self.fc2_lora_a.transpose(1, 2),
                splits,
                _segment_offsets(splits, h.device),
            )
            * self.scale
        )
        y = (
            out[0].addmm_(v, self.fc2_lora_b.t())
            if _in_place(out[0])
            else torch.addmm(out[0], v, self.fc2_lora_b.t())
        )
        return (y, *out[1:])

    def factors(self) -> list[tuple[str, Tensor]]:
        """(checkpoint name, tensor) of the shared factors and of each local expert's, named by
        the global expert index."""
        out = [
            (f"{self.prefix}.lora_gate_up_A.weight", self.fc1_lora_a.detach()),
            (f"{self.prefix}.lora_down_B.weight", self.fc2_lora_b.detach()),
        ]
        for k, (b, a) in enumerate(self.per_expert()):
            e = self.offset + k
            out += [
                (f"{self.prefix}.{e}.lora_gate_up_B.weight", b.detach()),
                (f"{self.prefix}.{e}.lora_down_A.weight", a.detach()),
            ]
        return out


def _attach_routed(ffn: nn.Module, spec: LoRASpec, layer: str) -> None:
    experts = getattr(getattr(ffn, "layer", None), "experts", None)
    if experts is None or not hasattr(ffn, "n_local"):
        raise ValueError(
            f"layer {layer}: LoRA on {ROUTED_EXPERTS} needs the Megatron MoE (megatron_moe.MegatronMoE)"
        )
    if ffn.hosted:
        raise ValueError(
            f"layer {layer}: LoRA on {ROUTED_EXPERTS} does not take expert replicas"
        )
    w = experts.linear_fc1.weight0
    if w.is_cuda and spec.rank % 8:
        raise ValueError(
            f"layer {layer}: LoRA on {ROUTED_EXPERTS} needs a rank that is a multiple of 8 on a GPU, "
            f"got {spec.rank}: the grouped GEMM takes strides of 16 bytes"
        )
    inter2, dim = w.shape
    RoutedExpertLoRA(
        ffn.n_local,
        dim,
        inter2 // 2,
        spec,
        prefix=f"layers.{layer}.ffn.experts",
        offset=ffn.ep_rank * ffn.n_local,
        dtype=w.dtype,
        device=w.device,
        allreduce=getattr(w, "allreduce", True),
    ).attach(experts)


def attach(stage: nn.Module, spec: LoRASpec) -> int:
    """Freeze every parameter of `stage` (a ``DSV41Stage``), adapt `spec.targets` in each of
    its layers that `spec.layers` covers and keep `spec` as ``stage.lora_spec``. The stage's
    autograd graph starts at its first adapted layer (``stage.grad_from``): nothing before it
    trains, so backward stops there. Returns the number of adapter parameters."""
    layers = [layer for layer in stage.layers if spec.adapts(int(layer))]
    if not layers:
        raise ValueError(
            f"stage [{stage.start}, {stage.end}) holds none of the adapted layers {spec.layers}: "
            "a pipeline stage with nothing to train is not supported"
        )
    stage.lora_spec = spec
    stage.grad_from = layers[0]
    for p in stage.parameters():
        p.requires_grad_(False)
    attn = [t.split(".", 1)[1] for t in spec.targets if t.startswith("attn.")]
    shared = {
        t.rsplit(".", 1)[1] for t in spec.targets if t.startswith("ffn.shared_experts.")
    }
    for layer in layers:
        block = stage.layers[layer]
        for name in attn:
            _attach_linear(
                getattr(block.attn, name), spec, f"layers.{layer}.attn.{name}"
            )
        if ROUTED_EXPERTS in spec.targets:
            _attach_routed(block.ffn, spec, layer)
        if not shared:
            continue
        if hasattr(block.ffn, "shared_experts") and hasattr(
            block.ffn.shared_experts, "w1"
        ):
            for name in sorted(shared):
                key = f"layers.{layer}.ffn.shared_experts.{name}"
                _attach_linear(getattr(block.ffn.shared_experts, name), spec, key)
        else:
            _attach_megatron_shared(block.ffn.layer.shared_experts, shared, spec, layer)
    return sum(p.numel() for n, p in stage.named_parameters() if ".lora" in n)


def adapted(stage: nn.Module) -> Iterator[tuple[str, nn.Module]]:
    """(name, module) of every module that carries an adapter, in module order."""
    for name, module in stage.named_modules():
        if isinstance(getattr(module, "lora", None), LoRA) or any(
            isinstance(getattr(module, k, None), LoRA) for k in ("lora_w1", "lora_w3")
        ):
            yield name, module


def merged(stage: nn.Module) -> list[tuple[str, Tensor]]:
    """(parameter name, base weight with its adapter merged in) for every adapted module, in
    the base weight's dtype: what a rollout engine that knows nothing of adapters loads.
    """
    out = []
    with torch.no_grad():
        for name, module in adapted(stage):
            w = module.weight
            if hasattr(module, "lora_w1"):
                half = w.size(0) // 2
                delta = torch.zeros(w.shape, dtype=torch.float32, device=w.device)
                for rows, lora in (
                    (slice(0, half), module.lora_w1),
                    (slice(half, None), module.lora_w3),
                ):
                    if lora is not None:
                        delta[rows] = lora.delta()
            else:
                delta = module.lora.delta()
            out.append((f"{name}.weight", (w.float() + delta).to(w.dtype)))
    return out


_FC1_LORA = re.compile(r"\.ffn\.layer\.shared_experts\.linear_fc1\.lora_(w[13])\.")
_FC2_LORA = re.compile(r"\.ffn\.layer\.shared_experts\.linear_fc2\.lora\.")


def adapter_name(name: str) -> str:
    """An adapter parameter's name as a rollout engine takes it: the base weight's checkpoint
    name with ``.weight`` replaced by ``.lora_A.weight`` / ``.lora_B.weight``."""
    name = name.removeprefix("module.").removeprefix("stage.")
    name = _FC1_LORA.sub(r".ffn.shared_experts.\1.", name)
    name = _FC2_LORA.sub(".ffn.shared_experts.w2.", name)
    return name.replace(".lora.lora_", ".lora_")


def routed_expert_buffer(
    stage: nn.Module,
) -> tuple[Tensor | None, list[RoutedExpertLoRA]]:
    """This rank's routed experts' own LoRA factors -- every adapted layer's gate_up ``B`` and down
    ``A`` of each local expert -- flattened into one buffer, in an order that is the same on every
    EP rank, and the layers' adapters in that order; (None, []) without routed-expert LoRA.
    """
    mods = [m for m in stage.modules() if isinstance(m, RoutedExpertLoRA)]
    if not mods:
        return None, mods
    parts = [p.detach().reshape(-1) for m in mods for p in (m.fc1_lora_b, m.fc2_lora_a)]
    return torch.cat(parts), mods


def routed_shared_factors(mods: list[RoutedExpertLoRA]) -> list[tuple[str, Tensor]]:
    """(checkpoint name, tensor) of each adapted layer's two factors shared by all its experts."""
    return [pair for m in mods for pair in m.factors()[:2]]


def routed_expert_factors(
    mods: list[RoutedExpertLoRA], buffers
) -> list[tuple[str, Tensor]]:
    """(checkpoint name, tensor) of the routed experts' own factors in `buffers` -- (EP rank,
    `routed_expert_buffer` of that rank) pairs -- named as `RoutedExpertLoRA.factors` names them:
    rank j's local expert k is the model's expert j * n_local + k. Views into the buffers.
    """
    out = []
    for rank, buf in buffers:
        pos = 0
        for m in mods:
            views = []
            for p in (m.fc1_lora_b, m.fc2_lora_a):
                views.append(buf[pos : pos + p.numel()].view(p.shape))
                pos += p.numel()
            n_local = m.fc1_lora_b.shape[0]
            for k in range(n_local):
                e = rank * n_local + k
                out += [
                    (f"{m.prefix}.{e}.lora_gate_up_B.weight", views[0][k]),
                    (f"{m.prefix}.{e}.lora_down_A.weight", views[1][k]),
                ]
        if pos != buf.numel():
            raise ValueError(
                f"EP rank {rank}'s buffer holds {buf.numel()} values, the layout {pos}"
            )
    return out


def adapters(stage: nn.Module, routed: bool = True) -> list[tuple[str, Tensor]]:
    """(checkpoint name, tensor) of every adapter parameter; of the routed experts', this rank's
    (``routed=False`` leaves the routed experts' adapters out)."""
    dense = [
        (adapter_name(n), p.detach())
        for n, p in stage.named_parameters()
        if ".lora" in n and ".experts.lora." not in n
    ]
    if not routed:
        return dense
    return dense + [
        pair
        for m in stage.modules()
        if isinstance(m, RoutedExpertLoRA)
        for pair in m.factors()
    ]
