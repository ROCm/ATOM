# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""LoRA adapters on DeepSeek-V4.1's attention and shared expert
(``Config.lora_config``; the factors and their arithmetic are
`atom.model_ops.lora`'s).

The targets are those the released LoRA recipes train: the five attention
projections and the shared expert's three, named as the checkpoint names
them. A trainer sends ``layers.{i}.<target>.lora_A.weight`` [rank, in] and
``.lora_B.weight`` [out, rank] whole; ``attn.wo_a``'s ``B`` is
[o_groups * o_lora_rank, rank], head group g taking rows
[g * o_lora_rank, (g + 1) * o_lora_rank), which makes ``B A`` an ordinary
delta of the grouped weight.

How each adapter follows its projection's TP layout:

- ``wq_a`` / ``wkv``: one replicated GEMM (``wqkv_a``). ``A`` stacks both
  ``A``s, ``B`` is block diagonal, so one shrink and one expand serve both.
- ``wq_b``: column parallel. ``B`` by rows.
- ``wo_a``: column parallel by head group. ``A`` whole, ``B`` the rank's
  groups' rows.
- ``wo_b``: row parallel. ``A`` by columns, ``B`` whole: each rank adds its
  partial product before ``wo_b``'s all-reduce, which sums them.
- shared ``w1`` / ``w3``: one column-parallel GEMM (``gate_up_proj``), each
  half padded to its slot where the K step asks (288 -> 320 a rank at TP8).
  ``A`` stacks both, ``B`` is block diagonal, by rows, each half at the front
  of its slot.
- shared ``w2``: row parallel, K padded likewise. ``A`` by columns into the
  real ones; the routed experts' combine reduces it.
"""

import logging

import torch

from atom.model_ops.lora import (
    KERNEL_RANKS,
    AdapterActivity,
    ExpertLoRAFactor,
    LoRAFactor,
    Placement,
    attach_lora,
    interleave_rows,
)

logger = logging.getLogger("atom")

ATTENTION_TARGETS = ("attn.wq_a", "attn.wkv", "attn.wq_b", "attn.wo_a", "attn.wo_b")
SHARED_EXPERT_TARGETS = (
    "ffn.shared_experts.w1",
    "ffn.shared_experts.w3",
    "ffn.shared_experts.w2",
)
TARGETS = ATTENTION_TARGETS + SHARED_EXPERT_TARGETS
# Not among the defaults: see `attach_routed_expert_lora`.
ROUTED_EXPERTS = "ffn.experts"
# Checkpoint projections ATOM computes as one GEMM, adapted together or not at
# all: the GEMM's factors hold both, and a sync completes them only whole.
FUSED_TARGETS = (
    ("attn.wq_a", "attn.wkv"),
    ("ffn.shared_experts.w1", "ffn.shared_experts.w3"),
)


def lora_targets(lora_config) -> tuple[str, ...]:
    """The targets of ``lora_config``, in `TARGETS` order (`ROUTED_EXPERTS`
    last); every one of `TARGETS` when it names none."""
    wanted = set(lora_config.targets or TARGETS)
    every = (*TARGETS, ROUTED_EXPERTS)
    unknown = sorted(wanted - set(every))
    if unknown:
        raise ValueError(
            f"lora_config.targets {unknown}: DeepSeek-V4.1 adapts {list(every)}"
        )
    for pair in FUSED_TARGETS:
        if len(wanted & set(pair)) == 1:
            raise ValueError(
                f"lora_config.targets: {pair[0]} and {pair[1]} are one GEMM here; "
                f"adapt both or neither"
            )
    return tuple(t for t in every if t in wanted)


def lora_refusal(hf_config) -> str | None:
    """Why this checkpoint cannot take adapters, or None."""
    if getattr(hf_config, "fp4ptpc", False):
        return (
            "an FP4PTPC checkpoint: its attention projections read per-token "
            "FP8 and its shared expert is fused into the routed experts"
        )
    return None


def _whole(rows: int, cols: int) -> LoRAFactor:
    return LoRAFactor(rows, cols, {None: Placement((rows, cols))})


def _by_rows(linear, sent_rows: int, rank: int) -> LoRAFactor:
    """``B`` of a column-parallel projection: the rank's rows."""
    return LoRAFactor(
        sent_rows // linear.tp_size,
        rank,
        {
            None: Placement(
                (sent_rows, rank), split=0, rank=linear.tp_rank, ranks=linear.tp_size
            )
        },
    )


def _column_parallel(linear, rank: int):
    sent_rows = linear.output_size * linear.tp_size
    return _whole(rank, linear.input_size), _by_rows(linear, sent_rows, rank)


def _row_parallel(linear, rank: int, sent_cols: int):
    """A row-parallel projection's factors; ``sent_cols``, its unpadded input
    width, may fall short of the rank's padded columns, which stay zero."""
    a = LoRAFactor(
        rank,
        linear.input_size,
        {
            None: Placement(
                (rank, sent_cols), split=1, rank=linear.tp_rank, ranks=linear.tp_size
            )
        },
    )
    return a, _whole(linear.output_size, rank)


def _fused(linear, rank: int, sent_rows, slot_rows, split: bool):
    """Factors of a GEMM computing several checkpoint projections, shard i's
    output rows at the front of slot i (``slot_rows`` this rank's): ``A``
    stacks theirs, ``B`` is block diagonal."""
    a = LoRAFactor(
        rank * len(sent_rows),
        linear.input_size,
        {
            i: Placement((rank, linear.input_size), row=i * rank)
            for i in range(len(sent_rows))
        },
    )
    ranks = linear.tp_size if split else 1
    b = LoRAFactor(
        sum(slot_rows),
        rank * len(sent_rows),
        {
            i: Placement(
                (rows, rank),
                row=sum(slot_rows[:i]),
                col=i * rank,
                split=0 if split else None,
                rank=linear.tp_rank if split else 0,
                ranks=ranks,
            )
            for i, rows in enumerate(sent_rows)
        },
    )
    return a, b


def attach_attention_lora(attn, targets, rank: int, scale: float) -> None:
    if "attn.wq_a" in targets:
        sizes = list(attn.wqkv_a.output_sizes)
        attach_lora(attn.wqkv_a, *_fused(attn.wqkv_a, rank, sizes, sizes, False), scale)
    if "attn.wq_b" in targets:
        attach_lora(attn.wq_b, *_column_parallel(attn.wq_b, rank), scale)
    if "attn.wo_a" in targets:
        attach_lora(attn.wo_a, *_column_parallel(attn.wo_a, rank), scale)
    if "attn.wo_b" in targets:
        wo_b = attn.wo_b
        sent_cols = wo_b.input_size * wo_b.tp_size
        attach_lora(wo_b, *_row_parallel(wo_b, rank, sent_cols), scale)


def attach_shared_expert_lora(expert, targets, rank: int, scale: float) -> None:
    gate_up = expert.gate_up_proj
    if "ffn.shared_experts.w1" in targets:
        sent = list(gate_up._ckpt_output_sizes)
        slots = [size // gate_up.tp_size for size in gate_up.output_sizes]
        attach_lora(gate_up, *_fused(gate_up, rank, sent, slots, True), scale)
    if "ffn.shared_experts.w2" in targets:
        inter = gate_up._ckpt_output_sizes[0]
        attach_lora(expert.w2, *_row_parallel(expert.w2, rank, inter), scale)


def attach_routed_expert_lora(experts, rank: int, scale: float) -> None:
    """Adapters on a layer's routed experts, as verl #8403 trains them
    (Megatron-Lite's ``SharedOuterExpertLoRA``): gate_up's ``A`` [rank, dim] and
    down's ``B`` [dim, rank] are the layer's, every expert's; gate_up's ``B``
    [2 * inter, rank] (gate rows over up rows) and down's ``A`` [rank, inter]
    are each expert's own. A trainer sends the layer's as
    ``layers.{i}.ffn.experts.lora_gate_up_A.weight`` / ``.lora_down_B.weight``
    and expert e's as ``layers.{i}.ffn.experts.{e}.lora_gate_up_B.weight`` /
    ``.lora_down_A.weight``, by global expert id.

    ``experts`` (a `FusedMoE`) holds them as its weights are held: the experts
    this rank owns (``expert_map`` under EP), its TP part of the intermediate
    width padded to the weights', and gate_up's ``B`` rows in the order the
    weights' rows are -- gate and up 16 rows at a time where the method keeps
    them interleaved, as stage 1 then writes its pre-activation."""
    inter = experts.intermediate_size_per_partition
    padded = experts.w13_weight.shape[1] // 2
    dim = experts.hidden_size
    num_global = experts.expert_layout.num_routed
    if experts.expert_map is None:
        local = {e: e for e in range(num_global)}
    else:
        owned = experts.expert_map[:num_global].tolist()
        local = {e: slot for e, slot in enumerate(owned) if slot >= 0}
    tp_rank, tp_size = experts.tp_rank, experts.tp_size
    full = inter * tp_size
    cut = slice(tp_rank * inter, (tp_rank + 1) * inter)
    block = 16 if getattr(experts.quant_method, "is_guinterleave", False) else None

    def pad_rows(rows):
        return torch.nn.functional.pad(rows, (0, 0, 0, padded - inter))

    def gate_up_b(sent):
        gate, up = pad_rows(sent[:full][cut]), pad_rows(sent[full:][cut])
        if block is None:
            return torch.cat((gate, up))
        return interleave_rows(gate, up, block)

    def down_a(sent):
        return torch.nn.functional.pad(sent[:, cut], (0, padded - inter))

    experts.lora_gate_up_A = _whole(rank, dim)
    experts.lora_down_B = _whole(dim, rank)
    experts.lora_gate_up_B = ExpertLoRAFactor(
        local, num_global, 2 * padded, rank, (2 * full, rank), gate_up_b
    )
    experts.lora_down_A = ExpertLoRAFactor(
        local, num_global, rank, padded, (rank, full), down_a
    )
    experts.lora_scale = float(scale)
    # gate_up's delta is zero with its B, down's with its B
    experts.routed_lora_activity = AdapterActivity(
        (experts.lora_gate_up_B, experts.lora_down_B), "routed-expert LoRA"
    )


def has_routed_expert_lora(experts) -> bool:
    return isinstance(getattr(experts, "lora_gate_up_B", None), ExpertLoRAFactor)


def attach_adapters(model, lora_config) -> None:
    """Give the layers of ``model`` (a `DeepseekV41ForCausalLM`, built and
    not yet loaded) that ``lora_config`` names the adapters it asks for."""
    refusal = lora_refusal(model.config)
    if refusal is not None:
        raise ValueError(f"lora_config: DeepSeek-V4.1 takes no adapters on {refusal}")
    targets = lora_targets(lora_config)
    if ROUTED_EXPERTS in targets:
        from atom.model_ops.routed_expert_lora import unsupported_reason

        reason = unsupported_reason()
        if reason is not None:
            raise ValueError(
                f"lora_config.targets: {ROUTED_EXPERTS} cannot run here: {reason}"
            )
    shared = [t for t in targets if t in SHARED_EXPERT_TARGETS]
    layers = (
        range(len(model.layers)) if lora_config.layers is None else lora_config.layers
    )
    if layers[-1] >= len(model.layers):
        raise ValueError(
            f"lora_config.layers {list(layers)}: the model has "
            f"{len(model.layers)} layers"
        )
    for layer in (model.layers[i] for i in layers):
        attach_attention_lora(layer.attn, targets, lora_config.rank, lora_config.scale)
        if ROUTED_EXPERTS in targets:
            attach_routed_expert_lora(
                layer.ffn.experts, lora_config.rank, lora_config.scale
            )
        if not shared:
            continue
        moe = layer.ffn
        if moe.shared_experts is None:
            raise ValueError(
                f"lora_config: {layer.layer_name}'s shared expert is fused into "
                f"its routed experts, where an adapter has no place"
            )
        attach_shared_expert_lora(
            moe.shared_experts, targets, lora_config.rank, lora_config.scale
        )
        # MegaMoE would compute the shared expert inside the routed kernel
        # (AITER's shared_in), without its adapter: the MoE runs it itself.
        if getattr(moe.experts, "_shared_in_expert", None) is not None:
            object.__setattr__(moe.experts, "_shared_in_expert", None)
    # A trainer's rank and alpha must be these: a sync of another rank is
    # refused by shape, another alpha would scale every update wrongly.
    logger.info(
        "DeepSeek-V4.1 LoRA adapters: rank %d, alpha %g (scale %g) on %s, layers %s",
        lora_config.rank,
        lora_config.alpha,
        lora_config.scale,
        ", ".join(targets),
        "all" if lora_config.layers is None else ",".join(map(str, layers)),
    )
    # a fused pair's GEMM stacks both adapters: its factors are twice the rank
    fused = {target for pair in FUSED_TARGETS for target in pair}
    ranks = {
        lora_config.rank * (2 if t in fused else 1)
        for t in targets
        if t != ROUTED_EXPERTS
    }
    slow = sorted(ranks - set(KERNEL_RANKS))
    if slow:
        logger.warning(
            "LoRA factors of rank %s run through torch, a launch per op; the GPU "
            "kernels take ranks %s",
            ", ".join(map(str, slow)),
            ", ".join(map(str, KERNEL_RANKS)) or "none here (no Triton)",
        )
