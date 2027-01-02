# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Whether a deployment can run a mono decode at all: the refusals every model
shares (one TP group on one node, decode steps in the model's own graph), which
a model's own list extends. Resident launches also check process masks and
RapidServe streams. Fixed grids require the full CU count."""

import os

from atom.config import CompilationLevel
from atom.model_engine.capabilities import pcp_group_size_of
from atom.mono.plan.execution import BLOCKS
from atom.mono.plan.shard import shard_refusal
from atom.plugin.prepare import is_sglang, is_vllm
from atom.utils import resolve_obj_by_qualname

CU_MASK_VARIABLES = ("ROC_GLOBAL_CU_MASK", "HSA_CU_MASK", "HIP_CU_MASK")


def cu_mask_variables() -> list[tuple[str, str]]:
    """``(name, value)`` of every CU-mask variable this process's environment
    sets (non-empty). A device masked this way still reports all its CUs, so a
    launch that needs a number of them asks here."""
    return [
        (name, os.environ[name]) for name in CU_MASK_VARIABLES if os.environ.get(name)
    ]


def _fabric_supported() -> bool:
    from atom.mono.runtime.hip_fabric import fabric_supported

    return fabric_supported()


def _gfx() -> str:
    """The chip this is running on, imported on use: a non-GPU install carries
    `aiter` without `aiter.jit`, and this module has to import there."""
    from aiter.jit.utils.chip_info import get_gfx_runtime

    return get_gfx_runtime()


def _uses_tr_hybrid(atom_config) -> bool:
    """``atom_config.compilation_config.cudagraph_mode``'s own answer, or False
    when either is absent. That absence is the real state at ``--level`` 0/1/2
    (``CompilationConfig`` is still built, but nothing sets a TR_HYBRID
    ``cudagraph_mode`` at those levels) and under SGLang, which builds its own
    ``atom_config`` without a ``compilation_config`` at all (see
    ``atom/plugin/sglang/minimax_m3_bridge.py``) -- neither one records token
    graphs, so treating the missing attribute as "not TR_HYBRID" is correct,
    not just a fallback for incomplete test fixtures."""
    cudagraph_mode = getattr(
        getattr(atom_config, "compilation_config", None), "cudagraph_mode", None
    )
    return bool(cudagraph_mode) and cudagraph_mode.uses_tr_hybrid()


def _takes_weight_updates(atom_config) -> bool:
    """Whether this deployment's model runner can be handed a rollout weight
    sync (``WeightUpdaterMixin``: ``RLHFModelRunner``, not the base runner).

    A sync rewrites the model's parameter buffers IN PLACE -- deliberately, so
    a captured decode graph keeps its addresses (`weight_updater`'s
    `_await_readers_of`). Mono does not read every weight in place: GLM-5.2
    requantizes the attention projections at bind time and K3 dequantizes the
    latent MoE, and both cache the result for the life of the runner
    (`glm52/mono/weights.py`'s `layer_weights`, kept in `_weights` /
    `_prepared`). After a sync those copies are the OLD weights, nothing
    changes address, and no shape or dtype check can notice -- the server goes
    on answering, wrongly.

    Invalidating the copies from `weight_updater` is the real fix. Until a
    model's mono path does that with numerics behind it, the two features are
    kept apart so they can never silently combine: a model whose mono path
    re-derives its copies after a sync (DeepSeek-V4.1 gfx950, through
    `after_weight_update`) passes ``refuse_weight_updates=False`` to
    ``common_refusals``.

    Resolving the qualname is free in a live deployment: `engine_core` has
    already imported that class to construct the runner. A name that will not
    resolve is treated as updatable, because this refusal only costs speed
    while guessing wrong costs correctness.
    """
    qualname = getattr(atom_config, "runner_qualname", None)
    if not qualname:
        return False
    try:
        return hasattr(resolve_obj_by_qualname(qualname), "update_weights")
    except Exception:  # noqa: BLE001 - an unresolvable runner is not provably safe
        return True


def dp_attention_ranks(atom_config) -> int:
    """The DP attention ranks a deployment runs (each its own requests,
    attention TP 1, the MoE expert parallel or TP over them), or 0 when it is
    not one: CoreManager has folded TP into DP by the time a worker reads it."""
    dp = atom_config.parallel_config.data_parallel_size
    # absent reads as off: not every config object a caller passes carries it
    dpa = (
        getattr(atom_config, "enable_dp_attention", False)
        and atom_config.tensor_parallel_size == 1
    )
    return dp if dpa and dp > 1 else 0


def peer_memory_refusals(
    atom_config, fabric_buffers: bool = False
) -> list[tuple[bool, str]]:
    """``(holds, why not)`` of any launch that maps its TP group's peer
    buffers: a model's mono kernels and the shared mono LM head alike. HIP IPC
    cannot reach a GPU on another node, so a TP group spanning nodes is refused
    unless the caller's peer buffers all take the fabric path
    (``fabric_buffers``: ``SymmetricPeerBuffer`` / ``PeerView``) and the HIP
    runtime has the fabric-handle API."""
    if not atom_config.is_multinode_tp:
        return [(True, "")]
    if not fabric_buffers:
        return [(False, "TP group spans nodes (HIP IPC peer memory)")]
    return [
        (
            _fabric_supported(),
            "TP group spans nodes and the HIP runtime has no fabric-handle API",
        )
    ]


def common_refusals(
    atom_config,
    dims,
    supported_tp,
    supported_dpa=(),
    *,
    refuse_tr_hybrid: bool = True,
    refuse_decode_cp: bool = True,
    refuse_prefill_tbo: bool = True,
    refuse_weight_updates: bool = True,
    fabric_peer_buffers: bool = False,
    refuse_routed_experts_capture: bool = True,
) -> list[tuple[bool, str]]:
    """``(holds, why not)`` of the conditions every mono model needs: ``dims``
    (the model's ``Dims``) shards at this TP, which is one of ``supported_tp``,
    and no expert or data parallelism -- or DP attention over one of
    ``supported_dpa`` ranks with the MoE expert parallel (``dims(1, ranks)``)
    or TP (``dims(ranks)``) over them; no pipeline or context parallelism, no
    TBO, not a plugin.

    ``fabric_peer_buffers``: the model's peer buffers all take the fabric path, so a
    TP group across nodes is not refused (``peer_memory_refusals``).

    ``refuse_tr_hybrid`` gates one more check: no TR_HYBRID graph mode.
    MiniMax-M3 and DeepSeek-V4.1 mono wraps the *compiled* inner model, so a
    token graph of that module runs underneath mono and the two conflict --
    this refusal is correct for them, and is the default. GLM-5.2 mono
    instead routes inside the *uncompiled* outer ``GlmMoeDsaForCausalLM`` and
    bypasses the compiled inner ``DeepseekV2Model`` entirely, so that
    module's token graph never runs and cannot conflict with mono; GLM-5.2
    passes ``refuse_tr_hybrid=False`` to opt out of this one check while
    keeping every other shared refusal.

    ``refuse_decode_cp`` likewise: decode context parallelism splits the
    attention KV over the ranks, which a mono kernel that runs attention
    would have to know about. A model whose kernels either run no attention
    (its attention layers stay on the production path, which handles the
    split) or are written for that split and refuse any other themselves
    (the shared DSA indexer, ``dsa_indexer.bind``) passes
    ``refuse_decode_cp=False``.

    ``refuse_prefill_tbo`` keeps prefill-only TBO refused. That splits only
    prefill steps of the target model, which every mono dispatcher declines,
    and never the drafter. But ``model_runner`` wraps the model in
    ``UBatchWrapper`` before it installs mono, so a dispatcher that wraps the
    model calls ``UBatchWrapper.forward`` on the steps it declines, and that
    takes ``(input_ids, positions)`` only: Kimi-K3's, Qwen3.8's and the
    gfx1250 DeepSeek-V4.1's dispatchers pass ``intermediate_tensors`` /
    ``inputs_embeds`` too, and the DSA indexer's does on every step.
    MiniMax-M3 routes inside the model, under ``UBatchWrapper`` (its
    ``install_mono_decode`` returns the model), so it passes
    ``refuse_prefill_tbo=False``.

    ``refuse_weight_updates`` likewise: a runner that takes rollout weight
    updates (``_takes_weight_updates``). A model whose mono path re-derives
    what it caches after a sync and audits its weight pointers at bind
    (DeepSeek-V4.1 gfx950, ``deepseek_v41/mono/weight_refresh``) passes
    ``refuse_weight_updates=False``.

    ``refuse_routed_experts_capture`` keeps routed-expert capture
    (``enable_return_routed_experts``) refused: a mono kernel routes its
    experts in-kernel, never reaches the wrapped ``select_experts``, and the
    capture rows are not reset when a block is reused, so capture would
    return a previous request's expert ids. Refused by default, so every
    installer built on ``common_refusals`` has it; the one launch that routes
    no experts (the shared DSA indexer) passes
    ``refuse_routed_experts_capture=False``."""
    tp = atom_config.tensor_parallel_size
    dpa = dp_attention_ranks(atom_config)
    if dpa not in (0, *supported_dpa):
        # A model whose `Dims` knows no DP attention is never asked to build one.
        parallel = [(False, f"DP attention {dpa} not in {supported_dpa}")]
    elif dpa:
        ep = atom_config.enable_expert_parallel
        shard = shard_refusal(lambda _: dims(1, dpa) if ep else dims(dpa), 1)
        parallel = [(shard is None, shard)]
    else:
        shard = shard_refusal(dims, tp)
        parallel = [
            (shard is None, shard),
            (tp in supported_tp, f"TP {tp} not in {supported_tp}"),
            (not atom_config.enable_expert_parallel, "expert parallel"),
            (atom_config.parallel_config.data_parallel_size == 1, "DP > 1"),
        ]
    gfx = _gfx()
    checks = [
        # the persistent kernels are gfx950 code: wave64, MFMA, permlane32
        (gfx == "gfx950", f"arch {gfx}"),
        *parallel,
        (atom_config.pipeline_parallel_size == 1, "PP > 1"),
        (
            not refuse_decode_cp or atom_config.decode_context_parallel_size == 1,
            "decode CP",
        ),
        (pcp_group_size_of(atom_config) == 1, "prefill CP or Ulysses SP"),
        *peer_memory_refusals(atom_config, fabric_peer_buffers),
        (not atom_config.enable_tbo_decode, "decode TBO"),
        (not (refuse_prefill_tbo and atom_config.enable_tbo), "prefill TBO"),
        (not (is_vllm() or is_sglang()), "plugin mode"),
        (
            not refuse_routed_experts_capture
            or not atom_config.enable_return_routed_experts,
            "routed-expert capture",
        ),
        (
            not refuse_weight_updates or not _takes_weight_updates(atom_config),
            "rollout weight updates (mono caches copies a sync cannot reach)",
        ),
        # `model_runner.py` wraps the model -- and the drafter, which K3 mono
        # needs -- in `torch.compile(fullgraph=True)` at this level and only
        # this level (levels 2 and 3 go through the decorator instead, and
        # `fullgraph` appears nowhere else). Under `fullgraph` a graph break
        # raises, and every mono path calls `Tensor.data_ptr()` -- GLM's
        # contract checks and buffer aliasing, K3's kernel argument packing.
        # Unconditional, not folded into the TR_HYBRID check below: that one
        # is opt-out for GLM-5.2, while this applies to every mono model.
        # Read like `_uses_tr_hybrid`: an absent
        # `compilation_config` is a real production state (SGLang builds one
        # without it), and it means no `torch.compile` wrapper at all, so
        # absent reads as "not this level" rather than as a refusal.
        (
            getattr(getattr(atom_config, "compilation_config", None), "level", None)
            != CompilationLevel.DYNAMO_AS_IS,
            "DYNAMO_AS_IS compilation (fullgraph breaks on data_ptr)",
        ),
    ]
    if refuse_tr_hybrid:
        checks.append((not _uses_tr_hybrid(atom_config), "TR_HYBRID cudagraph"))
    return checks


def _cu_count() -> int | None:
    """This device's CUs, or None where there is no device (a contract check
    builds compile-only and never binds one)."""
    import torch

    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).multi_processor_count


def resident_stream_refusals(atom_config) -> list[tuple[bool, str]]:
    """A resident launch must have the CUs on which its occupancy was sized."""
    masks = cu_mask_variables()
    constrained = getattr(atom_config, "enable_rapidserve", False) and getattr(
        atom_config, "disagg_constrained", False
    )
    return [
        (
            not masks,
            "masked device ("
            + ", ".join(f"{name}={value}" for name, value in masks)
            + ")",
        ),
        (not constrained, "RapidServe uses CU-masked streams"),
    ]


def fixed_grid_refusals(atom_config) -> list[tuple[bool, str]]:
    """One CTA per CU. A spin wait only progresses while the other CTA runs."""
    num_compute_units = _cu_count()
    return [
        (
            num_compute_units in (None, BLOCKS),
            f"{num_compute_units} CUs, the kernels need {BLOCKS}",
        ),
        *resident_stream_refusals(atom_config),
    ]


def resident_grid_refusals(atom_config, connectors=()) -> list[tuple[bool, str]]:
    """Return (holds, reason for refusal) pairs for a fixed resident grid.

    The model permits the KV backends in connectors. A concurrent copy
    can hold CUs even with polling backoff (ROCm/ATOM#3369, see
    tools/mono_mailbox_copy_repro.md).
    """
    return [
        *fixed_grid_refusals(atom_config),
        _connector_check(atom_config, connectors),
    ]


def _connector_check(atom_config, connectors) -> tuple[bool, str]:
    """Accept an empty configuration or a connector the model allows."""
    from atom.kv_transfer.disaggregation import KVConnectorFactory

    kv = getattr(atom_config, "kv_transfer_config", None)
    connector = kv.get("kv_connector") if isinstance(kv, dict) else None
    # The name the factory builds: any casing or padding, or a registered alias.
    try:
        name = KVConnectorFactory.canonical_name(connector)
    except (TypeError, ValueError):
        name = None
    # kv_transfer_config defaults to {}. An identity check would reject it.
    return not kv or name in connectors, f"KV connector {connector}"


def first_refusal(checks) -> str | None:
    """The reason of the first check that does not hold, or None."""
    return next((why for ok, why in checks if not ok), None)
