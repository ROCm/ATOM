# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Attention-only CUDA graphs on top of Megatron's local CUDA graph manager.

With ``cuda_graph_impl=local``, Megatron attaches a ``CudaGraphManager`` to
whole ``TransformerLayer`` modules, and that does not work for MoE models:

* Megatron-LM 0.15 ignores ``cuda_graph_scope`` on this path, so each layer
  graph captures its MoE block too. MoE token counts change every step, so
  that graph cannot be replayed.
* Megatron Core 0.17 builds no manager for ``MoETransformerLayer`` when the
  scope is ``attn``, so nothing is graphed.

This module graphs attention only:

1. Remove the layer-level manager from each ``TransformerLayer``, so the layer
   runs eagerly and MoE stays eager.
2. Attach a ``CudaGraphManager`` to each layer's ``self_attention``. The
   attention module is a plain ``MegatronModule``, so its class is swapped for a
   subclass whose ``__call__`` routes through that manager. The manager calls
   the class-level ``forward``, not the routed ``__call__``, so there is no
   recursion.

Megatron's TE path with ``--cuda-graph-scope attn`` graphs
``TransformerLayer._forward_attention`` instead, which also covers the input
layernorm and the attention residual add. Lumen fuses the input layernorm into
``linear_qkv``, so the only difference is that the residual add stays eager here.
"""

from __future__ import annotations

import contextlib
import gc
import inspect
import weakref

import torch


def _scope_names(scope) -> set[str]:
    """Normalize ``cuda_graph_scope`` to a set of names.

    Megatron stores it as a string in some versions and as a list of
    ``CudaGraphScope`` enums in others.
    """
    values = scope if isinstance(scope, (list, tuple, set)) else [scope]
    return {str(getattr(v, "name", v)) for v in values}


def _is_attention_only(scope) -> bool:
    return _scope_names(scope) == {"attn"}


def wants_attention_cuda_graph(args) -> bool:
    """True when the run asks for local CUDA graphs restricted to attention.

    Only ``--cuda-graph-scope attn`` qualifies. A wider scope is left to
    Megatron, so it is not silently narrowed to attention.
    """
    return getattr(args, "cuda_graph_impl", "none") == "local" and _is_attention_only(
        getattr(args, "cuda_graph_scope", "full")
    )


def allow_attention_graphs_with_ep_overlap() -> None:
    """Let attention-only local graphs pass Megatron's EP-overlap config check.

    Megatron Core 0.17 requires ``cuda_graph_impl=transformer_engine`` whenever
    ``overlap_moe_expert_parallel_comm`` is on. The attention-only path never
    graphs MoE, and combined 1F1B reaches attention through
    ``TransformerLayer._forward_attention``, so that requirement does not apply.
    The config is validated as the equivalent TE attn-scope config instead.
    """
    from megatron.core.transformer.transformer_config import TransformerConfig

    original = TransformerConfig.__post_init__
    if getattr(original, "_attention_graph_ep_overlap", False):
        return

    def __post_init__(self):
        if not (
            self.cuda_graph_impl == "local"
            and getattr(self, "overlap_moe_expert_parallel_comm", False)
            and _is_attention_only(self.cuda_graph_scope)
        ):
            return original(self)
        self.cuda_graph_impl = "transformer_engine"
        try:
            original(self)
        finally:
            self.cuda_graph_impl = "local"

    __post_init__._attention_graph_ep_overlap = True
    TransformerConfig.__post_init__ = __post_init__


_EAGER_DEPTH = 0


@contextlib.contextmanager
def attention_graphs_paused():
    """Run attention eagerly, without recording or replaying graphs.

    Megatron records a graph runner for every forward it sees while it is
    capturing, and returns the runner to the pool only when that forward is
    followed by a backward. A forward-only pass with gradients enabled, such as
    the expert-remap probe, leaves one runner per microbatch stuck waiting for a
    backward. Each of them is captured (about 16 extra graph pairs per layer
    with 16 microbatches) and never replayed.
    """
    global _EAGER_DEPTH
    _EAGER_DEPTH += 1
    try:
        yield
    finally:
        _EAGER_DEPTH -= 1


class _AttentionGraphMixin:
    """Routes ``__call__`` through the attention module's CUDA graph manager."""

    def __call__(self, *args, **kwargs):
        if _EAGER_DEPTH or "cudagraph_manager" not in self._modules:
            return super().__call__(*args, **kwargs)
        layer = self._cuda_graph_layer_ref()
        if layer is None:
            # The layer owns this module, so it is alive for as long as the
            # model is. Treating a dead reference as microbatch 0 would pick the
            # same runner every call and replay the wrong graphs.
            raise RuntimeError(
                "attention CUDA graph: the owning TransformerLayer was garbage-collected"
            )
        is_first = getattr(layer, "current_microbatch", 0) == 0
        manager = self.cudagraph_manager
        if hasattr(manager, "set_is_first_microbatch"):
            manager.set_is_first_microbatch(is_first)
        else:
            manager.is_first_microbatch = is_first
        return manager(self, args, kwargs)


_GRAPHED_CLASSES: dict[type, type] = {}


def _graphed_class(cls: type) -> type:
    """The subclass of ``cls`` that routes ``__call__`` through the manager."""
    if cls not in _GRAPHED_CLASSES:
        _GRAPHED_CLASSES[cls] = type(
            f"CudaGraphed{cls.__name__}", (_AttentionGraphMixin, cls), {}
        )
    return _GRAPHED_CLASSES[cls]


def _new_manager(config):
    from megatron.core.transformer.cuda_graphs import CudaGraphManager

    if "vp_stage" in inspect.signature(CudaGraphManager.__init__).parameters:
        return CudaGraphManager(config, vp_stage=None)
    return CudaGraphManager(config)


def _keep_graph_buffers_private() -> None:
    """Stop Megatron Core 0.17 from handing graph buffers to other graphs.

    After capturing a forward graph, Megatron returns its static input buffer to
    a shared pool, and the next graph with the same shape takes it over. That is
    only safe when the input is written by the previous graph's output, which
    holds for whole-layer graphs. Attention inputs come from eager code, so all
    attention graphs would share one input buffer, and each backward replay
    would read whichever layer wrote it last.

    This disables ``TensorReusePool.insert`` for the whole process and is not
    undone. That is safe because attention-only graphs are the only local graphs
    this module lets through (``wants_attention_cuda_graph`` requires scope
    ``attn``). Any code that later adds wider local graphs to the same process
    would lose buffer reuse too and must restore it. Capture-time memory is
    unaffected in practice: the pool is consulted while graphs are captured, not
    on every step.
    """
    try:
        from megatron.core.transformer.cuda_graphs import TensorReusePool
    except ImportError:
        return
    TensorReusePool.insert = lambda self, tensor: None


_GROUPED_POOL_MANAGERS: list = []


def _group_runner_mempools() -> None:
    """Give each group of graph runners its own memory pool before capture.

    Megatron captures all graphs into one pool, and a graph may reuse memory
    freed by graphs captured before it. That is only safe when graphs replay in
    the order they were recorded, and Megatron records only the first forward
    and backward of each runner.

    Combined 1F1B pairs the forward of microbatch i+1 with the backward of
    microbatch i, running layer k's forward next to layer N-1-k's backward.
    Attention in the first half of the layers runs the next forward before the
    previous backward, so it alternates between two runners; the second half
    needs one. Runners grouped by (runners in their manager, runner index)
    replay in their recorded order, so each group can share one pool.
    """
    from megatron.training import print_rank_0

    pools = {}
    group_sizes = {}
    for manager_ref in _GROUPED_POOL_MANAGERS:
        manager = manager_ref()
        if manager is None:
            continue
        runners = manager.cudagraph_runners
        for index, runner in enumerate(runners):
            key = (len(runners), index)
            if key not in pools:
                pools[key] = torch.cuda.graph_pool_handle()
            if hasattr(runner, "fwd_mempool"):
                # Megatron-LM 0.15: separate forward and backward pool attributes.
                runner.fwd_mempool = runner.bwd_mempool = pools[key]
            else:
                runner.mempool = pools[key]
            group_sizes[key] = group_sizes.get(key, 0) + 1

    print_rank_0(
        "CUDA graph mempool groups (runners per manager, runner index) -> runners: "
        + ", ".join(f"{key}: {count}" for key, count in sorted(group_sizes.items()))
    )


def _install_capture_hooks() -> None:
    """Wrap ``create_cudagraphs`` once, for everything attention graphs need at capture.

    Megatron captures every recorded graph in ``_CudagraphGlobalRecord.create_cudagraphs``.
    Around that call, one wrapper:

    * groups the runners' memory pools (see ``_group_runner_mempools``), when
      managers were registered for it;
    * collects garbage once after capture instead of once per graph. Megatron
      collects after the forward capture of the last layer and the backward
      capture of the first layer, and finds those layers only for
      ``TransformerLayer`` runners. Every attention runner therefore counts as
      both first and last, and each capture pays a full collection (about 45 s
      for 144 graphs on Qwen3-30B-A3B). The two flags also make replay clone the
      graph outputs and input grads, which attention graphs need, so they are
      cleared only while capturing.

    A single wrapper keeps the order of these steps explicit; two wrappers that
    each patched the same method would depend on the order they were installed.
    """
    from megatron.core.transformer.cuda_graphs import _CudagraphGlobalRecord

    if getattr(_CudagraphGlobalRecord, "_lumen_capture_hooks", False):
        return
    original = _CudagraphGlobalRecord.create_cudagraphs.__func__

    def create_cudagraphs(cls):
        capturing = not cls.cudagraph_created and bool(cls.cudagraph_record)
        if capturing and _GROUPED_POOL_MANAGERS:
            _group_runner_mempools()
        runners = {}
        if not cls.cudagraph_created:
            for record in cls.cudagraph_record:
                runner = record[0]
                if hasattr(runner.base_module, "_cuda_graph_layer_ref"):
                    runners[id(runner)] = runner
        flags = [(r, r.is_first_layer, r.is_last_layer) for r in runners.values()]
        for runner, _, _ in flags:
            runner.is_first_layer = runner.is_last_layer = False
        try:
            original(cls)
        finally:
            for runner, first, last in flags:
                runner.is_first_layer, runner.is_last_layer = first, last
        if flags:
            gc.collect()

    _CudagraphGlobalRecord.create_cudagraphs = classmethod(create_cudagraphs)
    _CudagraphGlobalRecord._lumen_capture_hooks = True


def enable_attention_cuda_graphs(model, config) -> int:
    """Turn Megatron's local CUDA graphs into attention-only graphs.

    Returns the number of attention modules that now replay CUDA graphs.
    """
    from megatron.core.transformer.identity_op import IdentityOp
    from megatron.core.transformer.transformer_layer import TransformerLayer
    from megatron.training import print_rank_0

    layers = [m for m in model.modules() if isinstance(m, TransformerLayer)]
    for layer in layers:
        # Delete the attribute; do not set it to None. Megatron decides whether a
        # module runs through its graph manager with
        # ``hasattr(self, "cudagraph_manager")`` (Megatron-LM 0.15 and Core 0.17
        # alike), so a None would still count as present and then be called.
        if "cudagraph_manager" in layer._modules:
            del layer.cudagraph_manager

    _keep_graph_buffers_private()
    _install_capture_hooks()
    ep_overlap = getattr(config, "overlap_moe_expert_parallel_comm", False)

    graphed = 0
    for layer in layers:
        attn = layer.self_attention
        if isinstance(attn, IdentityOp) or "cudagraph_manager" in attn._modules:
            continue
        manager = _new_manager(config)
        if ep_overlap:
            _GROUPED_POOL_MANAGERS.append(weakref.ref(manager))
        attn.cudagraph_manager = manager
        # A weakref keeps the layer out of attn._modules (no reference cycle).
        attn._cuda_graph_layer_ref = weakref.ref(layer)
        attn.__class__ = _graphed_class(type(attn))
        graphed += 1

    print_rank_0(
        f"CUDA graph (local, attn scope): {graphed} attention modules graphed; "
        f"layer-level managers removed from {len(layers)} layers (MoE stays eager)"
    )
    return graphed
