# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Which Kimi-K3 forwards take the mono path.

K3's registered class (``KimiK3ForConditionalGeneration``) is an uncompiled
wrapper, but the routing still cannot sit in its forward without editing a file
whose layer stack is ``@support_torch_compile``-decorated. So the installer
wraps the loaded model after load, the way V4.1's does
(``models.registry.mono_decode_installers``), and every other attribute passes
through to it. Nothing in ``atom/models/kimi_k3/model.py`` changes.

The configuration is checked once (``config.config_refusal``). A step is then
routed only when it is a pure, uniform speculative verify or plain decode of at
most ``MAX_ROWS`` rows (``plan.step_shape``). Every per-step input read here is
TP-uniform: gfx950 kernels wait in-kernel on every peer, while gfx1250 submits
the same ordered RCCL collectives on every rank. Ranks that disagreed could
therefore hang either path (a per-rank flag such as ``is_dummy_run`` must never
gate this).
"""

import logging

import torch
from torch import nn

from atom.models.kimi_k3.mono.config import config_refusal
from atom.models.kimi_k3.mono.plan import kda_metadata, step_shape
from atom.mono.runtime.consensus import MonoUnsupported
from atom.mono.runtime.route import LazyRunner
from atom.utils import envs
from atom.utils.forward_context import get_forward_context

logger = logging.getLogger("atom")


class MonoDecodeModel(nn.Module):
    """The loaded K3 model, with its supported steps routed to mono."""

    def __init__(self, model: nn.Module, drafter=None, metadata_builder=None) -> None:
        super().__init__()
        self.model = model

        # Created on its first eligible step outside a graph capture
        # (``LazyRunner``: the allocation and the peer handshake cannot be
        # captured), then each width prepared on its first step. The import
        # sits in the factory rather than at module scope for the same
        # reason: resolving this installer must not pull ``runner`` -- and
        # through it K1/K2 and FlyDSL, 97 modules -- before
        # ``config_refusal`` can turn mono down. FlyDSL is not a declared
        # dependency, so a deployment without it would otherwise fail at
        # import even with ``ATOM_MONO_ENABLE=0``.
        # ``glm52/mono/kernels/__init__`` keeps its GPU wrappers lazy for
        # the same reason.
        def _build_runner():
            # An absent FlyDSL must refuse, not raise: `LazyRunner.ready`
            # catches only `MonoUnsupported`, so a bare ImportError here would
            # escape it and abort the decode warmup instead of leaving the
            # deployment on the production path. Converted at the import, which
            # is before this runner reaches any collective, so every rank
            # refuses at the same point.
            try:
                from aiter.jit.utils.chip_info import get_gfx

                if get_gfx() == "gfx1250":
                    from atom.models.kimi_k3.mono.runner_gfx1250 import (
                        K3Gfx1250MonoDecodeRunner as Runner,
                    )
                else:
                    from atom.models.kimi_k3.mono.runner import (
                        K3MonoDecodeRunner as Runner,
                    )
            except ImportError as error:
                raise MonoUnsupported(f"mono kernels unavailable: {error}") from error

            return Runner(model, drafter, metadata_builder)

        self._mono = LazyRunner(_build_runner, "Kimi-K3 mono decode")
        self._declines: set[str] = set()

    def _qlen(self, input_ids, intermediate_tensors, inputs_embeds) -> int | None:
        """This step's uniform query length if mono serves it, else None.

        A step turned away says so once per distinct reason: mono serving
        nothing and mono serving everything look the same from the outside.
        """
        if intermediate_tensors is not None or inputs_embeds is not None:
            return self._declined("pipeline or embedding input")
        context = get_forward_context()
        if context.context is None or context.context.is_prefill:
            return self._declined("prefill")
        if getattr(context, "ubatch_slices", None) is not None:
            return self._declined("TBO micro-batches")
        qlen, why = step_shape(kda_metadata(context), input_ids.numel())
        return qlen if qlen is not None else self._declined(why)

    def _declined(self, why: str) -> None:
        if why not in self._declines:
            self._declines.add(why)
            logger.info("Kimi-K3 mono decode declined a step: %s", why)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds=None,
    ):
        qlen = self._qlen(input_ids, intermediate_tensors, inputs_embeds)
        # collective: the runner and this step's kernels are built on every
        # rank, so the row count and the query length must be TP-uniform
        served = qlen is not None and self._mono.ready(input_ids.numel(), qlen)
        if served:
            return self._mono_forward(input_ids, positions, qlen)
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def _mono_forward(self, input_ids, positions, qlen):
        return self._mono.runner.forward(input_ids, positions, qlen)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.model.compute_logits(hidden_states)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.model, name)


def install_mono_decode(
    model: nn.Module, atom_config, drafter, *, metadata_builder=None
) -> nn.Module:
    """``model`` wrapped for K3 mono decode, or ``model`` itself when this
    deployment is one mono does not serve. K2-DP, the TP 1 rank's fused latent
    projections inside the production MoE layers, is bound first and on its own
    switch (``k2_dp.install_k2_dp``): the TP8 mono below refuses those
    deployments anyway."""
    if envs.ATOM_KIMI_MONO_DP:
        from atom.models.kimi_k3.mono.dp_tpmoe import install_dp_tpmoe
        from atom.models.kimi_k3.mono.k2_dp import install_k2_dp

        install_k2_dp(model, atom_config)
        # The DP TP-sliced MoE: the blocks whose slice planes were cut at load
        # (part "tpmoe" of ATOM_KIMI_MONO_DP_PARTS).
        install_dp_tpmoe(model, atom_config)
    why = config_refusal(atom_config)
    if why is not None:
        logger.info("Kimi-K3 mono decode off: %s", why)
        return model
    try:
        from atom.mono.dsa_indexer.bind import (
            indexer_modules,
            prepare_weights,
            routing_refusal,
        )
    except ImportError as error:
        logger.info("Kimi-K3 mono decode off: mono kernels unavailable: %s", error)
        return model
    inner = getattr(getattr(model, "language_model", model), "model", None)
    if inner is None:
        logger.info("Kimi-K3 mono decode off: model has no layer stack")
        return model
    indexers = indexer_modules(inner)
    why = routing_refusal(atom_config, indexers)
    if why:
        logger.info("Kimi-K3 mono indexer off: %s", why)
    else:
        prepare_weights(indexers)
    logger.info(
        "Kimi-K3 mono decode wrapper installed (TP%d)", atom_config.tensor_parallel_size
    )
    return MonoDecodeModel(model, drafter, metadata_builder)
