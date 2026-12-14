# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The worker half of capability discovery.

Reached as ``collective_rpc("get_worker_capabilities")``, so the answer arrives
by the same path the caller will later use to drive whatever it negotiates. A
rank that cannot answer is therefore a rank that cannot be driven, which is the
useful failure.
"""

import logging

from torch import nn

from atom.model_engine.capabilities import (
    COLLECTIVE_RPC_PROTOCOL_VERSION,
    RDMA_WEIGHT_RECEIVE_FEATURE,
    WEIGHT_RELOAD_FEATURE,
)
from atom.model_engine.collective_rpc import COLLECTIVE_RPC_METHODS

logger = logging.getLogger("atom")


class CapabilityProviderMixin:
    """Lets a ModelRunner describe itself to a negotiating caller."""

    def get_worker_capabilities(self) -> dict:
        """Report this rank's protocol version, position, and what it supports,
        with the reason for each weight sync it cannot take (``unavailable``).

        Returns a plain dict rather than a dataclass so the reply stays
        picklable across the worker boundary without the engine and the worker
        having to agree on a class definition.
        """
        # The fixed list collective_rpc runs, not a dir() sweep: that would
        # advertise every private helper, turn any refactor into a capability
        # change, and offer methods that are not safe to call from outside.
        methods = sorted(
            name
            for name in COLLECTIVE_RPC_METHODS
            if callable(getattr(self, name, None))
        )

        features = set()
        # Reported as features rather than inferred by the caller from a method
        # name, because "the method exists" and "the feature works here" differ:
        # an FP8 runner has the same methods as a BF16 one.
        if getattr(self, "_true_vocab_size", 0):
            features.add("vocab_masking")
        if self._holds_fp8_weights():
            features.add("fp8_weight_update")
        if self._takes_checkpoint_format_weights():
            features.add("checkpoint_format_weight_update")
        if "routed_experts" in getattr(self, "token_rows", ()):
            features.add("return_routed_experts")
        # From the config: one rank copies the selections out, every rank
        # computes the same ones, and a caller needs every rank to agree.
        if getattr(getattr(self, "config", None), "enable_return_indexer_topk", False):
            features.add("return_indexer_topk")
        # Engine-side (AsyncLLMEngine.pause_generation), reported here so a
        # caller has one place to ask what this ATOM supports.
        features.add("pause_generation")
        # A weight sync that rewrites this model in place (direct, SHM, IPC),
        # and AsyncLLMEngine.receive_weights_rdma. The engine asks once, at
        # startup, and refuses a sync these rule out with the reason.
        unavailable = {}
        for feature, ask in (
            (WEIGHT_RELOAD_FEATURE, self._reload_refusal),
            (RDMA_WEIGHT_RECEIVE_FEATURE, self._rdma_receive_refusal),
        ):
            reason = ask()
            if reason is None:
                features.add(feature)
            else:
                unavailable[feature] = reason
        config = getattr(self, "config", None)
        parallel = getattr(config, "parallel_config", None)
        return {
            "protocol_version": COLLECTIVE_RPC_PROTOCOL_VERSION,
            "tp_rank": int(getattr(self, "rank", -1)),
            "dp_rank_local": int(getattr(parallel, "data_parallel_rank_local", 0) or 0),
            "methods": methods,
            "features": sorted(features),
            "unavailable": unavailable,
        }

    def _holds_fp8_weights(self) -> bool:
        """Whether any loaded parameter is one a weight update requantizes.

        Asked of the weights, through the updater's own test
        (``_requantized_on_sync``, which the refusal before a sync and the
        expert writes read too), not of whether that test exists: every
        RLHFModelRunner inherits it, quantised or not.
        """
        requantized = getattr(self, "_requantized_on_sync", None)
        modules = getattr(getattr(self, "model", None), "modules", None)
        if not callable(requantized) or not callable(modules):
            return False
        return any(
            requantized(module, name, param)
            for module in modules()
            for name, param in module.named_parameters(recurse=False)
        )

    def _takes_checkpoint_format_weights(self) -> bool:
        """Whether every layer can restore its load-time state after a
        checkpoint-format sync (`atom.rollout.checkpoint_sync`)."""
        target = getattr(self, "_sync_target_model", None)
        model = target() if callable(target) else getattr(self, "model", None)
        if not isinstance(model, nn.Module):
            return False
        from atom.rollout.checkpoint_sync import unsupported_layouts

        reasons = unsupported_layouts(model)
        if reasons:
            logger.debug(
                "checkpoint-format weight sync unavailable:\n  %s",
                "\n  ".join(reasons),
            )
        return not reasons
