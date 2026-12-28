# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The worker half of capability discovery.

Reached as ``collective_rpc("get_worker_capabilities")``, so the answer arrives
by the same path the caller will later use to drive whatever it negotiates. A
rank that cannot answer is therefore a rank that cannot be driven, which is the
useful failure.
"""

import logging

from atom.model_engine.capabilities import (
    CHECKPOINT_FORMAT_WEIGHT_UPDATE_FEATURE,
    COLLECTIVE_RPC_PROTOCOL_VERSION,
    DRAFT_WEIGHT_RELOAD_FEATURE,
    KV_RELEASE_FEATURE,
    RDMA_WEIGHT_RECEIVE_FEATURE,
    WEIGHT_RELEASE_FEATURE,
    WEIGHT_RELOAD_FEATURE,
)
from atom.model_engine.collective_rpc import (
    COLLECTIVE_RPC_METHODS,
    WeightReloadRefused,
)
from atom.rollout.memory_manager import (
    kv_release_refusal,
    sleep_keeps_memory_resident,
    weight_release_refusal,
)

logger = logging.getLogger("atom")


class CapabilityProviderMixin:
    """Lets a ModelRunner describe itself to a negotiating caller.

    Its host gives it the weight-sync refusals it reports: ``_reload_refusal`` and
    ``_checkpoint_format_refusal`` (``ReloadPolicyMixin``) and
    ``_rdma_receive_refusal`` (``RDMAWeightReceiverMixin``).
    """

    def get_worker_capabilities(self) -> dict:
        """Report this rank's protocol version, position, and what it supports,
        with the reason for each weight sync or release it cannot take
        (``unavailable``).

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
        # Engine-side (AsyncLLMEngine.pause_generation), reported here so a
        # caller has one place to ask what this ATOM supports.
        features.add("pause_generation")
        unavailable = {}

        def report(feature, reason):
            if reason is None:
                features.add(feature)
            else:
                unavailable[feature] = reason

        reload_refusal = self._reload_refusal()
        report(WEIGHT_RELOAD_FEATURE, reload_refusal)
        report(RDMA_WEIGHT_RECEIVE_FEATURE, self._rdma_receive_refusal())
        # Only a runner that drafts has a draft to reload; reporting it for the
        # rest would put a refusal in every plain run's READY.
        if getattr(self, "drafter", None) is not None:
            report(DRAFT_WEIGHT_RELOAD_FEATURE, self._draft_reload_refusal())
        report(
            CHECKPOINT_FORMAT_WEIGHT_UPDATE_FEATURE, self._checkpoint_format_refusal()
        )
        # A resident sleep is allowed but frees neither resource. Only a
        # sleep that discards weights needs a way to rewrite them on wake.
        if not sleep_keeps_memory_resident(self):
            report(KV_RELEASE_FEATURE, kv_release_refusal(self))
            report(
                WEIGHT_RELEASE_FEATURE,
                reload_refusal or weight_release_refusal(self),
            )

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

    def _draft_reload_refusal(self) -> str | None:
        """Why this rank cannot reload a draft in place, or None when it can.

        A joint (target + draft) publication starts with the policy half, so a
        rank that cannot take the draft half must refuse before the policy half
        arms the joint fence it could never lift.

        Only ``WeightReloadRefused`` is a refusal. Anything else the probe raises
        propagates and fails READY: this runs only when a drafter exists, where
        a broken draft lookup is a launch error, not a capability to report.
        """
        probe = getattr(self, "_draft_model_for_update", None)
        if not callable(probe):
            return "this runner has no draft weight update path"
        try:
            probe()
        except WeightReloadRefused as exc:
            return str(exc)
        return None

    def _holds_fp8_weights(self) -> bool:
        """Whether any loaded parameter is one a weight update requantizes.

        Asked of the weights, through the updater's own test
        (``_requantized_on_sync``, which the refusal before a sync and the
        expert writes read too), not of whether that test exists: every
        RLHFModelRunner inherits it, quantised or not. A model a sync writes
        in part (``partial_sync``) takes no base weight, FP8 or not.
        """
        if getattr(getattr(self, "model", None), "partial_sync", None) is not None:
            return False
        requantized = getattr(self, "_requantized_on_sync", None)
        modules = getattr(getattr(self, "model", None), "modules", None)
        if not callable(requantized) or not callable(modules):
            return False
        return any(
            requantized(module, name, param)
            for module in modules()
            for name, param in module.named_parameters(recurse=False)
        )
