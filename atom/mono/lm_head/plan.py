# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Plan the builds of a sharded verify head from its config or bound weights."""

from collections.abc import Callable
from typing import NamedTuple

from atom.model_ops.verify_ids import HEAD_SAMPLING_SEED
from atom.mono.lm_head.dot import task_count
from atom.mono.lm_head.kernel import PicksBuild, max_num_tokens_per_launch
from atom.mono.lm_head.ratio_launch import RatioHeadBuild
from atom.mono.lm_head.ratio_plan import RatioVerifyBuild
from atom.mono.runtime.consensus import MonoUnsupported
from atom.sampling_params import SAMPLER_EPS


class RatioTuning(NamedTuple):
    """Weight staging for one scheduled verify width."""

    direct: bool = False
    prefetch: int = 16


class RatioSchedule(NamedTuple):
    """Additional ratio capacity and optional per-width weight staging."""

    max_num_tokens: int = 0
    tuning: Callable[[int], RatioTuning] | None = None


NO_RATIO = RatioSchedule()


class VerifyHeadPlan:
    """Whole requests within the head's buffers, in increasing width order.
    A width can serve picks and ratio independently. Ratio requires every
    filter variant at that width. The per-rank build gate runs later."""

    def __init__(
        self,
        *,
        vocab_shard_size: int,
        hidden: int,
        tp_size: int,
        max_num_tokens: int,
        norm_eps: float | None,
        num_tokens_per_req: int,
        ratio_builds: tuple[RatioVerifyBuild, ...],
        reuse_weight: bool = False,
        ratio_schedule: RatioSchedule = NO_RATIO,
    ):
        assert num_tokens_per_req > 0
        assert len({b.race for b in ratio_builds}) <= 1, "one shared peer layout"
        assert all(b.slots_per_req == num_tokens_per_req for b in ratio_builds)
        picks_limit = max_num_tokens_per_launch(
            max_num_tokens, tp_size, vocab_shard_size, hidden
        )
        # Only picks need a lane per (token, rank). Ratio needs a norm
        # CTA per token and gates its stage resources per build.
        self.max_num_tokens = picks_limit
        if ratio_builds:
            assert (
                len({b.num_q_candidates for b in ratio_builds}) == 1
            ), "one shared q layout"
            self.max_num_tokens = min(
                task_count(vocab_shard_size, hidden),
                max(max_num_tokens, ratio_schedule.max_num_tokens),
            )
        self.widths = range(
            num_tokens_per_req, self.max_num_tokens + 1, num_tokens_per_req
        )
        self.picks: dict[int, PicksBuild] = {}
        self.ratio: dict[int, tuple[RatioHeadBuild, ...]] = {}
        dot = {
            "vocab_shard_size": vocab_shard_size,
            "hidden": hidden,
            "tp_size": tp_size,
            "max_num_tokens": self.max_num_tokens,
            "norm": norm_eps is not None,
            "eps": 0.0 if norm_eps is None else float(norm_eps),
            "reuse_weight": reuse_weight,
        }
        for num_tokens in self.widths:
            if num_tokens > picks_limit:
                break
            try:
                self.picks[num_tokens] = PicksBuild(
                    **dot,
                    num_tokens=num_tokens,
                    num_tokens_per_req=num_tokens_per_req,
                    greedy_eps=SAMPLER_EPS,
                    seed=HEAD_SAMPLING_SEED,
                )
            except MonoUnsupported:
                # The picks' sampling scratch need not fit for ratio to fit.
                pass
        if ratio_builds:
            for num_tokens in self.widths:
                try:
                    tune = ratio_schedule.tuning
                    options = tune(num_tokens) if tune is not None else RatioTuning()
                    self.ratio[num_tokens] = tuple(
                        RatioHeadBuild(
                            **dot,
                            num_tokens=num_tokens,
                            ratio=variant,
                            direct=options.direct,
                            prefetch=options.prefetch,
                        )
                        for variant in ratio_builds
                    )
                except MonoUnsupported:
                    # Never publish a subset of the width's variants.
                    continue

    def keys(self) -> tuple[tuple[PicksBuild, ...], tuple[RatioHeadBuild, ...]]:
        """The model plan's separate picks and ratio families."""
        return tuple(self.picks.values()), tuple(
            key for variants in self.ratio.values() for key in variants
        )

    def picks_keys(self, num_tokens: int) -> tuple[PicksBuild]:
        """The one build prepared for an admitted picks width."""
        return (self.picks[num_tokens],)

    def preload_keys(self) -> list[PicksBuild | RatioHeadBuild]:
        """Widest width first, picks before ratio within a width."""
        keys = []
        for num_tokens in reversed(self.widths):
            if num_tokens in self.picks:
                keys.append(self.picks[num_tokens])
            keys.extend(self.ratio.get(num_tokens, ()))
        return keys
