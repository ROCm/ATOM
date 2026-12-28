# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Per-step draft verification shared by the logits and fused head paths."""

from typing import NamedTuple

from atom.model_ops.spec_sampling.verify.race_verify import RaceVerify
from atom.model_ops.spec_sampling.verify.ratio_verify import RatioVerifyInputs


class VerifyStep(NamedTuple):
    """An immutable snapshot of the staged q rows and optional dense draft."""

    ratio: RatioVerifyInputs
    race: RaceVerify | None = None

    def finish(self, logits, target, bonus, renorm, out, outcome):
        """Complete dense requests once, preserving sparse and greedy results."""
        if self.race is not None:
            self.race.fixup(logits, target, bonus, renorm, self.ratio, out, outcome)
