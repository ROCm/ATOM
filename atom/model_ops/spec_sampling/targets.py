# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The GPUs the lossless sampling kernels (the DSpark draft's and the ratio
verify's) are written for, their primitives picking the target's own
instructions and wave (`atom.mono.device.target`): every build key a
deployment requests compiles on each and passes the mono build gate there
(tests/compile_only/test_spec_sampling_builds_on_every_target.py). Plain
Python, without FlyDSL."""

IMPLEMENTED_ARCHS = ("gfx942", "gfx950", "gfx1250")

#: The vocab shard `RACE_MAX_ROWS` was measured on: DSv4.1's 129280 ids at TP8.
RACE_REF_SHARD = 16160

# Explicit opt-in enables compiled targets pending hardware qualification.
DEFAULT_RACE_ARCHS = ("gfx950",)

#: Dense Race uses four native waves per CTA and system-scope peer flags.
RACE_ARCHS = ("gfx950", "gfx1250")
