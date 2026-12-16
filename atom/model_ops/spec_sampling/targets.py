# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The GPUs the lossless sampling kernels (the DSpark draft's and the ratio
verify's) are written and checked for: every build key a deployment requests
compiles there, its primitives picking the target's own instructions
(`atom.mono.device.target`). Plain Python, without FlyDSL."""

IMPLEMENTED_ARCHS = ("gfx942", "gfx950", "gfx1250")
