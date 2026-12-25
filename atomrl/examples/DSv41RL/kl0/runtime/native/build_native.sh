#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# Build the two native libraries of the KL=0 runtime inside the AtomRL image (no GPU needed):
#   runtime/build/slot34c_v2_ext.so  multi-stream expert backward (slot34c_v4.py loads it; KL_SLOT34C_SO)
#   runtime/native/libmhc_k12.so     byte-equal mHC kernel for <= 512 rows (k12.py loads it; K12_LIB)
# Flags: torch.utils.cpp_extension defaults plus -O2 -Wall (slot34c), aiter's JIT flags for mega_mhc (k12,
# see build_k12.sh). Only gfx950 is built for k12.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
runtime="$(dirname "$here")"
mkdir -p "$runtime/build"
python3 - "$here/slot34c_v2.cpp" "$runtime/build" <<'PY'
import sys
import torch
from torch.utils.cpp_extension import load

assert torch.version.hip, torch.__version__
mod = load(name="slot34c_v2_ext", sources=[sys.argv[1]], build_directory=sys.argv[2],
           extra_cflags=["-O2", "-Wall"], with_cuda=False, verbose=False)
print("built", mod.__file__, "entry points", sorted(k for k in dir(mod) if not k.startswith("_")))
PY
bash "$here/build_k12.sh"
