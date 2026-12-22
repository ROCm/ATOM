#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# Build libmhc_k12.so inside the atomrl image (CPU only). Run from the k12 directory.
# Flags = aiter JIT build_module() for module_mega_mhc_stream_h5120 on HIP 7.2 / gfx950
# (aiter/jit/core.py flags_cc + flags_hip, optCompilerConfig.json flags_extra_hip), plus -fPIC -shared.
# -mllvm -amdgpu-coerce-illegal-types=1 is left out: this clang rejects it, and aiter's JIT skips it too.
set -euo pipefail
cd "$(dirname "$0")"
AITER_DIR="${AITER_DIR:-/app/aiter-test}"
python3 gen_k12.py "$AITER_DIR/csrc/kernels/mega_mhc.cu" .
rev=$(cd /tmp && python3 -c 'import sys; sys.path.insert(0, "'"$AITER_DIR"'"); from aiter.jit.core import check_LLVM_MAIN_REVISION as f; print(f())' 2>/dev/null | tail -1) || rev=
[[ $rev =~ ^[0-9]+$ ]] || { echo "LLVM_MAIN_REVISION probe failed: '$rev'"; exit 2; }
flags=(-O3 -std=c++20 -Wno-unknown-warning-option -DENABLE_CK=1 -DENABLE_ROPE_POSITIONS_INT32=0
  -DLEGACY_HIPBLAS_DIRECT -DUSE_PROF_API=1 -D__HIP_PLATFORM_HCC__=1 -D__HIP_PLATFORM_AMD__=1
  -U__HIP_NO_HALF_CONVERSIONS__ -U__HIP_NO_HALF_OPERATORS__ -Wno-unused-result -Wno-switch-bool
  -Wno-vla-cxx-extension -Wno-undefined-func-template -Wno-macro-redefined
  -Wno-missing-template-arg-list-after-template-kw -fgpu-flush-denormals-to-zero
  -DDLLVM_MAIN_REVISION=$rev
  -mllvm --amdgpu-kernarg-preload-count=32 -mllvm --lsr-drop-solution=1 -fno-offload-uniform-block
  -mllvm -enable-post-misched=0 -mllvm -amdgpu-early-inline-all=true -mllvm -amdgpu-function-calls=false
  -D__Float4_e2m1fn_x2
  -DMHC_HIDDEN=5120 -DOPUS_FP32_to_BF16_DEFAULT=5 -gline-tables-only --offload-arch=gfx950
  -I"$AITER_DIR/csrc/include" -I.)
printf '%s\n' "${flags[@]}" > build_flags.txt
/opt/rocm/bin/hipcc "${flags[@]}" -fPIC -shared mhc_k12.cu -o libmhc_k12.so
nm -D --undefined-only libmhc_k12.so | grep -v -E ' (hip|__hip|_Z|__cxa|__gxx|__stack|memcpy|memset|strlen|malloc|free|abort|_ITM|__gmon|getenv|__cxa_finalize)' || true
/opt/rocm/llvm/bin/clang-offload-bundler --list --type=o --input=libmhc_k12.so 2>/dev/null || true
/opt/rocm/bin/roc-obj-ls libmhc_k12.so 2>/dev/null || true
sha256sum mega_mhc_device.inc k12_k1.inc libmhc_k12.so
echo BUILD_OK
