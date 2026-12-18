# Keep the release reproducible on the ROCm 7.2.4 / PyTorch 2.10 stack.
# The digest prevents this historical tag from being moved underneath us.
ARG BASE_IMAGE="rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.10.0@sha256:4449f856653602317e4101a76fce599c7fcd58ccec2e539951fce5f73083179e"
ARG GPU_ARCH="gfx942;gfx950"
# LMCache wheel image (FROM scratch, one wheel at /), pinned by digest. See the
# LMCache section of atom_image.
ARG LMCACHE_WHEEL_IMAGE="rocm/atom-dev:lmcache-v0.5.6.dev139-gf22dec28-rocm-torch210@sha256:deee808c0b7c461459acffc3fafd45c7bc994e886874c18e92a09d3e95ebf98c"
# ROCm 10 flavor: pass --build-arg BASE_IMAGE=rocm10-base to build the whole
# image on the pip-installed ROCm 10 SDK below instead of the rocm/pytorch
# apt image. All ROCm 10 component versions are ARGs, so moving the pin only
# changes build-args (see ROCM_INDEX_URL / ROCM_SDK_VERSION).
ARG BASE_IMAGE_ROCM10="ubuntu:24.04"

# ====================================================================
# ATOM image: multi-stage parallel build
#
# BuildKit runs independent builder stages in parallel:
#   base ──┬── build_rccl  ──┐
#          └── build_aiter ──┴── atom_image (merge builders + install MORI/ATOM)
#
# Triton is NOT built from source: the base stage provides it (the pinned AMD
# wheel on the rocm/pytorch line, the SDK wheel on rocm10), and both AITER
# installs keep it via AITER_USE_SYSTEM_TRITON=1. The previous build_triton
# stage that compiled ROCm/triton release/internal/3.5.x has been removed.
# ====================================================================

# --------------------------------------------------------------------
# Stage -1: ROCm 10 base (pip SDK assembly on plain Ubuntu).
#
# Assemble the ROCm 10 stack from AMD's stable wheel channel instead of a
# rocm/pytorch apt image (the TheRock distribution model: ROCm ships as pip
# wheels, installed into site-packages rather than /opt/rocm). Ported from
# sglang's docker/rocm.Dockerfile rocm1000-base stage.
#
# Version policy: always an exact ROCM_SDK_VERSION, from whichever channel
# ROCM_INDEX_URL names. The stable channel carries GA versions (10.0.0 is the
# combination sglang validated); the rc channel carries release candidates; the
# nightly channel carries dated builds.
#
# The ROCm 10 line pins a *release candidate*, 10.3.0rc0, which is unusual and
# deliberate. It needs, and no GA release carries yet:
#   - the device-memory queue signal work (rocm-systems #12988/#13424/#13507,
#     default on since #15318): absent from 10.2 GA -- verified down to the
#     shipped libamdhip64.so -- and without it MI355X decode pays 8-12%;
#   - rocm-systems #15732: before it, HIP creates a queue on every visible GPU
#     at init, and TP8 decode on MI355X runs 4-100x slower (nightlies up to
#     10.3.0a20261120);
#   - rocm-systems #16927: before it, a pageable H2D hipMemcpyAsync waits for
#     the whole stream (nightlies up to 10.3.0a20261128).
# 10.3.0rc0 (rocm-systems 9221159f) carries all three. Unlike a nightly, which
# the channel drops after ~90 days, the rc channel still serves 10.1.0rc0 and
# 10.2.0rc0. Move to 10.3 GA once it ships.
#
# Python 3.12 (Ubuntu 24.04 default): the wheel channel publishes cp312 for
# the whole stack; torch 2.11+rocm10.0.0 is the version sglang validated.
# --------------------------------------------------------------------
FROM ${BASE_IMAGE_ROCM10} AS rocm10-base

# Redeclare the global selector here so --build-arg GPU_ARCH lands in this
# stage too; every device payload below is derived from it.
ARG GPU_ARCH

# ROCM_TRITON_VERSION rather than TRITON_VERSION to leave room for a
# stage-local TRITON_VERSION without a --build-arg landing on both.
ARG ROCM_SDK_VERSION="10.0.0"
ARG ROCM_TORCH_VERSION="2.11.0"
ARG ROCM_TORCHVISION_VERSION="0.26.0"
ARG ROCM_TORCHAUDIO_VERSION="2.11.0"
ARG ROCM_TRITON_VERSION="3.8.0+git4cff872c"
ARG ROCM_INDEX_URL="https://stable.repo.amd.com/rocm/whl-next/"
# ENV (not just ARG) so downstream stages (base, atom_image, ...) can pass it
# as --extra-index-url when resolving packages whose only home is the AMD
# channel (e.g. torch's Requires-Dist: triton==<local rocm version>).
ENV ROCM_INDEX_URL=${ROCM_INDEX_URL}
# Every ROCm component above is an ARG, so a future ROCm line (10.1 and on)
# is a set of --build-arg values -- a base version, an index URL -- and not a
# new stage. The nightly channel prunes old date-stamped builds, so such a
# line has to resolve its versions at build time rather than pin them.
#
# Note the torch trio is pinned separately from the SDK: one nightly date
# publishes several torch lines side by side (2.13, 2.14, 2.15, 2.16.0a0 against
# the same SDK), so the SDK version alone does not determine them.

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
        git \
        gnupg \
        libstdc++-12-dev \
        python-is-python3 \
        python3 \
        python3-dev \
        python3-pip \
        python3.12-venv \
        wget \
    && rm -rf /var/lib/apt/lists/*

ENV VIRTUAL_ENV=/opt/venv
RUN python3 -m venv "$VIRTUAL_ENV"
ENV PATH="$VIRTUAL_ENV/bin:$PATH"
RUN python3 -m pip install --no-cache-dir -U pip setuptools setuptools_scm wheel

# Unlike the sglang rocm1000 flavors (one device payload per image), the ATOM
# release image is a single multi-arch image: GPU_ARCH="gfx942;gfx950" gets a
# device payload for every listed arch. Loop over GPU_ARCH_LIST so adding an
# arch stays a GPU_ARCH change, not a new package list.
RUN set -eux; \
    for arch in $(printf '%s' "${GPU_ARCH}" | tr ';' ' '); do \
        python3 -m pip install --no-cache-dir \
            --index-url ${ROCM_INDEX_URL} \
            "rocm-sdk-device-${arch}==${ROCM_SDK_VERSION}" \
            "amd-torch-device-${arch}==${ROCM_TORCH_VERSION}+rocm${ROCM_SDK_VERSION}" \
            "amd-torchvision-device-${arch}==${ROCM_TORCHVISION_VERSION}+rocm${ROCM_SDK_VERSION}"; \
    done; \
    # Triton pin is conditional: torch's own metadata pins an exact triton
    # (e.g. torch 2.12.0+rocm10.1.0a20260907 depends on
    # triton==3.8.0+git4cff872c.rocm10.1.0a20260907), and a mismatched explicit
    # pin makes pip die with ResolutionImpossible. On the nightly channel the
    # triton commit drifts independently of torch, so an empty
    # ROCM_TRITON_VERSION means "let torch's dependency decide" — the only
    # source of truth that cannot conflict.
    if [ -n "${ROCM_TRITON_VERSION}" ]; then \
        TRITON_SPEC="triton==${ROCM_TRITON_VERSION}.rocm${ROCM_SDK_VERSION}"; \
    else \
        TRITON_SPEC="triton"; \
    fi; \
    python3 -m pip install --no-cache-dir \
        --index-url ${ROCM_INDEX_URL} \
        "rocm-sdk-core==${ROCM_SDK_VERSION}" \
        "rocm-sdk-libraries==${ROCM_SDK_VERSION}" \
        "rocm-sdk-devel==${ROCM_SDK_VERSION}" \
        "torch==${ROCM_TORCH_VERSION}+rocm${ROCM_SDK_VERSION}" \
        "torchvision==${ROCM_TORCHVISION_VERSION}+rocm${ROCM_SDK_VERSION}" \
        "torchaudio==${ROCM_TORCHAUDIO_VERSION}+rocm${ROCM_SDK_VERSION}" \
        "${TRITON_SPEC}"; \
    for arch in $(printf '%s' "${GPU_ARCH}" | tr ';' ' '); do \
        python3 -m pip show "rocm-sdk-device-${arch}" >/dev/null; \
        python3 -m pip show "amd-torch-device-${arch}" >/dev/null; \
    done

RUN rocm-sdk init && rocm-sdk targets

# rocm-sdk init expands a devel tree that carries its own copy of libamd_smi,
# byte-identical to the one in _rocm_sdk_core that HIP loads through its RPATH.
# Since ROCM_HOME below puts the devel tree on LD_LIBRARY_PATH, the amdsmi
# python package binds that second copy while torch already holds the first,
# and two independent copies in one process each keep their own global state:
# whichever initialises second enumerates no devices. torch asks amdsmi for the
# device count before HIP, so `torch.cuda.device_count()` comes back 0 on a
# machine where hipGetDeviceCount() says 8. Collapse the duplicate so both land
# on the same library. Idempotent when the SDK already ships a symlink here.
RUN set -eux; \
    SP="$VIRTUAL_ENV/lib/python3.12/site-packages"; \
    CORE=$(ls "$SP"/_rocm_sdk_core/lib/libamd_smi.so.* 2>/dev/null | head -1); \
    DEVEL="$SP/_rocm_sdk_devel/lib/libamd_smi.so"; \
    if [ -n "${CORE}" ] && [ -e "${DEVEL}" ] && [ ! -L "${DEVEL}" ]; then \
        ln -sf "${CORE}" "${DEVEL}"; \
        echo "linked ${DEVEL} -> ${CORE}"; \
    fi

ENV ROCM_HOME=$VIRTUAL_ENV/lib/python3.12/site-packages/_rocm_sdk_devel
ENV ROCM_PATH=$ROCM_HOME
# 10.3.0rc0 moves hipCUB / rocPRIM / libhipcxx under include/hipccl (with
# include/hipcub a symlink into it); hipCUB then looks for <cuda/std/...> and
# fails "libhipcxx could not be found" unless include/hipccl is searched too.
# A missing directory here is harmless on SDKs without that layout.
ENV CPATH=$ROCM_HOME/include:$ROCM_HOME/include/hipccl
ENV LIBRARY_PATH=$ROCM_HOME/lib
ENV LD_LIBRARY_PATH=$ROCM_HOME/lib
RUN echo 'export PATH=$ROCM_HOME/llvm/bin:$ROCM_HOME/bin:$PATH' >> /etc/bash.bashrc

# The SDK's hsakmtTargets.cmake hardcodes /usr/lib64/libc.so from its own build
# host; Ubuntu keeps libc in /lib/x86_64-linux-gnu, so cmake would otherwise
# fail with "ninja: error: /usr/lib64/libc.so missing and no known rule to make it".
RUN mkdir -p /usr/lib64 && ln -sf /lib/x86_64-linux-gnu/libc.so /usr/lib64/libc.so

# ROCm lives in site-packages here, but AITER shells out to
# /opt/rocm/llvm/bin/amdgpu-arch at runtime to pick DEFAULT_GPU_ARCH, RCCL's
# install.sh and Mooncake's cmake both expect /opt/rocm, and the amdsmi pip
# install below refers to /opt/rocm/share/amd_smi.
RUN ln -s ${ROCM_HOME} /opt/rocm

# Device-memory queue signals are gated on no profiler tool being attached: the
# host writes those signals through the BAR, and a tool's host atomics on them
# are not atomic over PCIe. rocprofiler-register attaches on import of torch, so
# a torch stack silently loses the optimisation even where DEBUG_CLR_DEV_SIGNALS
# defaults on -- measured on 10.3.0a20261118 and 10.3.0rc0: queue signals 0
# (profiler tool: 1) by default, 1 once this is 0. docker-release.yaml passes 0 so the image
# carries the fix. Anything that needs rocprof/kineto sets 1 at runtime: an
# ATOM server with --torch-profiler-dir does it for its own workers
# (atom/process_env.py torch_profiler_env); under the vLLM / SGLang plugins the
# host starts the workers, so a profiling user sets it there. At 0 a torch
# profiler trace silently carries no GPU kernels.
#
# "1" and unset behave identically. Never pass an empty value: an empty
# ROCPROFILER_REGISTER_ENABLED makes device init fail with hipErrorInvalidDevice.
ARG ROCPROFILER_REGISTER_ENABLED="1"
ENV ROCPROFILER_REGISTER_ENABLED=${ROCPROFILER_REGISTER_ENABLED}

# amdsmi: the pip SDK (unlike the rocm/pytorch apt images) does not preinstall
# the AMD SMI python package; ATOM's numa_utils imports it. The SDK's
# share/amd_smi dir carries a pip-installable package on the stable channel,
# but the 10.1 nightly SDK dropped it (no setup.py/pyproject.toml), and the
# PyPI amdsmi wheel (7.0.2) is ABI-incompatible with the 10.1 nightly SDK's
# libamd_smi.so (undefined symbol amdsmi_set_gpu_clk_range). amdsmi only backs
# numa_utils' NUMA topology detection — an optional path — so a failed import
# is a warning, never a build failure. The stable line still installs and
# imports it cleanly.
# Do NOT fall back to the PyPI amdsmi wheel when the SDK package is absent:
# PyPI amdsmi 7.0.2 is ABI-incompatible with the 10.1 nightly SDK's
# libamd_smi.so (undefined symbol amdsmi_set_gpu_clk_range), and once
# installed it poisons every import that touches amdsmi — including torch's
# own import chain (the base tripwire died on it). Absent SDK package = no
# amdsmi; numa_utils' amdsmi path degrades gracefully at runtime.
RUN if [ -f /opt/rocm/share/amd_smi/setup.py ] || [ -f /opt/rocm/share/amd_smi/pyproject.toml ]; then \
        cd /opt/rocm/share/amd_smi && python3 -m pip install --no-cache-dir .; \
    else \
        echo "WARNING: SDK share/amd_smi not pip-installable on this SDK; skipping amdsmi (numa_utils amdsmi path will be unavailable)"; \
    fi; \
    if python3 -c "import amdsmi" 2>/dev/null; then \
        echo "amdsmi ok"; \
    else \
        echo "amdsmi absent on this SDK (expected on 10.1 nightly)"; \
    fi

# Keep pip from resolving the ROCm torch stack away to PyPI CUDA builds in any
# later pip install (AITER requirements, MORI, ATOM deps, ...). The local
# +rocm10.x version numbers lose to plain "torch==X" specs from PyPI unless
# constrained. Deliberately shipped in the image (not just build-time) so user
# pip installs stay on the ROCm stack too. Only the torch trio is named.
ENV PIP_CONSTRAINT="/etc/atom/constraints/torch-rocm.txt"
RUN mkdir -p /etc/atom/constraints && \
    python3 -m pip freeze | grep -E '^(torch|torchvision|torchaudio)(==| @ )' \
        > /etc/atom/constraints/torch-rocm.txt && \
    cat /etc/atom/constraints/torch-rocm.txt

# --------------------------------------------------------------------
# Stage 0: Common base (apt + pip foundations, shared by all builders)
# --------------------------------------------------------------------
FROM ${BASE_IMAGE} AS base

ARG GPU_ARCH
ARG BASE_IMAGE
ENV GPU_ARCH_LIST=$GPU_ARCH
ENV PYTORCH_ROCM_ARCH=$GPU_ARCH
# Stamp the chosen base so later stages can branch on "is this the rocm10
# flavor" without guessing from torch/HIP versions (10.0 and 10.1 both
# report torch 2.11+ in some combinations).
ENV ATOM_BASE_IMAGE=${BASE_IMAGE}

# Use the legacy HSA IPC mode. The new mode keeps GPU memory pinned after
# hipFree when a rank dies, so a crashed vLLM/LMCache worker leaves its VRAM
# behind and the server crash-loops on "not enough free GPU memory".
# Set in the base stage so every downstream image (atom, vllm-atom, sglang-atom)
# inherits it. See https://github.com/ROCm/rocm-libraries/issues/6266 and the
# same setting in vllm's own docker/Dockerfile.rocm.
ENV HSA_ENABLE_IPC_MODE_LEGACY=1

# Build-time only (ARG, not ENV): wheels pip downloads during the build are not
# left in /root/.cache/pip of a layer, while pip inside the shipped image keeps
# its default cache. Stages built FROM base inherit it (the redeclaration in
# atom_image is redundant but harmless); images built FROM the shipped image do
# not, so the plugin Dockerfiles declare their own.
ARG PIP_NO_CACHE_DIR=1

# AITER's prebuilt and runtime-JIT modules must use the same pybind ABI.
RUN pip install --upgrade pip "pybind11==3.0.4" && \
    apt-get update && \
    apt --fix-broken install -y && \
    apt-get install -y \
        git cython3 ibverbs-utils openmpi-bin libopenmpi-dev \
        libpci-dev cmake libdw1 locales && \
    rm -rf /var/lib/apt/lists/*

# Newer rocm/pytorch images install ROCm libraries through Python wheels
# instead of /opt/rocm. Register those directories so dpkg-shlibdeps can
# resolve RCCL's dependencies while retaining compatibility with /opt/rocm.
# Covers both the rocm10-base layout (SDK under /opt/venv, /opt/rocm symlink)
# and any future rocm/pytorch image that moves to the same wheel layout.
RUN ROCM_SDK_LIB_DIRS="$(python -c \
        'import glob, os; print("\n".join(sorted({os.path.dirname(p) for p in glob.glob("/opt/venv/lib/python*/site-packages/_rocm_sdk*/lib/*.so*")})))')" && \
    if [ -n "${ROCM_SDK_LIB_DIRS}" ]; then \
        printf '%s\n' "${ROCM_SDK_LIB_DIRS}" \
            > /etc/ld.so.conf.d/rocm-python-sdk.conf; \
        ldconfig; \
    fi

# ROCm 10 flavor: the pip SDK's rocm_smi cmake config requires
# `pkg-config libdrm` (rocm_smi.h -> kfd_ioctl.h -> libdrm/drm.h), and the
# SDK vendors the libdrm headers under lib/rocm_sysdeps/include without a
# .pc file, so pkg-config cannot see them. Install Ubuntu's libdrm-dev +
# pkg-config so RCCL's find_package(rocm_smi) resolves; without it the
# config sets rocm_smi_FOUND=FALSE and RCCL's cmake dies at the
# rocm_smi.h file(READ) fallback.
RUN if [ "${ATOM_BASE_IMAGE}" = "rocm10-base" ]; then \
        apt-get update && \
        apt-get install -y --no-install-recommends pkg-config libdrm-dev && \
        rm -rf /var/lib/apt/lists/* && \
        pkg-config --exists libdrm && \
        echo "libdrm for rocm_smi cmake: $(pkg-config --modversion libdrm)"; \
    fi

# ROCm 10 torch stack tripwire: fail the build right here if any earlier step
# let a PyPI CUDA torch replace the +rocm10.x stack, or if the venv carries
# NVIDIA runtime packages. Only the rocm10 flavor asserts (the rocm/pytorch
# apt images ship their own, differently-versioned, stacks).
RUN if [ "${ATOM_BASE_IMAGE}" = "rocm10-base" ]; then \
        python -m pip check && \
        python -c "import torch; assert torch.version.hip is not None, torch.__version__; print('rocm10 base torch:', torch.__version__, 'hip:', torch.version.hip)" && \
        if pip list --format=freeze 2>/dev/null | grep -Eq '^nvidia-.*-cu[0-9]+'; then \
            echo "ERROR: NVIDIA CUDA runtime packages leaked into the ROCm 10 image"; \
            exit 1; \
        fi; \
    fi

# Pin Triton to a build AITER has been tuned against, here in the shared base so
# every downstream stage (the aiter build included) links the same one. Empty
# TRITON_PIN_VERSION keeps whatever is already installed.
#
# Which build matters, not just the version number. AITER's kernel configs are
# tuned per Triton build, closely enough that a tile fitting in LDS under one
# build overflows it under another: ROCm/aiter#8266 reports gfx950
# FF-A16W16-fused tiles needing 168864 B against a 163840 B limit. So take a
# build AITER exercises in its own CI rather than whichever one the SDK channel
# happened to produce that night.
#
# The index is per line: release_0914/rocm-7.2.0 for a rocm/pytorch base,
# release-1031/rocm-10.3.0 for the ROCm 10 line. The 1031 release went public
# on the release-1031 index (hyphen; the release_1031 the line first pinned
# against was pre-release staging and is gone entirely), every ROCm subdir
# 7.0.0 through 10.3.0 carrying the same git24d5394c build; rocm-10.3.0 matches
# the line's SDK and is where AITER's own install_triton.sh resolves on it. The
# ROCm 10 line used to be excluded from pinning entirely, which left it on the
# SDK channel's nightly Triton -- same 3.9 series, but a build nobody had run
# AITER against.
ARG TRITON_INDEX_URL="https://pypi.amd.com/triton/release-1031/rocm-7.2.0/simple/"
ARG TRITON_PIN_VERSION="3.9.0+amd.rocm7.2.0.git24d5394c"
ARG TRITON_KERNELS_PIN_VERSION="1.0.0+amd.rocm7.2.0.git24d5394c"
RUN if [ -n "${TRITON_PIN_VERSION}" ]; then \
        echo "========== [base] Pin Triton ${TRITON_PIN_VERSION} (index ${TRITON_INDEX_URL}) =========="; \
        pip install --index-url "${TRITON_INDEX_URL}" --force-reinstall --no-deps \
            "triton==${TRITON_PIN_VERSION}" \
            "triton_kernels==${TRITON_KERNELS_PIN_VERSION}" && \
        python -c "import importlib.metadata as m; print('triton pinned ->', m.version('triton'))"; \
    fi

# ROCm 7.2.4 runtime backport used by vllm-project/vllm#55099.
# Drop this stage once the official base image includes ordering-edge signals.
FROM base AS build_rocm_runtime
ARG ROCM_SYSTEMS_REPO="https://github.com/ROCm/rocm-systems.git"
ARG ROCM_RUNTIME_COMMIT="b539bf7eebfd99ad0a69668caa1f4037034d501f"

RUN mkdir -p /staging/lib && \
    if ! grep -Eq '^7\.2\.4([+-]|$)' /opt/rocm/.info/version; then \
        echo "Keeping the stock runtime for this non-7.2.4 base image"; exit 0; \
    fi && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        git cmake ninja-build g++ pkg-config \
        libelf-dev libdrm-dev libnuma-dev libdw-dev xxd && \
    pip install --no-cache-dir CppHeaderParser==2.7.4 ply==3.11 && \
    git init -q /src && cd /src && \
    git remote add origin "${ROCM_SYSTEMS_REPO}" && \
    git config remote.origin.promisor true && \
    git config remote.origin.partialclonefilter blob:none && \
    git sparse-checkout init --cone && \
    git sparse-checkout set projects/rocr-runtime projects/clr projects/hip shared cmake && \
    git fetch --filter=blob:none --depth 1 origin "${ROCM_RUNTIME_COMMIT}" && \
    git checkout -q FETCH_HEAD && \
    mkdir -p /opt/rocm-cmake-shim && \
    printf 'if(NOT TARGET clang)\n  add_executable(clang IMPORTED GLOBAL)\n  set_target_properties(clang PROPERTIES IMPORTED_LOCATION "/opt/rocm/llvm/bin/clang")\nendif()\nset(Clang_PACKAGE_VERSION "rocm-image-shim")\n' > /opt/rocm-cmake-shim/ClangConfig.cmake && \
    printf 'if(NOT TARGET llvm-objcopy)\n  add_executable(llvm-objcopy IMPORTED GLOBAL)\n  set_target_properties(llvm-objcopy PROPERTIES IMPORTED_LOCATION "/opt/rocm/llvm/bin/llvm-objcopy")\nendif()\nset(LLVM_FOUND TRUE)\nset(LLVM_PACKAGE_VERSION "rocm-image-shim")\n' > /opt/rocm-cmake-shim/LLVMConfig.cmake && \
    cmake -S /src/projects/rocr-runtime -B /src/build-rocr -G Ninja \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm \
        -DCMAKE_INSTALL_PREFIX=/opt/rocm \
        -DClang_DIR=/opt/rocm-cmake-shim -DLLVM_DIR=/opt/rocm-cmake-shim && \
    cmake --build /src/build-rocr --parallel ${MAX_JOBS:-$(nproc)} && \
    cmake --install /src/build-rocr && \
    cmake --install /src/build-rocr --prefix /rocr-install --strip && \
    cmake -S /src/projects/clr -B /src/build-clr -G Ninja \
        -DCMAKE_BUILD_TYPE=Release -DCLR_BUILD_HIP=ON -DCLR_BUILD_OCL=OFF \
        -DHIP_COMMON_DIR=/src/projects/hip -DROCM_PATH=/opt/rocm \
        -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_INSTALL_PREFIX=/opt/rocm \
        -DLLVM_DIR=/opt/rocm-cmake-shim -DHIP_LLVM_ROOT=/opt/rocm/llvm && \
    cmake --build /src/build-clr --parallel ${MAX_JOBS:-$(nproc)} && \
    cmake --install /src/build-clr --prefix /clr-install --strip && \
    cp -P /rocr-install/lib/libhsa-runtime64.so* /staging/lib/ && \
    cp -P /clr-install/lib/libamdhip64.so* /staging/lib/ && \
    mkdir -p /staging/.info && \
    git rev-parse HEAD > /staging/.info/atom-rocm-runtime-commit && \
    # Record the sonames this commit actually produced. The install step must
    # not assume .so.1/.so.7: if a future ROCM_RUNTIME_COMMIT bumps a major the
    # cp above succeeds under the new name while a hardcoded readlink resolves
    # to the still-present stock symlink, and the fixup then hard-links stock
    # onto stock and reports success.
    ( cd /staging/lib && ls -1 libhsa-runtime64.so.* libamdhip64.so.* \
        | grep -E '\.so\.[0-9]+$' ) > /staging/.info/atom-rocm-runtime-sonames && \
    test -s /staging/.info/atom-rocm-runtime-sonames

# --------------------------------------------------------------------
# Stage 1: RCCL — parallel
# --------------------------------------------------------------------
FROM base AS build_rccl
ARG RCCL_REPO="https://github.com/ROCm/rccl.git"
ARG RCCL_BRANCH="29e1567b95e28823b0beb1a988adc587bfab5b4f"
# BUILD_RCCL=0 skips the source build and keeps whatever RCCL the base image
# already provides. Required on the ROCm 10.1 nightly line for two reasons:
#   1. the ROCm SDK wheels already ship a matching librccl (2.30.7, built
#      against the same ROCm, with gfx942 + gfx950), so rebuilding is redundant;
#   2. ROCm/rccl no longer builds at all -- RCCL development moved into the
#      ROCm/rocm-systems monorepo (projects/rccl), and the standalone
#      ROCm/rccl mirror is missing commits, so its develop tip references
#      ncclComm::forcePatEnable and rcclUseAinic without declaring them.
# The default stays 1 so every existing line keeps building RCCL from source.
ARG BUILD_RCCL=1

RUN echo "========== [Parallel] Building RCCL (BUILD_RCCL=${BUILD_RCCL}) ==========" && \
    mkdir -p /rccl-pkgs && \
    if [ "${BUILD_RCCL}" = "1" ]; then \
        pip install cmake && \
        git clone "$RCCL_REPO" /app/rccl && \
        cd /app/rccl && \
        git checkout "$RCCL_BRANCH" && \
        ./install.sh -p --amdgpu_targets=$GPU_ARCH_LIST && \
        cp /app/rccl/build/release/*.deb /rccl-pkgs/; \
    else \
        echo "BUILD_RCCL=0 -- keeping the base image's own RCCL"; \
    fi

# --------------------------------------------------------------------
# Stage 2: Aiter — parallel
# --------------------------------------------------------------------
FROM base AS build_aiter
ARG AITER_REPO="https://github.com/ROCm/aiter.git"
ARG AITER_COMMIT="HEAD"
ARG PREBUILD_KERNELS=1
ARG MAX_JOBS
# AITER must keep the Triton the base stage installed, on every flavor:
# without this, AITER's setup.py runs install_triton.sh and replaces it.
# The final-stage AITER install sets the same variable.
ENV AITER_USE_SYSTEM_TRITON=1

RUN pip install --upgrade setuptools_scm
RUN echo "========== [Parallel] Building Aiter ==========" && \
    git clone $AITER_REPO /app/aiter-test && \
    cd /app/aiter-test && \
    git checkout $AITER_COMMIT && \
    git submodule sync && git submodule update --init --recursive && \
    pip install -r requirements.txt && \
    MAX_JOBS=$MAX_JOBS PREBUILD_KERNELS=$PREBUILD_KERNELS \
    GPU_ARCHS=$GPU_ARCH_LIST python3 setup.py develop

# torch 2.11 (the ROCm 10 stack) Dynamo may pass a base torch.Stream where
# older torch passed torch.cuda.Stream; AITER's ctypes bridge then reads
# .cuda_stream off a stream that does not carry it. Backport the torch.Stream
# branch from ROCm/aiter#4817 until AITER_COMMIT contains it upstream.
# The guard is inside the python (a no-op on non-rocm10 flavors) because a
# Dockerfile heredoc cannot sit inside a shell if/then block.
RUN python3 - <<'PY'
import os
from pathlib import Path

if os.environ.get("ATOM_BASE_IMAGE") != "rocm10-base":
    print("not the rocm10 flavor; skipping torch.Stream patch")
else:
    p = Path("/app/aiter-test/csrc/cpp_itfs/torch_utils.py")
    s = p.read_text()
    old = """        elif isinstance(arg, torch.cuda.Stream):
            c_args.append(ctypes.cast(arg.cuda_stream, ctypes.c_void_p))
"""
    new = """        elif isinstance(arg, torch.Stream):
            handle = getattr(arg, "cuda_stream", None)
            if handle is None:
                handle = torch.cuda.Stream(
                    stream_id=arg.stream_id,
                    device_index=arg.device_index,
                    device_type=arg.device_type,
                ).cuda_stream
            c_args.append(ctypes.cast(handle, ctypes.c_void_p))
"""
    if old in s:
        p.write_text(s.replace(old, new))
        print("patched torch_utils.py for torch 2.11 torch.Stream")
    else:
        print("torch_utils.py already carries the torch.Stream branch (upstream fix landed)")
PY

# The prebuild leaves a ninja build directory, aiter/jit/build/<md>/build, for
# every module: object files, build.ninja, and a second copy of the linked
# module (aiter.jit.core copies build/<md>/build/<md>.so to aiter/jit/<md>.so).
# Runtime loads aiter/jit/*.so and a JIT build recreates build/<md>/build, so
# nothing reads it; the only cost is that a forced rebuild of a prebuilt module
# is no longer incremental. Generated sources (build/<md>/blob) and JIT
# metadata (build/compiled_kids_opus.json) stay.
RUN cd /app/aiter-test/aiter/jit && \
    if [ ! -d build ]; then \
        echo "aiter/jit/build does not exist (PREBUILD_KERNELS=${PREBUILD_KERNELS}); nothing to clean up"; \
    else \
        echo "aiter/jit/build before cleanup: $(du -sh build | cut -f1)" && \
        rm -rf build/*/build && \
        echo "aiter/jit/build after cleanup: $(du -sh build | cut -f1)"; \
    fi

# The LMCache wheel, published by .github/workflows/lmcache-rocm-wheel.yaml.
FROM ${LMCACHE_WHEEL_IMAGE} AS lmcache_wheel

# --------------------------------------------------------------------
# Stage 3: Final merge — collect all build artifacts + install MORI/ATOM
# --------------------------------------------------------------------
FROM base AS atom_image
ARG ATOM_REPO="https://github.com/ROCm/ATOM.git"
ARG ATOM_COMMIT="HEAD"
ARG PIP_NO_CACHE_DIR=1

# pip packages (lm-eval is lightweight, install directly)
RUN pip install lm-eval[api]

# MORI: install the prebuilt nightly wheel directly (no source build needed).
# The `amd-mori-nightly` PyPI package provides the `mori` Python module.
# See: https://pypi.org/project/amd-mori-nightly/
# On the rocm10 flavor the pip SDK vendors NUMA and libdrm under
# _rocm_sdk_devel/lib/rocm_sysdeps, which is on none of the search paths the
# MORI import path needs (rocm_smi.h reaches for <libdrm/drm.h>, mori_application
# links -ldrm/-ldrm_amdgpu). Register it via ldconfig like sglang does for its
# rocm1000 MORI build; every soname in there is librocm_sysdeps_*-prefixed, so
# it shadows nothing system-wide.
RUN echo "========== [ATOM] Installing MORI nightly ==========" && \
    if [ "${ATOM_BASE_IMAGE}" = "rocm10-base" ]; then \
        ROCM_SYSDEPS="${ROCM_HOME:-/opt/rocm}/lib/rocm_sysdeps"; \
        if [ -d "${ROCM_SYSDEPS}" ]; then \
            echo "${ROCM_SYSDEPS}/lib" > /etc/ld.so.conf.d/rocm-sysdeps.conf; \
            export CPATH="${ROCM_SYSDEPS}/include${CPATH:+:${CPATH}}"; \
            export LIBRARY_PATH="${ROCM_SYSDEPS}/lib${LIBRARY_PATH:+:${LIBRARY_PATH}}"; \
            ldconfig; \
            echo "registered rocm_sysdeps: ${ROCM_SYSDEPS}"; \
        fi; \
    fi && \
    pip install --pre amd-mori-nightly && \
    python -c "import mori; print(f'mori: {mori.__file__}')" && \
    pip show amd-mori-nightly

# ========== Mooncake TransferEngine ==========
# Mooncake and Rust apt operations MUST run before the RCCL dpkg -i --force-all
# step below, because that step overwrites the Ubuntu-repo rccl with a custom
# ROCm build whose version string doesn't match rocm-hip's declared dependency,
# leaving dpkg in a broken state that blocks all subsequent apt-get install calls.
ARG INSTALL_MOONCAKE=1
# Mooncake Store (WITH_STORE=ON) on top of the TransferEngine: the
# `mooncake.store` client of the mooncake_store offload connector
# (ATOM_KV_OFFLOAD=mooncake_store) and the `mooncake_master` /
# `mooncake_client` processes the atomesh launcher starts (MOONCAKE_STORE=1).
# On by default: nothing runs the Store unless one of those two asks for it, so
# P->D KV through the TransferEngine moves as it does without the Store.
# INSTALL_MOONCAKE_STORE=0 configures WITH_STORE=OFF, for a base on which a
# Store dependency (cachelib) does not build.
ARG INSTALL_MOONCAKE_STORE=1
# Upstream Mooncake main after v0.3.14 (kvcache-ai/Mooncake#5151, THP-backed
# RDMA Store segments); includes the RD-atomic QP depth clamp (#4312).
ARG MOONCAKE_REPO="https://github.com/kvcache-ai/Mooncake.git"
ARG MOONCAKE_COMMIT="206d6340a8b578f44519ccef90bdbfe8483d0231"
ARG MOONCAKE_GO_VERSION="1.26.10"
ARG MOONCAKE_GO_SHA256="ccfe7ae822d2c2f41f4fe7c956199967a4dac22d0ee0d2b2bfdb440aab3b20c5"
ARG USE_HIP_DMABUF=ON
ARG VENV_PYTHON="/opt/venv/bin/python"

# [MC 1/4] Clone
RUN if [ "${INSTALL_MOONCAKE}" = "1" ]; then \
        echo "========== [MC 1/4] Clone Mooncake =========="; \
        git clone ${MOONCAKE_REPO} /app/mooncake && \
        cd /app/mooncake && \
        git checkout "${MOONCAKE_COMMIT}" && \
        git submodule update --init --recursive && \
        echo "Mooncake commit: $(git rev-parse HEAD)"; \
    else \
        echo "========== Skipped Mooncake (INSTALL_MOONCAKE=0) =========="; \
    fi

# [MC 2/4] Install dependencies (system packages + RDMA + submodules). The Go
# that dependencies.sh installs is removed here and replaced in [MC 3/4] by the
# toolchain the etcd wrapper's go.mod declares (MOONCAKE_GO_VERSION).
RUN if [ "${INSTALL_MOONCAKE}" = "1" ]; then \
        echo "========== [MC 2/4] Install Mooncake dependencies =========="; \
        apt-get update && apt-get install -y --no-install-recommends \
            zip unzip wget gcc make libtool autoconf \
            librdmacm-dev rdmacm-utils infiniband-diags perftest ethtool \
            libibverbs-dev rdma-core \
            openssh-server openmpi-common && \
        cd /app/mooncake && bash dependencies.sh -y && \
        rm -rf /usr/local/go && \
        rm -rf /var/lib/apt/lists/*; \
    fi

# [MC 2.5/4] Install AMD Pensando ionic RDMA provider for Mooncake RDMA transport.
# The container's apt rdma-core (v39) predates the ionic provider. The upstream
# rdma-core v61 ionic source only supports kernel ABI 1, but Pensando's ionic NIC
# driver uses kernel ABI 4. Pensando's custom libionic1 deb (based on rdma-core v54
# fork) supports ABI 1-4 and is required for correct RDMA operation.
ARG IONIC_DEB_URL="https://repo.radeon.com/amdainic/pensando/ubuntu/1.117.1-a-63/pool/main/r/rdma-core/libionic1_54.0-149.g3304be71_amd64.deb"
RUN if [ "${INSTALL_MOONCAKE}" = "1" ]; then \
        echo "========== [MC 2.5/4] Install ionic RDMA provider =========="; \
        curl -fSL "${IONIC_DEB_URL}" -o /tmp/libionic1.deb && \
        dpkg -i /tmp/libionic1.deb && \
        echo "driver ionic" > /etc/libibverbs.d/ionic.driver && \
        ldconfig && \
        echo "Installed ionic provider:" && \
        ls -la /usr/lib/x86_64-linux-gnu/libibverbs/libionic* && \
        rm -f /tmp/libionic1.deb; \
    fi

# [MC 3/4] CMake build with HIP + HIP dma-buf MR (ibv_reg_dmabuf_mr)
# RDMA and HIP are auto-installed together. Multi-protocol support preserves
# both protocols and excludes HIP IPC for cross-host transfers.
# USE_HIP_DMABUF must compile into rdma_transport (rdma_context.cpp). Without
# hsa-runtime64, CMake silently disables dma-buf and GPU MRs stay on ibv_reg_mr.
# ATOM consumes the TransferEngine (`mooncake.engine`) for P->D, and Mooncake
# Store only with INSTALL_MOONCAKE_STORE=1. The Store's Rust bindings stay off:
# nothing here loads them, and WITH_STORE_RUST=ON is a hard error without
# WITH_STORE.
# HIP hipify copies tests/*.cpp into the build tree but not headers such as
# rdma_test_peers.h, so BUILD_UNIT_TESTS=ON fails. Upstream ROCm CI also sets
# BUILD_UNIT_TESTS=OFF; examples are unused in this image.
# Go builds the etcd wrapper (USE_ETCD=ON), a shared library; nothing runs Go
# at runtime, so the toolchain lives only in this RUN: it is installed here,
# put on PATH here (CMake calls `go` by name), and removed at the end together
# with the module and build caches it fills. GOTOOLCHAIN=local stops Go from
# downloading another toolchain; keep MOONCAKE_GO_VERSION equal to
# mooncake-common/etcd/go.mod's `toolchain` line by hand when bumping
# MOONCAKE_COMMIT.
RUN if [ "${INSTALL_MOONCAKE}" = "1" ]; then \
        { wget -q -O /tmp/go.tar.gz "https://go.dev/dl/go${MOONCAKE_GO_VERSION}.linux-amd64.tar.gz" \
          && echo "${MOONCAKE_GO_SHA256}  /tmp/go.tar.gz" | sha256sum -c - \
          && tar -C /usr/local -xzf /tmp/go.tar.gz && rm -f /tmp/go.tar.gz; } || exit 1; \
        export PATH="/usr/local/go/bin:${PATH}"; \
        export GOTOOLCHAIN=local; \
        MC_WITH_STORE=OFF; \
        if [ "${INSTALL_MOONCAKE_STORE}" = "1" ]; then MC_WITH_STORE=ON; fi; \
        echo "========== [MC 3/4] Build and install Mooncake (USE_HIP=ON USE_HIP_DMABUF=${USE_HIP_DMABUF} ENABLE_MULTI_PROTOCOL=ON WITH_STORE=${MC_WITH_STORE}) =========="; \
        HSA_PREFIXS="/opt/rocm"; \
        for cfg in /opt/rocm/lib/cmake/hsa-runtime64/hsa-runtime64Config.cmake \
                   /opt/rocm/lib64/cmake/hsa-runtime64/hsa-runtime64Config.cmake; do \
            if [ -f "${cfg}" ]; then HSA_PREFIXS="$(dirname "$(dirname "$(dirname "${cfg}")")"):${HSA_PREFIXS}"; fi; \
        done; \
        mkdir -p /app/mooncake/build && cd /app/mooncake/build \
        && cmake .. -DUSE_HIP=ON -DUSE_HIP_DMABUF=${USE_HIP_DMABUF} -DUSE_ETCD=ON \
             -DENABLE_MULTI_PROTOCOL=ON \
             -DWITH_TE=ON -DWITH_STORE=${MC_WITH_STORE} -DWITH_STORE_RUST=OFF \
             -DBUILD_UNIT_TESTS=OFF -DBUILD_EXAMPLES=OFF \
             -DCMAKE_PREFIX_PATH="${HSA_PREFIXS}${CMAKE_PREFIX_PATH:+:${CMAKE_PREFIX_PATH}}" \
             > /tmp/mooncake-cmake.log 2>&1 \
        || { cat /tmp/mooncake-cmake.log; exit 1; } \
        && cat /tmp/mooncake-cmake.log \
        && { grep -qx 'ENABLE_MULTI_PROTOCOL:BOOL=ON' CMakeCache.txt \
             || { echo "ERROR: Mooncake multi-protocol support is required for cross-host RDMA with HIP"; exit 1; }; } \
        && { grep -qx "WITH_STORE:BOOL=${MC_WITH_STORE}" CMakeCache.txt \
             || { echo "ERROR: Mooncake was not configured WITH_STORE=${MC_WITH_STORE}"; exit 1; }; } \
        && if [ "${USE_HIP_DMABUF}" = "ON" ]; then \
             grep -q "HIP dmabuf MR registration enabled" /tmp/mooncake-cmake.log \
               || { echo "ERROR: HIP dma-buf was not enabled (hsa-runtime64 missing?)"; \
                    grep -E "HIP dmabuf|hsa-runtime64" /tmp/mooncake-cmake.log || true; \
                    exit 1; }; \
           fi \
        && { make -j$(nproc) > /tmp/mooncake-make.log 2>&1 \
             || { echo "ERROR: Mooncake build failed. Compiler diagnostics:"; \
                  grep -nE "error:|fatal error|undefined reference|Error [0-9]" \
                       /tmp/mooncake-make.log | head -n 80; \
                  echo "--- tail of build log ---"; \
                  tail -n 120 /tmp/mooncake-make.log; \
                  exit 1; }; } \
        && make install \
        && ldconfig \
        && ( grep -a -R -l "ibv_reg_dmabuf_mr" /usr/local/lib /opt/venv 2>/dev/null | head -n 1 \
             || { echo "ERROR: installed Mooncake libs have no ibv_reg_dmabuf_mr"; exit 1; } ) \
        && if [ "${MC_WITH_STORE}" = "ON" ]; then \
             { command -v mooncake_master && command -v mooncake_client \
               || { echo "ERROR: Mooncake Store binaries mooncake_master / mooncake_client are missing"; exit 1; }; } \
             && { "${VENV_PYTHON}" -c "from mooncake.store import MooncakeDistributedStore" \
               || { echo "ERROR: the mooncake.store Python module does not import"; exit 1; }; }; \
           fi \
        && echo "--- Clean up build artifacts ---" \
        && rm -rf /app/mooncake/build /app/mooncake/.git \
                  /usr/local/go /root/go /root/.cache/go-build; \
    fi

# Default to ibv_reg_mr; set MOONCAKE_DISABLE_HIP_DMABUF=0 at runtime to opt in
# to HIP dma-buf when Mooncake was built with USE_HIP_DMABUF=ON.
ENV MOONCAKE_DISABLE_HIP_DMABUF=1

# ========== Install Rust toolchain ==========
ARG RUST_VERSION="1.94.0"

RUN echo "========== Install Rust toolchain ==========" \
    && apt-get update && apt-get install -y --no-install-recommends curl build-essential pkg-config libssl-dev \
    && rm -rf /var/lib/apt/lists/* \
    && curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
        | sh -s -- -y --default-toolchain "${RUST_VERSION}" --profile minimal \
    && . "$HOME/.cargo/env" \
    && rustc --version && cargo --version

ENV PATH="/root/.cargo/bin:${PATH}"

# RCCL: install .deb from build stage
# WARNING: dpkg -i --force-all overwrites Ubuntu-repo rccl with the ROCm custom
# build, breaking rocm-hip's version dep in dpkg metadata. All apt-get install
# operations (Mooncake, Rust, etc.) MUST be completed before this step.
# Bind-mounted rather than COPY'd so the .deb files never land in a layer.
RUN --mount=type=bind,from=build_rccl,source=/rccl-pkgs,target=/tmp/rccl \
    if ls /tmp/rccl/*.deb >/dev/null 2>&1; then \
        DEBIAN_FRONTEND=noninteractive dpkg -i --force-all /tmp/rccl/*.deb; \
    else \
        echo "no RCCL .deb staged (BUILD_RCCL=0) -- keeping the base image's RCCL"; \
    fi

# Triton comes from the base stage (pinned AMD wheel on rocm/pytorch, SDK wheel
# on rocm10); no separate build/copy step is needed here.

# Aiter: copy compiled source tree + re-register editable install
# (pip install -e creates egg-link automatically, no need to COPY them)
# AITER_USE_SYSTEM_TRITON=1 as in build_aiter: without it AITER's setup.py runs
# install_triton.sh, which uninstalls and reinstalls Triton here and writes a
# second full copy of it (~1.6 GB) into this layer.
COPY --from=build_aiter /app/aiter-test /app/aiter-test
RUN cd /app/aiter-test && \
    AITER_USE_SYSTEM_TRITON=1 pip install -e . --no-build-isolation && \
    pip show amd-aiter

# Reproduces, on the rocm10 flavor, the packages install_triton.sh used to leave
# behind (triton_kernels and its pytest), without its Triton reinstall.
ARG ROCM10_TRITON_KERNELS_INDEX_URL="https://pypi.amd.com/triton/release_0914/rocm-7.2.0/simple/"
ARG ROCM10_TRITON_KERNELS_SPEC="triton-kernels==1.0.0"
RUN if [ "${ATOM_BASE_IMAGE}" = "rocm10-base" ]; then \
        echo "========== [ATOM] Install ${ROCM10_TRITON_KERNELS_SPEC} (index ${ROCM10_TRITON_KERNELS_INDEX_URL}) =========="; \
        python3 -m pip install --extra-index-url "${ROCM10_TRITON_KERNELS_INDEX_URL}" "${ROCM10_TRITON_KERNELS_SPEC}" && \
        python3 -c "import triton_kernels; from importlib.metadata import version; \
assert 'rocm10' in version('triton'), version('triton'); \
print('triton', version('triton'), '| triton_kernels', version('triton_kernels'), '| pytest', version('pytest'))"; \
    else \
        echo "========== Skipped triton-kernels restore (not rocm10-base) =========="; \
    fi

# RTL (rocm-trace-lite): lightweight GPU kernel profiler (~250KB, no build deps)
RUN pip install rocm-trace-lite && \
    rtl --version || true

# ATOM: Python package install (editable) with the atomesh build hook enabled.
# CACHEBUST invalidates only this layer so parallel stages stay cached.
# ulimit: the atomesh cargo build spawns one rustc per crate in parallel and
# runs out of file descriptors on the docker default nofile limit (os error 24,
# "could not execute process rustc (never executed)"); raise it for this step.
# Of the cargo output only target/release/atomesh (default binary path of the
# PD scripts) and target/release/libmesh.so (package data, loaded by
# atom.entrypoints.atomesh) are used; the rest of target/ and the downloaded
# crates in ~/.cargo/registry are build-only. The Rust toolchain stays, so a
# rebuild in the container only re-downloads crates.
ARG CACHEBUST=1
# Optional Cargo features; ext-proc is excluded unless explicitly requested.
ARG ATOM_MESH_FEATURES=""
# The vLLM image built on this one pins llguidance <1.8 and downgrades it; there
# vLLM's own structured output serves. ATOM's native backend needs 1.9.1.
# The grpc extra: this image serves --grpc-port, which atomesh's gRPC mode needs.
RUN git clone $ATOM_REPO /app/ATOM && \
    cd /app/ATOM && \
    git checkout $ATOM_COMMIT && \
    ulimit -n 65536 && \
    ATOM_MESH_BUILD=1 ATOM_MESH_FEATURES="${ATOM_MESH_FEATURES}" python -m pip install -e ".[grpc]" && \
    cd /app/ATOM/atom/mesh/target && \
    find . -mindepth 1 -maxdepth 1 ! -name release -exec rm -rf {} + && \
    find release -mindepth 1 -maxdepth 1 ! -name atomesh ! -name libmesh.so -exec rm -rf {} + && \
    test -x release/atomesh && test -f release/libmesh.so && \
    rm -rf /root/.cargo/registry /root/.cargo/git
RUN pip show atom || true
RUN python -c "import llguidance, re2; from importlib.metadata import version; print('structured output: llguidance', version('llguidance'))"
# Remote-code tokenizers may import xgrammar, and transformers refuses to load
# them without it. --no-deps: resolving it would replace the ROCm torch and triton.
RUN pip install --no-cache-dir --no-deps xgrammar==0.1.29 && \
    python -c "import xgrammar"

RUN pip install --no-cache-dir msgpack msgspec quart

# atomesh: expose the binary produced by the ATOM package build hook on PATH.
# A symlink, so the image does not carry a second copy of the binary, which
# stays at target/release/atomesh for the PD scripts.
RUN echo "========== Install atomesh binary ==========" && \
    ln -sf /app/ATOM/atom/mesh/target/release/atomesh /usr/local/bin/atomesh && \
    atomesh --version

# ========== LMCache (ROCm 7.2.4 / torch 2.10) for KV offload ==========
# Install a wheel built for the image's exact PyTorch ABI. Keep --no-deps so
# pip cannot replace the preinstalled ROCm torch stack. The wheel comes from
# LMCACHE_WHEEL_IMAGE, a FROM scratch image holding only the wheel, which
# .github/workflows/lmcache-rocm-wheel.yaml pushes to Docker Hub; the same
# workflow opens the PR that moves the pin. The expected lmcache.__version__
# follows from the wheel name; the ABI suffix and wheel tag are the workflow's
# ROCM_TORCH210_LOCAL_VERSION and EXPECTED_WHEEL_TAG, and change only with the
# image's torch.
ARG LMCACHE_WHEEL_SHA256=68c0f6870c82497b4a1fef5c365960119bedfe66715a410457ae45eb6164cc03
# Docker builds do not expose a GPU, so LMCache's torch.cuda.is_available()
# backend predicate is overridden only in the validation process below.
# Two install paths, because the published wheel targets one ABI: its filename
# pins rocm7.2.4 / torch 2.10, which is what the apt base image ships but not
# the pip SDK's (torch 2.11 on ROCm 10.0, 2.13 on the 10.1 nightly), and the
# validation below asserts that exact version string. LMCache publishes no
# ROCm 10 wheel today -- every rocm asset on their releases, up to v0.5.5rc7,
# is built for ROCm 7.2 -- so the ROCm 10 line keeps building the HIP cuda_ops
# from source, which is how the images validated on gfx950 were built. ROCM_HOME
# is set only by the rocm10-base stage and inherited through the image, so it
# tells the two apart. Collapse this back to one path once a matching wheel
# exists.
# v0.4.5 pins -std=c++17 on most of its extensions. torch 2.14's ATen headers
# use C++20 requires-clauses to separate overloads that differ only in return
# type (TensorBase.h: symint::sizes), so c++17 compiles them as a redefinition
# and the build dies in torch's own header. From v0.5.0 the ROCm build profile
# passes no -std at all and inherits torch's default, which is c++20
# (cpp_extension.py: common_cflags). v0.5.6 also matches the wheel the ROCm 7
# line installs (0.5.6.dev139), so the two paths stop drifting apart.
ARG LMCACHE_TAG=v0.5.6
RUN --mount=type=bind,from=lmcache_wheel,target=/tmp/lmcache-wheel \
    if [ -z "${ROCM_HOME}" ]; then \
      echo "========== [ATOM] Install LMCache ROCm torch 2.10 wheel ==========" && \
          set -- /tmp/lmcache-wheel/*.whl && \
          { [ "$#" -eq 1 ] && [ -f "$1" ] || { echo "Expected one wheel in LMCACHE_WHEEL_IMAGE, found: $*"; exit 1; }; } && \
          lmcache_wheel="$1" && \
          lmcache_version="$(basename "${lmcache_wheel}" | sed -nE \
              's/^lmcache-([^-]+\.rocm7\.2\.4\.torch2\.10\.git3d3aa833\.cxx11abi1)-cp312-cp312-manylinux_2_39_x86_64\.whl$/\1/p')" && \
          { [ -n "${lmcache_version}" ] || { echo "Unexpected LMCache wheel ${lmcache_wheel}"; exit 1; }; } && \
          echo "${LMCACHE_WHEEL_SHA256}  ${lmcache_wheel}" | sha256sum -c - && \
          "${VENV_PYTHON}" -m pip install \
              prometheus_client==0.25.0 aiofile==3.11.1 aiofiles caio==0.9.25 \
              blake3 redis sortedcontainers pyzmq cupy-rocm-7-0 \
              cachetools cryptography numba openai py-cpuinfo \
              opentelemetry-api==1.40.0 opentelemetry-sdk==1.40.0 \
              opentelemetry-exporter-otlp==1.40.0 \
              opentelemetry-exporter-prometheus==0.61b0 \
              "grpcio>=1.78.0" "protobuf>=6.31.1,<7" && \
          "${VENV_PYTHON}" -m pip install --no-deps "${lmcache_wheel}" && \
          "${VENV_PYTHON}" -c "import torch; torch.cuda.is_available = lambda: True; import lmcache, lmcache.cuda_ops, lmcache.lmcache_native; \
      from lmcache.v1.cache_engine import LMCacheEngineBuilder; \
      from lmcache.v1.memory_management import MemoryFormat; \
      from lmcache.v1.lookup_client.factory import LookupClientFactory; \
      from lmcache.v1.config import LMCacheEngineConfig; \
      from lmcache.v1.metadata import LMCacheMetadata; \
      from lmcache.integration.atom import AtomMPSchedulerAdapter, AtomMPTransferSpec, AtomMPWorkerAdapter; \
      from lmcache.utils import EngineType; \
      from lmcache.v1.multiprocess.futures import DeviceMessagingFuture; \
      from lmcache.v1.multiprocess.group_view import EngineGroupInfo; \
      assert 'rocm' in torch.__version__, torch.__version__; \
      assert lmcache.__version__ == '${lmcache_version}', lmcache.__version__; \
      assert lmcache.cuda_ops.__file__.endswith('.so'), lmcache.cuda_ops.__file__; \
      assert lmcache.lmcache_native.__file__.endswith('.so'), lmcache.lmcache_native.__file__; \
      assert hasattr(lmcache.cuda_ops, 'execute_object_group_transfer'), 'cuda_ops extension is incomplete'; \
      assert EngineType.ATOM.value == 'atom'; \
      assert DeviceMessagingFuture.__module__ == 'lmcache.v1.multiprocess.futures'; \
      assert AtomMPTransferSpec.__module__ == 'lmcache.integration.atom.multi_process_adapter'; \
      assert AtomMPSchedulerAdapter.__module__ == 'lmcache.integration.atom.multi_process_adapter'; \
      assert AtomMPWorkerAdapter.__module__ == 'lmcache.integration.atom.multi_process_adapter'; \
      print('OK: lmcache', lmcache.__version__, 'HIP cuda_ops; torch', torch.__version__)" ; \
    else \
      echo "========== [ATOM] LMCache HIP cuda_ops (${LMCACHE_TAG}, arch=${PYTORCH_ROCM_ARCH}) ==========" && \
          git clone https://github.com/LMCache/LMCache.git /opt/LMCache && \
          cd /opt/LMCache && git checkout ${LMCACHE_TAG} && \
          "${VENV_PYTHON}" -m pip install -r requirements/build.txt && \
          CXX=hipcc BUILD_WITH_HIP=1 \
            "${VENV_PYTHON}" -m pip install -e . --no-build-isolation --no-deps && \
          "${VENV_PYTHON}" -m pip install \
              --extra-index-url "${ROCM_INDEX_URL}" \
              -r requirements/common.txt \
              cupy-rocm-7-0 && \
          # common.txt pins prometheus_client<=0.24.1, downgrading ATOM's required
          # >=0.25; restore ATOM's pin (lmcache only uses it for optional metrics).
          "${VENV_PYTHON}" -m pip install "prometheus_client==0.25.0" && \
          # The extension is lmcache.cuda_ops, which is what the wheel branch
          # above and .github/scripts/validate_lmcache_wheel_for_atom.py already
          # assert; it was lmcache.c_ops up to v0.4.x and no alias was left
          # behind. Import rather than glob a path: an editable install is free
          # to keep the .so outside the source tree, and __file__ is the check
          # that actually matters -- a python fallback would not end in .so.
          "${VENV_PYTHON}" -c "import torch; \
      torch.cuda.is_available = lambda: True; \
      import lmcache, lmcache.cuda_ops; \
      from lmcache.v1.cache_engine import LMCacheEngineBuilder; \
      from lmcache.v1.memory_management import MemoryFormat; \
      from lmcache.v1.lookup_client.factory import LookupClientFactory; \
      from lmcache.v1.config import LMCacheEngineConfig; \
      from lmcache.v1.metadata import LMCacheMetadata; \
      assert 'rocm' in torch.__version__, torch.__version__; \
      assert lmcache.cuda_ops.__file__.endswith('.so'), lmcache.cuda_ops.__file__; \
      assert hasattr(lmcache.cuda_ops, 'execute_object_group_transfer'), 'cuda_ops extension is incomplete'; \
      print('OK: lmcache', lmcache.__version__, 'HIP cuda_ops; torch', torch.__version__)" ; \
    fi

# ========== AgentX harness (agentic benchmark client) ==========
# agentx-harness is the client InferenceX benchmarks with: every one of its
# agentic jobs installs the release pinned in
# inferencex-e2e/infx/bench/agentic/requirements.txt into a fresh venv. Pin
# the same release here and follow it by hand.
#
# Its own venv, as in InferenceX: the release pins prometheus-client~=0.23.1,
# pyzmq~=26.4.0 and pandas~=2.3.3, which in /opt/venv would move the server's
# packages. `agentx` and `aiperf` are linked onto PATH.
ARG INSTALL_AGENTX_HARNESS=1
ARG AGENTX_HARNESS_VERSION="1.0.9"
RUN if [ "${INSTALL_AGENTX_HARNESS}" = "1" ]; then \
        echo "========== [ATOM] Install agentx-harness==${AGENTX_HARNESS_VERSION} =========="; \
        rm -rf /opt/agentx-venv && \
        "${VENV_PYTHON}" -m venv /opt/agentx-venv && \
        /opt/agentx-venv/bin/python -m pip install --no-cache-dir \
            "agentx-harness==${AGENTX_HARNESS_VERSION}" && \
        ln -sf /opt/agentx-venv/bin/agentx /opt/agentx-venv/bin/aiperf /usr/local/bin/ && \
        test "$(agentx --version)" = "${AGENTX_HARNESS_VERSION}"; \
    else \
        echo "========== Skipped agentx-harness (INSTALL_AGENTX_HARNESS=0) =========="; \
    fi

# ========== Final ROCm 10 stack validation ==========
# Last line of defense, after every component install has had its chance to
# perturb the stack: the torch trio must still be the +rocm10.x builds, Triton
# must still be the SDK's, no NVIDIA CUDA runtime package may be present, and
# pip check must be clean (modulo one known cosmetic conflict). A failure here
# means some component's requirements silently replaced the ROCm stack — the
# exact failure mode PIP_CONSTRAINT exists to prevent, so treat it as a broken
# image, not a warning.
RUN if [ "${ATOM_BASE_IMAGE}" = "rocm10-base" ]; then \
        echo "========== [ATOM] Final ROCm 10 stack validation =========="; \
        # pip check, minus the one known conflict that cannot be satisfied
        # by ANY version: atom wants prometheus_client>=0.25, lmcache 0.4.5
        # caps <=0.24.1. The ROCm 7 nightly image ships the same conflict
        # silently (it has no pip check at all); 0.25 works at runtime for
        # both. Filter exactly that line, fail on anything else.
        if ! python -m pip check -q 2>/dev/null; then \
            # pip check failed: allow only the known unsatisfiable\
            # prometheus_client pin, fail on anything else.\
            if python -m pip check 2>&1 | grep -v "prometheus.client" | grep -q "."; then \
                echo "pip check reported unexpected conflicts:"; \
                python -m pip check 2>&1 | grep -v "prometheus.client"; \
                exit 1; \
            fi; \
            echo "pip check: only the known prometheus_client pin (atom>=0.25 / lmcache<=0.24.1)"; \
        else \
            echo "pip check clean"; \
        fi; \
        python -c "import torch, triton, torchvision, torchaudio; from importlib.metadata import version; \
assert torch.version.hip is not None, torch.__version__; \
assert '+rocm10' in torch.__version__, torch.__version__; \
assert 'rocm10' in version('triton'), version('triton'); \
print('final stack: torch', torch.__version__, '| triton', version('triton'), \
      '| torchvision', torchvision.__version__, '| torchaudio', torchaudio.__version__)" && \
        if pip list --format=freeze 2>/dev/null | grep -Eq '^nvidia-.*-cu[0-9]+'; then \
            echo "ERROR: NVIDIA CUDA runtime packages leaked into the final image"; \
            exit 1; \
        fi && \
        # aiter is deliberately absent: its import runs chip detection
        # (rocminfo) and there is no GPU during a docker build, so the import
        # dies on CalledProcessError — an environment limit, not a stack
        # problem. aiter imports fine at runtime (the golden test covers it).
        # amdsmi is likewise optional: on the 10.1 nightly SDK neither the
        # SDK's share/amd_smi nor the ABI-incompatible PyPI wheel can import
        # (see the rocm10-base amdsmi step); numa_utils degrades gracefully.
        python -c "import mori, atom; \
print('component imports ok: mori, atom (aiter needs a GPU: runtime-only; amdsmi optional)')"; \
    fi

# Guarantee the pinned Triton survived every install above: re-pin if
# something pulled a different one, then assert the exact version or fail the
# build -- the image must never silently ship a Triton the prebuilt kernels
# were not compiled against. The rocm10-base exclusion is gone with its reason:
# it existed because this re-pin would have force-reinstalled a rocm7.2.0
# wheel onto the ROCm 10 stack, and the workflow now passes each line's own
# index and versions.
ARG TRITON_INDEX_URL="https://pypi.amd.com/triton/release-1031/rocm-7.2.0/simple/"
ARG TRITON_PIN_VERSION="3.9.0+amd.rocm7.2.0.git24d5394c"
ARG TRITON_KERNELS_PIN_VERSION="1.0.0+amd.rocm7.2.0.git24d5394c"
RUN if [ -n "${TRITON_PIN_VERSION}" ]; then \
        cur="$("${VENV_PYTHON}" -c 'import importlib.metadata as m; print(m.version("triton"))' 2>/dev/null || echo none)"; \
        if [ "${cur}" != "${TRITON_PIN_VERSION}" ]; then \
            echo "[atom_image] Triton drifted to ${cur}; re-pinning ${TRITON_PIN_VERSION}"; \
            "${VENV_PYTHON}" -m pip install --index-url "${TRITON_INDEX_URL}" --force-reinstall --no-deps \
                "triton==${TRITON_PIN_VERSION}" "triton_kernels==${TRITON_KERNELS_PIN_VERSION}"; \
        fi; \
        "${VENV_PYTHON}" -c "import importlib.metadata as m; v=m.version('triton'); assert v == '${TRITON_PIN_VERSION}', 'Triton dist is '+v+', expected ${TRITON_PIN_VERSION}'; print('[atom_image] final triton', v)"; \
    fi

# Install the paired runtime after dependency installation. Preserve old image
# tags for rollback; changing ROCM_RUNTIME_COMMIT selects a different backport.
COPY --from=build_rocm_runtime /staging/ /opt/rocm/
# Hard links rather than symlinks: ldconfig rewrites SONAME symlinks but cannot
# re-point an inode, so absolute-path loads of the old versioned filenames have
# to land on the new inode. This is upstream vLLM's replacement method.
RUN set -eux; \
    if ! grep -Eq '^7\.2\.4([+-]|$)' /opt/rocm/.info/version; then exit 0; fi; \
    # The builder ran for this flavor, so its outputs have to be here. Failing
    # closed is the point: publishing an image that silently carries the stock
    # runtime is the failure this stage exists to prevent.
    test -s /opt/rocm/.info/atom-rocm-runtime-commit; \
    test -s /opt/rocm/.info/atom-rocm-runtime-sonames; \
    cd /opt/rocm/lib; \
    while read -r soname; do \
        [ -n "$soname" ] || continue; \
        # readlink -f exits 0 and prints the would-be path for a DANGLING link.
        # Without this guard a COPY that did not deliver the target makes the
        # touch below CREATE a 0-byte file, which the loop then hard-links over
        # the real runtime. set -eux cannot see any of that.
        if [ -L "$soname" ]; then [ -e "$soname" ]; fi; \
        ours="$(readlink -f "$soname")"; \
        [ -s "$ours" ]; \
        # touch forces the overlayfs copy-up that lets the layer tar record the
        # hard links below as aliases instead of as separate copies.
        touch "$ours"; \
        for f in "$soname".*; do \
            [ -f "$f" ] && [ ! -L "$f" ] || continue; \
            [ "$f" -ef "$ours" ] || ln -f "$ours" "$f"; \
        done; \
    done < /opt/rocm/.info/atom-rocm-runtime-sonames; \
    ldconfig; \
    # Prove the swap landed. Until this exists every failure path above ends in
    # a successfully published image carrying the stock runtime.
    hsa="$(grep -m1 '^libhsa-runtime64\.so\.' /opt/rocm/.info/atom-rocm-runtime-sonames)"; \
    nm -D "/opt/rocm/lib/$hsa" | grep -q hsa_amd_signal_create_v2

CMD ["/bin/bash"]
