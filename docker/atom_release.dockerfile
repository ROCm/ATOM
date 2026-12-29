ARG GPU_ARCH="gfx942;gfx950"
# Pin the Triton build AITER's kernel configs are tuned against (a tile that
# fits LDS under one build can overflow it under another, ROCm/aiter#8266).
ARG TRITON_INDEX_URL="https://pypi.amd.com/triton/release-1031/rocm-10.3.0/simple/"
ARG TRITON_PIN_VERSION="3.9.0+amd.rocm10.3.0.git24d5394c"
ARG TRITON_KERNELS_PIN_VERSION="1.0.0+amd.rocm10.3.0.git24d5394c"

# ====================================================================
# ATOM image: multi-stage parallel build
#
# BuildKit runs independent builder stages in parallel:
#   rocm-base ── base ── build_aiter ── atom_image (install MORI/ATOM)
#
# Triton is NOT built from source: the base stage pins an AMD wheel, and both
# AITER installs keep it via AITER_USE_SYSTEM_TRITON=1.
# ====================================================================

# --------------------------------------------------------------------
# Stage 0: ROCm base (pip SDK assembly on plain Ubuntu).
#
# ROCm comes as pip wheels in site-packages (ported from sglang's rocm1000-base).
# Pinned to 10.3.0rc0: no GA yet has HIP's device-memory queue signals, the TP8
# queue fix (rocm-systems #15732) and the H2D wait fix (#16927).
# --------------------------------------------------------------------
FROM ubuntu:24.04 AS rocm-base

# Redeclare the global selector here so --build-arg GPU_ARCH lands in this
# stage too; every device payload below is derived from it.
ARG GPU_ARCH

ARG ROCM_SDK_VERSION="10.3.0rc0"
ARG ROCM_TORCH_VERSION="2.14.0"
ARG ROCM_TORCHVISION_VERSION="0.29.0"
ARG ROCM_TORCHAUDIO_VERSION="2.11.0.3"
ARG ROCM_INDEX_URL="https://rc.repo.amd.com/rocm/whl-next/"
# ENV (not just ARG) so downstream stages (base, atom_image, ...) can pass it
# as --extra-index-url when resolving packages whose only home is the AMD
# channel (e.g. torch's Requires-Dist: triton==<local rocm version>).
ENV ROCM_INDEX_URL=${ROCM_INDEX_URL}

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

# One device payload per arch in GPU_ARCH.
RUN set -eux; \
    for arch in $(printf '%s' "${GPU_ARCH}" | tr ';' ' '); do \
        python3 -m pip install --no-cache-dir \
            --index-url ${ROCM_INDEX_URL} \
            "rocm-sdk-device-${arch}==${ROCM_SDK_VERSION}" \
            "amd-torch-device-${arch}==${ROCM_TORCH_VERSION}+rocm${ROCM_SDK_VERSION}" \
            "amd-torchvision-device-${arch}==${ROCM_TORCHVISION_VERSION}+rocm${ROCM_SDK_VERSION}"; \
    done; \
    python3 -m pip install --no-cache-dir \
        --index-url ${ROCM_INDEX_URL} \
        "rocm-sdk-core==${ROCM_SDK_VERSION}" \
        "rocm-sdk-libraries==${ROCM_SDK_VERSION}" \
        "rocm-sdk-devel==${ROCM_SDK_VERSION}" \
        "torch==${ROCM_TORCH_VERSION}+rocm${ROCM_SDK_VERSION}" \
        "torchvision==${ROCM_TORCHVISION_VERSION}+rocm${ROCM_SDK_VERSION}" \
        "torchaudio==${ROCM_TORCHAUDIO_VERSION}+rocm${ROCM_SDK_VERSION}" \
        triton; \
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
# 10.3 keeps hipCUB / rocPRIM / libhipcxx under include/hipccl.
ENV CPATH=$ROCM_HOME/include:$ROCM_HOME/include/hipccl
ENV LIBRARY_PATH=$ROCM_HOME/lib
ENV LD_LIBRARY_PATH=$ROCM_HOME/lib
RUN echo 'export PATH=$ROCM_HOME/llvm/bin:$ROCM_HOME/bin:$PATH' >> /etc/bash.bashrc

# The SDK's hsakmtTargets.cmake hardcodes /usr/lib64/libc.so from its own build
# host; Ubuntu keeps libc in /lib/x86_64-linux-gnu, so cmake would otherwise
# fail with "ninja: error: /usr/lib64/libc.so missing and no known rule to make it".
RUN mkdir -p /usr/lib64 && ln -sf /lib/x86_64-linux-gnu/libc.so /usr/lib64/libc.so

# ROCm lives in site-packages here, but AITER shells out to
# /opt/rocm/llvm/bin/amdgpu-arch at runtime to pick DEFAULT_GPU_ARCH,
# Mooncake's cmake expects /opt/rocm, and the amdsmi pip
# install below refers to /opt/rocm/share/amd_smi.
RUN ln -s ${ROCM_HOME} /opt/rocm

# rocprofiler-register attaches a tool on torch import, which turns off HIP's
# device-memory queue signals. Set 1 to profile: at 0 torch.profiler records no
# GPU kernels.
ENV ROCPROFILER_REGISTER_ENABLED=0

# amdsmi backs numa_utils' optional NUMA detection. Install the SDK's package
# where it is pip-installable; never PyPI's wheel, which is ABI-incompatible
# with the SDK's libamd_smi.so and breaks every import that touches amdsmi.
RUN if [ -f /opt/rocm/share/amd_smi/setup.py ] || [ -f /opt/rocm/share/amd_smi/pyproject.toml ]; then \
        cd /opt/rocm/share/amd_smi && python3 -m pip install --no-cache-dir .; \
    else \
        echo "WARNING: SDK share/amd_smi is not pip-installable; skipping amdsmi"; \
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
# Stage 1: Common base (apt + pip foundations, shared by all builders)
# --------------------------------------------------------------------
FROM rocm-base AS base

ARG GPU_ARCH
ENV GPU_ARCH_LIST=$GPU_ARCH
ENV PYTORCH_ROCM_ARCH=$GPU_ARCH

# Use the legacy HSA IPC mode. The new mode keeps GPU memory pinned after
# hipFree when a rank dies, so a crashed vLLM/LMCache worker leaves its VRAM
# behind and the server crash-loops on "not enough free GPU memory".
# Set in the base stage so every downstream image (atom, vllm-atom, sglang-atom)
# inherits it. See https://github.com/ROCm/rocm-libraries/issues/6266 and the
# same setting in vllm's own docker/Dockerfile.rocm.
ENV HSA_ENABLE_IPC_MODE_LEGACY=1

# Build-time only (ARG, not ENV): wheels pip downloads during the build are not
# left in /root/.cache/pip of a layer, while pip inside the shipped image keeps
# its default cache. atom_image declares it again; images built FROM the
# shipped image do not inherit it, so the plugin Dockerfiles declare their own.
ARG PIP_NO_CACHE_DIR=1

# AITER's prebuilt and runtime-JIT modules must use the same pybind ABI.
RUN pip install --upgrade pip "pybind11==3.0.4" && \
    apt-get update && \
    apt --fix-broken install -y && \
    apt-get install -y \
        git cython3 ibverbs-utils openmpi-bin libopenmpi-dev \
        libpci-dev cmake libdw1 locales && \
    rm -rf /var/lib/apt/lists/*

# Register the SDK's library directories with the dynamic linker.
RUN ROCM_SDK_LIB_DIRS="$(python -c \
        'import glob, os; print("\n".join(sorted({os.path.dirname(p) for p in glob.glob("/opt/venv/lib/python*/site-packages/_rocm_sdk*/lib/*.so*")})))')" && \
    if [ -n "${ROCM_SDK_LIB_DIRS}" ]; then \
        printf '%s\n' "${ROCM_SDK_LIB_DIRS}" \
            > /etc/ld.so.conf.d/rocm-python-sdk.conf; \
        ldconfig; \
    fi

# The pip SDK's rocm_smi cmake config requires `pkg-config libdrm`, and the SDK
# vendors the libdrm headers without a .pc file.
RUN apt-get update && \
    apt-get install -y --no-install-recommends pkg-config libdrm-dev && \
    rm -rf /var/lib/apt/lists/* && \
    pkg-config --exists libdrm

# Fail here if an earlier step let a PyPI CUDA torch or NVIDIA runtime
# packages into the venv.
RUN python -m pip check && \
    python -c "import torch; assert torch.version.hip is not None, torch.__version__" && \
    if pip list --format=freeze 2>/dev/null | grep -Eq '^nvidia-.*-cu[0-9]+'; then \
        echo "ERROR: NVIDIA CUDA runtime packages leaked into the image"; \
        exit 1; \
    fi

ARG TRITON_INDEX_URL
ARG TRITON_PIN_VERSION
ARG TRITON_KERNELS_PIN_VERSION
RUN echo "========== [base] Pin Triton ${TRITON_PIN_VERSION} (index ${TRITON_INDEX_URL}) ==========" && \
    pip install --index-url "${TRITON_INDEX_URL}" --force-reinstall --no-deps \
        "triton==${TRITON_PIN_VERSION}" \
        "triton_kernels==${TRITON_KERNELS_PIN_VERSION}" && \
    python -c "import importlib.metadata as m; print('triton pinned ->', m.version('triton'))"

# --------------------------------------------------------------------
# Stage 2: Aiter
# --------------------------------------------------------------------
FROM base AS build_aiter
ARG AITER_REPO="https://github.com/ROCm/aiter.git"
ARG AITER_COMMIT="HEAD"
ARG PREBUILD_KERNELS=1
ARG MAX_JOBS
# Keep the base stage's Triton (skip AITER's install_triton.sh).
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

# --------------------------------------------------------------------
# Stage 3: Final merge — collect all build artifacts + install MORI/ATOM
# --------------------------------------------------------------------
FROM base AS atom_image
ARG ATOM_REPO="https://github.com/ROCm/ATOM.git"
ARG ATOM_COMMIT="HEAD"
ARG PIP_NO_CACHE_DIR=1

# pip packages (lm-eval is lightweight, install directly)
RUN pip install lm-eval[api]

# MORI nightly wheel. It needs the SDK's vendored libdrm/NUMA (rocm_sysdeps) on
# the search paths; their sonames are librocm_sysdeps_*-prefixed, so ldconfig
# shadows nothing.
RUN echo "========== [ATOM] Installing MORI nightly ==========" && \
    ROCM_SYSDEPS="${ROCM_HOME}/lib/rocm_sysdeps" && \
    echo "${ROCM_SYSDEPS}/lib" > /etc/ld.so.conf.d/rocm-sysdeps.conf && \
    export CPATH="${ROCM_SYSDEPS}/include:${CPATH}" && \
    export LIBRARY_PATH="${ROCM_SYSDEPS}/lib:${LIBRARY_PATH}" && \
    ldconfig && \
    pip install --pre amd-mori-nightly && \
    python -c "import mori; print(f'mori: {mori.__file__}')" && \
    pip show amd-mori-nightly

# ========== Mooncake TransferEngine ==========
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

# Aiter: copy compiled source tree + re-register editable install
# (pip install -e creates egg-link automatically, no need to COPY them)
# Same AITER_USE_SYSTEM_TRITON=1 as build_aiter.
COPY --from=build_aiter /app/aiter-test /app/aiter-test
RUN cd /app/aiter-test && \
    AITER_USE_SYSTEM_TRITON=1 pip install -e . --no-build-isolation && \
    pip show amd-aiter

# Reproduces the packages install_triton.sh used to leave behind
# (triton_kernels and its pytest), without its Triton reinstall.
ARG ROCM10_TRITON_KERNELS_INDEX_URL="https://pypi.amd.com/triton/release_0914/rocm-7.2.0/simple/"
ARG ROCM10_TRITON_KERNELS_SPEC="triton-kernels==1.0.0"
RUN python3 -m pip install --extra-index-url "${ROCM10_TRITON_KERNELS_INDEX_URL}" "${ROCM10_TRITON_KERNELS_SPEC}" && \
    python3 -c "import triton_kernels; from importlib.metadata import version; \
assert 'rocm10' in version('triton'), version('triton'); \
print('triton', version('triton'), '| triton_kernels', version('triton_kernels'), '| pytest', version('pytest'))"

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

# ========== LMCache for KV offload ==========
# Built from source: no ROCm 10 wheel. Needs >= v0.5.0 for C++20 (torch 2.14).
# LMCache >= v0.5.9 ships the legacy in-process engine in lmcache_inprocess.
ARG LMCACHE_TAG=v0.6.0rc1
ARG LMCACHE_INPROCESS_TAG=v0.1.0rc4
RUN echo "========== [ATOM] LMCache HIP cuda_ops (${LMCACHE_TAG}, inprocess=${LMCACHE_INPROCESS_TAG}, arch=${PYTORCH_ROCM_ARCH}) ==========" && \
    git clone --depth 1 --branch "${LMCACHE_TAG}" https://github.com/LMCache/LMCache.git /opt/LMCache && \
    cd /opt/LMCache && \
    "${VENV_PYTHON}" -m pip install -r requirements/build.txt && \
    CXX=hipcc BUILD_WITH_HIP=1 \
      "${VENV_PYTHON}" -m pip install . --no-build-isolation --no-deps && \
    git clone --depth 1 --branch "${LMCACHE_INPROCESS_TAG}" https://github.com/LMCache/LMCache_inprocess.git /opt/LMCache_inprocess && \
    "${VENV_PYTHON}" -m pip install /opt/LMCache_inprocess --no-build-isolation --no-deps && \
    "${VENV_PYTHON}" -m pip install \
        --extra-index-url "${ROCM_INDEX_URL}" \
        -r requirements/common.txt \
        -r requirements/rocm_core.txt && \
    # common.txt pins prometheus_client<=0.24.1, downgrading ATOM's required
    # >=0.25; restore ATOM's pin (lmcache only uses it for optional metrics).
    "${VENV_PYTHON}" -m pip install "prometheus_client==0.25.0" && \
    # cufile-python (from common.txt) ships a top-level `tests` package that
    # shadows ATOM's tests/.
    rm -rf "$("${VENV_PYTHON}" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/tests"

# Both LMCache wheels install into the same package. Check the installed
# package with isolated Python so a source checkout cannot shadow it.
RUN "${VENV_PYTHON}" -I -c "import torch; \
      torch.cuda.is_available = lambda: True; \
      import lmcache, lmcache.cuda_ops, lmcache.lmcache_native; \
      from lmcache.integration.atom import AtomMPSchedulerAdapter, lmcache_chunk_hashes; \
      from lmcache.inprocess.v1.cache_engine import LMCacheEngineBuilder; \
      from lmcache.v1.memory_management import MemoryFormat; \
      from lmcache.inprocess.v1.lookup_client.factory import LookupClientFactory; \
      from lmcache.inprocess.v1.config import LMCacheEngineConfig; \
      from lmcache.inprocess.v1.metadata import LMCacheMetadata; \
      from lmcache.v1.platform.devices.rocm import vmm_bindings; \
      assert AtomMPSchedulerAdapter.ACCEPTS_CALLER_CHUNK_HASHES; \
      assert 'rocm' in torch.__version__, torch.__version__; \
      assert lmcache.cuda_ops.__file__.endswith('.so'), lmcache.cuda_ops.__file__; \
      assert hasattr(lmcache.cuda_ops, 'execute_object_group_transfer'), 'cuda_ops extension is incomplete'; \
      print('OK: lmcache', lmcache.__version__, 'HIP cuda_ops; torch', torch.__version__)"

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

# ========== atom-mono (precompiled gfx950 decode kernels for DeepSeek V4.1 Flash) ==========
# Optional: if any step fails, the log says which one and the image ships without the wheel,
# on ATOM's own kernels. The check is one of them: a wheel that does not match this ATOM
# would stop the V4.1 server at start. `all` loads the extensions that are installed and is
# a no-op when there are none. Turn off at run time with ATOM_EXTENSIONS= .
ARG INSTALL_ATOM_MONO=1
ARG ATOM_MONO_WHEEL_URL="https://github.com/ROCm/ATOM/releases/download/atom-mono-wheels/atom_mono-0.1.1.dev15%2Bg2d2056f55-py3-none-any.whl"
ARG ATOM_MONO_SHA256="13a28a7ae8e862ab336b1ae022e0ef1fac8703f2c8aff644bed9b32be422ae30"
RUN if [ "${INSTALL_ATOM_MONO}" = "1" ]; then \
        echo "========== [ATOM] Install atom-mono =========="; \
        whl="/tmp/$(basename "${ATOM_MONO_WHEEL_URL}" | sed 's/%2B/+/')"; \
        why=""; \
        curl -fSL --retry 3 "${ATOM_MONO_WHEEL_URL}" -o "${whl}" || why="download failed"; \
        [ -n "${why}" ] || echo "${ATOM_MONO_SHA256}  ${whl}" | sha256sum -c - \
            || why="SHA-256 mismatch, the pinned file was replaced"; \
        [ -n "${why}" ] || "${VENV_PYTHON}" -m pip install --no-cache-dir --no-deps "${whl}" \
            || why="pip install failed"; \
        [ -n "${why}" ] || "${VENV_PYTHON}" -m atom_mono.check \
            || why="it does not match this ATOM, see the error above"; \
        if [ -z "${why}" ]; then \
            echo "atom-mono enabled"; \
        else \
            echo "WARNING: atom-mono NOT installed, V4.1 falls back to ATOM's own kernels: ${why}"; \
            "${VENV_PYTHON}" -m pip uninstall -y atom-mono; \
        fi; \
        rm -f "${whl}"; \
    else \
        echo "========== Skipped atom-mono (INSTALL_ATOM_MONO=0) =========="; \
    fi
ENV ATOM_EXTENSIONS=all

# ========== Final stack validation ==========
# pip check ignores one known conflict: atom wants prometheus_client>=0.25,
# lmcache caps it.
RUN if python -m pip check 2>&1 | grep -v -e "prometheus.client" -e "^No broken requirements" | grep -q "."; then \
        python -m pip check; exit 1; \
    fi && \
    python -c "import torch, torchvision, torchaudio; from importlib.metadata import version; \
assert '+rocm10' in torch.__version__, torch.__version__; \
assert 'rocm10' in version('triton'), version('triton'); \
print('final stack: torch', torch.__version__, '| triton', version('triton'))" && \
    if pip list --format=freeze 2>/dev/null | grep -Eq '^nvidia-.*-cu[0-9]+'; then \
        echo "ERROR: NVIDIA CUDA runtime packages leaked into the final image"; \
        exit 1; \
    fi && \
    python -c "import mori, atom"

# Re-pin Triton if a later install replaced it, then assert the exact build.
ARG TRITON_INDEX_URL
ARG TRITON_PIN_VERSION
ARG TRITON_KERNELS_PIN_VERSION
RUN cur="$("${VENV_PYTHON}" -c 'import importlib.metadata as m; print(m.version("triton"))' 2>/dev/null || echo none)"; \
    if [ "${cur}" != "${TRITON_PIN_VERSION}" ]; then \
        echo "[atom_image] Triton drifted to ${cur}; re-pinning ${TRITON_PIN_VERSION}"; \
        "${VENV_PYTHON}" -m pip install --index-url "${TRITON_INDEX_URL}" --force-reinstall --no-deps \
            "triton==${TRITON_PIN_VERSION}" "triton_kernels==${TRITON_KERNELS_PIN_VERSION}"; \
    fi; \
    "${VENV_PYTHON}" -c "import importlib.metadata as m; v=m.version('triton'); assert v == '${TRITON_PIN_VERSION}', 'Triton dist is '+v+', expected ${TRITON_PIN_VERSION}'; print('[atom_image] final triton', v)"

CMD ["/bin/bash"]
