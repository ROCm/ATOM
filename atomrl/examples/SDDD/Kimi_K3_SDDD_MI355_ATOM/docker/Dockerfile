# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# Image for Kimi K3 DSpark draft distillation with an ATOM teacher.
#
# One image serves every role: the teacher nodes, the draft node and the
# benchmark server. It is the ATOM development image plus this checkout's ATOM
# and AtomRL, following atomrl/docker/Dockerfile.release without the parts this
# recipe does not use (vLLM, Megatron, Transformer Engine).
#
# Build from the repository root, or run docker/build.sh:
#   docker build -f atomrl/examples/SDDD/Kimi_K3_SDDD_MI355_ATOM/docker/Dockerfile \
#                -t kimi_k3_dspark_atom:latest .
#
# BASE_IMAGE is a rolling tag by default. For a run that has to be repeatable,
# pass the digest of a base you have validated (rocm/atom-dev@sha256:...): the
# base decides the PyTorch and ROCm versions, and every node must run the same
# image.

ARG BASE_IMAGE=rocm/atom-dev:latest
FROM ${BASE_IMAGE}

SHELL ["/bin/bash", "-lc"]
WORKDIR /opt/atomrl

ARG PYTORCH_ROCM_ARCH=gfx950
ARG AITER_REPO=https://github.com/ROCm/aiter.git
# The AITER revision this recipe was validated with; atomrl/docker/Dockerfile.release
# may pin a newer one.
ARG AITER_SHA=c813348adc360f077c9bd040ee8de68bb7ade0f7
ARG AITER_DIR=/app/aiter-test

ENV ATOM_DIR=/opt/atomrl/ATOM \
    AITER_DIR=${AITER_DIR} \
    PYTORCH_ROCM_ARCH=${PYTORCH_ROCM_ARCH} \
    GPU_ARCHS=${PYTORCH_ROCM_ARCH}

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      build-essential git ninja-build cmake && \
    rm -rf /var/lib/apt/lists/*

COPY . /opt/atomrl/ATOM

# Reuse the base image's AITER checkout when it is already at the pinned
# revision; otherwise move that checkout, with its submodules, to it and drop
# the kernels the base compiled for the old revision. Keep the base's Triton
# when AITER runs its editable install.
RUN set -eux; \
    export AITER_USE_SYSTEM_TRITON=1; \
    current="$(git -C "${AITER_DIR}" rev-parse HEAD 2>/dev/null || true)"; \
    if [ "${current}" != "${AITER_SHA}" ]; then \
      if [ ! -d "${AITER_DIR}/.git" ]; then \
        rm -rf "${AITER_DIR}"; \
        git init -q "${AITER_DIR}"; \
        git -C "${AITER_DIR}" remote add origin "${AITER_REPO}"; \
      fi; \
      git -C "${AITER_DIR}" fetch --depth=1 origin "${AITER_SHA}"; \
      git -C "${AITER_DIR}" checkout --detach "${AITER_SHA}"; \
      git -C "${AITER_DIR}" submodule update --init --recursive; \
      rm -rf "${AITER_DIR}"/aiter/jit/*.so "${AITER_DIR}"/aiter/jit/build; \
    fi; \
    pip install -r "${AITER_DIR}/requirements.txt"; \
    pip install --no-build-isolation --no-deps -e "${AITER_DIR}"

# ATOM and AtomRL from this checkout. Any resolution that reaches torch, as
# Accelerate's does, would replace the ROCm build of PyTorch, so Ray and
# OmegaConf are resolved on their own and Accelerate and AtomRL go in without
# their dependencies; the comparison at the end fails the build if anything
# here replaced PyTorch.
RUN set -eux; \
    torch_before="$(python -c 'import torch; print(torch.__version__)')"; \
    pip install --upgrade "setuptools>=77,<80" setuptools-scm; \
    pip install datasets safetensors pyzmq; \
    pip install "ray[default]>=2.9" "omegaconf>=2.3,<2.4"; \
    pip install --no-deps "accelerate>=1.16,<2"; \
    cd /opt/atomrl/ATOM; \
    pip install --no-build-isolation --no-deps -e .; \
    LUMEN_BUILD_EXTENSIONS=1 pip install --no-build-isolation --no-deps -e ./atomrl; \
    torch_after="$(python -c 'import torch; print(torch.__version__)')"; \
    if [ "${torch_before}" != "${torch_after}" ]; then \
      echo "FATAL: PyTorch changed: ${torch_before} -> ${torch_after}" >&2; \
      exit 1; \
    fi

ENV PYTHONPATH=/opt/atomrl/ATOM:${AITER_DIR}:/opt/atomrl/ATOM/atomrl:${PYTHONPATH:-}

# Fail the build, not the run, when the pieces do not fit. There is no GPU
# during a build, so nothing here loads a model: preflight.py checks the ATOM
# interfaces the teacher builds on and the shipped configs.
RUN set -eux; \
    python -c "import torch; assert torch.version.hip is not None, 'not a ROCm build of PyTorch'; print(torch.__version__, torch.version.hip)"; \
    python -c "import atom, atomrl; assert atom.__file__.startswith('/opt/atomrl/ATOM/'), atom.__file__; print(atom.__file__, atomrl.__file__)"; \
    python -c "import ray, omegaconf, zmq, mooncake.store; print('dependencies import')"; \
    python /opt/atomrl/ATOM/atomrl/examples/SDDD/Kimi_K3_SDDD_MI355_ATOM/selfcheck/preflight.py

RUN python -c "import torch, pathlib; print(pathlib.Path(torch.__file__).parent / 'lib')" \
      > /etc/ld.so.conf.d/torch.conf && ldconfig

WORKDIR /opt/atomrl/ATOM/atomrl

ENV PYTHONUNBUFFERED=1 \
    GLOG_minloglevel=3 \
    MOONCAKE_LOG_LEVEL=FATAL \
    AITER_LOG_LEVEL=WARNING

CMD ["/bin/bash"]
