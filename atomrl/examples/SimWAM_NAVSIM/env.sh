#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# Environment shared by run_grpo.sh and run_navtest_eval.sh. Source it after setting HERE (this
# directory) and NAVSIM_DATA_SPLIT (trainval or test); it sets SIMWAM and ATOMRL_ROOT.

export ATOMRL_ROOT="$(cd "$HERE/../.." && pwd)"
SIMWAM="${SIMWAM_ROOT:-${WORK:?set WORK or SIMWAM_ROOT}/src/SimWAM}"
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-$CUDA_VISIBLE_DEVICES}"
fi
# GPU_MAX_HW_QUEUES (HIP hardware queues per device, default 4) is read when HIP initializes, so
# export it before launching, e.g. GPU_MAX_HW_QUEUES=1 (or 2) where the first FSDP2 forward at world
# size 2 stalls on a cross-queue wait. It is not set here: the default runs keep HIP's 4 queues.
# optimization switches (options.py); configs/optimizations_bitexact.yaml for the bit-identical mode
export OPT_CONFIG="${OPT_CONFIG:-$HERE/configs/optimizations.yaml}"
export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-$SIMWAM/checkpoints}"
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$SIMWAM/data/navsim/maps}"
export NAVSIM_DEVKIT_ROOT="${NAVSIM_DEVKIT_ROOT:-$SIMWAM/navsim}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-$SIMWAM/data/navsim}"
export NAVSIM_LOG_PATH="${NAVSIM_LOG_PATH:-$OPENSCENE_DATA_ROOT/navsim_logs/$NAVSIM_DATA_SPLIT}"
export NAVSIM_SENSOR_BLOBS_PATH="${NAVSIM_SENSOR_BLOBS_PATH:-$OPENSCENE_DATA_ROOT/sensor_blobs/$NAVSIM_DATA_SPLIT}"
export PYTHONPATH="${ATOMRL_ROOT}:${SIMWAM}/src:${NAVSIM_DEVKIT_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
