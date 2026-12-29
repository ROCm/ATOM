#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# One-time setup inside the container: SimWAM at a pinned commit (with its NAVSIM devkit)
# and the trainer packages, without touching the image's ROCm torch, triton or aiter.
# Lumen is the in-tree atomrl.lumen. Weights and NAVSIM data are not downloaded here
# (see README.md). Safe to rerun.
# Usage (container): WORK=/path/to/work bash setup_env.sh
set -euo pipefail
: "${WORK:?}"
SRC=$WORK/src
SIMWAM_COMMIT=1433ee7e06a62bd8b89da74455df0d82bda7b726
mkdir -p "$SRC" "$WORK/env"

if [[ ! -d "$SRC/SimWAM/.git" ]]; then
  git clone -q https://github.com/H-EmbodVis/SimWAM.git "$SRC/SimWAM"
fi
git config --global --get-all safe.directory | grep -qx "$SRC/SimWAM" ||
  git config --global --add safe.directory "$SRC/SimWAM"
git -C "$SRC/SimWAM" checkout -q --detach "$SIMWAM_COMMIT"

# The image's ROCm stack and ATOM's pins stay as they are. Nothing below asks pip to resolve
# torch: a local torch build's own requirements may not resolve, so, as in ATOM's Dockerfiles,
# accelerate and DeepSpeed go in with --no-deps and their other requirements are listed.
python3 - > "$WORK/env/constraints.txt" <<'PY'
import importlib.metadata as m
for p in ["torch", "torchvision", "torchaudio", "triton", "numpy", "transformers", "accelerate"]:
    try:
        print(f"{p}=={m.version(p)}")
    except m.PackageNotFoundError:
        pass
PY
PIP=(python3 -m pip install -q --no-cache-dir -c "$WORK/env/constraints.txt")
"${PIP[@]}" \
  "hydra-core>=1.3" "omegaconf>=2.3" einops \
  safetensors imageio imageio-ffmpeg "huggingface-hub>=0.29" modelscope \
  scipy matplotlib pandas pyquaternion tqdm pillow av tensorboard \
  "nuplan-devkit==1.1.1" shapely geopandas sqlalchemy pyogrio fiona rasterio \
  affine pyproj aioboto3 retry \
  pyyaml hjson msgpack ninja packaging psutil py-cpuinfo "pydantic>=2"
python3 -c "import accelerate" 2>/dev/null ||
  "${PIP[@]}" --no-deps accelerate
python3 -m pip install -q --no-cache-dir --no-deps "deepspeed==0.19.8"
python3 -m pip install -q --no-cache-dir --no-deps -e "$SRC/SimWAM"
python3 -m pip install -q --no-cache-dir --no-deps -e "$SRC/SimWAM/navsim"

python3 - <<'PY'
import torch
from aiter.ops.triton.conv.conv3d import conv3d  # noqa: F401  (aiter_conv)
import atomrl.lumen.config  # noqa: F401
import simwam, navsim
import accelerate, deepspeed
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "ndev", torch.cuda.device_count())
print("accelerate", accelerate.__version__, "deepspeed", deepspeed.__version__)
print("simwam", simwam.__file__, "navsim", navsim.__file__)
print("SETUP OK")
PY
