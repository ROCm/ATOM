# Installation and Prerequisites

This page covers hardware and software requirements, the published release image, container-based setup, editable installs for development, third-party stack components, and a short verification snippet.

AtomRL and Lumen are a separate `atomrl` distribution inside the ATOM repository. They are not part of the root `atom` wheel, and their Ray/OmegaConf dependencies are intentionally not installed by `pip install -e .` at the repository root.

## Requirements

| Component | Version / hardware |
| --- | --- |
| Python | >= 3.10 |
| PyTorch | ROCm build matching the container's ROCm |
| ROCm | 7.2 in the release image |
| GPU | AMD Instinct MI300 / MI350 series; the release image is validated on MI350X / MI355X (gfx950) |

```{note}
Match your PyTorch wheel to the ROCm version on the host or inside the container. Mismatched userspace stacks are the most common source of runtime failures on AMD clusters.
```

## Published release image (recommended for the examples)

The release image pins ROCm, PyTorch, AITER, ATOM, Megatron and vLLM, and ships precompiled kernels. The {doc}`/examples/catalog` lists which examples have a recorded pass in it; the long-run and not-yet-run rows do not:

```bash
git clone https://github.com/ROCm/ATOM.git
cd ATOM/atomrl
docker pull rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.3-261119
export DATA_ROOT=/path/to/data
bash examples/run.sh prepare 1
bash examples/run.sh 1
```

`run.sh` mounts the checkout into the image, so code changes take effect on the next run without a rebuild. How the image is built and validated: [`release/VALIDATION.md`](https://github.com/ROCm/ATOM/blob/main/atomrl/release/VALIDATION.md).

## Docker install (build from source)

The repository Docker build installs the root ATOM package and the separate
AtomRL distribution together, including Ray/OmegaConf and optional Lumen
extensions.

```bash
git clone https://github.com/ROCm/ATOM.git
cd ATOM
bash atomrl/docker/build.sh
```

Start the resulting image:

```bash
docker run --rm -it \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host --network=host \
  --security-opt seccomp=unconfined \
  --shm-size=256g \
  -v "$PWD":/workspace/ATOM \
  -w /workspace/ATOM/atomrl \
  atomrl:latest
```

Inside the container, verify the installation:

```bash
python -c "import atom, atomrl, atomrl.lumen; print('ATOM/AtomRL/Lumen: OK')"
```

Do not add Ray or OmegaConf to the root ATOM install and do not install
`atomrl/lumen` as a standalone package.

The repository Dockerfiles build Lumen's optional HIP extensions when the
required ROCm toolchain is available; otherwise the Python/Triton fallbacks
remain available.

## Developer install

The image built above is the development image (pytest, Ruff and MyPy included); `--dev` builds the same image tagged `atomrl:dev`. All images are listed in {doc}`/containers/docker`.

```bash
git clone https://github.com/ROCm/ATOM.git
cd ATOM
bash atomrl/docker/build.sh --dev

# Equivalent direct build
docker build --pull --no-cache \
  --build-arg BASE_IMAGE=rocm/atom-dev:vllm-latest \
  -f atomrl/docker/Dockerfile.dev -t atomrl:dev .
```

The development layer extends the published ATOM vLLM image `rocm/atom-dev:vllm-latest`. Megatron workflows use a fixed ROCm Megatron-LM revision, while AITER and the Lumen HIP extensions are built from their latest source revisions in the container.

For a package-only editable install of AtomRL (this does not install the root `atom` package):

```bash
cd ATOM/atomrl
pip install -e .
python -c "import atomrl; print(atomrl.__file__)"
```

## Third-party libraries

| Library | PyPI / import | Role in AtomRL |
| --- | --- | --- |
| [Lumen](https://github.com/ROCm/ATOM/tree/main/atomrl/lumen) | `atomrl.lumen` | Quantized training: hybrid FP8/MXFP8, AITER-backed kernels, MORI communication hooks |
| [ATOM](https://github.com/ROCm/ATOM) | `atom` | High-throughput inference: FP8, MXFP4, MoE expert parallel, speculative decoding |
| [AITER](https://github.com/ROCm/aiter) | `amd-aiter` | Low-level GPU kernels (attention, GEMM, MoE, norm) |
| [MORI](https://github.com/ROCm/mori) | `mori` | RDMA-aware GPU collectives and MoE expert dispatch |
| [Mooncake](https://github.com/kvcache-ai/Mooncake) | `mooncake` | Transfer engine: async RDMA/TCP hidden-state transport |
| [Ray](https://github.com/ray-project/ray) | `ray` | Controller/worker orchestration and resource placement |

## Verify installation

Run a lightweight import check and print key versions:

```bash
python - <<'PY'
import sys
import torch

print("python", sys.version.split()[0])
print("torch", torch.__version__)
print("cuda/hip available:", torch.cuda.is_available())

import atomrl  # noqa: F401
from atomrl.core.config import AtomRLConfig

cfg = AtomRLConfig()
print("AtomRLConfig OK:", type(cfg).__name__)
PY
```

If `torch.cuda.is_available()` is false on a GPU node, reinstall a ROCm-enabled PyTorch build before debugging AtomRL itself.

Next: {doc}`/quickstart/quick_start` for a minimal GRPO launch and links into the deeper guides.
