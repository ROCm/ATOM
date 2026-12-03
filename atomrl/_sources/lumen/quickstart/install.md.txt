# Installation and Prerequisites

Lumen ships in ATOM as the `atomrl.lumen` package of the separate `atomrl` distribution; it is not installed as a standalone package. For the examples, the simplest route is a prebuilt image; see {doc}`/lumen/containers/docker`.

## Requirements

| Requirement | Version |
|-------------|---------|
| Python | >= 3.10 |
| PyTorch | ROCm build matching the host or container ROCm |
| ROCm | The examples' images use ROCm 7 |
| Hardware | AMD Instinct gfx942 (MI300X / MI308X / MI325X) or gfx950 (MI350X / MI355X); MXFP4 training needs gfx950 |

## User Install

```bash
git clone https://github.com/ROCm/ATOM.git
cd ATOM
git checkout main
pip install torch triton amd-aiter
pip install --no-build-isolation --no-deps -e .
LUMEN_BUILD_EXTENSIONS=1 pip install --no-build-isolation -e ./atomrl
```

## Developer Install

```bash
git clone https://github.com/ROCm/ATOM.git
cd ATOM
git checkout main
pip install torch triton amd-aiter pytest pytest-xdist torchao
pip install --no-build-isolation --no-deps -e .
LUMEN_BUILD_EXTENSIONS=1 pip install --no-build-isolation -e ./atomrl
```

## Third-party Libraries

Lumen delegates kernel execution and communication to two AMD-native libraries:

| Library | PyPI Package | Purpose |
|---------|-------------|---------|
| [AITER](https://github.com/ROCm/aiter) | `amd-aiter` | GPU kernels: attention, GEMM, normalization, RoPE, MoE, fused MLP, cross-entropy, quantization (ASM / CK / Triton backends) |
| [MORI](https://github.com/ROCm/mori) | `mori` | RDMA + GPU communication: MORI-CCL (collective ops), MORI-EP (MoE expert dispatch) |

Case images install these dependencies explicitly before installing ATOM.

`LUMEN_BUILD_EXTENSIONS=1` is fail-fast: it requires ROCm Torch, `HIP_HOME`,
and `hipcc`. Omit it for CPU/general wheels; `atomrl.lumen` then uses its
Python/Triton runtime fallbacks.

## Verify Installation

```python
import atomrl.lumen
from atomrl.lumen import LumenConfig
from atomrl.lumen.quantize import QuantConfig, QuantFormat, ScalingType

print("atomrl", atomrl.lumen.__version__)
print("Lumen ready.")
```

`__version__` is the installed `atomrl` distribution's version.
