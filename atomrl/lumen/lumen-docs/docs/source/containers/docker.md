# Build Docker Images

Lumen recipes run in containers built from the ATOM repository. Build every image from the **ATOM repository root** unless the row says otherwise.

## Images

| Image | Dockerfile / script | Use |
|---|---|---|
| `rocm/atom-dev:lumen-examples-runbook-gfx950-rocm7.14.0-261107` (published) | — | Fixed image for the {doc}`/examples/runbook` |
| `atomrl:lumen-latest`, `lumen/tests:latest` | [`atomrl/docker/Dockerfile.lumen`](https://github.com/ROCm/ATOM/blob/main/atomrl/docker/Dockerfile.lumen) | Latest source: fetches the current AITER revision from upstream; used by the CI README-case shard and as the base of the Qwen3 MXFP4 and DeepSeek-V4 images |
| `atomrl:lumen-release` | [`atomrl/docker/Dockerfile.lumenrelease`](https://github.com/ROCm/ATOM/blob/main/atomrl/docker/Dockerfile.lumenrelease) | Fixed source: the AITER revision recorded in the Dockerfile |
| `lumen/mxfp4-lumen:gfx950` | [`examples/qwen3/build_mxfp4_lumen_image.sh`](https://github.com/ROCm/ATOM/blob/main/atomrl/lumen/examples/qwen3/build_mxfp4_lumen_image.sh) | Qwen3 MXFP4 training: `lumen/tests:latest` plus baked Lumen source and Qwen3 dependencies |
| lumen/dsv4-lumen:mi308x | [`examples/dsv4/build_dsv4_lumen_image.sh`](https://github.com/ROCm/ATOM/blob/main/atomrl/lumen/examples/dsv4/build_dsv4_lumen_image.sh) | `lumen/tests:latest` plus TileKernels and the DeepSeek-V4 dependencies |
| `lumen/llama2:latest` and the Llama images | [`examples/llama2/`](https://github.com/ROCm/ATOM/tree/main/atomrl/lumen/examples/llama2) (`Dockerfile.full`, `Dockerfile.llama2`, `build_lumen_image.sh`), [`examples/llama31/Dockerfile`](https://github.com/ROCm/ATOM/blob/main/atomrl/lumen/examples/llama31/Dockerfile) | Llama 2 / Llama 3.1 recipes, with a pinned AITER revision; also the base of the Qwen3-30B-A3B launcher |

Both `Dockerfile.lumen` and `Dockerfile.lumenrelease` install the current `atom` and `atomrl` checkouts plus the `peft` and `accelerate` versions the examples need, and build MORI.

## Build

```bash
docker build --pull --no-cache --build-arg AITER_REF=main \
  -f atomrl/docker/Dockerfile.lumen -t atomrl:lumen-latest .

docker build --pull --no-cache \
  -f atomrl/docker/Dockerfile.lumenrelease -t atomrl:lumen-release .
```

From `atomrl/lumen/`, the per-example images build on `lumen/tests:latest`:

```bash
bash build.sh                                     # lumen/tests:latest, then the ops tests
bash examples/qwen3/build_mxfp4_lumen_image.sh    # lumen/mxfp4-lumen:gfx950
bash examples/dsv4/build_dsv4_lumen_image.sh      # lumen/dsv4-lumen:mi308x
```

AtomRL's images (release, development and plugin images) are listed on the [AtomRL containers page](https://rocm.github.io/ATOM/atomrl/containers/docker.html); they include Lumen.
