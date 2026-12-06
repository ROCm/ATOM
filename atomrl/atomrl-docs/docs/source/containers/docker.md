# Build Docker Images

AtomRL runs in containers. Most users only need the published release image; the Dockerfiles below rebuild it or build images for specific examples. Build every image from the **ATOM repository root**.

## Images

| Image | Dockerfile | Use |
|---|---|---|
| `rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.3-261119` (published) | [`atomrl/docker/Dockerfile.release`](https://github.com/ROCm/ATOM/blob/main/atomrl/docker/Dockerfile.release) | The release image: the `Dockerfile.dev` stack with source revisions fixed for reproducibility. The {doc}`/examples/catalog` marks which examples have a recorded pass in it. |
| `atomrl:latest` / `atomrl:dev` | [`atomrl/docker/Dockerfile.dev`](https://github.com/ROCm/ATOM/blob/main/atomrl/docker/Dockerfile.dev) | Development: extends `rocm/atom-dev:vllm-latest` with AtomRL, Lumen, AITER and Megatron, plus pytest, Ruff and MyPy |
| `qwen3-30b-a3b:trainer` / `:rollout` | [`atomrl/examples/GRPO/docker/Dockerfile`](https://github.com/ROCm/ATOM/blob/main/atomrl/examples/GRPO/docker/Dockerfile) | Manual two-node GRPO deployment |
| `dsv4-flash:trainer` | [`atomrl/examples/GRPO/docker/Dockerfile.dsv4`](https://github.com/ROCm/ATOM/blob/main/atomrl/examples/GRPO/docker/Dockerfile.dsv4) | DeepSeek-V4-Flash GRPO |
| `atomrl-verl-plugin` | [`atomrl/examples/plugin/verl/Dockerfile`](https://github.com/ROCm/ATOM/blob/main/atomrl/examples/plugin/verl/Dockerfile) | verl with the AtomRL plugin |
| `atomrl-vime-plugin` | [`atomrl/examples/plugin/vime/Dockerfile`](https://github.com/ROCm/ATOM/blob/main/atomrl/examples/plugin/vime/Dockerfile) | vime with the AtomRL plugin |
| — | [`atomrl/examples/SDDD/Kimi_K25_SDDD_MI350_ATOM/docker`](https://github.com/ROCm/ATOM/tree/main/atomrl/examples/SDDD/Kimi_K25_SDDD_MI350_ATOM/docker) | Kimi K2.5 SDDD |

## Release image

```bash
docker pull rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.3-261119
```

It pins ROCm, PyTorch, AITER, ATOM, Megatron and vLLM, and ships precompiled kernels. The `run.sh` harness runs the catalog examples in it; a site file can swap in a local build under the `images` key. How it is built and validated: [`release/VALIDATION.md`](https://github.com/ROCm/ATOM/blob/main/atomrl/release/VALIDATION.md).

## Development image

```bash
bash atomrl/docker/build.sh               # atomrl:latest
bash atomrl/docker/build.sh --dev         # the same image, tagged atomrl:dev
bash atomrl/docker/build.sh --base IMG    # a validated base image instead of rocm/atom-dev:vllm-latest
```

`build.sh` runs `docker build --pull --no-cache` on `Dockerfile.dev`. Megatron is pinned to a fixed ROCm Megatron-LM revision; AITER and the Lumen HIP extensions are built from their latest source. Start it with:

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

## Example images

```bash
docker build -f atomrl/examples/GRPO/docker/Dockerfile --target trainer -t qwen3-30b-a3b:trainer .
docker build -f atomrl/examples/GRPO/docker/Dockerfile --target rollout -t qwen3-30b-a3b:rollout .
docker build -f atomrl/examples/GRPO/docker/Dockerfile.dsv4 --target trainer -t dsv4-flash:trainer .
docker build -f atomrl/examples/plugin/verl/Dockerfile -t atomrl-verl-plugin .
```

Multi-node runs also need `/dev/infiniband` in the container; see {doc}`/environment/clusters`.
