# Run on Multiple Nodes

Lumen's multi-node recipes use `torchrun` rendezvous: the same launcher runs on every node with its own `NODE_RANK`, pointing at the master node's address. The model, data and checkout must be reachable at the configured paths on every node.

## Qwen3-30B-A3B, FSDP2 DP × EP (2× MI308X nodes)

[`examples/qwen3-30b-a3b/run_qwen3_30b_a3b_fsdp_mi308.sh`](https://github.com/ROCm/ATOM/blob/main/atomrl/lumen/examples/qwen3-30b-a3b/run_qwen3_30b_a3b_fsdp_mi308.sh) trains with FSDP2, DP=2 × EP=8 over 16 GPUs:

```bash
# master node
NODE_RANK=0 MASTER_ADDR=10.0.0.1 MASTER_PORT=29500 \
HOST_MODEL=/path/to/Qwen3-30B-A3B HOST_DATA=/path/to/alpaca \
TRAIN_FILE=train.jsonl VAL_FILE=test.jsonl \
  bash examples/qwen3-30b-a3b/run_qwen3_30b_a3b_fsdp_mi308.sh

# worker node: the same command with NODE_RANK=1
```

`NNODES=1 DP_SIZE=1 EP_SIZE=8` runs the same model on one node. For speed, when memory allows, add `MODE=fp8_blockwise2d SHARDING=shard_grad_op GRAD_CKPT=0 AITER_ATTN=1 LUMEN_NORM=1 FUSE_ROPE=1`.

## DeepSeek-V4-Flash, Megatron (2 nodes)

The full 43-layer model trains at TP4 / PP4 / EP4 on 16 GPUs. `launch_dsv4_2node.sh` starts both nodes from the head over SSH:

```bash
MASTER_ADDR=<head-ip> WORKER_SSH=${USER}@<worker-host> \
MODEL_DIR=/data1/${USER}/models WORKER_MODEL_DIR=/mnt/nvme0n1/${USER}/models \
SKIP_PREPARE=1 DSV4_HC_MULT=4 \
  bash examples/dsv4/launch_dsv4_2node.sh
```

See {doc}`/lumen/examples/dsv4` for the image and the settings.

## Network

Inter-node collectives go through RCCL. Set `NCCL_SOCKET_IFNAME`, `NCCL_IB_HCA` and `NCCL_IB_GID_INDEX` for your RDMA NIC, and confirm that the log reports `NET/IB` with `GDRDMA` rather than socket transport. AtomRL's [multi-node RDMA checklist](https://github.com/ROCm/ATOM/blob/main/atomrl/examples/docs/05-multinode-rdma.md) applies to Lumen as well.

Parallelism options and FP8 communication: {doc}`/lumen/advance/distributed`.
