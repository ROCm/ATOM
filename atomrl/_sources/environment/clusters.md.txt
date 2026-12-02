# Set Up Clusters

Multi-node examples put the trainer and the rollout engine on different hosts and move weights over RCCL with RoCE GPU Direct RDMA. The `run.sh` harness drives every host from the first one; a **site file** tells it which hosts to use and how to reach them.

## Site file

Copy [`examples/site.example.yaml`](https://github.com/ROCm/ATOM/blob/main/atomrl/examples/site.example.yaml) and pass it with `--site`, save it as `examples/site.yaml`, or name it in `$ATOMRL_SITE`:

```yaml
data_root: /data/atomrl          # same path on every host
hosts:                           # the first host is the head
  - name: node0
    address: local
    ip: 10.0.0.1
  - name: node1
    address: node1
    ip: 10.0.0.2
exec: [ssh, -o, BatchMode=yes, "{host}", "bash -c {qcmd}"]
# exec: [srun, --jobid, "{host}", bash, -c, "{cmd}"]   # or through a scheduler
rdma:                            # NIC for NCCL and weight sync
  interface: ens3
  hca: mlx5_0
  gid_index: 3
images:
  release: rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.3-261119
```

The data root, the AtomRL checkout and every path under `mounts` must exist at the same path on every host, because they are bind-mounted into the containers.

## Launch

```bash
bash examples/run.sh prepare 8 --site site.yaml   # models and data
bash examples/run.sh 8 --site site.yaml           # two-node GRPO, judged
bash examples/run.sh show 8 --site site.yaml      # the commands, per host
bash examples/run.sh suite --tier t2 --site site.yaml   # all two-node smokes
```

The harness starts one Ray cluster through the example's own launcher (`RAY_ROLE=head` on the first host, `worker` on the others, one shared auth token), so every raylet inherits the launcher's environment. It then runs the trainer as the `driver` on the first host. The launchers set `NCCL_SOCKET_IFNAME`, `NCCL_IB_HCA` and `NCCL_IB_GID_INDEX` from the site file's `rdma` block.

## Check RDMA

RDMA is active only when the training log contains both lines:

```text
NCCL INFO Using network IB
NCCL INFO ... via NET/IB/0/GDRDMA ...
```

If only socket/TCP logs appear, check the HCA name, the GID index, and that the container has `/dev/infiniband` mounted. The full checklist (devices, NCCL variables, Ray, Megatron distributed checkpoints) is [`examples/docs/05-multinode-rdma.md`](https://github.com/ROCm/ATOM/blob/main/atomrl/examples/docs/05-multinode-rdma.md); [`07-disaggregated-rdma.md`](https://github.com/ROCm/ATOM/blob/main/atomrl/examples/docs/07-disaggregated-rdma.md) deploys the two-node GRPO example by hand.

## SLURM and your own Ray cluster

Outside the harness, `scripts/launch_slurm.sh` and `scripts/ray.sub` start Ray under `sbatch`, and `cluster.ray_address` points the driver at an existing Ray head. See {doc}`/advance/distributed`.

Multi-node examples: {doc}`/examples/grpo_training` (trainer and rollout on separate nodes) and {doc}`/examples/dapo_training` (fully async, two nodes).
