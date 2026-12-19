# DSV4-Flash pretraining: BF16 and FP8

This recipe starts from random weights on four ROCm nodes with eight GPUs each.
The DeepSeek-V4-Flash Hugging Face checkpoint supplies the tokenizer and the
`tid2eid` hash-routing table, not the initial trainable weights.

**Validation scope:** Only short functional runs have been completed. The latest
four-node checks ran 3 BF16 steps, 6 FP8 steps and 3 FP8 steps with weight caching.
Long-run stability and loss convergence have not been evaluated.

Run the commands below from this directory. On each node, export:

- `IMAGE`: a ROCm image with PyTorch, aiter, Megatron-LM's dependencies,
  `pyarrow`, `tokenizers`, `make`, a C++17 compiler, `pybind11` and the
  development headers and `python3-config` for the image's Python.
- Use the image's DSV4-patched Megatron-LM source tree (`MEGATRON_PATH` inside
  the container, default `/workspace/Megatron-LM`), or export `MEGATRON_DIR`
  to the absolute host path prepared by
  [`prepare_rocm_megatron.sh`](../prepare_rocm_megatron.sh). Both data preparation
  and training mount this external tree read-only. Before `torchrun`, each
  node copies the Megatron modules to its own container `/tmp` and builds
  `helpers_cpp` there for the image's Python ABI.
- `CKPT_DIR`: the Hugging Face checkpoint directory.
- `RUNS_DIR`: shared storage for logs, dataset indices and checkpoint metadata.
- `DATA_DIR` and `LOCAL_DIR`: node-local directories for installed data and for
  temporary files, JIT caches and checkpoint shards, respectively.
- `IFNAME`, `MASTER_ADDR` and `NODE_RANK`: the network interface, node 0's
  address on that network, and this node's rank (`0` through `3`).

## Prepare the data

Export `RAW_DAPO` as the path to the DAPO-Math-17k parquet file. Build the indexed datasets
once, then install and verify a local copy on each node:

```bash
bash prepare_data.sh build    # once
bash prepare_data.sh install  # on each node
```

The launcher verifies the local files and compares their checksum list with
`$RUNS_DIR/data/SHA256SUMS`. After rebuilding, reinstall on **every** node
before starting the next run. Do not replace the data during a run.

## Run BF16 and FP8

The FP8 recipe requires **OCP FP8** (`torch.float8_e4m3fn`, e.g. gfx950).
FNUZ GPUs (gfx94x) are not supported for this recipe; use BF16 there.
On gfx950, blockscale GEMMs try Gluon by default. A compilation failure
switches the affected input signature to Triton. An incompatible Gluon
`PaddedSharedLayout` API switches all blockscale GEMMs in that process to
Triton. To skip Gluon altogether, export `LUMEN_BLOCKSCALE_BACKEND=triton`
on each node.

Use a **fresh `RUN_ID` for every job**, including retries and continuation
stages. Use the same ID and training settings on all four nodes of that job.
The IDs below are examples; replace them when repeating the commands.
The launcher starts a container in the background. Wait for `status` to
show exit code `0` for **every node** before starting the next job:

```bash
PRECISION=bf16 bash run_pretrain.sh run bf16-main "$MASTER_ADDR" "$NODE_RANK"
bash run_pretrain.sh status bf16-main

PRECISION=fp8 SAVE=1 bash run_pretrain.sh run fp8-main "$MASTER_ADDR" "$NODE_RANK"
bash run_pretrain.sh status fp8-main
```

`PRECISION=fp8` enables FP8 linear layers and attention fake quantization
together; BF16 disables both. `SAVE=1` saves the final model for the optional
next stage. It does not change the training hyperparameters. Megatron prints
the losses on the last rank: `$RUNS_DIR/logs/RUN_ID/node3.log` for four nodes.
Check `nodeN.log` for setup, training or checkpoint publication errors.
The last node also checks that Megatron logged the requested final iteration
(`STEPS`, or `EXIT_STEP` if earlier). A missing exit file is not success:
for example, a forced kill can prevent the container from writing it.
`bash run_pretrain.sh down RUN_ID` removes the container on the current node;
it does not clear saved data or make the ID reusable.

The default C4 attention mode is `dense`. To train the indexer, start a
`CSA_MODE=warmup` run with `LOAD_RUN=fp8-main` and `SAVE=1`, then start a
`CSA_MODE=sparse` run from the warmup checkpoint. Use the **same nodes, rank
order and pipeline layout**: each node holds its own model shards. The
multi-node launcher sets `--dsv4-node-local-checkpoint` so the MTP stage saves
its own embedding copy. For checkpoints on shared storage, omit this flag to
keep Megatron's standard embedding key across pipeline layouts. `LOAD_RUN` must
name a completed save, not the new `RUN_ID`. The launcher rejects local
checkpoint metadata that conflicts with the published copy. `LOAD_RUN` restores
model weights only; the optimizer, learning-rate schedule and step count start
fresh. See [the launcher's run chain](run_pretrain.sh) for the stage-specific
loss coefficients and [pretrain_args.sh](pretrain_args.sh) for other overrides.
