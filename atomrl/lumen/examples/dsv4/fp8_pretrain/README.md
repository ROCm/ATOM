# DSV4-Flash pretraining: BF16 and FP8

This recipe starts from random weights on four ROCm nodes with eight GPUs each.
The DeepSeek-V4-Flash Hugging Face checkpoint supplies the tokenizer and the
`tid2eid` hash-routing table, not the initial trainable weights.

Run the commands below from this directory. On each node, export:

- `IMAGE`: a ROCm image with PyTorch, aiter and a DSV4-patched Megatron-LM.
  Alternatively, set `MEGATRON_DIR` to the tree prepared by
  [`prepare_rocm_megatron.sh`](../prepare_rocm_megatron.sh) to use it with the image.
- `CKPT_DIR`: the Hugging Face checkpoint directory.
- `RUNS_DIR`: shared storage for logs, dataset indices and checkpoint metadata.
- `DATA_DIR` and `LOCAL_DIR`: node-local directories for installed data and for
  temporary files, JIT caches and checkpoint shards, respectively.
- `IFNAME`, `MASTER_ADDR` and `NODE_RANK`: the network interface, node 0's
  address on that network, and this node's rank (`0` through `3`).

## Prepare the data

Set `RAW_DAPO` to the DAPO-Math-17k parquet file. Build the indexed datasets
once, then install and verify a local copy on each node:

```bash
bash prepare_data.sh build    # once
bash prepare_data.sh install  # on each node
```

## Run the comparison

Launch each command on all four nodes with the same run ID and training
settings. The launcher starts a container in the background. Wait for all four
nodes to finish the BF16 run before starting the FP8 run:

```bash
PRECISION=bf16 bash run_pretrain.sh run bf16-main "$MASTER_ADDR" "$NODE_RANK"
bash run_pretrain.sh status bf16-main

PRECISION=fp8 SAVE=1 bash run_pretrain.sh run fp8-main "$MASTER_ADDR" "$NODE_RANK"
bash run_pretrain.sh status fp8-main
```

`PRECISION=fp8` enables FP8 linear layers and attention fake quantization
together; BF16 disables both. `SAVE=1` saves the final model for the optional
next stage. It does not change the training hyperparameters.

The default C4 attention mode is `dense`. To train the indexer, start a
`CSA_MODE=warmup` run with `LOAD_RUN=fp8-main` and `SAVE=1`, then start a
`CSA_MODE=sparse` run from the warmup checkpoint. Use the **same nodes in the
same rank order**: each node holds its own model shards. `LOAD_RUN` restores
model weights only; the optimizer, learning-rate schedule and step count start
fresh. See [the launcher's run chain](run_pretrain.sh) for the stage-specific
loss coefficients and [pretrain_args.sh](pretrain_args.sh) for other overrides.

## Compare losses

Megatron prints losses on the last rank (`node3.log` for four nodes). Once
both runs have finished, compare them from any node with access to `RUNS_DIR`:

```bash
python3 compare_loss.py "$RUNS_DIR/logs/bf16-main/node3.log" \
  "$RUNS_DIR/logs/fp8-main/node3.log" --out "$RUNS_DIR/compare/bf16-vs-fp8"
```

The output includes per-step `train.csv`, `valid.csv` and a `summary.json`
with mean absolute loss differences.
