# FSDP2 model initialization

AtomRL's distributed `full_shard` backend by default initializes Hugging Face models using
the CPU/meta and full-state broadcast approach used by verl and miles.

For models with `tie_word_embeddings=false`, rank zero loads the pretrained
model on CPU while the other ranks call the same HF constructor under
Accelerate's `init_empty_weights()`. Tied-embedding models use CPU construction
on every rank to preserve the reference implementation's compatibility behavior.
HF/Accelerate versions may still perform transient reads or allocations on
non-source ranks; meta construction is not a guarantee of zero disk I/O.

Model transformations run before FSDP2 wrapping. Decoder blocks and unshared
embeddings are sharded before the root module. PyTorch's `set_model_state_dict`
then broadcasts the source state into the distributed model. Non-persistent
buffers, such as rotary frequencies, are broadcast in sorted name order.
The optimizer is created after the final parameters are initialized.

This removes the explicit full-model GPU copy before sharding. GPU initialization
still needs temporary storage for wrapping groups and broadcast tensors; its
peak is not strictly the final parameter size divided by the rank count. Tied
models still incur full CPU parameter storage on every rank.

## Requirements and migration

- PyTorch 2.7 or newer is required for the native full-state broadcast loader.
- Use Accelerate 1.16 or newer. With Transformers 5.16.1, Accelerate 1.12
  passes `_is_hf_initialized` to the PyTorch Parameter constructor on meta
  ranks and fails during loading. No verl or miles installation is required.
- No loading flag is needed. Remove the former PR-only
  `policy.training.fsdp_cfg.load_hf_shards_from_cpu` setting from configurations.
- `param_offload` remains an independent runtime setting. CPUOffloadPolicy owns
  parameter and gradient movement, and optimizer state remains with the CPU
  parameters. The rollout export stages tensors for GPU communication as needed.
- Each model currently uses its role's default process group and a one-dimensional
  FSDP mesh. Arbitrary subgroups or multidimensional meshes are not introduced.

The shared engine covers actor, critic, SFT and the AtomRL verl training plugin.
The standalone async actor and OPD student also use the shared initialization
entry point. Independent reference, teacher and model-reward workers still load
full replicas. The speculative draft trainer currently selects `replicate`;
that strategy intentionally retains complete weights per rank.

## Optional distributed checkpoint initialization

Convert a local, unquantized Hugging Face safetensors model once. Use a new
directory on storage readable by every training rank.

```bash
python -m atomrl.dcp_weights /shared/model /shared/model-dcp --chunk-mib 16
```

For either Ray or non-Ray FSDP2 actors, keep the matching HF configuration
and tokenizer available and set the checkpoint path before trainer setup.

```yaml
policy:
  model_name: /shared/model
  training:
    fsdp_cfg:
      dcp_path: /shared/model-dcp
```

With distributed `full_shard`, each rank constructs the model from configuration
on meta, wraps it with FSDP2 and loads the chunks intersecting its local shards.
Rank zero synchronizes non-persistent buffers. Runtime parameter offload remains
optional. Omit `dcp_path` to use the default HF broadcast loader.

Use a trusted checkpoint with matching parameter names and shapes. Conversion
needs disk space for another copy of the weights. Chunks target 16 MiB by
default with at least one row per chunk. Smaller chunks can reduce redundant
reads but increase metadata overhead. This path does not support adapters,
quantized checkpoints or architecture-specific key remapping. Rollout model
loading and recovery from `rank_*.pt` training checkpoints remain separate.
