# FSDP2 model initialization

AtomRL's distributed `full_shard` backend initializes Hugging Face models using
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

This initialization does not convert HF files to DCP checkpoints. Existing
`rank_*.pt` checkpoint recovery remains separate. A future direct DCP path must
select its checkpoint before construction so that it can skip HF weight loading.
