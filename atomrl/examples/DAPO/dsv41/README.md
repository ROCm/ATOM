# DeepSeek-V4.1-Flash: the Megatron-Core patch

DeepSeek-V4.1-Flash trains on the native Megatron engine with the PyTorch model in
`atomrl.models.deepseek_v41` (attention, compressor, indexer, hyper-connections, Engram) and
Megatron-Core's expert-parallel MoE, which needs the DeepSeek-V4 patch to megatron-core
0.16.0rc0 kept here (the examples, how to run them and the measured results are in
`../../DSv41RL/`):

- `megatron/megatron_dsv4.patch`: the patch.
- `megatron/build_megatron_dsv4.sh <dir>`: builds the patched Megatron-Core into `<dir>` once and
  checks it against the tree the runs used. Put `<dir>` first on `PYTHONPATH`, ahead of the
  image's megatron-core.

`GPU_MAX_HW_QUEUES=4`: at 8, the ATOM workers and the training ranks open more hardware queues
per GPU than the scheduler maps at once, and its time slicing suspends the training kernels
about 30% of the time.
