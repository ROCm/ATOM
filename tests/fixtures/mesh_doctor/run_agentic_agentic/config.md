The first 40 requests of a mocker run of the `agentic` scenario with decision records
(2 workers of 2 DP ranks, /generate requests of token ids), cut for a test.
The block hashes are renumbered in the order of their first appearance, which keeps what
equals what; the router's commit in the `meta` row is a placeholder.

```run
scene: agentic
policy: agentic
backend: mocker
model: hf-internal-testing/llama-tokenizer
warmup_s: 0
units: http://127.0.0.1:25710@0 http://127.0.0.1:25710@1 http://127.0.0.1:25711@0 http://127.0.0.1:25711@1
kv_capacity_blocks: 8192
block_tokens: 16
speedup: 10
max_num_seqs: 8
bench_start_utc: 2026-12-11T07:28:19.919Z
bench_end_utc: 2026-12-11T07:28:23.649Z
```
