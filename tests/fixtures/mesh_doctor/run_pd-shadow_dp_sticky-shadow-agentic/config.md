A mocker P/D run of chats (8 prefill and 8 decode virtual workers of the vLLM kind) under
`dp_sticky` with `agentic` as the shadow prefill policy, with decision records, cut for a
test at the router's scrape 5: the 154 requests it had selected a prefill unit for by then,
and the scrapes of the router and the prefill workers up to it. The block hashes are
renumbered in the order of their first appearance, which keeps what equals what. The
router's commit in the `meta` row is a placeholder.

```run
scene: pd-shadow
policy: dp_sticky-shadow-agentic
backend: mocker
model: hf-internal-testing/llama-tokenizer
warmup_s: 0
units: http://127.0.0.1:23927 http://127.0.0.1:23928 http://127.0.0.1:23929 http://127.0.0.1:23930 http://127.0.0.1:23931 http://127.0.0.1:23932 http://127.0.0.1:23933 http://127.0.0.1:23934
kv_capacity_blocks: 8192
block_tokens: 16
speedup: 10
max_num_seqs: 8
bench_start_utc: 2026-12-11T10:31:24.298Z
bench_end_utc: 2026-12-11T10:31:32.305Z
```
