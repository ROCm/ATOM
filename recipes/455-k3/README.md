# Tools for `recipes/455-k3-recipe.md`

Stdlib-only Python scripts used with the Kimi-K3 1P1D recipe on MI455X. None of them touches a server's state: they send
requests through the router like any client, or read `/metrics`, `/health`, logs and the client's event log.

| script | when | what it does |
|---|---|---|
| `accept_probe.py` | before measuring, every deployment | DSpark acceptance by phase under 64-way concurrency. Phases: turn 1, turn 2 hitting turn 1's cached prefix on P, and the same turn 2 under a fresh salt. A cached-prefix acceptance well below the fresh one means a P prefill path is wrong on cached prefixes (LLM-Booster #273). Passing condition: cached ≥ 0.75 × fresh, plus a floor of 0.30 at k=4 or ~0.18 at k=6. |
| `multiturn_check.py` | before measuring | Greedy turn 2 with and without a cached prefix, compared for garbage. Single requests. |
| `warmup_synth.py` | once per deployment, before measuring | A synthetic warmup with random-text sessions: no performance-dataset samples (MLPerf Endpoints rules §6.3), multi-turn, so P's cached-prefix paths warm too. |
| `window_watch.py` | during a `stop_issuing_on_first_user_complete: false` run | Follows the client's live event log. Once every turn issued in the performance window has completed, it sends SIGINT to the client. The client then writes an `interrupted` report with the performance metrics of the full false run, without the accuracy tail of up to an hour. Set `settings.timeouts.interrupted_teardown_grace_s: 3600` in the YAML. |
| `pd_sampler.py` | during a run | A read-only time series of P and D: queues, P's requests awaiting the hand-off, D's KV use and preemptions, decode batch and step time, DSpark acceptance, `/health` latency, and GPU power per tray. |
| `pd_sampler_report.py` | after a run | Turns the samples into rates and a summary over a time range. |
| `p_log_report.py` | after a run | From P's stage-0 log: micro-batches, new tokens per micro-batch, cached prefix per request, the KDA state-slot occupancy (`[Pool Pressure]`) and the prefix hit, per minute. |
| `request_log_report.py` | after a run with `D_REQ_LOG` (`ATOM_REQUEST_LOG`) | DSpark acceptance and tokens per forward by context-length bin, from D's per-request log (LLM-Booster #878). |
| `pd_timeline_report.py` | after a run with `D_REQ_LOG` and `ATOM_MORIIO_TRANSFER_STATS=1` on P and D | Where a request's wait for its KV goes: P's per-stage push `queue_ms` / `wait_ms` / `write_ms`, D's per-receive `gate_ms` / `report_ms` / `pickup_ms`, and each request's `park_ms` / `kv_ms` / `ttft_ms` (LLM-Booster #883). |
| `gpu_sustain.py` | once per boot, before any server starts, on idle GPUs (inside the container: it needs torch) | Each GPU's sustained BF16 GEMM throughput at the power cap, all GPUs at once. Put D on the trays with the fastest GPUs: D's DP ranks meet at every MoE exchange, so a slow GPU paces every decode step (12-06, c192: +3.9%). |
| `replay_turns.py` | with `D_REQ_LOG`, on a quiet deployment | Tells length from content in DSpark's acceptance drop (LLM-Booster #878). `select` picks early turns, deep turns, and the same deep turns with the middle of their history dropped (short context, deep content) from a past run's `events.jsonl`. `run` replays them through the router. `report` joins D's request log by prompt and output tokens and prints the acceptance per category. |
| `pins.sh` | once per image or code change | The ATOM / aiter / mori commits a container or image imports (the checkout Python finds, not the labels), local changes, and whether ATOM and aiter are on `k3-455-dev` and mori on `main` (GitHub compare; a bundle commit or a PR head is not). Needs `gh` on the host. |
| `stream_order_check.py` | on a D trace already at hand, e.g. when D's decode slows down | Per MoE layer of D's decode steps: the router GEMM and the routed chain on the main stream, the shared experts on a side stream, and on eager steps the router launched first. Kernel names are regexes (`ROUTER_RX`, `TOPK_RX`, `SHARED_RX`, `ROUTED_RX`) for when an image renames one. `test_stream_order_check.py` is its test. |

```bash
# checks through the router (DATA = mlperf_agentic_inference_dataset.jsonl)
python3 multiturn_check.py http://<ROUTER>:8100 8 http://<D0>:8000 --data $DATA
python3 accept_probe.py http://<ROUTER>:8100 http://<D0>:8000 --data $DATA --n 64
python3 warmup_synth.py http://<ROUTER>:8100 --concurrency 384 --duration 300

# a false-mode iteration run: start the client, then the watcher (it finds the newest event log after <epoch>)
python3 window_watch.py $(date +%s) window_watch.log &

# observe and read back
python3 pd_sampler.py run.tsv --p-url http://<P0>:8000 --d-url http://<D0>:8000 \
  --exporter p0=<P0> --exporter p1=<P1> --exporter d0=<D0> --exporter d1=<D1> &
python3 pd_sampler_report.py run.tsv --from 10:16:00 --to 10:35:00 --every 6
python3 p_log_report.py P0.log --from 10:16:00 --to 10:35:00

# per image: the code it runs
./pins.sh <container>                                  # exit 1: a commit is off its branch, or files are modified
# on a D trace already at hand: D's stream order
python3 stream_order_check.py <D trace dir>/*-r0_*.pt.trace.json.gz
```

Do not poll D's `/debug/mtp_stats` during a measurement. It is a synchronous broadcast to every engine core, and it
blocks D's event loop. `pd_sampler.py` reads DSpark's counters from `/metrics` instead.
