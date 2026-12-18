# Kimi-K3 pipeline prefill token graphs

`ATOM_PP_CUDAGRAPH=1` opts Kimi-K3 TP1 pipeline stages into prefill token graphs. Remove `--enforce-eager` to activate them, and set the flag consistently on every stage. `--enforce-eager` still wins. The existing attention backend must support prefill token graphs; DP, unsupported sparse/PCP paths and Triton GEMM configurations remain outside that support. Decode and prefill request graphs stay eager under PP.

`ATOM_TOKEN_GRAPH_SIZES` controls the finite prefill buckets, bounded by `max_num_batched_tokens`. Each stage records each bucket once for every existing `forward_vars` ring slot. PP8 has eight metadata slots even if `ATOM_PP_MAX_INFLIGHT=16`. Each recording reads that slot's metadata; input buffers and graph allocation pools are shared because replays execute on the compute stream in order. Missing recordings fall back to eager execution. Dynamic prefix-attention work, PP receive/send and DSpark context KV writes remain outside the target token graphs.

Auxiliary capture hooks on non-last stages use resident buffers in graph mode. K3 uses the existing NCCL handoff, which owns copies of hidden states, the closed AttnRes bank prefix, and resident aux before an asynchronous send can wait for downstream credit. Downstream capture inputs use that same closed-bank shape; K3 reconstructs full bank capacity inside its forward. This also applies to a graph-enabled run's eager bucket fallback. The default eager-only path keeps its existing allocation and send behavior.

## Memory and validation

Startup logs report each stage's ring slots, captured prefill buckets, graph reserved/allocated deltas. The KV plan estimates graph memory from the local stage's layer count and largest prefill bucket; shared pools are not multiplied by the ring length. Runtime peak allocated/reserved memory and resulting KV token capacity must be measured with a representative pipeline workload.

Compare eager and graph mode on the same source, image, model, stage split, checkpoint slots, workload and memory-utilization setting. Include snapshot copy cost in performance measurements. For the PP8 prefill deployment, validation requires unchanged GSM8K results, P-only c1024 throughput and a matching trace window (host launch gaps, stage bubbles and latency), startup time and memory per stage, followed by c1024 1P1D correctness and performance. CPU regression tests exercise tensor ownership, slot selection and fallback with simulated graph/event execution; they do not establish HIP graph correctness or model throughput.
