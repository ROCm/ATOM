# Tools of the 2026-12-20 Qwen3.6 startup-hang work

Written for e15-06 (scripts in `/mnt/data/qichu/ci455/scripts`, runs in `/mnt/data/qichu/ci455/runs/20261220`); adjust the paths.

| File | What it does |
|---|---|
| `hang_rocgdb2_1220.sh` | Cold-starts the 455-CI Qwen3.6 server repeatedly; a start not ready in 16 min is captured (KFD hqds / mqds, per-XCC signature, the AQL slots around an XCC disagreement, py-spy, rocgdb on every DP worker, second hqds 60 s later) and kept alive. The later runs used the same script with `cfg=${CFG:-hang20-qwen3.6-img1219}`. |
| `hqds_sig_1220.py` | Per KFD hqds dump: every queue whose XCC instances disagree on packets fetched (CP_HQD_PQ_RPTR / 16), with IQ timer, EOP events, AQL control per XCC. |
| `lag_slots_1220.py`, `lag_read_1220.sh` | Ring address and slots around each disagreement; dumps them with rocgdb from the owning process. |
| `aql_dump_1220.py` | Decodes rocgdb `x/16xw` output into AQL packets (type, barrier, scopes, kernel object, signal). |
| `ring_dump_1220.sh`, `ring_hist_1220.py` | Dumps a stuck ring from slot 0 and names every kernel object (first launches marked). |
| `queues_dump_1220.sh` | Every HSA queue of every DP worker around its read index, kernels named. |
| `kfd_trace_1220.sh`, `trace_windows_1220.py` | amdkfd tracepoints (process evict / restore, memory map) with wall-clock markers; per-rank counts in each start's warmup window. |
| `scratch_trace_1220.sh`, `scratch_rates_1220.py` | Linux uprobes on ROCr's scratch handlers (static symbols of the image's `libhsa-runtime64.so.1`; file offset = vaddr − 0x1000); per-run event rates. |
| `patch_warmup_repeat_1220.py` | Debug patch (not for merge): `ATOM_DEBUG_WARMUP_REPEAT=N` runs the warmup prefill N times. |
| `ut_router_topk_1220.py`, `README_ut_router_topk.md` | UT on ATOM's own ops: norm → router GEMM → top-k → DP all_gatherv (4 ranks), with `--host-gap-us`, `--storm`; see its README. |
| `ut_run3_1220.sh`, `ut_lag_read_1220.sh` | Runner for that UT in the image (env as the server, `EXTRA_ENV`, `PROF=1` for a rocprofv3 kernel trace) with the same capture on a HANG. |
| `ut_map_storm_1220.py`, `ut_run2_1220.sh` | Plain torch-op UT with a `hipMalloc` storm on two GPUs and two controls. |
