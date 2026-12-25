# MiniMax-M3.1-Flash P/D with a UMBP pool: the scripts of our C200 runs

These are the scripts of our MiniMax-M3.1-Flash agentic P/D runs that use UMBP as the KV store. They are unchanged from the runs. The setup:
- prefill: PP2 x TP1 on GPUs 0 and 1 of one MI455X tray;
- decode: DEP4 on the four GPUs of a second tray;
- workload: a 900 s AgentX replay at concurrency 200.

The scripts drive the launch kit of the `rocm/fw-bringup:gfx1250-minimax-m3-20261215` image; the container mounts the kit as `/kit`. They expect to live in `/tmp/zejchen_c200/zj` on both trays, and they use the container name `zejchen_m31_c200`.

| File | Runs on | Does |
|---|---|---|
| `bg.sh` | both | starts a script detached; output in `work/logs/<TAG>/<name>.out` |
| `sampler.sh` | both | GPU busy and VRAM, host memory and NIC bytes, every 5 s |
| `hp.sh` | both | reserves and restores huge pages with `pages.py` |
| `pages.py` | both | the huge-page helper of the UMBP 1217l package, unchanged |
| `up_umbp.sh` | both | one tray's half of a run, through the kit's `fab_up.sh`: the UMBP service (and the master, on P) and the ATOM server |
| `launch_p.sh`, `launch_d.sh` | P, D | a run's knobs, then `up_umbp.sh` |
| `go_p2.sh` | P | router and AIPerf, through the kit's `fab_go.sh` |
| `stop_umbp.sh` | both | stops this container's processes, then gives the huge pages back |
| `ana_u.sh` | both | per-minute UMBP and ATOM time series |
| `window_metrics.py` | anywhere | the run's scores, from the AIPerf export |
| `cmake_opts.txt` | build host | the CMake options of our MORI builds in the image: the values of the image's own `/opt/mori-umbp/build` |

These runs used UMBP servers built from ROCm/mori `zejchen/m31-umbp-c200-1217l`:
- decode: commit `ea624ba4`;
- prefill and its Python binding: commit `b381b185`.

The procedure is in §7 of the requirements document we gave the UMBP team. It covers preparation, the two configurations, and what to read in the logs.
