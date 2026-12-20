#!/bin/bash
# 2026-12-19: Qwen3.6-35B-A3B c4 TTFT, 20261216 vs 20261219 image, on e15-07 (second design; ttft_ab_1219.sh was stopped
# because its repeats reused the seed-0 prompts and hit the prefix cache). Four servers in ABBA order (1216, 1219,
# 1219, 1216); each runs the recipe 8K/1K bench with --save-detailed (bench_8k1k_seeded.sh) as c4s0 (seed 0, as
# in CI and the earlier A/B), c1s1000 (one 8K prefill alone, fresh prompts), c4s1, c4s2 (repeats on fresh prompts)
# and c1s1001. Same server command and conditions as the earlier A/B (s19-qwen3.6-35b-a3b.sh, client image
# 20261121, the 1-element holder on GPU 3). Driver run_model_v9d.sh (= v9 + BENCH_SRC + run labels).
B=/mnt/data/qichu/ci455; S=$B/scripts; R=$B/runs/20261219
log() { echo "$(TZ=Asia/Shanghai date '+%F %T') [ttft-ab2] $*" | tee -a $R/ttft_ab2.log; }
cd $S/models
for a in 1216 1219; do
  sed -e "s#^SCENARIO=endpoint; SLUG=qwen3.6-35b-a3b;#SCENARIO=8k1k; SLUG=ttft19b-qwen3.6-img$a; SKIP_GSM8K=1;#" \
      -e "1s#^.*#\# 2026-12-19 TTFT A/B arm: server image 2026$a, 8K/1K with --save-detailed, no GSM8K. From s19-qwen3.6-35b-a3b.sh.#" \
      s19-qwen3.6-35b-a3b.sh > ttft19b-qwen3.6-img$a.sh
  grep -q "^SCENARIO=8k1k; SLUG=ttft19b-qwen3.6-img$a; SKIP_GSM8K=1; MOUNTS=" ttft19b-qwen3.6-img$a.sh || { log "ABORT: config edit failed ($a)"; exit 2; }
done
docker rm -f ci455-hold ci455-abhold >/dev/null 2>&1   # our gpu_hold placeholder, then the A/B holder as before
sleep 10
docker run -d --name ci455-abhold --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  -e HIP_VISIBLE_DEVICES=3 rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261219 \
  bash -c "python3 -u -c \"import torch, time; x = torch.zeros(1, device='cuda'); print('held', flush=True); time.sleep(86400)  # ab_hold\"" >/dev/null
sleep 30; log "holder: $(docker ps --filter name=ci455-abhold --format '{{.Status}}')"
export DATE=20261219 CLIENT_IMG=rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261121 VENV=/root/venv/atom-venv-gfx1250 KFD_IGNORE_RE=ab_hold BENCH_SRC=bench_8k1k_seeded.sh
n=0
for a in 1216 1219 1219 1216; do
  n=$((n + 1)); cfg=ttft19b-qwen3.6-img$a
  log "server $n img$a start"
  IMG=rocm/fw-bringup-mlperf:gfx1250-atom-ci455-2026$a bash $S/run_model_v9d.sh $cfg "4s0 1s1000 4s1 4s2 1s1001" >> $R/ttft_ab2.log 2>&1
  rc=$?; mv $R/$cfg $R/${cfg}_s$n; log "server $n img$a rc=$rc -> ${cfg}_s$n"
done
docker rm -f ci455-abhold >/dev/null 2>&1
docker run -d --name ci455-hold --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  -e HIP_VISIBLE_DEVICES=0,1,2,3 -v $S:/ci455:ro rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261219 \
  bash -c 'python3 -u /ci455/gpu_hold.py' >/dev/null && log "gpu_hold back on"
log "TTFTDONE"
