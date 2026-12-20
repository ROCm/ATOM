#!/bin/bash
# 2026-12-19: two more 20261219 starts of the Qwen3.6 TTFT A/B (servers 5 and 6, after ttft_ab2_1219.sh), to see how often
# the image deadlocks in its startup warmup (servers 2 and 3 did; servers 1 and 4, 20261216, did not) and, if they
# start, to get its c4/c1 numbers. A guard dumps the ranks' stacks with py-spy and kills a server not ready 16 min after
# its start, so the driver moves on.
B=/mnt/data/qichu/ci455; S=$B/scripts; R=$B/runs/20261219
log() { echo "$(TZ=Asia/Shanghai date '+%F %T') [ttft-ab3] $*" | tee -a $R/ttft_ab3.log; }
guard() {  # $1 config/slug, $2 server number: py-spy stacks and a kill when not ready within 16 min
  local t0=$(date +%s)
  until grep -qE "server ready|SERVER_FAIL|ABORT" $R/$1/driver.log 2>/dev/null; do
    sleep 20
    if [ $(( $(date +%s) - t0 )) -gt 960 ]; then
      docker exec ci455-$1 bash -c 'export PATH=/root/venv/atom-venv-gfx1250/bin:$PATH; pip install -q py-spy >/dev/null 2>&1; for p in $(pgrep -f "ATOM::DP[0-9]TP0"); do echo "=== $(cat /proc/$p/comm) pid $p"; py-spy dump --pid $p 2>&1 | head -40; done' > $R/hang_s$2_pyspy.txt 2>&1
      log "server $2 not ready 16 min after its start: stacks in hang_s$2_pyspy.txt; killing it"
      docker exec ci455-$1 bash -c 'kill -9 $(pgrep -f "[o]penai_server") 2>/dev/null; sleep 2; pkill -9 -f "ATOM[:][:]"'
      return
    fi
  done
}
until grep -q TTFTDONE $R/ttft_ab2.log 2>/dev/null; do sleep 30; done
log "ttft_ab2 done; start"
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
n=4
for a in 1219 1219; do
  n=$((n + 1)); cfg=ttft19b-qwen3.6-img$a
  log "server $n img$a start"
  guard $cfg $n &
  IMG=rocm/fw-bringup-mlperf:gfx1250-atom-ci455-2026$a bash $S/run_model_v9d.sh $cfg "4s0 1s1000 4s1 4s2 1s1001" >> $R/ttft_ab3.log 2>&1
  rc=$?; mv $R/$cfg $R/${cfg}_s$n; log "server $n img$a rc=$rc -> ${cfg}_s$n"
done
docker rm -f ci455-abhold >/dev/null 2>&1
docker run -d --name ci455-hold --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  -e HIP_VISIBLE_DEVICES=0,1,2,3 -v $S:/ci455:ro rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261219 \
  bash -c 'python3 -u /ci455/gpu_hold.py' >/dev/null && log "gpu_hold back on"
log "TTFTDONE"
