#!/bin/bash
# 2026-12-19 night: is the Qwen3.6 startup deadlock of the 20261219 image the machine's or the image's? Run on e15-06
# and e15-07 at the same time: 4 starts each of the 20261219 image with the same server command and conditions as
# ttft_ab3_1219.sh (s19-qwen3.6-35b-a3b.sh, client image 20261121, the 1-element holder on GPU 3), each running
# c4s0 and c1s1000 (bench_8k1k_seeded.sh) once ready. A guard dumps the ranks' stacks with py-spy and kills a server
# not ready 16 min after its start. usage: hang_ab4_1219.sh <starts>
B=/mnt/data/qichu/ci455; S=$B/scripts; R=$B/runs/20261219; H=$(hostname -s | sed 's/.*-//')
N=${1:-4}
log() { echo "$(TZ=Asia/Shanghai date '+%F %T') [hang-ab4 $H] $*" | tee -a $R/hang_ab4_$H.log; }
guard() {  # $1 config/slug, $2 start number
  local t0=$(date +%s)
  until grep -qE "server ready|SERVER_FAIL|ABORT" $R/$1/driver.log 2>/dev/null; do
    sleep 20
    if [ $(( $(date +%s) - t0 )) -gt 960 ]; then
      docker exec ci455-$1 bash -c 'export PATH=/root/venv/atom-venv-gfx1250/bin:$PATH; pip install -q py-spy >/dev/null 2>&1; for p in $(pgrep -f "ATOM::DP[0-9]TP0"); do echo "=== $(cat /proc/$p/comm) pid $p"; py-spy dump --pid $p 2>&1 | head -40; done' > $R/hang_ab4_${H}_s$2_pyspy.txt 2>&1
      log "start $2 not ready 16 min after its start: stacks in hang_ab4_${H}_s$2_pyspy.txt; killing it"
      docker exec ci455-$1 bash -c 'kill -9 $(pgrep -f "[o]penai_server") 2>/dev/null; sleep 2; pkill -9 -f "ATOM[:][:]"'
      return
    fi
  done
}
cfg=hang19-qwen3.6-img1219
cd $S/models
sed -e "s#^SCENARIO=endpoint; SLUG=qwen3.6-35b-a3b;#SCENARIO=8k1k; SLUG=$cfg; SKIP_GSM8K=1;#" \
    -e "1s#^.*#\# 2026-12-19 startup-deadlock check: server image 20261219, 8K/1K c4s0 + c1s1000, no GSM8K. From s19-qwen3.6-35b-a3b.sh.#" \
    s19-qwen3.6-35b-a3b.sh > $cfg.sh
grep -q "^SCENARIO=8k1k; SLUG=$cfg; SKIP_GSM8K=1; MOUNTS=" $cfg.sh || { log "ABORT: config edit failed"; exit 2; }
docker rm -f ci455-hold ci455-abhold >/dev/null 2>&1
sleep 10
docker run -d --name ci455-abhold --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  -e HIP_VISIBLE_DEVICES=3 rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261219 \
  bash -c "python3 -u -c \"import torch, time; x = torch.zeros(1, device='cuda'); print('held', flush=True); time.sleep(86400)  # ab_hold\"" >/dev/null
sleep 30; log "holder: $(docker ps --filter name=ci455-abhold --format '{{.Status}}')"
export DATE=20261219 CLIENT_IMG=rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261121 VENV=/root/venv/atom-venv-gfx1250 KFD_IGNORE_RE=ab_hold BENCH_SRC=bench_8k1k_seeded.sh
for n in $(seq $N); do
  log "start $n img1219"
  guard $cfg $n &
  IMG=rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261219 bash $S/run_model_v9d.sh $cfg "4s0 1s1000" >> $R/hang_ab4_$H.log 2>&1
  rc=$?; wait; mv $R/$cfg $R/${cfg}_${H}_s$n
  log "start $n rc=$rc ready=$(grep -c 'server ready' $R/${cfg}_${H}_s$n/driver.log) -> ${cfg}_${H}_s$n"
done
docker rm -f ci455-abhold >/dev/null 2>&1
docker run -d --name ci455-hold --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  -e HIP_VISIBLE_DEVICES=0,1,2,3 -v $S:/ci455:ro rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261219 \
  bash -c 'python3 -u /ci455/gpu_hold.py' >/dev/null && log "gpu_hold back on"
log "HANGDONE"
