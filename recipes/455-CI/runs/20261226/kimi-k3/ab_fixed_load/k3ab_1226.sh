#!/bin/bash
# 2026-12-26 Kimi-K3 fixed-load A/B (guide §3.7: c64 -9.0% with OSL per turn -12.4%), from k3ab_1213d.sh, on the same
# pair: node0 e15-06 (runs this driver, TP ranks 0-3, serves on :8000), node1 e15-07 (ranks 4-7) over ssh -i ~/.ssh/id_k3_0607.
# One server per call: the CI server command (k3_server_body_ab.sh, identical to runs/20261226/kimi-k3/server_cmd_node0.sh
# below its first two lines; no profiler flag); client = benchmark_serving from the 20261226 image for both servers, with
# the k3ab temperature patch in its throwaway container. Fixed load: random tokens, in 24576 / out 1024,
# --random-range-ratio 1.0, --ignore-eos. Per guide §3.7: a warm pass with its own seed first (not compared), and a new
# seed for every repeat (the same prompts again would hit the prefix cache). Then one c1 24K prefill probe and, with
# AGENTIC=1, one recipe agentic c64 point (runs/20261226/kimi-k3/bench_cmd.sh). Our gpu_hold.py holders and the
# ci455-hold container are not counted as busy and are stopped before launch.
# usage: [AGENTIC=1] k3ab_1226.sh <tag> <image>
set -u
TAG=$1; IMG=$2; XENV=""; TRACE=0
N1=ctheliosr-rck-g02-e15-07; NODE0_IP=<NODE0_IP>
B=/mnt/data/qichu/ci455; S=$B/scripts; RUNS=$B/runs/20261226/k3_decode_ab; OUT=$RUNS/$TAG; PROG=$B/runs/20261226/k3_progress.log
CLIENT_IMG=rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261226
V=/root/venv/atom-venv-gfx1250
CTR=k3ab-srv; XCTR=k3ab-cli
mkdir -p $OUT
log() { local m="$(TZ=Asia/Shanghai date '+%F %T') [k3ab $TAG] $*"; echo "$m" >> $OUT/driver.log; echo "$m" >> $PROG; }
early() { [ "$(TZ=Asia/Shanghai date +%H%M)" -lt ${1:-2130} ]; }
sshn() { ssh -i /home/qichu/.ssh/id_k3_0607 -o BatchMode=yes -o ConnectTimeout=30 $N1 "$1"; }
on() {
  if [ $1 = 0 ]; then bash -c "$2"; return; fi
  local t out
  for t in 1 2 3 4 5 6; do
    out=$(sshn "echo @@B; $2" 2>/dev/null) && { printf '%s\n' "$out" | sed -n '/^@@B$/,$p' | sed 1d; return 0; }
    sleep 10
  done
  return 1
}
# busy count: KFD processes other than mc_owner.py / our gpu_hold.py, plus running ci455-* containers other than ci455-hold
busy() { on $1 'n=0; for p in $(ls /sys/class/kfd/kfd/proc); do grep -qaE "mc_owner.py|gpu_hold.py" /proc/$p/cmdline 2>/dev/null || n=$((n+1)); done; c=$(docker ps --format "{{.Names}}" | grep "^ci455-" | grep -vc "^ci455-hold$"); echo $((n+c))' | tail -1; }
kfd() { on $1 'n=0; for p in $(ls /sys/class/kfd/kfd/proc); do grep -qaE "mc_owner.py|gpu_hold.py" /proc/$p/cmdline 2>/dev/null || n=$((n+1)); done; echo $n' | tail -1; }
alive() { on $1 "docker exec $CTR pgrep -fc '[o]penai_server' || true" | tail -1; }
stop_all() {
  docker rm -f $XCTR >/dev/null 2>&1
  for n in 0 1; do on $n "docker rm -f $CTR >/dev/null 2>&1; true"; done
  for i in $(seq 36); do [ "$(kfd 0)" = 0 ] && [ "$(kfd 1)" = 0 ] && break; sleep 5; done
  log "servers stopped (docker rm -f $CTR on both); kfd node0=$(kfd 0) node1=$(kfd 1)"
}
summ() {  # one line from a benchmark_serving result json
  python3 - "$1" <<'EOF' 2>&1 | tail -1
import json, sys
d = json.load(open(sys.argv[1]))
g = lambda k: d.get(k, float("nan"))
print("itl_p50=%.2f itl_mean=%.2f itl_p90=%.2f tpot_p50=%.2f tpot_mean=%.2f ttft_mean=%.0f ms; out_tok/s=%.1f dur=%.1fs in=%d out=%d" % (
    g("median_itl_ms"), g("mean_itl_ms"), g("p90_itl_ms"), g("median_tpot_ms"), g("mean_tpot_ms"), g("mean_ttft_ms"),
    g("output_throughput"), g("duration"), g("total_input_tokens"), g("total_output_tokens")))
EOF
}
bench() {  # bench <name> <conc> <in> <out> <num prompts> <seed> <temperature>
  local name=$1 c=$2 i=$3 o=$4 n=$5 seed=$6 temp=$7 rc
  early 2140 || { log "past 21:40, not starting $name"; return 1; }
  timeout 1200 docker exec -e BENCH_TEMPERATURE=$temp $XCTR bash -c "cd /tmp && python3 -m atom.benchmarks.benchmark_serving --backend vllm \
    --base-url http://127.0.0.1:8000 --model moonshotai/Kimi-K3 --served-model-name moonshotai/Kimi-K3 \
    --tokenizer /models/Kimi-K3 --trust-remote-code --dataset-name random --random-input-len $i --random-output-len $o \
    --random-range-ratio 1.0 --seed $seed --max-concurrency $c --num-prompts $n --num-warmups 2 --request-rate inf \
    --ignore-eos --disable-tqdm --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 10,50,90,99 \
    --save-result --save-detailed --result-dir /results/$TAG --result-filename $name.json" > $OUT/$name.log 2>&1
  rc=$?
  log "$name (c$c in$i out$o n$n seed$seed T=$temp) rc=$rc $(summ $OUT/$name.json)"
  return $rc
}

ip -o -4 addr | grep -q " $NODE0_IP/" || { log "ABORT: $NODE0_IP is not on this host"; exit 6; }
on 1 "mkdir -p $OUT" || { log "ABORT: node1 unreachable"; exit 6; }
cat $S/k3_server_body_ab.sh | sshn "cat > $S/k3_server_body_ab.sh" 2>/dev/null
# client first, before any GPU launch: a client failure aborts here and never touches a server
CIP=$(docker image inspect $CLIENT_IMG --format '{{range .Config.Env}}{{println .}}{{end}}' | sed -n 's/^PATH=//p')
docker rm -f $XCTR >/dev/null 2>&1
docker run -d --name $XCTR --network host --ipc host -e PATH=$V/bin:$CIP -e VIRTUAL_ENV=$V -e HF_HUB_OFFLINE=1 \
  -v /mnt/data/k3:/models:ro -v $RUNS:/results --entrypoint sleep $CLIENT_IMG infinity >/dev/null || { log "ABORT (no server touched): client container"; exit 5; }
# client patch (this container only): the vllm completions payload takes its temperature from BENCH_TEMPERATURE
docker exec -i $XCTR bash -c 'cd /tmp && python3 -' < $S/k3ab_client_patch.py > $OUT/client_patch.txt 2>&1
grep -q "^PATCH_OK" $OUT/client_patch.txt || { log "ABORT (no server touched): client temperature patch failed: $(tail -2 $OUT/client_patch.txt | tr '\n' ' ')"; docker rm -f $XCTR >/dev/null 2>&1; exit 5; }
if [ "${ATTACH:-0}" = 1 ] && [ -n "$(docker ps -q -f name=^${CTR}\$)" ] && [ -n "$(on 1 "docker ps -q -f name=^${CTR}\$")" ]; then
  log "ATTACH: adopting the running $CTR on both trays (image $IMG); no new launch"
  T0=$(date -d "$(docker inspect -f '{{.State.StartedAt}}' $CTR)" +%s)
else
log "queued: image $IMG, extra env '${XENV:-none}', trace=$TRACE; waiting for both trays free"
w=0
until [ "$(busy 0)" = 0 ] && [ "$(busy 1)" = 0 ] && sleep 60 && [ "$(busy 0)" = 0 ] && [ "$(busy 1)" = 0 ]; do
  early || { log "ABORT: trays not free by 21:30 (node0=$(busy 0) node1=$(busy 1))"; exit 3; }
  w=$((w + 1)); [ $((w % 5)) = 0 ] && log "still waiting for free trays: busy node0=$(busy 0) node1=$(busy 1) (KFD procs + ci455-* containers)"
  sleep 60
done
for n in 0 1; do on $n "docker image inspect $IMG >/dev/null 2>&1 && echo OK" | grep -q OK || { log "ABORT: node$n has no $IMG"; exit 4; }; done
for n in 0 1; do on $n "docker rm -f ci455-hold >/dev/null 2>&1; sudo -n sysctl -q kernel.numa_balancing=0; true"; done
for i in $(seq 24); do [ "$(on 0 'ls /sys/class/kfd/kfd/proc | wc -l' | tail -1)" = 0 ] && [ "$(on 1 'ls /sys/class/kfd/kfd/proc | wc -l' | tail -1)" = 0 ] && break; sleep 5; done
log "holders stopped; kfd procs node0=$(on 0 'ls /sys/class/kfd/kfd/proc | wc -l' | tail -1) node1=$(on 1 'ls /sys/class/kfd/kfd/proc | wc -l' | tail -1)"

PF=$(cat $S/k3_server_body_ab.sh)
early || { log "ABORT: past 21:30 at launch"; exit 4; }
for n in 0 1; do
  RK=$(( n * 4 ))
  IP=$(on $n "docker image inspect $IMG --format '{{range .Config.Env}}{{println .}}{{end}}' | sed -n 's/^PATH=//p'" | tail -1)
  { echo '#!/bin/bash'; echo "RANK0=$RK MASTER=$NODE0_IP"; [ -n "$XENV" ] && echo "export $XENV"; printf '%s\n' "$PF"; } > $OUT/server_cmd_node$n.sh
  [ $n = 1 ] && { cat $OUT/server_cmd_node1.sh | sshn "cat > $OUT/server_cmd_node1.sh" 2>/dev/null || { log "ABORT: copy cmd to node1"; exit 5; }; }
  on $n "docker rm -f $CTR >/dev/null 2>&1
    docker run -d --name $CTR --network host --ipc host --shm-size 128g --device /dev/kfd --device /dev/dri --group-add video \
      --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
      -e PATH=$V/bin:$IP -e VIRTUAL_ENV=$V -e GPU_ARCHS=gfx1250 -e GPU_TARGETS=gfx1250 -e PYTORCH_ROCM_ARCH=gfx1250 \
      -v /mnt/data/k3:/models:ro -v $RUNS:/results -v $S:/ci455:ro $IMG >/dev/null && docker exec $CTR rm -rf /root/.cache/atom &&
    docker exec -d $CTR bash -c 'bash /results/$TAG/server_cmd_node$n.sh > /results/$TAG/server_node$n.log 2>&1' && echo LAUNCHED" \
    | grep -q LAUNCHED || { log "ABORT: launch on node$n failed"; stop_all; exit 5; }
done
T0=$(date +%s)
fi
SHAS=$(docker exec $CTR bash -c 'echo ATOM $(git -C /app/ATOM rev-parse --short=9 HEAD) $(git -C /app/ATOM status --porcelain --untracked-files=no | wc -l)dirty aiter $(git -C /app/aiter rev-parse --short=9 HEAD) $(git -C /app/aiter status --porcelain --untracked-files=no | wc -l)dirty')
log "servers up/starting on 06 (ranks 0-3) + 07 (ranks 4-7): $SHAS; client $CLIENT_IMG (temperature patch: $(cat $OUT/client_patch.txt))"

ready=0
for i in $(seq 180); do
  sleep 20
  curl -sf "http://127.0.0.1:8000/v1/models" >/dev/null && { ready=1; break; }
  early 2150 || { log "past 21:50 before ready; stopping"; break; }
  a0=$(alive 0); a1=$(alive 1)
  { [ "$a0" = 0 ] || [ "$a1" = 0 ]; } && { log "server process exited (node0=$a0 node1=$a1)"; break; }
  [ $((i % 14)) = 0 ] && log "server starting, $(( ($(date +%s) - T0) / 60 )) min; node0 last: $(grep -v '^\s*$' $OUT/server_node0.log | tail -1 | cut -c1-140)"
done
if [ $ready != 1 ]; then
  log "SERVER_FAIL after $(( $(date +%s) - T0 ))s"; on 1 "cat $OUT/server_node1.log" > $OUT/server_node1.from07.log; stop_all; exit 1
fi
log "server ready after $(( $(date +%s) - T0 ))s"

# fixed-load decode at temperature 1.0 (as the agentic bench): warm pass w64 (seed 100, not compared), c64 seeds 1 and 2; c1 24K prefill probe (seed 3) last
bench w64 64 24576 1024 64 100 1.0
bench d64s1 64 24576 1024 64 1 1.0
bench d64s2 64 24576 1024 64 2 1.0
bench pf1 1 24576 16 4 3 0.0

if [ "${AGENTIC:-0}" = 1 ]; then
  # one recipe agentic point, the 12-26 CI bench command verbatim (warmup + 10 min run), client on node0's host
  if early 2100; then
    RD=$OUT/agentic_c64; mkdir -p $RD; log "agentic c64 start (bench_cmd.sh of 12-26, warmup + 10 min)"
    PATH=$HOME/.local/bin:$PATH timeout $(( $(TZ=Asia/Shanghai date -d 21:50 +%s) - $(date +%s) )) \
      env CONC=64 RESULT_DIR=$RD bash $B/runs/20261226/kimi-k3/bench_cmd.sh
    rc=$?
    s=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print("n=%d dur=%.1fs" % (d["n_samples_completed"], d["duration_ns"]/1e9))' $RD/report/performance/result_summary.json 2>&1 | tail -1)
    log "agentic c64 rc=$rc $s; $(grep -h 'OSL per-turn mean' $RD/bench.log | sed 's/.*INFO - //' | cut -c1-120)"
  else
    log "past 21:00, agentic c64 skipped"
  fi
fi

if [ $TRACE = 1 ] && early 2140; then
  # profile window: a separate c32 run; start the profiler once a 10 s engine-stats line shows Running 32 and no prefill
  n0=$(grep -c "Engine 000: Avg prompt" $OUT/server_node0.log)
  ( bench tr32 32 24576 2048 32 1 1.0 ) &
  BP=$!; got=0
  for i in $(seq 120); do
    sleep 2
    l=$(grep "Engine 000: Avg prompt" $OUT/server_node0.log | tail -n +$((n0 + 1)) | grep "Avg prompt throughput: 0.0 tokens/s" | grep "Running: 32 reqs" | head -1)
    [ -n "$l" ] && { got=1; break; }
  done
  if [ $got = 1 ]; then
    r1=$(curl -s -m 120 -X POST http://127.0.0.1:8000/start_profile); sleep 3
    t1=$(date +%s); r2=$(curl -s -m 1800 -X POST http://127.0.0.1:8000/stop_profile)
    log "trace window 3 s after '$(echo $l | cut -c1-60)'; start_profile -> ${r1:0:80}; stop_profile took $(( $(date +%s) - t1 ))s -> ${r2:0:120}"
  else
    log "trace: never saw Running 32 with no prefill within 240 s; no trace"
  fi
  wait $BP
  sleep 10
  log "trace files node0: $(find $OUT/trace -name '*.pt.trace.json.gz' -printf '%P %s\n' 2>/dev/null | tr '\n' ';' | cut -c1-400)"
  log "trace files node1: $(on 1 "find $OUT/trace -name '*.pt.trace.json.gz' -printf '%P %s\n' 2>/dev/null | tr '\n' ';' | cut -c1-400")"
fi
on 1 "cat $OUT/server_node1.log" > $OUT/server_node1.from07.log
stop_all; log DONE
