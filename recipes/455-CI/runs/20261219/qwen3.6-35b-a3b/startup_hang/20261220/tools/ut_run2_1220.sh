#!/bin/bash
# 2026-12-20: run ut_map_storm_1220.py on the 4 GPUs of this tray (GPU 1, 2 with the hipMalloc storm; 0, 3 control) for M minutes
# in one container of the 20261219 image, with the HSA settings of the 455-CI Qwen3.6 server. Every 10 s look for a
# HANG line; on one, capture the KFD queue state (hqds + mqds, per-XCC signature, the slots around any XCC
# disagreement read from the hung process with rocgdb, a second hqds 60 s later) and keep the process alive.
# usage: ut_run_1220.sh <minutes> <seed> <tag>
B=/mnt/data/qichu/ci455; S=$B/scripts; R=$B/runs/20261220/ut; M=${1:-30}; SEED=${2:-0}; TAG=${3:-ut1}
D=$R/$TAG; mkdir -p $D
log() { echo "$(TZ=Asia/Shanghai date '+%F %T') [ut $TAG] $*" | tee -a $R/ut_06.log; }
k=$(ls /sys/class/kfd/kfd/proc | wc -l)
[ "$k" = 0 ] || { log "ABORT: kfd=$k, GPUs in use"; exit 2; }
C=ci455-ut
docker rm -f $C >/dev/null 2>&1
docker run -d --name $C --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
  -e HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0 -e HSA_ENABLE_SDMA=1 -e HSA_USE_SVM=1 -e HSA_XNACK=1 \
  -v $S:/ci455:ro -v $D:/out rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261219 sleep infinity >/dev/null \
  || { log "ABORT: container failed"; exit 2; }
for g in 0 1 2 3; do
  flag=""; { [ $g = 1 ] || [ $g = 2 ]; } && flag=--storm
  docker exec -d $C bash -c "export PATH=/root/venv/atom-venv-gfx1250/bin:\$PATH; python -u /ci455/ut_map_storm_1220.py --gpu $g $flag --minutes $M > /out/gpu$g.log 2>&1"
done
log "launched 4 processes (GPU 1,2 storm; 0,3 control), $M min"
t_end=$(( $(date +%s) + M * 60 + 300 )); captured=""
while [ $(date +%s) -lt $t_end ]; do
  sleep 10
  for g in 0 1 2 3; do
    grep -q HANG $D/gpu$g.log 2>/dev/null || continue
    case " $captured " in *" g$g "*) continue;; esac
    captured="$captured g$g"; H=$D/hang_gpu$g; mkdir -p $H
    log "gpu$g: $(grep HANG $D/gpu$g.log | head -1)"
    sudo -n timeout 20 cat /sys/kernel/debug/kfd/hqds > $H/kfd_hqds.txt 2>&1
    sudo -n timeout 20 cat /sys/kernel/debug/kfd/mqds > $H/kfd_mqds.txt 2>&1
    python3 $S/hqds_sig_1220.py $H/kfd_hqds.txt > $H/hqds_sig.txt 2>&1
    python3 $S/lag_slots_1220.py $H/kfd_hqds.txt > $H/lag_slots_req.txt 2>&1
    docker cp $H/lag_slots_req.txt $C:/tmp/lag_slots_req.txt; docker cp $S/ut_lag_read_1220.sh $C:/tmp/ut_lag_read_1220.sh
    docker exec $C bash /tmp/ut_lag_read_1220.sh "[u]t_map_storm_1220" > $H/lag_slots_raw.txt 2>&1
    python3 $S/aql_dump_1220.py < $H/lag_slots_raw.txt > $H/lag_slots_decoded.txt 2>&1
    sleep 60
    sudo -n timeout 20 cat /sys/kernel/debug/kfd/hqds > $H/kfd_hqds_2.txt 2>&1
    python3 $S/hqds_sig_1220.py $H/kfd_hqds_2.txt > $H/hqds_sig_2.txt 2>&1
    log "gpu$g captured: $(grep -c 'fetch disagreement' $H/hqds_sig.txt) queue(s) with XCC disagreement (60 s later: $(grep -c 'fetch disagreement' $H/hqds_sig_2.txt)), $(grep -c '^0x' $H/lag_slots_decoded.txt) slot(s) decoded"
  done
  n=$(grep -lE "DONE|HANG|Error|Traceback" $D/gpu*.log 2>/dev/null | wc -l)
  [ "$n" = 4 ] && break
done
for g in 0 1 2 3; do log "gpu$g: $(grep -E 'DONE|HANG|Error' $D/gpu$g.log | tail -1 | cut -c1-150)"; done
if [ -z "$captured" ]; then docker rm -f $C >/dev/null; log "no hang; container removed"; else log "hung process(es) kept in $C:$captured"; fi
log "UTDONE"
