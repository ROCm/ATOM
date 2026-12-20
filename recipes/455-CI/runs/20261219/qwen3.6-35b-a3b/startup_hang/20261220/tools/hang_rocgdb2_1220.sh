#!/bin/bash
# 2026-12-20, v2 of hang_rocgdb_1220.sh (same cold starts of the 20261219 Qwen3.6 server, no GPU 3 holder).
# Start 3 showed one XCC of the stuck rank's main queue 2 packets behind the other seven. On a hang this capture
# adds: the KFD MQD dump, per-XCC queue state (hqds_sig_1220.py), the AQL slots around each XCC disagreement read
# from the owning process (lag_slots_1220.py + lag_read_1220.sh, rocgdb, detached), a second KFD dump 60 s later.
# The first hung server is then KEPT (its driver is killed before its 60-min timeout tears it down) and no more
# starts run. usage: hang_rocgdb2_1220.sh <first start no> <last start no>
B=/mnt/data/qichu/ci455; S=$B/scripts; R=$B/runs/20261220; H=$(hostname -s | sed 's/.*-//'); A=${1:-4}; Z=${2:-8}
log() { echo "$(TZ=Asia/Shanghai date '+%F %T') [hang-gdb $H] $*" | tee -a $R/hang_rocgdb_$H.log; }
capture() {  # $1 container, $2 dir
  local C=$1 D=$2; mkdir -p $D
  sudo -n timeout 20 cat /sys/kernel/debug/kfd/hqds > $D/kfd_hqds.txt 2>&1
  sudo -n timeout 20 cat /sys/kernel/debug/kfd/mqds > $D/kfd_mqds.txt 2>&1
  python3 $S/hqds_sig_1220.py $D/kfd_hqds.txt > $D/hqds_sig.txt 2>&1
  python3 $S/lag_slots_1220.py $D/kfd_hqds.txt > $D/lag_slots_req.txt 2>&1
  docker cp $D/lag_slots_req.txt $C:/tmp/lag_slots_req.txt; docker cp $S/lag_read_1220.sh $C:/tmp/lag_read_1220.sh
  docker exec $C bash /tmp/lag_read_1220.sh > $D/lag_slots_raw.txt 2>&1
  python3 $S/aql_dump_1220.py < $D/lag_slots_raw.txt > $D/lag_slots_decoded.txt 2>&1
  docker exec $C bash -c 'export PATH=/root/venv/atom-venv-gfx1250/bin:$PATH; pip install -q py-spy >/dev/null 2>&1; for p in $(pgrep -f "ATOM::"); do echo "=== $(cat /proc/$p/comm) pid $p"; py-spy dump --pid $p 2>&1 | head -60; done' > $D/pyspy.txt 2>&1
  docker exec $C bash -c 'cat > /tmp/rocgdb_cmds.txt <<EOF
set pagination off
set confirm off
echo === info agents ===\n
info agents
echo \n=== info dispatches ===\n
info dispatches
echo \n=== info queues ===\n
info queues
echo \n=== main thread bt ===\n
bt 30
detach
quit
EOF
for p in $(pgrep -f "ATOM::DP[0-9]TP0"); do
  echo "########## $(cat /proc/$p/comm) pid $p"
  timeout 180 /opt/rocm/bin/rocgdb -p $p -x /tmp/rocgdb_cmds.txt -batch 2>&1 | grep -v "PySlice_Type\|has different size"
  echo "---------- waves (info threads)"
  timeout 180 /opt/rocm/bin/rocgdb -p $p -batch -ex "set pagination off" -ex "set confirm off" -ex "info threads" -ex "detach" 2>&1 | grep -iE "AMDGPU Wave" | head -60
done' > $D/rocgdb.txt 2>&1
  { date; rocm-smi --showpids --showuse --showmemuse 2>&1; } > $D/rocm_smi.txt
  tail -n 80 $R/$cfg/server.log > $D/server_tail.log 2>&1
  sudo -n dmesg -T 2>/dev/null | tail -n 60 > $D/dmesg_tail.txt
  sleep 60
  sudo -n timeout 20 cat /sys/kernel/debug/kfd/hqds > $D/kfd_hqds_2.txt 2>&1
  python3 $S/hqds_sig_1220.py $D/kfd_hqds_2.txt > $D/hqds_sig_2.txt 2>&1
}
guard() {  # $1 config/slug, $2 start number, $3 driver pid
  local t0=$(date +%s)
  until grep -qE "server ready|SERVER_FAIL|ABORT" $R/$1/driver.log 2>/dev/null; do
    sleep 20
    if [ $(( $(date +%s) - t0 )) -gt 960 ]; then
      log "start $2 not ready 16 min after its start: capturing into hang_s$2/"
      capture ci455-$1 $R/hang_s$2
      log "start $2 captured: $(grep -c 'AMDGPU Wave' $R/hang_s$2/rocgdb.txt) wave lines; XCC disagreement: $(grep -c 'fetch disagreement' $R/hang_s$2/hqds_sig.txt) queue(s), $(grep -c '^0x' $R/hang_s$2/lag_slots_decoded.txt) slot(s) decoded; holding the server"
      touch $R/HOLD_s$2; pkill -9 -P $3; kill -9 $3
      return
    fi
  done
}
cfg=hang20-qwen3.6-img1219
[ -f $S/models/$cfg.sh ] || { log "ABORT: $cfg.sh missing"; exit 2; }
log "v2 starts $A-$Z, no GPU 3 holder; kfd=$(ls /sys/class/kfd/kfd/proc | wc -l)"
export DATE=20261220 CLIENT_IMG=rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261121 VENV=/root/venv/atom-venv-gfx1250 BENCH_SRC=bench_8k1k_seeded.sh
cd $S/models
for n in $(seq $A $Z); do
  log "start $n img1219"
  IMG=rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261219 bash $S/run_model_v9d.sh $cfg "4s0 1s1000" >> $R/hang_rocgdb_$H.log 2>&1 &
  dpid=$!
  guard $cfg $n $dpid &
  gpid=$!
  wait $dpid; rc=$?; wait $gpid
  if [ -f $R/HOLD_s$n ]; then
    log "start $n HELD: hung server ci455-$cfg kept for inspection (driver killed, rc=$rc); no more starts"
    log "GDBDONE"; exit 0
  fi
  mv $R/$cfg $R/${cfg}_s$n
  log "start $n rc=$rc ready=$(grep -c 'server ready' $R/${cfg}_s$n/driver.log) -> ${cfg}_s$n"
done
docker run -d --name ci455-hold --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  -e HIP_VISIBLE_DEVICES=0,1,2,3 -v $S:/ci455:ro rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261219 \
  bash -c 'python3 -u /ci455/gpu_hold.py' >/dev/null && log "gpu_hold back on"
log "GDBDONE"
