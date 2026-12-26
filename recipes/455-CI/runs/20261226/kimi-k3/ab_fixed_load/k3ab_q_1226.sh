#!/bin/bash
# 2026-12-26 K3 fixed-load A/B queue: 20261219 image (old1219), then 20261226 image (new1226), one server each,
# each with the agentic c64 point (k3ab_1226.sh). Next item only if rc=0; holders back on both trays at the end.
S=/mnt/data/qichu/ci455/scripts; P=/mnt/data/qichu/ci455/runs/20261226/k3_progress.log
N1=ctheliosr-rck-g02-e15-07
for item in "old1219 rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261219" "new1226 rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261226"; do
  set -- $item
  AGENTIC=1 bash $S/k3ab_1226.sh $1 $2; rc=$?
  [ $rc = 0 ] || { echo "$(TZ=Asia/Shanghai date '+%F %T') [k3ab queue] stopped: $1 exited rc=$rc" >> $P; break; }
done
HOLD='docker rm -f ci455-hold >/dev/null 2>&1; docker run -d --name ci455-hold --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video -e HIP_VISIBLE_DEVICES=0,1,2,3 -v /mnt/data/qichu/ci455/scripts:/ci455:ro --entrypoint python3 rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261226 -u /ci455/gpu_hold.py >/dev/null && echo held'
bash -c "$HOLD" >> $P 2>&1; ssh -i /home/qichu/.ssh/id_k3_0607 -o BatchMode=yes -o ConnectTimeout=30 $N1 "$HOLD" >> $P 2>&1
echo "$(TZ=Asia/Shanghai date '+%F %T') [k3ab queue] ALLDONE (holders restarted)" >> $P
