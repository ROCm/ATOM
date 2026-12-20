#!/bin/bash
# 2026-12-20: run ut_router_topk_1220.py (torchrun, 4 ranks, one a GPU; ATOM's own ops for norm -> router GEMM ->
# top-k -> DP all_gatherv) in one container of the 20261219 image with the HIP / HSA settings of the 455-CI Qwen3.6
# server. Every 10 s look for a HANG line; on one, capture the KFD queue state (hqds + mqds, per-XCC signature, the
# slots around any XCC disagreement read from the hung processes with rocgdb, a second hqds 60 s later) and keep the
# processes. PROF=1: instead a short run (40 iterations) under rocprofv3 --kernel-trace, to check the kernels launched.
# usage: [PROF=1] [EXTRA_ENV="-e VAR=value ..."] ut_run3_1220.sh <minutes> <tag> [ut args ...]
B=/mnt/data/qichu/ci455; S=$B/scripts; R=$B/runs/20261220/ut; M=$1; TAG=$2; shift 2; ARGS="$*"
D=$R/$TAG; mkdir -p $D
log() { echo "$(TZ=Asia/Shanghai date '+%F %T') [ut $TAG] $*" | tee -a $R/ut_06.log; }
k=$(ls /sys/class/kfd/kfd/proc | wc -l)
[ "$k" = 0 ] || { log "ABORT: kfd=$k, GPUs in use"; exit 2; }
C=ci455-ut
docker rm -f $C >/dev/null 2>&1
docker run -d --name $C --network host --ipc host --shm-size 64g --device /dev/kfd --device /dev/dri --group-add video \
  --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
  -e HIP_VISIBLE_DEVICES=0,1,2,3 -e HIP_FORCE_DEV_KERNARG=1 -e HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0 -e HSA_ENABLE_SDMA=1 \
  -e HSA_USE_SVM=1 -e HSA_XNACK=1 -e AITER_LOG_LEVEL=WARNING -e AITER_CUSTOM_AR_MAX_SIZE=0 -e FLYDSL_GPU_ARCH=gfx1250 \
  $EXTRA_ENV -v $S:/ci455:ro -v $D:/out rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261219 sleep infinity >/dev/null \
  || { log "ABORT: container failed"; exit 2; }
RUN="export PATH=/root/venv/atom-venv-gfx1250/bin:\$PATH; cd /out"
if [ "$PROF" = 1 ]; then
  log "rocprofv3 kernel trace, 40 iterations, args: $ARGS"
  docker exec $C bash -c "$RUN; UT_NORMAL_EXIT=1 timeout 900 /opt/rocm/bin/rocprofv3 --kernel-trace --output-format csv -d /out/prof -- python -m torch.distributed.run --nproc-per-node 4 /ci455/ut_router_topk_1220.py --iters 40 --sync-every 10 $ARGS > /out/out.log 2>&1"
  log "rocprofv3 rc=$?: $(grep -c DONE $D/out.log) DONE lines; $(find $D/prof -name '*kernel_trace.csv' | wc -l) kernel-trace files"
  docker rm -f $C >/dev/null; log "UTDONE"; exit 0
fi
docker exec -d $C bash -c "$RUN; python -m torch.distributed.run --nproc-per-node 4 /ci455/ut_router_topk_1220.py --minutes $M $ARGS > /out/out.log 2>&1"
log "launched torchrun x4, $M min, args: $ARGS, extra env: ${EXTRA_ENV:-none}"
t_end=$(( $(date +%s) + M * 60 + 600 )); captured=0
while [ $(date +%s) -lt $t_end ]; do
  sleep 10
  if [ $captured = 0 ] && grep -q 'HANG rank=' $D/out.log 2>/dev/null; then
    captured=1; H=$D/hang; mkdir -p $H
    log "$(grep '^HANG' $D/out.log | head -1 | cut -c1-150)"
    sudo -n timeout 20 cat /sys/kernel/debug/kfd/hqds > $H/kfd_hqds.txt 2>&1
    sudo -n timeout 20 cat /sys/kernel/debug/kfd/mqds > $H/kfd_mqds.txt 2>&1
    python3 $S/hqds_sig_1220.py $H/kfd_hqds.txt > $H/hqds_sig.txt 2>&1
    python3 $S/lag_slots_1220.py $H/kfd_hqds.txt > $H/lag_slots_req.txt 2>&1
    docker cp $H/lag_slots_req.txt $C:/tmp/lag_slots_req.txt; docker cp $S/ut_lag_read_1220.sh $C:/tmp/ut_lag_read_1220.sh
    docker exec $C bash /tmp/ut_lag_read_1220.sh "[u]t_router_topk_1220" > $H/lag_slots_raw.txt 2>&1
    python3 $S/aql_dump_1220.py < $H/lag_slots_raw.txt > $H/lag_slots_decoded.txt 2>&1
    sleep 60
    sudo -n timeout 20 cat /sys/kernel/debug/kfd/hqds > $H/kfd_hqds_2.txt 2>&1
    python3 $S/hqds_sig_1220.py $H/kfd_hqds_2.txt > $H/hqds_sig_2.txt 2>&1
    log "captured: $(grep -c 'fetch disagreement' $H/hqds_sig.txt) queue(s) with XCC disagreement (60 s later: $(grep -c 'fetch disagreement' $H/hqds_sig_2.txt)), $(grep -c '^0x' $H/lag_slots_decoded.txt) slot(s) decoded; processes kept"
    break
  fi
  [ "$(grep -o 'DONE rank=' $D/out.log 2>/dev/null | wc -l)" = 4 ] && break  # DONE lines can share an output line
  grep -qE 'Traceback|Error' $D/out.log 2>/dev/null && [ "$(grep -c '^PROGRESS' $D/out.log)" = 0 ] && { log "error before any progress: $(grep -m1 -E 'Error' $D/out.log | cut -c1-150)"; break; }
done
log "$(grep -o 'DONE rank=' $D/out.log | wc -l) DONE, $(grep -o 'HANG rank=' $D/out.log | wc -l) HANG; last: $(grep '^PROGRESS' $D/out.log | tail -1 | cut -c1-140)"
[ $captured = 0 ] && { docker rm -f $C >/dev/null; log "container removed"; }
log "UTDONE"
