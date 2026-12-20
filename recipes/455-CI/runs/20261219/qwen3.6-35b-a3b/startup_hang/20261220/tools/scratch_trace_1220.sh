#!/bin/bash
# 2026-12-20: passive record of ROCr scratch handling in every process that maps the image's libhsa-runtime64
# (one inode, hard-linked as _rocm_sdk_core and _rocm_sdk_devel). Linux uprobes on (static symbols, file offset =
# vaddr - 0x1000 in the R E segment, readelf -lW): AqlQueue::HandleInsufficientScratch (the queue reported too little
# scratch), CheckScratchLimits, GpuAgent::Acquire/ReleaseQueueMainScratch, Acquire/ReleaseQueueAltScratch,
# AsyncReclaimScratchQueues. The path is reached through a helper container's /proc/<pid>/root (uprobes bind to the
# inode). Streams trace_pipe to runs/20261220/scratch_trace.txt with "MARK <Beijing> <epoch>" lines every 30 s.
# Stops (events off, probes removed, helper container removed) when runs/20261220/SCRATCH_STOP exists.
R=/mnt/data/qichu/ci455/runs/20261220; T=/sys/kernel/debug/tracing; OUT=$R/scratch_trace.txt
L=/root/venv/rocm-venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/libhsa-runtime64.so.1
docker rm -f ci455-probe >/dev/null 2>&1
docker run -d --name ci455-probe --entrypoint sleep rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261219 infinity >/dev/null
F=/proc/$(docker inspect -f '{{.State.Pid}}' ci455-probe)/root$L
rm -f $R/SCRATCH_STOP
probes="handle_insufficient:0xdec50 check_limits:0xde450 acquire_main:0xd26a0 release_main:0xd2e10 acquire_alt:0xd2ef0 release_alt:0xd3250 async_reclaim:0xd33f0"
for p in $probes; do sudo -n sh -c "echo 'p:scratch/${p%%:*} $F:${p##*:}' >> $T/uprobe_events" || echo "probe $p failed" >> $R/scratch_trace_ctl.log; done
sudo -n sh -c "echo 1 > $T/events/scratch/enable"
sudo -n sh -c "cat $T/trace_pipe >> $OUT" &
mark() { sudo -n sh -c "echo 'MARK $(TZ=Asia/Shanghai date '+%F %T') $(date +%s.%N)' > $T/trace_marker"; }
echo "$(TZ=Asia/Shanghai date '+%F %T') trace started: $(sudo -n grep -c '^p:scratch' $T/uprobe_events) probes on $F" >> $R/scratch_trace_ctl.log
until [ -f $R/SCRATCH_STOP ]; do mark; sleep 30; done
mark
sudo -n sh -c "echo 0 > $T/events/scratch/enable"
sleep 2; sudo -n pkill -f "cat $T/trace_pipe"
for p in $probes; do sudo -n sh -c "echo '-:scratch/${p%%:*}' >> $T/uprobe_events"; done
docker rm -f ci455-probe >/dev/null 2>&1
echo "$(TZ=Asia/Shanghai date '+%F %T') trace stopped, $(grep -c 'scratch/\|: [a-z_]*: (' $OUT) probe hits" >> $R/scratch_trace_ctl.log
