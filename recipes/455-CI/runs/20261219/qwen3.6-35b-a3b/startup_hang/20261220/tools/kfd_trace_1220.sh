#!/bin/bash
# 2026-12-20: passive record of KFD process evictions / restores and GPU memory maps while the hang starts run.
# Enables the amdkfd tracepoints kfd_{evict,restore}_process_worker_{start,end},
# kfd_kgd2kfd_schedule_evict_and_restore_process, kfd_map_memory_to_gpu_{start,end}; streams trace_pipe to
# runs/20261220/kfd_trace.txt; writes a "MARK <Beijing time> <epoch>" line through trace_marker every 30 s so the
# trace's uptime stamps convert to wall time. Stops (events off, buffer size back) when runs/20261220/TRACE_STOP exists.
R=/mnt/data/qichu/ci455/runs/20261220; T=/sys/kernel/debug/tracing; OUT=$R/kfd_trace.txt
EV="kfd_evict_process_worker_start kfd_evict_process_worker_end kfd_restore_process_worker_start kfd_restore_process_worker_end kfd_kgd2kfd_schedule_evict_and_restore_process kfd_map_memory_to_gpu_start kfd_map_memory_to_gpu_end"
old_kb=$(sudo -n cat $T/buffer_size_kb | grep -o '^[0-9]*')
rm -f $R/TRACE_STOP
sudo -n sh -c "echo 1024 > $T/buffer_size_kb; echo > $T/trace"
for e in $EV; do sudo -n sh -c "echo 1 > $T/events/amdkfd/$e/enable"; done
sudo -n sh -c "cat $T/trace_pipe >> $OUT" &
cpid=$!
mark() { sudo -n sh -c "echo 'MARK $(TZ=Asia/Shanghai date '+%F %T') $(date +%s.%N)' > $T/trace_marker"; }
until [ -f $R/TRACE_STOP ]; do mark; sleep 30; done
mark
for e in $EV; do sudo -n sh -c "echo 0 > $T/events/amdkfd/$e/enable"; done
sleep 2; sudo -n pkill -f "cat $T/trace_pipe"; kill $cpid 2>/dev/null
sudo -n sh -c "echo ${old_kb:-7} > $T/buffer_size_kb"
echo "$(TZ=Asia/Shanghai date '+%F %T') trace stopped, $(wc -l < $OUT) lines" >> $R/kfd_trace_ctl.log
