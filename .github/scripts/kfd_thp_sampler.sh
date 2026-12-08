#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# Read-only stall diagnostics for a benchmark job: whether a multi-second decode
# freeze is a KFD queue eviction, and what fired it.
#
#   kfd_thp_sampler.sh start <dir>   THP / compaction settings into
#                                    <dir>/settings.txt, then a 1 Hz sampler in
#                                    the background into <dir>/samples.txt; in
#                                    the benchmark container or on the host (KFD
#                                    sysfs and /proc/vmstat are the host's either way)
#   kfd_thp_sampler.sh stop <dir>    stop the sampler
#   kfd_thp_sampler.sh report <dir>  every second in which a GPU process's KFD
#                                    queues were evicted (evicted_ms grew), with
#                                    what khugepaged / compaction did in it
#   kfd_thp_sampler.sh smaps         in the server's container (root): each
#                                    ATOM process's mappings of >= 1 GiB, their
#                                    THP advice and how much is huge pages
#
# A sample is: epoch, khugepaged pages_collapsed and full_scans, a few
# /proc/vmstat counters, then pid:name=evicted_ms for every KFD process (the
# largest of its per-GPU stats_*/evicted_ms). KFD names host pids, so the name
# (from /proc/<pid>/cmdline) is read on the host only, "?" in a container.
# Nothing here writes outside <dir> or needs root on the host; every failure is
# ignored so the job never fails because of it.

set -u
cmd=${1:-}
dir=${2:-}
K=/sys/kernel/mm/transparent_hugepage

sample_loop() {
    local end=$((SECONDS + ${KFD_THP_SAMPLER_MAX_S:-14400}))
    local p pid ms s v name line incontainer=0
    [ -f /.dockerenv ] && incontainer=1
    while [ "$SECONDS" -lt "$end" ] && [ -f "$dir/sampler.pid" ]; do
        line="${EPOCHREALTIME:-$(date +%s.%N)}"
        for s in "$K/khugepaged/pages_collapsed" "$K/khugepaged/full_scans"; do
            v=-
            read -r v 2>/dev/null < "$s"
            line+=" $v"
        done
        line+=" $(awk '$1 ~ /^(thp_collapse_alloc|thp_collapse_alloc_failed|compact_stall|compact_isolated|compact_daemon_wake|pgmigrate_success)$/ { printf "%s=%s ", $1, $2 }' /proc/vmstat 2>/dev/null)|"
        for p in /sys/class/kfd/kfd/proc/[0-9]*; do
            [ -d "$p" ] || continue
            pid=${p##*/}
            ms=0
            for s in "$p"/stats_*/evicted_ms; do
                v=0
                read -r v 2>/dev/null < "$s"
                [[ "$v" =~ ^[0-9]+$ ]] && [ "$v" -gt "$ms" ] && ms=$v
            done
            name=
            [ "$incontainer" = 0 ] && name=$(tr '\0 ' '__' 2>/dev/null < "/proc/$pid/cmdline" | cut -c1-24)
            line+=" $pid:${name:-?}=$ms"
        done
        echo "$line" >> "$dir/samples.txt"
        sleep 1
    done
}

case "$cmd" in
start)
    mkdir -p "$dir" || exit 0
    {
        echo "# $(date -u +%FT%TZ) $(hostname) kernel $(uname -r)"
        for f in "$K/enabled" "$K/defrag" "$K/khugepaged/defrag" \
            "$K/khugepaged/pages_to_scan" "$K/khugepaged/scan_sleep_millisecs" \
            "$K/khugepaged/max_ptes_none" /proc/sys/vm/compact_unevictable_allowed \
            /proc/sys/vm/compaction_proactiveness /proc/sys/kernel/numa_balancing; do
            echo "# $f: $(cat "$f" 2>/dev/null)"
        done
        echo "# iommu groups: $(ls /sys/kernel/iommu_groups 2>/dev/null | wc -l)"
        echo "# MemFree/MemAvailable: $(awk '/^(MemFree|MemAvailable):/ { printf "%s %d GiB  ", $1, $2 / 1048576 }' /proc/meminfo)"
    } > "$dir/settings.txt" 2>/dev/null
    : > "$dir/sampler.pid"
    nohup bash "$0" loop "$dir" > /dev/null 2>&1 < /dev/null &
    echo $! > "$dir/sampler.pid"
    echo "kfd_thp_sampler: sampling into $dir/samples.txt (pid $!)"
    ;;
loop)
    sample_loop
    ;;
stop)
    pid=$(cat "$dir/sampler.pid" 2>/dev/null)
    rm -f "$dir/sampler.pid"
    [ -n "$pid" ] && kill "$pid" 2>/dev/null
    exit 0
    ;;
report)
    [ -f "$dir/samples.txt" ] || { echo "kfd_thp_sampler: no samples"; exit 0; }
    cat "$dir/settings.txt" 2>/dev/null
    awk -v min_ms="${KFD_THP_REPORT_MIN_MS:-50}" '
        function hms(t) { t = int(t) % 86400; return sprintf("%02d:%02d:%02d", t / 3600, t / 60 % 60, t % 60) }
        {
            split($0, half, "|"); n = split(half[1], a, " ")
            t = a[1]; pc = a[2]; delete vm
            for (i = 4; i <= n; i++) { split(a[i], kv, "="); vm[kv[1]] = kv[2] }
            m = split(half[2], b, " "); delete ev
            for (i = 1; i <= m; i++) { split(b[i], kv, "="); ev[kv[1]] = kv[2] }
            if (NR == 1) { t0 = t; pc0 = pc; for (k in vm) vm0[k] = vm[k] }
            if (NR > 1) {
                out = ""
                for (k in ev) if ((k in pev) && ev[k] - pev[k] >= min_ms) {
                    out = out sprintf(" %s +%d ms", k, ev[k] - pev[k]); tot[k] += ev[k] - pev[k]
                }
                if (out != "") {
                    events++
                    printf "%s UTC evicted:%s | khugepaged collapsed +%s, thp_collapse_alloc +%s, compact_stall +%s, compact_isolated +%s, pgmigrate_success +%s\n", \
                        hms(t), out, pc - ppc, vm["thp_collapse_alloc"] - pvm["thp_collapse_alloc"], \
                        vm["compact_stall"] - pvm["compact_stall"], vm["compact_isolated"] - pvm["compact_isolated"], \
                        vm["pgmigrate_success"] - pvm["pgmigrate_success"]
                }
            }
            for (k in pev) delete pev[k]; for (k in ev) pev[k] = ev[k]
            for (k in pvm) delete pvm[k]; for (k in vm) pvm[k] = vm[k]
            ppc = pc; t1 = t
        }
        END {
            printf "kfd_thp_sampler: %d samples, %s-%s UTC; %d second(s) with a KFD eviction of >= %d ms\n", NR, hms(t0), hms(t1), events, min_ms
            for (k in tot) printf "   %s evicted %d ms in all\n", k, tot[k]
            printf "   khugepaged pages_collapsed +%s; thp_collapse_alloc +%s; compact_stall +%s; pgmigrate_success +%s\n", \
                pc - pc0, vm["thp_collapse_alloc"] - vm0["thp_collapse_alloc"], vm["compact_stall"] - vm0["compact_stall"], \
                vm["pgmigrate_success"] - vm0["pgmigrate_success"]
        }' "$dir/samples.txt"
    ;;
smaps)
    for p in /proc/[0-9]*; do
        name=$(tr '\0' ' ' 2>/dev/null < "$p/cmdline" | cut -c1-24)
        case "$name" in ATOM::*) ;; *) continue ;; esac
        echo "== pid ${p##*/} $name"
        awk '
            /^[0-9a-f]+-[0-9a-f]+ / { range = $1; size = 0; rss = 0; ahp = 0; elig = "-"; next }
            /^Size:/ { size = $2 } /^Rss:/ { rss = $2 } /^AnonHugePages:/ { ahp = $2 } /^THPeligible:/ { elig = $2 }
            /^VmFlags:/ {
                if (size < 1048576) next
                adv = index($0, " hg") ? "hg" : (index($0, " nh") ? "nh" : "--")
                printf "  %s %.2f GiB rss %.2f GiB huge %.2f GiB THPeligible %s %s\n", range, size / 1048576, rss / 1048576, ahp / 1048576, elig, adv
            }' "$p/smaps" 2>/dev/null
    done
    ;;
*)
    echo "usage: $0 start|stop|report <dir> | smaps" >&2
    ;;
esac
exit 0
