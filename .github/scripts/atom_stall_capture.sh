#!/usr/bin/env bash
# Snapshot a stalled ATOM server before the client is killed, so a CI hang leaves
# evidence: which rank / kernel / host thread it sits in.
#   GPU utilisation (3 samples), every thread's kernel wait channel, py-spy
#   (Python + native) of the engine, API server and every TP worker, and rocgdb
#   per TP worker: agents, queues, active dispatches, all host threads' stacks.
# usage: atom_stall_capture.sh <out_dir>
set -u
dir=$1
mkdir -p "$dir"
unset LD_PRELOAD
date -u +%FT%TZ > "$dir/capture-start.txt"
rocm-smi --showuse --showmemuse --showpower > "$dir/rocm-smi-1.txt" 2>&1 || true
ps -ewwo pid,ppid,stat,wchan:32,pcpu,args > "$dir/processes.txt" 2>&1
ps -eLo pid,tid,stat,wchan:32,pcpu,comm > "$dir/threads.txt" 2>&1
# Roles go into file names: keep them free of ':' (upload-artifact rejects it).
mapfile -t workers < <(ps -eo pid=,comm= | awk '$2 ~ /^ATOM::TP[0-9]+$/ {sub(/^ATOM::/, "", $2); print $1, $2}')
printf '%s\n' "${workers[@]}" > "$dir/workers.txt"

pyspy=$(command -v py-spy || true)
if [[ -z "$pyspy" ]]; then
    timeout 90s python3 -m pip install --quiet --disable-pip-version-check --no-deps \
        --target=/tmp/atom-stall-tools py-spy==0.4.4 > "$dir/py-spy-install.log" 2>&1 || true
    [[ -x /tmp/atom-stall-tools/bin/py-spy ]] && pyspy=/tmp/atom-stall-tools/bin/py-spy
fi
if [[ -n "$pyspy" ]]; then
    mapfile -t procs < <(ps -eo pid=,ppid=,comm= | awk '$3 ~ /^ATOM::TP[0-9]+$/ {sub(/^ATOM::/, "", $3); print $1, $3} $3 ~ /^ATOM::EngineCor/ {print $1, "engine"; print $2, "api"}')
    for p in "${procs[@]}"; do
        read -r pid role <<< "$p"
        (timeout --kill-after=2s 25s "$pyspy" dump --native --pid "$pid") > "$dir/py-spy-$role-$pid.log" 2>&1 &
    done
    wait || true
fi
rocm-smi --showuse --showmemuse --showpower > "$dir/rocm-smi-2.txt" 2>&1 || true

gdb_py="$(cd "$(dirname "$0")" && pwd)/atom_stall_gdb.py"
if [[ -x /opt/rocm/bin/rocgdb ]]; then
    for w in "${workers[@]}"; do
        read -r pid rank <<< "$w"
        (timeout --kill-after=5s 180s /opt/rocm/bin/rocgdb -nx -q -batch -p "$pid" \
            -ex 'set pagination off' -ex 'set print frame-arguments none' \
            -ex 'info agents' -ex 'info queues' -ex 'info dispatches' -ex 'info threads' \
            -x "$gdb_py" \
            -ex 'thread 1' -ex 'thread apply all -s bt 12' -ex 'detach' -ex 'quit') > "$dir/rocgdb-$rank-$pid.log" 2>&1 &
    done
    wait || true
fi
rocm-smi --showuse --showmemuse --showpower > "$dir/rocm-smi-3.txt" 2>&1 || true
date -u +%FT%TZ > "$dir/capture-end.txt"

# Also print the gist to the job log, in case the artifact never makes it.
echo "===== atom_stall_capture summary ($(cat "$dir/capture-start.txt") .. $(cat "$dir/capture-end.txt"))"
for f in "$dir"/rocgdb-*.log; do
    [[ -e $f ]] || continue
    echo "--- $(basename "$f")"
    grep -E 'AMDGPU Dispatch|^\* 1 ' "$f" | cut -c1-300
    grep -E '^\[stall-gdb\] (waves|pc hist|active|kernarg|flags|through)|^  (self|peer) b=|^  \$[vs][0-9]+ ' "$f" | cut -c1-400
    grep -m3 -iE 'error|cannot|denied|not permitted' "$f" | cut -c1-200
done
for f in "$dir"/py-spy-*.log; do
    [[ -e $f ]] || continue
    echo "--- $(basename "$f")"
    head -25 "$f" | cut -c1-200
done
echo "--- GPU use%"
for s in 1 2 3; do grep -E 'GPU use' "$dir/rocm-smi-$s.txt" 2>/dev/null | awk '{print $NF}' | tr '\n' ' '; echo; done
echo "===== end atom_stall_capture summary"
