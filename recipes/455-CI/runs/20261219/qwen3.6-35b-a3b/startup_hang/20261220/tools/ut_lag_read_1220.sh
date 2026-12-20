#!/bin/bash
# Runs inside the UT container. Same as lag_read_1220.sh, but the processes to search are given as a pgrep
# pattern ($1). Reads /tmp/lag_slots_req.txt ("<ring address> <ring packets> <slot> ..."); for each matching
# process whose `info queues` lists that ring, dumps the slots with rocgdb (x/16xw) and detaches.
PAT=${1:?pgrep pattern}
while read addr ring rest; do
  hex=$(printf '0x%016x' $addr)
  for p in $(pgrep -f "$PAT"); do
    timeout 120 /opt/rocm/bin/rocgdb -p $p -batch -ex "set pagination off" -ex "info queues" -ex detach 2>/dev/null | grep -qi "$hex" || continue
    echo "##### $(cat /proc/$p/comm) pid $p ring $hex ($ring packets), slots $rest"
    args=()
    for i in $rest; do args+=(-ex "echo slot $i\\n" -ex "x/16xw $(( addr + (i % ring) * 64 ))"); done
    timeout 180 /opt/rocm/bin/rocgdb -p $p -batch -ex "set pagination off" "${args[@]}" -ex detach 2>&1 | grep -E "^0x|^slot"
  done
done < /tmp/lag_slots_req.txt
