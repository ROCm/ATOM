#!/bin/bash
# Host side. Dumps one AQL ring of a held hung process from slot 0 and resolves its kernel objects.
# usage: ring_dump_1220.sh <container> <capture dir with lag_slots_req.txt> [pgrep pattern]
# Ring = first line of lag_slots_req.txt (the queue whose XCCs disagree); slots 0 .. last requested slot.
C=$1; D=$2; PAT=${3:-ATOM::DP[0-9]TP0}; S=/mnt/data/qichu/ci455/scripts
read addr ring rest < $D/lag_slots_req.txt
last=$(echo $rest | awk '{print $NF}'); lagslot=$(echo $rest | awk '{print $1 + 2}')
hex=$(printf '0x%016x' $addr)
pid=$(docker exec -e PAT="$PAT" -e HEX=$hex $C bash -c 'for p in $(pgrep -f "$PAT"); do timeout 120 /opt/rocm/bin/rocgdb -p $p -batch -ex "info queues" -ex detach 2>/dev/null | grep -qi $HEX && { echo $p; break; }; done')
[ -n "$pid" ] || { echo "no process owns ring $hex"; exit 1; }
echo "ring $hex owner pid $pid (in container), slots 0..$last" > $D/ring_owner.txt
docker exec $C timeout 600 /opt/rocm/bin/rocgdb -p $pid -batch -ex "set pagination off" -ex "x/$(( (last + 1) * 16 ))xw $addr" -ex detach 2>&1 | grep -E '^0x[0-9a-f]+:' > $D/ring_raw.txt
python3 - $D/ring_raw.txt $addr > $D/ring_kobjs.txt <<'PY'
import re, sys
words = {}
for l in open(sys.argv[1]):
    m = re.match(r"^(0x[0-9a-f]+):\s+(.*)$", l.strip())
    if m:
        a = int(m.group(1), 16)
        for i, w in enumerate(m.group(2).split()): words[a + 4 * i] = int(w, 16)
base = int(sys.argv[2]); ks = set()
for s in range(max((a - base) // 64 for a in words) + 1):
    w0 = words.get(base + 64 * s, 0)
    if (w0 & 0xFF) == 3: continue
    k = words.get(base + 64 * s + 32, 0) | (words.get(base + 64 * s + 36, 0) << 32)
    if k: ks.add(k)
for k in sorted(ks): print(hex(k))
PY
args=(); while read k; do args+=(-ex "echo K $k\\n" -ex "info symbol $k"); done < $D/ring_kobjs.txt
docker exec $C timeout 600 /opt/rocm/bin/rocgdb -p $pid -batch -ex "set pagination off" "${args[@]}" -ex detach 2>&1 | grep -vE '^\[|^warning|PySlice|different size' > $D/ring_syms.txt
python3 $S/ring_hist_1220.py $D/ring_raw.txt $D/ring_syms.txt $addr $lagslot > $D/ring_hist.txt
echo "$(wc -l < $D/ring_raw.txt) raw lines, $(wc -l < $D/ring_kobjs.txt) kernel objects, lag slot $lagslot -> $D/ring_hist.txt"
