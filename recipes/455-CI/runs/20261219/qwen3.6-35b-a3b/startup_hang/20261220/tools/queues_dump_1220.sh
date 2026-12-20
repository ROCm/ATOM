#!/bin/bash
# Host side, on a held hung server. For every DP worker and every HSA queue rocgdb lists (read / write index, ring
# address, size), dumps the slots from read - 24 to write + 1 (at most 400) and resolves their kernel objects, so the
# work pending or just finished on every queue at the stall is named. Output: <dir>/queues_<rank>.txt
# usage: queues_dump_1220.sh <container> <capture dir> [pgrep pattern]
C=$1; D=$2; PAT=${3:-ATOM::DP[0-9]TP0}; S=/mnt/data/qichu/ci455/scripts
for pid in $(docker exec -e PAT="$PAT" $C bash -c 'pgrep -f "$PAT"'); do
  comm=$(docker exec $C cat /proc/$pid/comm); out=$D/queues_${comm//:/_}.txt
  docker exec $C timeout 120 /opt/rocm/bin/rocgdb -p $pid -batch -ex "set pagination off" -ex "info queues" -ex detach 2>/dev/null \
    | grep -E 'AMDGPU Queue .* HSA ' > $D/.q_$pid.txt
  args=(); : > $D/.w_$pid.txt
  while read -r _ _ _ qn _ qid _ rd wr size addr; do
    pk=$(( size / 64 )); lo=$(( rd > 24 ? rd - 24 : 0 )); hi=$(( wr + 1 )); [ $(( hi - lo )) -gt 400 ] && hi=$(( lo + 400 ))
    echo "$qn $qid $rd $wr $pk $addr $lo $hi" >> $D/.w_$pid.txt
    args+=(-ex "echo QUEUE $qn $qid read $rd write $wr\\n" -ex "x/$(( (hi - lo + 1) * 16 ))xw $(( addr + (lo % pk) * 64 ))")
  done < $D/.q_$pid.txt
  docker exec $C timeout 300 /opt/rocm/bin/rocgdb -p $pid -batch -ex "set pagination off" "${args[@]}" -ex detach 2>&1 | grep -E '^0x[0-9a-f]+:|^QUEUE' > $D/.raw_$pid.txt
  python3 - $D/.raw_$pid.txt > $D/.k_$pid.txt <<'PY'
import re, sys
ks = set(); words = {}
for l in open(sys.argv[1]):
    m = re.match(r"^(0x[0-9a-f]+):\s+(.*)$", l.strip())
    if m:
        a = int(m.group(1), 16)
        for i, w in enumerate(m.group(2).split()): words[a + 4 * i] = int(w, 16)
for a in words:
    if a % 64 == 32:
        k = words[a] | (words.get(a + 4, 0) << 32)
        if k and (words.get(a - 32, 0) & 0xFF) != 3: ks.add(k)
for k in sorted(ks): print(hex(k))
PY
  sargs=(); while read k; do sargs+=(-ex "echo K $k\\n" -ex "info symbol $k"); done < $D/.k_$pid.txt
  docker exec $C timeout 300 /opt/rocm/bin/rocgdb -p $pid -batch -ex "set pagination off" "${sargs[@]}" -ex detach 2>&1 | grep -vE '^\[|^warning|PySlice|different size' > $D/.s_$pid.txt
  python3 - $D/.raw_$pid.txt $D/.s_$pid.txt $D/.w_$pid.txt > $out <<'PY'
import re, sys
words, syms, cur = {}, {}, None
for l in open(sys.argv[1]):
    m = re.match(r"^(0x[0-9a-f]+):\s+(.*)$", l.strip())
    if m:
        a = int(m.group(1), 16)
        for i, w in enumerate(m.group(2).split()): words[a + 4 * i] = int(w, 16)
for l in open(sys.argv[2]):
    m = re.match(r"^K (0x[0-9a-f]+)", l)
    if m: cur = int(m.group(1), 16); continue
    if cur is not None and l.strip():
        syms[cur] = re.sub(r"\s+in section.*$", "", l.strip())[:100]; cur = None
for l in open(sys.argv[3]):
    qn, qid, rd, wr, pk, addr, lo, hi = l.split()
    rd, wr, pk, addr, lo, hi = int(rd), int(wr), int(pk), int(addr, 16), int(lo), int(hi)
    print(f"=== queue {qn} {qid} read {rd} write {wr} ({wr - rd} pending), ring {addr:#x}, slots {lo}..{hi}")
    for s in range(lo, hi + 1):
        a = addr + (s % pk) * 64
        w = [words.get(a + 4 * i, 0) for i in range(16)]
        hdr = w[0] & 0xFFFF
        tag = "  <== read" if s == rd else ("  <== write" if s == wr else "")
        if (hdr & 0xFF) == 3:
            deps = [hex(w[2 + 2 * i] | (w[3 + 2 * i] << 32)) for i in range(5) if w[2 + 2 * i] | w[3 + 2 * i]]
            print(f"  {s:6d} {w[0]:#010x} BARRIER_AND deps {deps} compl {w[14] | (w[15] << 32):#x}{tag}")
            continue
        k = w[8] | (w[9] << 32)
        name = syms.get(k)
        if not name or name.startswith("No symbol"):
            print(f"  {s:6d} {w[0]:#010x} (no kernel at {k:#x}){tag}")
        else:
            print(f"  {s:6d} {w[0]:#010x} WGs {w[3]:<7d} {name}{tag}")
PY
  rm -f $D/.q_$pid.txt $D/.w_$pid.txt $D/.raw_$pid.txt $D/.k_$pid.txt $D/.s_$pid.txt
  echo "$comm: $(grep -c '^===' $out) queues -> $out"
done
