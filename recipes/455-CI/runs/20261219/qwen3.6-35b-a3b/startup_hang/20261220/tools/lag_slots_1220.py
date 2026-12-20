# From a KFD debugfs hqds dump: for every compute queue whose XCC instances disagree on packets fetched
# (CP_HQD_PQ_RPTR / 16 dwords), print "<ring address> <ring packets> <slot> ..." for the slots around the
# disagreement (lowest - 2 .. highest + 1). Ring address = (PQ_BASE_HI << 32 | PQ_BASE) << 8; ring size =
# 2^(PQ_CONTROL.QUEUE_SIZE + 1) dwords. Register addresses: (reg + 0x1260) * 4, gc 12.1 offsets.
import re, sys
from collections import defaultdict
R = lambda r: ((r + 0x1260) * 4) & 0xffff
PQ_BASE, PQ_BASE_HI, RPTR, PQ_CONTROL = map(R, (0x1fb1, 0x1fb2, 0x1fb3, 0x1fba))
insts, cur, node = [], None, '?'
for l in open(sys.argv[1]).read().splitlines():
    m = re.match(r'\s*Node (\d+), gpu_id', l)
    if m: node = m.group(1); continue
    m = re.match(r'\s*Inst (\d+),\s+CP Pipe (\d+), Queue (\d+)', l)
    if m:
        cur = {'node': node, 'pq': (m.group(2), m.group(3)), 'w': {}}; insts.append(cur); continue
    if re.match(r'\s*(Inst|SDMA)', l): cur = None; continue
    m = re.match(r'\s*([0-9a-f]{8}):\s+(.*)$', l)
    if m and cur is not None:
        a = int(m.group(1), 16)
        for i, v in enumerate(m.group(2).split()):
            cur['w'][(a + 4 * i) & 0xffff] = int(v, 16)
qs = defaultdict(list)
for b in insts: qs[(b['node'], b['pq'], b['w'].get(PQ_BASE, 0), b['w'].get(PQ_BASE_HI, 0))].append(b)
for (node, pq, lo, hi), v in qs.items():
    f = sorted({b['w'].get(RPTR, 0) // 16 for b in v})
    if len(f) < 2: continue
    ring = (1 << ((v[0]['w'].get(PQ_CONTROL, 0) & 0x3f) + 1)) // 16
    print(((hi << 32) | lo) << 8, ring, *range(f[0] - 2, f[-1] + 2))
