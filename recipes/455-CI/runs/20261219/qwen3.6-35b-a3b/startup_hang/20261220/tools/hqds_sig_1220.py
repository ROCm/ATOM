# Per KFD hqds dump: for every compute-queue instance, read (reg + 0x1260) * 4 (gc 12.1 offsets) and report
# (1) every instance with CP_MQD_CONTROL.PROCESSING_MQD (0x1fcb bit 12) or CP_HQD_QUANTUM.QUANTUM_ACTIVE (0x1fb0 bit 31),
# (2) for queues whose instances disagree on packets fetched (CP_HQD_PQ_RPTR / 16), every instance's state.
import re, sys
from collections import defaultdict
R = lambda r: ((r + 0x1260) * 4) & 0xffff
QUANTUM, PQ_BASE, RPTR, IQT, MQDC, EOPEV, AQLC = map(R, (0x1fb0, 0x1fb1, 0x1fb3, 0x1fbf, 0x1fcb, 0x1fd3, 0x1fde))
for path in sys.argv[1:]:
    insts, cur, node = [], None, '?'
    for l in open(path).read().splitlines():
        m = re.match(r'\s*Node (\d+), gpu_id', l)
        if m: node = m.group(1); continue
        m = re.match(r'\s*Inst (\d+),\s+CP Pipe (\d+), Queue (\d+)', l)
        if m:
            cur = {'node': node, 'inst': int(m.group(1)), 'pq': f'{m.group(2)}/{m.group(3)}', 'w': {}}; insts.append(cur); continue
        if re.match(r'\s*(Inst|SDMA)', l): cur = None; continue
        m = re.match(r'\s*([0-9a-f]{8}):\s+(.*)$', l)
        if m and cur is not None:
            a = int(m.group(1), 16)
            for i, v in enumerate(m.group(2).split()):
                cur['w'][(a + 4 * i) & 0xffff] = int(v, 16)
    st = lambda b: (f"inst {b['inst']} fetched={b['w'].get(RPTR, 0) // 16} iq_active={b['w'].get(IQT, 0) >> 31} "
                    f"quantum={b['w'].get(QUANTUM, 0):#x} mqd_ctl={b['w'].get(MQDC, 0):#x} eop_events={b['w'].get(EOPEV, 0)} aql_ctl={b['w'].get(AQLC, 0):#x}")
    print('#####', path, '-', len(insts), 'compute-queue instances')
    flagged = [b for b in insts if (b['w'].get(MQDC, 0) >> 12) & 1 or b['w'].get(QUANTUM, 0) >> 31]
    print(f' instances with PROCESSING_MQD or QUANTUM_ACTIVE: {len(flagged)}')
    for b in flagged: print(f"  node {b['node']} pipe/q {b['pq']} base {b['w'].get(PQ_BASE, 0):#010x} {st(b)}")
    qs = defaultdict(list)
    for b in insts: qs[(b['node'], b['pq'], b['w'].get(PQ_BASE, 0))].append(b)
    for k, v in qs.items():
        if len({b['w'].get(RPTR, 0) for b in v}) > 1:
            print(f' fetch disagreement: node {k[0]} pipe/q {k[1]} base {k[2]:#010x}')
            for b in v: print('   ', st(b))
