"""Decode AQL packets from rocgdb 'x/16xw' output (stdin): one 64-byte packet per 4 lines.
Header low byte = type (0 vendor, 1 invalid, 2 kernel dispatch, 3 barrier-AND, 5 barrier-OR), bit 8 barrier,
bits 9-10 acquire scope, 11-12 release scope; for vendor packets byte 2 is the AMD format."""
import re, sys
words = {}
for line in sys.stdin:
    m = re.match(r"^(0x[0-9a-f]+):\s+(.*)$", line.strip())
    if not m:
        continue
    a = int(m.group(1), 16)
    for i, w in enumerate(m.group(2).split()):
        words[a + 4 * i] = int(w, 16)
TYPES = {0: "VENDOR", 1: "INVALID", 2: "DISPATCH", 3: "BARRIER_AND", 4: "AGENT", 5: "BARRIER_OR"}
starts = sorted(a for a in words if a % 64 == 0)
for a in starts:
    w = [words.get(a + 4 * i, 0) for i in range(16)]
    hdr = w[0] & 0xFFFF
    t = hdr & 0xFF
    q = lambda i: w[i] | (w[i + 1] << 32)
    desc = f"{a:#x} hdr={hdr:#06x} type={TYPES.get(t, t)} barrier={hdr >> 8 & 1} acq={hdr >> 9 & 3} rel={hdr >> 11 & 3}"
    if t == 0:
        desc += f" amdfmt={w[0] >> 16 & 0xFF} kobj?={q(8):#x} karg?={q(10):#x} compl={q(14):#x} w1={w[1]:#010x} w3={w[3]:#x}"
    elif t in (3, 5):
        deps = [hex(q(i)) for i in range(2, 12, 2) if q(i)]
        desc += f" deps={deps} compl={q(14):#x}"
    elif t == 2:
        desc += f" kobj={q(8):#x} compl={q(14):#x}"
    print(desc)
