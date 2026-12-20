"""History of one AQL ring from a rocgdb dump (x/Nxw from slot 0) plus resolved kernel symbols.
usage: ring_hist_1220.py <ring_raw.txt> <ring_syms.txt> <ring base address, decimal> [lag slot]
ring_raw.txt: rocgdb 'x/..xw' lines; ring_syms.txt: lines 'K 0x<kobj>' each followed by rocgdb 'info symbol' output.
Per slot: dword0 (header | setup << 16; consumed packets keep the setup half, header becomes 0x0001), workgroup
size, grid, workgroups = prod(ceil(grid / wg)), kernel object, symbol, and whether this is the kernel's first
launch on this ring. Consumed slots (header 0x0001) keep their body, so kernel fields are read for every slot that
is not a live barrier-AND; a slot whose kernel-object field resolves to no symbol is shown as a barrier/other packet."""
import math, re, sys
raw, symf, base = sys.argv[1], sys.argv[2], int(sys.argv[3])
lag = int(sys.argv[4]) if len(sys.argv) > 4 else None
words = {}
for line in open(raw):
    m = re.match(r"^(0x[0-9a-f]+):\s+(.*)$", line.strip())
    if m:
        a = int(m.group(1), 16)
        for i, w in enumerate(m.group(2).split()):
            words[a + 4 * i] = int(w, 16)
syms, cur = {}, None
for line in open(symf):
    m = re.match(r"^K (0x[0-9a-f]+)", line)
    if m:
        cur = int(m.group(1), 16); continue
    if cur is not None and line.strip():
        name = re.sub(r"\s+in section.*$", "", line.strip())
        name = re.sub(r"^(void |)", "", name)
        syms[cur] = name[:110]; cur = None
n = max((a - base) // 64 for a in words) + 1 if words else 0
seen = set()
print("slot  dword0      wg          grid                 WGs   first  kernel")
for s in range(n):
    w = [words.get(base + 64 * s + 4 * i, 0) for i in range(16)]
    hdr, setup = w[0] & 0xFFFF, w[0] >> 16
    if (hdr & 0xFF) == 3:
        print(f"{s:5d} {w[0]:#010x}  BARRIER_AND (live)")
        continue
    wx, wy, wz = w[1] & 0xFFFF, w[1] >> 16, w[2] & 0xFFFF
    gx, gy, gz = w[3], w[4], w[5]
    wgs = math.prod(math.ceil(g / max(x, 1)) for g, x in ((gx, wx), (gy, wy), (gz, wz)))
    k = w[8] | (w[9] << 32)
    first = "FIRST" if k not in seen else ""
    seen.add(k)
    mark = "  <== lag XCC's next slot" if lag is not None and s == lag else ""
    name = syms.get(k)
    if name is None or name.startswith("No symbol"):
        print(f"{s:5d} {w[0]:#010x}  (no kernel symbol at {k:#x}: barrier or other packet){mark}")
        continue
    print(f"{s:5d} {w[0]:#010x}  {wx}x{wy}x{wz:<4} {gx}x{gy}x{gz:<10} {wgs:6d} {first:5s}  {name}{mark}")
