# ruff: noqa: UP031, C408  (runs inside rocgdb's Python; kept close to gdb idiom)
# rocgdb -batch -p <TP worker pid> -x atom_stall_gdb.py
#
# Reads what a custom all-reduce stall leaves on one rank:
#   1. every HSA queue's AQL packets around its read index (kernel names,
#      grids, kernarg pointers, barrier dependencies);
#   2. the active dispatch's kernarg, decoded as cross_device_reduce_* args
#      (size, rank, self Signal, the eight peer Signals);
#   3. the Signal flags (start/end per peer, _flag) of the stuck blocks, read
#      from memory, on this rank and through each peer's mapping;
#   4. for the first stuck blocks, the polling wave's code and the registers it
#      uses, i.e. the flag it waits for and the values it last loaded.
# Stuck blocks = workgroups of the active dispatch that still have waves.
import re
import struct

import gdb

SIGNAL_MAX_BLOCKS = 80  # aiter custom_all_reduce.cuh kMaxBlocks
OFF_START, OFF_END, OFF_FLAG = 0, 80 * 8 * 4, 2 * 80 * 8 * 4
PKT_BEFORE, PKT_AFTER = 48, 48  # consumed packets read back as "invalid"; only counted
DIS_WAVES = 3

inf = gdb.selected_inferior()


def out(s=""):
    gdb.write(s + "\n")


def ex(cmd):
    try:
        return gdb.execute(cmd, to_string=True)
    except Exception as e:  # noqa: BLE001
        return "ERR[%s]: %s\n" % (cmd, e)


def rd(addr, n):
    try:
        return bytes(inf.read_memory(addr, n))
    except Exception:  # noqa: BLE001
        return None


def rd_u32s(addr, n):
    b = rd(addr, 4 * n)
    if b is not None:
        return list(struct.unpack("<%dI" % n, b))
    # fall back to x/ (another code path in rocgdb)
    t = ex("x/%dwx 0x%x" % (n, addr))
    vals = [int(v, 16) for v in re.findall(r"0x[0-9a-f]{8}\b", t.split(":", 1)[-1])]
    return vals[:n] if len(vals) >= n else None


_sym = {}


def sym(addr):
    if addr not in _sym:
        t = ex("info symbol 0x%x" % addr).strip()
        t = re.sub(r" in section .*$", "", t)
        t = re.sub(r"\(aiter::RankData\*.*$", "(...)", t)
        _sym[addr] = t[:150]
    return _sym[addr]


# ---------------------------------------------------------------- threads
host_gid, waves = None, []
for line in ex("info threads").splitlines():
    m = re.match(r"^\*?\s*(\d+)\s+(.*)$", line)
    if not m:
        continue
    gid, rest = int(m.group(1)), m.group(2)
    w = re.search(
        r"AMDGPU Wave (\d+):(\d+):(\d+):(\d+) \((\d+),(\d+),(\d+)\)/(\d+)", rest
    )
    if w:
        pc = re.search(r"(0x[0-9a-f]+) in", rest)
        waves.append(
            dict(
                gid=gid,
                q=(int(w.group(1)), int(w.group(2))),
                disp=int(w.group(3)),
                wg=int(w.group(5)),
                widx=int(w.group(8)),
                pc=pc.group(1) if pc else "?",
            )
        )
    elif host_gid is None and "Thread" in rest:
        host_gid = gid
stuck = sorted({w["wg"] for w in waves})
out("[stall-gdb] waves=%d stuck_blocks(%d)=%s" % (len(waves), len(stuck), stuck))
pcs = {}
for w in waves:
    pcs.setdefault((w["widx"] == 0, w["pc"][-5:]), 0)
    pcs[(w["widx"] == 0, w["pc"][-5:])] += 1
out("[stall-gdb] pc histogram (is_wave0, pc_tail): %s" % sorted(pcs.items()))

# ---------------------------------------------------------------- queues
if host_gid is not None:
    ex("thread %d" % host_gid)
queues = {}
for line in ex("info queues").splitlines():
    m = re.search(
        r"AMDGPU Queue (\d+):(\d+) \(QID (\d+)\)\s+HSA\s+(\d+)\s+(\d+)\s+(\d+)\s+(0x[0-9a-f]+)",
        line,
    )
    if m:
        key = (int(m.group(1)), int(m.group(2)))
        queues[key] = dict(
            qid=int(m.group(3)),
            r=int(m.group(4)),
            w=int(m.group(5)),
            size=int(m.group(6)),
            base=int(m.group(7), 16),
        )

PKT_TYPES = {
    0: "vendor",
    1: "invalid",
    2: "dispatch",
    3: "barrier_and",
    4: "agent",
    5: "barrier_or",
}


def packet(q, idx):
    nslots = q["size"] // 64
    b = rd(q["base"] + (idx % nslots) * 64, 64)
    if b is None:
        return None
    hdr = struct.unpack_from("<H", b, 0)[0]
    p = dict(type=PKT_TYPES.get(hdr & 0xFF, hdr & 0xFF), barrier=(hdr >> 8) & 1, raw=b)
    if hdr & 0xFF == 2:
        p.update(
            wg=struct.unpack_from("<3H", b, 4),
            grid=struct.unpack_from("<3I", b, 12),
            kobj=struct.unpack_from("<Q", b, 32)[0],
            kernarg=struct.unpack_from("<Q", b, 40)[0],
            comp=struct.unpack_from("<Q", b, 56)[0],
        )
    elif hdr & 0xFF in (3, 5):
        p.update(
            deps=[d for d in struct.unpack_from("<5Q", b, 8) if d],
            comp=struct.unpack_from("<Q", b, 56)[0],
        )
    return p


active = {}
for line in ex("info dispatches").splitlines():
    m = re.search(r"AMDGPU Dispatch (\d+):(\d+):(\d+) \(PKID (\d+)\)", line)
    if m:
        active[(int(m.group(1)), int(m.group(2)))] = int(m.group(4))

for key, q in sorted(queues.items(), key=lambda kv: kv[1]["qid"]):
    if q["w"] <= 16:
        continue
    act = active.get(key)
    out(
        "[stall-gdb] === queue %d:%d QID %d read=%d write=%d pending=%d active_pkid=%s"
        % (key[0], key[1], q["qid"], q["r"], q["w"], q["w"] - q["r"], act)
    )
    lo = max(q["r"] - PKT_BEFORE, q["w"] - q["size"] // 64 + 1, 0)
    hi = min(q["w"], q["r"] + PKT_AFTER)
    invalid = 0
    for idx in range(lo, hi):
        p = packet(q, idx)
        mark = ("A" if idx == act else " ") + ("R" if idx == q["r"] else " ")
        if p is not None and p["type"] == "invalid" and mark == "  ":
            invalid += 1
            continue
        if invalid:
            out("  .. %d invalid (consumed) packets" % invalid)
            invalid = 0
        if p is None:
            out("  %s %d unreadable" % (mark, idx))
            continue
        if p["type"] == "dispatch":
            out(
                "  %s %d dispatch grid=%s wg=%s ka=0x%x comp=0x%x %s"
                % (
                    mark,
                    idx,
                    p["grid"][0],
                    p["wg"][0],
                    p["kernarg"],
                    p["comp"],
                    sym(p["kobj"]),
                )
            )
        elif p["type"] in ("barrier_and", "barrier_or"):
            out(
                "  %s %d %s deps=%s comp=0x%x"
                % (mark, idx, p["type"], ["0x%x" % d for d in p["deps"]], p["comp"])
            )
        else:
            out("  %s %d %s" % (mark, idx, p["type"]))

# ---------------------------------------------------------------- kernarg
ar = None
for key, pkid in active.items():
    q = queues.get(key)
    if q is None:
        continue
    p = packet(q, pkid)
    if not p or p["type"] != "dispatch":
        continue
    name = sym(p["kobj"])
    ka = rd(p["kernarg"], 112)
    out(
        "[stall-gdb] active %d:%d pkid=%d %s kernarg@0x%x"
        % (key[0], key[1], pkid, name, p["kernarg"])
    )
    if ka is None:
        out("[stall-gdb] kernarg unreadable")
        continue
    in_dp, out_dp = struct.unpack_from("<2Q", ka, 0)
    peers = list(struct.unpack_from("<8Q", ka, 16))
    self_sg, result = struct.unpack_from("<2Q", ka, 80)
    rank, size = struct.unpack_from("<2i", ka, 96)
    out(
        "[stall-gdb] kernarg rank=%d size=%d (%d bytes bf16) self_sg=0x%x result=0x%x in_dp=0x%x out_dp=0x%x"
        % (rank, size, size * 2, self_sg, result, in_dp, out_dp)
    )
    out("[stall-gdb] kernarg peer_sg=%s" % ["0x%x" % s for s in peers])
    if "cross_device_reduce" in name or "allgather" in name or "reduce_scatter" in name:
        ar = dict(
            rank=rank,
            self_sg=self_sg,
            peers=peers,
            grid=p["grid"][0] // max(p["wg"][0], 1),
        )

# ---------------------------------------------------------------- flags (device memory: read from a wave)
if ar and waves:
    ex("thread %d" % waves[0]["gid"])
    nb = min(ar["grid"], SIGNAL_MAX_BLOCKS)
    blocks = stuck + [b for b in range(nb) if b not in stuck][:4]
    out(
        "[stall-gdb] flags: rank %d, grid %d blocks; rows = block, own _flag, start[b][0..7], end[b][0..7]"
        % (ar["rank"], ar["grid"])
    )
    for b in blocks:
        f = rd_u32s(ar["self_sg"] + OFF_FLAG + 4 * b, 1)
        s = rd_u32s(ar["self_sg"] + OFF_START + 32 * b, 8)
        e = rd_u32s(ar["self_sg"] + OFF_END + 32 * b, 8)
        out(
            "  self b=%-2d %s flag=%s start=%s end=%s"
            % (b, "STUCK" if b in stuck else "done ", f, s, e)
        )
    out(
        "[stall-gdb] through peer mappings: peer i's _flag[b], start[b][me], end[b][me]"
    )
    for b in blocks[:8]:
        row = []
        for i, base in enumerate(ar["peers"]):
            f = rd_u32s(base + OFF_FLAG + 4 * b, 1)
            s = rd_u32s(base + OFF_START + 32 * b + 4 * ar["rank"], 1)
            e = rd_u32s(base + OFF_END + 32 * b + 4 * ar["rank"], 1)
            row.append("%d:%s/%s/%s" % (i, f and f[0], s and s[0], e and e[0]))
        out("  peer b=%-2d %s" % (b, " ".join(row)))

# ---------------------------------------------------------------- polling waves
shown = 0
for w in waves:
    if w["widx"] != 0 or shown >= DIS_WAVES:
        continue
    shown += 1
    ex("thread %d" % w["gid"])
    dis = ex("x/16i $pc-0x30")
    out(
        "[stall-gdb] === wave0 of block %d (gdb thread %d) pc=%s"
        % (w["wg"], w["gid"], w["pc"])
    )
    out(dis.rstrip())
    regs = set()
    for v in re.findall(r"\b([vs])\[(\d+):(\d+)\]|\b([vs])(\d+)\b", dis):
        if v[0]:
            regs.update((v[0], n) for n in range(int(v[1]), int(v[2]) + 1))
        else:
            regs.add((v[3], int(v[4])))
    for kind, n in sorted(regs):
        try:
            val = gdb.parse_and_eval("$%s%d" % (kind, n))
            if kind == "v":
                lanes = [int(val[i]) & 0xFFFFFFFF for i in range(8)]
                out("  $v%d lanes0-7 = %s" % (n, " ".join("%08x" % x for x in lanes)))
            else:
                out("  $s%d = %08x" % (n, int(val) & 0xFFFFFFFF))
        except Exception as e:  # noqa: BLE001
            out("  $%s%d: %s" % (kind, n, e))
    out("  " + ex("p/x $exec").strip())
out("[stall-gdb] done")
