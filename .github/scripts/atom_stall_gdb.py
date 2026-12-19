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
import traceback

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


_ctx = []  # gdb thread ids to retry a failed read from: host thread, a wave


def _read(addr, n):
    try:
        return bytes(inf.read_memory(addr, n))
    except Exception:  # noqa: BLE001
        return None


def rd(addr, n):
    # host and device memory read from different thread contexts in rocgdb
    b = _read(addr, n)
    for gid in _ctx:
        if b is not None:
            break
        ex("thread %d" % gid)
        b = _read(addr, n)
    return b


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
_ctx[:] = [g for g in (host_gid, waves[0]["gid"] if waves else None) if g is not None]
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
# ---------------------------------------------------------------- ring history
# A consumed packet only has its header rewritten to INVALID; its body (kernel
# object, kernarg pointer, grid) stays until the slot is reused. Read the ring
# back from the read index to see which collectives ran last on each queue and
# which Signal each used: the 2stage protocol is a per-block counter shared by
# every kernel on one Signal, so two ranks that ran a different number of them
# since the last common point show up here.
HIST_BEFORE, HIST_AFTER = 400, 300
COLL_RE = re.compile(
    r"cross_device_reduce|allgather|all_gather|allreduce|all_reduce|lamport|reduce_scatter|dcp_lse_combine|dcp_query|mailbox|ncclDevKernel|rccl"
)
signals = {}  # self_sg -> (rank, peers) seen in a cross_device_reduce kernarg


def body_dispatch(b):
    """Decode a packet body as a dispatch, header or not; None if it is not one."""
    wg = struct.unpack_from("<3H", b, 4)
    grid = struct.unpack_from("<3I", b, 12)
    kobj, ka = struct.unpack_from("<2Q", b, 32)
    if not (0 < wg[0] <= 1024 and grid[0] and kobj and ka):
        return None
    return dict(wg=wg, grid=grid, kobj=kobj, kernarg=ka)


def short(name):
    name = re.sub(r"^void ", "", name)
    name = re.sub(r"\(.*$", "", name)
    name = re.sub(r"\s*\[clone .kd\]|\.kd$|\[kd\]$", "", name)
    return name[:70]


def hdr_bits(b):
    h = struct.unpack_from("<H", b, 0)[0]
    return "b%da%dr%d" % ((h >> 8) & 1, (h >> 9) & 3, (h >> 11) & 3)


def sig_value(handle):
    v = rd(handle + 8, 8)
    return struct.unpack("<q", v)[0] if v else None


def ring_history():
    for key, q in sorted(queues.items(), key=lambda kv: kv[1]["qid"]):
        if q["w"] <= 16:
            continue
        nslots = q["size"] // 64
        lo = max(q["r"] - HIST_BEFORE, q["w"] - nslots + 1, 0)
        hi = min(q["w"], q["r"] + HIST_AFTER)
        out(
            "[stall-gdb] === history %d:%d QID %d [%d, %d) read=%d (C=consumed P=pending)"
            % (key[0], key[1], q["qid"], lo, hi, q["r"])
        )
        run, run_name = 0, None
        for idx in range(lo, hi):
            b = rd(q["base"] + (idx % nslots) * 64, 64)
            if b is None:
                continue
            t = struct.unpack_from("<H", b, 0)[0] & 0xFF
            state = "C" if idx < q["r"] else "P"
            d = body_dispatch(b) if t in (1, 2) else None
            line = None
            if d is not None:
                name = short(sym(d["kobj"]))
                if COLL_RE.search(name):
                    ka = rd(d["kernarg"], 128)
                    extra = ""
                    if ka is not None and "cross_device_reduce" in name:
                        self_sg, _res = struct.unpack_from("<2Q", ka, 80)
                        rank, size = struct.unpack_from("<2i", ka, 96)
                        peers = list(struct.unpack_from("<8Q", ka, 16))
                        if self_sg in peers:
                            signals.setdefault(self_sg, (rank, peers))
                        extra = " sg=0x%x rank=%d packs=%d" % (self_sg, rank, size)
                    elif ka is not None:
                        qw = struct.unpack_from("<16Q", ka, 0)
                        hits = [i * 8 for i, v in enumerate(qw) if v in signals]
                        extra = " sg@%s" % hits if hits else ""
                    line = "  %s %d %s %s grid=%d/%d ka=0x%x%s" % (
                        state,
                        idx,
                        hdr_bits(b) if t == 2 else "----",
                        name,
                        d["grid"][0],
                        d["wg"][0],
                        d["kernarg"],
                        extra,
                    )
                else:
                    tag = name[:28]
            elif t in (3, 5):
                deps = [x for x in struct.unpack_from("<5Q", b, 8) if x]
                comp = struct.unpack_from("<Q", b, 56)[0]
                if state == "P" and idx < q["r"] + 40:
                    line = "  %s %d %s barrier deps=%s comp=0x%x=%s" % (
                        state,
                        idx,
                        hdr_bits(b),
                        ["0x%x=%s" % (x, sig_value(x)) for x in deps],
                        comp,
                        sig_value(comp) if comp else None,
                    )
                else:
                    tag = "barrier(%d)" % len(deps)
            else:
                tag = PKT_TYPES.get(t, t)
            if line is None:
                if tag == run_name:
                    run += 1
                    continue
                if run:
                    out("    .. %dx %s" % (run, run_name))
                run, run_name = 1, tag
                continue
            if run:
                out("    .. %dx %s" % (run, run_name))
                run, run_name = 0, None
            out(line)
        if run:
            out("    .. %dx %s" % (run, run_name))


def signal_counters():
    # every Signal this rank's ring used: the own counters, compressed into runs of
    # equal values, so the eight ranks' logs compare without reading peer memory.
    # Device memory reads go through a wave's context, as for the flags below.
    if waves:
        ex("thread %d" % waves[0]["gid"])
    for sg, (rank, peers) in signals.items():
        flags = rd_u32s(sg + OFF_FLAG, SIGNAL_MAX_BLOCKS)
        starts = rd_u32s(sg + OFF_START, SIGNAL_MAX_BLOCKS * 8)
        ends = rd_u32s(sg + OFF_END, SIGNAL_MAX_BLOCKS * 8)
        if not flags:
            out("[stall-gdb] signal 0x%x unreadable" % sg)
            continue
        runs, s0 = [], 0
        for i in range(1, SIGNAL_MAX_BLOCKS + 1):
            if i == SIGNAL_MAX_BLOCKS or flags[i] != flags[s0]:
                runs.append("b%d-%d=%d" % (s0, i - 1, flags[s0]))
                s0 = i
        out(
            "[stall-gdb] signal 0x%x rank %d own _flag: %s" % (sg, rank, " ".join(runs))
        )
        if starts and ends:
            odd = []
            for b in range(SIGNAL_MAX_BLOCKS):
                st, en = starts[8 * b : 8 * b + 8], ends[8 * b : 8 * b + 8]
                if len(set(st)) > 1 or len(set(en)) > 1 or en[0] != flags[b]:
                    odd.append("b%d start=%s end=%s" % (b, st, en))
            out(
                "[stall-gdb] signal 0x%x blocks whose start/end slots disagree: %d"
                % (sg, len(odd))
            )
            for line in odd[:12]:
                out("  " + line)


def dcp_mailbox():
    # ---------------------------------------------------------------- DCP mailbox combine
    # aiter.ops.flydsl.dcp_mailbox: kernarg out,sb,sh, lse,sb,sh, res,sb,sh, res_lse,
    # gate,sb,sh, seq_lens, qsl, row_counts, peers, rank, state, tokens, nblk.
    for key, pkid in active.items():
        q = queues.get(key)
        p = packet(q, pkid) if q else None
        if not p or p["type"] != "dispatch":
            continue
        name = sym(p["kobj"])
        m = re.search(r"dcp_lse_combine_n(\d+)_h(\d+)_d(\d+)_m(\d+).*_bt(\d+)", name)
        if not m:
            continue
        n, h, dim, mt, tile = (int(x) for x in m.groups())
        ka = rd(p["kernarg"], 128)
        if ka is None:
            out("[stall-gdb] dcp kernarg unreadable")
            continue
        peers_ptr = struct.unpack_from("<Q", ka, 96)[0]
        rank = struct.unpack_from("<i", ka, 104)[0]
        state_ptr = struct.unpack_from("<Q", ka, 112)[0]
        tokens, nblk = struct.unpack_from("<2i", ka, 120)
        state = rd_u32s(state_ptr, 3)
        bases = rd(peers_ptr, 8 * n)
        bases = list(struct.unpack("<%dQ" % n, bases)) if bases else []
        out(
            "[stall-gdb] dcp n=%d h=%d d=%d m=%d tile=%d rank=%d tokens=%d nblk=%d state(epoch,count,diag)=%s"
            % (n, h, dim, mt, tile, rank, tokens, nblk, state)
        )
        out("[stall-gdb] dcp mailbox bases=%s" % ["0x%x" % x for x in bases])
        if not state or len(bases) != n or not 0 <= rank < n:
            continue
        slots = n * mt * h
        lse_off = (slots * dim // 2 * 4 + 15) // 16 * 16
        half = lse_off + slots * 4
        own = bases[rank] + (state[0] & 1) * half
        for blk in stuck[:6]:
            row0, head = (blk // h) * tile, blk % h
            missing = []
            for r in range(row0, min(row0 + tile, tokens)):
                got = []
                for s in range(n):
                    v = rd_u32s(own + lse_off + ((s * mt + r) * h + head) * 4, 1)
                    got.append(
                        "-" if v and v[0] == 0xFFFFFFFF else ("?" if not v else "+")
                    )
                missing.append("row%d:%s" % (r, "".join(got)))
            out(
                "  dcp block %d head %d lse arrived by source: %s"
                % (blk, head, " ".join(missing))
            )


SYNC_BEFORE, SYNC_AFTER = 80, 160
INT64_MAX = (1 << 63) - 1
COND = {0: "EQ", 1: "NE", 2: "LT", 3: "GTE"}


def body_sync(t, b):
    """Decode a barrier-AND or AMD barrier-value body, header consumed or not."""
    comp = struct.unpack_from("<Q", b, 56)[0]
    fmt = struct.unpack_from("<H", b, 2)[0]
    sig, val, mask = struct.unpack_from("<QqQ", b, 8)
    cond = struct.unpack_from("<I", b, 32)[0]
    if t == 0 or fmt == 2 or (t == 1 and mask == INT64_MAX and cond in COND):
        return dict(
            kind="val", deps=[sig] if sig else [], cond=cond, val=val, comp=comp
        )
    if t in (1, 3, 5) and not any(b[2:8]) and not any(b[48:56]):
        deps = [x for x in struct.unpack_from("<5Q", b, 8) if x]
        return dict(kind="and" if t != 5 else "or", deps=deps, comp=comp)
    return None


def sync_trace():
    # Cross-queue ordering: a stream wait is a barrier on the waiting queue whose
    # dep is the completion signal of a marker on the producer queue. For every
    # barrier/marker near each read index, consumed or pending, print its deps and
    # completion signal with their values now and where each dep is produced, so
    # a barrier that let a queue past an unfinished producer names the producer.
    pkts = {}  # (qid, idx) -> (state, sync dict)
    producers = {}  # completion signal -> [(qid, idx, state)]
    for key, q in sorted(queues.items(), key=lambda kv: kv[1]["qid"]):
        if q["w"] <= 16:
            continue
        nslots = q["size"] // 64
        lo = max(q["r"] - HIST_BEFORE, q["w"] - nslots + 1, 0)
        hi = min(q["w"], q["r"] + HIST_AFTER)
        for idx in range(lo, hi):
            b = rd(q["base"] + (idx % nslots) * 64, 64)
            if b is None:
                continue
            t = struct.unpack_from("<H", b, 0)[0] & 0xFF
            state = "C" if idx < q["r"] else "P"
            if t in (1, 2) and body_dispatch(b) is not None:
                comp = struct.unpack_from("<Q", b, 56)[0]
                if comp:
                    producers.setdefault(comp, []).append((q["qid"], idx, state))
                continue
            s = body_sync(t, b)
            if s is None:
                continue
            pkts[(q["qid"], idx)] = (state, s, t)
            if s["comp"]:
                producers.setdefault(s["comp"], []).append((q["qid"], idx, state))

    def where(x):
        hits = producers.get(x)
        return "@" + ",".join("Q%d#%d%s" % h for h in hits) if hits else "@?"

    # Signals are recycled: once a barrier has consumed its dep, the runtime may
    # hand the same signal to a newer marker, so "dep still 1, producer pending"
    # can describe the newer use. On one queue the producers its barriers wait
    # for advance in program order, so a consumed barrier is only a real early
    # pass if no later barrier on its queue waits for an older producer.
    later_min = {}  # (qid, idx) -> {producer qid: lowest producer idx after idx}
    for qid in {k[0] for k in pkts}:
        acc = {}
        for idx in sorted((k[1] for k in pkts if k[0] == qid), reverse=True):
            later_min[(qid, idx)] = dict(acc)
            for x in pkts[(qid, idx)][1]["deps"]:
                for hq, hidx, _st in producers.get(x, []):
                    acc[hq] = min(acc.get(hq, hidx), hidx)

    early = []
    for key, q in sorted(queues.items(), key=lambda kv: kv[1]["qid"]):
        if q["w"] <= 16:
            continue
        out(
            "[stall-gdb] === sync %d:%d QID %d read=%d write=%d"
            % (key[0], key[1], q["qid"], q["r"], q["w"])
        )
        for idx in range(q["r"] - SYNC_BEFORE, q["r"] + SYNC_AFTER):
            e = pkts.get((q["qid"], idx))
            if not e:
                continue
            state, s, t = e
            deps = ["0x%x=%s%s" % (x, sig_value(x), where(x)) for x in s["deps"]]
            extra = (
                " %s %d" % (COND.get(s["cond"], s["cond"]), s["val"])
                if s["kind"] == "val"
                else ""
            )
            for x in s["deps"]:
                v, hits = sig_value(x), producers.get(x, [])
                if state == "C" and (v or any(h[2] == "P" for h in hits)):
                    lm = later_min.get((q["qid"], idx), {})
                    if any(h[2] == "P" and lm.get(h[0], h[1]) < h[1] for h in hits):
                        early.append(
                            "Q%d#%d dep 0x%x=%s%s [recycled: a later barrier waits"
                            " for an older producer]" % (q["qid"], idx, x, v, where(x))
                        )
                        continue
                    early.append(
                        "Q%d#%d passed dep 0x%x=%s%s" % (q["qid"], idx, x, v, where(x))
                    )
                    strong = any(h[2] == "P" for h in hits)
                    EARLY_DEPS.append((not strong, q["qid"], idx, x))
            out(
                "  %s %d t%d %s deps=%s%s comp=0x%x=%s"
                % (
                    state,
                    idx,
                    t,
                    s["kind"],
                    deps,
                    extra,
                    s["comp"],
                    sig_value(s["comp"]) if s["comp"] else None,
                )
            )

    # a consumed barrier whose dep is still set, or produced by a pending packet
    for line in early:
        out("[stall-gdb] EARLY " + line)


EARLY_DEPS = []  # (weak, qid, idx, dep) of barriers sync_trace saw passed early


def early_detail():
    # For every early-passed dep signal: every packet in every queue's whole ring
    # (consumed bodies stay intact) that names it as dep or completion signal, so
    # a second in-flight user of the signal (runtime reuse bug) would show; the
    # raw amd_signal_t; and which mapping holds the signal and the rings.
    if not EARLY_DEPS:
        out("[stall-gdb] early_detail: no early-passed barrier")
        return
    maps = []
    try:
        with open("/proc/%d/maps" % getattr(inf, "pid", 0)) as f:
            for line in f:
                a, b = line.split()[0].split("-")
                maps.append((int(a, 16), int(b, 16), line.strip()))
    except OSError as e:
        out("[stall-gdb] early_detail: maps unreadable: %s" % e)

    def mapping(addr):
        for a, b, line in maps:
            if a <= addr < b:
                return line
        return "?"

    rings = {}
    for key, q in sorted(queues.items(), key=lambda kv: kv[1]["qid"]):
        raw = rd(q["base"], q["size"])
        if raw is not None:
            rings[q["qid"]] = (q, raw)
        out(
            "[stall-gdb] ring QID %d base=0x%x size=%d r=%d w=%d map: %s"
            % (q["qid"], q["base"], q["size"], q["r"], q["w"], mapping(q["base"]))
        )
    # producer still pending first; at most 3 signals, 40 references each
    for _weak, qid, idx, sig in sorted(set(EARLY_DEPS))[:3]:
        sraw = rd(sig, 64)
        if sraw:
            kind, value, mbox, evid = struct.unpack_from("<qqQI", sraw, 0)
            sts, ets, qptr = struct.unpack_from("<QQQ", sraw, 32)
            out(
                "[stall-gdb] EARLYSIG Q%d#%d dep 0x%x: kind=%d value=%d mailbox=0x%x"
                " event_id=%d start_ts=%d end_ts=%d queue=0x%x raw=%s map: %s"
                % (qid, idx, sig, kind, value, mbox, evid, sts, ets, qptr,
                   sraw.hex(), mapping(sig))
            )  # fmt: skip
        nref = 0
        for oqid, (q, raw) in sorted(rings.items()):
            nslots = q["size"] // 64
            for slot in range(nslots):
                b = raw[slot * 64 : slot * 64 + 64]
                comp = struct.unpack_from("<Q", b, 56)[0]
                deps = struct.unpack_from("<5Q", b, 8)
                if comp != sig and sig not in deps:
                    continue
                nref += 1
                if nref > 40:
                    break
                # absolute index: the newest lap that this slot holds
                aidx = q["w"] - 1 - ((q["w"] - 1 - slot) % nslots)
                state = "C" if aidx < q["r"] else "P"
                t = struct.unpack_from("<H", b, 0)[0] & 0xFF
                role = "comp" if comp == sig else "dep"
                out(
                    "[stall-gdb] EARLYREF sig 0x%x %s in Q%d#%d %s t%d hdr=%s raw=%s"
                    % (sig, role, oqid, aidx, state, t, hdr_bits(b), b.hex())
                )
    # how many user queues the KFD has: oversubscription would make HWS remap them
    try:
        import glob

        qs = glob.glob("/sys/class/kfd/kfd/proc/*/queues/*")
        out("[stall-gdb] kfd queues visible: %d" % len(qs))
    except Exception as e:  # noqa: BLE001
        out("[stall-gdb] kfd queues: %s" % e)


for _section in (ring_history, sync_trace, early_detail, signal_counters, dcp_mailbox):
    try:
        _section()
    except Exception:  # noqa: BLE001
        out("[stall-gdb] %s failed:\n%s" % (_section.__name__, traceback.format_exc()))
out("[stall-gdb] done")
