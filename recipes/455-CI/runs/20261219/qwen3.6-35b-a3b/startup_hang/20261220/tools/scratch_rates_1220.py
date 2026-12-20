# Scratch-handling uprobe events per second and UT iterations per second for each UT run tag.
# usage: scratch_rates_1220.py <scratch_trace.txt> <ut dir> <tag> ...
# Window of a tag: its first START line to its last DONE line (utc= stamps in out.log). Trace stamps (uptime) are
# converted to epoch with a least-squares fit over the "MARK <Beijing> <epoch>" lines.
import calendar, collections, re, sys, time
ev, marks = [], []
for l in open(sys.argv[1], errors="replace"):
    m = re.search(r"^\s*(\S+)-(\d+)\s+\[\d+\]\s+\S+\s+([\d.]+): (\w+):", l)
    if not m: continue
    if m.group(4) == "tracing_mark_write":
        mm = re.search(r"MARK \S+ \S+ ([\d.]+)", l)
        if mm: marks.append((float(m.group(3)), float(mm.group(1))))
    else:
        ev.append((float(m.group(3)), m.group(2), m.group(4)))
n = len(marks); sx = sum(a for a, _ in marks); sy = sum(b for _, b in marks)
k = (n * sum(a * b for a, b in marks) - sx * sy) / (n * sum(a * a for a, _ in marks) - sx * sx); c = (sy - k * sx) / n
ep = lambda s: calendar.timegm(time.strptime(s, "%Y-%m-%dT%H:%M:%SZ"))
for tag in sys.argv[3:]:
    out = open(f"{sys.argv[2]}/{tag}/out.log", errors="replace").read()
    st = [ep(x) for x in re.findall(r"START rank=\d .*?utc=(\S+Z)", out)]
    dn = [ep(x) for x in re.findall(r"DONE rank=\d .*?utc=(\S+Z)", out)]
    its = re.findall(r"DONE rank=(\d) iters=(\d+) seconds=(\d+)", out)
    if not st or not dn: print(tag, "no START/DONE"); continue
    t0, t1 = min(st), max(dn)
    cnt = collections.Counter(name for ts, pid, name in ev if t0 <= k * ts + c <= t1)
    pids = {pid for ts, pid, name in ev if t0 <= k * ts + c <= t1}
    dur = max(t1 - t0, 1)
    rates = ", ".join(f"{name} {v / dur / max(len(pids), 1):.0f}/s" for name, v in sorted(cnt.items()))
    ips = [int(i) / max(int(s), 1) for _, i, s in its]
    print(f"{tag}: window {dur} s, {len(pids)} processes with events; per process: {rates or 'no scratch events'}; "
          f"iterations/s per rank: {min(ips):.0f}-{max(ips):.0f}")
