# KFD memory-map events per DP rank inside each start's warmup window, from kfd_trace_1220.sh's trace.
# usage: trace_windows_1220.py <kfd_trace.txt> <start label>=<server.log> ...
# Trace stamps (uptime seconds) are converted to epoch with a least-squares fit over the "MARK <Beijing> <epoch>"
# lines. The window of a start: its "Using 1 seq(s)" line (warmup start) to "DP decode warmup" (healthy) or to the
# end of the log + 60 s (hung), or to "@HH:MM:SS" (Beijing) appended to the path. server.log stamps "[atom HH:MM:SS]" are UTC on 2026-12-20.
import os, re, sys, calendar, time
FINE = os.environ.get("FINE") == "1"
from collections import defaultdict
ev, marks = [], []
for l in open(sys.argv[1], errors="replace"):
    m = re.search(r"^\s*(\S+)-(\d+)\s+\[\d+\]\s+\S+\s+([\d.]+): (\w+):", l)
    if not m: continue
    comm, pid, ts, name = m.group(1), int(m.group(2)), float(m.group(3)), m.group(4)
    if name == "tracing_mark_write":
        mm = re.search(r"MARK \S+ \S+ ([\d.]+)", l)
        if mm: marks.append((ts, float(mm.group(1))))
    else:
        ev.append((ts, comm, pid, name))
n = len(marks); sx = sum(a for a, _ in marks); sy = sum(b for _, b in marks)
sxx = sum(a * a for a, _ in marks); sxy = sum(a * b for a, b in marks)
k = (n * sxy - sx * sy) / (n * sxx - sx * sx); c = (sy - k * sx) / n
resid = max(abs(b - (k * a + c)) for a, b in marks)
print(f"{n} MARK lines, fit epoch = {k:.6f} * uptime + {c:.1f}, max residual {resid:.3f} s")
utc = lambda hms: calendar.timegm(time.strptime("2026-12-20 " + hms, "%Y-%m-%d %H:%M:%S"))
bj = lambda e: time.strftime("%H:%M:%S", time.gmtime(e + 8 * 3600))
for arg in sys.argv[2:]:
    label, path = arg.split("=", 1)
    end_bj = None
    if "@" in path:
        path, end_bj = path.split("@")
    lines = open(path, errors="replace").read().replace("\r", "\n").splitlines()
    st = [utc(m.group(1)) for l in lines if "Using 1 seq" in l for m in [re.search(r"\[atom (\d\d:\d\d:\d\d)\]", l)] if m]
    en = [utc(m.group(1)) for l in lines if "DP decode warmup" in l for m in [re.search(r"\[atom (\d\d:\d\d:\d\d)\]", l)] if m]
    stamps = [utc(m.group(1)) for l in lines for m in [re.search(r"\[atom (\d\d:\d\d:\d\d)\]", l)] if m]
    if not st: print(label, "no warmup start"); continue
    t0 = min(st); t1 = min(en) if en else max(stamps) + 60
    if end_bj: t1 = utc(end_bj) - 8 * 3600
    print(f"== {label}: warmup {bj(t0)} -> {bj(t1)} Beijing ({'healthy' if en else 'hung, end = last log line + 60 s'}), {t1 - t0:.0f} s")
    per = defaultdict(list)
    for ts, comm, pid, name in ev:
        e = k * ts + c
        if t0 - 5 <= e <= t1 and name == "kfd_map_memory_to_gpu_start" and comm.startswith("ATOM::DP"):
            per[comm].append(e - t0)
            if comm.startswith("ATOM::DP0") and FINE: print(f"    {label} DP0 map at +{e - t0:.2f} s ({bj(e)})")
    for comm in sorted(per):
        xs = sorted(per[comm])
        bins = defaultdict(int)
        for x in xs: bins[int(x // 20) * 20] += 1
        print(f"  {comm}: {len(xs)} maps; first {xs[0]:.1f} s, last {xs[-1]:.1f} s after warmup start; per 20 s: " +
              " ".join(f"{b}:{bins[b]}" for b in sorted(bins)))
