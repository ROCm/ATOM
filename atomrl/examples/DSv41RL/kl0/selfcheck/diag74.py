# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""KL=0 startup self-check verdict (host, no torch), run by selfcheck.sh after selfcheck74.py:
python3 -I diag74.py selfcheck <dir with c0..c7> <out json>
    parses every card's hipBLASLt log (HIPBLASLT_LOG_MASK=32 lines
    `-m M -n N -k K ... --a_type bf16_r ... --solution_index S`; fan3 = m 5120 k 4608, fan1 = m 2304 k 5120)
    and requires on every card: rc 0 and SELF74_MAP_DONE; every n the card ran (rows.json, main thread) logged for
    both fans; each (fan, n) one solution only (main thread and second thread agree); the set of n that select
    438570 equals HZ (runtime/slot_vjp.py's table) restricted to the n the card ran, for both fans; across cards
    the same solution for the same (fan, n); the 8 fingerprints (fp.json) equal and list >= 1 library file.
    Writes <out json> = {verdict, fp, ...} (runtime/slot_vjp.py reads it via KL_X74_FP); prints
    SELF74_OK | SELF74_FAIL <reasons>; exit 0 only if OK."""

import glob
import json
import os
import re
import sys

HZ = {
    "fan1": set(range(2497, 2561)) | set(range(4993, 5121)) | set(range(16321, 16385)),
    "fan3": set(range(673, 716)),
}
X = 438570
LINE = re.compile(
    r" -m (\d+) -n (\d+) -k (\d+) .*--a_type bf16_r .*--solution_index (\d+)"
)
FAN = {(5120, 4608): "fan3", (2304, 5120): "fan1"}


def selfcheck(d, outf):
    bad, sol_all, fps, per = [], {}, [], {}
    for c in range(8):
        cd = os.path.join(d, f"c{c}")
        rc = (
            # one-shot open, closed as the expression ends (SIM115)
            open(os.path.join(cd, "rc")).read().strip()  # noqa: SIM115
            if os.path.exists(os.path.join(cd, "rc"))
            else "missing"
        )
        drv = (
            # one-shot open, closed as the expression ends (SIM115)
            open(  # noqa: SIM115
                os.path.join(cd, "driver.log"), errors="replace"
            ).read()
            if os.path.exists(os.path.join(cd, "driver.log"))
            else ""
        )
        if rc != "rc=0" or "SELF74_MAP_DONE" not in drv:
            bad.append(f"c{c}: {rc} map_done={'SELF74_MAP_DONE' in drv}")
            continue
        # one-shot open, closed as the expression ends (SIM115)
        rows = json.load(open(os.path.join(cd, "rows.json")))  # noqa: SIM115
        fps.append(
            json.dumps(
                # one-shot open, closed as the expression ends (SIM115)
                json.load(open(os.path.join(cd, "fp.json")))["fp"],  # noqa: SIM115
                sort_keys=True,
            )
        )
        sol = {}
        nlines = 0
        for f in glob.glob(os.path.join(cd, "hipblaslt-*.log")):
            # one-shot open, closed as the expression ends (SIM115)
            for line in open(f, errors="replace"):  # noqa: SIM115
                m = LINE.search(line)
                if not m:
                    continue
                mm, n, k, s = map(int, m.groups())
                fan = FAN.get((mm, k))
                if fan is None:
                    continue
                nlines += 1
                sol.setdefault((fan, n), set()).add(s)
        ran = set(rows["main"])
        miss = {fan: sorted(n for n in ran if (fan, n) not in sol) for fan in HZ}
        multi = sorted(
            f"{fan}:{n}:{sorted(v)}" for (fan, n), v in sol.items() if len(v) > 1
        )
        xs = {
            fan: {n for (f2, n), v in sol.items() if f2 == fan and X in v} for fan in HZ
        }
        want = {fan: HZ[fan] & ran for fan in HZ}
        for fan in HZ:
            if miss[fan]:
                bad.append(
                    f"c{c}: {fan} {len(miss[fan])} rows not logged (first {miss[fan][:5]})"
                )
            if xs[fan] != want[fan]:
                extra, lack = sorted(xs[fan] - want[fan]), sorted(want[fan] - xs[fan])
                bad.append(
                    f"c{c}: {fan} 438570 rows differ from the table: extra {extra[:10]} ({len(extra)}) missing {lack[:10]} ({len(lack)})"
                )
        if multi:
            bad.append(f"c{c}: {len(multi)} (fan, n) with two solutions: {multi[:5]}")
        for key, v in sol.items():
            sol_all.setdefault(key, set()).update(v)
        per[c] = {
            "lines": nlines,
            "rows": len(ran),
            "thread_rows": len(rows["thread"]),
            "x_fan1": len(xs["fan1"]),
            "x_fan3": len(xs["fan3"]),
            "solutions": len({s for v in sol.values() for s in v}),
        }
    cross = sorted(
        f"{fan}:{n}:{sorted(v)}" for (fan, n), v in sol_all.items() if len(v) > 1
    )
    if cross:
        bad.append(
            f"{len(cross)} (fan, n) with different solutions across cards: {cross[:5]}"
        )
    covered = {fan: {n for (f2, n) in sol_all if f2 == fan} for fan in HZ}
    for fan in HZ:
        if not set(range(1, 32769)) <= covered[fan]:
            bad.append(
                f"{fan}: n 1..32768 not all covered across cards ({32768 - len(covered[fan] & set(range(1, 32769)))} missing)"
            )
    if len(set(fps)) != 1 or len(fps) != 8:
        bad.append(f"fingerprints: {len(set(fps))} distinct over {len(fps)} cards")
    elif not json.loads(fps[0]).get("files"):
        bad.append("fingerprint lists no hipBLASLt / BLAS library file")
    verdict = "SELF74_OK" if not bad else "SELF74_FAIL"
    rec = {
        "verdict": verdict,
        "bad": bad,
        "fp": json.loads(fps[0]) if fps else None,
        "per_card": per,
        "x_rows": {
            fan: sorted(n for (f2, n), v in sol_all.items() if f2 == fan and X in v)
            for fan in HZ
        },
        "solutions": len({s for v in sol_all.values() for s in v}),
    }
    # one-shot open, closed as the expression ends (SIM115)
    json.dump(
        rec, open(outf + ".partial", "w"), sort_keys=True, indent=1  # noqa: SIM115
    )
    os.replace(outf + ".partial", outf)
    print(f"SELF74 per_card {json.dumps(per, sort_keys=True)}")
    print(
        f"SELF74 438570 rows fan3 {len(rec['x_rows']['fan3'])} fan1 {len(rec['x_rows']['fan1'])}; distinct bf16 solutions {rec['solutions']}"
    )
    print(verdict if not bad else verdict + " " + "; ".join(bad))
    return not bad


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "selfcheck":
        sys.exit(0 if selfcheck(sys.argv[2], sys.argv[3]) else 1)
    else:
        sys.exit(f"unknown mode {mode}")
