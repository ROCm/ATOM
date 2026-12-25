# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""T+F arm, third run (TF3, report only): its report next to the n=2 answer read from TF1 + TF2 (pre-registered before
the third run's data; unchanged in logic). rep_tf.py is imported unchanged; every number and class comes from its functions.

  python3 -I rep_tf3.py report <TF3 log> <variant p1|p2>                 GATE / VALID / ENT / CLASS / .. as rep_tf.py report
  python3 -I rep_tf3.py side <TF1 log> <TF2 log> <TF3 log> <variant>      n=2 MERGE / ANSWER from TF1 + TF2 exactly as
                                                                           `rep_tf.py judge`, then `THIRD TF3 ..`
  python3 -I rep_tf3.py selftest

The answer is the n=2 reading of TF1 + TF2 (READ-TF §3 / §4, unchanged); TF3 is report-only. THIRD says
whether TF3's key (READ-TF §3: STABLE / RISING_S / HIGH / DELAYED_100 / PARTIAL_100 / COLLAPSE_100, or INVALID / INCOMPLETE)
equals the key both TF1 and TF2 share; it never changes MERGE or ANSWER and never stands in for a missing / invalid TF1 / TF2.
"""

import importlib.util
import sys
from pathlib import Path

TF = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("rept", TF / "rep_tf.py")
rt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rt)


def key(cls, flags):
    """READ-TF §3's per-run key (the same mapping as rep-tf.py merge())."""
    if cls != "NO_COLLAPSE_100":
        return cls
    return (
        "STABLE"
        if "STABLE" in flags
        else ("RISING_S" if "RISING_S" in flags else "HIGH")
    )


def third(k2, k3):
    """THIRD verdict: n=2 keys (TF1, TF2) and TF3's key -> consistent | inconsistent | n/a (with why)."""
    a, b = k2
    if "INCOMPLETE" in (a, b):
        return "n/a (no n=2 answer; TF3 does not stand in)"
    if k3 == "INCOMPLETE":
        return "n/a (TF3 INVALID / INCOMPLETE: numbers only)"
    if a != b:
        return f"n/a (TF1 / TF2 differ: {a} / {b}; TF3 is {k3}, reported only)"
    return (
        "consistent (n=3 same key)"
        if k3 == a
        else f"inconsistent (TF3 {k3} vs TF1 / TF2 {a})"
    )


def run_side(p42, p43, p87, var, out=print):
    ks = []
    for p, nd in ((p42, "TF1"), (p43, "TF2")):
        # unpacked for the record, unused (RUF059)
        cls, fl, E, S, valid = rt.report(nd, rt.load(p), out=out)  # noqa: RUF059
        ks.append(((cls if valid else "INCOMPLETE"), fl))
    m = rt.merge(*ks)
    out(f"MERGE {m[0]}")
    out(f"ANSWER {m[1]}: {rt.ANSWER[m[1]]}")
    cls, fl, _E, _S, valid = rt.report("TF3", rt.load(p87), out=out)
    k3 = key(cls, fl) if valid and cls != "INCOMPLETE" else "INCOMPLETE"
    t = third(
        (
            key(*ks[0]) if ks[0][0] != "INCOMPLETE" else "INCOMPLETE",
            key(*ks[1]) if ks[1][0] != "INCOMPLETE" else "INCOMPLETE",
        ),
        k3,
    )
    out(f"THIRD TF3 key={k3} {t} (report-only; ANSWER above is unchanged)")
    return m, k3, t


def selftest():
    T87 = (rt.D / "T2.log", rt.D / "T2-cont.log")
    T42 = (rt.D / "T1.log", rt.D / "T1-cont.log")
    K = rt.D / "k100-1.log"
    ok = tot = 0

    def chk(name, cond, msg):
        nonlocal ok, tot
        tot += 1
        ok += bool(cond)
        print(f"{'PASS' if cond else 'FAIL'} {name}: {msg}")

    for (c, f), want in (
        (("NO_COLLAPSE_100", ["STABLE"]), "STABLE"),
        (("NO_COLLAPSE_100", ["RISING_S"]), "RISING_S"),
        (("NO_COLLAPSE_100", ["HIGH"]), "HIGH"),
        (("COLLAPSE_100", []), "COLLAPSE_100"),
        (("DELAYED_100", ["HIGH"]), "DELAYED_100"),
    ):
        chk(f"key {c}{f}", key(c, f) == want, key(c, f))
    for k2, k3, want in (
        (("STABLE", "STABLE"), "STABLE", "consistent"),
        (("STABLE", "STABLE"), "RISING_S", "inconsistent"),
        (("RISING_S", "RISING_S"), "HIGH", "inconsistent"),
        (("INCOMPLETE", "STABLE"), "STABLE", "n/a (no n=2"),
        (("STABLE", "STABLE"), "INCOMPLETE", "n/a (TF3 INVALID"),
        (("STABLE", "RISING_S"), "STABLE", "n/a (TF1 / TF2 differ"),
    ):
        chk(f"third {k2} + {k3}", third(k2, k3).startswith(want), third(k2, k3))
    # whole path on real files (shape check; none of them is a valid T+F run, so the gates fail and the keys are INCOMPLETE)
    sink = []
    rt_load = rt.load
    m, k3, t = run_side(T42[0], T87[0], K, "p2", out=sink.append)
    chk(
        "side on real files (all INVALID as T+F)",
        m[1] == "INCOMPLETE" and k3 == "INCOMPLETE" and t.startswith("n/a (no n=2"),
        f"{m[1]} {k3} {t}",
    )
    # synthetic valid runs: T1+x / T2+x / k100-1 with the ratio zeroed and IS faked where missing -> keys from real entropies
    import copy

    def valid(*paths):
        d = copy.deepcopy(rt_load(*paths))
        for kv in d["steps"].values():
            kv["actor/ppo_kl"] = 0.0
            kv["ppo_kl"] = 0.0
            kv["pg_clipfrac"] = 0.0
            kv.setdefault("rollout_corr/rollout_is_mean", 0.9997)
            if kv.get("mismatch/frac_abs_gt_0.1", 0) <= 0:
                kv["mismatch/frac_abs_gt_0.1"] = 0.14
        d["segs"] = [{"name": "TFx", "exit": "exit=0"}]
        return d

    vT42, vT87, vK = valid(*T42), valid(*T87), valid(K)
    orig = rt.load
    try:
        for (a, b, c), wm, wt in (
            (
                (vT42, vT87, vK),
                "NO_LIKE_T",
                "inconsistent (TF3 STABLE vs TF1 / TF2 RISING_S)",
            ),
            ((vT42, vT87, vT87), "NO_LIKE_T", "consistent"),
            (
                (vK, vK, vT42),
                "YES_LIKE_K100",
                "inconsistent (TF3 RISING_S vs TF1 / TF2 STABLE)",
            ),
        ):
            fake = {"x": a, "y": b, "z": c}
            rt.load = lambda *p, _f=fake: _f[p[0]] if p[0] in _f else orig(*p)
            sink = []
            m, k3, t = run_side("x", "y", "z", "p2", out=sink.append)
            chk(
                f"side synthetic -> {wm} / {wt}",
                m[1] == wm and t.startswith(wt),
                f"{m[1]} | {t} | {[l for l in sink if l.startswith('GATE')]}",
            )
    finally:
        rt.load = orig
    print(f"SELFTEST {ok}/{tot} {'PASS' if ok == tot else 'FAIL'}")
    return ok == tot


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["selftest"]:
        sys.exit(0 if selftest() else 1)
    if a and a[0] == "report" and len(a) == 3:
        assert a[2] in ("p1", "p2"), a
        print(f"# rep_tf3.py report variant={a[2]} run=TF3 {Path(a[1]).name}")
        rt.report("TF3", rt.load(a[1]))
    elif a and a[0] == "side" and len(a) == 5:
        assert a[4] in ("p1", "p2"), a
        run_side(a[1], a[2], a[3], a[4])
    else:
        print(__doc__)
        sys.exit(2)
