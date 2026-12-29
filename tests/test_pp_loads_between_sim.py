# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_PP_HEAD_LOADS_BETWEEN and ATOM_STORE_LOAD_SIDE_STREAM end to end on a
virtual-time pipeline head (`pp_loads_sim`): the real scheduler, head step and
`LoadsBetween`, a runner, a transport and a tier of doubles. Synthetic traces:
every request is prefilled once, every load ends once on every stage, nothing is
left in the pool, no unpack overlaps a pass on a block both use, and each
finished request's save leaves once, after its last pass.

Not here: a failed load. The tier double does not keep the connector's
failed-load bookkeeping, so its fallback to a prefill cannot be judged on it."""

import random

import pytest
from pp_loads_sim import ReqSpec, check_invariants, run_trace

MODES = {
    "off": {"between": False, "side_stream": False},
    "A": {"between": False, "side_stream": True},
    "B": {"between": True, "side_stream": False},
    "AB": {"between": True, "side_stream": True},
}


def _mixed(seed, n=80, rate=15.0, fail=0.0, abort=0.0, same_prefix=0.0):
    rng = random.Random(seed)
    specs, t = [], 0.0
    for _ in range(n):
        t += rng.expovariate(rate)
        prompt = rng.choice([200, 1500, 6000, 20000])
        hit = int(prompt * rng.choice([0.0, 0.6, 0.95]))
        spec = ReqSpec(
            t,
            prompt,
            hit,
            lookup_s=rng.choice([0.0005, 0.01, 0.3]),  # some answer late
            load_s=rng.choice([0.001, 0.05, 0.5]),
            fail=rng.random() < fail,
            first_token=1 if rng.random() < same_prefix else 0,
        )
        if rng.random() < abort:
            spec.abort_at = t + rng.choice([0.001, 0.02, 0.1, 0.4])
        specs.append(spec)
    return specs


SCENARIOS = {
    "mixed": {"specs": lambda: _mixed(1)},
    "aborts_mid_load": {"specs": lambda: _mixed(3, abort=0.3)},
    "same_prefix": {
        "specs": lambda: _mixed(4, same_prefix=0.7),
        "prefix_caching": True,
    },
    "full_pool": {"specs": lambda: _mixed(5, rate=40.0), "blocks": 2600},
    "loads_at_pass_edges": {
        # a pass costs 30 ms + 20 us a token: loads that take exactly that
        "specs": lambda: [
            ReqSpec(0.001 * i, 1500, 1408, lookup_s=0.0, load_s=0.03 + 2e-5 * 1500)
            for i in range(40)
        ]
    },
    "lead2": {"specs": lambda: _mixed(6), "lead": 2},
}


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_invariants(monkeypatch, scenario, mode):
    kw = dict(SCENARIOS[scenario])
    specs = kw.pop("specs")()
    res = run_trace(monkeypatch, specs, **MODES[mode], **kw)
    errs = check_invariants(res, side_stream=MODES[mode]["side_stream"])
    delays = sorted(res.first_pass_delay().values())
    stale = [launch - made for made, launch in res.pipe.made_up]
    print(
        f"\n{scenario}/{mode}: passes={len(res.pipe.passes)} loads={len(res.pipe.loads)} "
        f"end={res.end_t:.2f}s first-pass p50={delays[len(delays) // 2]:.3f} "
        f"p90={delays[int(len(delays) * 0.9)]:.3f} made-up-to-launch max={max(stale):.3f} "
        f"waits-in-forward={res.pipe.forward_waits:.3f}s errors={len(errs)}"
    )
    assert not errs, "\n".join(errs[:10])
