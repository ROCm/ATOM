# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3 prefill token graphs (#2904) on the GPU, end to end and
deterministic: a padded multi-request prefill replayed from a recorded token
graph against the eager prefill of the very same batches.

One engine per mode, each in its own process (the variable is read at
start-up): eager, with ``ATOM_TOKEN_GRAPH_SIZES`` empty so no prefill bucket is
recorded; replay, with the default buckets (256..3072), which the MiniMax-M3
sparse builder records by default; on the real MiniMax-M3.1 checkpoint cut to its
first ``LAYERS`` layers (a symlinked copy whose config.json says so, real weights; every M3.1 layer is a
sparse-attention layer), TP1, NVFP4 KV and index caches, prefix caching on and
``--max-num-batched-tokens 3072`` so every prefill chunk fits a recorded bucket.

The workload is fixed token ids from a seeded generator, so both modes schedule
the same batches:

* three prefixes (2560 / 3328 / 4480 tokens: whole 128-token blocks, longer than
  the 16 x 128 tokens the sparse selection keeps) are prefilled alone, so the
  prefix cache holds them;
* then 18 requests (each prefix + one of six suffixes of 5..700 tokens) are sent
  together. Their prefill packs several requests of unequal length on top of
  cached prefixes into one step, padded up to a bucket in the replay mode.

Each request generates one token, with the top-20 logprobs of that first
token, which comes straight out of the prefill forward. Every mode runs the
workload twice, each time in a fresh engine.

Checks:
* each mode reproduces itself across two fresh engines (the comparison rests
  on that): the same greedy tokens, top-20 logprobs within ``LOGPROB_ATOL``;
* the replay mode did replay prefill token graphs and the eager mode, with no
  bucket recorded, did not (counted by wrapping ``TokenGraph.replay`` in every
  engine process);
* replay vs eager, every run against every run: the same greedy token for every
  request and the top-20 logprobs within ``LOGPROB_ATOL`` (1e-3). Measured on
  MI355X (on this branch's earlier implementation behind a flag): every run
  bit-identical over the full top-20. A padded row or stale metadata leaking
  into the real rows would move them far more.

Needs gfx950 and ``ATOM_M3_TEST_MODEL`` set to a MiniMax-M3.1 checkpoint
directory (e.g. MiniMax-M3.1-Flash-Quark-MXFP4); skips otherwise.
"""

import json
import math
import os
import subprocess
import sys
import textwrap
import time

import pytest
import torch

MODEL = os.environ.get("ATOM_M3_TEST_MODEL", "")
LAYERS = 4
PREFIXES = (2560, 3328, 4480)
SUFFIXES = (5, 40, 129, 300, 511, 700)
TOP = 20
LOGPROB_ATOL = 1e-3

pytestmark = pytest.mark.skipif(
    not MODEL
    or not os.path.isdir(MODEL)
    or not torch.cuda.is_available()
    or "gfx950" not in getattr(torch.cuda.get_device_properties(0), "gcnArchName", ""),
    reason="needs gfx950 and ATOM_M3_TEST_MODEL (a MiniMax-M3.1 checkpoint)",
)

# Imported by every Python process of the engine (PYTHONPATH): counts the
# prefill token-graph replays per process into $COUNT_DIR, while the child
# measures (the file $COUNT_DIR/measuring exists: the mixed workload, not the
# prefix warming).
_SITECUSTOMIZE = textwrap.dedent("""
    import os

    def _install():
        from atom.utils import region_graph

        replay = region_graph.TokenGraph.replay
        path = os.path.join(os.environ["COUNT_DIR"], f"replays.{os.getpid()}")
        measuring = os.path.join(os.environ["COUNT_DIR"], "measuring")

        def counted(self, args=(), kwargs=None, key=None, phase=None):
            prefill = phase == "prefill" or region_graph._phase() == "prefill"
            if prefill and os.path.exists(measuring):
                with open(path, "a") as f:
                    f.write("1\\n")
            return replay(self, args, kwargs, key=key, phase=phase)

        region_graph.TokenGraph.replay = counted

    try:
        _install()
    except Exception:  # a process that cannot import atom: nothing to count
        pass
    """)


def _cut_checkpoint(dst) -> str:
    """``MODEL`` with its text config cut to ``LAYERS`` layers: every file
    symlinked, config.json rewritten (the layer count lives in ``text_config``
    on the M3.1 checkpoints, which ``--hf-overrides`` does not reach)."""
    dst.mkdir()
    # (absolute: a relative target would resolve from ``dst``)
    model = os.path.abspath(MODEL)
    for name in os.listdir(model):
        if name != "config.json":
            os.symlink(os.path.join(model, name), dst / name)
    with open(os.path.join(model, "config.json")) as f:
        config = json.load(f)
    text = config.get("text_config", config)
    text["num_hidden_layers"] = LAYERS
    for key in ("moe_layer_freq",):
        if isinstance(text.get(key), list):
            text[key] = text[key][:LAYERS]
    sparse = text.get("sparse_attention_config") or {}
    for key, value in list(sparse.items()):
        if isinstance(value, list):
            sparse[key] = value[:LAYERS]
    (dst / "config.json").write_text(json.dumps(config, indent=1))
    return str(dst)


def _first_tokens(llm, prompts, params) -> list[dict]:
    """``prompts`` added together and run to completion, each one's first
    token with its full logprob record. ``generate`` keeps only the sampled
    token's logprob; the stream callback gets the whole record (the logprob,
    its rank and the top-``TOP`` candidates), as the OpenAI server does."""
    got = {}

    def callback(i):
        def on_output(out):
            if out.logprobs and i not in got:
                got[i] = {
                    "token": out.output_tokens[0],
                    "logprobs": list(out.logprobs[0]),
                }

        return on_output

    llm.add_request(
        prompts, params, stream_callback=[callback(i) for i in range(len(prompts))]
    )
    while not llm.is_finished():
        llm.io_processor.postprocess(llm.step())
    deadline = time.monotonic() + 60
    while len(got) < len(prompts) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert len(got) == len(prompts), sorted(got)
    return [got[i] for i in range(len(prompts))]


def _child(model: str, out_path: str) -> None:
    """One engine, the workload twice; writes the first tokens' logprobs."""
    import argparse

    from atom import SamplingParams
    from atom.model_engine.arg_utils import EngineArgs

    parser = argparse.ArgumentParser()
    EngineArgs.add_cli_args(parser)
    args = parser.parse_args(
        [
            "--model", model, "--trust-remote-code", "-tp", "1",
            "--kv_cache_dtype", "nvfp4", "--index-cache-dtype", "nvfp4",
            "--block-size", "128", "--max-model-len", "8192",
            "--max-num-seqs", "32", "--max-num-batched-tokens", "3072",
            "--gpu-memory-utilization", "0.6",
        ]
    )  # fmt: skip
    llm = EngineArgs.from_cli_args(args).create_engine()
    gen = torch.Generator().manual_seed(1234)

    def ids(n):
        return torch.randint(1000, 100_000, (n,), generator=gen).tolist()

    prefixes = [ids(n) for n in PREFIXES]
    suffixes = [ids(n) for n in SUFFIXES]
    mix = [p + s for p in prefixes for s in suffixes]
    warm = SamplingParams(temperature=0, max_tokens=1)
    first = SamplingParams(temperature=0, max_tokens=1, logprobs=True, top_logprobs=TOP)
    llm.generate(prefixes, warm)
    # Count replays from here: the mixed cached-prefix workload only.
    measuring = os.path.join(os.environ["COUNT_DIR"], "measuring")
    open(measuring, "w").close()
    outputs = _first_tokens(llm, mix, first)
    os.remove(measuring)
    llm.close()
    with open(out_path, "w") as f:
        json.dump(outputs, f)


def _replays(count_dir) -> int:
    return sum(
        len(p.read_text().split())
        for p in count_dir.iterdir()
        if p.name.startswith("replays.")
    )


def _run(mode: str, tmp_path, model: str) -> tuple[list, list[int]]:
    """The workload in two fresh engines of ``mode``: (both runs' outputs, the
    prefill token-graph replays of each engine's mixed workload, prefix
    warming excluded)."""
    count_dir = tmp_path / f"count-{mode}"
    count_dir.mkdir()
    (tmp_path / "site").mkdir(exist_ok=True)
    (tmp_path / "site" / "sitecustomize.py").write_text(_SITECUSTOMIZE)
    env = dict(
        os.environ,
        ATOM_TOKEN_GRAPH_SIZES="256,512,1024,2048,3072" if mode == "replay" else "",
        COUNT_DIR=str(count_dir),
        PYTHONPATH=os.pathsep.join(
            [str(tmp_path / "site"), os.path.dirname(__file__)]
            + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
        ),
    )
    runs, replays = [], []
    for i in range(2):
        before = _replays(count_dir)
        out = tmp_path / f"{mode}-{i}.json"
        subprocess.run(
            [sys.executable, __file__, "--child", model, str(out)],
            env=env,
            check=True,
            timeout=3600,
        )
        runs.append(json.loads(out.read_text()))
        replays.append(_replays(count_dir) - before)
    return runs, replays


def _first(out):
    """(greedy token, its logprob, {token: logprob} of the top-20) of a request.
    A first-token logprob record is ``(logprob, rank, id0, value0, id1, ...)``
    (``token_logprobs.unpack_token_logprobs``). The record must be complete
    (all ``TOP`` candidates) and finite: a NaN would otherwise compare as no
    gap at all."""
    rec = out["logprobs"]
    assert isinstance(rec, (list, tuple)) and len(rec) == 2 + 2 * TOP, rec
    top = {int(rec[i]): float(rec[i + 1]) for i in range(2, len(rec), 2)}
    values = [float(rec[0]), *top.values()]
    assert len(top) == TOP and all(math.isfinite(v) for v in values), rec
    return out["token"], float(rec[0]), top


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("m3_token_graph")
    model = _cut_checkpoint(tmp / "checkpoint")
    return {mode: _run(mode, tmp, model) for mode in ("eager", "replay")}


def _worst(a_runs, b_runs):
    """Greedy-token mismatches and the largest logprob gap, over every pairing
    of a run of ``a_runs`` with one of ``b_runs``.

    Every top-20 candidate is compared. One in both records: the gap between
    its two logprobs. One in only one record (the top-20 membership moved): it
    may only be a near-tie at the cutoff, so the gap is how far it sits above
    the other record's 20th logprob (0 if below it)."""
    mismatches, worst = [], 0.0
    for a in a_runs:
        for b in b_runs:
            assert len(a) == len(b) == len(PREFIXES) * len(SUFFIXES)
            for r, (x, y) in enumerate(zip(a, b)):
                tx, lx, topx = _first(x)
                ty, ly, topy = _first(y)
                if tx != ty:
                    mismatches.append((r, tx, ty))
                worst = max(worst, abs(lx - ly))
                for token in topx.keys() | topy.keys():
                    if token in topx and token in topy:
                        gap = abs(topx[token] - topy[token])
                    elif token in topx:
                        gap = max(0.0, topx[token] - min(topy.values()))
                    else:
                        gap = max(0.0, topy[token] - min(topx.values()))
                    worst = max(worst, gap)
    return mismatches, worst


def test_each_mode_reproduces_itself(runs):
    for mode, (rounds, _) in runs.items():
        mismatches, worst = _worst(rounds[:1], rounds[1:])
        print(f"{mode} vs {mode}: max |dlogprob| {worst:.3g}")
        assert not mismatches, (mode, mismatches)
        assert worst <= LOGPROB_ATOL, mode


def test_only_the_recorded_buckets_replay(runs):
    """Eager replays nothing; with buckets recorded, each engine replays during
    the mixed multi-request cached-prefix workload itself (not only while
    warming the prefixes), so eager vs replay compares a replayed run."""
    assert runs["eager"][1] == [0, 0]
    assert all(n > 0 for n in runs["replay"][1]), runs["replay"][1]


def test_replay_matches_eager(runs):
    mismatches, worst = _worst(runs["eager"][0], runs["replay"][0])
    print(f"eager vs replay: max |dlogprob| over the top-{TOP}: {worst:.3g}")
    assert not mismatches, mismatches
    assert worst <= LOGPROB_ATOL


if __name__ == "__main__" and sys.argv[1:2] == ["--child"]:
    _child(sys.argv[2], sys.argv[3])
