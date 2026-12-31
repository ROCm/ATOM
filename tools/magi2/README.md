# Benchmark MAGI-2 on one 8-GPU host

Follow the [recipe](../../recipes/MAGI-2.md#preparing-environment) to prepare
eight MI355X GPUs, ATOM, aiter, PyAV and the released weights. Run the blocks
in order from the repository root in Bash. These tools call the pipeline
directly. Queueing, HTTP latency and cancellation need separate service tests.

## Establish BF16 repeatability

Use the same physical host, idle GPUs, weights, software and checkout for
both runs. Set `NODE` to a stable host identifier even across containers.
Keep the output directory private. It includes saved activations and media.

```bash
set -eo pipefail
: "${MAGI2_ROOT:?Set MAGI2_ROOT as described in the recipe}"
export NODE="${NODE:-$(hostname)}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
out=$(mktemp -d "$PWD/magi2.XXXXXXXX")
echo "$out"
git rev-parse HEAD > "$out/revision"
run=(torchrun --standalone --nproc-per-node 8)
"${run[@]}" tools/magi2/suite.py "$out/ref" --clips 8 2>&1 | tee "$out/ref.log"
"${run[@]}" tools/magi2/suite.py "$out/control" --ref "$out/ref" --clips 8 2>&1 | tee "$out/control.log"
python tools/magi2/judge.py "$out/ref" "$out/control" | tee "$out/judge.log"
```

The control replays saved inputs at steps 0, 5, 10 and 15. Report video
and audio errors separately, the worst of 40 isolated layers, and the text
feature error. Compare each with its own [limit](limits.json). This measures
run-to-run variation. It cannot establish agreement with another implementation.

Check coverage even when the judge passes. Both outputs should have the full
10 s clip and all eight 5 s clips with audio. A shorter suite can still pass.

```bash
python - "$out/ref" "$out/control" <<'PY'
import json, sys
from pathlib import Path

names = {p["name"] for p in json.loads(Path("tools/magi2/prompts.json").read_text())}
for folder in map(Path, sys.argv[1:]):
    data = json.loads((folder / "result.json").read_text())
    assert data["world"] == 8 and len(data["speed"]["gpu_ms"]) == 8
    assert set(data["numbers"]) == {"0", "5", "10", "15"}
    assert all(set(step) == {"video", "audio"} for step in data["numbers"].values())
    assert len(data["layers"]) == 40 and set(data["clips"]) == names
    assert data["speed"]["finite"] and all(c["finite"] for c in data["clips"].values())
    for name in names | {"full"}:
        assert (folder / f"{name}.mp4").stat().st_size > 0
PY
```

For a code change, switch to the candidate with the same test inputs,
record its revision, then repeat the control and coverage commands with
`control` replaced by `candidate`. Keep the original `ref` unchanged.
Use a fresh log for each comparison. Investigate every failure before
attributing it to a particular kernel.

## Measure 10 s latency

Run this block once per revision using a fresh output directory for each.
Each process loads the weights once. Exclude seed 41 from the statistics
to separate first-use costs from steady-state latency.

```bash
python -c 'import json; print(next(p["prompt"] for p in json.load(open("tools/magi2/prompts.json")) if p["name"] == "dog_run"))' > "$out/prompt.txt"
for trial in a b; do
  mkdir "$out/perf-$trial"
  "${run[@]}" tools/magi2/clip.py "$out/prompt.txt" 10 "$out/perf-$trial" 41 42 43 44 45 46 \
    2>&1 | tee "$out/perf-$trial.log"
done
python - "$out"/perf-{a,b}.log <<'PY'
import re, statistics, sys
from pathlib import Path

for log in map(Path, sys.argv[1:]):
    rows = re.findall(r"^seed (\d+): ([\d.]+) s,", log.read_text(), re.M)
    assert [int(seed) for seed, _ in rows] == list(range(41, 47)), log
    times = [float(t) for _, t in rows[1:]]
    print(log.name, "median (s)", statistics.median(times), "range", min(times), max(times))
PY
```

Report both medians and ranges alongside the suite's `total_s`, `step_s`
and `peak_gib`. The judge gates step time only for matching, nonempty
host IDs. It prints total time for information. Record the GPU count and
type, precision, step count, weight revision, ATOM and aiter commits,
PyTorch and ROCm versions, and any changes to warmup or memory accounting.

## Collect blind ratings

For an intentional quality tradeoff, run the following after producing
`candidate`. The lossy mode still checks text features, speed on comparable
hosts, memory and clip statistics. Step and layer errors are informational.
For a strict comparison omit `--lossy`.

```bash
python tools/magi2/judge.py "$out/ref" "$out/candidate" --lossy --blind "$out/pairs"
python tools/magi2/ratings.py template "$out/pairs/key.json" "$out/votes" --run-id B1
```

Use a new run ID and directory for each panel. Keep the key private and
unchanged. Give each of the three reviewers their own CSV, the
[prompts](prompts.json) and the left and right MP4s with sound. The combined
preview is silent. Compare visual stability, audio clarity, synchronization
and prompt adherence independently. For example, check lip motion in
`speech` and the timing of the crash in `impact`.

Enter L or R for the better side, T for a tie or NA with a reason in
`notes`. Flag severe defects in `severe_side` with L, R or BOTH, a
`timestamp_s` and notes. Collect the completed CSVs under their original
names before revealing the key.

```bash
python tools/magi2/ratings.py report "$out/pairs/key.json" "$out/votes" --run-id B1 > "$out/report.json"
```

Wins and losses are from the candidate's perspective. Each dimension
needs a strict majority across all reviewers, including NA votes.
Inspect unresolved pairs and severe defects individually. A successful
report means the ballots were complete. Quality approval remains a human decision.
