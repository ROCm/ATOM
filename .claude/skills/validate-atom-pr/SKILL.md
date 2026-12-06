# validate-atom-pr

Deterministic base-vs-head pytest comparison for one ATOM PR and one pytest target, run
by a person who decides to execute the PR's code. review-pr does not run it.

## What it does

1. Verifies identity: records `repo.base` (`git rev-parse HEAD` in `--repo` before the
   patch), echoes `repo.head` (the caller-supplied `--head-sha`, not independently
   re-derived), and `repo.patch_sha256`, so a reader can check the report is for the PR
   they are reading.
2. Claims a GPU honestly: picks an index via `torch.cuda.device_count()`, reads arch from
   `torch.cuda.get_device_properties().gcnArchName` (rocm-smi's product-name lookup is
   broken on this box — "Error when calling libdrm" — so this validator doesn't depend on
   it), and records `idleness_basis: "activity"` when `rocm-smi --showuse --json` works or
   `"unknown"` when it doesn't, rather than inventing a classification.
3. Runs `--target` once at base (before the patch), applies the patch (`merge_sim`), checks
   the target still collects at least one item at head (`test_policy` — checked *after* the
   patch, not before, so a target the PR itself adds is judged on its head state, not on a
   base where it cannot exist), runs `--target` again at head, then reverts the patch.
4. Compares base and head pass/fail and writes a `report_schema.json`-valid report with a
   verdict.

## What it deliberately does not do

- **No performance scraping.** This validator's report has no `perf` stage.
- **No independent shape grid.** `correctness_s1_grid` is permanently `"skip"` with a
  stated reason — base/head single-target comparison only.
- **No runtime route/kernel-symbol receipt.** `execution_receipt` is permanently `"skip"` —
  this validator does not instrument which kernel route actually ran.
- **No index-width scan.** `index_width_scan` is permanently `"skip"` — fetch.sh already
  runs `scan_index_width.py` separately; this does not duplicate it.

Every stage above is still present in the report, `"skip"` with a reason, never omitted —
`report_schema.json` requires all 9 stage keys so a minimal report can never overclaim by
leaving one out.

## Verdict table (the whole point)

| base   | head   | verdict    | meaning                                            |
|--------|--------|------------|-----------------------------------------------------|
| pass   | pass   | PASS       | —                                                    |
| pass   | fail   | BLOCK      | this PR introduced the failure                       |
| fail   | fail   | NEEDS_WORK | pre-existing, not this PR's fault                    |
| fail   | pass   | PASS       | the PR fixes a pre-existing failure (noted in findings) |

A target that does not exist at base at all (the PR adds it) is `base_missing`: there is no
baseline to run, so `baseline_control` is `"skip"`, and a failing new test at head is judged
BLOCK, not NEEDS_WORK — nothing "pre-exists" for a file that didn't exist.

Any stage before both runs complete (no GPU claimable, `import atom` doesn't resolve inside
`--repo`, the patch doesn't apply, or `--target` collects nothing at head) means base and
head were never both actually run: that is `INCONCLUSIVE`, a fifth state, not a sixth cell
of the table.

Exit code: `0` PASS, `2` INCONCLUSIVE, `1` otherwise (BLOCK/NEEDS_WORK). Once its
arguments are accepted, every path writes the report at `--out`, BLOCK included; a CLI
error (below) exits `2` before anything runs and writes none.

## How it gets invoked, and why it does not run itself

A person runs it, on purpose, with the CLI below. `review-pr` never does: a review builds,
tests and benchmarks nothing, and reads the runs CI or the PR made (its Validation line
names the run it read, or `NOT RUN — <reason>`).

That is a security decision, not an oversight. ROCm/ATOM is public, anyone can open a
PR, and validating one means executing its code on the box that runs it. Run it where
that is acceptable -- a disposable machine, or a PR whose author you trust -- and decide
that before each run.

## CLI

```
validate_pr.sh --repo <worktree> --patch <diff> --head-sha <sha> --target <pytest target> \
                --label <str> --out <report.json>
```

Any other argument, a missing one, a flag with no value after it, a `--repo` that is not
a git checkout or an unreadable `--patch` is a CLI error (exit 2, no report;
`tests/test_cli.py`). This validator does no route or shape-grid instrumentation:
`test_selection`'s `expected_route` and `shape_vars` say `not-derived: ...`, and its
`shape_env`, `shape_arg` and `grid` are empty strings.

## Files

- `validate_pr.sh` — the doing: git worktree ops, GPU claim, pytest invocations.
- `report_lib.py` — the reporting: pure, side-effect-free report assembly and the verdict
  table, unit-testable with no GPU/pytest/network.
- `report_schema.json` — the contract, ported from ROCm/aiter's `validate-kernel-pr` and
  trimmed to this validator's smaller scope (see its own `description` fields for exactly
  what was relaxed and why).
- `tests/` — hermetic tests (no network, no real GPU, no untracked-file dependence) for
  `report_lib.py`'s verdict table and schema validity.
