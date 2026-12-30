# Paired accuracy and agent evaluations

Run the same tasks on two OpenAI-compatible chat servers, then compare saved
scores by task and repetition. The servers may run at different times. The
client only needs a checkout of ATOM for multimodal runs and offline reports.
The agent suites have optional dependencies in separate environments.

## Run a pair

From the checkout root, point `LEFT_URL` and `RIGHT_URL` at trusted API bases
including `/v1`. Set the two model aliases and revision labels locally. Each
revision should identify the deployed weights, server build and chat template.
Use a fresh directory outside the checkout for each experiment. Use loopback
or a secure tunnel. This client sends no API keys and ignores proxy variables.

```bash
umask 077
paired() {
    python -m atom.benchmarks.paired "$@"
}

run_pair() {
    dir=$1
    shift
    paired run "$@" --url "$LEFT_URL" --model "$LEFT_MODEL" \
        --revision "$LEFT_REV" --output "$dir/left" &&
    paired run "$@" --url "$RIGHT_URL" --model "$RIGHT_MODEL" \
        --revision "$RIGHT_REV" --output "$dir/right" &&
    paired compare "$dir/left" "$dir/right"
}

paired run multimodal --input "$MANIFEST" --dry-run
run_pair "$RUNS/sample" multimodal --input "$MANIFEST" --limit 3 --smoke
run_pair "$RUNS/full" multimodal --input "$MANIFEST" --workers 4
```

A dry run enumerates tasks and fingerprints inputs without contacting a
model. The two runs must match in task content, client code, generation
settings, concurrency and initial request (excluding the model alias).
Reported prompt token counts must match. A graded DeepSWE agent timeout
before the first reply permits a request-only check as described below.
With `--token-ids` both servers must also
return identical first-turn prompt IDs via `return_token_ids`. After a tool
call the conversations may diverge. Endpoints must provide token usage.
If an endpoint returns `reasoning` or `reasoning_content` on a tool call,
the client keeps those fields in the conversation with that endpoint only.
It does not write them to the paired evaluation rows.

Use one writer per output directory. Repeating a command skips completed
scores, including zeroes. An interrupted or failed attempt is recorded and
can be retried by resuming. Comparison rejects incomplete pairs.

`--workers` limits concurrent trials. Each run reserves HTTP thread capacity
for one request per active trial, capped by the number of unfinished trials.
Server capacity and time spent executing tools can reduce actual concurrency.
`--timeout` sets a deadline for each chat request (default 300 seconds).
Streaming progress and heartbeats do not extend it. On expiry the client
interrupts the connection and waits for the HTTP worker to finish before
reusing the slot. Cleanup can take additional time, especially during
address resolution or connection setup. A request timeout leaves the
attempt unscored. The DeepSWE task budget is separate.
`--smoke` returns a nonzero status for protocol failures. Agent smoke checks
require a tool exchange and a final reply. The verifier can score a valid
interaction zero. Use new directories for scored trials.

## Multimodal inputs

Supply a UTF-8 JSONL file with one example per line. For example, a local
manifest could contain the following synthetic entries.

```json
{"id":"shape","content":["Which shape? A. square B. circle",{"image":"shape.png"}],"metric":"choice","labels":"AB","answers":["B"]}
{"id":"clip","content":[{"image":"first.jpg"},{"image":"last.jpg"},"What changed?"],"metric":"exact","answers":["light turned on","lamp turned on"],"group":"video-1"}
{"id":"speech","content":["Transcribe.",{"audio":"sample.wav"}],"metric":"wer","answers":["good morning"],"group":"speaker-1"}
```

- Use unique IDs and media paths relative to the manifest directory. Text,
  PNG, JPEG, WebP, WAV and MP3 parts keep their order. Supply video frames
  as ordered images. Only the optional `system` string and `content` go into
  the chat messages. Use a separate manifest for each split you want scored.
- For direct answers or reasoning prompts, ask for the final answer on its
  own line. Use a single label such as `B` or `(B)` for reliable scoring.
  The last explicit declaration (for example, `Final answer: B`) takes
  precedence even if followed by a sign-off. Without a declaration, a
  standalone label can follow a list of options. Competing choices such as
  `(A) or (B)`, including across a line break, and out-of-range labels score
  zero and fail smoke.
  Exact match compares the last nonempty line
  with each listed answer after case folding and whitespace trimming. It
  preserves punctuation, markup and prefixes such as `Answer:`. Both
  metrics count length stops as incorrect.
  These are generic scorers. Use the benchmark's own evaluator for official
  results. Use `--stream` for SSE without `--token-ids`. Include final token
  usage on the finishing choice or in a later frame before `[DONE]`.
  Send a single choice, with at most one delta per frame. Any supplied
  choice index must be the integer zero.
- Word error rate (WER) is total edits divided by total reference words,
  including partial transcripts. Normalization uses Unicode NFKC, case folding
  and word extraction. Periods split decimals and abbreviations, so
  `3.14` and `U.S.` each yield two words.
- Separate reasoning fields are excluded. Exact match and WER treat
  `<think>` and `</think>` in the content as ordinary text by default.
  For endpoints that prefix content with reasoning, use `--inline-thinking`
  on both sides to remove one leading `<think>...</think>` block. An
  unclosed block leaves an empty answer. Choice parsing already filters
  inline reasoning. Multimodal replies containing tool calls are rejected.

To revisit examples truncated on either server, run each side with
`--replay ORIGINAL PEER`, giving that side's run first. Increase
`--max-tokens` and retain the other settings. Resuming a replay also checks
the original first-request identities for the selected pairs, including
token IDs when enabled. Compare the two new directories
separately. Their scores describe only the union of capped examples.

## AutomationBench

Install the [public simulator](https://github.com/zapier/AutomationBench)
in a separate Python 3.13 environment using its frozen lock file. The adapter
uses its API tool definitions, a fresh world per rollout and the simulator's
partial-credit rubric. It reports mean reward and the fraction receiving
full credit. Use a server configured for structured tool calls. This suite
selects public tasks directly and rejects `--input`. Both agent suites
accept `--turns` (default 30). Multimodal runs are single-turn.

```bash
(cd "$AUTOMATIONBENCH" && uv sync --frozen)
source "$AUTOMATIONBENCH/.venv/bin/activate"
paired run automation --dry-run
run_pair "$RUNS/tools-smoke" automation --limit 3 --smoke
run_pair "$RUNS/tools" automation --repeats 5 --temperature 0.7 --workers 4
```

Resume and comparison check the AutomationBench Python sources, JSONC API
schemas and effective API search index alongside the selected tasks and the
verifiers version. Generating the normal search cache leaves the plan unchanged.
For reproducibility the adapter was checked with AutomationBench 1.5.0.1
and verifiers 0.2.1. Repeats use consecutive seeds starting at `--seed`.
The server controls whether it honors them.

## DeepSWE

Use a trusted [DeepSWE checkout](https://github.com/datacurve-ai/deep-swe)
and a dedicated Linux Docker host with Compose and Python 3.12 or newer.
Install `datacurve-pier==0.3.1` in its own environment. The controller uses a
small chat agent with one shell tool. Model commands run through Pier inside
the task environment. Linux images need Bash, Python 3.8 or later, and
access to the process's own `/proc` child list.
Each command gets up to 60 seconds or the remaining task budget, whichever is
shorter. This includes dispatch and process startup. Run the controller
and Docker tasks on the same Linux host with the default shared monotonic
clock. The container checks the deadline again before starting Bash.
A Linux child subreaper stops the command's remaining descendants,
including detached processes, before returning the result. The shell's
exit determines completion even if a child inherits the output pipe.
A transport failure
or unconfirmed cleanup aborts the trial. Each command returns its exit status
and at most 16,000 bytes of combined stdout and stderr. The `calls`
counter includes all valid calls issued in a batch, even if the task expires
during execution. Only use reviewed tasks and images. The adapter
requires network-disabled agent and verifier configurations, separate
verification and patch collection. Keep the Docker socket and secrets out
of the task containers. Pier can write logs, configuration and patches under
the run directory. Treat the entire directory as sensitive.

```bash
paired run deepswe --input "$TASKS" --limit 3 --dry-run
run_pair "$RUNS/code-smoke" deepswe --input "$TASKS" --limit 3 --smoke
run_pair "$RUNS/history" deepswe --input "$TASKS" --limit 30 --turns 80
run_pair "$RUNS/compact" deepswe --input "$TASKS" --limit 30 --turns 80 --compact-at 16000
paired compare "$RUNS/compact/left" "$RUNS/history/left" --policy
```

`TASKS` contains one self-contained subdirectory per task without symlinks.
Keep task inputs unchanged throughout a run. The fingerprint includes
relative paths, file contents and permission bits for regular files and
directories, including empty directories. The runner checks it on
resume, before trial creation and before accepting the grade. A seeded shuffle precedes
`--limit`. By default the agent retains full history. With `--compact-at`,
the same endpoint summarizes after a tool turn whose reported input plus
output reaches the threshold. Leave room for tool results and summary
generation. Empty, truncated and tool-calling summaries preserve history.
The agent must commit its edits for collection. If the agent exhausts its
task budget, Pier still grades the patch. The run saves that score and the
partial counters as `agent_timeout`, fails smoke and skips the task on resume.
If the first reply never arrived, `missing_first_reply` flags the missing
usage. Pairing then checks the original request hash only. With `--token-ids`,
comparison rejects that pair because the token IDs cannot be verified.
Missing patches or missing grades block scoring. A verifier timeout scores
zero and fails smoke. Reports include
binary reward, fail-to-pass and pass-to-pass fractions, and the fraction
of all tests passing per task.

## Read a comparison

Scores are ratios. Differences and paired 95% percentile bootstrap
intervals are in percentage points, left minus right. Lower WER is better.
The bootstrap keeps repetitions together, resampling tasks or the supplied
`group` within each optional `stratum`. An explicit group and an ungrouped
task with the same name stay separate. Use a speaker or video ID for
correlated examples and subject for stratification. Small samples can yield
degenerate intervals. Use `--draws` to change the default 2,000 resamples.
The interval drops the same number of draws from each end of the sorted
differences, rounding 2.5% of `draws - 1` down to a whole number.

`plan.json` and `rows/` store fingerprints, settings, counters and scores.
Row names use a hash of the JSON task ID and the zero-based repetition.
To run the offline tests from the checkout root, use
`python -m pytest -q --confcutdir=tests/benchmarks tests/benchmarks/test_paired.py`.
