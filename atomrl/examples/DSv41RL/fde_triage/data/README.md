# From Jira tickets to the training file

These scripts turn solved tickets into a training file: one row per ticket, the prompt holds what was known when the ticket was filed, the answer is the team that fixed it. Everything specific to a company (site address, teams, who owns which repository, tickets held out) is in one config; none of it is in the code.

## Try it on made-up tickets

No Jira and no internal data needed. Requires `pyyaml`, `pyarrow`, `numpy` and `scipy`.

```bash
cd atomrl/examples/DSv41RL/fde_triage/data
python3 example/fake_jira.py --port 8089 &
export JIRA_USER=me JIRA_TOKEN=anything
python3 fetch.py --config example/config.yaml --out /tmp/tickets
python3 build.py --config example/config.yaml --tickets /tmp/tickets --out /tmp/out
```

`build.py` ends with the counts: 10 of 14 tickets stay; a duplicate, a feature request, an open ticket and one held out for evaluation are left out. Unit tests: `pytest tests`.

## Use your own tickets

| File | Content |
|---|---|
| `config.yaml` | site address, candidate teams, ownership rules, filters, masking rules; each entry is explained in `example/config.yaml` |
| `records.jsonl` | the tickets to use: key, area of the bug, and the fix record if there is one (repository, commit, files changed) |
| `teams.txt` | one sentence per candidate team on what it covers; goes into the prompt |
| `holdout.tsv` | tickets held back and how: `skip` (never read), `reserved` (kept for evaluation), `test` (the same, and written to the test file), `unquoted` (counted for word weights only), `blank` (keeps an empty row); an unknown word stops the build and names the line |
| `logs.jsonl` | optional: error lines taken from attached logs. How to extract them is not covered here. Use only attachments that were there when the ticket was filed: the code cannot check this, and later ones give the answer away |

```bash
export JIRA_USER=<account e-mail> JIRA_TOKEN=<token>     # read access is enough
python3 fetch.py --config config.yaml --out tickets/
python3 build.py --config config.yaml --tickets tickets/ --out out/
```

`fetch.py` is for Jira Cloud. It sends GET requests only, downloads no attachments and never prints the token. Run it again after an interruption: tickets already saved are skipped. A ticket whose change history did not arrive whole counts as failed.

`build.py --no-mask` leaves names, addresses and ticket numbers in place, to compare a build word for word with an earlier one on the machine that holds the tickets. Do not share that file.

## What each step does

1. **Back to the filing time** (`filed_view.py`): title, description and environment are rolled back through the change history. Comments and attachment names stay only if the reporter added them within 24 hours and before the first sign of a fix (a link to code, a fixed status and so on). Links to code are blanked.
2. **The answer** (`owners.py`): the teams that own the files the fix changed. Without a known owner or a fix record, the team of the bug's area.
3. **Filters** (`build.py`): tickets without a fix record are dropped when they are open, rejected, not bugs or too short, and their comments are not used. Any ticket whose team is not a candidate is dropped.
4. **Duplicates and groups** (`build.py`, `prompts.py`): a ticket without a fix record that shares half of its text with an evaluation ticket, or is linked to one as a duplicate, is dropped. One with a fix record, or fixed by the same commit as an evaluation ticket, is not dropped: `summary.json` lists it, and a person decides whether to mark it `blank`. Training tickets near each other, or fixed by the same commit, form a group.
5. **Similar solved tickets** (`prompts.py`): each prompt quotes up to five of the most similar tickets, with the team that fixed them. Only tickets solved before this one was filed, and from another group, are used. The line about a very short ticket runs on into the answer form; the original models were trained that way, so it stays.
6. **Masking** (`mask.py`): credentials, names, e-mail addresses, accounts, private network addresses, machine names, serial numbers and ticket numbers become placeholders such as `[NAME]`.

## Output

- `train.parquet`: `prompt` (one user message), `reward_model.ground_truth` (a JSON string: `owners`, the accepted teams, and `candidates`), `extra_info` (row and group number).
- `test.parquet`: the test file, with the same columns; see the next section.
- `train_keys.tsv`, `test_keys.tsv`: row number to ticket. Keep them private.
- `summary.json`: how many tickets each step left out and why, and which ones a person should look at. It holds ticket numbers, and `build.py` prints it: keep both private.

Training draws rows by number. To take a ticket out later without moving the others, mark it `blank` in `holdout.tsv`: its row stays, with a fixed sentence as the prompt and no owner.

## The test file

Mark the tickets kept for evaluation as `test` in `holdout.tsv` and run `build.py` again. It then writes `test.parquet` as well:

```text
DEMO-9	test	evaluation
```

- Test tickets go through the same steps: back to the filing time, the answer, masking, the prompt.
- The similar solved tickets they quote come from training tickets only. Test tickets and what repeats them stay out of the training file (for tickets with a fix record see step 4 above).
- A test ticket without a fix record must pass the filters too (closed, a bug, long enough). One that does not is left out and listed in `summary.json`.
- Which tickets to keep is up to you. A good way is a random draw by team and difficulty, after removing tickets that have near duplicates, and no change afterwards.

`eval/evaluate.py` reads this file as it is; the numbers in its `--weights` and `--keep` files are the row numbers here.

## Limits

- **Masking misses things.** Names come from Jira accounts; machine names and unusual forms depend on the patterns in the config. Look through the file before it goes to anyone who may not read the tickets, and add what was missed.
- Tickets change. A new download will not give the same text as an old one; use the saved training file to repeat a run exactly.
- Without a fix record the answer comes from the area of the bug, which is weaker evidence.
- Another `numpy` version may swap old tickets of equal similarity.
