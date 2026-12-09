# Prompt templates

Placeholders: `{{PR}}` `{{WORK}}` `{{SKILL}}` `{{PROJ}}`, `{{FINDER}}` the directory the
prompt is rendered for, and `{{VOTER}}` its name (SKILL.md Step 0, Step 7.7):

- `finder.md` -- a finder, `render.sh finder <WORK>/finder-<x>`: a fresh agent that runs
  Steps 1–7.6a and writes `card.json`, `steps.json` and `findings.jsonl` in its directory.
  `{{WORK}}` is the run.
- `refuter.md` -- the Step 7.7 reader, `render.sh refuter <WORK>/seats/reader-<k>`: a
  fresh agent in its own seat, writes `ballot.jsonl` there. `{{WORK}}` is its seat.

Each points the agent at SKILL.md rather than restating it, so the standard has one copy.
