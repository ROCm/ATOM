# The training file

One parquet, one row a ticket. The trainer reads two columns, and both are required:

| Column | Type | Content |
|---|---|---|
| `prompt` | list of `{role: string, content: string}` | the chat messages, as plain text; the trainer applies the model's chat template |
| `reward_model.ground_truth` | **string** holding JSON: `{"owners": [...], "candidates": [...]}` | `owners`: the right teams. `candidates`: every team the prompt offers |

`ground_truth` is a JSON string inside the struct `reward_model`, not a nested struct. `extra_info` is optional for
training: `extra_info.index` (a string or an integer, unique) names a row in messages, and `eval/evaluate.py` needs it;
`extra_info.group` can keep related tickets together. Other columns are ignored.

What the trainer does with a row:

- **Rows with exactly one team in `owners` train.** Rows with several, or with an empty list, stay in the file
  and never train.
- **Do not delete or reorder rows.** A run shuffles row *numbers* with its seed, so the same rows in the same
  order give the same batches; one row less changes every batch. To withhold a row, keep its place: set `owners` to `[]` and
  put any sentence in `prompt`. Withholding a row that trained still moves the rows after it forward in the shuffled order.
- **The prompt must ask for the answer format.** The trained text after the prompt is
  `</think>{"ranking":["<team>`, so the prompt has to ask for JSON of the form `{"ranking": ["<best>", "<second>"]}`.
  For another format set `LABEL_SFT_PREFIX` and `LABEL_SFT_SUFFIX`.
- **8,192 tokens at most** for a prompt, chat template included (`policy.max_prompt_length`). A longer one stops the run
  before it loads the model, since cutting it would drop the end of the prompt.
- A team's name must start and end on token borders after the opening. The run checks every name that trains first.

A test file for `eval/evaluate.py` has the same columns, `extra_info.index` included.

## From any JSONL

`jsonl_to_parquet.py` writes this format from lines of `{"prompt", "answer", "candidates"}`. `sample_train.jsonl` holds
six made-up lines, one of them with two right answers:

```bash
python3 data/jsonl_to_parquet.py data/sample_train.jsonl train.parquet --model <model directory>
```

`--model` counts each prompt's tokens and checks the names. `python3 data/jsonl_to_parquet.py --help` lists the options.
