# GenAI data workflow

A small Python workflow that labels customer comments as positive, negative or neutral with Google's Gemini model, then compares the labels with a person's.

```
comments.csv -> check the data -> Gemini -> comments_labeled.csv -> evaluate.py
                                                 human_labels.csv ------^
```

The 20 comments are made up for this example. This is a learning project, not a production system.

## What it handles

- **Bad input:** stops if a column is missing or an id is repeated, and skips empty comments.
- **Rate limits:** waits and retries when Gemini is busy, but stops at once on permanent errors such as a bad key.
- **Interrupted runs:** saves after every comment, so a second run continues where the first stopped.
- **Unexpected replies:** anything that isn't one of the three labels is saved as `unclear`.
- **Quality:** `evaluate.py` shows agreement with human labels and lists every disagreement.

## Run it

It needs Python 3.10 or later and a free API key from [Google AI Studio](https://aistudio.google.com) (no billing needed).

```bash
bash setkey     # saves the key in your home folder, outside this repo
bash run        # labels comments.csv
```

`comments_labeled.csv` already holds a finished run. To label everything again, delete it first. To use other files:

```bash
bash run --input my_comments.csv --output my_labels.csv
```

Set `GEMINI_MODEL` to try a different model.

## Check the quality

Fill in the `human_label` column in `human_labels.csv` without looking at the model's answers, then run:

```bash
.venv/bin/python evaluate.py
```

## Tests

```bash
.venv/bin/python -m pytest -q
```

The tests use a fake Gemini client, so they need no key and no internet. GitHub runs them on every push.

## Limits

- 20 short English comments are too few to say how accurate the model is in general.
- Sarcasm and mixed opinions are not covered.
- Comments are sent to Google's API, so don't use it with personal or confidential data.
