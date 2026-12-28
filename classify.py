"""Label customer comments as positive, negative or neutral with Gemini (free tier)."""
import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
LABELS = {"positive", "negative", "neutral"}
PAUSE_SECONDS = 7  # the free tier allows only a few requests per minute
RETRY_SECONDS = 60
MAX_ATTEMPTS = 3

PROMPT = """Classify the customer comment as positive, negative, or neutral.
Reply with exactly one word: positive, negative, or neutral.

Examples:
Comment: I love this, it works perfectly. -> positive
Comment: It broke after two days. -> negative
Comment: The parcel arrived on Tuesday. -> neutral

Comment: {comment} ->"""


def clean_label(text):
    """Turn the model's reply into one of our labels, or 'unclear'."""
    label = (text or "").strip().lower().rstrip(".")
    return label if label in LABELS else "unclear"


def classify(client, comment):
    """Ask Gemini for one label. Retry when it is busy or rate limited."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            reply = client.models.generate_content(
                model=MODEL, contents=PROMPT.format(comment=comment)
            )
            return clean_label(reply.text)
        except Exception as err:
            temporary = "503" in str(err) or "429" in str(err)
            if not temporary or attempt == MAX_ATTEMPTS:
                raise
            print(f"Gemini is busy or at the free-tier limit, waiting {RETRY_SECONDS} seconds...")
            time.sleep(RETRY_SECONDS)


def load_comments(path):
    """Read the input file and stop early if the data is not usable."""
    df = pd.read_csv(path)
    missing = {"id", "comment"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing column(s): {', '.join(sorted(missing))}")
    if df["id"].duplicated().any():
        raise ValueError(f"{path} has duplicate ids")
    empty = df["comment"].isna() | (df["comment"].astype(str).str.strip() == "")
    if empty.any():
        print(f"Skipping {empty.sum()} empty comment(s)")
    return df[~empty]


def label_file(client, input_path, output_path):
    """Label every comment. Saves after each one, so a stopped run can continue."""
    df = load_comments(input_path)
    done = {}
    if Path(output_path).exists():
        old = pd.read_csv(output_path)
        # Reuse a label only if the comment text has not changed since.
        done = {(r.id, r.comment): r.sentiment for r in old.itertuples()}

    rows = []
    for row in df.itertuples():
        label = done.get((row.id, row.comment))
        if label is None:
            label = classify(client, row.comment)
            time.sleep(PAUSE_SECONDS)
        rows.append({"id": row.id, "comment": row.comment, "sentiment": label})
        # Keep earlier labels that are still to come, so nothing is lost if we stop here.
        seen = {(r["id"], r["comment"]) for r in rows}
        rest = [
            {"id": i, "comment": c, "sentiment": s}
            for (i, c), s in done.items()
            if (i, c) not in seen
        ]
        pd.DataFrame(rows + rest).to_csv(output_path, index=False)
        print(f"{row.id:>3}. {label:<8} {row.comment}")

    result = pd.DataFrame(rows, columns=["id", "comment", "sentiment"])
    result.to_csv(output_path, index=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="comments.csv")
    parser.add_argument("--output", default="comments_labeled.csv")
    args = parser.parse_args()

    if not os.environ.get("GEMINI_API_KEY"):
        sys.exit("No API key found. Run: bash setkey")

    from google import genai

    result = label_file(genai.Client(), args.input, args.output)
    print()
    print(result["sentiment"].value_counts().to_string())
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
