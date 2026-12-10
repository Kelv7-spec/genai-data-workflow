"""Label customer comments as positive, negative or neutral with Gemini (free tier)."""
import os
import sys
import time

import pandas as pd
from google import genai

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
INPUT_FILE = "comments.csv"
OUTPUT_FILE = "comments_labeled.csv"
LABELS = {"positive", "negative", "neutral"}
PAUSE_SECONDS = 7  # the free tier allows only a few requests per minute

PROMPT = """Classify the customer comment as positive, negative, or neutral.
Reply with exactly one word: positive, negative, or neutral.

Examples:
Comment: I love this, it works perfectly. -> positive
Comment: It broke after two days. -> negative
Comment: The parcel arrived on Tuesday. -> neutral

Comment: {comment} ->"""


def classify(client, comment):
    for attempt in range(3):
        try:
            reply = client.models.generate_content(
                model=MODEL, contents=PROMPT.format(comment=comment)
            )
            label = (reply.text or "").strip().lower().rstrip(".")
            return label if label in LABELS else "unclear"
        except Exception as err:
            if ("503" in str(err) or "429" in str(err)) and attempt < 2:
                print("Gemini is busy or at the free-tier limit, waiting 60 seconds...")
                time.sleep(60)
            else:
                raise


def main():
    if not os.environ.get("GEMINI_API_KEY"):
        sys.exit("No API key found. Run: bash setkey")

    client = genai.Client()
    df = pd.read_csv(INPUT_FILE)
    print(f"Classifying {len(df)} comments with {MODEL}...")

    labels = []
    for i, comment in enumerate(df["comment"], start=1):
        label = classify(client, comment)
        labels.append(label)
        print(f"{i:>3}. {label:<8} {comment}")
        time.sleep(PAUSE_SECONDS)

    df["sentiment"] = labels
    df.to_csv(OUTPUT_FILE, index=False)
    print()
    print(df["sentiment"].value_counts().to_string())
    print(f"Saved {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
