"""Compare the model's labels with labels written by a person."""
import argparse
import sys

import pandas as pd


def compare(model_path, human_path):
    """Return the matched rows and how many comments have no human label yet."""
    model = pd.read_csv(model_path)
    human = pd.read_csv(human_path)[["id", "human_label"]]
    merged = model.merge(human, on="id", how="left", validate="one_to_one")
    merged["human_label"] = merged["human_label"].astype("string").str.strip().str.lower()
    has_label = merged["human_label"].notna() & (merged["human_label"] != "")
    return merged[has_label], int((~has_label).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="comments_labeled.csv")
    parser.add_argument("--human", default="human_labels.csv")
    args = parser.parse_args()

    rows, missing = compare(args.model, args.human)
    if rows.empty:
        sys.exit(f"No human labels in {args.human} yet. Fill in the human_label column first.")

    correct = rows["sentiment"] == rows["human_label"]
    print(f"Agreement: {correct.sum()} of {len(rows)} ({correct.mean():.0%})")
    if missing:
        print(f"Not checked (no human label): {missing}")
    print()
    print(pd.crosstab(rows["human_label"], rows["sentiment"], rownames=["human"], colnames=["model"]))
    if (~correct).any():
        print("\nDisagreements:")
        for r in rows[~correct].itertuples():
            print(f"{r.id:>3}. human={r.human_label}, model={r.sentiment}: {r.comment}")


if __name__ == "__main__":
    main()
