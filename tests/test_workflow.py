"""Tests use a fake client, so they need no API key and no network."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import classify as app
import evaluate


class FakeClient:
    """Stands in for Gemini. Replies are given in order; exceptions are raised."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = 0
        self.models = self

    def generate_content(self, model, contents):
        self.calls += 1
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(text=reply)


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(app.time, "sleep", lambda seconds: None)


def write(path, text):
    path.write_text(text)
    return path


@pytest.mark.parametrize(
    "reply, expected",
    [("Positive.", "positive"), (" neutral\n", "neutral"), ("not sure", "unclear"), (None, "unclear")],
)
def test_clean_label(reply, expected):
    assert app.clean_label(reply) == expected


def test_retries_when_rate_limited():
    client = FakeClient(RuntimeError("429 too many requests"), "negative")
    assert app.classify(client, "Late again") == "negative"
    assert client.calls == 2


def test_does_not_retry_permanent_errors():
    client = FakeClient(RuntimeError("400 bad key"))
    with pytest.raises(RuntimeError):
        app.classify(client, "Hello")
    assert client.calls == 1


def test_rejects_missing_column(tmp_path):
    with pytest.raises(ValueError, match="comment"):
        app.load_comments(write(tmp_path / "in.csv", "id,text\n1,hi\n"))


def test_rejects_duplicate_ids(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        app.load_comments(write(tmp_path / "in.csv", "id,comment\n1,a\n1,b\n"))


def test_stopped_run_continues_without_repeating_work(tmp_path):
    source = write(tmp_path / "in.csv", "id,comment\n1,Good\n2,Bad\n3,\n")
    output = tmp_path / "out.csv"
    with pytest.raises(RuntimeError):
        app.label_file(FakeClient("positive", RuntimeError("400 stop")), source, output)

    second = FakeClient("negative")
    result = app.label_file(second, source, output)
    assert second.calls == 1
    assert list(result["sentiment"]) == ["positive", "negative"]


def test_changed_comment_is_labelled_again(tmp_path):
    source = write(tmp_path / "in.csv", "id,comment\n1,Now it is bad\n")
    output = write(tmp_path / "out.csv", "id,comment,sentiment\n1,It was good,positive\n")
    result = app.label_file(FakeClient("negative"), source, output)
    assert list(result["sentiment"]) == ["negative"]


def test_evaluation_counts_only_labelled_rows(tmp_path):
    model = write(tmp_path / "m.csv", "id,comment,sentiment\n1,a,positive\n2,b,neutral\n3,c,neutral\n")
    human = write(tmp_path / "h.csv", "id,comment,human_label\n1,a,Positive\n2,b,negative\n3,c,\n")
    rows, missing = evaluate.compare(model, human)
    assert missing == 1
    assert (rows["sentiment"] == rows["human_label"]).tolist() == [True, False]


def test_blank_human_file_is_handled():
    rows, missing = evaluate.compare(
        Path(__file__).parents[1] / "comments_labeled.csv",
        Path(__file__).parents[1] / "human_labels.csv",
    )
    assert len(rows) + missing == 20
