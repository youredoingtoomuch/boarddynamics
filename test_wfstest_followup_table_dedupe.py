import json

import pytest

from wfstest_followup_table import (
    iter_unique_followups,
    label_followups_by_quintile,
    write_pair_table_json,
    write_table_json,
)


def test_skips_nonconsecutive_duplicates_per_file():
    predictions = [
        {
            "file": "a.json",
            "followup_passages": [
                {"sentiment_score": -0.5, "followup_content": "first"},
                {"sentiment_score": -0.4, "followup_content": "first"},
            ],
        },
        {
            "file": "a.json",
            "followup_passages": [
                {"sentiment_score": -0.3, "followup_content": "second"},
                {"sentiment_score": -0.2, "followup_content": "first"},
            ],
        },
    ]

    rows = list(iter_unique_followups(predictions))

    assert rows == [(-0.5, "first"), (-0.3, "second")]


def test_resets_deduplication_between_files():
    predictions = [
        {
            "file": "a.json",
            "followup_passages": [
                {"sentiment_score": -0.5, "followup_content": "shared"},
            ],
        },
        {
            "file": "b.json",
            "followup_passages": [
                {"sentiment_score": -0.1, "followup_content": "shared"},
            ],
        },
    ]

    rows = list(iter_unique_followups(predictions))

    assert rows == [(-0.5, "shared"), (-0.1, "shared")]


def test_labels_followups_by_quintile():
    rows = [
        (-1.0, "very negative"),
        (-0.5, "negative"),
        (0.0, "neutral"),
        (0.5, "positive"),
        (1.0, "very positive"),
    ]

    labeled_rows = label_followups_by_quintile(rows)

    assert [label for label, _ in labeled_rows] == [
        "Very negative",
        "Negative",
        "Neutral",
        "Positive",
        "Very positive",
    ]


def test_writes_followup_json(tmp_path):
    rows = [(None, "no label\tneeds cleanup"), ("Neutral", "clean content")]

    output_path = tmp_path / "followups.json"
    count = write_table_json(rows, output_path)

    assert count == 2
    payload = json.loads(output_path.read_text())
    assert payload == [
        {"sentiment_label": "", "followup_content": "no label needs cleanup"},
        {"sentiment_label": "Neutral", "followup_content": "clean content"},
    ]


def test_writes_pairs_json(tmp_path):
    rows = [("target\twith tab", "followup\nwith newline", "High")]

    output_path = tmp_path / "pairs.json"
    count = write_pair_table_json(rows, output_path)

    assert count == 1
    payload = json.loads(output_path.read_text())
    assert payload == [
        {
            "target_passage": "target with tab",
            "followup_content": "followup with newline",
            "addressed_probability": "High",
        }
    ]
