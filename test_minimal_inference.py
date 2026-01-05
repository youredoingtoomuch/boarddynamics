import json
from pathlib import Path

import pytest

pytest.importorskip("numpy")

import logging

import pandas as pd

import minimal_inference as mi


def test_normalize_feature_values_handles_json_and_collections():
    features = {
        "dbpedia_coverage": "{\"coverage\": 0.2}",
        "dbpedia_coverage_strict": "[0.1, 0.3]",
        "speaker_words": "{\"tokens\": [\"a\", \"b\", \"c\"]}",
    }

    normalized = mi.normalize_feature_values(features, "sample content", 0)

    assert normalized["dbpedia_coverage"] == 0.2
    assert normalized["dbpedia_coverage_strict"] == 0.2
    assert normalized["speaker_words"] == 3


def test_normalize_feature_values_counts_nested_tokens_and_dicts():
    features = {
        "dbpedia_coverage": [{"score": 0.4}, {"score": 0.6}],
        "dbpedia_coverage_strict": {"value": "0.5", "extra": 1.0},
        "speaker_words": [
            {"tokens": ["first", "second"]},
            "three words here",
            {"count": 5},
        ],
    }

    normalized = mi.normalize_feature_values(features, "", 1)

    assert normalized["dbpedia_coverage"] == 0.5
    assert normalized["dbpedia_coverage_strict"] == 0.75
    # tokens: 2 from first dict, 3 from string, 5 from count => mean of [2,3,5] = 10/3
    assert normalized["speaker_words"] == 10 / 3


def test_apply_predictions_respects_minute_insert_index(tmp_path):
    minutes_payload = {
        "annotations": [
            {
                "base_file": "sample_minutes.json",
                "minute_entries": [
                    {"minute": "First", "insert_index": 3},
                    {"minute": "Second", "insert_index": 4},
                ],
            }
        ]
    }

    minutes_path = tmp_path / "sample_minutes.json"
    minutes_path.write_text(json.dumps(minutes_payload), encoding="utf-8")

    rows, paths = mi.load_transcripts(tmp_path, minutes=True, training=True)
    assert [row["entry_index"] for row in rows] == [3, 4]

    pred_lookup = {
        ("sample_minutes", 3): {"focus": "on_topic"},
        ("sample_minutes", 4): {"focus": "sidetracked"},
    }

    mi.apply_predictions_to_files(pred_lookup, paths)

    updated = json.loads(minutes_path.read_text(encoding="utf-8"))
    updated_entries = updated["annotations"][0]["minute_entries"]
    assert updated_entries[0]["pred_focus"] == "on_topic"
    assert updated_entries[1]["pred_focus"] == "sidetracked"


def test_determine_entry_index_prefers_index_before_entry_idx():
    entry_obj = {"entry_idx": 7, "index": 3}
    ann_meta = {"entry_idx": 9, "index": 5}

    assert mi.determine_entry_index(entry_obj, ann_meta, 0) == 3

    entry_obj = {"entry_idx": 7}
    ann_meta = {"index": 5}

    assert mi.determine_entry_index(entry_obj, ann_meta, 0) == 5


def test_list_transcript_files_matches_raw_stem_hints(tmp_path):
    target = tmp_path / "transcript2revised.with_sims.json"
    target.write_text("{}", encoding="utf-8")

    other = tmp_path / "unrelated.json"
    other.write_text("{}", encoding="utf-8")

    allowed_hint = Path("generated_transcripts/raw_transcripts/transcript2revised.json")
    results = mi.list_transcript_files(
        tmp_path,
        minutes=False,
        training=True,
        allowed_files=[allowed_hint],
    )

    assert results == [target]


def test_apply_feature_fill_values_reports_missing_per_file_means(caplog):
    X = pd.DataFrame(
        {
            "feature_a": [1.0, None, None],
            "feature_b": [None, 2.0, None],
        }
    )
    file_bases = pd.Series(["known_base", "unknown_base", None])
    global_means = X.mean()
    per_file_means = {"known_base": pd.Series({"feature_a": 1.0, "feature_b": 0.5})}

    with caplog.at_level(logging.WARNING):
        filled = mi.apply_feature_fill_values(
            X,
            file_bases,
            global_means,
            per_file_means,
            construct="focus",
            context="inference",
        )

    assert "focus" in caplog.text
    assert "missing" in caplog.text.lower()
    assert filled.isna().sum().sum() == 0
    assert filled.loc[1, "feature_a"] == pytest.approx(global_means["feature_a"])


def test_load_transcripts_skips_invalid_json(tmp_path, caplog):
    valid_payload = {"transcript": [{"content": "ok"}]}
    valid_path = tmp_path / "valid.json"
    valid_path.write_text(json.dumps(valid_payload), encoding="utf-8")

    invalid_path = tmp_path / "invalid.json"
    invalid_path.write_text("{not: 'json'", encoding="utf-8")

    with caplog.at_level(logging.ERROR):
        rows, paths = mi.load_transcripts(tmp_path, skip_invalid=True)

    assert len(rows) == 1
    assert paths == [valid_path]
    assert invalid_path.name in caplog.text
