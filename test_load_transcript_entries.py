import json

import pytest

pytest.importorskip("numpy")

import embed


def test_importance_debug_prefers_source_minutes(monkeypatch, tmp_path):
    base_dir = tmp_path / "generated_transcripts"
    minutes_dir = base_dir / "segmented_minutes"
    simple_minutes_dir = base_dir / "simple_runs_minutes"
    output_dir = tmp_path / "generated_transcripts_with_predictions"

    minutes_dir.mkdir(parents=True)
    simple_minutes_dir.mkdir(parents=True)
    output_dir.mkdir(parents=True)

    fresh_minutes = minutes_dir / "sample_minutes.json"
    fresh_minutes.write_text(
        json.dumps({"minutes": [{"minute": "updated minute text"}]}),
        encoding="utf-8",
    )

    stale_minutes = output_dir / "sample_minutes.with_sims.json"
    stale_minutes.write_text(
        json.dumps({"minutes": [{"minute": "stale minute text"}]}),
        encoding="utf-8",
    )

    monkeypatch.setattr(embed, "INPUT_DIR", base_dir)
    monkeypatch.setattr(embed, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(embed, "MINUTES_INPUT_DIR", simple_minutes_dir)
    monkeypatch.setattr(embed, "SEGMENTED_MINUTES_DIR", minutes_dir)
    monkeypatch.setattr(embed, "TRAINING_TRANSCRIPT_DIRS", [])

    entries = embed._load_transcript_entries(
        ["sample_minutes.with_sims.json"], use_minutes=True
    )

    assert entries is not None
    assert entries[0]["minute"] == "updated minute text"
