import json
from pathlib import Path

from sync_minutes_constructs import EntryKey, _load_json, _save_json, _update_minutes_file


def test_entry_key_prefers_segment_idx_and_source_file() -> None:
    minutes_entry = {
        "base_file": "board_minutes.json",
        "source_file": "board.json",
        "segment_idx": 2,
        "entry_idx": 10,
    }
    raw_entry = {
        "base_file": "board.json",
        "source_file": "board.json",
        "segment_idx": 2,
        "entry_idx": 99,
    }

    minutes_key = EntryKey.from_entry(minutes_entry, training=False)
    raw_key = EntryKey.from_entry(raw_entry, training=True)

    assert minutes_key == raw_key


def test_update_minutes_file_updates_flat_minutes(tmp_path: Path) -> None:
    minutes_path = tmp_path / "board_minutes.with_sims.json"
    minutes_data = {
        "minutes": [
            {
                "base_file": "board.json",
                "entry_idx": 1,
                "redundancy": 0.1,
                "importance": 0.2,
                "response_valence_triggered": False,
                "expertise": "medium",
                "focus": 0.3,
            }
        ]
    }
    _save_json(minutes_path, minutes_data)

    raw_entry = {
        "base_file": "board.json",
        "entry_idx": 1,
        "redundancy": 0.9,
        "importance": 0.8,
        "response_valence_triggered": True,
        "expertise": "high",
        "focus": 0.7,
    }
    raw_lookup = {EntryKey.from_entry(raw_entry, training=False): raw_entry}

    updates, unmatched_count, unmatched_entries = _update_minutes_file(
        minutes_path,
        raw_lookup,
        dry_run=False,
        output_dir=tmp_path,
        minutes_root=tmp_path,
        training=False,
    )

    assert updates == 5
    assert unmatched_count == 0
    assert unmatched_entries == []

    updated = _load_json(minutes_path)
    updated_entry = updated["minutes"][0]
    assert updated_entry["redundancy"] == 0.9
    assert updated_entry["importance"] == 0.8
    assert updated_entry["response_valence_triggered"] is True
    assert updated_entry["expertise"] == "high"
    assert updated_entry["focus"] == 0.7


def test_update_minutes_file_updates_segmented_annotations(tmp_path: Path) -> None:
    minutes_path = tmp_path / "annotations_minutes.with_sims.json"
    minutes_data = {
        "annotations": [
            {
                "minute_entries": [
                    {
                        "source_file": "segmented.json",
                        "segment_idx": 3,
                        "redundancy": 0.0,
                        "importance": 0.0,
                        "response_valence_triggered": False,
                        "expertise": "medium",
                        "focus": 0.0,
                    },
                    {
                        "source_file": "segmented.json",
                        "segment_idx": 4,
                        "redundancy": 0.2,
                        "importance": 0.1,
                        "response_valence_triggered": False,
                        "expertise": "low",
                        "focus": 0.1,
                    },
                ]
            }
        ]
    }
    _save_json(minutes_path, minutes_data)

    raw_entry_first = {
        "source_file": "segmented.json",
        "segment_idx": 3,
        "redundancy": 0.5,
        "importance": 0.6,
        "response_valence_triggered": True,
        "expertise": "high",
        "focus": 0.4,
    }
    raw_entry_second = {
        "source_file": "segmented.json",
        "segment_idx": 4,
        "redundancy": 0.8,
        "importance": 0.9,
        "response_valence_triggered": True,
        "expertise": "medium",
        "focus": 0.6,
    }
    raw_lookup = {
        EntryKey.from_entry(raw_entry_first, training=True): raw_entry_first,
        EntryKey.from_entry(raw_entry_second, training=True): raw_entry_second,
    }

    updates, unmatched_count, unmatched_entries = _update_minutes_file(
        minutes_path,
        raw_lookup,
        dry_run=False,
        output_dir=tmp_path,
        minutes_root=tmp_path,
        training=True,
    )

    assert updates == 10
    assert unmatched_count == 0
    assert unmatched_entries == []

    updated = _load_json(minutes_path)
    assert "minutes" not in updated
    updated_entries = updated["annotations"][0]["minute_entries"]
    assert updated_entries[0]["redundancy"] == 0.5
    assert updated_entries[0]["importance"] == 0.6
    assert updated_entries[0]["response_valence_triggered"] is True
    assert updated_entries[0]["expertise"] == "high"
    assert updated_entries[0]["focus"] == 0.4
    assert updated_entries[1]["redundancy"] == 0.8
    assert updated_entries[1]["importance"] == 0.9
    assert updated_entries[1]["response_valence_triggered"] is True
    assert updated_entries[1]["expertise"] == "medium"
    assert updated_entries[1]["focus"] == 0.6
