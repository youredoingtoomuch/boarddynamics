import copy
import json
from collections import Counter
from pathlib import Path

from generate_training_data import (
    _annotation_entry,
    _annotations_iter,
    _augment_with_base_context,
    _build_merged_lookup,
    _infer_minutes_mode,
    _inject_requested_labels,
    _likely_label_text,
    _iter_prediction_files,
    _prediction_blocks_iter,
    _resolve_agenda_items,
    build_training_transcript,
    generate_examples_for_entry,
)


def test_minutes_context_uses_insert_index_for_positioning():
    block = {
        "insert_index": 10,
        "context_minutes": [
            {"minute": "after 1", "insert_index": 11},
            {"minute": "after 2", "insert_index": 12},
            {"minute": "after 3", "insert_index": 13},
        ],
    }
    entry = {
        "minute": "target",
        "insert_index": 10,
        "importance": "high",
        "response_valence_triggered": "neutral",
    }

    transcript, target_idx, positions = build_training_transcript(
        block, entry, 0, minutes=True
    )

    assert positions == [10, 11, 12, 13]
    assert target_idx == 0
    assert [row["minute"] for row in transcript] == [
        "target",
        "after 1",
        "after 2",
        "after 3",
    ]

    skip_log: list[str] = []
    skip_counter: Counter[str] = Counter()
    examples = generate_examples_for_entry(
        transcript,
        [],
        target_idx,
        "sample.json",
        entry_index=10,
        skip_log=skip_log,
        skip_counter=skip_counter,
        training_mode=True,
    )

    outputs = {example["output"] for example in examples}
    assert "high" in outputs
    assert "neutral" in outputs


def test_iter_prediction_files_accepts_base_and_with_sims_names(tmp_path):
    preds_dir = tmp_path / "preds"
    preds_dir.mkdir()

    with_sims = preds_dir / "transcript2revised.with_sims.json"
    other = preds_dir / "other.with_sims.json"
    with_sims.write_text("{}")
    other.write_text("{}")

    files = _iter_prediction_files(preds_dir, ["transcript2revised.json"])
    assert files == [with_sims]

    files = _iter_prediction_files(preds_dir, [str(with_sims.resolve())])
    assert files == [with_sims]


def test_prediction_blocks_iter_handles_embed_merged2_payload():
    payload = {
        "text_field": "content",
        "transcript": [
            {
                "type": "target",
                "index": 5,
                "speaker": "A",
                "content": "example target",
                "base_file": "board_1_simple_20251123-064426_000.json",
            }
        ],
    }

    blocks = list(_prediction_blocks_iter(payload))
    assert len(blocks) == 1
    idx, block, group_id = blocks[0]
    assert idx == 5
    assert group_id == 0
    assert block["content"] == "example target"


def test_prediction_blocks_iter_skips_non_targets_in_merged_payloads():
    payload = {
        "transcript": [
            {"type": "base", "index": 0, "content": "base"},
            {"type": "target", "original_index": 7, "content": "keep me"},
            {"type": "followup", "index": 8, "content": "ignore me"},
        ]
    }

    blocks = list(_prediction_blocks_iter(payload))

    assert len(blocks) == 1
    idx, block, group_id = blocks[0]
    assert idx == 7
    assert group_id == 1
    assert block["content"] == "keep me"


def test_infer_minutes_mode_prefers_text_field_over_filename():
    payload = {"text_field": "minute"}
    assert _infer_minutes_mode(payload, Path("board_1.with_sims.json"), False)

    payload_text_transcript = {"text_field": "content"}
    assert not _infer_minutes_mode(payload_text_transcript, Path("board_1_minutes"), True)


def test_minutes_requested_response_valence_is_emitted():
    block = {
        "minute_entry": {
            "minute": "target valence sample",
            "speaker": "A",
            "insert_index": 0,
            "importance": "medium",
        },
        "context_minutes": [
            {"minute": "c1", "speaker": "B", "insert_index": 1},
            {"minute": "c2", "speaker": "C", "insert_index": 2},
            {"minute": "c3", "speaker": "D", "insert_index": 3},
        ],
        "requested_response_valence": "popular",
    }
    entry = block["minute_entry"]

    patched_entry = _inject_requested_labels(entry, block)

    transcript, target_idx, positions = build_training_transcript(
        block, patched_entry, 0, minutes=True
    )

    assert positions == [0, 1, 2, 3]

    skip_log: list[str] = []
    skip_counter: Counter[str] = Counter()
    examples = generate_examples_for_entry(
        transcript,
        [],
        target_idx,
        "sample_minutes.json",
        entry_index=0,
        skip_log=skip_log,
        skip_counter=skip_counter,
        annotation_file="ann.json",
        training_mode=True,
    )

    outputs = {example["output"] for example in examples}
    assert "medium" in outputs
    assert "popular" in outputs


def test_minutes_labels_prefer_minute_entry_values():
    payload = json.loads(
        Path(
            "generated_transcripts_with_predictions/"
            "annotations_20251123-155655_minutes.with_sims.json"
        ).read_text()
    )

    base_minutes = payload.get("annotations") or payload.get("minutes") or []
    assert base_minutes, "Expected minutes payload to include entries"

    minutes_entry = copy.deepcopy(base_minutes[0])
    insert_index = minutes_entry.get("insert_index", minutes_entry.get("index", 0))

    block = {
        "minute_entry": minutes_entry,
        "context_minutes": [],
        "insert_index": insert_index,
        "agenda_items": payload.get("agenda_items", []),
    }

    minute_entry = block["minute_entry"]
    minute_entry.update(
        {
            "pred_redundancy": "incremental",
            "pred_focus": "on_topic",
            "pred_response_valence_triggered": "popular",
            "importance_gt": 2,
            "expertise_gt": 2,
        }
    )

    entry = {
        "minute": minute_entry.get("minute"),
        "speaker": minute_entry.get("speaker"),
        "insert_index": insert_index,
    }

    block.setdefault("context_minutes", []).extend(
        [
            {
                "minute": "backward c",
                "speaker": "Z",
                "insert_index": insert_index - 1,
            },
            {
                "minute": "backward b",
                "speaker": "Y",
                "insert_index": insert_index - 2,
            },
            {
                "minute": "backward a",
                "speaker": "X",
                "insert_index": insert_index - 3,
            },
            {
                "minute": "forward a",
                "speaker": "X",
                "insert_index": insert_index + 1,
            },
            {
                "minute": "forward b",
                "speaker": "Y",
                "insert_index": insert_index + 2,
            },
            {
                "minute": "forward c",
                "speaker": "Z",
                "insert_index": insert_index + 3,
            },
        ]
    )

    patched_entry = _inject_requested_labels(entry, block)

    transcript, target_idx, _ = build_training_transcript(
        block, patched_entry, block.get("insert_index"), minutes=True
    )

    skip_log: list[str] = []
    skip_counter: Counter[str] = Counter()
    examples = generate_examples_for_entry(
        transcript,
        block.get("agenda_items", []),
        target_idx,
        "annotations_20251123-155655_minutes.with_sims.json",
        entry_index=patched_entry.get("insert_index"),
        skip_log=skip_log,
        skip_counter=skip_counter,
        minutes=True,
    )

    outputs = {example["output"] for example in examples}
    assert {"incremental", "on_topic", "high", "popular"} <= outputs


def test_training_mode_backfills_forward_context_from_base_entries():
    block = {
        "minute_entry": {
            "minute": "target", 
            "speaker": "A", 
            "insert_index": 4,
            "importance": "high",
            "expertise": "reasonable",
            "response_valence_triggered": "popular",
            "redundancy": "incremental",
            "focus": "on_topic",
            "topics_discussed": ["Talent and Culture"],
            "agenda_item": "Agenda X",
        },
        "context_minutes": [
            {"minute": "c_prev1", "speaker": "B", "insert_index": 3},
            {"minute": "c_prev2", "speaker": "C", "insert_index": 2},
        ],
        "agenda_items": ["Agenda X"],
    }

    entry = block["minute_entry"]

    transcript, target_idx, positions = build_training_transcript(
        block, entry, entry_idx=4, minutes=True
    )

    base_entries = [
        {"minute": f"base_{i}", "speaker": "S"} for i in range(8)
    ]

    transcript, positions, target_idx = _augment_with_base_context(
        transcript, positions, base_entries, target_idx, minutes=True
    )

    skip_log: list[str] = []
    skip_counter: Counter[str] = Counter()
    examples = generate_examples_for_entry(
        transcript,
        block.get("agenda_items", []),
        target_idx,
        "sample_minutes.json",
        entry_index=4,
        skip_log=skip_log,
        skip_counter=skip_counter,
        annotation_file="ann.json",
        training_mode=True,
    )

    assert skip_log == []
    labels = {ex["output"] for ex in examples}
    assert labels == {
        "high",
        "popular",
        "incremental",
        "on_topic",
        "reasonable",
        "Talent and Culture",
    }


def test_predicted_labels_are_ignored_when_annotations_absent():
    transcript = [
        {"content": f"ctx {i}"} for i in range(3)
    ] + [
        {
            "content": "target",
            "pred_importance": "medium",
            "pred_response_valence_triggered": "popular",
            "pred_redundancy": "incremental",
            "pred_focus": "callback",
            "pred_expertise": "reasonable",
        }
    ] + [
        {"content": f"forward {i}"} for i in range(3)
    ]

    target_idx = 3
    skip_log: list[str] = []
    skip_counter: Counter[str] = Counter()

    examples = generate_examples_for_entry(
        transcript,
        [],
        target_idx,
        "pred_sample.json",
        entry_index=target_idx,
        skip_log=skip_log,
        skip_counter=skip_counter,
    )

    outputs = {example["output"] for example in examples}
    assert outputs == set()
    assert skip_counter == Counter({"missing label value": 6})


def test_likely_label_text_reads_nested_prediction_dict():
    entry = {"dict_redundancy": {"pred_redundancy": 2}}
    lookup = {"redundancy": {"incremental": ["incremental"]}}

    hint, reason = _likely_label_text("redundancy", entry, lookup)

    assert reason is None
    assert hint == "incremental"


def test_inject_requested_labels_merges_predictions_for_standard_runs():
    entry = {"content": "target"}
    block = {
        "entry": {"content": "target", "pred_redundancy": "incremental"},
        "pred_focus": "sidetracked",
    }

    patched_entry = _inject_requested_labels(entry, block, include_predictions=True)

    assert patched_entry["pred_redundancy"] == "incremental"
    assert patched_entry["pred_focus"] == "sidetracked"


def test_dict_encoded_gt_labels_are_normalized():
    transcript = [
        {"content": f"ctx {i}"} for i in range(3)
    ] + [
        {
            "content": "target",
            "dict_expertise": {"expertise_gt": 1},
        }
    ] + [
        {"content": f"forward {i}"} for i in range(3)
    ]

    target_idx = 3
    skip_log: list[str] = []
    skip_counter: Counter[str] = Counter()

    examples = generate_examples_for_entry(
        transcript,
        [],
        target_idx,
        "dict_sample.json",
        entry_index=target_idx,
        skip_log=skip_log,
        skip_counter=skip_counter,
    )

    outputs = {example["output"] for example in examples}
    assert "vague" in outputs


def test_resolve_agenda_items_prefers_block_then_base_payload():
    block = {"agenda_items": []}
    base_payload = {"agenda": ["A", "B"]}

    assert _resolve_agenda_items(block, base_payload) == ["A", "B"]

    block_with_agenda = {"agenda_items": ["X"]}
    assert _resolve_agenda_items(block_with_agenda, base_payload) == ["X"]


def test_build_merged_lookup_loads_agenda_from_base(monkeypatch, tmp_path):
    merged_dir = tmp_path / "merged"
    merged_dir.mkdir()

    merged_file = merged_dir / "sample.json"
    merged_file.write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "entry_idx": 0,
                        "content": "target",
                        "source_file": "source.json",
                        "base_file": "base.json",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    def fake_load_transcript(name, _dirs, *, minutes=False):  # noqa: ARG001
        assert not minutes
        if name == "base.json":
            return {"agenda_items": ["Agenda from base"], "transcript": []}
        return None

    monkeypatch.setattr("generate_training_data._merged_dirs", lambda _minutes: (merged_dir,))
    monkeypatch.setattr("generate_training_data.load_transcript", fake_load_transcript)

    lookup = _build_merged_lookup(minutes=False)

    key = ("source.json", "base.json", 0)
    assert key in lookup
    _, _, agenda_items, _ = lookup[key]
    assert agenda_items == ["Agenda from base"]


def test_annotations_iter_merges_unannotated_entries_into_context():
    annotations = [
        {
            "entries": [
                {
                    "speaker": "A",
                    "content": "context before",
                    "insert_index": 0,
                    "is_annotated": False,
                },
                {
                    "speaker": "B",
                    "content": "target entry",
                    "insert_index": 1,
                    "importance": "medium",
                    "response_valence_triggered": "neutral",
                    "is_annotated": True,
                },
                {
                    "speaker": "C",
                    "content": "context after",
                    "insert_index": 2,
                    "is_annotated": False,
                },
            ],
            "context_transcript": [
                {
                    "speaker": "D",
                    "content": "existing context",
                    "insert_index": 3,
                }
            ],
        }
    ]

    annotated_blocks = list(_annotations_iter(annotations))

    assert len(annotated_blocks) == 1
    entry_idx, block, group_id = annotated_blocks[0]
    assert group_id == 0

    entry = _annotation_entry(block)
    assert entry
    assert entry["content"] == "target entry"

    transcript, target_idx, positions = build_training_transcript(block, entry, entry_idx)

    assert [row["content"] for row in transcript] == [
        "context before",
        "target entry",
        "context after",
        "existing context",
    ]
    assert positions == [0, 1, 2, 3]
    assert target_idx == 1


def test_annotation_entry_preserves_minutes_predictions_without_minute_entry():
    block = {
        "minute": "sample minutes entry",
        "speaker": "A",
        "pred_redundancy": "incremental",
        "redundancy": "incremental",
        "base_file": "board_1_simple_20251123-064426_000_minutes.json",
    }

    entry = _annotation_entry(block, minutes=True)

    # Predictions and metadata should remain available for hint generation.
    assert entry["pred_redundancy"] == "incremental"
    assert entry["base_file"] == block["base_file"]
