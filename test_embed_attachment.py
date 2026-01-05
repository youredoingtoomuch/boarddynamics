import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

import embed


def test_annotation_lookup_prefers_filename(tmp_path):
    # Create minimal parquet keyed by annotation filename with base_file present.
    parquet_path = tmp_path / "sentence_embeddings_with_clusters.parquet"
    df = pd.DataFrame(
        {
            "transcript": ["annotations_sample.json", "annotations_sample.json"],
            "base_file": ["transcript1.json", "transcript1.json"],
            "entry_idx": [0, 0],
            "sent_idx": [0, 1],
            "embedding": [[1.0, 0.0], [1.0, 0.0]],
            "cluster": [0, 0],
        }
    )
    df.to_parquet(parquet_path)

    per_transcript = embed.compute_entry_sims_from_parquet(parquet_path)
    assert "annotations_sample.json" in per_transcript
    # base_file values are now also usable as lookup aliases
    assert "transcript1.json" in per_transcript

    ann_dir = tmp_path / "redundancy_focus_annotations"
    ann_dir.mkdir()
    ann_path = ann_dir / "annotations_sample.json"
    ann_payload = {
        "annotations": [
            {
                "base_file": "transcript1.json",
                "entries": [
                    {
                        "entry": {
                            "content": "Sentence one. Another sentence.",
                        }
                    }
                ],
            }
        ]
    }
    ann_path.write_text(json.dumps(ann_payload), encoding="utf-8")

    cluster_freq_map = {}
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    original_output_dir = embed.OUTPUT_DIR
    try:
        embed.OUTPUT_DIR = output_dir
        embed.attach_sims_to_annotations(per_transcript, cluster_freq_map, [ann_path])
    finally:
        embed.OUTPUT_DIR = original_output_dir

    out_path = output_dir / "annotations_sample.with_sims.json"
    assert out_path.is_file()

    result = json.loads(out_path.read_text(encoding="utf-8"))
    entry = result["annotations"][0]["entries"][0]["entry"]
    assert entry["embed_sim_raw"] is not None


def test_minutes_influence_uses_sequence_order(tmp_path):
    per_transcript = {
        "minutes_sample.json": {
            idx: {
                "embed_sim_raw": 0.5,
                "sent_count": 1,
                "clusters_present": [],
                "new_clusters": [],
                "mean_embedding": emb,
            }
            for idx, emb in zip(
                (0, 100, 200),
                (
                    np.array([1.0, 0.0], dtype=float),
                    np.array([0.0, 1.0], dtype=float),
                    np.array([0.0, 1.0], dtype=float),
                ),
            )
        }
    }

    ann_dir = tmp_path / "importance_valence_annotations"
    ann_dir.mkdir()
    ann_path = ann_dir / "minutes_sample.json"
    ann_payload = {
        "annotations": [
            {
                "minute_entries": [
                    {"minute": "unrelated", "insert_index": 0},
                    {"minute": "follow-up", "insert_index": 100},
                    {"minute": "follow-up", "insert_index": 200},
                ]
            }
        ]
    }
    ann_path.write_text(json.dumps(ann_payload), encoding="utf-8")

    cluster_freq_map = {}
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    original_output_dir = embed.OUTPUT_DIR
    try:
        embed.OUTPUT_DIR = output_dir
        embed.attach_sims_to_annotations(
            per_transcript,
            cluster_freq_map,
            [ann_path],
            use_minutes=True,
            training=True,
        )
    finally:
        embed.OUTPUT_DIR = original_output_dir

    out_path = output_dir / "minutes_sample.with_sims.json"
    result = json.loads(out_path.read_text(encoding="utf-8"))

    minutes = result["annotations"][0]["minute_entries"]
    assert minutes[1]["influence"] > 0


def test_minutes_candidate_validation_falls_back(tmp_path):
    per_transcript = {
        "minutes_alias.json": {
            0: {
                "embed_sim_raw": 0.1,
                "sent_count": 1,
                "clusters_present": [],
                "new_clusters": [],
                "mean_embedding": np.array([1.0]),
            },
            1: {
                "embed_sim_raw": 0.1,
                "sent_count": 1,
                "clusters_present": [],
                "new_clusters": [],
                "mean_embedding": np.array([1.0]),
            },
        },
        "true_minutes.json": {
            0: {
                "embed_sim_raw": 0.9,
                "sent_count": 1,
                "clusters_present": [],
                "new_clusters": [],
                "mean_embedding": np.array([1.0]),
            },
            1: {
                "embed_sim_raw": 0.9,
                "sent_count": 1,
                "clusters_present": [],
                "new_clusters": [],
                "mean_embedding": np.array([1.0]),
            },
            2: {
                "embed_sim_raw": 0.9,
                "sent_count": 1,
                "clusters_present": [],
                "new_clusters": [],
                "mean_embedding": np.array([1.0]),
            },
        },
    }

    ann_dir = tmp_path / "importance_valence_annotations"
    ann_dir.mkdir()
    ann_path = ann_dir / "minutes_alias.json"
    ann_payload = {
        "minutes": [
            {"minute": "first"},
            {"minute": "second"},
            {"minute": "third"},
        ],
        "annotations": [
            {
                "base_file": "true_minutes.json",
                "minute_entries": [
                    {"minute": "first", "insert_index": 0},
                    {"minute": "second", "insert_index": 1},
                    {"minute": "third", "insert_index": 2},
                ],
            }
        ],
    }
    ann_path.write_text(json.dumps(ann_payload), encoding="utf-8")

    cluster_freq_map = {}
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    original_output_dir = embed.OUTPUT_DIR
    try:
        embed.OUTPUT_DIR = output_dir
        embed.attach_sims_to_annotations(
            per_transcript,
            cluster_freq_map,
            [ann_path],
            use_minutes=True,
        )
    finally:
        embed.OUTPUT_DIR = original_output_dir

    out_path = output_dir / "minutes_alias.with_sims.json"
    result = json.loads(out_path.read_text(encoding="utf-8"))

    minute_entries = result["annotations"][0]["minute_entries"]
    assert minute_entries[0]["embed_sim_raw"] == pytest.approx(0.9)
    debug_block = result.get("_embed_debug", {})
    assert debug_block.get("alias_transcript") == "true_minutes.json"


def test_weighted_future_sentiment_respects_block_boundaries():
    entries = [
        {"minute": "target", "speaker": "A", "predicted_sentiment_score": 0.1},
        {"minute": "follow 1", "speaker": "B", "predicted_sentiment_score": 0.5},
        {"minute": "follow 2", "speaker": "C", "predicted_sentiment_score": 0.6},
        {"minute": "follow 3", "speaker": "D", "predicted_sentiment_score": 0.7},
        {"minute": "next block", "speaker": "E", "predicted_sentiment_score": -0.9},
    ]

    content_tokens = [set() for _ in entries]
    passage_embeddings: dict[int, np.ndarray] = {}
    sentence_embeddings: dict[int, list[tuple[np.ndarray, set[str]]]] = {}
    block_ids = [0, 0, 0, 0, 1]

    debug_rows = embed.compute_weighted_future_sentiment(
        entries,
        content_tokens,
        passage_embeddings,
        sentence_embeddings,
        block_ids=block_ids,
        text_field="minute",
        debug=True,
    )

    first_row = debug_rows[0]
    component_indices = [comp["future_index"] for comp in first_row["components"]]

    assert component_indices == [1, 2, 3]


def test_training_uses_base_prefix(tmp_path):
    per_transcript = {
        "sample.json": {
            0: {
                "embed_sim_raw": 0.1,
                "sent_count": 2,
                "clusters_present": [],
                "new_clusters": [],
                "sentence_embeddings": np.array([[1.0, 0.0]]),
            },
            1: {
                "embed_sim_raw": 0.1,
                "sent_count": 3,
                "clusters_present": [],
                "new_clusters": [],
                "sentence_embeddings": np.array([[0.0, 1.0]]),
            },
            2: {
                "embed_sim_raw": 0.2,
                "sent_count": 1,
                "clusters_present": [1],
                "new_clusters": [1],
                "sentence_embeddings": np.array([[1.0, 1.0]]),
            },
        }
    }

    ann_dir = tmp_path / "redundancy_focus_annotations"
    ann_dir.mkdir()
    ann_path = ann_dir / "sample.json"
    ann_payload = {
        "annotations": [
            {
                "entries": [
                    {"entry": {"content": "target"}, "insert_index": 2},
                ]
            }
        ]
    }
    ann_path.write_text(json.dumps(ann_payload), encoding="utf-8")

    cluster_freq_map = {1: 1.0}
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    original_output_dir = embed.OUTPUT_DIR
    try:
        embed.OUTPUT_DIR = output_dir
        embed.attach_sims_to_annotations(
            per_transcript,
            cluster_freq_map,
            [ann_path],
            training=True,
        )
    finally:
        embed.OUTPUT_DIR = original_output_dir

    out_path = output_dir / "sample.with_sims.json"
    result = json.loads(out_path.read_text(encoding="utf-8"))

    entry = result["annotations"][0]["entries"][0]["entry"]
    assert entry["cum_sentences"] == 6
    assert entry["sentence_clusters"] == [1]


def test_minutes_requested_expertise_fallback(tmp_path, monkeypatch):
    minute_path = tmp_path / "minutes_sample.json"
    minute_payload = {
        "requested_expertise": "incisive",
        "minutes": [
            {"minute": "budget discussion", "speaker": "Alice"},
        ],
    }
    minute_path.write_text(json.dumps(minute_payload), encoding="utf-8")

    per_transcript = {"minutes_sample.json": {}}
    cluster_freq_map = {}

    output_dir = tmp_path / "out"
    output_dir.mkdir()
    original_output_dir = embed.OUTPUT_DIR

    def _stub_predict_entry_sentiments(entries, text_field="minute"):
        return [set() for _ in entries], {}, {}

    monkeypatch.setattr(embed, "predict_entry_sentiments", _stub_predict_entry_sentiments)
    monkeypatch.setattr(
        embed, "compute_weighted_future_sentiment", lambda *args, **kwargs: None
    )

    try:
        embed.OUTPUT_DIR = output_dir
        embed.attach_sims_to_transcripts(
            per_transcript,
            cluster_freq_map,
            use_minutes=True,
            input_files=[minute_path],
        )
    finally:
        embed.OUTPUT_DIR = original_output_dir

    out_path = output_dir / "minutes_sample.with_sims.json"
    result = json.loads(out_path.read_text(encoding="utf-8"))

    minute_entry = result["minutes"][0]
    assert minute_entry["dict_expertise"]["expertise_gt"] == embed.encode_expertise_str(
        "incisive"
    )
