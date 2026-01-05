from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

import embed_merged


def test_followup_insert_index_populates_mean_embeddings_map(tmp_path):
    transcript_name = "merged_minutes_sample.json"
    parquet_path = tmp_path / "sentence_embeddings_with_clusters.parquet"

    df = pd.DataFrame(
        {
            "transcript": [transcript_name] * 4,
            "entry_idx": [0, 1, 2, 3],
            "insert_index": [62, 63, 64, 65],
            "sent_idx": [0, 1, 2, 3],
            "embedding": [
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 1.0],
                [0.0, -1.0],
            ],
            "cluster": [0, 1, 0, 1],
        }
    )
    df.to_parquet(parquet_path)

    per_transcript = embed_merged.compute_entry_sims_from_parquet(parquet_path)
    transcript_map = per_transcript[transcript_name]

    # insert_index values should be usable alongside entry_idx keys
    for alias_idx in (62, 63, 64, 65):
        assert alias_idx in transcript_map

    entries = [
        {
            "type": "target",
            "importance": 1,
            "minute": "target summary",
            "insert_index": 62,
            "source_file": transcript_name,
        },
        {
            "type": "followup",
            "minute": "follow up A",
            "insert_index": 63,
            "source_file": transcript_name,
        },
        {
            "type": "followup",
            "minute": "follow up B",
            "insert_index": 64,
            "source_file": transcript_name,
        },
        {
            "type": "followup",
            "minute": "follow up C",
            "insert_index": 65,
            "source_file": transcript_name,
        },
    ]

    mean_embeddings_map = {}
    entry_source_map = {}
    for idx, entry in enumerate(entries):
        info, _, _ = embed_merged._lookup_entry_info(
            entry, per_transcript=per_transcript, fallback_transcript=transcript_name
        )
        if info is not None:
            mean_embeddings_map[idx] = info.get("mean_embedding")
        entry_source_map[idx] = (
            entry.get("source_file")
            or entry.get("base_file")
            or Path(transcript_name).name
        )

    assert set(mean_embeddings_map) == {0, 1, 2, 3}

    np.testing.assert_allclose(
        mean_embeddings_map[0], transcript_map[62]["mean_embedding"]
    )
    np.testing.assert_allclose(
        mean_embeddings_map[1], transcript_map[63]["mean_embedding"]
    )

    influence_value, influence_detail = embed_merged.compute_influence_for_entry(
        0, mean_embeddings_map, entry_source_map, return_details=True
    )

    assert influence_value is not None
    assert influence_detail["future_indices"] == [1, 2, 3]


def test_back_to_back_minutes_use_normalized_mean_embeddings(tmp_path):
    transcript_name = "minutes_similar.json"
    parquet_path = tmp_path / "sentence_embeddings_with_clusters.parquet"

    df = pd.DataFrame(
        {
            "transcript": [transcript_name] * 3,
            "entry_idx": [24, 25, 25],
            "insert_index": [25, 25, 25],
            "sent_idx": [0, 0, 1],
            "embedding": [
                [1.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ],
            "cluster": [0, 0, 0],
        }
    )
    df.to_parquet(parquet_path)

    per_transcript = embed_merged.compute_entry_sims_from_parquet(parquet_path)
    transcript_map = per_transcript[transcript_name]

    base_embedding = transcript_map[24]["mean_embedding"]
    assert base_embedding is not None

    # Even though entry_idx 25 already exists, the insert_index alias should reuse
    # the normalized mean embedding from the original entry.
    np.testing.assert_allclose(transcript_map[25]["mean_embedding"], base_embedding)

    influence_value, influence_detail = embed_merged.compute_influence_for_entry(
        24,
        {idx: info["mean_embedding"] for idx, info in transcript_map.items()},
        {idx: transcript_name for idx in transcript_map},
        return_details=True,
    )

    assert influence_value is not None
    assert influence_detail["future_indices"] == [25]
    np.testing.assert_allclose(influence_detail["current_to_future"], [1.0], rtol=1e-6)


def test_followups_fall_back_to_base_file_alias(tmp_path):
    transcript_name = "base_minutes.json"
    base_alias = "minutes_with_predictions.json"
    fallback_transcript = "merged_minutes_output.json"
    parquet_path = tmp_path / "sentence_embeddings_with_clusters.parquet"

    df = pd.DataFrame(
        {
            "transcript": [transcript_name, transcript_name],
            "entry_idx": [24, 25],
            "insert_index": [24, 25],
            "original_idx": [2, 2],
            "sent_idx": [0, 1],
            "embedding": [[1.0, 0.0], [0.0, 1.0]],
            "cluster": [0, 0],
            "base_file": [base_alias, base_alias],
        }
    )
    df.to_parquet(parquet_path)

    per_transcript = embed_merged.compute_entry_sims_from_parquet(parquet_path)

    entries = [
        {
            "type": "target",
            "insert_index": 24,
            "original_idx": 2,
            "source_file": base_alias,
            "base_file": base_alias,
        },
        {
            "type": "followup",
            "insert_index": 25,
            "original_idx": 2,
            "base_file": base_alias,
        },
        {
            "type": "followup",
            "insert_index": 25,
            "original_idx": 2,
            "base_file": base_alias,
        },
    ]

    mean_embeddings_map = {}
    entry_source_map = {}

    for idx, entry in enumerate(entries):
        info, transcript_key, _ = embed_merged._lookup_entry_info(
            entry,
            per_transcript=per_transcript,
            fallback_transcript=fallback_transcript,
        )
        if info is not None:
            mean_embeddings_map[idx] = info.get("mean_embedding")
        original_idx = embed_merged._normalize_index(
            entry.get("original_idx", entry.get("original_index"))
        )
        entry_source_map[idx] = (
            transcript_key,
            entry.get("base_file"),
            original_idx,
        )

    assert set(mean_embeddings_map) == {0, 1, 2}

    influence_value, influence_detail = embed_merged.compute_influence_for_entry(
        0, mean_embeddings_map, entry_source_map, return_details=True
    )

    assert influence_value is not None
    assert influence_detail["future_indices"] == [1, 2]
    assert influence_detail.get("reason") != "no future embeddings"


def test_target_followup_after_base_minutes_preserves_baseline_to_future():
    base_file = "minutes_base.json"
    followup_transcript = "annotated_minutes.json"

    mean_embeddings_map = {
        0: np.array([1.0, 0.0]),
        1: np.array([0.0, 1.0]),
        2: np.array([0.0, 1.0]),
    }

    entry_source_map = {
        0: (base_file, base_file, 7),
        1: (followup_transcript, base_file, 7),
        2: (followup_transcript, base_file, 7),
    }

    resolved_parquet_meta = {
        0: {"original_idx": 7},
        1: {"original_idx": 7},
        2: {"original_idx": 7},
    }

    influence_value, influence_detail = embed_merged.compute_influence_for_entry(
        1,
        mean_embeddings_map,
        entry_source_map,
        resolved_parquet_meta=resolved_parquet_meta,
        return_details=True,
    )

    assert influence_value is not None
    assert influence_detail.get("baseline_prev_index") == 0
    assert influence_detail.get("future_indices") == [2]
    assert influence_detail.get("baseline_to_future")


def test_base_minutes_missing_original_idx_keeps_baseline_sims(tmp_path):
    transcript_name = "merged_minutes_baseline.json"
    base_file = "base_minutes.json"
    parquet_path = tmp_path / "sentence_embeddings_with_clusters.parquet"

    df = pd.DataFrame(
        {
            "transcript": [transcript_name] * 3,
            "entry_idx": [0, 1, 2],
            "sent_idx": [0, 0, 0],
            "embedding": [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
            "cluster": [0, 0, 0],
            "original_idx": [None, 7, 7],
            "base_file": [base_file] * 3,
        }
    )
    df.to_parquet(parquet_path)

    per_transcript = embed_merged.compute_entry_sims_from_parquet(parquet_path)

    entries = [
        {"type": "base", "minute": "setup", "entry_idx": 0, "base_file": base_file},
        {
            "type": "target",
            "minute": "target request",
            "entry_idx": 1,
            "original_idx": 7,
            "base_file": base_file,
        },
        {
            "type": "followup",
            "minute": "follow up",
            "entry_idx": 2,
            "original_idx": 7,
            "base_file": base_file,
        },
    ]

    mean_embeddings_map = {}
    entry_source_map = {}
    resolved_parquet_meta = {}
    resolved_parquet_idx = {}

    for idx, entry in enumerate(entries):
        info, transcript_key, parquet_idx = embed_merged._lookup_entry_info(
            entry,
            per_transcript=per_transcript,
            fallback_transcript=transcript_name,
        )
        if info is not None:
            mean_embeddings_map[idx] = info.get("mean_embedding")

        resolved_meta = embed_merged._lookup_parquet_row(
            per_transcript, transcript_key, parquet_idx
        )
        resolved_parquet_idx[idx] = parquet_idx
        resolved_parquet_meta[idx] = resolved_meta

        base_file_value = None
        if isinstance(info, dict):
            base_file_value = info.get("base_file") or info.get("source_file")

        base_file_value = base_file_value or entry.get("base_file") or entry.get("source_file")

        meta_base_file = resolved_meta.get("base_file") if resolved_meta else None
        base_file_value = base_file_value or meta_base_file

        normalized_base_file = base_file_value or transcript_key
        if normalized_base_file is not None:
            normalized_base_file = Path(str(normalized_base_file)).name

        normalized_source_key = transcript_key
        if transcript_key not in per_transcript and normalized_base_file is not None:
            normalized_source_key = normalized_base_file

        original_idx = embed_merged._normalize_index(
            entry.get("original_idx", entry.get("original_index"))
        )
        meta_original_idx = embed_merged._normalize_index(
            resolved_meta.get("original_idx") if resolved_meta else None
        )

        entry_source_map[idx] = (
            normalized_source_key,
            normalized_base_file,
            meta_original_idx if meta_original_idx is not None else original_idx,
        )

    assert entry_source_map[0][2] is None

    influence_value, influence_detail = embed_merged.compute_influence_for_entry(
        1,
        mean_embeddings_map,
        entry_source_map,
        resolved_parquet_meta=resolved_parquet_meta,
        resolved_parquet_idx=resolved_parquet_idx,
        return_details=True,
    )

    assert influence_value is not None
    assert influence_detail.get("baseline_prev_index") == 0
    assert influence_detail.get("future_indices") == [2]
    assert influence_detail.get("baseline_to_future")
