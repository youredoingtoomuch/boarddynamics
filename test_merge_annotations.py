import pytest

import merge_annotations

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")


def test_merge_entries_includes_sentence_clusters(tmp_path, monkeypatch):
    parquet_path = tmp_path / "sentence_embeddings_with_clusters.parquet"
    df = pd.DataFrame(
        {
            "transcript": ["sample.json", "sample.json"],
            "entry_idx": [0, 0],
            "sent_idx": [0, 1],
            "embedding": [[0.1, 0.2], [0.2, 0.3]],
            "sentence": ["First sentence", "Second sentence"],
            "cluster": [1, 2],
        }
    )
    df.to_parquet(parquet_path)

    monkeypatch.setattr(
        merge_annotations, "SENTENCE_EMBEDDINGS_PARQUET", parquet_path
    )

    sentence_embeddings = merge_annotations._load_sentence_embeddings()

    base_entries = [{"content": "First sentence. Second sentence."}]
    merged = merge_annotations._merge_entries(
        base_entries,
        "sample.json",
        [],
        sentence_embeddings,
    )

    assert merged[0]["sentences"] == ["First sentence", "Second sentence"]
    assert merged[0]["sentence_clusters"] == [1, 2]


def test_merge_directory_reports_missing_base(tmp_path):
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    output_dir = tmp_path / "out"

    target = merge_annotations.AnnotationTarget(
        base_file="missing.json",
        insertions=[
            merge_annotations.InsertedEntry(
                base_file="missing.json",
                insert_index=0,
                entry_idx=0,
                entry={
                    "content": "annotated",
                    "source_file": "annotation.json",
                    "base_file": "missing.json",
                    "type": "target",
                },
            )
        ],
        source_file="annotation.json",
        annotation_index=0,
    )

    with pytest.raises(ValueError) as excinfo:
        merge_annotations._merge_directory(base_dir, output_dir, [target])

    assert "Missing base transcript files" in str(excinfo.value)


def test_merge_directory_detects_insertion_count_mismatch(tmp_path, monkeypatch):
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    output_dir = tmp_path / "out"

    base_payload = {"transcript": [{"content": "Hello"}]}
    (base_dir / "sample.json").write_text(
        merge_annotations.json.dumps(base_payload), encoding="utf-8"
    )

    target = merge_annotations.AnnotationTarget(
        base_file="sample.json",
        insertions=[
            merge_annotations.InsertedEntry(
                base_file="sample.json",
                insert_index=0,
                entry_idx=0,
                entry={
                    "content": "annotated",
                    "source_file": "annotation.json",
                    "base_file": "sample.json",
                    "type": "target",
                },
            )
        ],
        source_file="annotation.json",
        annotation_index=0,
    )

    def _fake_merge_entries(base_entries, base_file, insertions, sentence_embeddings):
        return [{"content": "Hello", "source_file": None, "type": "base"}]

    monkeypatch.setattr(merge_annotations, "_merge_entries", _fake_merge_entries)

    with pytest.raises(ValueError) as excinfo:
        merge_annotations._merge_directory(base_dir, output_dir, [target])

    assert "Insertion count mismatches" in str(excinfo.value)


def _build_sentence_embeddings_map():
    return {
        "by_full": {
            ("sample.json", "sample.json", 0, None): [
                {"sentence": "base", "embedding": [0.1], "cluster": None}
            ],
            ("annotation.json", "sample.json", 1, 1): [
                {"sentence": "target", "embedding": [0.2], "cluster": None}
            ],
            ("annotation.json", "sample.json", 2, 2): [
                {"sentence": "followup", "embedding": [0.3], "cluster": None}
            ],
        },
        "by_partial": {},
    }


def _build_insertions():
    return [
        merge_annotations.InsertedEntry(
            base_file="sample.json",
            insert_index=1,
            entry_idx=1,
            entry={
                "content": "annotated target",
                "source_file": "annotation.json",
                "base_file": "sample.json",
                "type": "target",
            },
        ),
        merge_annotations.InsertedEntry(
            base_file="sample.json",
            insert_index=2,
            entry_idx=2,
            entry={
                "content": "annotated followup",
                "source_file": "annotation.json",
                "base_file": "sample.json",
                "type": "followup",
            },
        ),
    ]


def test_merge_entries_requires_embeddings_for_all_types():
    base_entries = [{"content": "base"}]
    sentence_embeddings = _build_sentence_embeddings_map()
    insertions = _build_insertions()

    merged = merge_annotations._merge_entries(
        base_entries, "sample.json", insertions, sentence_embeddings
    )

    entry_types = [entry["type"] for entry in merged]
    assert set(entry_types) == {"base", "target", "followup"}
    for entry in merged:
        assert entry.get("sentence_embeddings")


def test_gather_annotations_resets_entry_idx_per_source(tmp_path):
    annotations_dir = tmp_path / "annotations"
    annotations_dir.mkdir()

    (annotations_dir / "a.json").write_text(
        merge_annotations.json.dumps(
            {
                "annotations": [
                    {"base_file": "base_a.json", "insert_index": 0, "entry": {"content": "A0"}},
                    {"base_file": "base_a.json", "insert_index": 1, "entry": {"content": "A1"}},
                ]
            }
        ),
        encoding="utf-8",
    )

    (annotations_dir / "b.json").write_text(
        merge_annotations.json.dumps(
            {
                "annotations": [
                    {"base_file": "base_b.json", "insert_index": 0, "entry": {"content": "B0"}},
                    {"base_file": "base_b.json", "insert_index": 1, "entry": {"content": "B1"}},
                ]
            }
        ),
        encoding="utf-8",
    )

    gathered = merge_annotations._gather_annotations(annotations_dir)

    entry_idxs = [
        insertion.entry_idx for target in gathered for insertion in target.insertions
    ]

    assert entry_idxs == [0, 1, 0, 1]


def test_merge_entries_raises_when_base_embeddings_missing():
    base_entries = [{"content": "base"}]
    sentence_embeddings = {"by_full": {}, "by_partial": {}}

    with pytest.raises(ValueError) as excinfo:
        merge_annotations._merge_entries(
            base_entries, "sample.json", [], sentence_embeddings
        )

    assert "base entry" in str(excinfo.value)


def test_merge_entries_raises_when_target_embeddings_missing():
    base_entries = [{"content": "base"}]
    sentence_embeddings = _build_sentence_embeddings_map()
    sentence_embeddings["by_full"].pop(("annotation.json", "sample.json", 1, 1))
    insertions = _build_insertions()

    with pytest.raises(ValueError) as excinfo:
        merge_annotations._merge_entries(
            base_entries, "sample.json", insertions, sentence_embeddings
        )

    assert "target entry" in str(excinfo.value)


def test_merge_entries_raises_when_followup_embeddings_missing():
    base_entries = [{"content": "base"}]
    sentence_embeddings = _build_sentence_embeddings_map()
    sentence_embeddings["by_full"].pop(("annotation.json", "sample.json", 2, 2))
    insertions = _build_insertions()

    with pytest.raises(ValueError) as excinfo:
        merge_annotations._merge_entries(
            base_entries, "sample.json", insertions, sentence_embeddings
        )

    assert "followup entry" in str(excinfo.value)


def test_annotate_entries_rejects_empty_embeddings_for_targets():
    entries = [
        {
            "index": 0,
            "entry_idx": 0,
            "type": "target",
            "sentence_embeddings": [],
        }
    ]

    with pytest.raises(ValueError) as excinfo:
        merge_annotations._annotate_entries(entries, "sample.json")

    assert "target entry" in str(excinfo.value)
