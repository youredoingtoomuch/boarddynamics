import json
from pathlib import Path

import generate_full_merged_transcripts as converter


def _build_payload(content: str, topics: list[str] | None = None) -> dict:
    return {
        "board": "board_test",
        "agenda": ["Item"],
        "topics_discussed": topics,
        "entries": [
            {
                "speaker": "Speaker 1",
                "content": content,
                "base_file": "base.json",
                "type": "base",
                "entry_idx": 0,
                "sentence_embeddings": [[0.1, 0.2]],
            }
        ],
    }


def test_simplify_entry_prefers_content_over_metadata():
    entry = {
        "speaker": "Person",
        "content": "Primary content",
        "minute": "Secondary content",
        "base_file": "ignore.json",
        "sentence_embeddings": [[0.1]],
    }

    simplified = converter.simplify_entry(entry)

    assert simplified == {"speaker": "Person", "content": "Primary content"}


def test_to_standard_transcript_builds_transcript_list():
    payload = _build_payload("Test content")

    standard = converter.to_standard_transcript(payload)

    assert standard["board"] == "board_test"
    assert standard["agenda_items"] == ["Item"]
    assert standard["agenda_index"] == 0
    assert standard["transcript"] == [
        {"speaker": "Speaker 1", "content": "Test content"}
    ]


def test_to_standard_transcript_includes_topics_discussed():
    payload = _build_payload("Test content", topics=["finance", "budget"])

    standard = converter.to_standard_transcript(payload)

    assert standard["topics_discussed"] == ["finance", "budget"]


def test_simplify_entry_strips_embedding_metadata():
    entry = {
        "speaker": "Person",
        "content": "Primary content",
        "original_index": 28,
        "entries": 1,
        "max_prev_sim": [0.7, 0.8],
        "embed_sim_raw": 0.81,
        "embed_sim": 1.0,
    }

    simplified = converter.simplify_entry(entry)

    assert simplified == {"speaker": "Person", "content": "Primary content"}


def test_sample_and_write_generates_files(tmp_path: Path):
    input_dir = tmp_path / "generated_transcripts" / "merged_transcripts"
    input_dir.mkdir(parents=True)

    # Create more than ten files to confirm only the first ten are selected
    for idx in range(12):
        payload = _build_payload(f"Content {idx}")
        (input_dir / f"sample_{idx:02d}.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    outputs = converter.sample_and_write(
        input_dir=input_dir, output_dir=tmp_path, sample_size=10
    )

    assert len(outputs) == 10
    assert all(path.exists() for path in outputs)

    sample_output = json.loads(outputs[0].read_text(encoding="utf-8"))
    assert sample_output["transcript"][0]["content"] == "Content 0"
