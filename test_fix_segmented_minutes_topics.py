import pytest

from fix_segmented_minutes_topics import _sync_annotation


def _make_expertise_annotation(*, base_file: str, topics_discussed, multiple_entries: bool = False):
    if multiple_entries:
        return {
            "base_file": base_file,
            "entries": [
                {"entry": {"topics_discussed": topic_list}} for topic_list in topics_discussed
            ],
        }
    return {"base_file": base_file, "entry": {"topics_discussed": topics_discussed}}


def test_minute_entry_accepts_multi_topic_list():
    base_file = "source.json"
    expertise_annotation = _make_expertise_annotation(
        base_file=base_file, topics_discussed=["finance", "strategy"], multiple_entries=False
    )
    minutes_annotation = {"base_file": base_file, "minute_entry": {}}

    updated = _sync_annotation(expertise_annotation, minutes_annotation)

    assert updated == 1
    assert minutes_annotation["minute_entry"]["topics_discussed"] == [
        "finance",
        "strategy",
    ]


def test_minute_entry_rejects_multiple_expertise_entries():
    base_file = "source.json"
    expertise_annotation = _make_expertise_annotation(
        base_file=base_file,
        topics_discussed=[["finance"], ["operations"]],
        multiple_entries=True,
    )
    minutes_annotation = {"base_file": base_file, "minute_entry": {}}

    with pytest.raises(ValueError, match="Single minute_entry cannot align with multiple expertise entries"):
        _sync_annotation(expertise_annotation, minutes_annotation)
