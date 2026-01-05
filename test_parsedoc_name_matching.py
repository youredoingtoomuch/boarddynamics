import pytest

from parsedoc import Block, MinuteSpan, _name_matches_content, _speaker_name_for_block


def test_name_matches_full_and_substring_rules():
    text = "Tan Sri Raymond Lee presented the quarterly update to the board."
    assert _name_matches_content("Tan Sri Raymond Lee", text)
    assert _name_matches_content("Tan Sri", text)
    assert _name_matches_content("Sri Raymond", text)
    assert not _name_matches_content("Tan Lee", text)
    late_text = "Intro words that delay the name mention beyond the limit Tan Sri Raymond Lee continued."
    assert not _name_matches_content("Tan Sri Raymond Lee", late_text)


def test_speaker_name_requires_match_within_span():
    blocks = [
        Block(index=0, raw_text="The Board acknowledged the preliminary results and instructed management to prepare a revised stress-testing pack with expanded scenarios."),
        Block(index=1, raw_text="Rajesh Nair: Additional context about the stress test."),
    ]
    spans = [MinuteSpan(start_idx=0, end_idx=1, speaker_id="Rajesh Nair", agenda_id=0)]

    assert _speaker_name_for_block(0, spans, blocks, ["Rajesh Nair"]) == "Other Speaker"
    assert _speaker_name_for_block(1, spans, blocks, ["Rajesh Nair"]) == "Rajesh Nair"
