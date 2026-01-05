import json
import sys
import types

requests_stub = types.SimpleNamespace(post=None)
sys.modules.setdefault("requests", requests_stub)

import analysis3


def test_discover_inputs_skips_nested_directories(tmp_path):
    root_file = tmp_path / "minutes.with_sims.json"
    nested_dir = tmp_path / "archive"
    nested_dir.mkdir()
    nested_file = nested_dir / "minutes_old.json"

    root_file.write_text("{}", encoding="utf-8")
    nested_file.write_text("{}", encoding="utf-8")

    discovered = analysis3._discover_inputs(tmp_path, minutes=True)

    assert discovered == [root_file]


def test_window_text_uses_content_when_minute_missing():
    entry = {"speaker": "A", "content": "Passage text"}

    text = analysis3._window_text([entry], minutes=True)

    assert "Passage text" in text


def test_normalize_json_response_strips_wrappers():
    response = "```json\n{\n  \"a\": 1\n}\n```"

    normalized = analysis3._normalize_json_response(response)

    assert json.loads(normalized) == {"a": 1}


def test_normalize_json_response_extracts_first_object():
    response = "Notes before {\"first\": true} trailing {\"second\": false}"

    normalized = analysis3._normalize_json_response(response)

    assert normalized == '{"first": true}'
