from __future__ import annotations

import json
from pathlib import Path
from typing import List

DEFAULT_ALLOWED_TOPICS = [
    "AI and Digital Transformation",
    "Risk Management",
    "Regulatory Compliance",
    "Sustainability and ESG",
    "Talent and Culture",
]

CUSTOM_TOPICS_PATH = Path("custom_allowed_topics.json")


def _clean_topics(topics: List[str]) -> List[str]:
    cleaned: List[str] = []
    for topic in topics:
        topic_str = str(topic).strip()
        if topic_str:
            cleaned.append(topic_str)
    return cleaned


def load_allowed_topics(path: Path = CUSTOM_TOPICS_PATH) -> List[str]:
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                cleaned = _clean_topics([str(item) for item in payload])
                if cleaned:
                    return cleaned
        except json.JSONDecodeError:
            pass
    return list(DEFAULT_ALLOWED_TOPICS)


def save_allowed_topics(topics: List[str], path: Path = CUSTOM_TOPICS_PATH) -> List[str]:
    cleaned = _clean_topics(topics)
    if cleaned:
        path.write_text(
            json.dumps(cleaned, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return cleaned

    try:
        path.unlink()
    except FileNotFoundError:
        pass
    return list(DEFAULT_ALLOWED_TOPICS)
