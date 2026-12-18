"""Smoke tests verifying the repository skeleton and config files."""

import json
from pathlib import Path

import voc.classify
import voc.explore
import voc.filters
import voc.llm
import voc.metrics
import voc.storage
import voc.summary


def test_voc_modules_importable() -> None:
    """All planned voc submodules should import without errors."""
    for module in (
        voc.storage,
        voc.classify,
        voc.filters,
        voc.metrics,
        voc.explore,
        voc.llm,
        voc.summary,
    ):
        assert module.__doc__


def test_themes_json_valid() -> None:
    """prompts/themes.json should define sentiments and non-empty themes."""
    themes_path = Path(__file__).resolve().parent.parent / "prompts" / "themes.json"
    data = json.loads(themes_path.read_text(encoding="utf-8"))
    assert set(data["sentiments"]) == {"Positive", "Neutral", "Negative"}
    assert len(data["themes"]) >= 1
    assert all("name" in item and "description" in item for item in data["themes"])
