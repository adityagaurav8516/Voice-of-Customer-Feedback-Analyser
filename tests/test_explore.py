"""Unit tests for Role 3 exploration, filtering, and mismatch detection."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from voc import storage

from voc.explore import (
    MISMATCH_HIGH_RATING_MIXED,
    MISMATCH_HIGH_RATING_NEG,
    MISMATCH_LOW_RATING_POS,
    detect_mismatches,
    filter_comments,
    get_mismatch_summary,
    get_theme_samples,
    normalize_feedback_df,
    paginate_dataframe,
    resolve_exploration_dataset,
    summarize_themes,
    sync_bounded_int_state,
    sync_date_range_state,
    sync_multiselect_state,
)


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "feedback_id": "FB001",
                "date": "2026-09-12",
                "city": "Bengaluru",
                "channel": "App Store",
                "rating": 5,
                "comment": "Rider was very polite and called before arriving.",
                "sentiment": "Positive",
                "theme": "Delivery & Rider",
            },
            {
                "feedback_id": "FB022",
                "date": "2026-09-05",
                "city": "Pune",
                "channel": "Email",
                "rating": 5,
                "comment": "Delivery took over an hour, tracking kept saying 5 mins.",
                "sentiment": "Negative",
                "theme": "Delivery & Rider",
            },
            {
                "feedback_id": "FB999",
                "date": "2026-09-15",
                "city": "Delhi",
                "channel": "In-app",
                "rating": 1,
                "comment": "Food was amazing and super fresh!",
                "sentiment": "Positive",
                "theme": "Food Quality & Portion",
            },
            {
                "feedback_id": "FB075",
                "date": "2026-09-28",
                "city": "Bengaluru",
                "channel": "Call Centre",
                "rating": 4,
                "comment": "Fast delivery but the fries were soggy.",
                "sentiment": "Neutral",
                "theme": "Food Quality & Portion",
            },
            {
                "feedback_id": "FB076",
                "date": "2026-09-21",
                "city": "Delhi",
                "channel": "Email",
                "rating": 1,
                "comment": "",
                "sentiment": "Neutral",
                "theme": "Other",
            },
        ]
    )


def test_detect_mismatches_polarity_and_empty_comment() -> None:
    flagged = detect_mismatches(_sample_df())
    by_id = flagged.set_index("feedback_id")

    assert not bool(by_id.loc["FB001", "is_mismatch"])
    assert bool(by_id.loc["FB022", "is_mismatch"])
    assert by_id.loc["FB022", "mismatch_type"] == MISMATCH_HIGH_RATING_NEG
    assert bool(by_id.loc["FB999", "is_mismatch"])
    assert by_id.loc["FB999", "mismatch_type"] == MISMATCH_LOW_RATING_POS
    # Empty comments should not be flagged as polarity mismatches.
    assert not bool(by_id.loc["FB076", "is_mismatch"])
    # Mixed 4-star Neutral is excluded unless include_mixed=True.
    assert not bool(by_id.loc["FB075", "is_mismatch"])

    with_mixed = detect_mismatches(_sample_df(), include_mixed=True).set_index("feedback_id")
    assert bool(with_mixed.loc["FB075", "is_mismatch"])
    assert with_mixed.loc["FB075", "mismatch_type"] == MISMATCH_HIGH_RATING_MIXED


def test_summarize_themes_and_mismatch_summary() -> None:
    df = _sample_df()
    summary = summarize_themes(df).set_index("theme")

    assert summary.loc["Delivery & Rider", "total_count"] == 2
    assert summary.loc["Delivery & Rider", "positive_count"] == 1
    assert summary.loc["Delivery & Rider", "negative_count"] == 1
    assert summary.loc["Delivery & Rider", "negative_share_pct"] == 50.0
    assert summary.loc["Delivery & Rider", "mismatch_count"] == 1

    mismatch_summary = get_mismatch_summary(df)
    assert mismatch_summary["mismatch_count"] == 2
    assert mismatch_summary["mismatch_rate_pct"] == 40.0


def test_get_theme_samples_prioritizes_comments_and_mismatches() -> None:
    samples = get_theme_samples(_sample_df(), "Delivery & Rider", limit=5)
    assert list(samples["feedback_id"]) == ["FB022", "FB001"]


def test_filter_comments_and_pagination() -> None:
    df = _sample_df()
    mismatches = filter_comments(df, mismatches_only=True)
    assert set(mismatches["feedback_id"]) == {"FB022", "FB999"}

    search_hit = filter_comments(df, search_query="soggy")
    assert list(search_hit["feedback_id"]) == ["FB075"]

    non_empty = filter_comments(df, exclude_empty_comments=True)
    assert "FB076" not in set(non_empty["feedback_id"])

    page1, total_pages, total_rows = paginate_dataframe(df, page=1, page_size=2)
    assert len(page1) == 2
    assert total_pages == 3
    assert total_rows == 5


def test_resolve_exploration_dataset_prefers_session_state() -> None:
    df = _sample_df()
    resolved, label, is_classified = resolve_exploration_dataset({"classified_df": df}, "raw")
    assert label == "Session State"
    assert is_classified is True
    assert len(resolved) == len(df)


def test_date_range_includes_end_day_timestamps_and_blank_strings() -> None:
    df = pd.DataFrame(
        [
            {
                "feedback_id": "FB_TS",
                "date": "2026-09-28 18:45:00",
                "city": "",
                "channel": "",
                "rating": 4,
                "comment": "Good food",
                "sentiment": "",
                "theme": "",
            }
        ]
    )
    norm = normalize_feedback_df(df)
    assert norm.loc[0, "city"] == "Unknown"
    assert norm.loc[0, "channel"] == "Unknown"
    assert norm.loc[0, "sentiment"] == "Neutral"
    assert norm.loc[0, "theme"] == "Other"

    filtered = filter_comments(df, date_range=(date(2026, 9, 28), date(2026, 9, 28)))
    assert list(filtered["feedback_id"]) == ["FB_TS"]


def test_widget_state_sync_helpers() -> None:
    state: dict[str, object] = {"exp_themes": ["OldTheme", "App Experience"], "exp_page": 9}
    sync_multiselect_state(state, "exp_themes", ["App Experience", "Delivery & Rider"])
    assert state["exp_themes"] == ["App Experience"]

    sync_multiselect_state(
        state, "exp_themes", ["App Experience", "Delivery & Rider"], override=["Delivery & Rider"]
    )
    assert state["exp_themes"] == ["Delivery & Rider"]

    sync_bounded_int_state(state, "exp_page", min_value=1, max_value=3, default=1)
    assert state["exp_page"] == 3

    sync_date_range_state(state, "dr", date(2026, 9, 1), date(2026, 11, 30))
    assert state["dr"] == (date(2026, 9, 1), date(2026, 11, 30))
    state["dr"] = (date(2026, 8, 1), date(2026, 12, 31))
    sync_date_range_state(state, "dr", date(2026, 9, 1), date(2026, 11, 30))
    assert state["dr"] == (date(2026, 9, 1), date(2026, 11, 30))


def test_streamlit_pages_render_and_handle_source_switch_and_drilldown(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    with patch.object(storage, "DB_PATH", tmp_path / "empty.db"):
        themes_app = AppTest.from_file(repo_root / "pages" / "03_themes.py").run(timeout=10)
        assert not themes_app.exception
        themes_app.sidebar.radio(key="themes_data_source").set_value("raw").run(timeout=10)
        assert not themes_app.exception

        explorer_app = AppTest.from_file(repo_root / "pages" / "04_explorer.py")
        explorer_app.session_state["explorer_theme"] = "App Experience"
        explorer_app.run(timeout=10)
        assert not explorer_app.exception
        assert explorer_app.sidebar.multiselect(key="exp_themes").value == ["App Experience"]

        # Second drill-down to another theme should override previous exp_themes cleanly.
        explorer_app.session_state["explorer_theme"] = "Delivery & Rider"
        explorer_app.run(timeout=10)
        assert not explorer_app.exception
        assert explorer_app.sidebar.multiselect(key="exp_themes").value == ["Delivery & Rider"]

        # Switching from labelled (8 themes) to raw (only Other) should not raise.
        explorer_app.sidebar.radio(key="explorer_data_source").set_value("raw").run(timeout=10)
        assert not explorer_app.exception

