"""Unit tests for Role 3 exploration, filtering, and mismatch detection."""

from __future__ import annotations

import pandas as pd

from voc.explore import (
    MISMATCH_HIGH_RATING_MIXED,
    MISMATCH_HIGH_RATING_NEG,
    MISMATCH_LOW_RATING_POS,
    detect_mismatches,
    filter_comments,
    get_mismatch_summary,
    get_theme_samples,
    paginate_dataframe,
    resolve_exploration_dataset,
    summarize_themes,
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
