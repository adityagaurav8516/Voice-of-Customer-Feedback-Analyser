"""Theme breakdown, comment search/drill-down, and mismatch detection (Member 3)."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Mapping, MutableMapping
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

ALLOWED_SENTIMENTS: tuple[str, ...] = ("Positive", "Neutral", "Negative")
SENTIMENT_ALIASES: dict[str, str] = {
    "positive": "Positive",
    "neutral": "Neutral",
    "mixed": "Neutral",
    "negative": "Negative",
}
DEFAULT_THEMES_PATH = Path(__file__).resolve().parent.parent / "prompts" / "themes.json"

MISMATCH_HIGH_RATING_NEG = "High Rating / Negative Sentiment"
MISMATCH_LOW_RATING_POS = "Low Rating / Positive Sentiment"
MISMATCH_HIGH_RATING_MIXED = "High Rating / Neutral Sentiment"


def load_themes(themes_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Load canonical theme definitions from prompts/themes.json."""
    path = Path(themes_path) if themes_path is not None else DEFAULT_THEMES_PATH
    payload = json.loads(path.read_text(encoding="utf-8"))
    return list(payload.get("themes", []))


def get_theme_names(themes_path: Path | str | None = None) -> list[str]:
    """Return ordered list of canonical theme names."""
    return [item["name"] for item in load_themes(themes_path)]


def normalize_feedback_df(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with normalized columns for downstream exploration."""
    normalized = df.copy()

    defaults: dict[str, Any] = {
        "feedback_id": "",
        "date": pd.NaT,
        "city": "Unknown",
        "channel": "Unknown",
        "rating": pd.NA,
        "comment": "",
        "sentiment": "Neutral",
        "theme": "Other",
    }
    for col, default_val in defaults.items():
        if col not in normalized.columns:
            normalized[col] = default_val

    normalized["feedback_id"] = normalized["feedback_id"].fillna("").astype(str).str.strip()
    normalized["city"] = (
        normalized["city"].fillna("").astype(str).str.strip().replace("", "Unknown")
    )
    normalized["channel"] = (
        normalized["channel"].fillna("").astype(str).str.strip().replace("", "Unknown")
    )
    normalized["comment"] = normalized["comment"].fillna("").astype(str).str.strip()
    raw_sentiment = normalized["sentiment"].fillna("").astype(str).str.strip()
    normalized["sentiment"] = raw_sentiment.map(
        lambda val: SENTIMENT_ALIASES.get(val.lower(), val.title() if val else "Neutral")
    )
    normalized["theme"] = (
        normalized["theme"].fillna("").astype(str).str.strip().replace("", "Other")
    )
    normalized["rating"] = pd.to_numeric(normalized["rating"], errors="coerce")
    normalized["date"] = pd.to_datetime(normalized["date"], errors="coerce")
    normalized["has_comment"] = normalized["comment"].str.len() > 0
    return normalized


def detect_mismatches(df: pd.DataFrame, *, include_mixed: bool = False) -> pd.DataFrame:
    """Flag rows where numeric star rating contradicts classified sentiment."""
    work = normalize_feedback_df(df)
    rating = work["rating"]
    sentiment = work["sentiment"]
    has_comment = work["has_comment"]

    mismatch_type = pd.Series("", index=work.index, dtype="object")
    high_neg_mask = has_comment & (rating >= 4) & (sentiment == "Negative")
    low_pos_mask = has_comment & (rating <= 2) & (sentiment == "Positive")

    mismatch_type = mismatch_type.mask(high_neg_mask, MISMATCH_HIGH_RATING_NEG)
    mismatch_type = mismatch_type.mask(low_pos_mask, MISMATCH_LOW_RATING_POS)

    if include_mixed:
        high_mixed_mask = has_comment & (rating >= 4) & (sentiment == "Neutral")
        mismatch_type = mismatch_type.mask(high_mixed_mask, MISMATCH_HIGH_RATING_MIXED)

    work["mismatch_type"] = mismatch_type
    work["is_mismatch"] = mismatch_type != ""
    return work


def get_mismatch_summary(df: pd.DataFrame, *, include_mixed: bool = False) -> dict[str, Any]:
    """Compute aggregate mismatch counts and breakdowns by type and theme."""
    work = detect_mismatches(df, include_mixed=include_mixed)
    total_rows = len(work)
    mismatches = work[work["is_mismatch"]]
    mismatch_count = len(mismatches)

    return {
        "total_rows": total_rows,
        "mismatch_count": mismatch_count,
        "mismatch_rate_pct": round((mismatch_count / total_rows) * 100, 1) if total_rows else 0.0,
        "by_type": mismatches["mismatch_type"].value_counts().to_dict(),
        "by_theme": mismatches["theme"].value_counts().to_dict(),
    }


def summarize_themes(
    df: pd.DataFrame,
    themes_path: Path | str | None = None,
    *,
    include_empty_themes: bool = False,
) -> pd.DataFrame:
    """Aggregate feedback volume, sentiment split, rating, and mismatches per theme."""
    columns = [
        "theme",
        "total_count",
        "share_pct",
        "positive_count",
        "neutral_count",
        "negative_count",
        "negative_share_pct",
        "avg_rating",
        "mismatch_count",
    ]
    work = detect_mismatches(df)
    if work.empty:
        return pd.DataFrame(columns=columns)

    total_rows = len(work)
    theme_order = get_theme_names(themes_path) if include_empty_themes else []
    observed_themes = work["theme"].dropna().unique().tolist()
    all_themes = list(dict.fromkeys(theme_order + observed_themes))

    rows: list[dict[str, Any]] = []
    for theme_name in all_themes:
        subset = work[work["theme"] == theme_name]
        count = len(subset)
        if count == 0 and not include_empty_themes:
            continue

        pos = int((subset["sentiment"] == "Positive").sum())
        neu = int((subset["sentiment"] == "Neutral").sum())
        neg = int((subset["sentiment"] == "Negative").sum())
        avg_rating = round(float(subset["rating"].mean()), 2) if subset["rating"].notna().any() else 0.0

        rows.append(
            {
                "theme": theme_name,
                "total_count": count,
                "share_pct": round((count / total_rows) * 100, 1) if total_rows else 0.0,
                "positive_count": pos,
                "neutral_count": neu,
                "negative_count": neg,
                "negative_share_pct": round((neg / count) * 100, 1) if count else 0.0,
                "avg_rating": avg_rating,
                "mismatch_count": int(subset["is_mismatch"].sum()),
            }
        )

    summary = pd.DataFrame(rows, columns=columns)
    if summary.empty:
        return summary
    return summary.sort_values(by=["total_count", "theme"], ascending=[False, True]).reset_index(
        drop=True
    )


def get_theme_samples(
    df: pd.DataFrame,
    theme: str,
    *,
    sentiment: str | None = None,
    limit: int = 5,
) -> pd.DataFrame:
    """Return traceable sample comments for a selected theme."""
    work = detect_mismatches(df)
    subset = work[work["theme"] == theme]
    if sentiment:
        subset = subset[subset["sentiment"] == sentiment]

    # Prefer non-empty comments and mismatches/most recent reviews for inspectability.
    subset = subset.sort_values(
        by=["has_comment", "is_mismatch", "date", "feedback_id"],
        ascending=[False, False, False, True],
    )
    sample_cols = [
        "feedback_id",
        "date",
        "city",
        "channel",
        "rating",
        "sentiment",
        "theme",
        "comment",
        "is_mismatch",
        "mismatch_type",
    ]
    return subset[sample_cols].head(max(0, limit)).reset_index(drop=True)


def _apply_isin_filter(
    df: pd.DataFrame, column: str, values: Iterable[Any] | None
) -> pd.DataFrame:
    if values is None:
        return df
    selected = list(values)
    if not selected:
        return df.iloc[0:0]
    return df[df[column].isin(selected)]


def filter_comments(
    df: pd.DataFrame,
    *,
    cities: Iterable[str] | None = None,
    channels: Iterable[str] | None = None,
    sentiments: Iterable[str] | None = None,
    themes: Iterable[str] | None = None,
    ratings: Iterable[int] | None = None,
    date_range: tuple[date | pd.Timestamp | None, date | pd.Timestamp | None] | None = None,
    search_query: str = "",
    mismatches_only: bool = False,
    exclude_empty_comments: bool = False,
) -> pd.DataFrame:
    """Filter feedback rows across metadata, classification, keyword, and mismatch criteria."""
    work = detect_mismatches(df)
    work = _apply_isin_filter(work, "city", cities)
    work = _apply_isin_filter(work, "channel", channels)
    work = _apply_isin_filter(work, "sentiment", sentiments)
    work = _apply_isin_filter(work, "theme", themes)
    work = _apply_isin_filter(work, "rating", ratings)

    if date_range is not None:
        start_dt, end_dt = date_range
        if start_dt is not None:
            work = work[work["date"] >= pd.Timestamp(start_dt).normalize()]
        if end_dt is not None:
            end_exclusive = pd.Timestamp(end_dt).normalize() + pd.Timedelta(days=1)
            work = work[work["date"] < end_exclusive]

    if exclude_empty_comments:
        work = work[work["has_comment"]]

    if mismatches_only:
        work = work[work["is_mismatch"]]

    query = search_query.strip()
    if query:
        mask = work["comment"].str.contains(query, case=False, regex=False, na=False) | work[
            "feedback_id"
        ].str.contains(query, case=False, regex=False, na=False)
        work = work[mask]

    return work.sort_values(by=["date", "feedback_id"], ascending=[False, True]).reset_index(
        drop=True
    )


def paginate_dataframe(
    df: pd.DataFrame, page: int = 1, page_size: int = 20
) -> tuple[pd.DataFrame, int, int]:
    """Slice a DataFrame into a 1-indexed page and return (page_df, total_pages, total_rows)."""
    total_rows = len(df)
    safe_page_size = max(1, page_size)
    total_pages = max(1, (total_rows + safe_page_size - 1) // safe_page_size)
    safe_page = min(max(1, page), total_pages)
    start = (safe_page - 1) * safe_page_size
    end = start + safe_page_size
    return df.iloc[start:end].reset_index(drop=True), total_pages, total_rows


def load_exploration_dataset(
    source: str = "auto",
    *,
    root_dir: Path | str | None = None,
) -> tuple[pd.DataFrame, str, bool]:
    """Load feedback for exploration from storage, evals/labelled.csv, or customer_feedback.csv."""
    base_dir = Path(root_dir) if root_dir is not None else Path(__file__).resolve().parent.parent

    if source in ("auto", "storage"):
        try:
            from voc import storage  # noqa: PLC0415

            for fn_name in (
                "get_analysed_df",
                "load_feedback",
                "get_all_feedback",
                "fetch_feedback",
                "read_feedback",
            ):
                fn = getattr(storage, fn_name, None)
                if callable(fn):
                    stored = fn()
                    if isinstance(stored, pd.DataFrame) and not stored.empty:
                        if "is_analysed" in stored.columns:
                            has_labels = bool(stored["is_analysed"].fillna(False).any())
                        else:
                            has_labels = {"sentiment", "theme"}.issubset(stored.columns) and bool(
                                stored["sentiment"].fillna("").astype(str).str.strip().ne("").any()
                            )
                        return detect_mismatches(stored), "SQLite Storage", has_labels
        except (ImportError, NotImplementedError, FileNotFoundError, OSError, sqlite3.Error):
            if source == "storage":
                raise

    if source in ("auto", "labelled"):
        labelled_path = base_dir / "evals" / "labelled.csv"
        if labelled_path.exists():
            labelled_df = pd.read_csv(labelled_path, keep_default_na=False)
            labelled_df = labelled_df.rename(
                columns={"expected_sentiment": "sentiment", "expected_theme": "theme"}
            )
            return detect_mismatches(labelled_df), "Labelled Preview (evals/labelled.csv)", True

    raw_path = base_dir / "customer_feedback.csv"
    if raw_path.exists():
        raw_df = pd.read_csv(raw_path, keep_default_na=False)
        return detect_mismatches(raw_df), "Raw CSV (customer_feedback.csv)", False

    return detect_mismatches(pd.DataFrame()), "Empty", False


def resolve_exploration_dataset(
    session_state: Mapping[str, Any],
    source: str = "auto",
    *,
    root_dir: Path | str | None = None,
) -> tuple[pd.DataFrame, str, bool]:
    """Prefer classified/uploaded DataFrames in session state before disk sources."""
    for key in ("classified_df", "feedback_df"):
        session_df = session_state.get(key)
        if isinstance(session_df, pd.DataFrame) and not session_df.empty:
            has_labels = {"sentiment", "theme"}.issubset(session_df.columns)
            return detect_mismatches(session_df), "Session State", has_labels

    return load_exploration_dataset(source, root_dir=root_dir)


def sync_multiselect_state(
    state: MutableMapping[str, Any],
    key: str,
    options: list[Any],
    *,
    override: Iterable[Any] | None = None,
) -> None:
    """Keep multiselect session-state values valid across drill-downs and source switches."""
    option_set = set(options)
    if override is not None:
        state[key] = [val for val in override if val in option_set]
        return
    if key not in state:
        state[key] = list(options)
        return
    state[key] = [val for val in state[key] if val in option_set]


def sync_bounded_int_state(
    state: MutableMapping[str, Any],
    key: str,
    *,
    min_value: int,
    max_value: int,
    default: int,
) -> None:
    """Clamp integer widget session state inside [min_value, max_value]."""
    current = state.get(key, default)
    try:
        val = int(current)
    except (TypeError, ValueError):
        val = default
    state[key] = min(max(val, min_value), max_value)


def sync_date_range_state(
    state: MutableMapping[str, Any],
    key: str,
    min_dt: date,
    max_dt: date,
) -> None:
    """Keep date_input session state bounded within [min_dt, max_dt]."""
    current = state.get(key)
    if not isinstance(current, (tuple, list)) or len(current) != 2:
        state[key] = (min_dt, max_dt)
        return
    start_dt, end_dt = current
    clamped_start = min(max(start_dt, min_dt), max_dt)
    clamped_end = max(min(end_dt, max_dt), clamped_start)
    state[key] = (clamped_start, clamped_end)




