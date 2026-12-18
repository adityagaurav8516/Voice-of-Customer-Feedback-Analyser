"""Shared DataFrame and session-state filtering utilities (Member 2)."""

import pandas as pd
import streamlit as st

FILTER_STATE_KEY = "filters"


def _unique_text_options(df: pd.DataFrame, column: str) -> list[str]:
    """Return sorted non-empty unique string values for a column."""
    if df.empty or column not in df.columns:
        return []
    values = df[column].dropna().astype(str).str.strip()
    return sorted(v for v in values.unique() if v != "")


def _unique_month_options(df: pd.DataFrame) -> list[str]:
    """Return sorted unique YYYY-MM strings extracted from the date column."""
    if df.empty or "date" not in df.columns:
        return []
    months = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m").dropna()
    return sorted(months.unique().tolist())


def _unique_rating_options(df: pd.DataFrame) -> list[int]:
    """Return sorted unique integer ratings from the rating column."""
    if df.empty or "rating" not in df.columns:
        return []
    ratings = pd.to_numeric(df["rating"], errors="coerce").dropna().astype(int)
    return sorted(ratings.unique().tolist())


def render_filters(df: pd.DataFrame) -> dict[str, object]:
    """Render sidebar filter selectboxes, save choices to session_state, and return them."""
    # Build option lists from the data, each prefixed with "All".
    filter_specs = [
        ("city", "City", ["All"] + _unique_text_options(df, "city")),
        ("channel", "Channel", ["All"] + _unique_text_options(df, "channel")),
        ("month", "Month", ["All"] + _unique_month_options(df)),
        ("sentiment", "Sentiment", ["All"] + _unique_text_options(df, "sentiment")),
        ("rating", "Rating", ["All"] + _unique_rating_options(df)),
    ]

    # Restore previously saved filter choices so selections persist across pages.
    saved = st.session_state.get(FILTER_STATE_KEY, {})
    if not isinstance(saved, dict):
        saved = {}

    choices: dict[str, object] = {}
    for field, label, options in filter_specs:
        widget_key = f"filter_{field}"
        # Initialize widget state from saved filters when missing or no longer valid.
        if widget_key not in st.session_state or st.session_state[widget_key] not in options:
            previous = saved.get(field, "All")
            st.session_state[widget_key] = previous if previous in options else "All"

        choices[field] = st.sidebar.selectbox(label, options, key=widget_key)

    # Persist the selected filter dictionary so other pages can reuse it.
    st.session_state[FILTER_STATE_KEY] = choices
    return choices


def apply_filters(df: pd.DataFrame, filters: dict[str, object] | None) -> pd.DataFrame:
    """Return only rows matching the chosen filter values ('All' means no filter)."""
    if df.empty or not filters:
        return df.copy()

    filtered = df.copy()

    for column in ("city", "channel"):
        value = filters.get(column, "All")
        if value is not None and value != "All" and column in filtered.columns:
            filtered = filtered[filtered[column].astype(str).str.strip() == str(value)]

    month = filters.get("month", "All")
    if month is not None and month != "All" and "date" in filtered.columns:
        row_months = pd.to_datetime(filtered["date"], errors="coerce").dt.strftime("%Y-%m")
        filtered = filtered[row_months == str(month)]

    sentiment = filters.get("sentiment", "All")
    if sentiment is not None and sentiment != "All" and "sentiment" in filtered.columns:
        row_sentiments = filtered["sentiment"].fillna("").astype(str).str.strip()
        filtered = filtered[row_sentiments == str(sentiment)]

    rating = filters.get("rating", "All")
    if rating is not None and rating != "All" and "rating" in filtered.columns:
        target_rating = pd.to_numeric(rating, errors="coerce")
        if pd.notna(target_rating):
            row_ratings = pd.to_numeric(filtered["rating"], errors="coerce")
            filtered = filtered[row_ratings == target_rating]

    return filtered

