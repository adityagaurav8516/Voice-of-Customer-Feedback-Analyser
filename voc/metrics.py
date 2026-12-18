"""Deterministic KPI and chart metric calculations (Member 2)."""

import pandas as pd


def sentiment_split(df: pd.DataFrame) -> pd.DataFrame:
    """Return count and percent per sentiment, ignoring empty sentiment values."""
    if df.empty or "sentiment" not in df.columns:
        return pd.DataFrame(columns=["sentiment", "count", "percent"])

    # Ignore missing or blank sentiments (e.g. unanalysed rows).
    sentiments = df["sentiment"].fillna("").astype(str).str.strip()
    sentiments = sentiments[sentiments != ""]
    if sentiments.empty:
        return pd.DataFrame(columns=["sentiment", "count", "percent"])

    counts = sentiments.value_counts().reset_index()
    counts.columns = ["sentiment", "count"]
    counts["percent"] = (counts["count"] / counts["count"].sum() * 100).round(1)
    return counts


def rating_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Return counts for ratings 1 to 5, including ratings with zero rows."""
    ratings = (
        pd.to_numeric(df["rating"], errors="coerce").dropna().astype(int)
        if not df.empty and "rating" in df.columns
        else pd.Series(dtype=int)
    )
    # Reindex over 1..5 so ratings with zero counts are still included.
    counts = ratings.value_counts().reindex([1, 2, 3, 4, 5], fill_value=0)
    return pd.DataFrame({"rating": counts.index, "count": counts.values.astype(int)})


def monthly_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Return number of comments per YYYY-MM month in date order."""
    if df.empty or "date" not in df.columns:
        return pd.DataFrame(columns=["month", "count"])

    months = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m").dropna()
    if months.empty:
        return pd.DataFrame(columns=["month", "count"])

    # Sort by YYYY-MM index so months appear in chronological order.
    counts = months.value_counts().sort_index().reset_index()
    counts.columns = ["month", "count"]
    return counts


def counts_by(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Return count per non-empty value of a column, sorted highest first."""
    if df.empty or column not in df.columns:
        return pd.DataFrame(columns=[column, "count"])

    values = df[column].dropna()
    # Exclude blank strings (e.g. unanalysed theme/sentiment entries).
    values = values[values.astype(str).str.strip() != ""]
    if values.empty:
        return pd.DataFrame(columns=[column, "count"])

    counts = values.value_counts().reset_index()
    counts.columns = [column, "count"]
    return counts

