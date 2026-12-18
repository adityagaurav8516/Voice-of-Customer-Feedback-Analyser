"""Analytics dashboard screen (Member 2: Analytics Engineer)."""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from voc import storage
from voc.filters import apply_filters, render_filters
from voc.metrics import counts_by, monthly_trend, rating_distribution, sentiment_split


def _plot_bar(
    data: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    categorical_x: bool = False,
) -> None:
    """Render a Plotly bar chart in Streamlit."""
    fig = px.bar(data, x=x, y=y, title=title)
    if categorical_x:
        # Keep x-axis ticks as discrete labels (e.g., YYYY-MM months or 1-5 ratings).
        fig.update_xaxes(type="category")
    st.plotly_chart(fig, width="stretch")


st.title("Insights Dashboard")

df = storage.get_analysed_df()
if df.empty:
    data_path = Path(__file__).resolve().parent.parent / "customer_feedback.csv"
    df = pd.read_csv(data_path)
    for col in ("sentiment", "theme"):
        if col not in df.columns:
            df[col] = ""
    st.sidebar.caption("Source: `customer_feedback.csv` (upload via Upload & Analyse for SQLite)")
else:
    st.sidebar.caption(f"Source: `SQLite ({len(df)} rows)`")

# Render shared sidebar filters and filter the dataset.
filters = render_filters(df)
filtered_df = apply_filters(df, filters)

if filtered_df.empty:
    st.warning("No comments match these filters.")
    st.stop()

# Compute deterministic KPI metrics from the filtered DataFrame.
total_comments = len(filtered_df)
empty_comments = int(filtered_df["comment"].fillna("").astype(str).str.strip().eq("").sum())
avg_rating = pd.to_numeric(filtered_df["rating"], errors="coerce").mean()
sentiment_df = sentiment_split(filtered_df)

# Display KPI cards; include % Negative only when sentiment values are present.
kpi_cols = st.columns(4 if not sentiment_df.empty else 3)
kpi_cols[0].metric("Total Comments", total_comments)
kpi_cols[1].metric("Empty Comments", empty_comments)
kpi_cols[2].metric("Average Rating", f"{avg_rating:.2f}" if pd.notna(avg_rating) else "N/A")

if not sentiment_df.empty:
    neg_rows = sentiment_df[sentiment_df["sentiment"].str.lower() == "negative"]
    neg_pct = float(neg_rows["percent"].iloc[0]) if not neg_rows.empty else 0.0
    kpi_cols[3].metric("% Negative", f"{neg_pct:.1f}%")

# Render Plotly bar charts using the filtered data.
col1, col2 = st.columns(2)
with col1:
    _plot_bar(rating_distribution(filtered_df), "rating", "count", "Rating Distribution", categorical_x=True)
with col2:
    _plot_bar(monthly_trend(filtered_df), "month", "count", "Monthly Trend", categorical_x=True)

col3, col4 = st.columns(2)
with col3:
    _plot_bar(counts_by(filtered_df, "city"), "city", "count", "Feedback by City")
with col4:
    _plot_bar(counts_by(filtered_df, "channel"), "channel", "count", "Feedback by Channel")

if sentiment_df.empty:
    st.info("Sentiment appears after analysis on the Upload page.")
else:
    _plot_bar(sentiment_df, "sentiment", "count", "Sentiment Split")

