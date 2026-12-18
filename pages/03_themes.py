"""Themes exploration screen (Member 3: Feedback Exploration Engineer)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from voc.explore import (
    ALLOWED_SENTIMENTS,
    filter_comments,
    get_mismatch_summary,
    get_theme_samples,
    resolve_exploration_dataset,
    summarize_themes,
    sync_date_range_state,
    sync_multiselect_state,
)

st.set_page_config(page_title="Themes — QuickBite VoC", page_icon="🏷️", layout="wide")
st.title("3. Themes")
st.caption("Explore customer feedback themes, sentiment splits, mismatches, and traceable samples.")

source_choice = st.sidebar.radio(
    "Data Source",
    options=["auto", "labelled", "raw"],
    format_func=lambda val: {
        "auto": "Auto (Storage -> Labelled Preview)",
        "labelled": "Labelled Preview (evals/labelled.csv)",
        "raw": "Raw CSV (customer_feedback.csv)",
    }[val],
    key="themes_data_source",
)
df, source_label, is_classified = resolve_exploration_dataset(st.session_state, source_choice)
st.sidebar.caption(f"Loaded **{len(df)}** rows from `{source_label}`.")

if df.empty:
    st.warning("No feedback data found. Upload a CSV or check customer_feedback.csv.")
    st.stop()

if not is_classified:
    st.info(
        "Showing raw CSV rows without LLM sentiment/theme labels yet "
        "(defaulting to Neutral / Other until Member 1's classifier runs)."
    )

with st.sidebar:
    st.subheader("Filters")
    cities = sorted(df["city"].unique().tolist())
    channels = sorted(df["channel"].unique().tolist())
    sentiment_options = list(ALLOWED_SENTIMENTS)

    sync_multiselect_state(st.session_state, "themes_cities", cities)
    sync_multiselect_state(st.session_state, "themes_channels", channels)
    sync_multiselect_state(st.session_state, "themes_sentiments", sentiment_options)

    selected_cities = st.multiselect("City", options=cities, key="themes_cities")
    selected_channels = st.multiselect("Channel", options=channels, key="themes_channels")
    selected_sentiments = st.multiselect(
        "Sentiment", options=sentiment_options, key="themes_sentiments"
    )
    exclude_empty = st.checkbox("Hide empty comments", value=False, key="themes_hide_empty")

    valid_dates = df["date"].dropna()
    date_range = None
    if not valid_dates.empty:
        min_dt, max_dt = valid_dates.min().date(), valid_dates.max().date()
        sync_date_range_state(st.session_state, "themes_date_range", min_dt, max_dt)
        picked = st.date_input(
            "Date Range", min_value=min_dt, max_value=max_dt, key="themes_date_range"
        )
        if isinstance(picked, tuple) and len(picked) == 2:
            date_range = picked

filtered = filter_comments(
    df,
    cities=selected_cities,
    channels=selected_channels,
    sentiments=selected_sentiments,
    date_range=date_range,
    exclude_empty_comments=exclude_empty,
)

if filtered.empty:
    st.warning("No feedback matches the selected filters.")
    st.stop()

theme_summary = summarize_themes(filtered)
mismatch_info = get_mismatch_summary(filtered)
worst_theme_row = theme_summary.sort_values(
    by=["negative_share_pct", "negative_count"], ascending=[False, False]
).iloc[0]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Filtered Reviews", len(filtered))
col2.metric("Active Themes", len(theme_summary))
col3.metric(
    "Highest Negativity Theme",
    str(worst_theme_row["theme"]),
    f"{worst_theme_row['negative_share_pct']}% negative",
)
col4.metric(
    "Rating–Sentiment Mismatches",
    mismatch_info["mismatch_count"],
    f"{mismatch_info['mismatch_rate_pct']}% of filtered",
)

chart_left, chart_right = st.columns(2)

with chart_left:
    long_df = theme_summary.melt(
        id_vars="theme",
        value_vars=["positive_count", "neutral_count", "negative_count"],
        var_name="sentiment_col",
        value_name="count",
    )
    long_df["sentiment"] = long_df["sentiment_col"].map(
        {
            "positive_count": "Positive",
            "neutral_count": "Neutral",
            "negative_count": "Negative",
        }
    )
    fig_stack = px.bar(
        long_df,
        x="count",
        y="theme",
        color="sentiment",
        orientation="h",
        title="Volume & Sentiment Split by Theme",
        color_discrete_map={
            "Positive": "#2e7d32",
            "Neutral": "#ed6c02",
            "Negative": "#d32f2f",
        },
        category_orders={"theme": theme_summary["theme"].tolist()},
    )
    fig_stack.update_layout(yaxis_title="", xaxis_title="Reviews", legend_title="Sentiment")
    st.plotly_chart(fig_stack, use_container_width=True)

with chart_right:
    fig_neg = px.bar(
        theme_summary.sort_values("negative_share_pct", ascending=True),
        x="negative_share_pct",
        y="theme",
        orientation="h",
        text="negative_share_pct",
        title="Negative Share (%) by Theme",
        color="negative_share_pct",
        color_continuous_scale="Reds",
    )
    fig_neg.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_neg.update_layout(yaxis_title="", xaxis_title="Negative Share (%)", coloraxis_showscale=False)
    st.plotly_chart(fig_neg, use_container_width=True)

st.subheader("Theme Breakdown")
st.dataframe(
    theme_summary.rename(
        columns={
            "theme": "Theme",
            "total_count": "Reviews",
            "share_pct": "Share %",
            "positive_count": "Positive",
            "neutral_count": "Neutral",
            "negative_count": "Negative",
            "negative_share_pct": "Negative %",
            "avg_rating": "Avg Rating",
            "mismatch_count": "Mismatches",
        }
    ),
    use_container_width=True,
    hide_index=True,
)

st.subheader("Theme Drill-Down & Traceable Samples")
ctrl1, ctrl2, ctrl3 = st.columns([2, 1, 1])
selected_theme = ctrl1.selectbox("Inspect Theme", options=theme_summary["theme"].tolist())
sample_sentiment = ctrl2.selectbox("Filter Samples by Sentiment", options=["All", *ALLOWED_SENTIMENTS])
sample_limit = ctrl3.number_input("Samples to Show", min_value=1, max_value=25, value=5, step=1)

samples = get_theme_samples(
    filtered,
    selected_theme,
    sentiment=None if sample_sentiment == "All" else sample_sentiment,
    limit=int(sample_limit),
)

if samples.empty:
    st.info("No matching sample comments for that theme/sentiment combination.")
else:
    display_samples = samples.copy()
    display_samples["date"] = display_samples["date"].dt.strftime("%Y-%m-%d").fillna("")
    st.dataframe(
        display_samples[
            [
                "feedback_id",
                "date",
                "city",
                "channel",
                "rating",
                "sentiment",
                "is_mismatch",
                "mismatch_type",
                "comment",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

if st.button(f"Open '{selected_theme}' in Comment Explorer →", type="primary"):
    st.session_state["explorer_theme"] = selected_theme
    st.switch_page("pages/04_explorer.py")
