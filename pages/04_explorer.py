"""Comment Explorer & mismatch detection screen (Member 3: Feedback Exploration Engineer)."""

from __future__ import annotations

import streamlit as st

from voc.explore import (
    ALLOWED_SENTIMENTS,
    filter_comments,
    get_mismatch_summary,
    paginate_dataframe,
    resolve_exploration_dataset,
    sync_bounded_int_state,
    sync_date_range_state,
    sync_multiselect_state,
)

st.set_page_config(page_title="Comment Explorer — QuickBite VoC", page_icon="🔎", layout="wide")
st.title("4. Comment Explorer & Mismatch Detection")
st.caption(
    "Search, filter, and inspect traceable customer feedback alongside rating–sentiment mismatches."
)

source_choice = st.sidebar.radio(
    "Data Source",
    options=["auto", "labelled", "raw"],
    format_func=lambda val: {
        "auto": "Auto (Storage -> Labelled Preview)",
        "labelled": "Labelled Preview (evals/labelled.csv)",
        "raw": "Raw CSV (customer_feedback.csv)",
    }[val],
    key="explorer_data_source",
)
df, source_label, is_classified = resolve_exploration_dataset(st.session_state, source_choice)
st.sidebar.caption(f"Loaded **{len(df)}** rows from `{source_label}`.")

if df.empty:
    st.warning("No feedback data found. Upload a CSV or check customer_feedback.csv.")
    st.stop()

if not is_classified:
    st.info(
        "Showing raw CSV rows without LLM sentiment/theme labels yet "
        "(mismatch detection requires Member 1's sentiment labels)."
    )

drilldown_theme = st.session_state.pop("explorer_theme", None)
all_themes = sorted(df["theme"].unique().tolist())
theme_override = [drilldown_theme] if drilldown_theme and drilldown_theme in all_themes else None

with st.sidebar:
    st.subheader("Explorer Filters")
    search_query = st.text_input("Search comment or feedback ID", value="", key="exp_search")
    mismatches_only = st.checkbox("Mismatches only", value=False, key="exp_mismatches_only")
    exclude_empty = st.checkbox("Hide empty comments", value=False, key="exp_hide_empty")

    cities = sorted(df["city"].unique().tolist())
    channels = sorted(df["channel"].unique().tolist())
    sentiment_options = list(ALLOWED_SENTIMENTS)
    rating_options = [1, 2, 3, 4, 5]

    sync_multiselect_state(st.session_state, "exp_cities", cities)
    sync_multiselect_state(st.session_state, "exp_channels", channels)
    sync_multiselect_state(st.session_state, "exp_themes", all_themes, override=theme_override)
    sync_multiselect_state(st.session_state, "exp_sentiments", sentiment_options)
    sync_multiselect_state(st.session_state, "exp_ratings", rating_options)

    selected_cities = st.multiselect("City", options=cities, key="exp_cities")
    selected_channels = st.multiselect("Channel", options=channels, key="exp_channels")
    selected_themes = st.multiselect("Theme", options=all_themes, key="exp_themes")
    selected_sentiments = st.multiselect(
        "Sentiment", options=sentiment_options, key="exp_sentiments"
    )
    selected_ratings = st.multiselect("Star Rating", options=rating_options, key="exp_ratings")

    valid_dates = df["date"].dropna()
    date_range = None
    if not valid_dates.empty:
        min_dt, max_dt = valid_dates.min().date(), valid_dates.max().date()
        sync_date_range_state(st.session_state, "exp_date_range", min_dt, max_dt)
        picked = st.date_input(
            "Date Range",
            min_value=min_dt,
            max_value=max_dt,
            key="exp_date_range",
        )
        if isinstance(picked, tuple) and len(picked) == 2:
            date_range = picked

filtered = filter_comments(
    df,
    cities=selected_cities,
    channels=selected_channels,
    sentiments=selected_sentiments,
    themes=selected_themes,
    ratings=None if len(selected_ratings) == len(rating_options) else selected_ratings,
    date_range=date_range,
    search_query=search_query,
    mismatches_only=mismatches_only,
    exclude_empty_comments=exclude_empty,
)

mismatch_summary = get_mismatch_summary(filtered)
empty_count = int((~filtered["has_comment"]).sum()) if not filtered.empty else 0
avg_rating = (
    round(float(filtered["rating"].mean()), 2)
    if not filtered.empty and filtered["rating"].notna().any()
    else 0.0
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Matching Reviews", len(filtered))
k2.metric(
    "Mismatches Found",
    mismatch_summary["mismatch_count"],
    f"{mismatch_summary['mismatch_rate_pct']}% of matches",
)
k3.metric("Avg Star Rating", f"{avg_rating:.2f} ★")
k4.metric("Empty Comments", empty_count)

if mismatch_summary["mismatch_count"] > 0:
    with st.expander("Mismatch Breakdown (by Type & Theme)", expanded=False):
        b1, b2 = st.columns(2)
        b1.write("**By Mismatch Type**")
        b1.json(mismatch_summary["by_type"])
        b2.write("**By Theme**")
        b2.json(mismatch_summary["by_theme"])

if filtered.empty:
    st.warning("No reviews match the current filter combination.")
    st.stop()

ctrl1, ctrl2 = st.columns([1, 3])
page_size = ctrl1.selectbox("Rows per page", options=[10, 20, 50, 100], index=1, key="exp_page_size")
total_pages = max(1, (len(filtered) + page_size - 1) // page_size)
sync_bounded_int_state(st.session_state, "exp_page", min_value=1, max_value=total_pages, default=1)
page = ctrl2.number_input("Page", min_value=1, max_value=total_pages, step=1, key="exp_page")

page_df, total_pages, total_rows = paginate_dataframe(filtered, page=int(page), page_size=page_size)
st.caption(f"Showing page {page} of {total_pages} ({total_rows} total matching rows)")

table_df = page_df.copy()
table_df["date"] = table_df["date"].dt.strftime("%Y-%m-%d").fillna("")
table_df["comment"] = table_df["comment"].replace("", "(empty comment)")

st.dataframe(
    table_df[
        [
            "feedback_id",
            "date",
            "city",
            "channel",
            "rating",
            "sentiment",
            "theme",
            "is_mismatch",
            "mismatch_type",
            "comment",
        ]
    ],
    width="stretch",
    hide_index=True,
)

export_df = filtered[
    [
        "feedback_id",
        "date",
        "city",
        "channel",
        "rating",
        "sentiment",
        "theme",
        "is_mismatch",
        "mismatch_type",
        "comment",
    ]
].copy()
export_df["date"] = export_df["date"].dt.strftime("%Y-%m-%d").fillna("")
st.download_button(
    "Download Filtered Reviews (CSV)",
    data=export_df.to_csv(index=False).encode("utf-8"),
    file_name="filtered_feedback.csv",
    mime="text/csv",
)
