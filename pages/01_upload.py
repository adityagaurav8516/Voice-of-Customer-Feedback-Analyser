"""Screen 1 - Upload & Analyse (Member 1)."""
from contextlib import closing

import streamlit as st

from voc import classify, storage
from voc.llm import call_llm, model_name, render_api_key_sidebar

st.title("Upload & Analyse")
st.caption("Upload the feedback CSV, then let the AI tag every comment with a sentiment and a theme.")
render_api_key_sidebar()

with closing(storage.get_conn()) as conn:
    # ---------- 1. upload ----------
    uploaded = st.file_uploader("Upload customer_feedback.csv", type="csv")
    if uploaded is not None:
        try:
            df, report = storage.load_csv(uploaded)
        except storage.CSVError as e:
            st.error(f"Upload blocked: {e}")
            st.stop()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows", report["total_rows"])
        c2.metric("Empty comments (skipped)", report["empty_comments"])
        c3.metric("Valid comments", report["valid_comments"])
        c4.metric("Distinct comments", report["distinct_comments"])

        if st.button("Save this upload", type="primary"):
            storage.save_feedback(conn, df)
            st.success(f"Saved {report['total_rows']} rows. Now run the analysis below.")

    # ---------- 2. analysis (state comes from SQLite, so it survives a refresh) ----------
    s = storage.status(conn)
    if s["total_rows"] == 0:
        st.info("No feedback saved yet. Upload the CSV and click **Save this upload**.")
        st.stop()

    st.subheader("AI analysis")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", s["total_rows"])
    c2.metric("Empty comments (skipped)", s["empty_comments"])
    c3.metric("Analysed", f"{s['analysed_rows']} / {s['valid_comments']}")
    c4.metric("Distinct comments to send", s["pending_distinct"])

    batch_size = st.number_input("Comments per API call", 1, 50, classify.DEFAULT_BATCH_SIZE)
    n_calls = -(-s["pending_distinct"] // batch_size)  # ceiling division
    st.caption(f"Identical comments are sent once and cached. This run needs **{n_calls}** "
               f"API call(s) · model: `{model_name()}`")

    if st.button("Run AI analysis", disabled=s["pending_distinct"] == 0):
        bar = st.progress(0.0, text="Sending batch 1…")
        summary = classify.run_classification(
            conn, call_llm, model_name(), batch_size=batch_size,
            on_progress=lambda n, total: bar.progress(n / total, text=f"Batch {n} of {total} done"),
        )
        st.session_state["last_run"] = summary
        st.rerun()

    if s["pending_distinct"] == 0:
        st.success(f"All {s['valid_comments']} valid comments are analysed. "
                   "Running again makes 0 API calls (everything is cached).")

    run = st.session_state.get("last_run")
    if run:
        st.write(f"Last run: {run['api_calls_ok']} of {run['batches']} API call(s) succeeded, "
                 f"{run['analysed']} new distinct comments analysed.")
        for msg in run["errors"]:
            st.error(msg)
        if run["errors"]:
            st.warning("Saved results are kept. Click **Run AI analysis** again to retry only what is left.")

    # ---------- 3. preview ----------
    st.subheader("Preview")
    df = storage.get_analysed_df(conn)
    show_mismatch = st.toggle(f"Only rating/sentiment mismatches ({int(df['is_mismatch'].sum())})")
    if show_mismatch:
        df = df[df["is_mismatch"]]
    st.dataframe(df[["feedback_id", "date", "city", "channel", "rating", "comment",
                     "sentiment", "theme", "is_mismatch"]],
                              hide_index=True, width="stretch")