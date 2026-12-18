"""End-to-end integration tests wiring Member 1, 2, 3, and 4 modules together."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from evals.run import evaluate_predictions, load_labelled_dataset
from voc import classify, explore, filters, metrics, storage, summary


def test_storage_to_explore_metrics_and_summary_pipeline(tmp_path: Path) -> None:
    """Analysed rows in SQLite should flow through explore, filters, metrics, and summary."""
    db_path = tmp_path / "test_voc.db"
    conn = storage.get_conn(db_path)
    try:
        csv_path = Path(__file__).resolve().parent.parent / "customer_feedback.csv"
        raw_df, report = storage.load_csv(csv_path)
        assert report["total_rows"] == 200
        storage.save_feedback(conn, raw_df)

        # Before analysis: storage reports unanalysed rows; explore marks has_labels=False.
        unanalysed = storage.get_analysed_df(conn)
        assert len(unanalysed) == 200
        assert not unanalysed["is_analysed"].any()

        # Simulate Member 1 batch classification caching using labelled rows.
        labelled = load_labelled_dataset()
        sample_rows = []
        for _, row in labelled.iterrows():
            comment = str(row["comment"]).strip()
            if not comment:
                continue
            sentiment = str(row["expected_sentiment"]).lower()
            if sentiment == "neutral":
                sentiment = "mixed"
            sample_rows.append(
                (storage.comment_hash(comment), comment, sentiment, row["expected_theme"])
            )
        storage.save_results(conn, sample_rows, "test:mock")

        analysed = storage.get_analysed_df(conn)
        assert analysed["is_analysed"].any()

        # Verify explore normalizes Member 1's "mixed" -> "Neutral" and detects mismatches.
        explored = explore.detect_mismatches(analysed)
        assert "Neutral" in set(explored["sentiment"])
        assert "Mixed" not in set(explored["sentiment"])
        assert explored["is_mismatch"].sum() >= 1

        # Verify Member 2 filters + metrics work on analysed subset.
        ready_df = analysed[analysed["is_analysed"]].copy()
        filtered = filters.apply_filters(ready_df, {"city": "Hyderabad", "channel": "All"})
        assert not filtered.empty
        split_df = metrics.sentiment_split(filtered)
        assert not split_df.empty

        # Verify Member 4 summary metrics + report accept both Member 1 ("mixed") and Role 3 ("Neutral").
        m = summary.metrics(ready_df)
        assert m["total"] > 0
        assert len(m["issues"]) > 0
        fake_answer = {
            "overview": "Customers report delivery and payment friction.",
            "issues": [
                {
                    "id": issue["id"],
                    "finding": "Multiple complaints recorded.",
                    "action": "Investigate root cause immediately.",
                }
                for issue in m["issues"]
            ],
        }
        rendered = summary.report(m, fake_answer)
        assert "QuickBite | Executive summary" in rendered

        # Also accept exported Role 3 "Neutral" sentiment in summary.metrics.
        neutral_df = ready_df.copy()
        neutral_df["sentiment"] = neutral_df["sentiment"].replace({"mixed": "Neutral"})
        assert summary.metrics(neutral_df)["mixed"] == m["mixed"]
    finally:
        conn.close()


def test_evals_accepts_member1_lowercase_and_mixed_predictions() -> None:
    """evals/run.py should map Member 1's positive/negative/mixed labels cleanly."""
    labelled = load_labelled_dataset()
    preds = labelled[["feedback_id", "rating", "comment"]].copy()
    preds["sentiment"] = labelled["expected_sentiment"].replace({"Neutral": "mixed"}).str.lower()
    preds["theme"] = labelled["expected_theme"]

    report = evaluate_predictions(labelled, preds)
    assert report["sentiment_macro_f1"] == 1.0
    assert report["theme_accuracy"] == 1.0
    assert report["valid_structured_rate"] == 1.0
    assert all(report["targets_met"].values())


def test_evals_invokes_member1_classify_batch_with_mock_llm() -> None:
    """evals.run._run_classifier_if_available should wire cleanly to voc.classify.classify_batch."""
    from evals.run import _run_classifier_if_available

    labelled = load_labelled_dataset().head(3).copy()

    def fake_call_llm(prompt: str) -> str:
        import json

        results = []
        for idx, (_, row) in enumerate(labelled.iterrows(), 1):
            if str(row["comment"]).strip():
                sent = "mixed" if row["expected_sentiment"] == "Neutral" else row["expected_sentiment"].lower()
                results.append({"id": idx, "sentiment": sent, "theme": row["expected_theme"]})
        return json.dumps({"results": results})

    with patch("voc.llm.call_llm", side_effect=fake_call_llm):
        pred_df = _run_classifier_if_available(labelled)

    assert len(pred_df) == 3
    report = evaluate_predictions(labelled, pred_df)
    assert report["valid_structured_rate"] == 1.0


def test_classify_prompt_has_no_todo_header() -> None:
    """prompts/classify.txt should not send TODO placeholders to the LLM."""
    batch = [("h1", "Food was great")]
    prompt = classify.build_prompt(batch)
    assert "TODO" not in prompt


def test_all_six_streamlit_pages_render_without_exceptions(tmp_path: Path) -> None:
    """All Streamlit pages should boot without exceptions on an isolated DB."""
    repo_root = Path(__file__).resolve().parent.parent
    isolated_db = tmp_path / "app_test.db"

    with patch.object(storage, "DB_PATH", isolated_db):
        for rel in (
            "app.py",
            "pages/01_upload.py",
            "pages/02_dashboard.py",
            "pages/03_themes.py",
            "pages/04_explorer.py",
            "pages/05_summary.py",
        ):
            at = AppTest.from_file(repo_root / rel).run(timeout=10)
            assert not at.exception, f"{rel} raised: {at.exception}"


def test_llm_settings_autodetects_gemini_and_reads_secrets() -> None:
    """voc.llm.settings should auto-detect Gemini when only GEMINI_API_KEY is configured."""
    import os
    import streamlit as st
    from voc import llm

    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in {
            "LLM_PROVIDER",
            "OPENAI_API_KEY",
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "LLM_MODEL",
            "OPENAI_MODEL",
            "GEMINI_MODEL",
        }
    }
    clean_env["GEMINI_API_KEY"] = "test-gemini-key"
    clean_env["GEMINI_MODEL"] = "gemini-3.5-flash-lite"

    with patch.dict(os.environ, clean_env, clear=True), patch.object(
        llm, "_sync_streamlit_secrets"
    ):
        provider, key, model = llm.settings()
        assert provider == "gemini"
        assert key == "test-gemini-key"
        assert model == "gemini-3.5-flash-lite"

    # Also test Streamlit secrets fallback when os.environ has no keys.
    secret_env = {k: v for k, v in clean_env.items() if k not in {"GEMINI_API_KEY", "GEMINI_MODEL"}}
    fake_secrets = {"GEMINI_API_KEY": "secret-gemini-key"}
    with patch.dict(os.environ, secret_env, clear=True), patch.object(
        st, "secrets", fake_secrets
    ):
        provider, key, model = llm.settings()
        assert provider == "gemini"
        assert key == "secret-gemini-key"
        assert model == "gemini-3.5-flash-lite"

