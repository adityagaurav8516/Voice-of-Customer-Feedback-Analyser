"""Unit tests for Role 3 evaluation dataset and runner."""

from __future__ import annotations

from evals.run import evaluate_predictions, load_labelled_dataset
from voc.explore import get_theme_names


def test_labelled_csv_matches_canonical_themes_and_schema() -> None:
    labelled = load_labelled_dataset()
    allowed_themes = set(get_theme_names())

    assert len(labelled) >= 50
    assert set(labelled["expected_sentiment"]) == {"Positive", "Neutral", "Negative"}
    assert set(labelled["expected_theme"]).issubset(allowed_themes)
    assert (labelled["language"] == "hinglish").sum() >= 5
    assert labelled["is_mismatch"].astype(bool).sum() >= 5


def test_evaluate_predictions_perfect_and_invalid_outputs() -> None:
    labelled = load_labelled_dataset()

    perfect_preds = labelled[["feedback_id", "rating", "comment"]].copy()
    perfect_preds["sentiment"] = labelled["expected_sentiment"]
    perfect_preds["theme"] = labelled["expected_theme"]

    report = evaluate_predictions(labelled, perfect_preds)
    assert report["sentiment_macro_f1"] == 1.0
    assert report["theme_accuracy"] == 1.0
    assert report["valid_structured_rate"] == 1.0
    assert report["mismatch_detection_accuracy"] == 1.0
    assert all(report["targets_met"].values())

    bad_preds = perfect_preds.copy()
    bad_preds.loc[bad_preds.index[0], "theme"] = "InventedTheme"
    bad_report = evaluate_predictions(labelled, bad_preds)
    assert bad_report["valid_structured_rate"] < 1.0
    assert bad_report["targets_met"]["valid_structured_rate"] is False
