"""Evaluation runner for sentiment macro-F1, theme accuracy, and Hinglish checks (Member 3)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from voc.explore import (
    ALLOWED_SENTIMENTS,
    DEFAULT_THEMES_PATH,
    SENTIMENT_ALIASES,
    detect_mismatches,
    get_theme_names,
)

DEFAULT_LABELLED_PATH = Path(__file__).resolve().parent / "labelled.csv"
TARGET_SENTIMENT_MACRO_F1 = 0.80
TARGET_THEME_ACCURACY = 0.80
TARGET_VALID_STRUCTURED_RATE = 1.00


def _parse_bool_series(series: pd.Series) -> pd.Series:
    """Convert bool or string boolean columns safely without treating 'False' as True."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    return series.fillna("").astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def evaluate_predictions(
    labelled_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    *,
    themes_path: Path | str | None = None,
) -> dict[str, Any]:
    """Compute evaluation metrics by aligning predictions with labelled ground truth."""
    required_pred_cols = {"feedback_id", "sentiment", "theme"}
    missing_cols = required_pred_cols - set(predictions_df.columns)
    if missing_cols:
        raise ValueError(f"predictions_df missing required columns: {sorted(missing_cols)}")

    if predictions_df["feedback_id"].duplicated().any():
        dupes = predictions_df.loc[
            predictions_df["feedback_id"].duplicated(), "feedback_id"
        ].tolist()
        raise ValueError(f"predictions_df contains duplicate feedback_id values: {dupes[:5]}")

    allowed_themes = set(get_theme_names(themes_path or DEFAULT_THEMES_PATH))
    allowed_sentiments = set(ALLOWED_SENTIMENTS)

    merged = labelled_df.merge(
        predictions_df[["feedback_id", "sentiment", "theme"]],
        on="feedback_id",
        how="left",
    )
    if merged.empty:
        return {
            "total_rows": 0,
            "sentiment_macro_f1": 0.0,
            "theme_accuracy": 0.0,
            "valid_structured_rate": 0.0,
            "hinglish_rows": 0,
            "hinglish_sentiment_macro_f1": None,
            "hinglish_theme_accuracy": None,
            "mismatch_detection_accuracy": 0.0,
            "targets_met": {
                "sentiment_macro_f1": False,
                "theme_accuracy": False,
                "valid_structured_rate": False,
            },
        }

    merged["sentiment"] = (
        merged["sentiment"]
        .fillna("")
        .astype(str)
        .str.strip()
        .map(lambda val: SENTIMENT_ALIASES.get(val.lower(), val))
    )
    merged["theme"] = merged["theme"].fillna("").astype(str).str.strip()

    valid_sentiment = merged["sentiment"].isin(allowed_sentiments)
    valid_theme = merged["theme"].isin(allowed_themes)
    valid_both = valid_sentiment & valid_theme
    valid_rate = float(valid_both.mean()) if len(merged) else 0.0

    sentiment_f1 = float(
        f1_score(
            merged["expected_sentiment"],
            merged["sentiment"],
            labels=list(ALLOWED_SENTIMENTS),
            average="macro",
            zero_division=0,
        )
    )
    theme_acc = float(accuracy_score(merged["expected_theme"], merged["theme"]))

    hinglish_df = merged[merged["language"] == "hinglish"]
    if hinglish_df.empty:
        hinglish_f1 = None
        hinglish_theme_acc = None
    else:
        hinglish_labels = sorted(hinglish_df["expected_sentiment"].unique().tolist())
        hinglish_f1 = float(
            f1_score(
                hinglish_df["expected_sentiment"],
                hinglish_df["sentiment"],
                labels=hinglish_labels,
                average="macro",
                zero_division=0,
            )
        )
        hinglish_theme_acc = float(
            accuracy_score(hinglish_df["expected_theme"], hinglish_df["theme"])
        )

    mismatch_checked = detect_mismatches(merged)
    expected_mismatch = _parse_bool_series(merged["is_mismatch"]).reset_index(drop=True)
    predicted_mismatch = mismatch_checked["is_mismatch"].astype(bool).reset_index(drop=True)
    mismatch_acc = float(accuracy_score(expected_mismatch, predicted_mismatch))

    return {
        "total_rows": int(len(merged)),
        "sentiment_macro_f1": round(sentiment_f1, 4),
        "theme_accuracy": round(theme_acc, 4),
        "valid_structured_rate": round(valid_rate, 4),
        "hinglish_rows": int(len(hinglish_df)),
        "hinglish_sentiment_macro_f1": round(hinglish_f1, 4) if hinglish_f1 is not None else None,
        "hinglish_theme_accuracy": (
            round(hinglish_theme_acc, 4) if hinglish_theme_acc is not None else None
        ),
        "mismatch_detection_accuracy": round(mismatch_acc, 4),
        "targets_met": {
            "sentiment_macro_f1": sentiment_f1 >= TARGET_SENTIMENT_MACRO_F1,
            "theme_accuracy": theme_acc >= TARGET_THEME_ACCURACY,
            "valid_structured_rate": valid_rate >= TARGET_VALID_STRUCTURED_RATE,
        },
    }


def load_labelled_dataset(path: Path | str | None = None) -> pd.DataFrame:
    """Load evals/labelled.csv with empty comments preserved as empty strings."""
    csv_path = Path(path) if path is not None else DEFAULT_LABELLED_PATH
    return pd.read_csv(csv_path, keep_default_na=False)


def _run_classifier_if_available(labelled_df: pd.DataFrame) -> pd.DataFrame:
    """Invoke Member 1's classifier when implemented; otherwise raise a clear error."""
    from voc import classify  # noqa: PLC0415

    for fn_name in ("classify_dataframe", "classify_feedback", "predict_dataframe"):
        fn = getattr(classify, fn_name, None)
        if callable(fn):
            return fn(labelled_df.copy())

    classify_batch_fn = getattr(classify, "classify_batch", None)
    if callable(classify_batch_fn):
        from voc.llm import call_llm  # noqa: PLC0415

        batch_size = getattr(classify, "DEFAULT_BATCH_SIZE", 15)
        non_empty = labelled_df[labelled_df["comment"].astype(str).str.strip() != ""]
        pending = [
            (str(row["feedback_id"]), str(row["comment"]))
            for _, row in non_empty.iterrows()
        ]
        pred_map: dict[str, tuple[str, str]] = {}
        for i in range(0, len(pending), batch_size):
            batch = pending[i : i + batch_size]
            for fid, _, sentiment, theme in classify_batch_fn(call_llm, batch):
                pred_map[fid] = (sentiment, theme)

        out = labelled_df[["feedback_id", "rating", "comment"]].copy()
        out["sentiment"] = out["feedback_id"].map(
            lambda fid: pred_map.get(str(fid), ("Neutral", "Other"))[0]
        )
        out["theme"] = out["feedback_id"].map(
            lambda fid: pred_map.get(str(fid), ("Neutral", "Other"))[1]
        )
        return out

    raise NotImplementedError(
        "Member 1 classifier not implemented yet in voc/classify.py. "
        "Pass --predictions <csv> or --self-check to run offline evaluation."
    )


def main() -> None:
    """CLI entrypoint for running offline evaluations."""
    parser = argparse.ArgumentParser(description="Run QuickBite VoC evaluation checks.")
    parser.add_argument(
        "--labelled",
        default=str(DEFAULT_LABELLED_PATH),
        help="Path to gold labelled CSV.",
    )
    parser.add_argument(
        "--predictions",
        default=None,
        help="Optional CSV with feedback_id, sentiment, theme columns.",
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Verify eval pipeline and mismatch detector using ground-truth labels.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any acceptance target is not met.",
    )
    args = parser.parse_args()

    labelled_df = load_labelled_dataset(args.labelled)

    if args.self_check:
        pred_df = labelled_df[["feedback_id", "rating", "comment"]].copy()
        pred_df["sentiment"] = labelled_df["expected_sentiment"]
        pred_df["theme"] = labelled_df["expected_theme"]
    elif args.predictions:
        pred_df = pd.read_csv(args.predictions, keep_default_na=False)
    else:
        pred_df = _run_classifier_if_available(labelled_df)

    report = evaluate_predictions(labelled_df, pred_df)
    print(json.dumps(report, indent=2))
    if args.strict and not all(report["targets_met"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
