"""Storage (Member 1): CSV ingestion + SQLite database + classification cache.

Tables
  feedback        one row per CSV row (replaced on every upload)
  analysis_cache  one row per DISTINCT comment text, keyed by comment_hash.
                  Never cleared on upload, so a comment is never analysed twice.

Other members only need:   from voc.storage import get_analysed_df
"""
import hashlib
import sqlite3
from pathlib import Path

import pandas as pd

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "quickbite.db"
REQUIRED_COLUMNS = ["feedback_id", "date", "city", "channel", "rating", "comment"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    feedback_id  TEXT PRIMARY KEY,
    date         TEXT NOT NULL,
    city         TEXT NOT NULL,
    channel      TEXT NOT NULL,
    rating       INTEGER NOT NULL,
    comment      TEXT NOT NULL DEFAULT '',
    comment_hash TEXT              -- NULL when the comment is empty
);
CREATE TABLE IF NOT EXISTS analysis_cache (
    comment_hash TEXT PRIMARY KEY,
    comment      TEXT NOT NULL,
    sentiment    TEXT NOT NULL,
    theme        TEXT NOT NULL,
    model        TEXT NOT NULL,
    analysed_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


class CSVError(Exception):
    """The uploaded file breaks a rule. str(e) is shown to the user."""


# ---------- database ----------
def get_conn(db_path=None):
    db_path = db_path or DB_PATH
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.executescript(SCHEMA)
    return conn


# ---------- CSV ingestion ----------
def normalise(comment):
    """lower-case and collapse spaces so 'Late!' and ' late! ' share one cache entry"""
    return " ".join(str(comment).strip().lower().split())


def comment_hash(comment):
    return hashlib.sha256(normalise(comment).encode("utf-8")).hexdigest()[:16]


def load_csv(file):
    """Read and validate the CSV. Returns (df, report). Raises CSVError with a clear message."""
    try:
        df = pd.read_csv(file, dtype=str, keep_default_na=False)
    except Exception as e:
        raise CSVError(f"Could not read the file as CSV ({e}).")

    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise CSVError(f"Missing column(s): {', '.join(missing)}. "
                       f"Expected: {', '.join(REQUIRED_COLUMNS)}.")
    if df.empty:
        raise CSVError("The file has no rows.")

    df = df[REQUIRED_COLUMNS].apply(lambda s: s.str.strip())

    if df["feedback_id"].duplicated().any():
        dups = df.loc[df["feedback_id"].duplicated(), "feedback_id"].tolist()
        raise CSVError(f"Duplicate feedback_id values: {', '.join(dups[:5])}.")

    ratings = pd.to_numeric(df["rating"], errors="coerce")
    bad = df.loc[~ratings.isin([1, 2, 3, 4, 5]), "feedback_id"].tolist()
    if bad:
        raise CSVError(f"Rating must be 1-5. Bad rows: {', '.join(bad[:5])}.")
    df["rating"] = ratings.astype(int)

    is_empty = df["comment"] == ""
    df["comment_hash"] = df["comment"].map(comment_hash).where(~is_empty, None)

    report = {
        "total_rows": len(df),
        "empty_comments": int(is_empty.sum()),
        "valid_comments": int((~is_empty).sum()),
        "distinct_comments": int(df.loc[~is_empty, "comment_hash"].nunique()),
    }
    return df, report


def save_feedback(conn, df):
    """Replace the feedback table with this upload. The cache is kept."""
    with conn:
        conn.execute("DELETE FROM feedback")
        conn.executemany(
            "INSERT INTO feedback VALUES (?,?,?,?,?,?,?)",
            df[REQUIRED_COLUMNS + ["comment_hash"]].itertuples(index=False, name=None),
        )


# ---------- cache ----------
def pending_comments(conn):
    """Distinct non-empty comments NOT in the cache yet: [(hash, text)]"""
    return conn.execute(
        """SELECT f.comment_hash, MIN(f.comment)
           FROM feedback f
           LEFT JOIN analysis_cache a ON a.comment_hash = f.comment_hash
           WHERE f.comment_hash IS NOT NULL AND a.comment_hash IS NULL
           GROUP BY f.comment_hash
           ORDER BY MIN(f.feedback_id)"""
    ).fetchall()


def save_results(conn, results, model):
    """results: [(hash, comment, sentiment, theme)]. INSERT OR IGNORE = never overwrite."""
    with conn:
        conn.executemany(
            "INSERT OR IGNORE INTO analysis_cache (comment_hash, comment, sentiment, theme, model) "
            "VALUES (?,?,?,?,?)",
            [(h, c, s, t, model) for h, c, s, t in results],
        )


def status(conn):
    total, empty, analysed = (x or 0 for x in conn.execute(
        """SELECT COUNT(*),
                  SUM(f.comment_hash IS NULL),
                  SUM(f.comment_hash IS NOT NULL AND a.comment_hash IS NOT NULL)
           FROM feedback f LEFT JOIN analysis_cache a ON a.comment_hash = f.comment_hash"""
    ).fetchone())
    return {"total_rows": total, "empty_comments": empty,
            "valid_comments": total - empty, "analysed_rows": analysed,
            "pending_distinct": len(pending_comments(conn))}


# ---------- what every other module reads ----------
def get_analysed_df(conn=None):
    """All feedback rows joined to their AI result.

    Columns: feedback_id, date, month, city, channel, rating, comment,
             is_empty, sentiment, theme, is_analysed, is_mismatch
    sentiment/theme are None for empty or not-yet-analysed comments.
    """
    own_conn = conn is None
    conn = conn or get_conn()
    try:
        df = pd.read_sql_query(
            """SELECT f.feedback_id, f.date, f.city, f.channel, f.rating, f.comment,
                      a.sentiment, a.theme
               FROM feedback f
               LEFT JOIN analysis_cache a ON a.comment_hash = f.comment_hash
               ORDER BY f.date, f.feedback_id""",
            conn,
        )
    finally:
        if own_conn:
            conn.close()

    df["month"] = df["date"].str[:7]  # "2026-09"
    df["is_empty"] = df["comment"].str.strip() == ""
    df["is_analysed"] = df["sentiment"].notna()
    norm_sentiment = df["sentiment"].fillna("").astype(str).str.strip().str.lower()
    df["is_mismatch"] = (~df["is_empty"]) & (
        ((df["rating"] >= 4) & (norm_sentiment == "negative"))
        | ((df["rating"] <= 2) & (norm_sentiment == "positive"))
    )
    return df