"""Classification (Member 1): sentiment + theme for every valid comment, batched and cached.

run_classification():
  1. pending_comments() -> distinct comments NOT in the cache
  2. split them into batches of BATCH_SIZE
  3. ONE LLM call per batch (prompt from prompts/classify.txt)
  4. validate the answer with Pydantic (sentiment and theme must be from the fixed lists)
  5. save the batch to the cache straight away
"""
import json
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError, field_validator

from voc import storage
from voc.llm import LLMBadOutput, LLMError, LLMRateLimit

PROMPTS = Path(__file__).resolve().parent.parent / "prompts"
# _config = json.loads((PROMPTS / "themes.json").read_text(encoding="utf-8"))
# THEMES = {t["name"]: t["hint"] for t in _config["themes"]}
# THEME_NAMES = list(THEMES)
# SENTIMENTS = _config["sentiments"]
_config = json.loads((PROMPTS / "themes.json").read_text(encoding="utf-8"))
# themes can be plain names ["Delivery time", ...] or objects [{"name": ..., "description": ...}]
_themes = _config["themes"] if isinstance(_config, dict) else _config
THEMES = {}
for t in _themes:
    if isinstance(t, str):
        THEMES[t] = ""
    else:
        THEMES[t["name"]] = t.get("hint") or t.get("description", "")
THEME_NAMES = list(THEMES)
SENTIMENTS = ["positive", "negative", "mixed"]  # fixed by the brief

DEFAULT_BATCH_SIZE = 15
SECONDS_BETWEEN_CALLS = 4   # stay under free-tier requests-per-minute limits
RATE_LIMIT_WAITS = [10, 30]  # on a rate limit: wait 10s, retry; wait 30s, retry; then stop


# ---------- 1. the shape we accept from the LLM ----------
class Classification(BaseModel):
    id: int
    sentiment: Literal["positive", "negative", "mixed"]
    theme: str

    @field_validator("sentiment", mode="before")
    @classmethod
    def lower_sentiment(cls, v):
        return str(v).strip().lower()

    @field_validator("theme")
    @classmethod
    def theme_must_be_in_list(cls, v):
        # accept "delivery time" -> "Delivery time"; reject invented names like "Late delivery"
        lookup = {t.lower(): t for t in THEME_NAMES}
        if v.strip().lower() not in lookup:
            raise ValueError(f"theme '{v}' is not in the theme list")
        return lookup[v.strip().lower()]


class BatchResult(BaseModel):
    results: list[Classification]


# ---------- 2. prompt ----------
def build_prompt(batch):
    """batch: [(hash, text)]. Comments get ids 1..N for this call only."""
    template = (PROMPTS / "classify.txt").read_text(encoding="utf-8")
    theme_lines = "\n".join(f'- "{name}": {hint}' for name, hint in THEMES.items())
    comments = [{"id": i, "text": text} for i, (_, text) in enumerate(batch, 1)]
    return (template
            .replace("{{SENTIMENTS}}", json.dumps(SENTIMENTS))
            .replace("{{THEMES}}", theme_lines)
            .replace("{{COMMENTS}}", json.dumps(comments, ensure_ascii=False)))


# ---------- 3. validate the answer ----------
def parse_response(text, batch):
    """Returns [(hash, comment, sentiment, theme)] or raises LLMBadOutput."""
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):  # model sometimes wraps JSON in ```json ... ```
        cleaned = cleaned.strip("`").removeprefix("json").strip()
    try:
        parsed = BatchResult.model_validate_json(cleaned)
    except ValidationError as e:
        first = e.errors()[0]
        raise LLMBadOutput(f"The AI reply was not in the expected format ({first['msg']}).")

    by_id = {r.id: r for r in parsed.results}
    if set(by_id) != set(range(1, len(batch) + 1)):
        raise LLMBadOutput(f"Expected {len(batch)} results, got {len(by_id)} with matching ids.")
    return [(h, text, by_id[i].sentiment, by_id[i].theme) for i, (h, text) in enumerate(batch, 1)]


# ---------- 4. one batch = one LLM call ----------
def classify_batch(call_llm, batch, sleep=time.sleep):
    """Retries on rate limit (with waits) and once on bad output; else raises LLMError."""
    prompt = build_prompt(batch)
    waits = list(RATE_LIMIT_WAITS)
    bad_output_retry_used = False
    while True:
        try:
            return parse_response(call_llm(prompt), batch)
        except LLMRateLimit:
            if not waits:
                raise
            sleep(waits.pop(0))
        except LLMBadOutput:
            if bad_output_retry_used:
                raise
            bad_output_retry_used = True


# ---------- 5. all pending comments ----------
def run_classification(conn, call_llm, model, batch_size=DEFAULT_BATCH_SIZE,
                       on_progress=None, sleep=time.sleep):
    """Classify every comment not in the cache. Saves after EACH batch, so if batch 3
    fails, batches 1-2 are kept and the next run only sends what is left.

    Returns {"batches", "api_calls_ok", "analysed", "errors"}
    """
    pending = storage.pending_comments(conn)
    batches = [pending[i:i + batch_size] for i in range(0, len(pending), batch_size)]
    summary = {"batches": len(batches), "api_calls_ok": 0, "analysed": 0, "errors": []}

    for n, batch in enumerate(batches, 1):
        if n > 1:
            sleep(SECONDS_BETWEEN_CALLS)
        try:
            results = classify_batch(call_llm, batch, sleep=sleep)
        except LLMError as e:
            summary["errors"].append(f"Batch {n}/{len(batches)}: {e}")
            if isinstance(e, LLMRateLimit):
                break  # still limited after waiting: stop, run again later
            continue   # timeout / bad output: skip this batch, try the next
        storage.save_results(conn, results, model)
        summary["api_calls_ok"] += 1
        summary["analysed"] += len(results)
        if on_progress:
            on_progress(n, len(batches))
    return summary