# Prompts & Guardrails Documentation

This document tracks prompt design, structured output schemas, and guardrails for QuickBite.

## Prompt Files

- `prompts/themes.json`: Canonical closed list of allowed feedback themes and descriptions.
- `prompts/classify.txt`: System/user prompt template for sentiment and theme classification.
- `prompts/summary.txt`: System/user prompt template for executive summary generation from code-computed metrics.

## Guardrails Checklist

- Prompt injection resistance (treat customer review text strictly as untrusted data).
- Strict Pydantic validation against allowed sentiments and `prompts/themes.json`.
- Hinglish handling and regression evaluation via `evals/labelled.csv`.
- Retries, timeouts, and persistent caching to avoid duplicate LLM calls on rerun.
- Code-calculated statistics passed into the summary prompt so the LLM never invents numbers.
