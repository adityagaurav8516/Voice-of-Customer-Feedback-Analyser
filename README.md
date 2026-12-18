# QuickBite — Voice of Customer Feedback Analyser

A Streamlit multipage application for ingesting customer feedback CSVs, classifying sentiment and themes with structured LLM outputs, exploring themes/comments/rating-sentiment mismatches, and generating grounded executive summaries.

## Team Distribution

| Member | Role | Responsibility |
|---|---|---|
| 1 | AI & Data Engineer | CSV ingestion, sentiment classification, batching, caching, and SQLite storage |
| 2 | Analytics Engineer | Dashboard, Plotly charts, shared filters, and metric calculations |
| 3 | Feedback Exploration Engineer | Themes, Comment Explorer, mismatch detection, and evaluation dataset/runner |
| 4 | LLM & Summary Engineer | Executive summary, LLM client/guardrails, prompts, and report export |

## Directory Structure

```text
├── app.py
├── pages/
│   ├── 01_upload.py       # Member 1: CSV upload & classification run
│   ├── 02_dashboard.py    # Member 2: Overview KPIs & charts
│   ├── 03_themes.py       # Member 3: Theme breakdown & drill-down
│   ├── 04_explorer.py     # Member 3: Searchable comments & mismatch detection
│   └── 05_summary.py      # Member 4: Grounded executive summary & export
├── voc/
│   ├── storage.py         # Member 1
│   ├── classify.py        # Member 1
│   ├── filters.py         # Member 2 (shared across pages)
│   ├── metrics.py         # Member 2
│   ├── explore.py         # Member 3
│   ├── llm.py             # Member 4
│   └── summary.py         # Member 4
├── prompts/
│   ├── classify.txt
│   ├── summary.txt
│   └── themes.json
├── evals/
│   ├── labelled.csv
│   └── run.py
├── tests/
├── data/
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
└── PROMPTS.md
```

## Quickstart

1. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. Configure environment variables:
   ```powershell
   Copy-Item .env.example .env
   ```
4. Run the Streamlit app:
   ```powershell
   streamlit run app.py
   ```
5. Run tests and evaluations:
   ```powershell
   pytest
   python -m evals.run
   ```
