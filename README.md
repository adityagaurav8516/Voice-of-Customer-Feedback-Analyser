# QuickBite — Voice of Customer Feedback Analyser

A Streamlit multipage application for ingesting customer feedback CSVs, classifying sentiment and themes with structured LLM outputs, exploring themes/comments/rating-sentiment mismatches, and generating grounded executive summaries.

**Live App:** https://voice-of-customer-feedback-analyser-9kklk9sp5kccjetmvxgve5.streamlit.app/

## Team Distribution

| Member | Name | Role | Responsibility |
|---|---|---|---|
| 1 | Rohit | AI & Data Engineer | CSV ingestion, sentiment classification, batching, caching, and SQLite storage |
| 2 | RajLaxmi | Analytics Engineer | Dashboard, Plotly charts, shared filters, and metric calculations |
| 3 | Aditya Gaurav | Feedback Exploration Engineer | Themes, Comment Explorer, mismatch detection, and evaluation dataset/runner |
| 4 | Aditya | LLM & Summary Engineer | Executive summary, LLM client/guardrails, prompts, and report export |

## Directory Structure

```text
├── app.py
├── pages/
│   ├── 01_upload.py       # Member 1 (Rohit): CSV upload & classification run
│   ├── 02_dashboard.py    # Member 2 (RajLaxmi): Overview KPIs & charts
│   ├── 03_themes.py       # Member 3 (Aditya Gaurav): Theme breakdown & drill-down
│   ├── 04_explorer.py     # Member 3 (Aditya Gaurav): Searchable comments & mismatch detection
│   └── 05_summary.py      # Member 4 (Aditya): Grounded executive summary & export
├── voc/
│   ├── storage.py         # Member 1 (Rohit)
│   ├── classify.py        # Member 1 (Rohit)
│   ├── filters.py         # Member 2 (RajLaxmi)
│   ├── metrics.py         # Member 2 (RajLaxmi)
│   ├── explore.py         # Member 3 (Aditya Gaurav)
│   ├── llm.py             # Member 1 & Member 4 (OpenAI/Gemini client)
│   ├── summary.py         # Member 4 (Aditya)
│   └── summary_llm.py     # Member 4 (Aditya)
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
