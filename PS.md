
## 1. Team distribution

| Member | Role | Responsibility |
|---|---|---|
| 1 | AI & Data Engineer | CSV ingestion, sentiment classification, batching, caching and database |
| 2 | Analytics Engineer | Dashboard, charts, filters and metric calculations |
| 3 | Feedback Exploration Engineer | Themes, Comment Explorer, mismatch detection and evaluation dataset |
| 4 | LLM & Summary Engineer | Executive summary, LLM integration, guardrails and report export |

I've combined Themes and Comment Explorer because they share filtering and drill-down logic.

## 2. Recommended tech stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit Multipage |
| Backend | Python 3.11 |
| Database | SQLite |
| Data processing | Pandas |
| Visualisation | Plotly |
| LLM | GPT-4.1 mini |
| Output validation | Pydantic |
| Testing | Pytest |
| LLM evaluations | Python, scikit-learn |
| Version control | GitHub |

This stack prioritises rapid development, straightforward integration and code that each member can explain during individual evaluation.

## 3. Directory structure

text
quickbite/
├── app.py
├── pages/
│   ├── 01_upload.py
│   ├── 02_dashboard.py
│   ├── 03_themes.py
│   ├── 04_explorer.py
│   └── 05_summary.py
├── voc/
│   ├── storage.py
│   ├── classify.py
│   ├── filters.py
│   ├── metrics.py
│   ├── explore.py
│   ├── llm.py
│   └── summary.py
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


## 4. LLM evaluations and guardrails

| Evaluation | Proposed target |
|---|---:|
| Sentiment macro-F1 | ≥ 0.80 |
| Theme classification accuracy | ≥ 80% |
| Valid structured outputs accepted | 100% |
| Summary numerical accuracy | 100% |
| Traceable sample comments | 100% |
| Duplicate classification calls on rerun | 0 |

Additional guardrails include:

- Prompt injection resistance.
- Strict sentiment and theme validation.
- Hinglish classification testing.
- Automatic retries and timeout handling.
- Persistent caching.
- Hallucination prevention through code-calculated metrics.

*Key architectural decision:* Python calculates every dashboard and executive summary statistic. The LLM writes explanations and recommendations using those results. This directly addresses one of the most important business rules in the brief.

The Markdown file also includes implementation instructions, module dependencies, integration strategy and the eight-minute demo flow.

The evaluation targets are proposed acceptance criteria. The actual CSV was not attached separately, so these have yet to be tested against the dataset.