"""QuickBite Voice of Customer Feedback Analyser entrypoint."""

import streamlit as st

st.set_page_config(
    page_title="QuickBite VoC Analyser",
    page_icon="🍽️",
    layout="wide",
)

st.title("QuickBite — Voice of Customer Feedback Analyser")
st.markdown(
    """
Use the sidebar to navigate across the five screens:

1. **Upload & Classify** (`01_upload`) — Ingest CSV feedback and run cached classification.
2. **Dashboard** (`02_dashboard`) — Overview KPIs, sentiment trends, and filters.
3. **Themes** (`03_themes`) — Theme distribution, sentiment breakdown, and drill-down.
4. **Comment Explorer** (`04_explorer`) — Searchable reviews and rating–sentiment mismatches.
5. **Executive Summary** (`05_summary`) — Grounded LLM summary and report export.
"""
)
