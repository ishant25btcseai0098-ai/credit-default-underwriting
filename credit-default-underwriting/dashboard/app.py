"""Entry point for the credit-default underwriting dashboard.

Run with::

    streamlit run dashboard/app.py

The script only wires navigation and page chrome; each page lives in
``dashboard/pages/`` and reuses the project's saved artifacts through
``dashboard/utils.py``.
"""

from __future__ import annotations

import streamlit as st

import utils as u

st.set_page_config(
    page_title="Credit Default Underwriting · Dashboard",
    page_icon="💳",
    layout="wide",
    # "auto" expands the sidebar on desktop and starts it collapsed on phones,
    # where an expanded sidebar covers the whole viewport.
    initial_sidebar_state="auto",
)
u.apply_theme()

results = u.load_json("results.json")
champion = results["test"][0]
threshold = float(champion["threshold"])

with st.sidebar:
    st.markdown("### 💳 Credit default underwriting")
    st.caption("Kaggle *Give Me Some Credit* · 2-year serious delinquency")
    st.markdown(
        f"<span class='pill pill-green'>LightGBM champion</span> "
        f"<span class='pill pill-grey'>threshold {threshold:.4f}</span>",
        unsafe_allow_html=True,
    )
    st.caption(f"Assumed cost ratio {u.COST_RATIO}:1 (approve defaulter : decline good customer)")
    st.divider()

navigation = st.navigation(
    {
        "Start here": [
            st.Page("pages/overview.py", title="Overview", icon="🏠", default=True),
        ],
        "Score applicants": [
            st.Page("pages/scoring.py", title="Single applicant scoring", icon="🧾"),
            st.Page("pages/batch.py", title="Batch scoring", icon="📥"),
        ],
        "Model evidence": [
            st.Page("pages/comparison.py", title="Model comparison", icon="📊"),
            st.Page("pages/calibration.py", title="Calibration & threshold", icon="🎯"),
            st.Page("pages/explainability.py", title="Explainability", icon="🔎"),
        ],
        "Governance": [
            st.Page("pages/fairness.py", title="Fairness & segments", icon="⚖️"),
            st.Page("pages/data_eda.py", title="Data & EDA", icon="🗂️"),
            st.Page("pages/monitoring.py", title="Monitoring", icon="📡"),
            st.Page("pages/documentation.py", title="Documentation", icon="📚"),
        ],
    }
)

with st.sidebar:
    st.divider()
    st.caption(f"⚠️ {u.DISCLAIMER}")

navigation.run()
