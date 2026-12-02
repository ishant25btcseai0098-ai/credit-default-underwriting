from __future__ import annotations

import streamlit as st

import utils as u

u.page_header(
    "Documentation",
    "Model card, full report and viva preparation notes, rendered exactly as they ship in the "
    "project.",
    "📚",
)

st.markdown(
    "<div class='disclaimer'>⚠️ <b>Intended use:</b> offline education and model comparison on "
    "the public Kaggle <i>Give Me Some Credit</i> dataset. <b>Not for:</b> autonomous lending, "
    "adverse-action notices, legal compliance claims or predicting realised loan losses.</div>",
    unsafe_allow_html=True,
)

tab_card, tab_report, tab_viva = st.tabs(["Model card", "Full report", "Viva preparation"])
with tab_card:
    st.markdown(u.prepare_report(u.read_report("MODEL_CARD.md")))
with tab_report:
    st.markdown(u.prepare_report(u.read_report("REPORT.md")))
with tab_viva:
    st.markdown(u.prepare_report(u.read_report("VIVA_PREP.md")))

st.divider()
st.markdown("#### Limitations at a glance")
st.markdown(
    "- Public Kaggle sample, not a lender portfolio; no verified thin-file indicator.\n"
    "- Random split, not out-of-time validation; no alternative data.\n"
    "- Age is a restricted attribute in many jurisdictions and remains a model input in the "
    "benchmark; an age-excluded challenger is evaluated but exclusion is not a fairness proof.\n"
    "- Simulated 5:1 costs, no exposure, implementation cost or recoveries.\n"
    "- Reason codes are model attributions, not causes.\n"
    "- Reasonable-use expectations: independent review, corrected-data rescores and an "
    "appeals process before any real deployment."
)

with st.expander("Where each number on this dashboard comes from"):
    st.markdown(
        "- `artifacts/results.json`, `metadata.json`, `eda.json` — headline metrics, run "
        "metadata and data-quality notes.\n"
        "- `artifacts/tables/*.csv` — model comparison, cross-validation, calibration, cost "
        "sweep, gains, segments, PSI, VIF, correlations, reason examples, regulatory review.\n"
        "- `artifacts/model.joblib` — calibrated champion pipeline, raw booster and locked "
        "threshold; loaded once and cached.\n"
        "- `artifacts/linear.joblib` — interpretable LR scorecard and shrunken LDA.\n"
        "- `reports/figures/*.png` — saved SHAP, reliability, threshold, PDP/ICE and learning "
        "curve figures produced by the training report."
    )
