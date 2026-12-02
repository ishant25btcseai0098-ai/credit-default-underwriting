from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import utils as u

u.page_header(
    "Explainability",
    "Global importance, local waterfalls and the regulatory sign review — what the model "
    "relies on, and where the evidence is uncertain.",
    "🔎",
)

# --------------------------------------------------------------------------- #
# Global explanations
# --------------------------------------------------------------------------- #
st.markdown("#### Global feature importance")

# Business-readable labels come from the saved regulatory table, so the headline chart
# does not expose the pipeline's internal feature names (util, severity, total_late, …).
regulatory = u.load_table("regulatory")
importance = regulatory.sort_values("mean_abs_SHAP")
fig = go.Figure(
    go.Bar(
        x=importance["mean_abs_SHAP"],
        y=importance["meaning"],
        orientation="h",
        marker_color=u.BLUE,
        text=[u.num(v, 3) for v in importance["mean_abs_SHAP"]],
        textposition="outside",
        hovertemplate="%{y}<br>Mean |SHAP| %{x:.4f}<extra></extra>",
    )
)
fig.update_layout(
    xaxis_title="Mean absolute SHAP value (log-odds)",
    showlegend=False,
)
u.style_fig(fig, height=520)
fig.update_layout(margin=dict(l=10, r=55, t=10, b=10))
u.show_chart(fig, key="global_importance")
st.caption(
    "Mean absolute TreeSHAP value per engineered feature on the validation sample, read from "
    "`artifacts/tables/regulatory.csv`. The saved report figures below use the pipeline's "
    "internal feature names; the report itself keeps the original bar chart."
)

st.markdown("##### Saved report figures")
tab_bee, tab_pdp = st.tabs(["SHAP beeswarm", "PDP / ICE"])
with tab_bee:
    st.image(
        str(u.figure_path("shap_beeswarm.png")),
        caption="Direction and spread of each feature's contribution across applicants.",
    )
with tab_pdp:
    st.image(
        str(u.figure_path("pdp_ice.png")),
        caption="Partial dependence and individual conditional expectation for the four strongest features.",
    )

st.caption(
    "Utilisation, prior delinquency and age dominate. The three late-payment counts share "
    "risk signal with the engineered totals, so read their individual bars as a group rather "
    "than as independent effects."
)

# --------------------------------------------------------------------------- #
# Local waterfalls
# --------------------------------------------------------------------------- #
st.markdown("#### Local explanations saved by the report")
examples = u.load_table("local_examples")
tabs = st.tabs(["Decline example", "Approve example", "Thin-file borderline"])
figure_names = ["waterfall_decline.png", "waterfall_approve.png", "waterfall_thin_borderline.png"]
for tab, (_, row), figure in zip(tabs, examples.iterrows(), figure_names):
    with tab:
        cols = st.columns(4)
        cols[0].metric("Applicant id", f"{int(row['id']):,}")
        cols[1].metric("PD", u.pct(row["PD"], 2))
        cols[2].metric("Decision", "DECLINE" if row["decline"] else "APPROVE")
        cols[3].metric("Thin-file mask", "Yes" if row["thin"] else "No")
        st.image(
            str(u.figure_path(figure)),
            caption=f"TreeSHAP waterfall for applicant {int(row['id']):,} (log-odds margin).",
        )

# --------------------------------------------------------------------------- #
# Reason codes
# --------------------------------------------------------------------------- #
st.markdown("#### Reason-code examples")
reasons = u.load_table("reason_examples")
for _, row in reasons.iterrows():
    factors = u.parse_list_cell(row["adverse_factors"].replace("'", '"'))
    with st.container(border=True):
        st.markdown(f"**Applicant {int(row['id']):,}** · PD {u.pct(row['PD'], 2)} · DECLINE")
        if factors:
            for rank, factor in enumerate(factors, start=1):
                st.markdown(f"{rank}. {factor}")
        else:
            st.markdown("No adverse factor above the reporting threshold.")
st.caption(
    "Reason codes are grouped SHAP contributions, printed only for declines and never "
    "including age. They explain the model margin; they are not causal statements."
)

# --------------------------------------------------------------------------- #
# Regulatory review
# --------------------------------------------------------------------------- #
st.markdown("#### Regulatory sign review and feature evidence")
columns = [
    "feature",
    "meaning",
    "expected_sign",
    "OR",
    "OR_low",
    "OR_high",
    "sign_review",
    "mean_abs_SHAP",
    "SHAP_rank",
    "pdp_shape",
    "constraint_in_challenger",
]
st.dataframe(
    regulatory[columns],
    hide_index=True,
    width="stretch",
    column_config={
        "feature": "Feature",
        "meaning": st.column_config.TextColumn("Meaning", width="medium"),
        "expected_sign": "Expected",
        "OR": st.column_config.NumberColumn("Odds ratio", format="%.3f"),
        "OR_low": st.column_config.NumberColumn("OR low", format="%.3f"),
        "OR_high": st.column_config.NumberColumn("OR high", format="%.3f"),
        "sign_review": st.column_config.TextColumn("Sign review", width="medium"),
        "mean_abs_SHAP": st.column_config.NumberColumn("Mean |SHAP|", format="%.4f"),
        "SHAP_rank": st.column_config.NumberColumn("SHAP rank", format="%.0f"),
        "pdp_shape": st.column_config.TextColumn("PDP shape"),
        "constraint_in_challenger": st.column_config.TextColumn("Monotone constraint", width="medium"),
    },
)
st.caption(
    "Odds ratios are standardised slopes from the interpretable scorecard. A sign is flagged "
    "only when the interval excludes 1 in the unexpected direction. `context dependent` means "
    "no a-priori direction was asserted."
)

with st.expander("Do the methods agree on importance?"):
    agreement = u.load_table("agreement")
    st.dataframe(agreement, hide_index=True, width="stretch")
    st.caption(
        "Spearman rank correlations between logistic coefficient, permutation importance and "
        "mean |SHAP|. SHAP and permutation agree moderately; both differ from the conditional "
        "logistic slopes because correlated features share attribution."
    )
