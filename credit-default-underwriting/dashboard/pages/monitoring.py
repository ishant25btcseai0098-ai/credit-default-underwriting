from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

import utils as u

u.page_header(
    "Monitoring",
    "Population stability by feature, with the investigation and escalation thresholds from "
    "the model card.",
    "📡",
)

psi = u.load_table("psi").sort_values("PSI", ascending=False)


def status(value: float) -> str:
    if value > 0.25:
        return "red"
    if value > 0.10:
        return "amber"
    return "green"


psi = psi.assign(status=[status(v) for v in psi["PSI"]])
counts = psi["status"].value_counts()

u.metric_row(
    [
        ("Features monitored", f"{len(psi)}", "Ten input fields plus the calibrated PD."),
        ("Max PSI", f"{psi['PSI'].max():.4f}", "Largest population stability index in the table."),
        ("Amber (0.10–0.25)", f"{int(counts.get('amber', 0))}", "Investigate the shift."),
        ("Red (> 0.25)", f"{int(counts.get('red', 0))}", "Escalate to the model owner."),
    ]
)

labels = [u.ENGINEERED_LABELS.get(f, u.FEATURE_LABELS.get(f, f)) for f in psi["feature"]]
colors = {"green": u.GREEN, "amber": u.AMBER, "red": u.RED}
fig = go.Figure(
    go.Bar(
        x=psi["PSI"],
        y=labels,
        orientation="h",
        marker_color=[colors[s] for s in psi["status"]],
        text=[f"{v:.4f}" for v in psi["PSI"]],
        textposition="outside",
        hovertemplate="%{y}: PSI %{x:.5f}<extra></extra>",
    )
)
# Threshold labels live in the caption below the chart: inline annotations collided
# once both lines were drawn on the same log axis.
fig.add_vline(x=0.10, line_dash="dash", line_color=u.AMBER)
fig.add_vline(x=0.25, line_dash="dash", line_color=u.RED)
fig.update_layout(
    xaxis=dict(
        title="PSI (log scale)",
        type="log",
        tickvals=[1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1],
        ticktext=["0.00001", "0.0001", "0.001", "0.01", "0.10", "1"],
    )
)
u.style_fig(fig, "PSI per feature and for the score", height=430)
fig.update_layout(margin=dict(r=20))
u.show_chart(fig)
st.caption("Amber dashed line: PSI 0.10 (investigate). Red dashed line: PSI 0.25 (escalate).")

st.dataframe(
    psi.assign(
        feature=[u.ENGINEERED_LABELS.get(f, u.FEATURE_LABELS.get(f, f)) for f in psi["feature"]],
        status=psi["status"].str.upper(),
    )[["feature", "PSI", "status"]],
    hide_index=True,
    width="stretch",
    column_config={
        "feature": st.column_config.TextColumn("Feature"),
        "PSI": st.column_config.NumberColumn(format="%.5f"),
        "status": st.column_config.TextColumn("Status"),
    },
)
st.caption(
    "PSI compares the training distribution with the held-out sample; near-zero values are "
    "expected because the split is random. In production the same statistic is recomputed "
    "monthly against the training reference."
)

# --------------------------------------------------------------------------- #
# Guidance
# --------------------------------------------------------------------------- #
st.markdown("#### Monitoring and retraining guidance (model card)")
left, right = st.columns(2, gap="large")
with left:
    with st.container(border=True):
        st.markdown("**Monthly checks**")
        st.markdown(
            "- Input PSI for all ten fields and score/PD PSI.\n"
            "- Reporting completeness (income, dependents).\n"
            "- Segment approval reviews (thin-file, age bands).\n"
            "- After outcomes mature: AP, ECE, Brier, realised cost, FPR and FNR."
        )
    with st.container(border=True):
        st.markdown("**Triggers**")
        st.markdown(
            "- **PSI > 0.10:** investigate the data pipeline and collection changes.\n"
            "- **PSI > 0.25:** escalate to the model owner.\n"
            "- **Sustained AP degradation > 10% relative** or **ECE > 0.05** across two "
            "adequately sized vintages: investigate."
        )
with right:
    with st.container(border=True):
        st.markdown("**Retraining rules**")
        st.markdown(
            "- Retrain only on verified new labels.\n"
            "- Re-run time-based validation and the full report before release.\n"
            "- Require external validation and independent approval.\n"
            "- No automatic rejection or automatic retraining is authorised by the card."
        )
    with st.container(border=True):
        st.markdown("**Status on this sample**")
        st.markdown(
            f"All PSI values are below **0.001**, far inside the green band. This reflects a "
            f"random split, not production stability. The table is a template for the monthly "
            f"production process, not evidence that drift has been ruled out."
        )

st.caption(
    "Thresholds are operational investigation triggers, not proof that the model has failed. "
    "Drift without labels only shows that the input distribution changed."
)
