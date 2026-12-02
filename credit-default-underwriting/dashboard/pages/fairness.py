from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

import utils as u

u.page_header(
    "Fairness & segments",
    "Approval, error rates and calibration for thin-file applicants and age bands on the "
    "sealed test split.",
    "⚖️",
)

segments = u.load_table("segments")
test = u.load_table("test")
boost = test.loc[test["model"] == "boost"].iloc[0]
no_age = test.loc[test["model"] == "no_age"].iloc[0]

st.markdown(
    "<div class='disclaimer'>⚠️ <b>Excluding age is not proof of fairness.</b> Credit history "
    "can proxy for age, and fairness across attributes that are not collected cannot be tested "
    "here. Examine approval rates, class-conditional errors and calibration — not only "
    "discrimination.</div>",
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# Segment table
# --------------------------------------------------------------------------- #
st.markdown("#### Segment metrics")
display = segments[
    ["group", "n", "defaults", "observed", "mean_PD", "approval", "approved_bad_rate", "FPR", "FNR", "ECE", "AP", "cost"]
].copy()
st.dataframe(
    display,
    hide_index=True,
    width="stretch",
    column_config={
        "group": "Segment",
        "n": st.column_config.NumberColumn(format="%d"),
        "defaults": st.column_config.NumberColumn(format="%d"),
        "observed": st.column_config.NumberColumn("observed default", format="percent"),
        "mean_PD": st.column_config.NumberColumn("mean PD", format="percent"),
        "approval": st.column_config.NumberColumn(format="percent"),
        "approved_bad_rate": st.column_config.NumberColumn("approved-bad rate", format="percent"),
        "FPR": st.column_config.NumberColumn("FPR", format="percent"),
        "FNR": st.column_config.NumberColumn("FNR", format="percent"),
        "ECE": st.column_config.NumberColumn(format="%.4f"),
        "AP": st.column_config.NumberColumn(format="%.4f"),
        "cost": st.column_config.NumberColumn("cost/applicant", format="%.4f"),
    },
)

u.metric_row(
    [
        ("Thin-file approval", u.pct(segments.loc[segments.group == "thin-file", "approval"].iloc[0]), "At most two open lines and no real-estate loan."),
        ("Rest approval", u.pct(segments.loc[segments.group == "rest", "approval"].iloc[0]), "Everyone outside the thin-file mask."),
        ("Thin-file FPR", u.pct(segments.loc[segments.group == "thin-file", "FPR"].iloc[0]), "Share of good customers declined."),
        ("Thin-file FNR", u.pct(segments.loc[segments.group == "thin-file", "FNR"].iloc[0]), "Share of defaulters approved."),
    ]
)

# --------------------------------------------------------------------------- #
# Grouped charts
# --------------------------------------------------------------------------- #
groups = segments[~segments["group"].isin(["overall", "invalid age"])]
left, right = st.columns(2, gap="large")

with left:
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Approval rate", x=groups["group"], y=groups["approval"], marker_color=u.GREEN))
    fig.add_trace(
        go.Bar(name="Observed default rate", x=groups["group"], y=groups["observed"], marker_color=u.RED)
    )
    fig.update_layout(barmode="group", yaxis=dict(title="Rate", tickformat=".0%"))
    u.style_fig(fig, "Approval vs observed default by segment", height=380)
    u.show_chart(fig)

with right:
    fig = go.Figure()
    fig.add_trace(go.Bar(name="False positive rate (good declined)", x=groups["group"], y=groups["FPR"], marker_color=u.AMBER))
    fig.add_trace(go.Bar(name="False negative rate (bad approved)", x=groups["group"], y=groups["FNR"], marker_color=u.BLUE))
    fig.update_layout(barmode="group", yaxis=dict(title="Rate", tickformat=".0%"))
    u.style_fig(fig, "Class-conditional error rates", height=380)
    u.show_chart(fig)

left, right = st.columns(2, gap="large")
with left:
    fig = go.Figure(
        go.Bar(
            x=groups["group"],
            y=groups["ECE"],
            marker_color=[u.RED if v > 0.01 else u.GREEN for v in groups["ECE"]],
            text=[f"{v:.4f}" for v in groups["ECE"]],
            textposition="outside",
        )
    )
    fig.update_layout(yaxis_title="ECE")
    u.style_fig(fig, "Calibration error by segment", height=340)
    u.show_chart(fig)
with right:
    fig = go.Figure(
        go.Bar(
            x=groups["group"],
            y=groups["AP"],
            marker_color=u.BLUE,
            text=[f"{v:.3f}" for v in groups["AP"]],
            textposition="outside",
        )
    )
    fig.update_layout(yaxis_title="Average precision")
    u.style_fig(fig, "Ranking quality by segment", height=340)
    u.show_chart(fig)

st.caption(
    "Subgroup estimates have different prevalences and sample sizes. The thin-file group has "
    "a 13.2% default rate (versus 6.1% elsewhere), so lower approval and higher FPR are "
    "partly a risk composition effect — not automatically evidence of unfair treatment, nor "
    "proof of its absence."
)

# --------------------------------------------------------------------------- #
# Age-excluded challenger
# --------------------------------------------------------------------------- #
st.markdown("#### What happens if age is removed?")
u.metric_row(
    [
        ("Champion AP", u.num(boost["AP"], 4), "LightGBM with age."),
        ("No-age AP", u.num(no_age["AP"], 4), "Same configuration without the age feature."),
        ("Change in AP", f"{no_age['AP'] - boost['AP']:+.4f}", "Ranking cost of excluding age."),
        ("Change in ROC-AUC", f"{no_age['ROC'] - boost['ROC']:+.4f}", "Discrimination cost of excluding age."),
    ]
)
st.markdown(
    "- Age is **still a model input** in the champion benchmark; it is never printed as a "
    "decline reason.\n"
    "- The age-excluded challenger loses a small amount of ranking power (AP −0.0053, "
    "ROC-AUC −0.0042), so an age-free policy is technically feasible but not free.\n"
    "- Segment approval differences by age band remain (79.8% under 30 versus 96.0% at 60+), "
    "which is a portfolio composition and risk effect as well as a model behaviour question.\n"
    "- Age may be a restricted attribute in lending; any deployment needs legal review before "
    "relying on this benchmark."
)

with st.expander("Age-band profile"):
    age_bands = segments[segments["group"].isin(["<30", "30–44", "45–59", "60+", "invalid age"])]
    st.dataframe(
        age_bands[["group", "n", "observed", "mean_PD", "approval", "FPR", "FNR", "ECE"]],
        hide_index=True,
        width="stretch",
        column_config={
            "group": "Age band",
            "observed": st.column_config.NumberColumn(format="percent"),
            "mean_PD": st.column_config.NumberColumn(format="percent"),
            "approval": st.column_config.NumberColumn(format="percent"),
            "FPR": st.column_config.NumberColumn(format="percent"),
            "FNR": st.column_config.NumberColumn(format="percent"),
            "ECE": st.column_config.NumberColumn(format="%.4f"),
        },
    )
    st.caption(
        "The `invalid age` row is a single applicant with age ≤ 0, treated as missing; its "
        "metrics are not interpretable and it is excluded from charts."
    )

st.caption(
    "This page reports diagnostics only. It does not certify fairness, and the data contain "
    "no protected attributes beyond age."
)
