from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import utils as u

u.page_header(
    "Calibration & threshold",
    "Are the probabilities honest, where should the cutoff sit, and what does the policy cost? "
    "Calibration evidence comes from the saved report; the cost curve is re-priced live from "
    "the validation sweep for your cost ratio.",
    "🎯",
)

bundle = u.model_bundle()
LOCKED_THRESHOLD = float(bundle["threshold"])
calibration = u.load_table("calibration")
sweep = u.load_table("cost_sweep")
gains = u.load_table("gains")
locked = u.load_table("locked_policies")
test_metrics = u.load_table("test").set_index("model")
champion_ece = float(test_metrics.loc["boost", "ECE"])
three_decile_capture = float(gains.iloc[2]["cumulative_capture"])

# --------------------------------------------------------------------------- #
# Reliability
# --------------------------------------------------------------------------- #
st.markdown("#### Reliability: raw vs sigmoid vs isotonic")
left, right = st.columns([1.15, 1], gap="large")
with left:
    st.image(
        str(u.figure_path("reliability.png")),
        caption="Validation-set reliability diagram saved by the training report.",
    )
with right:
    show_model = st.selectbox(
        "Calibration view", sorted(calibration["model"].unique()), index=0
    )
    subset = calibration[calibration["model"] == show_model]
    st.dataframe(
        subset[["method", "ECE", "Brier", "LogLoss", "AP", "ROC"]].rename(
            columns={
                "method": "Method",
                "ECE": "ECE",
                "Brier": "Brier",
                "LogLoss": "Log loss",
                "AP": "AP",
                "ROC": "ROC-AUC",
            }
        ),
        hide_index=True,
        width="stretch",
        column_config={
            "ECE": st.column_config.NumberColumn(format="%.4f"),
            "Brier": st.column_config.NumberColumn(format="%.4f"),
            "Log loss": st.column_config.NumberColumn(format="%.4f"),
            "AP": st.column_config.NumberColumn(format="%.4f"),
            "ROC-AUC": st.column_config.NumberColumn(format="%.4f"),
        },
    )
    # Compact axis labels: the full model names overlapped at this chart width.
    short_models = {"boost": "LightGBM", "scorecard": "LR scorecard", "lda": "LDA", "no_age": "No age"}
    fig = go.Figure()
    for method in calibration["method"].unique():
        rows = calibration[calibration["method"] == method]
        fig.add_trace(
            go.Bar(
                name=method,
                x=[short_models.get(m, m) for m in rows["model"]],
                y=rows["ECE"],
                text=[u.num(v, 4) for v in rows["ECE"]],
                textposition="outside",
            )
        )
    fig.update_layout(barmode="group", yaxis_title="ECE (lower is better)")
    u.style_fig(fig, "Calibration error by model and method", height=380)
    fig.update_xaxes(tickangle=0)
    fig.update_layout(margin=dict(b=40), legend=dict(y=-0.3))
    u.show_chart(fig)

st.caption(
    f"The champion is used **raw**: its probabilities are already close to observed rates "
    f"(ECE {u.num(champion_ece, 4)} on test). Isotonic mapping buys a small ECE gain but "
    f"introduces ties, which is why ranking metrics are always measured on pre-calibration "
    f"scores."
)

# --------------------------------------------------------------------------- #
# Threshold / policy
# --------------------------------------------------------------------------- #
st.markdown("#### Locked decision policy")
policy_cols = st.columns(len(locked))
for column, (_, row) in zip(policy_cols, locked.iterrows()):
    with column:
        st.metric(
            u.MODEL_LABELS.get(row["model"], row["model"]),
            f"{row['threshold']:.4f}",
            help=f"Calibration: {row['calibration']}. Fixed on validation before test scoring.",
        )

st.image(
    str(u.figure_path("threshold.png")),
    caption="Validation threshold analysis saved by the training report.",
)

# --------------------------------------------------------------------------- #
# Interactive cost ratio
# --------------------------------------------------------------------------- #
st.markdown("#### Interactive cost-ratio analysis")
st.caption(
    "Cost per applicant = (ratio × approved defaulters + declined good customers) ÷ applicants. "
    "Moving the slider re-prices the **same** saved validation decisions — no re-scoring, no "
    "re-fitting."
)

ratio = st.slider(
    "Cost ratio: approving a defaulter costs …× declining a good customer",
    2,
    20,
    u.COST_RATIO,
    1,
)

nearest = sweep.iloc[(sweep["ratio"] - ratio).abs().argmin()]
st.markdown(
    f"**Nearest saved sweep point:** ratio {int(nearest['ratio'])} · threshold "
    f"{nearest['threshold']:.4f} · approval {u.pct(nearest['approval'])} · "
    f"approved-bad rate {u.pct(nearest['approved_bad_rate'])} · cost {nearest['cost']:.4f}"
)

curve = u.load_table("validation_cost_curve")
curve = curve.assign(cost_at_ratio=u.cost_curve_at_ratio(curve, ratio))
optimal = curve.loc[curve["cost_at_ratio"].idxmin()]

u.metric_row(
    [
        ("Cost-optimal threshold", f"{optimal['threshold']:.4f}", "Lowest simulated cost per applicant for the chosen ratio."),
        ("Approval rate there", u.pct(optimal["approval"]), "Share of validation applicants approved at that threshold."),
        ("Approved-bad rate", u.pct(optimal["approved_bad_rate"]), "Observed default rate inside the approved pool."),
        ("Cost / applicant", f"{optimal['cost_at_ratio']:.4f}", "Re-priced from the saved validation decisions."),
        ("Locked policy threshold", f"{LOCKED_THRESHOLD:.4f}", "The champion's fixed 5:1 cutoff."),
    ]
)

left, right = st.columns(2, gap="large")
with left:
    step = max(1, len(curve) // 800)
    sampled = curve.iloc[::step]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sampled["threshold"],
            y=sampled["cost_at_ratio"],
            mode="lines",
            name=f"Cost at {ratio}:1",
            line=dict(color=u.BLUE, width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[optimal["threshold"]],
            y=[optimal["cost_at_ratio"]],
            mode="markers",
            name="Cost-optimal",
            marker=dict(color=u.GREEN, size=13, symbol="star"),
        )
    )
    locked_cost = float(
        u.cost_curve_at_ratio(curve.iloc[(curve["threshold"] - LOCKED_THRESHOLD).abs().argmin() :][:1], ratio).iloc[0]
    )
    fig.add_vline(
        x=LOCKED_THRESHOLD,
        line_dash="dash",
        line_color=u.RED,
        annotation_text="locked policy",
        annotation_position="top right",
    )
    fig.update_layout(xaxis_title="Decline threshold on PD", yaxis_title="Cost per applicant")
    u.style_fig(fig, "Validation cost curve", height=400)
    u.show_chart(fig)
    st.caption(
        f"At the locked 5:1 threshold the re-priced cost is {locked_cost:.4f}. "
        f"The ratio-{ratio} optimum is {optimal['threshold']:.4f}."
    )

with right:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sampled["threshold"],
            y=sampled["approval"],
            mode="lines",
            name="Approval rate",
            line=dict(color=u.GREEN),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sampled["threshold"],
            y=sampled["approved_bad_rate"].fillna(0),
            mode="lines",
            name="Approved-bad rate",
            line=dict(color=u.RED),
            yaxis="y2",
        )
    )
    fig.add_vline(x=LOCKED_THRESHOLD, line_dash="dash", line_color=u.GREY)
    fig.update_layout(
        xaxis_title="Decline threshold on PD",
        yaxis=dict(title="Approval rate", tickformat=".0%"),
        yaxis2=dict(title="Approved-bad rate", overlaying="y", side="right", tickformat=".0%"),
        legend=dict(orientation="h", y=-0.25),
    )
    u.style_fig(fig, "Volume vs quality of the approved pool", height=400)
    u.show_chart(fig)
    st.caption(
        "Raising the threshold approves fewer people but improves the credit quality of those "
        "approved — the central trade-off the cost ratio monetises."
    )

with st.expander("Saved sweep at every searched cost ratio"):
    show_sweep = sweep.copy()
    show_sweep["selected"] = show_sweep["ratio"].eq(nearest["ratio"])
    st.dataframe(
        show_sweep,
        hide_index=True,
        width="stretch",
        column_config={
            "ratio": "Ratio",
            "threshold": st.column_config.NumberColumn(format="%.4f"),
            "cost": st.column_config.NumberColumn("cost/applicant", format="%.4f"),
            "approval": st.column_config.NumberColumn(format="percent"),
            "approved_bad_rate": st.column_config.NumberColumn("approved-bad rate", format="percent"),
            "selected": "Nearest to slider",
        },
    )

# --------------------------------------------------------------------------- #
# Gains / lift
# --------------------------------------------------------------------------- #
st.markdown("#### Gains and lift (test deciles, highest PD first)")
u.metric_row(
    [
        ("Top-decile capture", u.pct(gains.iloc[0]["cumulative_capture"]), "Share of all defaulters found in the riskiest 10% of applicants."),
        ("Top-decile lift", f"{gains.iloc[0]['lift']:.2f}×", "Default rate in the top decile ÷ overall default rate."),
        ("Top-decile bad rate", u.pct(gains.iloc[0]["rate"]), "Observed default rate inside the riskiest decile."),
        ("Two-decile capture", u.pct(gains.iloc[1]["cumulative_capture"]), "Share of defaulters in the riskiest 20%."),
    ]
)
left, right = st.columns(2, gap="large")
with left:
    fig = go.Figure(
        go.Bar(
            x=gains["decile"],
            y=gains["lift"],
            marker_color=u.BLUE,
            text=[f"{v:.2f}×" for v in gains["lift"]],
            textposition="outside",
        )
    )
    fig.add_hline(y=1, line_dash="dash", line_color=u.GREY, annotation_text="random ranking")
    fig.update_layout(xaxis_title="Risk decile (1 = highest PD)", yaxis_title="Lift")
    u.style_fig(fig, "Lift by decile", height=360)
    u.show_chart(fig)
with right:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=np.arange(1, len(gains) + 1) / 10,
            y=gains["cumulative_capture"],
            mode="lines+markers",
            name="Model",
            line=dict(color=u.BLUE, width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random",
            line=dict(color=u.GREY, dash="dash"),
        )
    )
    fig.update_layout(
        xaxis_title="Share of applicants reviewed (riskiest first)",
        yaxis=dict(title="Cumulative capture of defaulters", tickformat=".0%"),
    )
    u.style_fig(fig, "Cumulative gains", height=360)
    u.show_chart(fig)
    st.caption(
        f"Reviewing the riskiest 30% would capture {u.pct(three_decile_capture)} of all "
        f"defaulters — the operational reading of the gains table."
    )

st.caption(
    f"The validation curve holds {len(curve):,} candidate thresholds at the original 5:1 "
    f"ratio; the slider above re-prices those decisions. It is a simulation, not a profit "
    f"forecast."
)
