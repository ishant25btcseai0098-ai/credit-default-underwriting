from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

import utils as u

u.page_header(
    "Model comparison",
    "Champion versus interpretable challengers on the sealed test split, with cross-validation "
    "spread, paired bootstrap intervals and learning curves.",
    "📊",
)

test = u.load_table("test")
cv = u.load_table("cv")
intervals = u.load_table("test_intervals")
learning = u.load_table("learning_curves")

# --------------------------------------------------------------------------- #
# Headline test table
# --------------------------------------------------------------------------- #
st.markdown("#### Held-out test performance")
display = test[
    ["model", "calibration", "threshold", "approval", "cost", "ROC", "Gini", "KS", "AP", "Brier", "ECE"]
].copy()
display["model"] = display["model"].map(lambda m: u.MODEL_LABELS.get(m, m))
st.dataframe(
    display,
    hide_index=True,
    width="stretch",
    column_config={
        "threshold": st.column_config.NumberColumn("threshold", format="%.4f"),
        "approval": st.column_config.NumberColumn("approval", format="percent"),
        "cost": st.column_config.NumberColumn("cost/applicant", format="%.4f"),
        "ROC": st.column_config.NumberColumn("ROC-AUC", format="%.4f"),
        "Gini": st.column_config.NumberColumn(format="%.4f"),
        "KS": st.column_config.NumberColumn(format="%.4f"),
        "AP": st.column_config.NumberColumn(format="%.4f"),
        "Brier": st.column_config.NumberColumn(format="%.4f"),
        "ECE": st.column_config.NumberColumn(format="%.4f"),
    },
)

metric_names = ["ROC", "Gini", "KS", "AP", "Brier", "LogLoss", "ECE", "cost"]
short = {"LogLoss": "Log loss", "cost": "Cost"}
selected_metrics = st.multiselect(
    "Metrics to chart",
    metric_names,
    default=["ROC", "Gini", "KS", "AP"],
    format_func=lambda m: short.get(m, m),
)

left, right = st.columns(2, gap="large")

with left:
    fig = go.Figure()
    for metric in selected_metrics:
        fig.add_trace(
            go.Bar(
                name=short.get(metric, metric),
                x=[u.MODEL_LABELS.get(m, m) for m in test["model"]],
                y=test[metric],
                text=[u.num(v, 3) for v in test[metric]],
                textposition="outside",
            )
        )
    fig.update_layout(barmode="group", yaxis_title="Score")
    u.style_fig(fig, "Test metrics by model", height=420)
    u.show_chart(fig)

with right:
    # Radar: scale each metric to its best value so one axis does not dominate.
    radar_metrics = ["ROC", "Gini", "KS", "AP"]
    fig = go.Figure()
    for _, row in test.iterrows():
        values = []
        for metric in radar_metrics:
            best = test[metric].max()
            worst = test[metric].min()
            span = best - worst if best != worst else 1.0
            values.append((row[metric] - worst) / span)
        fig.add_trace(
            go.Scatterpolar(
                r=values + [values[0]],
                theta=[short.get(m, m) for m in radar_metrics] + [short.get(radar_metrics[0])],
                fill="toself",
                name=u.MODEL_LABELS.get(row["model"], row["model"]),
                opacity=0.55,
                line=dict(color=u.MODEL_COLORS.get(row["model"])),
            )
        )
    fig.update_layout(polar=dict(radialaxis=dict(range=[0, 1], showticklabels=False)))
    u.style_fig(fig, "Relative ranking profile (1 = best on test)", height=420)
    u.show_chart(fig)

st.caption(
    "Radar axes are min–max scaled across the four models; they show relative standing, not "
    "absolute quality. LightGBM leads on every discrimination metric; the interpretable "
    "scorecard is within 0.01 ROC-AUC."
)

# --------------------------------------------------------------------------- #
# Cross-validation
# --------------------------------------------------------------------------- #
st.markdown("#### Five-fold cross-validation on the training split")
show_variants = st.toggle(
    "Include imbalance variants (weighted / SMOTE) and raw features",
    value=False,
    help="cv.csv contains every searched configuration. Off shows the headline comparison.",
)

base_models = ["Dummy", "LR", "LR-scorecard", "LR-L1", "LR-EN", "LDA", "LDA-shrink", "Tree", "RF", "LightGBM", "LightGBM-mono"]
if show_variants:
    cv_view = cv.copy()
    cv_view["label"] = cv_view["model"] + " · " + cv_view["imbalance"] + " · " + cv_view["features"]
else:
    cv_view = cv[cv["model"].isin(base_models) & cv["imbalance"].eq("plain") & cv["features"].eq("engineered")].copy()
    cv_view["label"] = cv_view["model"]

cv_metric = st.radio("Cross-validation metric", ["AP", "ROC", "Brier"], horizontal=True)
fig = go.Figure(
    go.Bar(
        x=cv_view["label"],
        y=cv_view[cv_metric],
        error_y=dict(type="data", array=cv_view[f"{cv_metric}_sd"], visible=True),
        marker_color=[u.BLUE if m == "LightGBM" else u.GREY for m in cv_view["model"]],
        text=[u.num(v, 3) for v in cv_view[cv_metric]],
        textposition="outside",
    )
)
fig.update_layout(yaxis_title=cv_metric, xaxis_title=None)
u.style_fig(fig, f"Cross-validated {cv_metric} (mean ± 1 SD across folds)", height=430)
fig.update_xaxes(tickangle=-25)
u.show_chart(fig)
st.caption(
    "Error bars are the fold-to-fold standard deviation. Boosted trees have a small edge in "
    "AP; the linear models are close enough that interpretability is a real trade-off rather "
    "than a token one."
)

# --------------------------------------------------------------------------- #
# Paired bootstrap intervals
# --------------------------------------------------------------------------- #
st.markdown("#### Paired bootstrap intervals (1,000 resamples of the test split)")
interval_metric = st.selectbox(
    "Test metric", ["ROC", "Gini", "KS", "AP", "LogLoss", "Brier", "Cost"], index=3
)
single = intervals[intervals["model"].isin(["boost", "scorecard", "lda"]) & intervals["metric"].eq(interval_metric)]
fig = go.Figure()
for _, row in single.iterrows():
    fig.add_trace(
        go.Scatter(
            x=[row["low"], row["high"]],
            y=[u.MODEL_LABELS.get(row["model"], row["model"])] * 2,
            mode="lines",
            line=dict(color=u.MODEL_COLORS.get(row["model"]), width=7),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[row["estimate"]],
            y=[u.MODEL_LABELS.get(row["model"], row["model"])],
            mode="markers",
            marker=dict(color="#111827" if row["model"] != "boost" else u.BLUE, size=12),
            showlegend=False,
            hovertemplate=f"{u.MODEL_LABELS.get(row['model'])}: %{{x:.4f}}<extra></extra>",
        )
    )
fig.update_layout(xaxis_title=interval_metric, yaxis_title=None)
u.style_fig(fig, f"{interval_metric}: point estimate with 95% interval", height=300)
u.show_chart(fig)

diffs = intervals[intervals["model"].str.contains("minus") & intervals["metric"].eq(interval_metric)]
if not diffs.empty:
    fig = go.Figure()
    for _, row in diffs.iterrows():
        color = u.GREEN if row["low"] > 0 else (u.RED if row["high"] < 0 else u.GREY)
        fig.add_trace(
            go.Scatter(
                x=[row["low"], row["high"]],
                y=[row["model"]] * 2,
                mode="lines",
                line=dict(color=color, width=7),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[row["estimate"]],
                y=[row["model"]],
                mode="markers+text",
                marker=dict(color=color, size=12),
                text=[f"{row['estimate']:+.4f}"],
                textposition="top center",
                showlegend=False,
                hovertemplate="estimate %{x:.4f}<extra></extra>",
            )
        )
    fig.add_vline(x=0, line_dash="dash", line_color=u.GREY)
    fig.update_layout(xaxis_title=f"Difference in {interval_metric} (boost − challenger)", yaxis_title=None)
    u.style_fig(fig, "Paired difference vs the champion", height=280)
    u.show_chart(fig)
    st.caption(
        "Resampling the same applicants for both models preserves covariance. Intervals that "
        "exclude zero support a real ranking / cost difference on this split; they do not "
        "include future drift or training uncertainty."
    )
else:
    st.caption("Only ROC, Gini, KS, AP, LogLoss, Brier and Cost have paired difference intervals.")

# --------------------------------------------------------------------------- #
# Learning curves
# --------------------------------------------------------------------------- #
st.markdown("#### Learning curves")
fig = go.Figure()
for model in learning["model"].unique():
    subset = learning[learning["model"] == model]
    color = u.BLUE if model == "LightGBM" else "#7c3aed"
    for split, dash in [("train", "dot"), ("validation", "solid")]:
        fig.add_trace(
            go.Scatter(
                x=subset["n"],
                y=subset[split],
                mode="lines+markers",
                name=f"{model} · {split}",
                line=dict(color=color, dash=dash),
            )
        )
fig.update_layout(xaxis_title="Training rows", yaxis_title="Average precision")
u.style_fig(fig, "AP vs training-set size", height=380)
u.show_chart(fig)
st.caption(
    "The boosted model memorises small samples (train AP 0.60 vs validation 0.40 at 2,400 rows) "
    "and converges towards the scorecard's validation level as data grow — a useful argument "
    "for regularisation and for collecting labels rather than adding complexity."
)

with st.expander("Paired bootstrap method"):
    st.markdown(
        "- 1,000 resamples with replacement of the 30,000 test applicants.\n"
        "- Ranking metrics (ROC, Gini, KS, AP) are computed on pre-calibration scores.\n"
        "- Log loss, Brier and cost use the deployed probabilities and the locked thresholds.\n"
        "- Percentile intervals retain the pairing between models, so differences are more "
        "precise than independent intervals."
    )
