import streamlit as st
import utils as u

u.page_header(
    "Overview",
    "A calibrated LightGBM underwriting simulation built on Kaggle's "
    "*Give Me Some Credit* data — every number below is read from the saved artifacts.",
    "🏠",
)

results = u.load_json("results.json")
metadata = u.load_json("metadata.json")
tables_test = u.load_table("test")
boost = tables_test.loc[tables_test["model"] == "boost"].iloc[0]
baseline = results["baseline"]

# Figures quoted in prose are pulled from the artifacts rather than typed in, so they
# cannot drift after a re-run.
segments = u.load_table("segments")
overall_segment = segments.loc[segments["group"] == "overall"].iloc[0]
split = u.load_table("split").set_index("split")
verification = u.load_table("verification").set_index("check")
calibration_table = u.load_table("calibration")
approved_bad = float(overall_segment["approved_bad_rate"])
cost_reduction = 1 - float(boost["cost"]) / float(baseline["approve_all"])
total_rows = int(split["rows"].sum())
split_sizes = " / ".join(f"{int(split.loc[name, 'rows']):,}" for name in ("train", "validation", "test"))

# --------------------------------------------------------------------------- #
# Headline KPIs (held-out test split, 30,000 applicants)
# --------------------------------------------------------------------------- #
u.metric_row(
    [
        ("ROC-AUC", u.num(boost["ROC"], 4), "Probability a defaulter outranks a non-defaulter."),
        ("Gini", u.num(boost["Gini"], 4), "2 × ROC-AUC − 1."),
        ("KS", u.num(boost["KS"], 4), "Maximum separation between default and non-default score distributions."),
        ("Average precision", u.num(boost["AP"], 4), "Precision-recall area; sensitive to the 6.7% default rate."),
    ]
)
u.metric_row(
    [
        ("Brier score", u.num(boost["Brier"], 4), "Mean squared error of the predicted probabilities."),
        ("Calibration error (ECE)", u.num(boost["ECE"], 4), "Count-weighted gap between predicted and observed default rates."),
        ("Approval rate", u.pct(boost["approval"]), "Share of held-out applicants approved at the locked threshold."),
        (
            "Simulated cost / applicant",
            u.num(boost["cost"], 4),
            "Cost = 5 × approved defaulters + 1 × declined good customers, divided by applicants.",
        ),
    ]
)

st.markdown("")

left, right = st.columns([1.05, 1], gap="large")

with left:
    with st.container(border=True):
        st.markdown("#### Champion model")
        st.markdown(
            f"**LightGBM** (engineered features, unweighted, raw probability mapping) · "
            f"locked decision threshold **{u.num(boost['threshold'], 4)}** · "
            f"calibration **{boost['calibration']}**."
        )
        st.markdown(
            f"At the 5:1 cost assumption the policy approves **{u.pct(boost['approval'])}** of "
            f"applicants; the approved pool has an observed default rate of "
            f"**{u.pct(approved_bad, 2)}** on test. "
            f"Decision accuracy is **{u.pct(boost['decision_accuracy'])}** — "
            "accuracy is deliberately not the headline metric for a 6.7% event rate."
        )
        st.caption(
            "Champion selected and threshold fixed on the validation split before the test "
            "fold was scored. The dashboard never re-trains or re-tunes anything."
        )

    with st.container(border=True):
        st.markdown("#### Simulated cost vs naive baselines")
        import plotly.graph_objects as go

        names = ["Champion policy", "Approve everyone", "Decline everyone"]
        values = [boost["cost"], baseline["approve_all"], baseline["reject_all"]]
        fig = go.Figure(
            go.Bar(
                x=names,
                y=values,
                marker_color=[u.BLUE, u.GREEN, u.RED],
                text=[u.num(v, 4) for v in values],
                textposition="outside",
            )
        )
        fig.update_layout(yaxis_title="Cost per applicant (units)", showlegend=False)
        u.style_fig(fig, height=320)
        u.show_chart(fig)
        st.caption(
            f"Approve-everyone pays 5 units for every default "
            f"(cost {u.num(baseline['approve_all'], 4)}). "
            f"Decline-everyone pays 1 unit for every good customer "
            f"(cost {u.num(baseline['reject_all'], 4)}). "
            f"The policy costs {u.num(boost['cost'], 4)} — a {u.pct(cost_reduction)} reduction "
            f"versus approve-all."
        )

with right:
    with st.container(border=True):
        st.markdown("#### Dataset facts")
        eda = u.load_json("eda.json")
        facts = [
            ("Rows / predictors", f"{total_rows:,} / {len(u.HEADERS)}"),
            (
                "Default prevalence",
                u.pct(float(verification.loc["default_rate", "observed"]), 2),
            ),
            ("Train / validation / test", split_sizes),
            (
                "Missing monthly income",
                u.pct(float(verification.loc["missing_income", "observed"])),
            ),
            (
                "Missing dependents",
                u.pct(float(verification.loc["missing_dependents", "observed"])),
            ),
            ("Delinquency code 96/98", f"{eda['late30']} rows per late-count column"),
            ("Largest utilisation value", f"{eda['util_max']:,.0f}× available credit"),
        ]
        st.dataframe(
            {"Item": [f[0] for f in facts], "Value": [f[1] for f in facts]},
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Splits are stratified and reproducible (seed 42, sha256-checked in "
            "`artifacts/tables/split.csv`)."
        )

    with st.container(border=True):
        st.markdown("#### Evidence available")
        st.markdown(
            f"- **{int(split.loc['test', 'rows']):,}** sealed test applicants with paired "
            "bootstrap intervals\n"
            f"- **{len(calibration_table)}** calibration configurations across four model families\n"
            f"- **{u.BOOTSTRAP:,}** bootstrap resamples for ranking and cost differences\n"
            "- Global + local SHAP, PDP/ICE, reason codes and data-quality flags\n"
            "- PSI drift table and segment (thin-file, age-band) diagnostics"
        )

st.markdown("#### Model line-up (held-out test)")
display = tables_test[
    ["model", "calibration", "threshold", "approval", "cost", "ROC", "AP", "Brier", "ECE"]
].rename(
    columns={
        "model": "Model",
        "calibration": "Calibration",
        "threshold": "Threshold",
        "approval": "Approval",
        "cost": "Cost / applicant",
        "ROC": "ROC-AUC",
        "AP": "AP",
        "Brier": "Brier",
        "ECE": "ECE",
    }
)
st.dataframe(
    display,
    hide_index=True,
    width="stretch",
    column_config={
        "Threshold": st.column_config.NumberColumn(format="%.4f"),
        "Approval": st.column_config.NumberColumn(format="percent"),
        "Cost / applicant": st.column_config.NumberColumn(format="%.4f"),
        "ROC-AUC": st.column_config.NumberColumn(format="%.4f"),
        "AP": st.column_config.NumberColumn(format="%.4f"),
        "Brier": st.column_config.NumberColumn(format="%.4f"),
        "ECE": st.column_config.NumberColumn(format="%.4f"),
    },
)
st.caption(
    "`boost` = LightGBM champion · `scorecard` = interpretable L2 logistic regression · "
    "`lda` = shrunken linear discriminant · `no_age` = champion without the age feature."
)

with st.expander("What this dashboard does **not** claim"):
    st.markdown(
        "- These are simulated decisions, not realised loan profits, recoveries or losses.\n"
        "- The data are a public Kaggle sample, not a portfolio from a specific lender.\n"
        "- No temporal validation, no alternative data, no fairness certification.\n"
        "- Reason codes describe model contributions, not causal explanations.\n"
        "- Intended use is education and model comparison only."
    )

st.caption(
    f"Artifacts generated {metadata['timestamp_utc'][:16].replace('T', ' ')} UTC · "
    f"Python {metadata['python']} · seed {metadata['seed']} · "
    f"data sha256 {metadata['data_sha256'][:12]}…"
)
