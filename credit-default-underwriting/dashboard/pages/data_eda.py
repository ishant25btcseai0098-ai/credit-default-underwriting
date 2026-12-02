from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import utils as u

u.page_header(
    "Data & EDA",
    "The 150,000-row Kaggle training file with the pre-computed EDA tables from the training "
    "report. The summary numbers come from the saved artifacts, so the page works on a fresh "
    "clone; the row-level charts additionally need the raw CSV.",
    "🗂️",
)

target = "SeriousDlqin2yrs"
split = u.load_table("split").set_index("split")
verification = u.load_table("verification").set_index("check")
eda_table = u.load_table("eda")
eda = u.load_json("eda.json")
SHORT_TO_HEADER = dict(zip(u.NAMES, u.HEADERS))

total_rows = int(split["rows"].sum())
total_defaults = int(split["defaults"].sum())
observed_rate = float(verification.loc["default_rate", "observed"])

# --------------------------------------------------------------------------- #
# Raw file: optional on a fresh clone
# --------------------------------------------------------------------------- #
# ``data/raw`` is git-ignored (Kaggle terms), so a clone has only the artifacts. The row-level
# views below then offer an upload instead of failing, and every summary number still renders.
raw: pd.DataFrame | None = None
if u.RAW_CSV.is_file():
    raw = u.load_raw()
else:
    st.info(
        "The raw training file (`data/raw/cs-training.csv`) is not part of the repository, so "
        "the row-level charts below are waiting for it. Every summary number on this page still "
        "comes from `artifacts/`, and the rest of the dashboard is unaffected. Upload the Kaggle "
        "*Give Me Some Credit* training CSV to enable the distribution and duplicate checks for "
        "this session."
    )
    uploaded = st.file_uploader(
        "Upload cs-training.csv (optional, for the row-level charts)",
        type=["csv"],
        key="eda_raw_upload",
    )
    if uploaded is not None:
        try:
            candidate = pd.read_csv(uploaded, index_col=0)
        except Exception as exc:  # noqa: BLE001 - surface any parser error to the user
            st.error(f"Could not read the uploaded file: {exc}")
        else:
            if target in candidate.columns and set(u.HEADERS) <= set(candidate.columns):
                raw = candidate
                st.success(f"Loaded {len(raw):,} rows from the upload (this session only).")
            else:
                st.error(
                    "The file does not look like `cs-training.csv`: expected the index column, "
                    "the ten predictors and `SeriousDlqin2yrs`."
                )

duplicate_count = f"{int(raw.duplicated().sum()):,}" if raw is not None else "–"

u.metric_row(
    [
        ("Rows", f"{total_rows:,}", "All three splits, from `artifacts/tables/split.csv`."),
        ("Predictors", f"{len(u.HEADERS)}", None),
        ("Default rate", u.pct(observed_rate, 2), "Share of applicants with 90+ days past due within two years."),
        (
            "Missing income",
            u.pct(float(verification.loc["missing_income", "observed"])),
            "From the training-report verification table.",
        ),
        (
            "Missing dependents",
            u.pct(float(verification.loc["missing_dependents", "observed"])),
            None,
        ),
        (
            "Duplicate rows",
            duplicate_count,
            "Exact duplicate records in the 150,000-row file; needs the raw CSV."
            if raw is None
            else "Exact duplicate records in the full file.",
        ),
    ]
)

# --------------------------------------------------------------------------- #
# Class balance + distributions
# --------------------------------------------------------------------------- #
left, right = st.columns([1, 1.6], gap="large")

with left:
    fig = go.Figure(
        go.Pie(
            labels=["No serious delinquency", "Serious delinquency (90+ days)"],
            values=[total_rows - total_defaults, total_defaults],
            hole=0.55,
            marker_colors=[u.GREEN, u.RED],
            textinfo="percent",
        )
    )
    u.style_fig(fig, "Class balance", height=330)
    u.show_chart(fig)
    st.caption(
        f"{total_defaults:,} positives out of {total_rows:,}. Accuracy would be "
        f"{u.pct(1 - observed_rate)} by always predicting 'no default', which is why AP, KS "
        "and cost are used instead."
    )

with right:
    feature_choice = st.selectbox("Distribution of", list(u.FEATURE_LABELS.values()))
    header = [h for h, label in u.FEATURE_LABELS.items() if label == feature_choice][0]
    if raw is None:
        st.info(
            f"Upload the raw CSV above to plot the {feature_choice} distribution by outcome. "
            "The observed default rate by bin is available below from the saved tables."
        )
    else:
        trim = st.checkbox(
            "Trim to the 99.5th percentile (keeps extreme outliers out of the plot)", value=True
        )
        series = raw[header].dropna()
        if trim:
            upper = series.quantile(0.995)
            series = series[series <= upper]
        fig = go.Figure()
        for value, name, color in [(0, "No default", u.GREEN), (1, "Default", u.RED)]:
            mask = raw[header].notna() & raw[target].eq(value)
            subset = raw.loc[mask, header]
            if trim:
                subset = subset[subset <= series.max()]
            fig.add_trace(
                go.Histogram(
                    x=subset,
                    name=name,
                    marker_color=color,
                    opacity=0.6,
                    histnorm="probability",
                    nbinsx=50,
                )
            )
        fig.update_layout(barmode="overlay", xaxis_title=feature_choice, yaxis_title="Share of rows")
        u.style_fig(fig, f"{feature_choice} by outcome", height=330)
        u.show_chart(fig)

# --------------------------------------------------------------------------- #
# Missingness (training split, from the saved EDA table)
# --------------------------------------------------------------------------- #
st.markdown("#### Missingness")
missing = (
    eda_table.set_index("feature")
    .assign(share=lambda d: d["missing"] / d["count"])
    ["share"]
    .sort_values(ascending=False)
)
fig = go.Figure(
    go.Bar(
        x=[u.FEATURE_LABELS.get(SHORT_TO_HEADER.get(f, f), f) for f in missing.index],
        y=missing.values,
        marker_color=[u.RED if v > 0.01 else u.GREY for v in missing.values],
        text=[u.pct(v, 1) for v in missing.values],
        textposition="outside",
    )
)
fig.update_layout(yaxis=dict(title="Share missing", tickformat=".0%"))
u.style_fig(fig, "Missing share per field (training split)", height=330)
u.show_chart(fig)
st.caption(
    "Only income (19.8%) and dependents (2.6%) are missing. The pipeline adds an "
    "`income_missing` flag and median-imputes inside each training fold, so imputation never "
    "leaks validation information."
)

# --------------------------------------------------------------------------- #
# Correlation + VIF
# --------------------------------------------------------------------------- #
st.markdown("#### Collinearity")
left, right = st.columns([1.25, 1], gap="large")
with left:
    corr_table = u.load_table("correlation")
    corr = corr_table.set_index("feature")
    labels = [u.FEATURE_LABELS.get(c, c) for c in corr.columns]
    fig = go.Figure(
        go.Heatmap(
            z=corr.values,
            x=labels,
            y=labels,
            colorscale="RdBu",
            zmin=-1,
            zmax=1,
            text=np.round(corr.values, 2),
            texttemplate="%{text}",
            colorbar=dict(title="Spearman"),
        )
    )
    fig.update_layout(height=520)
    u.style_fig(fig, "Spearman correlation (training split)", height=520)
    fig.update_xaxes(tickangle=-35)
    u.show_chart(fig)

with right:
    vif = u.load_table("vif").sort_values("VIF", ascending=False)
    fig = go.Figure(
        go.Bar(
            x=vif["VIF"],
            y=[u.FEATURE_LABELS.get(f, f) for f in vif["feature"]],
            orientation="h",
            marker_color=[u.RED if v > 10 else u.GREEN for v in vif["VIF"]],
            text=[f"{v:,.1f}" for v in vif["VIF"]],
            textposition="outside",
        )
    )
    fig.add_vline(x=10, line_dash="dash", line_color=u.GREY, annotation_text="common VIF = 10 flag")
    fig.update_layout(xaxis=dict(title="VIF (log scale)", type="log"))
    u.style_fig(fig, "Variance inflation factors", height=470)
    u.show_chart(fig)
    st.caption(
        "VIF is computed on median-imputed fields with the ten raw columns; the late-payment "
        "counts are strongly related, and the scorecard drops redundant engineered aggregates "
        "to keep coefficient signs stable."
    )

# --------------------------------------------------------------------------- #
# Default rate by feature
# --------------------------------------------------------------------------- #
st.markdown("#### Default rate by feature bin")
by_feature = u.load_table("default_by_feature")
bin_feature = st.selectbox("Feature", list(u.FEATURE_LABELS.values()), index=0)
code = [h for h, label in u.FEATURE_LABELS.items() if label == bin_feature][0]
short_code = dict(zip(u.HEADERS, u.NAMES))[code]
subset = by_feature[by_feature["feature"] == short_code]
fig = go.Figure(
    go.Bar(
        x=subset["bin"],
        y=subset["mean"],
        marker_color=u.BLUE,
        customdata=subset["size"],
        hovertemplate="Bin %{x}<br>Default rate %{y:.2%}<br>Rows %{customdata}<extra></extra>",
    )
)
fig.add_hline(
    y=observed_rate,
    line_dash="dash",
    line_color=u.RED,
    annotation_text="overall rate",
)
fig.update_layout(xaxis_title=bin_feature, yaxis=dict(title="Default rate", tickformat=".0%"))
u.style_fig(fig, "Observed default rate by bin", height=360)
u.show_chart(fig)
fig.update_xaxes(tickangle=-30)

# --------------------------------------------------------------------------- #
# Summary + outlier notes
# --------------------------------------------------------------------------- #
st.markdown("#### Descriptive statistics (training split)")
st.dataframe(
    eda_table,
    hide_index=True,
    width="stretch",
    column_config={
        "feature": "Feature",
        "count": st.column_config.NumberColumn(format="%d"),
        "mean": st.column_config.NumberColumn(format="%.3f"),
        "std": st.column_config.NumberColumn(format="%.3f"),
        "min": st.column_config.NumberColumn(format="%.3f"),
        "50%": st.column_config.NumberColumn("median", format="%.3f"),
        "95%": st.column_config.NumberColumn(format="%.3f"),
        "99%": st.column_config.NumberColumn(format="%.3f"),
        "99.5%": st.column_config.NumberColumn(format="%.3f"),
        "max": st.column_config.NumberColumn(format="%.3f"),
        "missing": st.column_config.NumberColumn(format="%d"),
    },
)

st.markdown("#### Outliers, placeholders and other data notes")
notes = pd.DataFrame(
    [
        ("Revolving utilisation", f"Maximum {eda['util_max']:,.0f}× available credit", f"{eda['util_over_1000']} rows above 1,000× — capped at the 99.5th percentile by the pipeline."),
        ("Delinquency codes 96/98", f"{eda['late30']} rows per late-count column", "Treated as unknown repayment history, not as 96 late payments."),
        ("Invalid ages", f"{eda['age_zero']} rows with age ≤ 0", "Treated as missing."),
        ("Debt ratio without income", f"Median {eda['debt_median_missing']:,.0f} vs {eda['debt_median_observed']:.2f}", "Ratio is only meaningful when income is reported; the pipeline adds a debt proxy."),
        ("Income reporting and risk", f"{u.pct(eda['pd_missing_income'], 2)} vs {u.pct(eda['pd_known_income'], 2)}", "Default rate for missing vs reported income — a collection-regime marker, not a causal factor."),
    ],
    columns=["Topic", "Evidence", "How it is handled"],
)
st.dataframe(notes, hide_index=True, width="stretch")

with st.expander("Split provenance and verification checks"):
    st.dataframe(split.reset_index(), hide_index=True, width="stretch")
    st.dataframe(verification.reset_index(), hide_index=True, width="stretch")
    st.caption(
        "Splits are stratified by the target with seed 42; each split's row-index hash is "
        "recorded so the dashboard, report and tests all refer to the same rows."
    )

try:
    raw_label = str(u.RAW_CSV.relative_to(u.ROOT))
except ValueError:  # configured outside the project tree
    raw_label = str(u.RAW_CSV)

st.caption(
    f"Raw file: `{raw_label}` · "
    + ("loaded once and cached for the session." if raw is not None else "not in this checkout (git-ignored); upload it above for the row-level charts.")
)
