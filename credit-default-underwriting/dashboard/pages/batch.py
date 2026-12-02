from __future__ import annotations

import pandas as pd
import streamlit as st

import utils as u

u.page_header(
    "Batch scoring",
    "Score a file of applicants with the same validation rules as `scripts/predict.py`. "
    "Missing values are allowed; non-numeric, infinite or negative fields are rejected.",
    "📥",
)

THRESHOLD = float(u.model_bundle()["threshold"])
CHUNK = 500

st.markdown("#### 1 · Download a sample template")
template = u.sample_batch_template()
u.download_csv(template, "applicant_template.csv", "⬇️ Download sample template (CSV)")
st.caption(
    "The template contains four illustrative applicants: a good file, a risky file, a "
    "thin-file applicant with missing income, and a row carrying the 96 delinquency code."
)

st.markdown("#### 2 · Upload applicants")
uploaded = st.file_uploader(
    "CSV or JSON containing the ten original Kaggle columns",
    type=["csv", "json"],
    help="Extra columns are preserved in the download; only the ten credit fields are scored.",
)
if uploaded is None:
    st.info("Upload a CSV or JSON file to score a batch. Use the template above if you need a starting point.")
    with st.expander("Required columns"):
        st.code("\n".join(u.HEADERS), language="text")
    st.stop()

try:
    if uploaded.name.lower().endswith(".json"):
        raw = pd.read_json(uploaded)
    else:
        raw = pd.read_csv(uploaded)
except Exception as exc:  # noqa: BLE001 - surface any parser error to the user
    st.error(f"Could not read **{uploaded.name}**: {exc}")
    st.stop()

if raw.empty:
    st.warning("The uploaded file contains no rows.")
    st.stop()

numeric, errors = u.validate_frame(raw)
if errors:
    st.error("Validation failed — nothing was scored.")
    for message in errors:
        st.markdown(f"- {message}")
    with st.expander("Required columns"):
        st.code("\n".join(u.HEADERS), language="text")
    st.stop()

st.success(f"Validated **{len(numeric):,}** applicants · {len(numeric.columns)} required columns present.")

if len(numeric) > 20_000:
    st.warning(
        f"{len(numeric):,} rows is a large batch; scoring runs in chunks and may take a while."
    )

# --------------------------------------------------------------------------- #
# Score in chunks so the progress bar reflects real work
# --------------------------------------------------------------------------- #
progress = st.progress(0.0, text="Scoring applicants…")
scored: list[pd.DataFrame] = []
for start in range(0, len(numeric), CHUNK):
    block = numeric.iloc[start : start + CHUNK]
    scored.append(u.score_frame(block))
    done = min(start + CHUNK, len(numeric))
    progress.progress(done / len(numeric), text=f"Scoring applicants… {done:,}/{len(numeric):,}")
progress.empty()

scores = pd.concat(scored, ignore_index=True)
results = raw.copy()
results.columns = [str(c).strip() for c in results.columns]
results = results.reset_index(drop=True)
results["PD"] = scores["PD"].to_numpy()
results["decision"] = scores["decision"].to_numpy()
results["reasons"] = scores["reasons"].to_numpy()
results["data_flags"] = scores["data_flags"].to_numpy()

# --------------------------------------------------------------------------- #
# Summary
# --------------------------------------------------------------------------- #
st.markdown("#### 3 · Portfolio summary")
approved = results["decision"].eq("approve")
expected_cost = (
    u.COST_RATIO * results.loc[approved, "PD"].sum()
    + (1 - results.loc[~approved, "PD"]).sum()
) / len(results)
flagged = results["data_flags"].apply(lambda cell: bool(u.parse_list_cell(cell))).sum()

u.metric_row(
    [
        ("Applicants", f"{len(results):,}", None),
        ("Approved", f"{approved.sum():,} ({u.pct(approved.mean())})", None),
        ("Declined", f"{(~approved).sum():,} ({u.pct((~approved).mean())})", None),
        ("Mean PD", u.pct(results['PD'].mean(), 2), "Average predicted default probability across the batch."),
        ("Flagged rows", f"{flagged:,}", "Rows with at least one data-quality flag."),
        (
            "Expected cost / applicant",
            f"{expected_cost:.2f}",
            "Model-expectation cost at 5:1, using predicted PDs (not observed outcomes).",
        ),
    ]
)

row_filter, decision_filter = st.columns([2, 1])
min_pd = row_filter.slider("Show applicants with PD ≥", 0.0, 1.0, 0.0, 0.01)
decision_choice = decision_filter.selectbox("Decision", ["All", "approve", "decline"])
view = results[results["PD"] >= min_pd]
if decision_choice != "All":
    view = view[view["decision"] == decision_choice]

left, right = st.columns([1.1, 1], gap="large")
with left:
    st.markdown(f"**Scored applicants** ({len(view):,} of {len(results):,})")
    display = view.copy()
    display["reasons"] = display["reasons"].apply(lambda cell: " ".join(u.parse_list_cell(cell)) or "—")
    display["data_flags"] = display["data_flags"].apply(u.describe_flags)
    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
        height=420,
        column_config={
            "PD": st.column_config.NumberColumn(format="%.4f"),
            "decision": st.column_config.TextColumn("decision"),
            "reasons": st.column_config.TextColumn("adverse factors", width="large"),
            "data_flags": st.column_config.TextColumn("data flags", width="medium"),
        },
    )

with right:
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=results["PD"],
            nbinsx=60,
            marker_color=u.BLUE,
            name="Applicants",
            hovertemplate="PD %{x:.3f}<br>%{y} applicants<extra></extra>",
        )
    )
    fig.add_vline(
        x=THRESHOLD,
        line_dash="dash",
        line_color=u.RED,
        annotation_text=f"threshold {THRESHOLD:.4f}",
        annotation_position="top right",
    )
    fig.update_layout(xaxis_title="Predicted probability of default", yaxis_title="Applicants", showlegend=False)
    u.style_fig(fig, "Distribution of predicted PD", height=420)
    u.show_chart(fig)

st.caption(
    "Decisions use the locked threshold from the champion bundle; no batch-specific "
    "re-tuning happens here."
)

st.markdown("#### 4 · Download")
u.download_csv(results, "decisions.csv", "⬇️ Download decisions.csv")
st.caption(
    "The download keeps your original columns and adds `PD`, `decision`, `reasons` "
    "(JSON list of adverse factors) and `data_flags` (JSON list of data-quality flags), "
    "matching the output format of `scripts/predict.py`."
)
