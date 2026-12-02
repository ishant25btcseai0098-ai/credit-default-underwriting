"""Shared helpers for the credit-default underwriting dashboard.

Everything path-related is derived from this file's location (project root is
``dashboard/..``), so the app runs from any working directory.  The ML code is
never modified: the dashboard loads the saved artifacts and calls the project's
own ``scripts/predict.py`` implementation.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import yaml

# --------------------------------------------------------------------------- #
# Paths and project imports
# --------------------------------------------------------------------------- #
DASH = Path(__file__).resolve().parent
ROOT = DASH.parent
SRC = ROOT / "src"
ARTIFACTS = ROOT / "artifacts"
TABLES = ARTIFACTS / "tables"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
RAW_CSV = ROOT / "data" / "raw" / "cs-training.csv"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from credit.data import HEADERS, NAMES  # noqa: E402  (needs sys.path above)

# --------------------------------------------------------------------------- #
# Constants shared by every page
# --------------------------------------------------------------------------- #
DISCLAIMER = "Educational simulation – not for real lending decisions."
COST_RATIO = 5  # project assumption: approving a defaulter costs 5x declining a good customer
# Method constants quoted in the UI come from the project config so they cannot drift.
_CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text())
BOOTSTRAP = int(_CONFIG.get("bootstrap", 1000))

GREEN = "#16a34a"
RED = "#dc2626"
AMBER = "#d97706"
BLUE = "#2563eb"
GREY = "#64748b"

MODEL_COLORS = {
    "boost": BLUE,
    "scorecard": "#7c3aed",
    "lda": "#0891b2",
    "no_age": "#ea580c",
}
MODEL_LABELS = {
    "boost": "LightGBM (champion)",
    "scorecard": "LR scorecard",
    "lda": "LDA (shrinkage)",
    "no_age": "LightGBM, no age",
}

FEATURE_LABELS = {
    "RevolvingUtilizationOfUnsecuredLines": "Revolving utilisation",
    "age": "Age",
    "NumberOfTime30-59DaysPastDueNotWorse": "30–59 day delinquencies",
    "DebtRatio": "Debt ratio",
    "MonthlyIncome": "Monthly income",
    "NumberOfOpenCreditLinesAndLoans": "Open credit lines",
    "NumberOfTimes90DaysLate": "90+ day delinquencies",
    "NumberRealEstateLoansOrLines": "Real-estate loans",
    "NumberOfTime60-89DaysPastDueNotWorse": "60–89 day delinquencies",
    "NumberOfDependents": "Dependents",
}

# Business-readable names for the engineered feature columns used in the artifacts
# (monitoring, PSI, SHAP tables). Distinct from FEATURE_LABELS, which maps the ten
# original Kaggle input columns.
ENGINEERED_LABELS = {
    "util": "Revolving utilisation",
    "age": "Age",
    "late30": "30–59 day delinquencies",
    "late60": "60–89 day delinquencies",
    "late90": "90+ day delinquencies",
    "total_late": "Total late payments",
    "severity": "Delinquency severity",
    "any_late": "Any late payment",
    "debt_ratio": "Debt ratio",
    "debt_proxy": "Estimated debt burden",
    "income": "Monthly income",
    "income_missing": "Income not reported",
    "dependents": "Dependents",
    "lines": "Open credit lines",
    "estate": "Real-estate loans",
    "delinq_unknown": "Delinquency record unknown",
    "calibrated_PD": "Predicted PD (score)",
}

FLAG_TEXT = {
    "invalid_age_treated_as_missing": "Age ≤ 0 was treated as missing.",
    "age_missing": "Age is missing.",
    "delinquency_placeholder_96_98_treated_as_unknown": (
        "Delinquency code 96/98 was treated as unknown repayment history."
    ),
    "income_missing": "Monthly income was not reported (missing).",
}

PRESETS: dict[str, dict[str, Any]] = {
    "Good applicant": {
        "RevolvingUtilizationOfUnsecuredLines": 0.15,
        "age": 45,
        "NumberOfTime30-59DaysPastDueNotWorse": 0,
        "DebtRatio": 0.25,
        "MonthlyIncome": 8000.0,
        "NumberOfOpenCreditLinesAndLoans": 12,
        "NumberOfTimes90DaysLate": 0,
        "NumberRealEstateLoansOrLines": 1,
        "NumberOfTime60-89DaysPastDueNotWorse": 0,
        "NumberOfDependents": 1,
    },
    "Risky applicant": {
        "RevolvingUtilizationOfUnsecuredLines": 0.95,
        "age": 29,
        "NumberOfTime30-59DaysPastDueNotWorse": 4,
        "DebtRatio": 1.8,
        "MonthlyIncome": 2200.0,
        "NumberOfOpenCreditLinesAndLoans": 5,
        "NumberOfTimes90DaysLate": 2,
        "NumberRealEstateLoansOrLines": 0,
        "NumberOfTime60-89DaysPastDueNotWorse": 1,
        "NumberOfDependents": 3,
    },
    "Thin-file borderline": {
        "RevolvingUtilizationOfUnsecuredLines": 0.72,
        "age": 24,
        "NumberOfTime30-59DaysPastDueNotWorse": 1,
        "DebtRatio": 0.4,
        "MonthlyIncome": None,
        "NumberOfOpenCreditLinesAndLoans": 2,
        "NumberOfTimes90DaysLate": 0,
        "NumberRealEstateLoansOrLines": 0,
        "NumberOfTime60-89DaysPastDueNotWorse": 0,
        "NumberOfDependents": None,
    },
}

CSS = """
<style>
  .disclaimer {
    background: rgba(245, 158, 11, 0.12);
    border-left: 4px solid #f59e0b;
    padding: 0.55rem 0.9rem;
    border-radius: 0.4rem;
    font-size: 0.88rem;
    margin: 0 0 1rem 0;
    color: inherit;
  }
  .badge {
    display: inline-block;
    padding: 0.35rem 1rem;
    border-radius: 999px;
    font-weight: 700;
    letter-spacing: 0.02em;
    font-size: 1.05rem;
  }
  .badge-approve { background: #16a34a; color: #ffffff; }
  .badge-decline { background: #dc2626; color: #ffffff; }
  .hero {
    border: 1px solid rgba(100, 116, 139, 0.25);
    border-radius: 0.65rem;
    padding: 0.9rem 1.1rem;
    margin-bottom: 0.6rem;
  }
  .muted { color: #64748b; font-size: 0.85rem; }
  .pill {
    display: inline-block;
    padding: 0.12rem 0.55rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
  }
  .pill-green { background: rgba(22, 163, 74, 0.15); color: #15803d; }
  .pill-amber { background: rgba(217, 119, 6, 0.18); color: #b45309; }
  .pill-red   { background: rgba(220, 38, 38, 0.15); color: #b91c1c; }
  .pill-grey  { background: rgba(100, 116, 139, 0.15); color: #475569; }
  div[data-testid="stMetricValue"] { font-size: 1.55rem; }
</style>
"""


# --------------------------------------------------------------------------- #
# Small formatting helpers
# --------------------------------------------------------------------------- #
def pct(value: float | int | None, digits: int = 1) -> str:
    """Format a fraction as a percentage."""
    if value is None or pd.isna(value):
        return "–"
    return f"{value * 100:.{digits}f}%"


def num(value: float | int | None, digits: int = 3) -> str:
    """Format a number with a fixed number of decimals."""
    if value is None or pd.isna(value):
        return "–"
    return f"{value:.{digits}f}"


def parse_list_cell(raw: Any) -> list[str]:
    """Parse the JSON-encoded list stored in ``reasons`` / ``data_flags`` columns."""
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if not isinstance(raw, str) or not raw.strip():
        return []
    try:
        value = json.loads(raw)
    except ValueError:
        return []
    return [str(x) for x in value] if isinstance(value, list) else []


def describe_flags(raw: Any) -> str:
    """Turn raw ``data_flags`` into a readable sentence."""
    flags = parse_list_cell(raw)
    if not flags:
        return "No data-quality flags."
    return " ".join(FLAG_TEXT.get(f, f.replace("_", " ").capitalize() + ".") for f in flags)


# --------------------------------------------------------------------------- #
# Cached data / model access
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading the saved model bundle…")
def model_bundle() -> dict:
    """Champion bundle: calibrated pipeline, raw shuttle and locked threshold."""
    return joblib.load(ARTIFACTS / "model.joblib")


@st.cache_resource(show_spinner=False)
def linear_bundle() -> dict:
    """Interpretable challengers: LR scorecard, full LR and shrunken LDA."""
    return joblib.load(ARTIFACTS / "linear.joblib")


@st.cache_data(show_spinner=False)
def load_json(name: str) -> dict:
    """Read a JSON artifact from ``artifacts/``."""
    return json.loads((ARTIFACTS / name).read_text())


@st.cache_data(show_spinner=False)
def load_table(name: str) -> pd.DataFrame:
    """Read a pre-computed table from ``artifacts/tables/``."""
    return pd.read_csv(TABLES / f"{name}.csv")


@st.cache_data(show_spinner="Reading the raw training data (150,000 rows)…")
def load_raw() -> pd.DataFrame:
    """Load the Kaggle training file with its index column and target."""
    return pd.read_csv(RAW_CSV, index_col=0)


@st.cache_data(show_spinner=False)
def read_report(name: str) -> str:
    """Read a markdown report from ``reports/``."""
    return (REPORTS / name).read_text()


_IMAGE_LINK = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)\)")
_FILE_LINK = re.compile(r"(?<!!)\[([^\]]+)\]\(([^)\s]+)\)")


@st.cache_data(show_spinner=False, max_entries=6)
def prepare_report(markdown: str) -> str:
    """Make a report render correctly inside Streamlit.

    The reports on disk link to sibling files (``figures/*.png``, ``../artifacts/...``)
    and to each other. Those relative paths do not exist as app routes, so served as-is
    they produce broken images and dead links. Images inside ``reports/`` are inlined as
    data URLs; other relative links are shown as ``text (`path`)`` instead.
    """
    import base64

    def embed(match: re.Match[str]) -> str:
        alt, target = match.group(1), match.group(2)
        if target.startswith(("http://", "https://", "data:")):
            return match.group(0)
        path = (REPORTS / target).resolve()
        try:
            path.relative_to(REPORTS.resolve())
        except ValueError:
            return f"*{alt}*"
        if not path.is_file():
            return f"*{alt}*"
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"![{alt}](data:{mime};base64,{encoded})"

    text = _IMAGE_LINK.sub(embed, markdown)
    return _FILE_LINK.sub(
        lambda m: m.group(1)
        if m.group(2).startswith(("http://", "https://", "#"))
        else f"{m.group(1)} (`{m.group(2)}`)",
        text,
    )


def figure_path(name: str) -> Path:
    """Path to a saved report figure."""
    return FIGURES / name


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _predict_module():
    """Import the project's ``scripts/predict.py`` without duplicating its logic."""
    spec = importlib.util.spec_from_file_location(
        "credit_predict", ROOT / "scripts" / "predict.py"
    )
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise ImportError("Could not load scripts/predict.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@st.cache_data(show_spinner=False, max_entries=64)
def score_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Score a frame of raw Kaggle columns; returns PD, decision, reasons, flags."""
    return _predict_module().predict(frame, model_bundle())


def applicant_frame(values: dict[str, Any]) -> pd.DataFrame:
    """Build a one-row scoring frame in the canonical column order."""
    return pd.DataFrame([[values[h] for h in HEADERS]], columns=HEADERS)


def score_applicant(values: dict[str, Any]) -> dict[str, Any]:
    """Score one applicant and return parsed Python structures."""
    out = score_frame(applicant_frame(values)).iloc[0]
    return {
        "PD": float(out["PD"]),
        "decision": str(out["decision"]),
        "reasons": parse_list_cell(out["reasons"]),
        "flags": parse_list_cell(out["data_flags"]),
    }


def validate_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Validate an uploaded frame with the same rules as ``scripts/predict.py``.

    Returns the numeric scoring frame plus a list of human-readable problems.
    Missing values are allowed; non-numeric, infinite and negative fields are not.
    """
    errors: list[str] = []
    work = df.copy()
    work.columns = [str(c).strip() for c in work.columns]
    # A file with the same header twice makes column selection return a frame, not a series.
    duplicates = work.columns[work.columns.duplicated()].unique().tolist()
    if duplicates:
        errors.append("Duplicate column name(s): " + ", ".join(map(str, duplicates)))
        return pd.DataFrame(columns=HEADERS), errors
    missing = [c for c in HEADERS if c not in work.columns]
    if missing:
        errors.append("Missing required column(s): " + ", ".join(missing))
        return pd.DataFrame(columns=HEADERS), errors

    numeric = work[HEADERS].apply(pd.to_numeric, errors="coerce")
    coerced = [c for c in HEADERS if numeric[c].isna().sum() > work[c].isna().sum()]
    if coerced:
        errors.append("Non-numeric values found in: " + ", ".join(coerced))
    values = numeric.to_numpy(dtype=float)
    if np.isinf(values).any():
        errors.append("Infinite values are not valid credit fields.")
    negative = [c for c in HEADERS if (numeric[c] < 0).any()]
    if negative:
        errors.append("Negative values are invalid in: " + ", ".join(negative))
    return numeric, errors


@st.cache_data(show_spinner=False)
def shap_contributions(row: tuple[float, ...]) -> tuple[pd.DataFrame, float]:
    """Grouped TreeSHAP contributions (log-odds) for one applicant.

    Age is removed from the returned groups by policy: it still affects the
    score but is never displayed as an explanation.
    """
    from credit.explain import GROUP, LABEL

    bundle = model_bundle()
    base = bundle["base"]
    frame = pd.DataFrame([row], columns=HEADERS)
    prepared = base[:2].transform(frame)
    phi = base[-1].booster_.predict(prepared, pred_contrib=True)[0]
    grouped = pd.Series(phi[:-1], index=prepared.columns).groupby(GROUP).sum()
    base_value = float(phi[-1])
    grouped = grouped.drop(index=[g for g in ("age",) if g in grouped.index])
    table = pd.DataFrame(
        {
            "group": grouped.index,
            "label": [LABEL.get(g, g) for g in grouped.index],
            "contribution": grouped.to_numpy(dtype=float),
        }
    )
    return table, base_value


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #
PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}


def show_chart(fig, key: str | None = None) -> None:
    """Render a Plotly figure full-width."""
    st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, key=key)


def style_fig(fig, title: str | None = None, height: int = 360):
    """Apply the theme-aware Plotly styling used across pages."""
    fig.update_layout(
        template="streamlit",
        height=height,
        title=title,
        margin=dict(l=10, r=10, t=50 if title else 20, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, x=0),
        hoverlabel=dict(namelength=-1),
    )
    return fig


def pd_gauge(pd_value: float, threshold: float):
    """Gauge chart for one probability of default."""
    import plotly.graph_objects as go

    color = RED if pd_value >= threshold else GREEN
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pd_value,
            number={"valueformat": ".1%", "font": {"size": 38}},
            title={"text": "Probability of default (2 years)"},
            gauge={
                "axis": {"range": [0, 1], "tickformat": ".0%"},
                "bar": {"color": color, "thickness": 0.28},
                "steps": [
                    {"range": [0, threshold], "color": "rgba(22, 163, 74, 0.18)"},
                    {"range": [threshold, 1], "color": "rgba(220, 38, 38, 0.16)"},
                ],
                "threshold": {
                    "line": {"color": "#111827", "width": 3},
                    "thickness": 0.85,
                    "value": threshold,
                },
            },
        )
    )
    fig.update_layout(
        template="streamlit",
        height=290,
        margin=dict(l=25, r=25, t=60, b=10),
        annotations=[
            dict(
                text=f"Decision threshold {threshold:.2%}",
                x=0.5,
                y=-0.08,
                xref="paper",
                yref="paper",
                showarrow=False,
                font=dict(size=12, color=GREY),
            )
        ],
    )
    return fig


def shap_waterfall(row: tuple[float, ...], threshold: float, top_n: int = 8):
    """Plotly waterfall of grouped SHAP contributions for one applicant.

    The residual group ("other factors") absorbs age and the smaller groups so
    the final bar equals the model's full log-odds margin even though age is
    never displayed.
    """
    import plotly.graph_objects as go

    table, base_value = shap_contributions(row)
    ranked = table.reindex(table.contribution.abs().sort_values(ascending=False).index)
    shown = ranked.head(top_n)
    residual = float(table.contribution.sum() - shown.contribution.sum())
    # Contributions in log-odds for the boosted base model; final margin = base + all.
    final = base_value + float(table.contribution.sum())

    labels = [f"Starting point" ] + shown.label.tolist() + ["Other factors", "Final margin"]
    measures = ["absolute"] + ["relative"] * len(shown) + ["relative", "total"]
    values = [base_value] + shown.contribution.tolist() + [residual, 0.0]
    text = [num(base_value, 2)] + [f"{v:+.2f}" for v in shown.contribution] + [f"{residual:+.2f}", num(final, 2)]

    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=measures,
            x=labels,
            y=values,
            text=text,
            textposition="outside",
            connector={"line": {"color": "rgba(100,116,139,0.5)"}},
            increasing={"marker": {"color": RED}},
            decreasing={"marker": {"color": GREEN}},
            totals={"marker": {"color": BLUE}},
        )
    )
    fig.update_layout(
        yaxis_title="Log-odds of default",
        showlegend=False,
    )
    style_fig(fig, "Why this applicant got this score", height=420)
    fig.update_xaxes(tickangle=-35)
    return fig


# --------------------------------------------------------------------------- #
# Page chrome
# --------------------------------------------------------------------------- #
def apply_theme() -> None:
    """Inject the small custom stylesheet (called once from ``app.py``)."""
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "", icon: str = "") -> None:
    """Consistent page title plus the always-visible disclaimer banner."""
    heading = f"{icon} {title}".strip()
    st.markdown(f"## {heading}")
    if subtitle:
        st.markdown(f"<div class='muted'>{subtitle}</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='disclaimer'>⚠️ {DISCLAIMER}</div>", unsafe_allow_html=True)


def decision_badge(decision: str) -> str:
    """HTML badge for an approve/decline decision."""
    if decision.lower() == "decline":
        return "<span class='badge badge-decline'>DECLINE</span>"
    return "<span class='badge badge-approve'>APPROVE</span>"


def metric_row(items: list[tuple[str, str, str | None]]) -> None:
    """Render a row of st.metric cards; items are (label, value, help)."""
    columns = st.columns(len(items))
    for column, (label, value, help_text) in zip(columns, items):
        with column:
            st.metric(label, value, help=help_text)


def download_csv(df: pd.DataFrame, filename: str, label: str = "Download CSV") -> None:
    """Offer a DataFrame as a CSV download."""
    st.download_button(
        label,
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        width="stretch",
    )


def cost_curve_at_ratio(curve: pd.DataFrame, ratio: float, n: int = 30_000, defaults: int = 2005) -> pd.Series:
    """Recompute simulated cost per applicant from the validation curve.

    ``validation_cost_curve.csv`` was produced at a fixed 5:1 cost ratio.  The
    per-threshold approval rate and approved-bad rate carry enough information to
    re-price the same decisions at any cost ratio without re-scoring anyone:
    cost = (ratio * approved_defaults + declined_goods) / n.
    """
    approval = curve["approval"].fillna(0.0).clip(0, 1)
    bad_rate = curve["approved_bad_rate"].fillna(0.0)
    approved_bad = approval * bad_rate * n
    declined_all = (1 - approval) * n
    declined_good = (declined_all - (defaults - approved_bad)).clip(lower=0)
    return (ratio * approved_bad + declined_good) / n


def sample_batch_template() -> pd.DataFrame:
    """A small, valid upload template that exercises missing and flagged values."""
    rows = [PRESETS["Good applicant"], PRESETS["Risky applicant"], PRESETS["Thin-file borderline"]]
    # One row with unknown delinquency codes so the data-quality flags are visible.
    unknown = dict(rows[0])
    unknown["NumberOfTime30-59DaysPastDueNotWorse"] = 96
    unknown["NumberOfTime60-89DaysPastDueNotWorse"] = 96
    unknown["NumberOfTimes90DaysLate"] = 96
    unknown["MonthlyIncome"] = None
    # Build once: concatenating an all-NA column triggers a pandas concat deprecation.
    return pd.DataFrame(rows + [unknown], columns=HEADERS)
