from __future__ import annotations

from typing import Any

import streamlit as st

import utils as u

u.page_header(
    "Single applicant scoring",
    "Enter the ten original credit fields, score the applicant with the saved champion "
    "bundle, and see the decision, reason codes and data-quality flags.",
    "🧾",
)

bundle = u.model_bundle()
THRESHOLD = float(bundle["threshold"])

# --------------------------------------------------------------------------- #
# Session state: the applicant currently on screen
# --------------------------------------------------------------------------- #
if "applicant" not in st.session_state:
    st.session_state.applicant = dict(u.PRESETS["Good applicant"])
    st.session_state.applicant_label = "Good applicant"
    st.session_state.gen = 0  # bumps on every preset so form widgets get fresh defaults


def gk(header: str) -> str:
    """Widget key that changes when a preset is loaded (avoids stale form state)."""
    return f"f_{header}_{st.session_state.gen}"


def apply_preset(name: str) -> None:
    """Load a preset: store its values and give the form a fresh generation."""
    st.session_state.applicant = dict(u.PRESETS[name])
    st.session_state.applicant_label = name
    st.session_state.gen = st.session_state.get("gen", 0) + 1
    st.session_state.whatif_seed = name


st.markdown("**Try a preset applicant**")
preset_cols = st.columns(3)
preset_cols[0].button(
    "🙂 Good applicant",
    on_click=apply_preset,
    args=("Good applicant",),
    width="stretch",
    help="Long history, low utilisation, no delinquencies.",
)
preset_cols[1].button(
    "🔥 Risky applicant",
    on_click=apply_preset,
    args=("Risky applicant",),
    width="stretch",
    help="High utilisation, several recent delinquencies and a low income.",
)
preset_cols[2].button(
    "🪶 Thin-file borderline",
    on_click=apply_preset,
    args=("Thin-file borderline",),
    width="stretch",
    help="Two open lines, no real-estate loan, income not reported — close to the cutoff.",
)
st.caption(
    f"Editing any field and pressing **Score applicant** replaces the preset. "
    f"Current profile: *{st.session_state.applicant_label}*."
)

prefill = st.session_state.applicant
age_value = int(prefill["age"] or 45)

# --------------------------------------------------------------------------- #
# Input form
# --------------------------------------------------------------------------- #
with st.form("applicant_form"):
    st.markdown("#### Applicant details")
    col1, col2 = st.columns(2, gap="large")

    util = col1.slider(
        "Revolving utilisation (share of available credit used)",
        0.0,
        1.5,
        float(prefill["RevolvingUtilizationOfUnsecuredLines"] or 0.0),
        0.01,
        key=gk("RevolvingUtilizationOfUnsecuredLines"),
        help="0 = none of the available revolving credit is used, 1 = fully used. Values above 1 occur in the data.",
    )
    age = col2.slider(
        "Age at application",
        18,
        95,
        age_value,
        key=gk("age"),
        help="Age is a model input but is never printed as a decline reason.",
    )
    late30 = col1.number_input(
        "30–59 day late payments (past 2 years)",
        0,
        20,
        int(prefill["NumberOfTime30-59DaysPastDueNotWorse"] or 0),
        key=gk("NumberOfTime30-59DaysPastDueNotWorse"),
    )
    late60 = col2.number_input(
        "60–89 day late payments (past 2 years)",
        0,
        20,
        int(prefill["NumberOfTime60-89DaysPastDueNotWorse"] or 0),
        key=gk("NumberOfTime60-89DaysPastDueNotWorse"),
    )
    late90 = col1.number_input(
        "90+ day late payments (past 2 years)",
        0,
        20,
        int(prefill["NumberOfTimes90DaysLate"] or 0),
        key=gk("NumberOfTimes90DaysLate"),
    )
    debt_ratio = col2.number_input(
        "Debt ratio (monthly debt ÷ monthly income)",
        0.0,
        10.0,
        float(prefill["DebtRatio"] or 0.0),
        0.01,
        key=gk("DebtRatio"),
        help="Defined as a ratio when income is reported; otherwise the raw reported amount.",
    )
    income = col1.number_input(
        "Monthly income",
        0.0,
        1_000_000.0,
        float(prefill["MonthlyIncome"] or 0.0),
        100.0,
        key=gk("MonthlyIncome"),
        help="Ignored when 'Income not reported' is ticked.",
    )
    income_unknown = col1.checkbox(
        "Income not reported (missing)",
        value=prefill["MonthlyIncome"] is None,
        key=gk("income_unknown"),
    )
    lines = col2.number_input(
        "Open credit lines and loans",
        0,
        60,
        int(prefill["NumberOfOpenCreditLinesAndLoans"] or 0),
        key=gk("NumberOfOpenCreditLinesAndLoans"),
    )
    estate = col1.number_input(
        "Real-estate loans or lines",
        0,
        20,
        int(prefill["NumberRealEstateLoansOrLines"] or 0),
        key=gk("NumberRealEstateLoansOrLines"),
    )
    dependents = col2.number_input(
        "Dependents",
        0,
        20,
        int(prefill["NumberOfDependents"] or 0),
        key=gk("NumberOfDependents"),
    )
    dependents_unknown = col2.checkbox(
        "Dependents not reported",
        value=prefill["NumberOfDependents"] is None,
        key=gk("dependents_unknown"),
    )
    delinq_unknown = st.checkbox(
        "Delinquency record unknown (code 96 on all three late counts)",
        value=False,
        key=gk("delinq_unknown"),
        help="96/98 are placeholder codes in this dataset; the pipeline treats them as unknown history.",
    )

    submitted = st.form_submit_button("Score applicant", type="primary", width="stretch")

if submitted:
    values: dict[str, Any] = {
        "RevolvingUtilizationOfUnsecuredLines": util,
        "age": age,
        "NumberOfTime30-59DaysPastDueNotWorse": 96 if delinq_unknown else late30,
        "DebtRatio": debt_ratio,
        "MonthlyIncome": None if income_unknown else income,
        "NumberOfOpenCreditLinesAndLoans": lines,
        "NumberOfTimes90DaysLate": 96 if delinq_unknown else late90,
        "NumberRealEstateLoansOrLines": estate,
        "NumberOfTime60-89DaysPastDueNotWorse": 96 if delinq_unknown else late60,
        "NumberOfDependents": None if dependents_unknown else dependents,
    }
    st.session_state.applicant = values
    st.session_state.applicant_label = "Custom applicant"
    st.session_state.whatif_seed = "custom"

# --------------------------------------------------------------------------- #
# Result
# --------------------------------------------------------------------------- #
st.divider()
applicant = st.session_state.applicant
try:
    with st.spinner("Scoring applicant…"):
        result = u.score_applicant(applicant)
except (ValueError, KeyError) as exc:
    st.error(f"Could not score this applicant: {exc}")
    st.stop()

pd_value = result["PD"]
declined = result["decision"] == "decline"

left, right = st.columns([1, 1.2], gap="large")
with left:
    u.show_chart(u.pd_gauge(pd_value, THRESHOLD))
with right:
    st.markdown(
        f"<div style='margin:0.2rem 0 0.9rem 0;'>{u.decision_badge(result['decision'])}</div>",
        unsafe_allow_html=True,
    )
    margin = pd_value - THRESHOLD
    u.metric_row(
        [
            ("PD", u.pct(pd_value, 2), "Calibrated two-year serious-delinquency probability."),
            (
                "Distance to threshold",
                f"{margin:+.2%}",
                f"Positive means the score is above the {THRESHOLD:.4f} decline cutoff.",
            ),
        ]
    )
    expected_cost = u.COST_RATIO * pd_value if not declined else (1 - pd_value)
    st.metric(
        "Expected cost of this decision",
        f"{expected_cost:.2f} units",
        help=(
            "Approve: 5 × PD. Decline: 1 × (1 − PD), using the project's 5:1 "
            "cost assumption."
        ),
    )
    if declined:
        st.markdown("**Top adverse factors** (TreeSHAP, age excluded by policy):")
        if result["reasons"]:
            for rank, reason in enumerate(result["reasons"], start=1):
                st.markdown(f"{rank}. {reason}")
        else:
            st.info("No single factor increased risk materially; the decision follows the overall score.")
    else:
        st.success("Approved — no adverse-action reasons are required for this decision.")

    if result["flags"]:
        st.markdown("**Data-quality flags**")
        for flag in result["flags"]:
            st.warning(u.FLAG_TEXT.get(flag, flag.replace("_", " ").capitalize() + "."))
    else:
        st.caption("No data-quality flags on this applicant.")

# --------------------------------------------------------------------------- #
# Local SHAP waterfall
# --------------------------------------------------------------------------- #
st.markdown("#### SHAP waterfall for this applicant")
row = tuple(
    float(applicant[h]) if applicant[h] is not None else float("nan") for h in u.HEADERS
)
u.show_chart(u.shap_waterfall(row, THRESHOLD))
st.caption(
    "Grouped TreeSHAP contributions in log-odds from the champion booster. Red bars push "
    "the score towards default, green bars reduce it. The **age** contribution is folded "
    "into “Other factors” because age is never displayed as an explanation."
)

# --------------------------------------------------------------------------- #
# What-if analysis (live re-scoring)
# --------------------------------------------------------------------------- #
with st.expander("🔁 What-if analysis — move a field and re-score immediately", expanded=True):
    signature = f"{st.session_state.gen}_{st.session_state.get('whatif_seed', 'x')}"
    st.caption(
        "These sliders re-run the saved bundle on every change. They are illustrative: a "
        "changed field does not guarantee a different real-world outcome and is not an "
        "approval promise."
    )
    what_cols = st.columns(3)
    with what_cols[0]:
        wi_util = st.slider(
            "Revolving utilisation",
            0.0,
            1.5,
            float(applicant["RevolvingUtilizationOfUnsecuredLines"] or 0.0),
            0.01,
            key=f"wi_util_{signature}",
        )
        wi_late30 = st.slider(
            "30–59 day late payments",
            0,
            10,
            int(applicant["NumberOfTime30-59DaysPastDueNotWorse"] or 0),
            key=f"wi_late30_{signature}",
        )
    with what_cols[1]:
        wi_debt = st.slider(
            "Debt ratio",
            0.0,
            5.0,
            float(applicant["DebtRatio"] or 0.0),
            0.05,
            key=f"wi_debt_{signature}",
        )
        wi_late90 = st.slider(
            "90+ day late payments",
            0,
            10,
            int(applicant["NumberOfTimes90DaysLate"] or 0),
            key=f"wi_late90_{signature}",
        )
    with what_cols[2]:
        wi_income = st.slider(
            "Monthly income (0 = not reported)",
            0.0,
            30_000.0,
            float(applicant["MonthlyIncome"] or 0.0),
            100.0,
            key=f"wi_income_{signature}",
        )

    modified = dict(applicant)
    modified["RevolvingUtilizationOfUnsecuredLines"] = wi_util
    modified["NumberOfTime30-59DaysPastDueNotWorse"] = wi_late30
    modified["DebtRatio"] = wi_debt
    modified["NumberOfTimes90DaysLate"] = wi_late90
    modified["MonthlyIncome"] = None if wi_income <= 0 else wi_income

    try:
        alt = u.score_applicant(modified)
        delta_pp = (alt["PD"] - pd_value) * 100
        c1, c2, c3 = st.columns([1, 1, 1.4])
        c1.metric(
            "What-if PD",
            u.pct(alt["PD"], 2),
            delta=f"{delta_pp:+.2f} pp vs current",
            delta_color="inverse",
        )
        c2.metric("What-if decision", alt["decision"].upper())
        c3.markdown(
            f"<div style='margin-top:1.4rem'>{u.decision_badge(alt['decision'])}</div>",
            unsafe_allow_html=True,
        )
        if alt["flags"]:
            st.caption("Flags on the modified applicant: " + ", ".join(alt["flags"]))
    except (ValueError, KeyError) as exc:
        st.error(f"What-if scoring failed: {exc}")

st.caption(
    "Reason codes describe how the model reached its score relative to its baseline. "
    "They are not causes and do not promise approval if a field is changed."
)
