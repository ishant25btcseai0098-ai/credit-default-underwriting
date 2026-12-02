"""Smoke test for the dashboard.

Run from the project root::

    python dashboard/smoke_test.py

It verifies, without a browser, that:
  1. the saved model bundles load and score a sample applicant,
  2. every JSON/CSV artifact the pages read is readable and non-empty,
  3. batch validation accepts the template and rejects bad input,
  4. the SHAP waterfall and gauge builders work,
  5. every Streamlit page executes without an exception (streamlit.testing).
"""

from __future__ import annotations

import sys
from pathlib import Path

DASH = Path(__file__).resolve().parent
sys.path.insert(0, str(DASH))

import pandas as pd  # noqa: E402

import utils as u  # noqa: E402


def check(label: str, condition: bool) -> None:
    print(("PASS  " if condition else "FAIL  ") + label)
    if not condition:
        raise SystemExit(1)


def main() -> None:
    # 1. Model + single applicant --------------------------------------------
    bundle = u.model_bundle()
    check("model bundle has calibrated/base/threshold", {"calibrated", "base", "threshold"} <= set(bundle))
    check("threshold is a probability", 0 < float(bundle["threshold"]) < 1)
    linear = u.linear_bundle()
    check("linear bundle has scorecard/full/lda", {"scorecard", "full", "lda"} <= set(linear))

    good = u.score_applicant(u.PRESETS["Good applicant"])
    risky = u.score_applicant(u.PRESETS["Risky applicant"])
    thin = u.score_applicant(u.PRESETS["Thin-file borderline"])
    check("good applicant approves", good["decision"] == "approve")
    check("risky applicant declines", risky["decision"] == "decline")
    check("risky applicant has <= 3 reasons", len(risky["reasons"]) <= 3)
    check("risky reasons never mention age", all("age" not in r.lower() for r in risky["reasons"]))
    check("thin-file applicant flags missing income", "income_missing" in thin["flags"])
    check("PD values are probabilities", all(0 <= r["PD"] <= 1 for r in (good, risky, thin)))

    # Data-quality flags for placeholder codes
    unknown = dict(u.PRESETS["Good applicant"])
    unknown["NumberOfTimes90DaysLate"] = 96
    unknown["MonthlyIncome"] = None
    flagged = u.score_applicant(unknown)
    check(
        "96 code raises the placeholder flag",
        "delinquency_placeholder_96_98_treated_as_unknown" in flagged["flags"],
    )

    # 2. Artifacts ------------------------------------------------------------
    for name in [
        "results.json",
        "metadata.json",
        "metrics.json",
        "eda.json",
        "search.json",
        "pipeline_checks.json",
        "lda_covariance.json",
    ]:
        payload = u.load_json(name)
        check(f"json {name}", isinstance(payload, (dict, list)) and len(payload) > 0)

    table_names = [
        "test", "cv", "calibration", "cost_sweep", "validation_cost_curve", "gains",
        "segments", "psi", "vif", "correlation", "default_by_feature", "test_intervals",
        "learning_curves", "reason_examples", "regulatory", "search", "locked_policies",
        "local_examples", "agreement", "split", "verification", "eda",
        "lda_normality", "duplicate_check",
    ]
    for name in table_names:
        table = u.load_table(name)
        check(f"table {name}.csv", not table.empty)

    for figure in [
        "shap_bar.png", "shap_beeswarm.png", "pdp_ice.png", "reliability.png",
        "threshold.png", "waterfall_approve.png", "waterfall_decline.png",
        "waterfall_thin_borderline.png", "learning_curves.png", "frontier.png",
    ]:
        check(f"figure {figure}", u.figure_path(figure).is_file())

    for report in ["MODEL_CARD.md", "REPORT.md", "VIVA_PREP.md"]:
        text = u.read_report(report)
        check(f"report {report}", len(text) > 200)

    # 3. Batch validation ----------------------------------------------------
    template = u.sample_batch_template()
    numeric, errors = u.validate_frame(template)
    check("template validates", not errors and len(numeric) == 4)
    batch = u.score_frame(numeric)
    check("template scores", set(batch.columns) == {"PD", "decision", "reasons", "data_flags"})

    _, missing_errors = u.validate_frame(template.drop(columns=["age"]))
    check("missing column is rejected", bool(missing_errors))
    bad = template.copy()
    bad.loc[0, "RevolvingUtilizationOfUnsecuredLines"] = -1
    _, negative_errors = u.validate_frame(bad)
    check("negative field is rejected", bool(negative_errors))
    text = template.copy()
    text["MonthlyIncome"] = text["MonthlyIncome"].astype(object)
    text.loc[0, "MonthlyIncome"] = "not a number"
    _, text_errors = u.validate_frame(text)
    check("non-numeric field is rejected", bool(text_errors))

    # 4. Re-priced cost curve -------------------------------------------------
    curve = u.load_table("validation_cost_curve")
    repriced = u.cost_curve_at_ratio(curve, 5)
    near = curve.iloc[(curve["threshold"] - float(bundle["threshold"])).abs().argmin()]
    expected = float(near["cost"])
    actual = float(repriced.iloc[(curve["threshold"] - float(bundle["threshold"])).abs().argmin()])
    check("re-priced 5:1 cost matches the saved curve", abs(expected - actual) < 0.002)

    # 5. Chart builders ------------------------------------------------------
    u.pd_gauge(risky["PD"], float(bundle["threshold"]))
    row = tuple(
        float(u.PRESETS["Risky applicant"][h])
        if u.PRESETS["Risky applicant"][h] is not None
        else float("nan")
        for h in u.HEADERS
    )
    figure = u.shap_waterfall(row, float(bundle["threshold"]))
    check("waterfall figure has bars", len(figure.data) == 1 and len(figure.data[0].x) >= 3)

    # 6. Pages run -----------------------------------------------------------
    from streamlit.testing.v1 import AppTest

    pages = sorted((DASH / "pages").glob("*.py"))
    check("ten pages present", len(pages) == 10)
    for page in pages:
        app = AppTest.from_file(str(page), default_timeout=120)
        app.run()
        if app.exception:
            print(f"      {page.name}: {[str(e.value) for e in app.exception]}")
        check(f"page {page.name} runs", not app.exception)

    app = AppTest.from_file(str(DASH / "app.py"), default_timeout=120)
    app.run()
    check("app.py navigation runs", not app.exception)

    # 7. Interactive scoring flow (preset -> form submit -> what-if) ---------
    app = AppTest.from_file(str(DASH / "pages" / "scoring.py"), default_timeout=120).run()
    check("scoring page starts with a decision", any(m.label == "PD" for m in app.metric))
    app.button[1].click().run()  # risky preset
    pd_values = {m.label: m.value for m in app.metric}
    check("risky preset declines", "DECLINE" in pd_values.get("What-if decision", ""))
    check("risky preset PD is elevated", float(pd_values["PD"].rstrip("%")) > 30)

    # Forms only submit in the same run as the button click.
    app.slider[0].set_value(1.4)
    app.button[3].click()
    app.run()
    check("form submission rescored the applicant", app.session_state["applicant"]["RevolvingUtilizationOfUnsecuredLines"] == 1.4)
    check("custom applicant label applied", app.session_state["applicant_label"] == "Custom applicant")
    check("form submission has no exception", not app.exception)

    before = {m.label: m.value for m in app.metric}["What-if PD"]
    app.slider[2].set_value(0.0)
    app.run()
    after = {m.label: m.value for m in app.metric}["What-if PD"]
    check("what-if slider re-scores live", before != after)

    print("\nAll smoke checks passed.")


if __name__ == "__main__":
    main()
