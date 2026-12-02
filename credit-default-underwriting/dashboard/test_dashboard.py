"""Automated dashboard tests (pytest).

Run from the project root::

    python -m pytest dashboard/test_dashboard.py -q

Covers: artifact integrity, the scoring pipeline, presets, boundary and invalid
inputs, batch validation (including malformed uploads), the re-priced cost curve,
chart builders and every page via Streamlit's AppTest harness.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

DASH = Path(__file__).resolve().parent
sys.path.insert(0, str(DASH))

import utils as u  # noqa: E402

PAGES = sorted((DASH / "pages").glob("*.py"))

JSON_ARTIFACTS = [
    "results.json",
    "metadata.json",
    "metrics.json",
    "eda.json",
    "pipeline_checks.json",
    "search.json",
    "lda_covariance.json",
]

TABLE_ARTIFACTS = [
    "test",
    "cv",
    "calibration",
    "cost_sweep",
    "validation_cost_curve",
    "gains",
    "segments",
    "psi",
    "vif",
    "correlation",
    "default_by_feature",
    "test_intervals",
    "learning_curves",
    "reason_examples",
    "regulatory",
    "locked_policies",
    "local_examples",
    "agreement",
    "split",
    "verification",
    "eda",
    "duplicate_check",
    "lda_normality",
]

FIGURES = [
    "shap_bar.png",
    "shap_beeswarm.png",
    "pdp_ice.png",
    "reliability.png",
    "threshold.png",
    "waterfall_approve.png",
    "waterfall_decline.png",
    "waterfall_thin_borderline.png",
    "learning_curves.png",
    "frontier.png",
]


# --------------------------------------------------------------------------- #
# Artifacts
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def bundle() -> dict:
    return u.model_bundle()


@pytest.mark.parametrize("name", JSON_ARTIFACTS)
def test_json_artifacts_readable(name: str) -> None:
    payload = u.load_json(name)
    assert isinstance(payload, (dict, list)) and len(payload) > 0


@pytest.mark.parametrize("name", TABLE_ARTIFACTS)
def test_tables_readable(name: str) -> None:
    table = u.load_table(name)
    assert not table.empty


@pytest.mark.parametrize("figure", FIGURES)
def test_figures_exist(figure: str) -> None:
    assert u.figure_path(figure).is_file()


def test_reports_render_without_relative_links() -> None:
    for name in ["MODEL_CARD.md", "REPORT.md", "VIVA_PREP.md"]:
        prepared = u.prepare_report(u.read_report(name))
        assert prepared.strip()
        assert not re.search(r"!\[[^\]]*\]\((?!data:|https?:)", prepared)
        assert not re.search(r"(?<!!)\[[^\]]+\]\((?!data:|https?:|#)", prepared)


def test_report_images_are_embedded() -> None:
    prepared = u.prepare_report(u.read_report("REPORT.md"))
    assert "data:image/png;base64," in prepared


def test_model_bundles(bundle: dict) -> None:
    assert {"calibrated", "base", "threshold"} <= set(bundle)
    assert 0 < float(bundle["threshold"]) < 1
    assert {"scorecard", "full", "lda"} <= set(u.linear_bundle())


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def test_good_preset_approves() -> None:
    result = u.score_applicant(u.PRESETS["Good applicant"])
    assert result["decision"] == "approve"
    assert result["PD"] < float(u.model_bundle()["threshold"])
    assert result["flags"] == []


def test_risky_preset_declines() -> None:
    result = u.score_applicant(u.PRESETS["Risky applicant"])
    assert result["decision"] == "decline"
    assert result["PD"] > 0.5
    assert 0 < len(result["reasons"]) <= 3
    assert all("age" not in reason.lower() for reason in result["reasons"])


def test_thin_file_flags_missing_income() -> None:
    result = u.score_applicant(u.PRESETS["Thin-file borderline"])
    assert "income_missing" in result["flags"]
    assert result["decision"] == "decline"


def test_placeholder_delinquency_flag() -> None:
    applicant = dict(u.PRESETS["Good applicant"])
    applicant["NumberOfTime30-59DaysPastDueNotWorse"] = 96
    result = u.score_applicant(applicant)
    assert "delinquency_placeholder_96_98_treated_as_unknown" in result["flags"]


def test_invalid_age_is_flagged_not_rejected() -> None:
    result = u.score_applicant({**u.PRESETS["Good applicant"], "age": 0})
    assert "invalid_age_treated_as_missing" in result["flags"]
    assert 0 <= result["PD"] <= 1


@pytest.mark.parametrize("field", u.HEADERS)
def test_negative_values_rejected(field: str) -> None:
    # Age 18 and the numeric fields allow 0; a negative value must be refused, not scored.
    with pytest.raises(ValueError):
        u.score_applicant({**u.PRESETS["Good applicant"], field: -1})


def test_infinite_value_rejected() -> None:
    with pytest.raises(ValueError):
        u.score_applicant(
            {**u.PRESETS["Good applicant"], "RevolvingUtilizationOfUnsecuredLines": np.inf}
        )


def test_probabilities_are_bounded() -> None:
    for preset in u.PRESETS.values():
        assert 0.0 <= u.score_applicant(dict(preset))["PD"] <= 1.0


def test_absent_income_scores_like_nan() -> None:
    base = {**u.PRESETS["Good applicant"], "MonthlyIncome": None}
    assert u.score_applicant(base)["PD"] == pytest.approx(
        u.score_applicant({**base, "MonthlyIncome": np.nan})["PD"]
    )


def test_large_utilisation_is_accepted() -> None:
    # Values above 1 occur in the data; the pipeline caps them instead of rejecting them.
    result = u.score_applicant(
        {**u.PRESETS["Good applicant"], "RevolvingUtilizationOfUnsecuredLines": 1e6}
    )
    assert 0 <= result["PD"] <= 1


# --------------------------------------------------------------------------- #
# Batch validation
# --------------------------------------------------------------------------- #
def test_template_validates_and_scores() -> None:
    template = u.sample_batch_template()
    numeric, errors = u.validate_frame(template)
    assert not errors and len(numeric) == 4
    scored = u.score_frame(numeric)
    assert list(scored.columns) == ["PD", "decision", "reasons", "data_flags"]
    assert scored["decision"].isin(["approve", "decline"]).all()


def test_template_has_expected_dtypes() -> None:
    template = u.sample_batch_template()
    # Guard against the pandas concat-dtype regression: numeric fields must stay numeric.
    for column in ["age", "DebtRatio", "NumberOfDependents"]:
        assert pd.api.types.is_numeric_dtype(template[column])


def test_extra_columns_allowed() -> None:
    template = u.sample_batch_template().assign(applicant_id=range(4))
    _, errors = u.validate_frame(template)
    assert not errors


@pytest.mark.parametrize("column", u.HEADERS)
def test_each_missing_column_is_reported(column: str) -> None:
    _, errors = u.validate_frame(u.sample_batch_template().drop(columns=[column]))
    assert errors and column in errors[0]


def test_negative_column_rejected() -> None:
    bad = u.sample_batch_template()
    bad.loc[0, "DebtRatio"] = -0.5
    _, errors = u.validate_frame(bad)
    assert any("Negative" in message for message in errors)


def test_non_numeric_column_rejected() -> None:
    bad = u.sample_batch_template()
    bad["MonthlyIncome"] = bad["MonthlyIncome"].astype(object)
    bad.loc[0, "MonthlyIncome"] = "not a number"
    _, errors = u.validate_frame(bad)
    assert any("Non-numeric" in message for message in errors)


def test_duplicate_columns_reported_not_crashing() -> None:
    duplicated = pd.concat(
        [u.sample_batch_template(), u.sample_batch_template()[["age"]]], axis=1
    )
    _, errors = u.validate_frame(duplicated)
    assert errors and "Duplicate" in errors[0]


def test_all_missing_row_is_allowed() -> None:
    frame = pd.concat(
        [u.sample_batch_template(), pd.DataFrame([{c: np.nan for c in u.HEADERS}])],
        ignore_index=True,
    )
    numeric, errors = u.validate_frame(frame)
    assert not errors and len(numeric) == 5


def test_column_whitespace_is_stripped() -> None:
    frame = u.sample_batch_template().rename(columns={"age": " age "})
    _, errors = u.validate_frame(frame)
    assert not errors


# --------------------------------------------------------------------------- #
# Cost curve and charts
# --------------------------------------------------------------------------- #
def test_repriced_curve_matches_saved_five_to_one(bundle: dict) -> None:
    curve = u.load_table("validation_cost_curve")
    repriced = u.cost_curve_at_ratio(curve, 5)
    index = (curve["threshold"] - float(bundle["threshold"])).abs().idxmin()
    assert repriced.loc[index] == pytest.approx(curve.loc[index, "cost"], abs=0.002)


def test_cost_curve_is_finite_across_ratios() -> None:
    curve = u.load_table("validation_cost_curve")
    for ratio in (2, 5, 10, 20):
        repriced = u.cost_curve_at_ratio(curve, ratio)
        assert np.isfinite(repriced).all() and (repriced >= 0).all()


def test_gauge_and_waterfall_build(bundle: dict) -> None:
    threshold = float(bundle["threshold"])
    u.pd_gauge(0.65, threshold)
    row = tuple(
        float(u.PRESETS["Risky applicant"][h]) for h in u.HEADERS
    )
    figure = u.shap_waterfall(row, threshold)
    assert len(figure.data[0].x) >= 3


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def test_ten_pages_exist() -> None:
    assert len(PAGES) == 10


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_page_runs(page: Path) -> None:
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(page), default_timeout=120).run()
    assert not app.exception, [str(e.value) for e in app.exception]
    assert app.markdown, f"{page.name} rendered no content"


def test_app_navigation_runs() -> None:
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(DASH / "app.py"), default_timeout=120).run()
    assert not app.exception, [str(e.value) for e in app.exception]


def test_data_page_survives_missing_raw(monkeypatch, tmp_path) -> None:
    """A fresh clone has no `data/raw` (git-ignored); the page must still render."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(u, "RAW_CSV", tmp_path / "absent.csv")
    u.load_raw.clear()
    app = AppTest.from_file(str(DASH / "pages" / "data_eda.py"), default_timeout=120).run()
    assert not app.exception, [str(e.value) for e in app.exception]
    assert any("not part of the repository" in info.value for info in app.info)
    assert any(metric.label == "Rows" and metric.value == "150,000" for metric in app.metric)


def test_scoring_presets_and_what_if() -> None:
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(DASH / "pages" / "scoring.py"), default_timeout=120).run()
    assert not app.exception

    app.button[1].click().run()  # Risky applicant preset
    metrics = {m.label: m.value for m in app.metric}
    assert "DECLINE" in metrics["What-if decision"]
    assert float(metrics["PD"].rstrip("%")) > 30

    before = metrics["What-if PD"]
    app.slider[2].set_value(0.0)  # debt ratio to zero
    app.run()
    assert {m.label: m.value for m in app.metric}["What-if PD"] != before
    assert not app.exception
