from datetime import date

import pandas as pd
import pytest

from box_office.eval_windows import ConfirmationSetTouched
from box_office.ml.origins import LEADS, issue_date, mature_on
from box_office.ml.rolling import MODELS, archive, evaluate, market
from scripts.rolling_forecast import score
from tests.rolling_fixture import fixture


def test_cutoff_delays_both_prior_and_fit_until_after_verification() -> None:
    h, d, b = fixture()
    late = evaluate(archive(h, d, b), 2).iloc[1]
    assert late.previous == "spring" and late.expanding_n == 23 and late.ten_year_n == 1
    assert late.ten_year == pytest.approx(late.last_usd)
    h.loc[h.qid.eq("spring"), "known_on"] = "2015-10-31"
    blocked = evaluate(archive(h, d, b), 2).iloc[1]
    assert blocked.previous == "b0" and blocked.expanding_n == 22
    assert blocked.last_maturity < blocked.issue
    assert mature_on(date(2015, 3, 1), date(2015, 4, 1)) == date(2015, 8, 28)
    with pytest.raises(ValueError, match="Unsupported"):
        issue_date(date(2027, 1, 1), 0)


def test_target_finances_and_future_movies_cannot_influence_issue() -> None:
    h, d, b = fixture()
    past = archive(h, d, b)
    original = evaluate(past, 182)
    h.loc[h.year.eq(2015), ["gross_usd", "logb"]] = [5.0, 4.0]
    h["growth"] = 999.0
    altered = archive(h, d, b)
    new = evaluate(altered, 182)
    pd.testing.assert_frame_equal(original[list(MODELS)], new[list(MODELS)])
    pd.testing.assert_series_equal(
        market(past, original).matched_usd, market(altered, new).matched_usd
    )
    assert new.status.tolist() == ["eligible", "eligible", "unassigned"]
    assert new.previous.tolist()[:2] == ["b0", "b0"]


def test_archive_refuses_future_or_immature_training() -> None:
    h, d, b = fixture()
    rows = archive(h, d, b)
    with pytest.raises(ConfirmationSetTouched):
        evaluate(rows.assign(year=2024), 2)
    with pytest.raises(ValueError, match="calendar"):
        evaluate(rows.assign(maturity=rows.first_date), 2)
    with pytest.raises(ValueError, match="mapping"):
        archive(h, d, b.iloc[1:])


def test_recent_observations_cannot_train_later_forecasts() -> None:
    rows = archive(*fixture())
    external = pd.DataFrame(
        [
            {
                "qid": str(year),
                "opening": f"{year}-10-14",
                "brand": "X",
                "cohort": "core",
                "prior_date": "2022-10-14",
                "cost": 20e6,
                "previous_cost": 20e6,
                "observations": 1,
                "gap": year - 2022,
                "animation": 0,
                "last_usd": 100e6,
                "gross_usd": 90e6,
                "typical": 0.0,
                "growth": 0.0,
            }
            for year in (2024, 2025)
        ]
    )
    original = evaluate(rows, 2, external)
    assert original.iloc[-1].expanding_n == 24
    other = evaluate(rows, 2, external.assign(gross_usd=1000.0))
    pd.testing.assert_frame_equal(original[list(MODELS)], other[list(MODELS)])
    with pytest.raises(ValueError, match="recent panel"):
        evaluate(rows, 2, external.assign(qid="duplicate"))


def test_common_films_require_a_forecast_at_every_lead() -> None:
    rows = archive(*fixture())
    panel = pd.concat([evaluate(rows, lead) for lead in LEADS], ignore_index=True)
    panel.loc[panel.qid.eq("spring") & panel.lead.eq(365), "status"] = "immature"
    report = score(panel)
    late = report.loc[report.lead.eq(2) & report.model.eq("expanding")].set_index("slice")
    assert late.at["matched", "n"] == 1
    assert late.at["development", "n"] == 2


def test_pre_evaluation_history_is_out_of_time_and_separate():
    rows = archive(*fixture())
    original = evaluate(rows, 2)
    extended = evaluate(rows, 2, history_from=2000)
    prior = extended.loc[extended.cohort.eq("history")]
    assert len(prior) == 22 and prior.year.eq(2003).all()
    assert prior.expanding_n.eq(0).all()
    assert prior["expanding"].to_numpy() == pytest.approx(prior.last_usd.to_numpy())
    pd.testing.assert_frame_equal(
        extended.loc[extended.year.ge(2015)].reset_index(drop=True), original
    )
    with pytest.raises(ValueError, match="evaluation population"):
        evaluate(rows, 2, history_from=2022)
