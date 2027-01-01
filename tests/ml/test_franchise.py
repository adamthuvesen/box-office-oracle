"""Contract and chronology tests for reviewed lineages. All amounts are synthetic."""

import numpy as np
import pandas as pd
import pytest

from box_office.eval_windows import ConfirmationSetTouched
from box_office.ml import early
from box_office.ml.franchise import EMPTY, SERIES, cutoff, forecast, rebuild, retention
from box_office.ml.research_metrics import franchise_metrics
from box_office.ml.target import to_log_target
from scripts.franchise_forecast import proxy_inputs, replay


@pytest.fixture
def archive():
    # A and B alternate in one studio. C has no reviewed predecessor.
    ids = ["A1", "B1", "A2", "B2", "C", "A3", "B3"]
    dates = [
        "2001-01-01",
        "2003-01-01",
        "2010-03-04",
        "2014-06-07",
        "2014-12-01",
        "2015-05-04",
        "2015-09-10",
    ]
    lineage = pd.DataFrame(
        {"qid": ids, "first_date": dates, "lineage_id": ["A", "B", "A", "B", None, "A", "B"]}
    )
    history = pd.DataFrame(0.0, index=range(len(ids)), columns=early.HISTORY)
    history[SERIES] = 9.0
    history["qid"] = ids
    history["year"] = pd.to_datetime(dates).year
    history["gross_usd"] = np.array([120, 310, 175, 250, 890, 110, 440]) * 1e6
    history["anchor"] = to_log_target(history.gross_usd) - 0.02
    history["logb"] = np.log(np.array([1.0, 2.0, 3.0, 1.0, 1.0, 5.0, 4.0]))
    history["P161"] = np.arange(len(history))
    return history, lineage


def test_rebuild_erases_every_studio_feature_and_observes_embargo(archive):
    history, lineage = archive
    rows = rebuild(history, lineage.iloc[::-1]).set_index("qid")
    for first in ["A1", "B1", "C"]:
        assert rows[SERIES].loc[first].to_dict() == EMPTY
    assert rows.loc["A3", "previous"] == "A2"
    assert rows.loc["A3", "proxy_cost"] == pytest.approx(80e6)
    assert rows.loc["A3", "observations"] == 2
    assert rows.loc["B3", "previous"] == "B1"
    assert rows.loc["B3", "last_usd"] == 310e6
    assert rows.loc["B2", "first_date"] == cutoff(2015)
    assert rows.loc["B3", "gap"] == 12
    assert history.follow.eq(9).all()


def test_no_outcome_cost_or_credit_leakage(archive):
    def predict(history, lineage):
        rows = rebuild(history, lineage)
        train = rows.loc[rows.first_date.lt(cutoff(2015))]
        test = proxy_inputs(train, rows.loc[rows.year.eq(2015)])
        assert test.P161.tolist() == [2, 1]
        assert test.cost.to_list() == pytest.approx([80e6, 80e6])
        with pytest.raises(ValueError, match="Immature"):
            retention(rows, test)
        scores = retention(train, test)
        assert scores[0] == pytest.approx(retention(train, test.iloc[:1])[0])
        return scores

    history, lineage = archive
    before = predict(history, lineage)
    history.loc[3:, ["P161", "gross_usd", "logb", "anchor"]] = [333, 9e9, 4, 0]
    np.testing.assert_array_equal(before, predict(history, lineage))


def test_guard_review_and_years(archive):
    history, lineage = archive
    for invalid in [lineage.iloc[1:], pd.concat([lineage, lineage.iloc[:1]])]:
        with pytest.raises(ValueError, match="identities"):
            rebuild(history, invalid)
    with pytest.raises(ConfirmationSetTouched):
        rebuild(history.assign(year=2024), lineage.assign(first_date="2024-01-01"))
    with pytest.raises(ConfirmationSetTouched):
        replay(history, lineage, pd.DataFrame({"year": [2025]}))


def test_approved_forward_scenarios_share_history_only(archive):
    history, lineage = archive
    films = pd.DataFrame(0.0, index=range(2), columns=early.SCENARIOS).assign(
        qid=["low", "base"],
        release="2027-10-10",
        as_of="2026-10-01",
        budget_usd=[50e6, 100e6],
        proxy_qid="A3",
    )
    routing = films[["qid"]].assign(lineage_id="A", basis="series")
    records = [
        ["A1", "2001-01-01", 40e6, 120e6],
        ["A2", "2010-03-04", 120e6, 175e6],
        ["A3", "2015-05-04", 200e6, 110e6],
        ["date", "2026-01-01", np.nan, np.nan],
    ]
    prior = pd.DataFrame([[q, *row] for q in films.qid for row in records], columns=early.PREVIOUS)
    extra = prior.iloc[[3]].drop(columns="qid").assign(lineage_id="A")
    scores = forecast(history, lineage, films, routing, prior, extra)
    assert scores.previous.eq("A3").all()
    assert scores.gap.eq(12).all()
    assert scores.observations.eq(3).all()
    alone = forecast(history, lineage, films.iloc[1:], routing.iloc[1:], prior.iloc[4:], extra)
    assert scores.specialist.iloc[1] == pytest.approx(alone.specialist.iloc[0])
    wrong = prior.copy()
    wrong.loc[0, "prior_id"] = "B1"
    with pytest.raises(ValueError, match="predecessor"):
        forecast(history, lineage, films, routing, wrong, extra)
    with pytest.raises(ValueError, match="predecessor"):
        forecast(history, lineage, films, routing, prior.iloc[1:], extra)
    prior.loc[3, "budget_usd"] = 20e6
    with pytest.raises(ValueError, match="dates only"):
        forecast(history, lineage, films, routing, prior, extra)


def test_paired_rolling_comparison(archive):
    history, lineage = archive
    # Move B2 just inside the embargo so either series can train without the other.
    years = list(range(2015, 2024))
    lineage.loc[3, "first_date"] = "2014-06-06"
    folds = pd.DataFrame(
        {
            "year": years,
            "before": [str(cutoff(y).date()) for y in years],
            "train": [4, 6] + [7] * 7,
            "trees": 3,
            "kernel": 1.0,
        }
    )
    result = replay(history, lineage, folds)
    assert len(result) == 4
    assert result.groupby("qid")["mode"].nunique().eq(2).all()
    assert result.unseen.gt(0).all()
    report = franchise_metrics(result)
    assert report.films.eq(2).all()
    assert report.loc[report.model.eq("specialist"), "delta_low"].eq(0).all()
