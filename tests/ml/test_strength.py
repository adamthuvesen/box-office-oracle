"""Synthetic archives exercise issue dates, shared universes and leakage boundaries."""

import numpy as np
import pandas as pd
import pytest

from box_office.eval_windows import ConfirmationSetTouched
from box_office.ml.strength import WEIGHTS, Evidence, profiles, score, validate_paths
from scripts.strength_forecast import backtest


@pytest.fixture
def sample():
    ids = [f"q{i}" for i in range(10)]
    dates = pd.to_datetime(
        ["2011-02-01"] * 5 + ["2012-01-01", "2013-04-02", "2014-06-07", "2015-02-01", "2016-01-01"]
    )
    data = pd.DataFrame(
        {"qid": ids, "year": dates.year, "first_date": dates, "gross_usd": np.arange(1, 11) * 40e6}
    )
    paths = pd.DataFrame(
        {
            "qid": ids,
            "series": [
                "story",
                "story",
                "reboot",
                "team",
                None,
                None,
                None,
                "story",
                "story",
                "new",
            ],
            "brand": ["hero", "hero", "hero", "team", None, None, None, "hero", "hero", "hero"],
            "umbrella": ["world"] * 4 + [None] * 3 + ["world"] * 3,
        }
    )
    signals = pd.DataFrame(
        {"qid": ids, "us_tag": np.arange(1, 11) * 1e6, "traffic": np.arange(10, dtype=float)}
    )
    return data, paths, signals


def test_disjoint_scoring_and_origin(sample):
    data, paths, signals = sample
    x, ratings = profiles(data, paths, signals, data)
    example = x.set_index("qid").loc["q8"]
    assert [example.series_n, example.brand_n, example.umbrella_n] == [2, 1, 1]
    assert x.loc[x.qid.eq("q8"), "branch"].item() == 0
    assert x.loc[x.qid.eq("q9"), "branch"].item() == 1
    assert ratings.loc[ratings.name.eq("hero") & ratings.year.eq(2015), "n"].item() == 3
    assert x.loc[x.qid.eq("q4"), "series_score"].isna().all()
    # The boundary date is excluded, as are the current release and every future observation.
    data.loc[7:, "gross_usd"] *= 25
    signals.loc[7:, ["us_tag", "traffic"]] *= 3
    after, _ = profiles(data, paths.iloc[::-1], signals, data)
    pd.testing.assert_frame_equal(x.iloc[:9], after.iloc[:9])
    assert after.iloc[-1].brand_score != x.iloc[-1].brand_score


def test_missing_inputs_and_measured_progress():
    assert sum(WEIGHTS.values()) == pytest.approx(1)
    assert np.isnan(score([])["score"])
    first = Evidence(2000, 80, np.nan, np.nan)
    one = score([first])
    assert np.isnan(one["attention"]) and np.isnan(one["momentum"])
    assert 50 < one["score"] < 80
    high = score([first, Evidence(2010, 99, 90, 90)])
    low = score([first, Evidence(2010, 25, 10, 10)])
    assert 100 >= high["score"] > low["score"] >= 0
    assert high["momentum"] > 50 > low["momentum"]


def test_inconsistent_hierarchy_refused(sample):
    data, paths, signals = sample
    for col in ["brand", "umbrella"]:
        bad = paths.copy()
        bad.loc[0, col] = "wrong"
        with pytest.raises(ValueError, match="hierarchy"):
            validate_paths(bad, data.qid)
    with pytest.raises(ValueError, match="unique"):
        validate_paths(paths.iloc[1:], data.qid)
    with pytest.raises(ValueError, match="evidence"):
        profiles(data, paths, signals.iloc[1:], data)
    with pytest.raises(ValueError, match="reach"):
        profiles(data, paths, signals.assign(us_tag=1e12), data)
    with pytest.raises(ConfirmationSetTouched):
        profiles(data.assign(year=2024), paths, signals, data)
    with pytest.raises(ValueError, match="issue"):
        profiles(data, paths, signals, data.assign(year=2025))
    with pytest.raises(ConfirmationSetTouched):
        backtest(data, data.assign(year=2024))
    with pytest.raises(ValueError, match="Incomplete"):
        backtest(data, data.iloc[:1])


def test_scenario_clones_do_not_add_evidence(sample):
    data, paths, signals = sample
    future = pd.DataFrame({"qid": ["low", "central", "high"], "year": [2027] * 3})
    paths = pd.concat(
        [paths, future[["qid"]].assign(series="story", brand="hero", umbrella="world")]
    )
    x, ratings = profiles(data, paths, signals, future)
    assert len(x) == 3
    assert x.drop(columns="qid").nunique().max() == 1
    assert ratings.loc[ratings.name.eq("hero"), "n"].item() == 6
