"""Path selection must never use actual outcomes or later franchise identities."""

import numpy as np
import pandas as pd
import pytest

from box_office.eval_windows import ConfirmationSetTouched
from box_office.ml import early
from box_office.ml.forecast_paths import route, unknown_budget_expert


def inputs() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cost": [np.nan, 2e6, 60e6, 5e6, np.nan, np.nan],
            "follow": [1, 0, 0, 0, 0, 0],
            "related": [0, 1, 0, 0, 0, 0],
            "observations": 1,
            "gap": 5,
            "series_score": 65,
            "brand_score": 80,
            "umbrella_score": 90,
            "benchmark": 40e6,
            "demand_usd": 45e6,
            "series_usd": [90e6] + [np.nan] * 5,
            "budget_tree": [20e6] * 5 + [np.nan],
        },
        index=[8, 2, 7, 5, 4, 0],
    )


def test_expert_precedence_and_backoff() -> None:
    x = inputs()
    f = route(x)
    assert f.path.tolist() == [
        "direct",
        "linked",
        "general",
        "low_budget",
        "unknown_budget",
        "fallback",
    ]
    assert 40e6 < f.forecast_usd[8] < 90e6
    assert f.forecast_usd[2] == f.forecast_usd[7] == 45e6
    assert 0 < f.forecast_usd[5] < 45e6
    assert 20e6 < f.forecast_usd[4] < 40e6
    assert f.forecast_usd[0] == 40e6
    pd.testing.assert_frame_equal(f, route(x.assign(gross_usd=1, brand="future")))
    assert route(x.assign(series_usd=np.nan)).path[8] == "linked"
    assert route(x.assign(demand_usd=np.nan)).forecast_usd[5] == 40e6


def test_strength_uses_direct_evidence_before_parent() -> None:
    x = inputs()
    f = route(x)
    assert f.series_weight[8] < route(x.assign(series_score=np.nan)).series_weight[8]
    assert f.series_weight[8] > route(x.assign(series_score=40)).series_weight[8]
    pd.testing.assert_frame_equal(f, route(x.assign(brand_score=0, umbrella_score=5)))
    with pytest.raises(ValueError):
        route(x.assign(follow=0))


def test_taper_is_continuous_and_missing_is_not_zero() -> None:
    x = inputs().loc[[7]]
    assert route(x.assign(cost=1e7 - 1)).forecast_usd[7] == pytest.approx(45e6)
    with pytest.raises(ValueError):
        route(x.assign(cost=0))


def test_missing_cost_expert_has_no_access_to_later_outcomes() -> None:
    x = pd.DataFrame(0.0, index=range(42), columns=early.HISTORY).assign(
        qid=[str(i) for i in range(42)],
        missing=1,
        year=2013,
        first_date="2013-01-01",
        series_score=np.nan,
        brand_score=np.nan,
        umbrella_score=np.nan,
        observations=0,
        trend=50,
        gap=0,
        related=0,
        gross_usd=1e7,
        benchmark=1e7,
        anchor=16.0,
    )
    h = x.iloc[:40].copy()
    t = x.iloc[40:].assign(year=2015)
    y = unknown_budget_expert(h, t)
    h.loc[39, ["first_date", "year", "gross_usd"]] = ["2014-12-01", 2014, 5e8]
    np.testing.assert_allclose(unknown_budget_expert(h, t.drop(columns="gross_usd")), y)
    with pytest.raises(ConfirmationSetTouched):
        unknown_budget_expert(h.assign(year=2024, first_date="2024-01-01"), t)
    with pytest.raises(ValueError):
        unknown_budget_expert(h, t.assign(missing=0))
