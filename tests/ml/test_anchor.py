"""Paired forecasts must preserve frozen inputs and keep the two horizons separate."""

import numpy as np
import pandas as pd
import pytest

from box_office.eval_windows import ConfirmationSetTouched
from box_office.ml.anchor import early_predictions, four_week_predictions, gap_shift
from box_office.ml.target import from_log_target, to_log_target
from scripts.anchor_forecast import evaluate, panel, scenarios


def inputs() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "qid": ["Film / central", "Film / low", "Film / high"],
            "previous": "prior",
            "basis": "series",
            "lineage_id": "run",
            "budget_usd": [100e6, 70e6, 135e6],
            "last_usd": 500e6,
            "specialist": [450e6, 400e6, 600e6],
            "hierarchy": [600e6, 550e6, 680e6],
            "gap": 4,
            "forecast_usd": 550e6,
        },
        index=[5, 9, 7],
    )


def test_age_effect_is_bounded_and_tapers() -> None:
    years = pd.Series([1, 4, 5, 6, 8, 9, 10, 11, 15, 23, 80])
    np.testing.assert_allclose(
        gap_shift(years), [0, 0, -0.15, -0.25, -0.25, -0.125, 0, 0.08, 0.4, 1, 1]
    )
    for invalid in [np.nan, np.inf, 0, -1, 1.5]:
        with pytest.raises(ValueError):
            gap_shift(pd.Series([invalid]))


def test_early_pool_keeps_order_and_cannot_use_current_outcomes() -> None:
    rows = inputs()
    original = rows.copy()
    result = early_predictions(rows)
    pd.testing.assert_frame_equal(rows, original)
    pd.testing.assert_frame_equal(
        result, early_predictions(rows.assign(gross_usd=1, forecast_usd=1))
    )
    pd.testing.assert_series_equal(result.age_only, rows.last_usd, check_names=False)
    expected = from_log_target(
        (
            2 * to_log_target(rows.last_usd)
            + to_log_target(rows.specialist)
            + to_log_target(rows.hierarchy)
        )
        / 4
    )
    np.testing.assert_allclose(result.anchored, expected)
    assert result.index.equals(rows.index)
    with pytest.raises(ValueError):
        early_predictions(rows.assign(specialist=np.nan))


def test_four_weeks_only_changes_the_anchor_share() -> None:
    rows = inputs().assign(gap=[4, 6, 16])
    result = four_week_predictions(rows)
    assert result.timed.loc[5] == result.older_only.loc[5] == rows.forecast_usd.loc[5]
    np.testing.assert_allclose(
        to_log_target(result.timed) - to_log_target(rows.forecast_usd), [0, -0.125, 0.24]
    )
    assert result.timed.equals(four_week_predictions(rows.assign(hierarchy=4e9)).timed)


def test_budget_grid_checks_identity_and_fixed_reference() -> None:
    rows = inputs()
    assert scenarios(rows).sort_values("budget_usd").anchored.is_monotonic_increasing
    with pytest.raises(ValueError):
        scenarios(rows.iloc[:-1])
    for key in ["gap", "previous", "last_usd", "budget_usd"]:
        bad = rows.copy()
        bad.loc[9, key] = "another" if key == "previous" else 10
        with pytest.raises(ValueError):
            scenarios(bad)


def test_rejects_later_outcomes_before_join_or_scoring() -> None:
    ref = inputs().assign(year=2024)
    with pytest.raises(ConfirmationSetTouched):
        panel(pd.DataFrame(), pd.DataFrame(), ref)
    with pytest.raises(ConfirmationSetTouched):
        evaluate(ref)
