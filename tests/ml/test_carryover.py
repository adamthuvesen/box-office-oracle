"""Synthetic regressions for offline reference, attendance proxy and error controls."""

import numpy as np
import pandas as pd
import pytest

from box_office.eval_windows import ConfirmationSetTouched
from box_office.ml.anchor import early_predictions
from box_office.ml.carryover import (
    early_variant,
    era_comparison,
    error_bands,
    readership_variants,
    reference_shifts,
)
from box_office.ml.franchise import cutoff


def releases() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "last_usd": 1.2e9,
            "observations": [1, 1, 2, 1],
            "specialist": 1e9,
            "hierarchy": 1e9,
            "gap": [3, 6, 8, 17],
            "anchored": 950e6,
            "timed": 900e6,
            "baseline": [np.nan, 6.0, 6.0, 10.0],
            "promo": 550e6,
            "demand": np.nan,
        },
        index=[8, 9, 3, 2],
    )


def test_reference_shifts_are_early_only() -> None:
    x = releases()
    shifts = reference_shifts(x)
    assert shifts.timing.iloc[0] == 0
    assert shifts.timing.iloc[3] < shifts.original.iloc[3]
    assert shifts.cautious.iloc[2] == shifts.timing.iloc[2]
    assert shifts.cautious.iloc[1] < shifts.timing.iloc[1]
    result = early_variant(x)
    assert result.iloc[0] < early_predictions(x).anchored.iloc[0]
    pd.testing.assert_series_equal(
        result, early_variant(x.assign(gross_usd=1, baseline=99, promo=1, demand=100, timed=1))
    )


def test_missing_audience_abstains_and_discount_needs_agreement() -> None:
    x = releases()
    r = readership_variants(x)
    assert r.index.equals(x.index)
    assert r.agreement.loc[8] == x.timed.loc[8]
    assert r.agreement.loc[9] == r.campaign.loc[9] < r.campaign_interest.loc[9]
    assert r.agreement.loc[3] == r.campaign_interest.loc[3]
    assert r.agreement.loc[2] == r.campaign_interest.loc[2] > x.timed.loc[2]
    high = readership_variants(x.assign(promo=1.3e9))
    assert high.agreement.loc[9] == r.campaign_interest.loc[9]
    weak = readership_variants(x.assign(demand=0))
    assert weak.agreement.loc[8] < r.agreement.loc[8]


@pytest.mark.parametrize(
    ("key", "value"),
    [("observations", 1.5), ("demand", 101), ("promo", 0), ("baseline", -1), ("timed", np.inf)],
)
def test_invalid_signals_raise(key: str, value: float) -> None:
    with pytest.raises(ValueError):
        readership_variants(releases().assign(**{key: value}))


@pytest.mark.parametrize("adaptive", [False, True])
def test_error_bands_use_only_earlier_mature_errors(adaptive: bool) -> None:
    target = releases().assign(estimate=100e6, year=2019)
    history = pd.DataFrame(
        {
            "first_date": [cutoff(2019) - pd.Timedelta(days=1)] * 20 + [cutoff(2019)] * 10,
            "year": 2018,
            "estimate": 100e6,
            "gross_usd": [120e6] * 16 + [160e6] * 4 + [500e6] * 10,
            "observations": 2,
            "last_usd": 100e6,
            "gap": 3,
        }
    )
    result = error_bands(history, target, adaptive=adaptive)
    assert result.past_count.eq(20).all()
    assert result.upper.loc[3] == pytest.approx(160e6)
    assert bool(result.upper.loc[2] > result.upper.loc[3]) == adaptive
    with pytest.raises(ValueError, match="Too few"):
        error_bands(history.iloc[1:], target, adaptive=adaptive)
    with pytest.raises(ConfirmationSetTouched):
        error_bands(history.assign(first_date="2024-01-01", year=2024), target, adaptive=adaptive)


def test_era_comparison_requires_two_mature_cohorts_and_long_gap() -> None:
    targets = releases().assign(year=2019)
    peers = pd.DataFrame(
        {
            "qid": range(60),
            "first_date": ["1999-01-01"] * 30 + ["2016-01-01"] * 30,
            "gross_usd": 600e6,
        }
    )
    base = readership_variants(targets).agreement
    shifted = era_comparison(peers, targets)
    assert shifted.loc[2] > base.loc[2]
    pd.testing.assert_series_equal(shifted.iloc[:3], base.iloc[:3])
    for missing in [0, 59]:
        pd.testing.assert_series_equal(era_comparison(peers.drop(missing), targets), base)
    extra = peers.assign(qid=peers.qid + 60, first_date=cutoff(2019), gross_usd=1e10)
    pd.testing.assert_series_equal(era_comparison(pd.concat([peers, extra]), targets), shifted)
    with pytest.raises(ConfirmationSetTouched):
        era_comparison(peers.assign(first_date="2025-01-01"), targets)
