"""Resampling must keep comparisons and all installments together."""

import pandas as pd
import pytest

from box_office.ml.research_metrics import franchise_metrics, paired


def panel() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "brand": ["a", "a", "b"],
            "gross_usd": [100.0, 100.0, 100.0],
            "base": [50.0, 100.0, 100.0],
            "trial": [100.0, 50.0, 100.0],
            "mode": "proxy",
            "year": 2018,
            "animated": False,
            "gap": 2,
            "last_usd": 100.0,
        }
    )


def test_offsetting_errors_stay_together_in_every_draw():
    rows = panel()
    result = paired(rows, "base", "trial")
    assert result["changed"] == 2 and result["wins"] == 1
    assert result["low"] == result["high"] == result["delta"] == 0
    report = franchise_metrics(rows, models=["base", "trial"], challenger="trial", cluster="brand")
    assert report.lineages.eq(2).all()
    assert report.delta_low.eq(0).all() and report.delta_high.eq(0).all()


def test_single_brand_and_same_column_comparisons():
    rows = panel().assign(brand="one", trial=100.0)
    effect = paired(rows, "base", "trial")
    assert effect["low"] == effect["delta"] == effect["high"] < 0
    assert paired(rows, "trial", "trial")["changed"] == 0


@pytest.mark.parametrize(
    ("column", "value"), [("brand", None), ("trial", float("inf")), ("gross_usd", 0)]
)
def test_bad_row_cannot_join_a_valid_group(column, value):
    rows = panel()
    rows.loc[0, column] = value
    with pytest.raises(ValueError):
        paired(rows, "base", "trial")
    with pytest.raises(ValueError):
        franchise_metrics(rows, models=["base", "trial"], challenger="trial", cluster="brand")
