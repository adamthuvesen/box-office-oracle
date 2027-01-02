"""Resampling must keep comparisons and all installments together."""

import pandas as pd
import pytest

from box_office.ml.research_metrics import franchise_metrics, paired, review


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


def test_review_requires_both_eras_and_retains_abstentions():
    rows = pd.DataFrame(
        {
            "qid": list("abcdefghij"),
            "brand": list("abcdefghij"),
            "lead": 2,
            "year": [2016] * 8 + [2023] * 2,
            "gross_usd": 100.0,
            "old": 150.0,
            "new": 100.0,
        }
    )
    ids = set(rows.qid)

    def trial(data):
        return review(data, "old", "new", expected=ids)

    assert trial(rows)["qualifies_for_trial"]
    assert not trial(rows.rename(columns={"new": "old", "old": "new"}))["qualifies_for_trial"]
    for bad in (
        rows.iloc[:-1],
        rows.assign(qid="a"),
        rows.assign(year=2018),
        rows.assign(year=2025),
        rows.assign(lead=3),
        rows.assign(lead=[2, 7] * 5),
    ):
        with pytest.raises(ValueError, match="panel"):
            trial(bad)

    rows.loc[rows.year.eq(2023), "new"] = 170.0
    result = trial(rows)
    assert result["change_pct"] < -3 and result["late_pct"] > 5
    assert not result["qualifies_for_trial"]
    rows["new"] = rows.old
    rows.loc[:2, "new"] = 100.0
    only_three = trial(rows)
    assert only_three["n"] == 10 and only_three["changed"] == 3
    assert only_three["without_best_three_pct"] == 0 and not only_three["qualifies_for_trial"]
