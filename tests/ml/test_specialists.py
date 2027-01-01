"""Offline path refinements do not depend on evaluation outcomes."""

import numpy as np
import pandas as pd
import pytest

from box_office.ml.specialists import proposals


def rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "path": ["direct", "linked", "general", "unknown_budget", "low_budget", "fallback"],
            "cost": [200e6, 50e6, 60e6, np.nan, 4e6, np.nan],
            "policy": 100e6,
            "benchmark": 90e6,
            "series_usd": 120e6,
            "channel_usd": 110e6,
            "growth": 0.0,
            "gap": 4,
            "observations": 1,
            "last_usd": 800e6,
            "proxy_cost": 80e6,
            "new_series_gross_top": 2.0,
            "new_series_gross_latest": 2.0,
            "new_director_gross_latest": 2.0,
            "new_actor_gross_typ": 1.0,
            "new_studio_gross_typ": 2.0,
            "adapt": 0,
            "logb": 1.0,
            "demand": np.nan,
            "en": np.nan,
            "reach": np.nan,
            "imputed_blend_usd": 80e6,
            "return_usd": 6e6,
            "bias_usd": 8e6,
        },
        index=[8, 13, 7, 2, 4, 0],
    )


def test_noncontiguous_routes_and_unobserved_signals() -> None:
    x = rows()
    result = proposals(x)
    assert result.index.equals(x.index)
    assert result.proposal[8] < 120e6
    assert result.proposal[13] == pytest.approx(100e6)
    assert result.proposal[7] > 110e6
    assert result.proposal[2] == pytest.approx(80e6)
    assert 6e6 < result.proposal[4] < 8e6
    assert np.all(result.loc[0].to_numpy() == 100e6)
    pd.testing.assert_frame_equal(proposals(x.assign(gross_usd=1, worldwide=1, year=1900)), result)


def test_taper_changes_only_graduated_output() -> None:
    general = rows().loc[[7]]
    lo = proposals(general)
    mid = proposals(general.assign(cost=90e6))
    hi = proposals(general.assign(cost=120e6))
    assert lo.graduated[7] == pytest.approx(90e6)
    assert lo.graduated[7] < mid.graduated[7] < hi.graduated[7]
    assert hi.graduated[7] == pytest.approx(hi.proposal[7])
    assert lo.proposal[7] == hi.proposal[7]
    assert proposals(general.assign(adapt=1)).graduated[7] > lo.graduated[7]


def test_decline_stops_at_old_reference_and_small_path_needs_two_signals() -> None:
    x = rows().loc[[8]].assign(observations=4, growth=-0.3, new_series_gross_top=2.4)
    assert proposals(x).proposal[8] < 120e6
    assert proposals(x.assign(gap=10)).proposal[8] == pytest.approx(120e6)
    y = rows().loc[[4]]
    assert proposals(y.assign(demand=95)).proposal[4] == proposals(y).proposal[4]
    assert proposals(y.assign(demand=95, reach=1.5)).proposal[4] > proposals(y).proposal[4]


@pytest.mark.parametrize(
    ("i", "column", "bad"),
    [
        (4, "cost", np.nan),
        (2, "cost", 1e6),
        (8, "gap", 1.3),
        (13, "en", 110),
        (7, "adapt", 2),
        (4, "reach", -1),
        (7, "channel_usd", 0),
    ],
)
def test_bad_inputs_refuse(i: int, column: str, bad: float) -> None:
    with pytest.raises(ValueError):
        proposals(rows().loc[[i]].assign(**{column: bad}))
