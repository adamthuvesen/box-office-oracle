"""Offline tail adjustments keep the original snapshot and the evaluation boundary."""

import numpy as np
import pytest

from box_office.eval_windows import ConfirmationSetTouched
from box_office.ml.demand_risk import Risk, assess, events
from box_office.ml.target import to_log_target


def model(year: int = 2018, *, sparse: bool = False) -> Risk:
    feature = np.tile([-1.0, 0.0, 1.0], 20)
    if sparse:
        feature[9:] = np.nan
    return assess(
        issue_year=2024,
        years=np.full(60, float(year)),
        features=feature[:, None],
        base=np.full(60, 100.0),
        actual=np.tile([50.0, 100.0, 200.0], 20),
        query=np.array([[-50.0], [np.nan], [50.0]]),
        forecasts=np.full(3, 100.0),
    )


def test_boundaries_are_inclusive() -> None:
    np.testing.assert_array_equal(
        events(np.full(4, 300.0), np.array([200.0, 201.0, 449.0, 450.0])), [-1, 0, 0, 1]
    )


@pytest.mark.parametrize(
    "bad", [np.array([0.0]), np.array([np.nan]), np.array([np.inf]), np.ones(2)]
)
def test_bad_gross(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        events(np.ones(1), bad)


def test_late_years_are_never_training_data() -> None:
    with pytest.raises(ConfirmationSetTouched):
        model(2024)
    for year in (2023, 2020, 2021):
        with pytest.raises(ValueError, match="outside"):
            model(year)


def test_sparse_evidence_preserves_the_base() -> None:
    r = model(sparse=True)
    for p in (r.collapse, r.breakout):
        np.testing.assert_allclose(p, 1 / 3)
    for v in (r.adjusted, r.linear):
        np.testing.assert_array_equal(v, np.full(3, 100.0))


def test_tails_move_in_opposite_directions_and_shifts_are_bounded() -> None:
    r = model()
    assert r.collapse[0] > r.collapse[1] > r.collapse[2]
    assert r.breakout[0] < r.breakout[1] < r.breakout[2]
    for v in (r.adjusted, r.linear):
        assert v[0] < 100 < v[2]
        assert v[1] == pytest.approx(100.0)
        assert np.max(np.abs(to_log_target(v) - to_log_target(np.full(3, 100.0)))) <= 0.2000001
