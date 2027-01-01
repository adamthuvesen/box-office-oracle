from dataclasses import replace
from math import exp

import pytest

from box_office.eval_windows import ConfirmationSetTouched
from box_office.ml.transfer import KINDS, Release, Result, Transfer

MOVIE = Release("next", "series", 2023, "direct", 100e6, comparisons=(80e6,), gap=3)


def history(kind="legacy", n=8):
    return [Result(Release(str(i), str(i), 2016, kind, 100e6), 140e6) for i in range(n)]


@pytest.mark.parametrize("kind", KINDS)
def test_all_relationships_have_separate_evidence(kind):
    model = Transfer(2023, history(kind))
    assert model.support(kind) == 8
    for other in KINDS:
        row = replace(MOVIE, kind=other)
        value = model.estimate(row)["pooled"]
        if other == kind:
            assert row.base < value < 140e6
        else:
            assert value == row.base


def test_origins_ambiguity_and_missing_comparisons():
    model = Transfer(2023, history())
    for item in (
        replace(MOVIE, reviewed=False),
        replace(MOVIE, kind="unknown"),
        replace(MOVIE, kind="origin"),
        replace(MOVIE, proxy=True, secondary=("live",)),
    ):
        assert set(model.estimate(item).values()) == {MOVIE.base}
        assert model.smooth(item) == MOVIE.base
    assert model.smooth(replace(MOVIE, comparisons=())) == MOVIE.base
    assert model.smooth(replace(MOVIE, gap=None)) == MOVIE.base


def test_no_pooling_by_sheer_sequel_volume():
    rows = history(n=4)
    copies = [Result(replace(rows[0].release, key=f"new{i}"), 500e6) for i in range(12)]
    model = Transfer(2023, rows + copies)
    assert model.support("legacy") == 4
    assert model.estimate(replace(MOVIE, kind="legacy"))["pooled"] == MOVIE.base


def test_crossover_uses_two_distinct_inputs_without_adding_grosses():
    model = Transfer(2023, [])
    assert model.estimate(replace(MOVIE, kind="crossover"))["link"] == MOVIE.base
    first = replace(MOVIE, kind="crossover", comparisons=(50e6, 200e6))
    assert model.estimate(first)["link"] == pytest.approx(MOVIE.base)
    assert model.estimate(replace(first, comparisons=first.comparisons[::-1])) == model.estimate(
        first
    )
    with pytest.raises(ValueError):
        replace(MOVIE, comparisons=first.comparisons)
    with pytest.raises(ValueError):
        replace(MOVIE, secondary=("direct",))


def test_no_peeking():
    with pytest.raises(ConfirmationSetTouched):
        Result(replace(MOVIE, year=2024), 1e6)
    with pytest.raises(ValueError):
        Transfer(2017, history())
    with pytest.raises(ValueError):
        Transfer(2023, history() + history())
    model = Transfer(2023, history())
    for f in (replace(MOVIE, key="0"), replace(MOVIE, year=2022)):
        with pytest.raises(ValueError):
            model.estimate(f)
        with pytest.raises(ValueError):
            model.smooth(f)


def test_transition_is_gradual_and_bounded():
    model = Transfer(2023, history())
    values = [model.smooth(replace(MOVIE, gap=k)) for k in range(8, 16)]
    assert values == sorted(set(values))
    assert values[0] == model.estimate(MOVIE)["route"]
    assert values[-1] == model.estimate(replace(MOVIE, kind="legacy"))["pooled"]
    assert model.smooth(replace(MOVIE, gap=20), fade_only=True) == MOVIE.base
    assert model.smooth(replace(MOVIE, comparisons=(9e9,))) == pytest.approx(
        (MOVIE.base + 1) * exp(0.2) - 1
    )


def test_followup_requires_a_single_verified_reference():
    model = Transfer(2023, history())
    for kind in ("legacy", "direct"):
        row = replace(MOVIE, kind=kind, secondary=("crossover",))
        assert model.smooth(replace(row, proxy=True)) == MOVIE.base
        with pytest.raises(ValueError):
            replace(row, comparisons=(80e6, 90e6))
    assert model.smooth(replace(MOVIE, gap=15, kind="legacy")) > MOVIE.base
    assert Transfer(2023, history(n=4)).smooth(replace(MOVIE, gap=15)) == MOVIE.base
