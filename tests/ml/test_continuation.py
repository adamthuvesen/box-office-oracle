from dataclasses import replace
from math import exp

import pytest

from box_office.ml.continuation import compare
from box_office.ml.transfer import Release, Transfer

MODEL = Transfer(2027, [])
FILM = Release("next", "direct line", 2027, "direct", 120e6, comparisons=(100e6,), gap=3)


def test_two_direct_links_and_bounded_changes():
    flat = compare(MODEL, FILM)
    assert flat.combined == flat.gradual == MODEL.smooth(FILM)
    rising = compare(MODEL, FILM, linked_penultimate=50e6)
    assert rising.combined == rising.momentum > rising.revival == flat.gradual
    assert rising.combined + 1 == pytest.approx(
        (flat.gradual + 1) * ((100e6 + 1) / (50e6 + 1)) ** 0.2
    )
    falling = compare(MODEL, FILM, linked_penultimate=2e9)
    assert falling.combined + 1 == pytest.approx((flat.gradual + 1) * exp(-0.15))


def test_long_gap_separates_era_from_trajectory():
    film = replace(FILM, kind="legacy", gap=16, secondary=("direct",))
    result = compare(MODEL, film, era_scale=2)
    assert result.combined == result.revival > result.momentum == result.gradual
    assert result.combined + 1 == pytest.approx((film.base + 1) ** 0.75 * (200e6 + 1) ** 0.25)
    for scale in [0.5, 2.1, float("nan")]:
        with pytest.raises(ValueError):
            compare(MODEL, film, era_scale=scale)
    with pytest.raises(ValueError):
        compare(MODEL, film, linked_penultimate=100e6)
    with pytest.raises(ValueError):
        compare(MODEL, FILM, era_scale=1)


def test_unsupported_anchors_keep_the_original_forecast():
    for f in (
        replace(FILM, proxy=True),
        replace(FILM, reviewed=False),
        replace(FILM, comparisons=()),
        replace(FILM, gap=None),
    ):
        assert compare(MODEL, f, linked_penultimate=20e6).combined == f.base
    for value in [float("inf"), 0, -1]:
        with pytest.raises(ValueError):
            compare(MODEL, FILM, linked_penultimate=value)
    with pytest.raises(ValueError):
        compare(MODEL, replace(FILM, year=2026))
