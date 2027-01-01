from dataclasses import replace

import pytest

from scripts.screen_worldwide import Evidence, Status, screen

BASE = Evidence(100_000_000, (99_900_000,), dollar_context=True)
PARTS = ((40_000_000, 60_100_000, 100_000_000),)


@pytest.mark.parametrize(
    ("row", "status"),
    [
        (BASE, Status.LEAD),
        (replace(BASE, restricted=True), Status.RESTRICTED),
        (replace(BASE, infobox=None), Status.NO_TOTAL),
        (replace(BASE, infobox=0), Status.INVALID),
        (Evidence(100_000_000, archive_usd=(100_000_000,)), Status.NO_SCOPE),
        (replace(BASE, dollar_context=False), Status.CURRENCY),
        (Evidence(100_000_000, breakdowns=PARTS), Status.SPLIT),
        (replace(BASE, breakdowns=(*PARTS, (1, 2, 100_000_000))), Status.PARTS),
        (replace(BASE, breakdowns=PARTS, lead=(90_000_000,)), Status.TOTALS),
        (replace(BASE, lead=(99_200_000, 100_800_000)), Status.TOTALS),
        (Evidence(1_000_000_000, (997_000_000,), dollar_context=True), Status.TOTALS),
        (replace(BASE, archive_usd=(100_000_000, 80_000_000)), Status.ARCHIVE),
        (replace(BASE, regional_usd=(103_000_000,)), Status.REGION),
        (replace(BASE, archive_usd=(110_000_000,), regional_usd=(20_000_000,)), Status.LEAD),
    ],
)
def test_screen(row: Evidence, status: Status) -> None:
    assert screen(row) == status
