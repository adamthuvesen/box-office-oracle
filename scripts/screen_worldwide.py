"""Screen normalized gross claims offline for research review. Never export model targets.

The caller verifies title identity, statement provenance and geography before passing
amounts in nominal dollars. Multiple mentions on one page are consistency checks only.
"""

from dataclasses import dataclass
from enum import StrEnum


class Status(StrEnum):
    RESTRICTED = "excluded_reference"
    NO_SCOPE = "no_world_statement"
    NO_TOTAL = "missing_infobox"
    INVALID = "implausible_amount"
    PARTS = "regional_sum_conflict"
    TOTALS = "world_statement_conflict"
    CURRENCY = "currency_review"
    REGION = "region_exceeds_total"
    ARCHIVE = "archive_conflict"
    SPLIT = "candidate_breakdown"
    LEAD = "candidate_lead"


@dataclass(frozen=True)
class Evidence:
    infobox: int | None
    lead: tuple[int, ...] = ()
    # US/Canada, other markets and explicit worldwide total from the same statement.
    breakdowns: tuple[tuple[int, int, int], ...] = ()
    restricted: bool = False
    dollar_context: bool = False
    archive_usd: tuple[int, ...] = ()
    regional_usd: tuple[int, ...] = ()


def _agrees(a: int, b: int) -> bool:
    # Screen for rounding without forgiving large absolute gaps on blockbusters.
    return abs(a - b) <= min(2_000_000, 0.01 * min(a, b))


def screen(row: Evidence) -> Status:
    """Return one deterministic disposition. Do not select the closest of multiple amounts."""
    if row.restricted:
        return Status.RESTRICTED
    if not (row.lead or row.breakdowns):
        return Status.NO_SCOPE
    total = row.infobox
    if total is None:
        return Status.NO_TOTAL
    amounts = (total, *row.lead, *(n for parts in row.breakdowns for n in parts))
    if any(n <= 0 or n > 5_000_000_000 for n in amounts):
        return Status.INVALID
    if any(not _agrees(us + other, world) for us, other, world in row.breakdowns):
        return Status.PARTS
    totals = (total, *row.lead, *(parts[2] for parts in row.breakdowns))
    if not _agrees(min(totals), max(totals)):
        return Status.TOTALS
    if not (row.breakdowns or row.dollar_context):
        return Status.CURRENCY
    if any(n > 1.02 * total for n in row.regional_usd):
        return Status.REGION
    if any(n <= 0 or max(total, n) > 1.1 * min(total, n) for n in row.archive_usd):
        return Status.ARCHIVE
    return Status.SPLIT if row.breakdowns else Status.LEAD
