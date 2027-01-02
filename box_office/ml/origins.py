"""Release-relative forecast dates and strict outcome availability."""

from datetime import date, timedelta

LEADS = (365, 182, 91, 56, 28, 14, 7, 2)
MATURITY_DAYS = 180


def issue_date(opening: date, lead: int) -> date:
    """Issue at 00:00 UTC on this date, using evidence strictly before issuance."""
    if type(lead) is not int or lead not in LEADS:
        raise ValueError("Unsupported forecast lead")
    return opening - timedelta(days=lead)


def mature_on(opening: date, known_on: date | None = None) -> date:
    """A later verification date can delay eligibility, never bring it forward."""
    earliest = opening + timedelta(days=MATURITY_DAYS)
    return max(earliest, known_on) if known_on is not None else earliest
