"""Offline combinations of four same-horizon, independently generated forecasts."""

import numpy as np
import pandas as pd

from box_office.ml.target import from_log_target, to_log_target

SIGNALS = ("distribution", "demand", "franchise", "budget")
_MAX_SHIFT = 0.35


def pool_signals(policy: pd.Series, sources: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Align nominal dollar forecasts by ID and combine active log corrections.

    Each frame has one row per film and columns 'observed' and the source name.
    Unobserved rows must already carry the policy. A neutral source abstains,
    even if measured. Upstream studies own issue-time checks and annual folds.
    No outcome or retrospective routing field participates in the blend.
    """
    ids = policy.index
    if policy.empty or not ids.is_unique or ids.hasnans or set(sources) != set(SIGNALS):
        raise ValueError("Expected distinct films and a complete set of sources")
    if not np.isfinite(policy).all() or not policy.gt(0).all():
        raise ValueError("Invalid reference amount")
    base = to_log_target(policy)
    shifts = pd.DataFrame(index=ids)
    for name in SIGNALS:
        frame = sources[name]
        if not frame.index.is_unique or len(frame) != len(ids) or not ids.isin(frame.index).all():
            raise ValueError(f"Unmatched film IDs in {name}")
        aligned = frame.loc[ids]
        value = aligned[name]
        observed = aligned.observed
        if not observed.isin([0, 1]).all() or not np.isfinite(value).all() or not value.gt(0).all():
            raise ValueError(f"Invalid evidence in {name}")
        change = to_log_target(value) - base
        active = change.abs().gt(1e-10)
        if (active & observed.eq(0)).any():
            raise ValueError(f"Changed forecast without evidence in {name}")
        shifts[name] = change.where(active, 0)
    count = shifts.ne(0).sum(axis=1)
    total = shifts.sum(axis=1)
    mean = (total / count.clip(lower=1)).clip(-_MAX_SHIFT, _MAX_SHIFT)
    agree = (count >= 2) & (
        (shifts.gt(0).sum(axis=1) == count) | (shifts.lt(0).sum(axis=1) == count)
    )
    result = pd.DataFrame({"active": count}, index=ids)
    for label, delta in {
        "pooled": mean,
        "half": 0.5 * mean,
        "additive": total.clip(-_MAX_SHIFT, _MAX_SHIFT),
        "agreement": mean.where(agree, 0),
    }.items():
        result[label] = from_log_target(base + delta).where(delta.ne(0), policy)
    return result


def signal_estimates(rows: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the four locked research adjustments from pre-screened inputs.

    Index by film ID. The evidence timestamp is the latest input publication
    for each film, checked against the issue instant. A null means abstain for
    optional measurements. The upstream archival screen owns film identity,
    source provenance and exclusion of evidence from prior public screenings.
    """
    base = rows.policy
    if rows.empty or not rows.index.is_unique or rows.index.hasnans:
        raise ValueError("Expected distinct film IDs")
    if not np.isfinite(base).all() or not base.gt(0).all():
        raise ValueError("Invalid reference amount")
    issue = pd.to_datetime(rows.issue, utc=True)
    source = pd.to_datetime(rows.evidence_at, utc=True)
    if issue.isna().any() or source.isna().any() or not source.lt(issue).all():
        raise ValueError("Expected evidence strictly before issue")
    flags = [
        "series_route",
        "related_route",
        "home_video",
        "platform",
        "exclusive",
        "international_plan",
        "confirmed_return",
        "other_ip",
        "campaign_seen",
        "media_event",
    ]
    if (
        not rows[flags].isin([0, 1]).all().all()
        or (rows.series_route.eq(1) & rows.related_route.eq(1)).any()
    ):
        raise ValueError("Invalid routing or evidence flag")
    optional = [
        "title_floor",
        "title_recent",
        "cast_baseline",
        "lead_growth",
        "regional_index",
        "prior_usd",
        "cost_proxy",
        "campaign_shift",
    ]
    values = rows[optional]
    if np.isinf(values.to_numpy(dtype=float, na_value=np.nan)).any():
        raise ValueError("Invalid measurement")
    if not rows.regional_index.dropna().between(0, 100).all():
        raise ValueError("Invalid readership index")
    if (rows[["prior_usd", "cost_proxy"]].le(0)).any().any():
        raise ValueError("Invalid monetary input")
    if (rows.confirmed_return.eq(1) & rows.prior_usd.isna()).any():
        raise ValueError("Confirmed return requires a measured predecessor")

    b = to_log_target(base)
    # A release plan is a positive claim. Absence of bookings is not a zero.
    channel = (
        -1.25 * rows.home_video - 0.65 * rows.platform - 0.5 * rows.platform * rows.exclusive
    ).clip(-1.25, 0)
    wide = rows.international_plan.eq(1) & rows.series_route.eq(0)
    release = channel.where(channel.ne(0), 0.10 * wide)

    series = rows.series_route.eq(1) | rows.related_route.eq(1)
    scale = (b - to_log_target(1e8)).clip(-2, 3)
    spread = (rows.title_recent - rows.cast_baseline - 0.4 * scale).clip(-1, 1)
    growth = rows.lead_growth.clip(-1.5, 1.5)
    title = rows.title_floor - 7.35 - 0.6 * scale
    interest = (0.20 * spread + 0.15 * growth).clip(-0.30, 0.30)
    interest = interest.where(~series, (0.20 * title + 0.30 * growth).clip(-0.32, 0.32))
    interest = interest.fillna(0.125 * (rows.regional_index - 50) / 50)

    carry = (to_log_target(rows.prior_usd) - b).clip(-0.7, 0.7)
    ip = 0.40 * carry.where(rows.confirmed_return.eq(1), 0) + 0.16 * (~series & rows.other_ip.eq(1))

    visibility = 0.15 * rows.media_event + 0.5 * rows.campaign_shift.fillna(0).clip(-0.45, 0.45)
    cost = (to_log_target(rows.cost_proxy) - b + np.log(3)).clip(-1, 1).fillna(0)
    budget = (1 - base / 5e8).clip(0, 1) * (
        0.70 * visibility.where(rows.campaign_seen.eq(1), 0) + 0.06 * cost
    )

    estimates = pd.DataFrame(index=rows.index)
    for name, shift in zip(SIGNALS, (release, interest, ip, budget), strict=True):
        estimates[name] = from_log_target(b + shift).where(shift.fillna(0).ne(0), base)
    return estimates
