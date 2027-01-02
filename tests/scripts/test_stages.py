import json
from datetime import UTC, date, datetime, timedelta

import pytest

from box_office.ingestion.wikimedia_pageviews import page_url
from box_office.ml.stages import attention, estimate
from scripts.stages import (
    DAY,
    Anchor,
    Event,
    Film,
    Plan,
    Receipt,
    Report,
    digest,
    replay,
    run,
)
from tests.forecast_fixture import snapshot


def plan():
    return Plan.model_validate(
        {
            "films": {
                "Q1": {
                    "articles": {"en": "Test film", "es": "Prueba"},
                    "brand": "Test",
                    "animated": False,
                }
            },
            "peers": [
                {
                    "key": str(i),
                    "brand": "Other",
                    "year": 2022,
                    "ready": "2023-02-01",
                    "base": 100,
                    "animated": False,
                    "lead": k,
                    "views": {"en": 100, "es": 100},
                }
                for i in range(15)
                for k in (28, 14, 7, 2)
            ],
        }
    )


def test_rolling_export_replays_and_protects_the_original(tmp_path):
    opening = datetime.now(UTC).date() + timedelta(days=100)
    snapshot(tmp_path, opening, basis="proxy")
    export = tmp_path / "export.json"
    (tmp_path / "config.json").write_text(plan().model_dump_json())
    args = (tmp_path, tmp_path, export)
    run(*args, init=True)
    change = Anchor(value=160, reason="New production budget")
    with pytest.raises(ValueError, match="Confirm"):
        run(*args, qid="Q1", opening=opening - DAY, anchor=change)
    run(*args, qid="Q1", opening=opening, anchor=change)
    original = export.read_bytes()
    film = json.loads(original)["films"][0]
    assert film["original"] == 100 and film["history"][0]["value"] == 160
    assert film["history"][0]["stage"] == "Early"
    run(*args)
    assert export.read_bytes() == original
    path = tmp_path / "Q1/00001.json"
    entry = json.loads(path.read_bytes())
    entry["history"][0]["value"] = 200
    path.write_text(json.dumps(entry))
    with pytest.raises(ValueError, match="changed"):
        run(*args)
    assert export.read_bytes() == original


OPEN = date(2027, 5, 10)
FILM = Film(
    qid="Q1",
    baseline=100,
    combined=115,
    risk=95,
    title="Test film",
    article="Test film",
    first=OPEN,
    basis="series",
)
END = datetime.combine(OPEN, datetime.min.time(), UTC)


def issue(days, *, views=None, midpoint=None, host="a.example"):
    when = END - days * DAY
    reads = {}
    if views is not None:
        through = OPEN - (days + 4) * DAY
        reads["en"] = Receipt(
            counts={(through - i * DAY).strftime("%Y%m%d"): views for i in range(42)},
            url=page_url("Test film", through),
            when=when,
            sha="a" * 64,
        )
    report = (
        Report.model_validate(
            {
                "published": when.date(),
                "domestic": OPEN,
                "low": midpoint - 5,
                "high": midpoint + 5,
                "source": f"https://{host}/{days}",
                "market": "US-CA-FSS-USD",
            }
        )
        if midpoint
        else None
    )
    return Event(issued=when, qid="Q1", opening=OPEN, readings=reads, report=report)


def history(*events):
    return replay(FILM, plan(), list(events), END - 100 * DAY, END)


def test_confirmed_upside_requires_fresh_readership_and_separated_revisions():
    early = issue(15, views=200, midpoint=50)
    final = issue(8, views=200, midpoint=60)
    steps = history(early, final, issue(1, midpoint=55))
    assert [s["stage"] for s in steps] == ["Campaign", "Final", "Final"]
    assert [s["value"] for s in steps] == [116, 148, 122]
    assert [s["confirmed"] for s in steps] == [False, True, False]
    assert steps[1]["midpoints"] == [50, 60]
    assert history(early, issue(8, midpoint=60))[-1]["confirmed"] is False
    assert history(issue(9, midpoint=50), final)[0]["ratio"] is None
    assert history(issue(16, midpoint=50), issue(8, midpoint=40))[0]["value"] == 89
    assert history(issue(16, midpoint=50), issue(9, midpoint=40), issue(8))[0]["value"] == 89


def test_rejects_late_evidence_duplicates_incompatible_sources_and_partial_receipts():
    with pytest.raises(ValueError, match="clock"):
        history(issue(0))
    with pytest.raises(ValueError, match="window"):
        history(issue(14, views=200))
    with pytest.raises(ValueError, match="incompatible"):
        history(issue(16, midpoint=50), issue(8, midpoint=40, host="b.example"))
    with pytest.raises(ValueError, match="Incomplete"):
        history(issue(15, views=200), issue(8, views=0))
    incomplete = issue(8, views=200)
    incomplete.readings["en"].counts.popitem()
    with pytest.raises(ValueError, match="Wrong readership"):
        history(incomplete)


def test_sparse_or_neutral_evidence_cannot_move_a_forecast():
    assert attention(100, False, 200, [(100, False, 100)] * 14) is None
    assert attention(100, False, 100, [(100, False, 100)] * 15) == 0.5
    assert estimate(100, 14, 0.60, None).value == 100
    assert estimate(100, 2, 1, 10).value == 150
    with pytest.raises(ValueError, match="final"):
        estimate(100, 14, 1, 1.1)


def test_specialist_yields_only_to_comparable_tracking_or_review():
    start = issue(60).model_copy(
        update={"anchor": Anchor(value=130, reason="New specialist", specialist=True)}
    )
    campaign = issue(15, midpoint=50)
    assert history(start, campaign, issue(8, views=100))[-1]["value"] == 130
    assert history(start, campaign, issue(8, midpoint=60))[-1]["value"] == 110
    review = issue(12).model_copy(update={"anchor": Anchor(value=140, reason="Revised budget")})
    assert history(start, campaign, review, issue(8, midpoint=60))[-1]["value"] == 153


def test_promote_only_verified_direct_matches_once(tmp_path, capsys):
    today = datetime.now(UTC).date()
    opening = today + 15 * DAY
    snapshot(tmp_path, opening)
    export = tmp_path / "export.json"
    (tmp_path / "config.json").write_text(plan().model_dump_json())
    source = tmp_path / "forward.csv"
    manifest = tmp_path / "replay.sha256"
    args = (tmp_path, tmp_path, export)
    run(*args, init=True)
    before = export.read_bytes()
    run(*args, due=True)
    assert "capture" in capsys.readouterr().out

    def results(watched):
        source.write_text(
            "run,qid,title,basis,first,base,fit_latest,issue,measured,specialist,family,previous,watched,kind\n"
            f"central,Q1,Test film,series,{opening},100,{today - DAY},{today},False,130,linked,Q2,{watched},direct\n"
        )
        manifest.write_text(f"{digest(source)}  forward.csv\n")

    results("Q3")
    with pytest.raises(ValueError, match="predecessor"):
        run(*args, promote=source)
    assert export.read_bytes() == before
    results("Q2")
    run(*args, promote=source)
    promoted = export.read_bytes()
    run(*args, promote=source)
    assert export.read_bytes() == promoted
    film = json.loads(promoted)["films"][0]
    assert film["original"] == 100 and film["history"][0]["value"] == 130
    source.write_text(source.read_text().replace("130", "131"))
    with pytest.raises(ValueError, match="Unverified"):
        run(*args, promote=source)
