"""Synthetic requests only. No private directories, clocks, credentials or network."""

import json
import sys
from datetime import UTC, date, datetime, timedelta
from unittest.mock import Mock

import pytest

from box_office.ml.origins import LEADS
from scripts import public_evidence as runner
from scripts import stages
from scripts.release_calendar import Listing

NOW = datetime(2027, 1, 2, 20, 5, tzinfo=UTC)
DAY = NOW.date()
SUBJECT = runner.Subject(
    opening=DAY + 29 * runner.DAY,
    articles={"en": "Example", "es": "Ejemplo"},
    reference="Previous",
    prior_opening=date(2023, 4, 1),
)


def facts(qids):
    return {
        q: {"articles": SUBJECT.articles, "dates": [str(SUBJECT.opening)], "revision": 42}
        for q in qids
    }


def views(article, end, language):
    return {
        "when": NOW.isoformat(),
        "url": runner.views.page_url(article, end, language),
        "sha": "a" * 64,
        "counts": {(end - i * runner.DAY).strftime("%Y%m%d"): i for i in range(42)},
    }


def listing(_):
    return [
        runner.calendar._enrich(
            {
                "article": None,
                "title": "Example",
                "market": "US",
                "date": str(SUBJECT.opening),
                "scope": "scheduled",
                "source": "https://en.wikipedia.org/wiki/Example?oldid=7",
            },
            {},
            {},
        )
    ]


@pytest.fixture
def sources(monkeypatch):
    monkeypatch.setattr(runner, "now", lambda: NOW)
    monkeypatch.setattr(runner, "sleep", lambda _: None)
    net = Mock(side_effect=views)
    monkeypatch.setattr(runner.views, "observe", net)
    monkeypatch.setattr(runner.calendar, "release_facts", Mock(side_effect=facts))
    monkeypatch.setattr(runner.calendar, "discover", Mock(side_effect=listing))
    return net


def test_daily_cli_rerun_then_offline_replay_without_private_state(tmp_path, monkeypatch, sources):
    config = tmp_path / "roster.json"
    config.write_bytes(runner.encode({"Q1": SUBJECT.model_dump(mode="json")}))
    args = ["public_evidence", "--roster", str(config), "--root", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", [*args, "--collect"])
    runner.main()
    files = {p: p.read_bytes() for p in tmp_path.rglob("*.json")}
    assert runner.read(next(tmp_path.rglob("daily/Q1/complete.json")))["next_lead"] == {"Q1": 28}
    assert len(files) == 13 and sources.call_count == 4
    for request in [sources, runner.calendar.release_facts, runner.calendar.discover]:
        assert isinstance(request, Mock)
        request.side_effect = AssertionError("Network on replay")
    runner.main()
    monkeypatch.setattr(sys, "argv", [*args, "--verify", str(DAY)])
    monkeypatch.setattr(runner, "now", lambda: NOW + runner.DAY)
    runner.main()
    assert files == {p: p.read_bytes() for p in tmp_path.rglob("*.json")}
    row = runner.read(next(tmp_path.rglob("listings.json")))["data"][0]
    assert Listing.model_validate(row).title == "Example"
    assert not {"budget", "value", "history", "comparable"} & row.keys()
    config.write_text(json.dumps({"Q1": SUBJECT.model_dump(mode="json") | {"baseline": 1}}))
    with pytest.raises(ValueError):
        runner.roster(config)
    config.write_text('{"Q1": {}, "Q1": {}}')
    with pytest.raises(ValueError, match="Duplicate"):
        runner.roster(config)


@pytest.mark.parametrize("lead", [28, 14, 7, 2])
def test_public_checkpoint_matches_pinned_stage_request(lead, monkeypatch):
    assert runner.CHECKS == stages.CHECKS
    assert runner.LEADS == LEADS
    f = SUBJECT.model_copy(update={"opening": DAY + (lead + 1) * runner.DAY})
    film = stages.Film(
        qid="Q1",
        first=f.opening,
        title="Example",
        article="Example",
        baseline=100,
        combined=100,
        risk=90,
        basis="series",
    )
    monkeypatch.setattr(stages, "sleep", lambda _: None)
    monkeypatch.setattr(stages, "fetch", views)
    local = stages.collect(
        film, stages.Profile(brand="Test", animated=False, articles=f.articles), NOW
    )
    assert {k: v.url for k, v in local.items()} == {
        k: runner.views.page_url(*v) for k, v in runner.windows(f, DAY, "stage").items()
    }
    current = runner.windows(f, DAY, "daily")
    assert current["current"][1] == DAY - 4 * runner.DAY
    assert current["reference"][1] == f.prior_opening - (lead + 5) * runner.DAY
    assert not runner.windows(f, DAY + runner.DAY, "stage")
    if lead == 2:
        assert not runner.windows(f, DAY + runner.DAY, "daily")


def test_resume_partial_same_day_only_and_refuse_mutated_record(tmp_path, sources):
    def run():
        runner.run_slot(tmp_path, DAY, "daily", {"Q1": SUBJECT}, collect=True)

    sources.side_effect = lambda a, d, lang: None if a == "Previous" else views(a, d, lang)
    with pytest.raises(ValueError, match="Q1-reference"):
        run()
    current = next(tmp_path.rglob("Q1-current.json"))
    first = current.read_bytes()
    sources.side_effect = views
    run()
    assert sources.call_count == 3 and current.read_bytes() == first
    with pytest.raises(ValueError, match="Changed plan"):
        runner.run_slot(
            tmp_path,
            DAY,
            "daily",
            {"Q1": SUBJECT.model_copy(update={"reference": "New"})},
            collect=True,
        )
    with pytest.raises(ValueError, match="Concurrent"):
        runner.publish(current, {"different": True})
    current.write_bytes(first.replace(b"Example", b"Changed"))
    with pytest.raises(ValueError, match="Q1-current"):
        run()
    assert sources.call_count == 3


def test_slot_isolation_and_cutoffs(tmp_path, monkeypatch, sources):
    assert runner.started(DAY, "daily").hour == 17
    assert runner.started(date(2027, 7, 1), "daily").hour == 16
    config = tmp_path / "roster.json"
    config.write_bytes(runner.encode({"Q1": SUBJECT.model_dump(mode="json")}))
    monkeypatch.setattr(
        sys, "argv", ["runner", "--root", str(tmp_path), "--roster", str(config), "--collect"]
    )
    assert isinstance(runner.calendar.release_facts, Mock)
    runner.calendar.release_facts.side_effect = lambda qs: {
        "Q1": facts(qs)["Q1"] | {"dates": ["2027-01-04"]}
    }
    with pytest.raises(SystemExit) as error:
        runner.main()
    assert error.value.code == 1 and next(tmp_path.rglob("listings.json")).exists()
    sources.assert_not_called()
    for clock in [NOW - timedelta(hours=4), NOW + runner.DAY]:
        monkeypatch.setattr(runner, "now", lambda stamp=clock: stamp)
        with pytest.raises(ValueError, match="UTC"):
            runner.run_slot(tmp_path, DAY, "daily", {"Q1": SUBJECT}, collect=True)


def test_cross_midnight_and_unexpected_calendar_fields(tmp_path, monkeypatch, sources):
    monkeypatch.setattr(runner.calendar, "discover", lambda _: [listing(None)[0] | {"budget": 1}])
    with pytest.raises(ValueError, match="Unexpected calendar"):
        runner.run_slot(tmp_path, DAY, "calendar", {}, collect=True)
    monkeypatch.setattr(runner.calendar, "discover", listing)
    monkeypatch.setattr(runner, "now", Mock(side_effect=[NOW, NOW + runner.DAY, NOW + runner.DAY]))
    with pytest.raises(ValueError, match="UTC"):
        runner.run_slot(tmp_path, DAY, "calendar", {}, collect=True)
    assert not list(tmp_path.rglob("*.json"))


def test_sealed_slot_never_refetches_deleted_or_replaced_evidence(tmp_path, sources):
    def collect():
        runner.run_slot(tmp_path, DAY, "daily", {"Q1": SUBJECT}, collect=True)

    collect()
    path = next(tmp_path.rglob("Q1-current.json"))
    original = runner.read(path)
    path.unlink()
    with pytest.raises(ValueError, match="Q1-current"):
        collect()
    original["data"]["counts"][next(iter(original["data"]["counts"]))] += 1
    runner.publish(path, original)
    with pytest.raises(ValueError, match="inconsistent"):
        collect()
    assert sources.call_count == 2


def test_synthetic_daily_receipts_replay_through_existing_snapshot(tmp_path, monkeypatch):
    from scripts import capture_slate
    from tests.scripts.test_capture_slate import NOW as captured
    from tests.scripts.test_capture_slate import feed, receipt

    local = tmp_path / "local"
    local.mkdir()
    feed(local, monkeypatch)
    f = runner.Subject(
        opening=captured.date() + 3 * runner.DAY,
        articles={"en": "Test film"},
        reference="Earlier film",
        prior_opening=date(2025, 1, 4),
    )
    monkeypatch.setattr(runner, "now", lambda: captured)
    monkeypatch.setattr(runner, "sleep", lambda _: None)
    monkeypatch.setattr(
        runner.calendar,
        "release_facts",
        lambda _: {"Q1": {"revision": 4, "articles": f.articles, "dates": [str(f.opening)]}},
    )
    monkeypatch.setattr(runner.views, "observe", lambda a, d, lang: receipt(a, d))
    runner.run_slot(tmp_path, captured.date(), "daily", {"Q1": f}, collect=True)
    by_url = {
        row["url"]: row for p in tmp_path.rglob("Q1-*.json") if (row := runner.read(p)["data"])
    }
    monkeypatch.setattr(capture_slate, "fetch", lambda a, d: by_url[runner.views.page_url(a, d)])
    path = capture_slate.capture(local, local / "ledger", collect=True)
    assert path
    row = json.loads(path.read_bytes())["rows"][0]
    assert row["next_lead"] == 2 and row["franchise"]["ratio"] == 2 and row["baseline_usd"] == 100
