"""Portable negative controls using only the public collector and synthetic identities."""

import unittest
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from scripts import public_evidence as r

NOW = datetime(2027, 1, 2, 21, tzinfo=UTC)
DAY = NOW.date()


class Pilot(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.subjects = {
            q: r.Subject(
                opening=DAY + 29 * r.DAY,
                articles={"en": q},
                reference="Prior" + q,
                prior_opening=DAY - 400 * r.DAY,
            )
            for q in ("Q1", "Q2")
        }
        self.broken = False
        self.code = 200
        self.changed = False
        self.get = Mock(side_effect=self.reply)
        for target, key, stub in [
            (r, "now", lambda: NOW),
            (r, "sleep", lambda _: None),
            (r.calendar, "release_facts", self.facts),
            (r.views.requests, "get", self.get),
            (r.views, "datetime", Mock(now=lambda _: NOW)),
        ]:
            worker = patch.object(target, key, stub)
            worker.start()
            self.addCleanup(worker.stop)

    def facts(self, qs):
        return {
            q: {
                "articles": {"en": "changed" if self.changed and q == "Q1" else q},
                "revision": 12,
                "dates": [str(self.subjects[q].opening)],
            }
            for q in qs
        }

    def reply(self, url, **kwargs):
        title, _, _, through = url.split("/")[-4:]
        end = datetime.strptime(through, "%Y%m%d").date()
        partial = title == "PriorQ1"
        if partial and self.broken:
            raise OSError("temporary")
        n = 4 if partial else 42
        items = [
            {
                "article": title,
                "views": 5,
                "timestamp": (end - i * r.DAY).strftime("%Y%m%d00"),
                "access": "all-access",
                "agent": "user",
                "granularity": "daily",
            }
            for i in range(n)
        ]
        return Mock(
            status_code=self.code if partial else 200,
            content=r.encode(items),
            json=lambda: {"items": items},
        )

    def collect(self, live=True):
        return r.run_slot(self.root, DAY, "daily", self.subjects, collect=live)

    def marker(self, q):
        return self.root / "public-evidence-v2" / str(DAY) / "daily" / q / "complete.json"

    def test_partial_is_terminal_only_for_its_own_window(self):
        self.assertEqual(self.collect(), 2)
        self.assertEqual(r.read(self.marker("Q1"))["missing"], {"Q1-reference": "partial"})
        self.assertEqual(r.read(self.marker("Q2"))["status"], "complete")
        key = self.marker("Q1").parent / "Q1-reference.json"
        body = r.read(key)
        self.assertIsNone(body["data"]["counts"])
        self.assertEqual(len(body["data"]["observed_days"]), 4)
        self.collect()
        self.collect(False)
        self.assertEqual(self.get.call_count, 4)
        body["data"]["counts"] = {}
        key.write_bytes(r.encode({"body": body, "sha256": r.digest(body)}))
        with self.assertRaisesRegex(ValueError, "Q1"):
            self.collect(False)
        self.assertEqual(self.get.call_count, 4)

    def test_404_is_unknown_with_no_invented_counts(self):
        self.code = 404
        self.collect()
        self.assertEqual(r.read(self.marker("Q1"))["missing"], {"Q1-reference": "not_found"})
        self.assertEqual(r.read(self.marker("Q2"))["missing"], {})
        self.collect(False)

    def test_retry_only_failed_window(self):
        self.broken = True
        with self.assertRaisesRegex(ValueError, "Q1"):
            self.collect()
        self.assertFalse(self.marker("Q1").exists())
        original = self.marker("Q2").read_bytes()
        self.broken = False
        self.collect()
        self.assertEqual(self.get.call_count, 5)
        self.assertEqual(original, self.marker("Q2").read_bytes())

    def test_identity_hold_does_not_block_other_subject_or_accept_roster_drift(self):
        self.changed = True
        with self.assertRaisesRegex(ValueError, "Q1"):
            self.collect()
        self.assertEqual(self.get.call_count, 2)
        self.assertFalse(self.marker("Q1").exists())
        self.assertEqual(r.read(self.marker("Q2"))["status"], "complete")
        self.subjects.pop("Q1")
        with self.assertRaisesRegex(ValueError, "Changed plan"):
            self.collect(False)
