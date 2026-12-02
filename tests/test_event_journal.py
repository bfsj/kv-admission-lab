import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from engine.event_journal import EventJournal


class EventJournalTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "events.sqlite"

    def test_single_writer_and_terminal_event_is_idempotent(self):
        log = EventJournal(self.path)
        self.addCleanup(log.close)
        req = log.start()
        first = {"text":"中文", "token_id":3}
        log.append(req, "token", first)
        with self.assertRaises(sqlite3.OperationalError):
            EventJournal(self.path)
        self.assertEqual(log.append(req, "done", {"reason":"length"}), 2)
        self.assertIsNone(log.append(req, "cancelled", {}))
        self.assertEqual(log.snapshot(req, 1)["events"], [dict(id=2, event="done", data={"reason":"length"})])
        self.assertEqual(log.snapshot(req, 0)["events"][0]["data"], first)

    def test_restart_preserves_finished_stream_and_closes_open_stream_once(self):
        log = EventJournal(self.path)
        active, done = log.start(), log.start()
        log.append(active, "token", {"token_id":7})
        log.append(done, "done", {})
        log.close()
        for _ in range(2):
            log = EventJournal(self.path)
            try:
                remaining = log.snapshot(active, 1)["events"]
                self.assertEqual(remaining, [dict(id=2, event="error", data={"message":"gateway restarted"})])
                self.assertEqual(log.snapshot(done, 1)["events"], [])
                self.assertGreater(log.start(), done)
            finally:
                log.close()

    def test_bad_request_and_cursor_are_separate(self):
        log = EventJournal(self.path)
        self.addCleanup(log.close)
        rid = log.start()
        with self.assertRaises(KeyError):
            log.snapshot(rid + 100, 0)
        for cursor in (-1, 1):
            with self.assertRaises(ValueError):
                log.snapshot(rid, cursor)
