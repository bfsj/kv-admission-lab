"""Single-gateway, crash-durable log of emitted SSE events."""

import json
import sqlite3


class EventJournal:
    def __init__(self, path):
        # An OS-released SQLite lease prevents a second live gateway from
        # marking the first one's active requests as interrupted.
        self.lease = sqlite3.connect(str(path) + ".lease", timeout=0)
        try:
            self.lease.execute("BEGIN EXCLUSIVE")
            self.db = sqlite3.connect(path)
            try:
                self.db.execute("PRAGMA journal_mode=WAL")
                self.db.execute("PRAGMA synchronous=FULL")
                self.db.executescript("""
                    CREATE TABLE IF NOT EXISTS requests(
                        id INTEGER PRIMARY KEY, status TEXT NOT NULL, last_event INTEGER NOT NULL);
                    CREATE TABLE IF NOT EXISTS events(
                        request_id INTEGER NOT NULL, seq INTEGER NOT NULL,
                        kind TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(request_id, seq));
                """)
                with self.db:
                    pending = self.db.execute("SELECT id FROM requests WHERE status='open'").fetchall()
                    for rid, in pending:
                        self._append(rid, "error", {"message": "gateway restarted"})
            except BaseException:
                self.db.close()
                raise
        except BaseException:
            self.lease.close()
            raise

    def close(self):
        self.db.close()
        self.lease.close()

    def start(self):
        with self.db:
            return self.db.execute("INSERT INTO requests(status,last_event) VALUES('open',0)").lastrowid

    def _append(self, rid, kind, payload):
        status, last = self.db.execute("SELECT status,last_event FROM requests WHERE id=?", (rid,)).fetchone()
        if status != "open":
            return None
        seq = last + 1
        self.db.execute("INSERT INTO events VALUES(?,?,?,?)", (rid, seq, kind, json.dumps(payload, ensure_ascii=False)))
        self.db.execute("UPDATE requests SET status=?,last_event=? WHERE id=?",
                        ("open" if kind == "token" else kind, seq, rid))
        return seq

    def append(self, rid, kind, payload):
        with self.db:
            return self._append(rid, kind, payload)

    def snapshot(self, rid, after):
        row = self.db.execute("SELECT status,last_event FROM requests WHERE id=?", (rid,)).fetchone()
        if row is None:
            raise KeyError(rid)
        status, last = row
        if not 0 <= after <= last:
            raise ValueError("cursor outside the recorded range")
        rows = self.db.execute("SELECT seq,kind,payload FROM events WHERE request_id=? AND seq>? ORDER BY seq",
                               (rid, after))
        return dict(request_id=rid, status=status, last_event=last,
                    events=[dict(id=seq, event=kind, data=json.loads(data)) for seq, kind, data in rows])
