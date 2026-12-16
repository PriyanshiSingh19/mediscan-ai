"""Scan history in SQLite.

Only metadata and scores are stored, never the image itself: a de-identified
audit trail is useful, a pile of patient images on a demo server is a
liability.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS scans (
    id           TEXT PRIMARY KEY,
    created_at   TEXT NOT NULL,
    filename     TEXT,
    sha256       TEXT NOT NULL,
    priority     TEXT NOT NULL,
    reason       TEXT NOT NULL,
    top_finding  TEXT,
    top_score    REAL,
    flagged      TEXT NOT NULL,      -- JSON list
    scores       TEXT NOT NULL,      -- JSON {pathology: score}
    ood_score    REAL,
    latency_ms   REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_scans_created ON scans(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_scans_priority ON scans(priority);
"""


class ScanStore:
    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        # One connection guarded by a lock: simple and safe for a single-process
        # service. WAL lets readers proceed while a write is in flight.
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            if self.path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(SCHEMA)

    def add(self, *, filename: str | None, analysis) -> dict:
        top = analysis.findings[0] if analysis.findings else None
        row = {
            "id": uuid.uuid4().hex,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "filename": (filename or "")[:200],
            "sha256": analysis.sha256,
            "priority": analysis.priority,
            "reason": analysis.reason,
            "top_finding": top.pathology if top else None,
            "top_score": top.score if top else None,
            "flagged": json.dumps([f.pathology for f in analysis.findings if f.flagged]),
            "scores": json.dumps({f.pathology: f.score for f in analysis.findings}),
            "ood_score": analysis.ood_score,
            "latency_ms": analysis.timings_ms.get("total", 0.0),
        }
        with self._lock:
            self._conn.execute(
                f"INSERT INTO scans ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
                tuple(row.values()),
            )
            self._conn.commit()
        return self._decode(row)

    def list(self, limit: int = 20, offset: int = 0, priority: str | None = None) -> tuple[list[dict], int]:
        where, args = ("WHERE priority = ?", [priority]) if priority else ("", [])
        with self._lock:
            total = self._conn.execute(f"SELECT COUNT(*) FROM scans {where}", args).fetchone()[0]
            rows = self._conn.execute(
                f"SELECT * FROM scans {where} ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?",
                [*args, limit, offset],
            ).fetchall()
        return [self._decode(dict(r)) for r in rows], total

    def get(self, scan_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM scans WHERE id = ?", (scan_id,)).fetchone()
        return self._decode(dict(row)) if row else None

    def delete(self, scan_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM scans WHERE id = ?", (scan_id,))
            self._conn.commit()
        return cur.rowcount > 0

    def stats(self) -> dict:
        with self._lock:
            total = self._conn.execute("SELECT COUNT(*) FROM scans").fetchone()[0]
            by_priority = dict(self._conn.execute("SELECT priority, COUNT(*) FROM scans GROUP BY priority").fetchall())
            lat = [r[0] for r in self._conn.execute("SELECT latency_ms FROM scans ORDER BY latency_ms").fetchall()]
            findings = self._conn.execute("SELECT flagged FROM scans").fetchall()
        counts: dict[str, int] = {}
        for (flagged,) in findings:
            for p in json.loads(flagged):
                counts[p] = counts.get(p, 0) + 1

        def pct(q: float) -> float | None:
            if not lat:
                return None
            return round(lat[min(len(lat) - 1, int(q * len(lat)))], 1)

        return {
            "total_scans": total,
            "by_priority": {p: by_priority.get(p, 0) for p in ("HIGH", "MEDIUM", "LOW")},
            "latency_ms": {"p50": pct(0.5), "p95": pct(0.95)},
            "top_flagged_findings": dict(sorted(counts.items(), key=lambda kv: -kv[1])[:8]),
        }

    @staticmethod
    def _decode(row: dict) -> dict:
        row = dict(row)
        row["flagged"] = json.loads(row["flagged"])
        row["scores"] = json.loads(row["scores"])
        return row

    def close(self) -> None:
        with self._lock:
            self._conn.close()
