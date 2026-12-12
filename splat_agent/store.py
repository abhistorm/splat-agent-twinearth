"""SQLite job store: every job, its state and decision log, persisted."""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path


class JobStore:
    def __init__(self, path: str | Path = "splatagent.db"):
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS jobs (
                   id TEXT PRIMARY KEY, name TEXT, scene_type TEXT,
                   stage TEXT, config TEXT, metrics TEXT, decisions TEXT,
                   created_at REAL, updated_at REAL)""")
        self.conn.commit()

    def create(self, name: str, scene_type: str = "outdoor") -> dict:
        job = {"id": uuid.uuid4().hex[:12], "name": name,
               "scene_type": scene_type, "stage": "intake",
               "config": {}, "metrics": {}, "decisions": [],
               "created_at": time.time(), "updated_at": time.time()}
        self._save(job)
        return job

    def _save(self, job: dict) -> None:
        job["updated_at"] = time.time()
        self.conn.execute(
            "INSERT OR REPLACE INTO jobs VALUES (?,?,?,?,?,?,?,?,?)",
            (job["id"], job["name"], job["scene_type"], job["stage"],
             json.dumps(job["config"]), json.dumps(job["metrics"]),
             json.dumps(job["decisions"]), job["created_at"],
             job["updated_at"]))
        self.conn.commit()

    def update(self, job_id: str, **fields) -> dict | None:
        job = self.get(job_id)
        if job is None:
            return None
        job.update(fields)
        self._save(job)
        return job

    def get(self, job_id: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM jobs WHERE id=?",
                                (job_id,)).fetchone()
        return self._row(row) if row else None

    def list(self, limit: int = 100) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?",
            (limit,)).fetchall()
        return [self._row(r) for r in rows]

    @staticmethod
    def _row(row: sqlite3.Row) -> dict:
        job = dict(row)
        for key in ("config", "metrics", "decisions"):
            job[key] = json.loads(job[key])
        return job
