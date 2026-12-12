"""Twin catalogue: spatial search over published assets.

SQLite implementation with the same shape as the PostGIS schema in
deploy/postgis.sql, so swapping the backend changes no API code.
"""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path


class Catalogue:
    def __init__(self, path: str | Path = "catalogue.db"):
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS twins (
                   id TEXT PRIMARY KEY, name TEXT, lat REAL, lon REAL,
                   radius_m REAL, psnr REAL, captured_at REAL,
                   asset_uri TEXT, metadata TEXT)""")
        self.conn.commit()

    def publish(self, name, lat, lon, radius_m, psnr, asset_uri,
                metadata=None) -> dict:
        twin = {"id": uuid.uuid4().hex[:12], "name": name, "lat": lat,
                "lon": lon, "radius_m": radius_m, "psnr": psnr,
                "captured_at": time.time(), "asset_uri": asset_uri,
                "metadata": metadata or {}}
        self.conn.execute(
            "INSERT INTO twins VALUES (?,?,?,?,?,?,?,?,?)",
            (twin["id"], name, lat, lon, radius_m, psnr,
             twin["captured_at"], asset_uri, json.dumps(twin["metadata"])))
        self.conn.commit()
        return twin

    def search_bbox(self, min_lat, min_lon, max_lat, max_lon,
                    min_psnr: float = 0.0) -> list[dict]:
        rows = self.conn.execute(
            """SELECT * FROM twins WHERE lat BETWEEN ? AND ?
               AND lon BETWEEN ? AND ? AND psnr >= ?
               ORDER BY captured_at DESC""",
            (min_lat, max_lat, min_lon, max_lon, min_psnr)).fetchall()
        out = []
        for row in rows:
            twin = dict(row)
            twin["metadata"] = json.loads(twin["metadata"])
            out.append(twin)
        return out
