"""Store: everything the workspace remembers, in one SQLite file plus a folder of images.

    <data_dir>/workspace.db                    runs, samples, your decisions, the texture library
    <data_dir>/runs/<run_id>/<id>.png          the finished image (what gets exported)
    <data_dir>/textures/<texture_id>.png       generated texture swatches (see textures.py)

A run is `generating`, then `review` (decide on every image), then `finalized` (decisions
locked, export open; Unlock takes it back to `review`); or `cancelled` / `failed`. Each sample keeps the parameters it was
generated with, and your decision sits next to it: together they are the record a later
phase can learn from.

Each call opens its own connection, so the background generator thread and the
web requests can use the store at the same time. Opening and closing connections is
serialised by one lock (see _CONNECT_LOCK); the queries themselves run in parallel.
"""

import json
import shutil
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

from workspace.config import parse_config
from workspace.models import Box, Decision, RunConfig, Sample
from workspace.textures import Texture

SCHEMA_VERSION = 6  # Phase 5: accept/reject decisions instead of scores (6: your own labels for generated boxes)
TEXTURE_INFO = ("prompt", "seed", "seconds", "mean_linear")
SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    config_json TEXT NOT NULL,
    status TEXT NOT NULL,          -- generating, review, finalized, cancelled, failed
    progress INTEGER NOT NULL DEFAULT 0,
    message TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS samples (
    run_id TEXT NOT NULL,
    sample_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    boxes_json TEXT NOT NULL,
    params_json TEXT NOT NULL,     -- how it was generated (each axis's strength, camera, lights, ...)
    meta_json TEXT NOT NULL,       -- what the review page shows (objects, diffused?, drift)
    PRIMARY KEY (run_id, sample_id)
);
CREATE TABLE IF NOT EXISTS decisions (
    run_id TEXT NOT NULL,
    sample_id TEXT NOT NULL,
    accepted INTEGER,              -- 1 accepted, 0 rejected, NULL not decided yet
    added_json TEXT NOT NULL DEFAULT '[]',  -- boxes you drew
    updated_at TEXT NOT NULL,
    labels_json TEXT NOT NULL DEFAULT '{}',  -- generated box number -> your label for it
    PRIMARY KEY (run_id, sample_id)
);
CREATE TABLE IF NOT EXISTS textures (  -- the generated texture library
    texture_id TEXT PRIMARY KEY,
    surface TEXT NOT NULL,          -- table, wall, floor, finish
    theme TEXT NOT NULL,
    status TEXT NOT NULL,           -- pending (not made yet), kept
    created_at TEXT NOT NULL,
    info_json TEXT NOT NULL         -- prompt, seed, seconds, mean_linear
);
"""


# SQLite 3.51.0 (the one Anaconda's Python ships) can deadlock when one thread closes a WAL-mode connection
# while another opens the same file: the two take SQLite's internal file locks in opposite order. A gallery
# of 40 images loading at once hung the app this way. Never opening and closing at the same moment avoids it.
_CONNECT_LOCK = threading.Lock()


class OldDataError(RuntimeError):
    """The data folder was made by an earlier version of the workspace."""


class Store:
    def __init__(self, data_dir: Path | str):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "workspace.db"
        with self._connection() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            has_tables = db.execute("SELECT count(*) FROM sqlite_master WHERE name = 'runs'").fetchone()[0]
            if has_tables and version == 5:  # Phase 5 before free labels: add the column, keep everything else
                db.execute("ALTER TABLE decisions ADD COLUMN labels_json TEXT NOT NULL DEFAULT '{}'")
            elif has_tables and version < SCHEMA_VERSION:
                raise OldDataError(f"{self.data_dir} was made by an earlier version of the workspace "
                                   "(with scores instead of accept/reject). Move it aside or start with --data-dir <new folder>.")
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
            db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    @contextmanager
    def _connection(self):
        with _CONNECT_LOCK:
            db = sqlite3.connect(self.db_path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            yield db
        finally:
            with _CONNECT_LOCK:
                db.close()

    def _write(self, sql: str, params=()) -> None:
        with self._connection() as db, db:  # the inner `with db` commits
            db.execute(sql, params)

    def _read(self, sql: str, params=()) -> list[sqlite3.Row]:
        with self._connection() as db:
            return db.execute(sql, params).fetchall()

    # ---------- runs ----------

    def create_run(self, config: RunConfig) -> str:
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
        self._write("INSERT INTO runs (run_id, created_at, config_json, status) VALUES (?, ?, ?, 'generating')",
                    (run_id, _now(), json.dumps(config.to_dict())))
        self.run_dir(run_id).mkdir(parents=True, exist_ok=True)
        return run_id

    def get_run(self, run_id: str) -> dict | None:
        rows = self._read("SELECT * FROM runs WHERE run_id = ?", (run_id,))
        return _run_row(rows[0]) if rows else None

    def list_runs(self) -> list[dict]:
        return [_run_row(row) for row in self._read("SELECT * FROM runs ORDER BY created_at DESC, run_id DESC")]

    def set_status(self, run_id: str, status: str, message: str = "") -> None:
        self._write("UPDATE runs SET status = ?, message = ? WHERE run_id = ?", (status, message, run_id))

    def set_progress(self, run_id: str, progress: int, message: str | None = None) -> None:
        if message is None:
            self._write("UPDATE runs SET progress = ? WHERE run_id = ?", (progress, run_id))
        else:
            self._write("UPDATE runs SET progress = ?, message = ? WHERE run_id = ?", (progress, message, run_id))

    def mark_interrupted_runs(self) -> None:
        """Runs still 'generating' when the app starts were cut off by a restart."""
        self._write("UPDATE runs SET status = 'failed', message = 'Interrupted: the app stopped during generation.' WHERE status = 'generating'")

    def delete_run(self, run_id: str) -> None:
        """The run, its samples, your decisions and its images. Texture swatches stay in the library."""
        with self._connection() as db, db:
            for table in ("decisions", "samples", "runs"):
                db.execute(f"DELETE FROM {table} WHERE run_id = ?", (run_id,))
        shutil.rmtree(self.run_dir(run_id), ignore_errors=True)

    def rename_run(self, run_id: str, name: str) -> None:
        config = replace(self.get_run(run_id)["config"], name=name)
        self._write("UPDATE runs SET config_json = ? WHERE run_id = ?", (json.dumps(config.to_dict()), run_id))

    def duplicate_run(self, run_id: str) -> str:
        """A copy of a generated run (its images, boxes, labels and decisions), open for review whatever the original's state."""
        run = self.get_run(run_id)
        copy_id = self.create_run(replace(run["config"], name=f"{run['config'].name} (copy)"[:80]))
        with self._connection() as db, db:
            db.execute("UPDATE runs SET status = 'review', progress = (SELECT progress FROM runs WHERE run_id = ?) WHERE run_id = ?",
                       (run_id, copy_id))
            for table in ("samples", "decisions"):
                columns = [row[1] for row in db.execute(f"PRAGMA table_info({table})") if row[1] != "run_id"]
                listed = ", ".join(columns)
                db.execute(f"INSERT INTO {table} (run_id, {listed}) SELECT ?, {listed} FROM {table} WHERE run_id = ?", (copy_id, run_id))
        for image in self.run_dir(run_id).glob("*.png"):
            shutil.copy2(image, self.run_dir(copy_id) / image.name)
        return copy_id

    def run_dir(self, run_id: str) -> Path:
        return self.data_dir / "runs" / run_id

    def image_path(self, run_id: str, sample_id: str) -> Path:
        return self.run_dir(run_id) / f"{sample_id}.png"

    # ---------- samples ----------

    def save_sample(self, run_id: str, sample: Sample, png: bytes) -> None:
        self.image_path(run_id, sample.sample_id).write_bytes(png)
        self._write(
            "INSERT OR REPLACE INTO samples VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (run_id, sample.sample_id, sample.index, sample.width, sample.height,
             json.dumps([asdict(box) for box in sample.boxes]), json.dumps(sample.params), json.dumps(sample.meta)),
        )

    def list_samples(self, run_id: str) -> list[Sample]:
        return [_sample(row) for row in self._read("SELECT * FROM samples WHERE run_id = ? ORDER BY idx", (run_id,))]

    def get_sample(self, run_id: str, sample_id: str) -> Sample | None:
        rows = self._read("SELECT * FROM samples WHERE run_id = ? AND sample_id = ?", (run_id, sample_id))
        return _sample(rows[0]) if rows else None

    # ---------- decisions ----------

    def list_decisions(self, run_id: str) -> dict[str, Decision]:
        return {row["sample_id"]: _decision(row) for row in self._read("SELECT * FROM decisions WHERE run_id = ?", (run_id,))}

    def get_decision(self, run_id: str, sample_id: str) -> Decision:
        rows = self._read("SELECT * FROM decisions WHERE run_id = ? AND sample_id = ?", (run_id, sample_id))
        return _decision(rows[0]) if rows else Decision(sample_id)

    def save_decision(self, run_id: str, decision: Decision) -> None:
        accepted = None if decision.accepted is None else int(decision.accepted)
        self._write("INSERT OR REPLACE INTO decisions (run_id, sample_id, accepted, added_json, updated_at, labels_json) VALUES (?, ?, ?, ?, ?, ?)",
                    (run_id, decision.sample_id, accepted, json.dumps([asdict(b) for b in decision.added]), _now(),
                     json.dumps({str(k): v for k, v in decision.labels.items()})))

    # ---------- generated textures ----------

    def add_texture(self, texture: Texture) -> None:
        texture.created_at = texture.created_at or _now()
        self._write("INSERT INTO textures VALUES (?, ?, ?, ?, ?, ?)",
                    (texture.texture_id, texture.surface, texture.theme, texture.status, texture.created_at, _texture_info(texture)))

    def update_texture(self, texture: Texture) -> None:
        self._write("UPDATE textures SET status = ?, info_json = ? WHERE texture_id = ?",
                    (texture.status, _texture_info(texture), texture.texture_id))

    def list_textures(self) -> list[Texture]:
        """Every swatch, oldest first (the order runs take them in)."""
        rows = self._read("SELECT * FROM textures ORDER BY created_at, texture_id")
        return [Texture(row["texture_id"], row["surface"], row["theme"], row["status"], row["created_at"],
                        **json.loads(row["info_json"])) for row in rows]


def _texture_info(texture: Texture) -> str:
    return json.dumps({key: getattr(texture, key) for key in TEXTURE_INFO})


def _sample(row: sqlite3.Row) -> Sample:
    return Sample(row["sample_id"], row["idx"], row["width"], row["height"],
                  [Box(**box) for box in json.loads(row["boxes_json"])], json.loads(row["params_json"]), json.loads(row["meta_json"]))


def _decision(row: sqlite3.Row) -> Decision:
    accepted = None if row["accepted"] is None else bool(row["accepted"])
    labels = {int(k): v for k, v in json.loads(row["labels_json"]).items()}
    return Decision(row["sample_id"], accepted, [Box(**box) for box in json.loads(row["added_json"])], labels)


def _run_row(row: sqlite3.Row) -> dict:
    return {
        "run_id": row["run_id"],
        "created_at": row["created_at"],
        "config": parse_config(json.loads(row["config_json"]))[0],
        "status": row["status"],
        "progress": row["progress"],
        "message": row["message"],
    }


def _now() -> str:
    return datetime.now().isoformat(timespec="microseconds")
