"""Durable fixed-photo runs for replay and exact task-ID lookup."""
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from urllib.parse import urlencode
from uuid import uuid4

from viz.paths import RUNTIME

HISTORY_LIMIT = 5


def database():
    RUNTIME.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(RUNTIME / "fixed-photo.sqlite", timeout=30)
    db.execute("CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, request TEXT, result TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS photo_batches (id TEXT PRIMARY KEY, summary TEXT, scene TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS photo_archive_timing (id TEXT PRIMARY KEY, encode_s REAL, write_s REAL)")
    return db


def archived_now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def prune_history(db):
    """Expire whole replays within the caller's write transaction."""
    expired = db.execute("""
        SELECT id, batch FROM (
            SELECT id, 1 AS batch, json_extract(summary,'$.created_at') AS created, rowid AS seq
            FROM photo_batches
            UNION ALL
            SELECT id, 0, json_extract(result,'$.created_at'), rowid FROM runs
            WHERE id=json_extract(request,'$.fixed_photo.id')
        ) ORDER BY created DESC, batch DESC, seq DESC LIMIT -1 OFFSET ?
        """, (HISTORY_LIMIT,)).fetchall()
    for identity, batch in expired:
        if batch:
            db.execute("DELETE FROM photo_archive_timing WHERE id=?", (identity,))
            db.execute("DELETE FROM photo_batches WHERE id=?", (identity,))
        else:
            db.execute("DELETE FROM runs WHERE json_extract(request,'$.fixed_photo.id')=?", (identity,))


def initialize_history():
    with closing(database()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        prune_history(db)


def mission_catalog():
    """Read archive metadata only. A paired photo exercise has two lookup IDs and one history entry."""
    rows = []
    def add(identity, kind, url, created, counts):
        rows.append(dict(id=identity, kind=kind, replay_url=url, created_at=created, counts=counts))

    with closing(database()) as db:
        for identity, scenario, counts, faults, created in db.execute("""
                SELECT id,json_extract(summary,'$.scenario'),json_extract(summary,'$.counts'),
                       json_array_length(summary,'$.faults'),json_extract(summary,'$.created_at')
                FROM photo_batches ORDER BY rowid DESC"""):
            kind = "fault" if faults else {"global-photo-v1":"global", "custom":"custom"}.get(scenario,"local")
            add(identity, kind, "/v1.1/replay?" + urlencode(dict(batch=identity)), created, json.loads(counts))
        for identity, count, states, status, created in db.execute("""
                SELECT id,json_array_length(result,'$.missions'),
                       (SELECT json_group_array(json_extract(value,'$.observation.status')) FROM json_each(result,'$.missions')),
                       json_extract(result,'$.observation.status'),json_extract(result,'$.created_at')
                FROM runs WHERE id=json_extract(request,'$.fixed_photo.id') ORDER BY rowid DESC"""):
            statuses = json.loads(states) if count else [status]
            add(identity, "fixed",
                "/observation?" + urlencode(dict(mode="fixed", task=identity)), created,
                {s: statuses.count(s) for s in set(statuses)})
    return sorted(rows, key=lambda row: row["created_at"] or "", reverse=True)


def lookup(task_id):
    with closing(database()) as db:
        row = db.execute("SELECT result FROM runs WHERE id=?", (task_id,)).fetchone()
    return json.loads(row[0]) if row else None


def submit(payload):
    from viz.observation_lab import simulate

    command = dict(payload["fixed_photo"])
    task_id = command.setdefault("id", "photo-" + uuid4().hex)
    payload = dict(payload, fixed_photo=command)
    if payload.get("next_photo") is not None:
        following = dict(payload["next_photo"])
        following.setdefault("id", task_id + "-2")
        payload["next_photo"] = following
    request = json.dumps(payload, sort_keys=True, allow_nan=False)
    result = simulate(payload)
    with closing(database()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        result["created_at"] = archived_now()
        for entry in result.get("missions", [dict(task=result["task"], observation=result["observation"])]):
            identity = entry["task"]["id"]
            db.execute("INSERT OR IGNORE INTO runs VALUES (?,?,?)",
                       (identity, request, json.dumps(dict(result, **entry), allow_nan=False)))
            if db.execute("SELECT request FROM runs WHERE id=?", (identity,)).fetchone()[0] != request:
                raise ValueError("该任务 ID 已用于另一项请求")
        prune_history(db)
        return json.loads(db.execute("SELECT result FROM runs WHERE id=?", (task_id,)).fetchone()[0])
