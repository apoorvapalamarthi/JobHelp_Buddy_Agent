import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Generator, Literal


DATABASE_PATH = Path(__file__).with_name("jobhelp_buddy.db")
ProfileField = Literal["skills", "city", "remote_ok", "job_type"]


@contextmanager
def _connection(database_path: str | Path) -> Generator[sqlite3.Connection, None, None]:
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def _now(value: datetime | None = None) -> str:
    current = value or datetime.now(timezone.utc)
    if current.tzinfo is None:
        raise ValueError("Timestamps must be timezone-aware.")
    return current.astimezone(timezone.utc).isoformat(timespec="seconds")


def initialize_database(database_path: str | Path = DATABASE_PATH) -> None:
    with _connection(database_path) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id INTEGER PRIMARY KEY,
                skills TEXT,
                city TEXT,
                remote_ok INTEGER CHECK (remote_ok IN (0, 1)),
                job_type TEXT CHECK (job_type IN ('internship', 'full_time')),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sent_jobs (
                user_id INTEGER NOT NULL REFERENCES users(user_id),
                job_id TEXT NOT NULL,
                sent_at TEXT NOT NULL,
                job_snapshot TEXT,
                position INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (user_id, job_id)
            );
            CREATE TABLE IF NOT EXISTS saved_jobs (
                user_id INTEGER NOT NULL REFERENCES users(user_id),
                job_id TEXT NOT NULL,
                saved_at TEXT NOT NULL,
                PRIMARY KEY (user_id, job_id)
            );
            CREATE TABLE IF NOT EXISTS job_followups (
                followup_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(user_id),
                job_id TEXT NOT NULL,
                due_at TEXT NOT NULL,
                sent_at TEXT,
                response TEXT CHECK (response IN ('yes_applied', 'not_yet')),
                response_at TEXT,
                status TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'sent', 'responded')),
                UNIQUE (user_id, job_id)
            );
            CREATE TABLE IF NOT EXISTS preferences (
                user_id INTEGER NOT NULL REFERENCES users(user_id),
                preference_key TEXT NOT NULL,
                preference_value TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user_id, preference_key)
            );
            CREATE TABLE IF NOT EXISTS job_source_cache (
                source TEXT PRIMARY KEY,
                fetched_at TEXT NOT NULL,
                payload TEXT NOT NULL
            );
            """
        )
        sent_job_columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(sent_jobs)").fetchall()
        }
        if "job_snapshot" not in sent_job_columns:
            connection.execute("ALTER TABLE sent_jobs ADD COLUMN job_snapshot TEXT")
        if "position" not in sent_job_columns:
            connection.execute(
                "ALTER TABLE sent_jobs ADD COLUMN position INTEGER NOT NULL DEFAULT 0"
            )


def save_profile_answer(
    user_id: int,
    field: ProfileField,
    value: str | bool,
    database_path: str | Path = DATABASE_PATH,
) -> None:
    columns = {
        "skills": "skills",
        "city": "city",
        "remote_ok": "remote_ok",
        "job_type": "job_type",
    }
    if field not in columns:
        raise ValueError(f"Unsupported profile field: {field}")
    if field == "remote_ok":
        if not isinstance(value, bool):
            raise TypeError("remote_ok must be a bool")
        stored_value: str | int = int(value)
    else:
        if not isinstance(value, str):
            raise TypeError(f"{field} must be a string")
        stored_value = value

    now = _now()
    with _connection(database_path) as connection:
        connection.execute(
            """
            INSERT INTO users (user_id, created_at, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(user_id) DO NOTHING
            """,
            (user_id, now, now),
        )
        connection.execute(
            f"UPDATE users SET {columns[field]} = ?, updated_at = ? WHERE user_id = ?",
            (stored_value, now, user_id),
        )


def get_user(user_id: int, database_path: str | Path = DATABASE_PATH) -> dict | None:
    with _connection(database_path) as connection:
        row = connection.execute(
            "SELECT * FROM users WHERE user_id = ?", (user_id,)
        ).fetchone()
    return dict(row) if row is not None else None


def get_preferences(
    user_id: int, database_path: str | Path = DATABASE_PATH
) -> dict[str, str]:
    with _connection(database_path) as connection:
        rows = connection.execute(
            "SELECT preference_key, preference_value FROM preferences WHERE user_id = ?",
            (user_id,),
        ).fetchall()
    return {row["preference_key"]: row["preference_value"] for row in rows}


def get_sent_job_ids(
    user_id: int, database_path: str | Path = DATABASE_PATH
) -> set[str]:
    with _connection(database_path) as connection:
        rows = connection.execute(
            "SELECT job_id FROM sent_jobs WHERE user_id = ?", (user_id,)
        ).fetchall()
    return {row["job_id"] for row in rows}


def record_sent_job(
    user_id: int,
    job_id: str,
    database_path: str | Path = DATABASE_PATH,
    *,
    job_data: dict | None = None,
    position: int = 0,
    sent_at: datetime | None = None,
) -> None:
    job_snapshot = (
        json.dumps(job_data, ensure_ascii=False, separators=(",", ":"))
        if job_data is not None
        else None
    )
    with _connection(database_path) as connection:
        connection.execute(
            """
            INSERT OR IGNORE INTO sent_jobs
                (user_id, job_id, sent_at, job_snapshot, position)
            VALUES (?, ?, ?, ?, ?)
            """,
            (user_id, job_id, _now(sent_at), job_snapshot, position),
        )


def record_saved_job(
    user_id: int,
    job_id: str,
    database_path: str | Path = DATABASE_PATH,
) -> None:
    with _connection(database_path) as connection:
        connection.execute(
            "INSERT OR IGNORE INTO saved_jobs (user_id, job_id, saved_at) VALUES (?, ?, ?)",
            (user_id, job_id, _now()),
        )


def get_registered_user_ids(database_path: str | Path = DATABASE_PATH) -> list[int]:
    with _connection(database_path) as connection:
        rows = connection.execute(
            """
            SELECT user_id
            FROM users
            WHERE skills IS NOT NULL AND trim(skills) != ''
              AND city IS NOT NULL AND trim(city) != ''
              AND remote_ok IS NOT NULL
              AND job_type IS NOT NULL
            ORDER BY user_id
            """
        ).fetchall()
    return [int(row["user_id"]) for row in rows]


def save_job_for_followup(
    user_id: int,
    job_id: str,
    database_path: str | Path = DATABASE_PATH,
    now: datetime | None = None,
) -> dict | None:
    if not job_id:
        raise ValueError("job_id must not be empty.")
    saved_at_time = now or datetime.now(timezone.utc)
    saved_at = _now(saved_at_time)
    due_at = _now(saved_at_time + timedelta(days=2))
    with _connection(database_path) as connection:
        was_sent = connection.execute(
            "SELECT 1 FROM sent_jobs WHERE user_id = ? AND job_id = ?",
            (user_id, job_id),
        ).fetchone()
        if was_sent is None:
            return None
        connection.execute(
            "INSERT OR IGNORE INTO saved_jobs (user_id, job_id, saved_at) VALUES (?, ?, ?)",
            (user_id, job_id, saved_at),
        )
        connection.execute(
            """
            INSERT OR IGNORE INTO job_followups (user_id, job_id, due_at)
            VALUES (?, ?, ?)
            """,
            (user_id, job_id, due_at),
        )
        row = connection.execute(
            """
            SELECT followup_id, user_id, job_id, due_at, sent_at,
                   response, response_at, status
            FROM job_followups
            WHERE user_id = ? AND job_id = ?
            """,
            (user_id, job_id),
        ).fetchone()
    return dict(row) if row is not None else None


def get_pending_followups(
    database_path: str | Path = DATABASE_PATH,
) -> list[dict]:
    with _connection(database_path) as connection:
        rows = connection.execute(
            """
            SELECT followup_id, user_id, job_id, due_at
            FROM job_followups
            WHERE status = 'pending'
            ORDER BY due_at
            """
        ).fetchall()
    return [dict(row) for row in rows]


def get_followup(
    followup_id: int,
    database_path: str | Path = DATABASE_PATH,
) -> dict | None:
    with _connection(database_path) as connection:
        row = connection.execute(
            """
            SELECT followup_id, user_id, job_id, due_at, sent_at,
                   response, response_at, status
            FROM job_followups
            WHERE followup_id = ?
            """,
            (followup_id,),
        ).fetchone()
    return dict(row) if row is not None else None


def mark_followup_sent(
    followup_id: int,
    database_path: str | Path = DATABASE_PATH,
    sent_at: datetime | None = None,
) -> bool:
    with _connection(database_path) as connection:
        cursor = connection.execute(
            """
            UPDATE job_followups
            SET status = 'sent', sent_at = ?
            WHERE followup_id = ? AND status = 'pending'
            """,
            (_now(sent_at), followup_id),
        )
    return cursor.rowcount == 1


def record_followup_response(
    followup_id: int,
    user_id: int,
    response: str,
    database_path: str | Path = DATABASE_PATH,
    responded_at: datetime | None = None,
) -> bool:
    if response not in {"yes_applied", "not_yet"}:
        raise ValueError("Unsupported follow-up response.")
    with _connection(database_path) as connection:
        cursor = connection.execute(
            """
            UPDATE job_followups
            SET status = 'responded', response = ?, response_at = ?
            WHERE followup_id = ? AND user_id = ? AND status = 'sent'
            """,
            (response, _now(responded_at), followup_id, user_id),
        )
    return cursor.rowcount == 1


def get_weekly_job_summary(
    user_id: int,
    week_start: datetime,
    week_end: datetime,
    database_path: str | Path = DATABASE_PATH,
) -> dict:
    start = _now(week_start)
    end = _now(week_end)
    with _connection(database_path) as connection:
        saved = connection.execute(
            """
            SELECT COUNT(*) AS count
            FROM saved_jobs
            WHERE user_id = ? AND saved_at >= ? AND saved_at < ?
            """,
            (user_id, start, end),
        ).fetchone()
        applied = connection.execute(
            """
            SELECT COUNT(*) AS count
            FROM job_followups
            WHERE user_id = ? AND response = 'yes_applied'
              AND response_at >= ? AND response_at < ?
            """,
            (user_id, start, end),
        ).fetchone()
        rows = connection.execute(
            """
            SELECT sent.job_id, sent.job_snapshot
            FROM sent_jobs AS sent
            WHERE sent.user_id = ? AND sent.sent_at >= ? AND sent.sent_at < ?
              AND sent.job_snapshot IS NOT NULL
              AND NOT EXISTS (
                  SELECT 1
                  FROM job_followups AS followup
                  WHERE followup.user_id = sent.user_id
                    AND followup.job_id = sent.job_id
                    AND followup.response = 'yes_applied'
              )
            ORDER BY sent.position ASC, sent.sent_at DESC
            LIMIT 3
            """,
            (user_id, start, end),
        ).fetchall()
    jobs = []
    for row in rows:
        try:
            job = json.loads(row["job_snapshot"])
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(job, dict) and job.get("job_id") == row["job_id"]:
            jobs.append(job)
    return {
        "saved_count": int(saved["count"]),
        "applied_count": int(applied["count"]),
        "jobs": jobs,
    }


def save_preference(
    user_id: int,
    key: str,
    value: str,
    database_path: str | Path = DATABASE_PATH,
) -> None:
    now = _now()
    with _connection(database_path) as connection:
        connection.execute(
            """
            INSERT INTO users (user_id, created_at, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(user_id) DO NOTHING
            """,
            (user_id, now, now),
        )
        connection.execute(
            """
            INSERT INTO preferences (user_id, preference_key, preference_value, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(user_id, preference_key) DO UPDATE SET
                preference_value = excluded.preference_value,
                updated_at = excluded.updated_at
            """,
            (user_id, key, value, now),
        )


def get_cached_job_source(
    source: str,
    max_age_seconds: int,
    database_path: str | Path = DATABASE_PATH,
) -> object | None:
    with _connection(database_path) as connection:
        row = connection.execute(
            "SELECT fetched_at, payload FROM job_source_cache WHERE source = ?",
            (source,),
        ).fetchone()
    if row is None:
        return None
    fetched_at = datetime.fromisoformat(row["fetched_at"])
    if datetime.now(timezone.utc) - fetched_at > timedelta(seconds=max_age_seconds):
        return None
    return json.loads(row["payload"])


def cache_job_source(
    source: str,
    payload: object,
    database_path: str | Path = DATABASE_PATH,
) -> None:
    with _connection(database_path) as connection:
        connection.execute(
            """
            INSERT INTO job_source_cache (source, fetched_at, payload)
            VALUES (?, ?, ?)
            ON CONFLICT(source) DO UPDATE SET
                fetched_at = excluded.fetched_at,
                payload = excluded.payload
            """,
            (source, _now(), json.dumps(payload, ensure_ascii=False)),
        )
