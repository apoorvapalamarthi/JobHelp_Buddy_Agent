import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

from database import (
    get_followup,
    get_registered_user_ids,
    get_user,
    initialize_database,
    mark_followup_sent,
    record_saved_job,
    record_sent_job,
    record_followup_response,
    save_job_for_followup,
    save_preference,
    save_profile_answer,
)


class DatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "test.db"
        initialize_database(self.database_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_profile_answers_are_saved_separately_per_user(self) -> None:
        save_profile_answer(100, "skills", "Python", self.database_path)
        save_profile_answer(100, "city", "Pune", self.database_path)
        save_profile_answer(100, "remote_ok", True, self.database_path)
        save_profile_answer(100, "job_type", "internship", self.database_path)
        save_profile_answer(200, "skills", "Design", self.database_path)

        first_user = get_user(100, self.database_path)
        second_user = get_user(200, self.database_path)
        self.assertIsNotNone(first_user)
        self.assertEqual(first_user["skills"], "Python")
        self.assertEqual(first_user["city"], "Pune")
        self.assertEqual(first_user["remote_ok"], 1)
        self.assertEqual(first_user["job_type"], "internship")
        self.assertEqual(second_user["skills"], "Design")
        self.assertIsNone(second_user["city"])

    def test_jobs_and_later_preferences_are_recorded_per_user(self) -> None:
        save_profile_answer(100, "skills", "Python", self.database_path)
        record_sent_job(100, "job-1", self.database_path)
        record_saved_job(100, "job-1", self.database_path)
        save_preference(100, "work_mode", "hybrid", self.database_path)

        with closing(sqlite3.connect(self.database_path)) as connection:
            sent = connection.execute(
                "SELECT job_id FROM sent_jobs WHERE user_id = 100"
            ).fetchone()
            saved = connection.execute(
                "SELECT job_id, saved_at FROM saved_jobs WHERE user_id = 100"
            ).fetchone()
            preference = connection.execute(
                "SELECT preference_value FROM preferences "
                "WHERE user_id = 100 AND preference_key = 'work_mode'"
            ).fetchone()

        self.assertEqual(sent, ("job-1",))
        self.assertEqual(saved[0], "job-1")
        self.assertTrue(saved[1])
        self.assertEqual(preference, ("hybrid",))

    def test_registered_users_and_two_day_followup_responses(self) -> None:
        for field, value in (
            ("skills", "Python"),
            ("city", "Pune"),
            ("remote_ok", True),
            ("job_type", "full_time"),
        ):
            save_profile_answer(100, field, value, self.database_path)
        save_profile_answer(200, "skills", "SQL", self.database_path)
        self.assertEqual(get_registered_user_ids(self.database_path), [100])

        record_sent_job(100, "job-1", self.database_path)
        now = datetime(2026, 1, 1, 7, tzinfo=timezone.utc)
        followup = save_job_for_followup(
            100, "job-1", self.database_path, now=now
        )
        duplicate = save_job_for_followup(
            100, "job-1", self.database_path, now=now + timedelta(hours=1)
        )

        self.assertIsNotNone(followup)
        self.assertEqual(followup["status"], "pending")
        self.assertEqual(
            datetime.fromisoformat(followup["due_at"]),
            now + timedelta(days=2),
        )
        self.assertEqual(duplicate["followup_id"], followup["followup_id"])
        self.assertFalse(
            record_followup_response(
                followup["followup_id"], 200, "yes_applied", self.database_path
            )
        )

        sent_at = now + timedelta(days=2)
        self.assertTrue(
            mark_followup_sent(followup["followup_id"], self.database_path, sent_at)
        )
        response_at = sent_at + timedelta(minutes=5)
        self.assertTrue(
            record_followup_response(
                followup["followup_id"],
                100,
                "yes_applied",
                self.database_path,
                responded_at=response_at,
            )
        )
        saved_followup = get_followup(followup["followup_id"], self.database_path)
        self.assertEqual(saved_followup["response"], "yes_applied")
        self.assertEqual(
            datetime.fromisoformat(saved_followup["response_at"]), response_at
        )
        self.assertFalse(
            record_followup_response(
                followup["followup_id"], 100, "not_yet", self.database_path
            )
        )

    def test_unsent_jobs_cannot_be_saved_for_a_followup(self) -> None:
        save_profile_answer(100, "skills", "Python", self.database_path)

        self.assertIsNone(
            save_job_for_followup(100, "never-sent", self.database_path)
        )

    def test_sent_job_snapshot_migration_preserves_existing_records(self) -> None:
        legacy_path = Path(self.temp_dir.name) / "legacy.db"
        with closing(sqlite3.connect(legacy_path)) as connection:
            connection.executescript(
                """
                CREATE TABLE users (
                    user_id INTEGER PRIMARY KEY,
                    skills TEXT,
                    city TEXT,
                    remote_ok INTEGER,
                    job_type TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE sent_jobs (
                    user_id INTEGER NOT NULL,
                    job_id TEXT NOT NULL,
                    sent_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, job_id)
                );
                INSERT INTO users VALUES (100, 'Python', 'Pune', 1, 'full_time', 'a', 'a');
                INSERT INTO sent_jobs VALUES (100, 'legacy-job', '2026-01-01T00:00:00+00:00');
                """
            )
        initialize_database(legacy_path)

        with closing(sqlite3.connect(legacy_path)) as connection:
            columns = {
                row[1] for row in connection.execute("PRAGMA table_info(sent_jobs)")
            }
            preserved = connection.execute(
                "SELECT job_id, sent_at FROM sent_jobs WHERE user_id = 100"
            ).fetchone()

        self.assertIn("job_snapshot", columns)
        self.assertIn("position", columns)
        self.assertEqual(
            preserved,
            ("legacy-job", "2026-01-01T00:00:00+00:00"),
        )


if __name__ == "__main__":
    unittest.main()
