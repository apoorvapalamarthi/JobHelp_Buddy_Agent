import asyncio
import tempfile
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from database import (
    get_followup,
    get_registered_user_ids,
    initialize_database,
    record_followup_response,
    save_job_for_followup,
    save_profile_answer,
)
from gemini_agent import GeminiAnswer, _render_recommendations, _saved_skills
from job_tools import search_jobs
from scheduling import run_daily_recommendations, schedule_followup_job


INDIA_TIMEZONE = ZoneInfo("Asia/Kolkata")


@dataclass
class FakeClock:
    current: datetime

    def now(self) -> datetime:
        return self.current

    def advance_to(self, hour: int, minute: int = 0) -> None:
        target = self.current.replace(
            hour=hour, minute=minute, second=0, microsecond=0
        )
        if target < self.current:
            target += timedelta(days=1)
        self.current = target

    def advance(self, delta: timedelta) -> None:
        self.current += delta


class FakeGeminiAgent:
    def __init__(self, database_path: Path):
        self.database_path = database_path

    async def recommend(self, user_id: int) -> GeminiAnswer:
        result = await search_jobs(
            user_id,
            {},
            env_values={"DEMO_MODE": "true"},
            database_path=self.database_path,
        )
        if not result.get("ok"):
            raise RuntimeError("Local sample search failed.")
        jobs = result["jobs"][:5]
        skills = _saved_skills(user_id, self.database_path)
        job_ids = [str(job["job_id"]) for job in jobs]
        return GeminiAnswer(_render_recommendations(jobs, skills), job_ids)


class FakeTelegram:
    def __init__(self, database_path: Path, clock: FakeClock):
        self.database_path = database_path
        self.clock = clock
        self.messages: list[dict] = []

    async def send_message(self, **message) -> None:
        markup = message.get("reply_markup")
        buttons = [
            button
            for row in (markup.inline_keyboard if markup is not None else [])
            for button in row
        ]
        job_ids = [
            button.callback_data.removeprefix("savejob:")
            for button in buttons
            if button.callback_data.startswith("savejob:")
        ]
        message["job_ids"] = job_ids
        self.messages.append(message)

    def press_followup_button(
        self, user_id: int, followup_id: int, response: str
    ) -> bool:
        return record_followup_response(
            followup_id,
            user_id,
            response,
            self.database_path,
            responded_at=self.clock.now(),
        )


class FakeScheduler:
    def __init__(self, clock: FakeClock):
        self.clock = clock
        self.jobs: dict[str, tuple[object, list, datetime]] = {}

    def add_job(
        self,
        func,
        *,
        trigger,
        run_date,
        args,
        id,
        **_kwargs,
    ) -> None:
        if trigger != "date":
            raise ValueError("The local scheduler only accepts date jobs.")
        due_at = datetime.fromisoformat(run_date) if isinstance(run_date, str) else run_date
        if due_at.tzinfo is None:
            raise ValueError("Scheduled dates must be timezone-aware.")
        self.jobs[id] = (func, args, due_at)

    async def run_due(self) -> None:
        while True:
            due_jobs = sorted(
                (
                    (job_id, job)
                    for job_id, job in self.jobs.items()
                    if job[2] <= self.clock.now()
                ),
                key=lambda item: item[1][2],
            )
            if not due_jobs:
                return
            job_id, (func, args, _due_at) = due_jobs[0]
            self.jobs.pop(job_id)
            await func(*args)


async def run_local_test_mode() -> dict[str, int | bool]:
    with tempfile.TemporaryDirectory(prefix="jobhelp-scheduler-") as directory:
        database_path = Path(directory) / "local-test.db"
        initialize_database(database_path)
        profiles = {
            101: ("Python", "Hyderabad"),
            202: ("SQL", "Pune"),
        }
        for user_id, (skills, city) in profiles.items():
            save_profile_answer(user_id, "skills", skills, database_path)
            save_profile_answer(user_id, "city", city, database_path)
            save_profile_answer(user_id, "remote_ok", True, database_path)
            save_profile_answer(user_id, "job_type", "full_time", database_path)

        clock = FakeClock(datetime(2026, 1, 1, 6, 55, tzinfo=INDIA_TIMEZONE))
        fake_telegram = FakeTelegram(database_path, clock)
        fake_scheduler = FakeScheduler(clock)
        application = SimpleNamespace(
            bot=fake_telegram,
            bot_data={
                "clock": clock.now,
                "database_path": database_path,
                "scheduler": fake_scheduler,
            },
        )
        if get_registered_user_ids(database_path) != sorted(profiles):
            raise RuntimeError("The local test profiles were not registered.")

        clock.advance_to(7)
        initial = await run_daily_recommendations(
            application,
            agent=FakeGeminiAgent(database_path),
            database_path=database_path,
        )
        initial_messages = [
            message for message in fake_telegram.messages if message["job_ids"]
        ]
        by_user = {message["chat_id"]: message for message in initial_messages}
        personalized = (
            set(by_user) == set(profiles)
            and "Python Developer" in by_user[101]["text"]
            and "Data Analyst" in by_user[202]["text"]
        )
        if not personalized:
            raise RuntimeError("Sample recommendations were not personalized.")

        followup_ids: dict[int, int] = {}
        for user_id, message in by_user.items():
            followup = save_job_for_followup(
                user_id,
                message["job_ids"][0],
                database_path,
                now=clock.now(),
            )
            if followup is None:
                raise RuntimeError("A delivered sample job could not be saved.")
            followup_ids[user_id] = followup["followup_id"]
            schedule_followup_job(
                fake_scheduler,
                application,
                followup["followup_id"],
                followup["due_at"],
                database_path,
            )

        clock.advance(timedelta(days=2))
        await fake_scheduler.run_due()
        followup_messages = [
            message
            for message in fake_telegram.messages
            if message["text"] == "Apply chesara?"
        ]
        if len(followup_messages) != len(profiles):
            raise RuntimeError("The two-day sample follow-ups were not delivered.")

        responses = {101: "yes_applied", 202: "not_yet"}
        responses_recorded = all(
            fake_telegram.press_followup_button(
                user_id, followup_ids[user_id], response
            )
            for user_id, response in responses.items()
        )
        persisted = all(
            (row := get_followup(followup_id, database_path)) is not None
            and row["response"] == responses[user_id]
            and row["response_at"] is not None
            for user_id, followup_id in followup_ids.items()
        )

        second = await run_daily_recommendations(
            application,
            agent=FakeGeminiAgent(database_path),
            database_path=database_path,
        )
        all_job_ids = [
            job_id
            for message in fake_telegram.messages
            for job_id in message["job_ids"]
        ]
        duplicate_jobs = len(all_job_ids) - len(set(all_job_ids))
        if duplicate_jobs or not responses_recorded or not persisted:
            raise RuntimeError("The local duplicate or follow-up checks failed.")

        summary: dict[str, int | bool] = {
            "users": initial["users"],
            "initial_jobs": initial["jobs"],
            "repeat_jobs": second["jobs"],
            "followups": len(followup_messages),
            "responses_recorded": int(responses_recorded and persisted),
            "duplicate_jobs": duplicate_jobs,
            "personalized": personalized,
        }
        print(
            "Local scheduling test complete: "
            f"users={summary['users']} initial_jobs={summary['initial_jobs']} "
            f"repeat_jobs={summary['repeat_jobs']} followups={summary['followups']} "
            f"responses_recorded={summary['responses_recorded']} "
            f"duplicate_jobs={summary['duplicate_jobs']} "
            f"personalized={summary['personalized']}"
        )
        return summary


if __name__ == "__main__":
    asyncio.run(run_local_test_mode())
