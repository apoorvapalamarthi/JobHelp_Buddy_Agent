import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

from database import (
    get_followup,
    get_sent_job_ids,
    get_weekly_job_summary,
    initialize_database,
    mark_followup_sent,
    record_sent_job,
    record_followup_response,
    save_job_for_followup,
    save_profile_answer,
)
from bot import handle_followup_response, handle_save_job
from gemini_agent import GeminiAnswer
from local_test_mode import run_local_test_mode
from scheduling import (
    run_daily_recommendations,
    run_weekly_summaries,
    send_followup,
    start_scheduler,
    stop_scheduler,
)


class FakeBot:
    def __init__(self) -> None:
        self.send_message = AsyncMock()


class StaticAgent:
    def __init__(self, answers: dict[int, GeminiAnswer]) -> None:
        self.answers = answers

    async def recommend(self, user_id: int) -> GeminiAnswer:
        return self.answers[user_id]


class FakeScheduler:
    def __init__(self) -> None:
        self.jobs = {}

    def add_job(self, func, *, trigger, run_date, args, id, **kwargs) -> None:
        self.jobs[id] = {
            "func": func,
            "trigger": trigger,
            "run_date": run_date,
            "args": args,
            "kwargs": kwargs,
        }


class FakeQuery:
    def __init__(self, data: str) -> None:
        self.data = data
        self.answers = []

    async def answer(self, text: str = "", show_alert: bool = False) -> None:
        self.answers.append((text, show_alert))


class SchedulingTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "schedule.db"
        initialize_database(self.database_path)
        for user_id, skills in ((11, "Python"), (22, "SQL")):
            save_profile_answer(user_id, "skills", skills, self.database_path)
            save_profile_answer(user_id, "city", "Pune", self.database_path)
            save_profile_answer(user_id, "remote_ok", True, self.database_path)
            save_profile_answer(
                user_id, "job_type", "full_time", self.database_path
            )

    async def asyncTearDown(self) -> None:
        self.temp_dir.cleanup()

    async def test_daily_run_sends_personalized_jobs_once_per_user(self) -> None:
        bot = FakeBot()
        application = SimpleNamespace(
            bot=bot, bot_data={"database_path": self.database_path}
        )
        agent = StaticAgent({
            11: GeminiAnswer("Python match", ["job-python"]),
            22: GeminiAnswer("SQL match", ["job-sql"]),
        })

        first = await run_daily_recommendations(application, agent=agent)
        second = await run_daily_recommendations(application, agent=agent)

        self.assertEqual(first["jobs"], 2)
        self.assertEqual(first["sent"], 2)
        self.assertEqual(second["jobs"], 0)
        self.assertEqual(second["sent"], 0)
        self.assertEqual(bot.send_message.await_count, 2)
        self.assertEqual(get_sent_job_ids(11, self.database_path), {"job-python"})
        self.assertEqual(get_sent_job_ids(22, self.database_path), {"job-sql"})
        sent_messages = [call.kwargs for call in bot.send_message.await_args_list]
        self.assertEqual(
            {message["chat_id"]: message["text"] for message in sent_messages},
            {11: "Python match", 22: "SQL match"},
        )
        self.assertTrue(all("reply_markup" in message for message in sent_messages))

    async def test_daily_errors_do_not_log_exception_details(self) -> None:
        class FailingAgent:
            async def recommend(self, _user_id: int) -> GeminiAnswer:
                raise RuntimeError("GEMINI_API_KEY=must-not-appear")

        application = SimpleNamespace(
            bot=FakeBot(),
            bot_data={"database_path": self.database_path},
        )
        with self.assertLogs("scheduling", level="WARNING") as captured:
            result = await run_daily_recommendations(
                application,
                agent=FailingAgent(),
                user_ids=[11],
            )

        self.assertEqual(result["errors"], 1)
        self.assertNotIn("must-not-appear", "\n".join(captured.output))

    async def test_save_button_schedules_followup_and_response_is_user_scoped(self) -> None:
        user_id = 11
        job_id = "job-python"
        record_sent_job(user_id, job_id, self.database_path)
        scheduler = FakeScheduler()
        app = SimpleNamespace(
            bot=FakeBot(),
            bot_data={
                "database_path": self.database_path,
                "scheduler": scheduler,
            },
        )
        query = FakeQuery(f"savejob:{job_id}")
        update = SimpleNamespace(
            callback_query=query,
            effective_user=SimpleNamespace(id=user_id),
        )
        context = SimpleNamespace(application=app)

        await handle_save_job(update, context)

        self.assertEqual(len(scheduler.jobs), 1)
        followup_id = next(iter(scheduler.jobs.values()))["args"][1]
        followup = get_followup(followup_id, self.database_path)
        self.assertEqual(followup["status"], "pending")
        self.assertTrue(query.answers[-1][0].startswith("Saved."))

        self.assertTrue(mark_followup_sent(followup_id, self.database_path))
        wrong_user_query = FakeQuery(f"followup:{followup_id}:yes")
        wrong_user_update = SimpleNamespace(
            callback_query=wrong_user_query,
            effective_user=SimpleNamespace(id=22),
        )
        await handle_followup_response(wrong_user_update, context)
        self.assertIsNone(get_followup(followup_id, self.database_path)["response"])

        response_query = FakeQuery(f"followup:{followup_id}:not_yet")
        response_update = SimpleNamespace(
            callback_query=response_query,
            effective_user=SimpleNamespace(id=user_id),
        )
        await handle_followup_response(response_update, context)
        followup = get_followup(followup_id, self.database_path)
        self.assertEqual(followup["response"], "not_yet")
        self.assertIsNotNone(followup["response_at"])

        record_sent_job(user_id, "job-python-2", self.database_path)
        second_followup = save_job_for_followup(
            user_id, "job-python-2", self.database_path
        )
        mark_followup_sent(second_followup["followup_id"], self.database_path)
        yes_query = FakeQuery(f"followup:{second_followup['followup_id']}:yes")
        yes_update = SimpleNamespace(
            callback_query=yes_query,
            effective_user=SimpleNamespace(id=user_id),
        )
        await handle_followup_response(yes_update, context)
        self.assertEqual(
            get_followup(second_followup["followup_id"], self.database_path)[
                "response"
            ],
            "yes_applied",
        )

    async def test_followup_delivery_has_required_text_and_buttons(self) -> None:
        record_sent_job(11, "job-python", self.database_path)
        followup = save_job_for_followup(
            11, "job-python", self.database_path
        )
        bot = FakeBot()
        application = SimpleNamespace(bot=bot, bot_data={})

        await send_followup(application, followup["followup_id"], self.database_path)

        bot.send_message.assert_awaited_once()
        message = bot.send_message.await_args.kwargs
        self.assertEqual(message["text"], "Apply chesara?")
        button_labels = {
            button.text
            for row in message["reply_markup"].inline_keyboard
            for button in row
        }
        self.assertEqual(button_labels, {"Yes, applied", "Not yet"})
        self.assertEqual(
            get_followup(followup["followup_id"], self.database_path)["status"],
            "sent",
        )

    async def test_real_scheduler_uses_india_timezone_at_seven_am(self) -> None:
        application = SimpleNamespace(bot_data={"database_path": self.database_path})

        await start_scheduler(application)
        scheduler = application.bot_data["scheduler"]
        daily_job = scheduler.get_job("daily-job-recommendations")
        self.assertEqual(daily_job.trigger.timezone.key, "Asia/Kolkata")
        self.assertEqual(str(daily_job.trigger.fields[5]), "7")
        weekly_job = scheduler.get_job("weekly-job-summary")
        self.assertEqual(weekly_job.trigger.timezone.key, "Asia/Kolkata")
        fields = {field.name: str(field) for field in weekly_job.trigger.fields}
        self.assertEqual(fields["day_of_week"], "sun")
        self.assertEqual(fields["hour"], "19")
        await stop_scheduler(application)

    async def test_weekly_summary_counts_and_excludes_applied_jobs(self) -> None:
        india = ZoneInfo("Asia/Kolkata")
        week_start = datetime(2026, 12, 21, 0, tzinfo=india)
        now = datetime(2026, 12, 27, 19, tzinfo=india)
        applied_job = {
            "job_id": "job-applied",
            "title": "Applied Python role",
            "company": "Verified Co",
            "location": "Pune",
            "description": "Python role",
            "tags": ["Python"],
            "url": "https://jobs.example/applied",
            "salary_range": "INR 50,000 - INR 90,000",
            "application_deadline": "2026-12-30",
        }
        open_job = {
            **applied_job,
            "job_id": "job-open",
            "title": "Open Python role",
            "url": "https://jobs.example/open",
        }
        applied_sent = week_start + timedelta(days=1)
        record_sent_job(
            11,
            applied_job["job_id"],
            self.database_path,
            job_data=applied_job,
            position=0,
            sent_at=applied_sent,
        )
        record_sent_job(
            11,
            open_job["job_id"],
            self.database_path,
            job_data=open_job,
            position=0,
            sent_at=week_start + timedelta(days=5),
        )
        followup = save_job_for_followup(
            11, applied_job["job_id"], self.database_path, now=applied_sent
        )
        self.assertTrue(
            mark_followup_sent(
                followup["followup_id"],
                self.database_path,
                sent_at=applied_sent + timedelta(days=2),
            )
        )
        self.assertTrue(
            record_followup_response(
                followup["followup_id"],
                11,
                "yes_applied",
                self.database_path,
                responded_at=applied_sent + timedelta(days=3),
            )
        )

        summary = get_weekly_job_summary(
            11, week_start, now, self.database_path
        )
        self.assertEqual(summary["saved_count"], 1)
        self.assertEqual(summary["applied_count"], 1)
        self.assertEqual([job["job_id"] for job in summary["jobs"]], ["job-open"])

        bot = FakeBot()
        application = SimpleNamespace(
            bot=bot, bot_data={"database_path": self.database_path}
        )
        result = await run_weekly_summaries(
            application,
            database_path=self.database_path,
            user_ids=[11, 22],
            now=now,
        )
        self.assertEqual(result["sent"], 2)
        sent = {
            call.kwargs["chat_id"]: call.kwargs["text"]
            for call in bot.send_message.await_args_list
        }
        self.assertIn("Jobs saved: 1 | Jobs applied to: 1", sent[11])
        self.assertIn("Open Python role", sent[11])
        self.assertIn("Salary range: INR 50,000 - INR 90,000", sent[11])
        self.assertNotIn("Applied Python role", sent[11])
        self.assertIn("Jobs saved: 0 | Jobs applied to: 0", sent[22])

    async def test_local_test_mode_isolated_from_external_services(self) -> None:
        with (
            patch("job_tools.httpx.AsyncClient", side_effect=AssertionError("network")),
            patch("gemini_agent._generate", new=AsyncMock(side_effect=AssertionError("Gemini"))),
            patch("google.genai.Client", side_effect=AssertionError("Gemini client")),
            patch("job_tools._fetch_adzuna_jobs", new=AsyncMock(side_effect=AssertionError("Adzuna"))),
            patch("job_tools._fetch_remotive_jobs", new=AsyncMock(side_effect=AssertionError("Remotive"))),
        ):
            result = await run_local_test_mode()

        self.assertEqual(result["initial_jobs"], 2)
        self.assertEqual(result["repeat_jobs"], 0)
        self.assertEqual(result["followups"], 2)
        self.assertEqual(result["responses_recorded"], 1)
        self.assertEqual(result["duplicate_jobs"], 0)
        self.assertTrue(result["personalized"])


if __name__ == "__main__":
    unittest.main()
