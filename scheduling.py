import logging
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from telegram import InlineKeyboardButton, InlineKeyboardMarkup

from database import (
    DATABASE_PATH,
    get_followup,
    get_pending_followups,
    get_registered_user_ids,
    get_sent_job_ids,
    get_weekly_job_summary,
    mark_followup_sent,
    record_sent_job,
)
from gemini_agent import (
    GeminiAnswer,
    _render_recommendations,
    _saved_skills,
    answer_user,
)


logger = logging.getLogger(__name__)
INDIA_TIMEZONE = ZoneInfo("Asia/Kolkata")
DAILY_PROMPT = "Find new jobs that match my saved profile."
FOLLOWUP_TEXT = "Apply chesara?"


def build_save_keyboard(job_ids: list[str]) -> InlineKeyboardMarkup | None:
    buttons: list[list[InlineKeyboardButton]] = []
    for index, job_id in enumerate(job_ids[:5], start=1):
        callback_data = f"savejob:{job_id}"
        if len(callback_data.encode("utf-8")) <= 64:
            buttons.append(
                [InlineKeyboardButton(f"Save job {index}", callback_data=callback_data)]
            )
    return InlineKeyboardMarkup(buttons) if buttons else None


def build_followup_keyboard(followup_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [[
            InlineKeyboardButton(
                "Yes, applied", callback_data=f"followup:{followup_id}:yes"
            ),
            InlineKeyboardButton(
                "Not yet", callback_data=f"followup:{followup_id}:not_yet"
            ),
        ]]
    )


class GeminiRecommendationAgent:
    def __init__(self, application, database_path: str | Path = DATABASE_PATH):
        self.application = application
        self.database_path = database_path

    async def recommend(self, user_id: int) -> GeminiAnswer:
        bot_data = self.application.bot_data
        client = bot_data.get("gemini_client")
        if client is None:
            raise RuntimeError("Gemini client is unavailable.")
        return await answer_user(
            client,
            bot_data["gemini_model"],
            user_id,
            DAILY_PROMPT,
            env_values=bot_data["job_provider_values"],
            database_path=self.database_path,
        )


async def run_daily_recommendations(
    application,
    *,
    agent=None,
    database_path: str | Path | None = None,
    user_ids: list[int] | None = None,
) -> dict[str, int]:
    path = database_path or application.bot_data.get("database_path", DATABASE_PATH)
    registered_users = (
        user_ids if user_ids is not None else get_registered_user_ids(path)
    )
    recommendation_agent = agent or GeminiRecommendationAgent(application, path)
    totals = {"users": len(registered_users), "sent": 0, "jobs": 0, "errors": 0}
    logger.info(
        "Daily recommendation run started users=%d timezone=Asia/Kolkata",
        len(registered_users),
    )

    for slot, user_id in enumerate(registered_users, start=1):
        answer: GeminiAnswer | None = None
        try:
            answer = await recommendation_agent.recommend(user_id)
            raw_ids = answer.searched_job_ids[:5]
            job_ids = list(dict.fromkeys(raw_ids))
            previously_sent = get_sent_job_ids(user_id, path)
            duplicate_count = sum(job_id in previously_sent for job_id in job_ids)
            if duplicate_count:
                logger.warning(
                    "Daily recommendation user=%d/%d status=duplicate_blocked "
                    "retrieved=%d duplicate_prevented=%d matching=%d verified=%d "
                    "errors=0",
                    slot,
                    len(registered_users),
                    len(raw_ids),
                    duplicate_count,
                    len(job_ids),
                    0,
                )
                continue

            reply_markup = build_save_keyboard(job_ids)
            if reply_markup is None:
                await application.bot.send_message(
                    chat_id=user_id, text=answer.text[:4000]
                )
            else:
                await application.bot.send_message(
                    chat_id=user_id,
                    text=answer.text[:4000],
                    reply_markup=reply_markup,
                )
            job_details = {
                job.get("job_id"): job
                for job in answer.recommended_jobs
                if isinstance(job.get("job_id"), str)
            }
            for position, job_id in enumerate(job_ids):
                record_sent_job(
                    user_id,
                    job_id,
                    path,
                    job_data=job_details.get(job_id),
                    position=position,
                )
            totals["sent"] += 1
            totals["jobs"] += len(job_ids)
            logger.info(
                "Daily recommendation user=%d/%d status=sent retrieved=%d "
                "duplicate_prevented=0 matching=%d verified=%d errors=0",
                slot,
                len(registered_users),
                len(raw_ids),
                len(job_ids),
                len(job_ids),
            )
        except Exception as exc:
            totals["errors"] += 1
            logger.warning(
                "Daily recommendation user=%d/%d status=error retrieved=%d "
                "duplicate_prevented=0 matching=%d verified=0 errors=1 "
                "error_type=%s",
                slot,
                len(registered_users),
                len(answer.searched_job_ids) if answer else 0,
                len(answer.searched_job_ids) if answer else 0,
                type(exc).__name__,
            )

    logger.info(
        "Daily recommendation run complete users=%d processed=%d jobs=%d errors=%d",
        totals["users"],
        totals["sent"],
        totals["jobs"],
        totals["errors"],
    )
    return totals


def _weekly_window(now: datetime | None = None) -> tuple[datetime, datetime]:
    current_time = now or datetime.now(timezone.utc)
    if current_time.tzinfo is None:
        raise ValueError("Weekly summary timestamps must be timezone-aware.")
    current = current_time.astimezone(INDIA_TIMEZONE)
    monday = current.date() - timedelta(days=current.weekday())
    start = datetime.combine(monday, time.min, tzinfo=INDIA_TIMEZONE)
    return start, current


async def run_weekly_summaries(
    application,
    *,
    database_path: str | Path | None = None,
    user_ids: list[int] | None = None,
    now: datetime | None = None,
) -> dict[str, int]:
    path = database_path or application.bot_data.get("database_path", DATABASE_PATH)
    registered_users = (
        user_ids if user_ids is not None else get_registered_user_ids(path)
    )
    week_start, week_end = _weekly_window(now)
    totals = {"users": len(registered_users), "sent": 0, "errors": 0}
    logger.info(
        "Weekly summary run started users=%d timezone=Asia/Kolkata",
        len(registered_users),
    )
    for slot, user_id in enumerate(registered_users, start=1):
        try:
            summary = get_weekly_job_summary(
                user_id,
                week_start,
                week_end,
                path,
            )
            jobs = summary["jobs"][:3]
            counts = (
                f"Jobs saved: {summary['saved_count']} | "
                f"Jobs applied to: {summary['applied_count']}"
            )
            if jobs:
                details = _render_recommendations(
                    jobs,
                    _saved_skills(user_id, path),
                )
                text = (
                    "Your weekly summary\n"
                    f"{counts}\n"
                    "Top jobs this week not yet marked as applied:\n"
                    f"{details}"
                )
            else:
                text = (
                    "Your weekly summary\n"
                    f"{counts}\n"
                    "No job details are available for jobs still awaiting an "
                    "application update this week."
                )
            await application.bot.send_message(
                chat_id=user_id,
                text=text[:4000],
            )
            totals["sent"] += 1
            logger.info(
                "Weekly summary user=%d/%d status=sent saved_jobs=%d "
                "applied_jobs=%d top_jobs=%d errors=0",
                slot,
                len(registered_users),
                summary["saved_count"],
                summary["applied_count"],
                len(jobs),
            )
        except Exception as exc:
            totals["errors"] += 1
            logger.warning(
                "Weekly summary user=%d/%d status=error saved_jobs=0 "
                "applied_jobs=0 top_jobs=0 errors=1 error_type=%s",
                slot,
                len(registered_users),
                type(exc).__name__,
            )
    logger.info(
        "Weekly summary run complete users=%d processed=%d errors=%d",
        totals["users"],
        totals["sent"],
        totals["errors"],
    )
    return totals


def schedule_followup_job(
    scheduler,
    application,
    followup_id: int,
    due_at: str | datetime,
    database_path: str | Path = DATABASE_PATH,
) -> None:
    run_at = datetime.fromisoformat(due_at) if isinstance(due_at, str) else due_at
    if run_at.tzinfo is None:
        run_at = run_at.replace(tzinfo=timezone.utc)
    scheduler.add_job(
        send_followup,
        trigger="date",
        run_date=run_at,
        args=[application, followup_id, database_path],
        id=f"job-followup-{followup_id}",
        replace_existing=True,
        misfire_grace_time=None,
    )


async def send_followup(
    application,
    followup_id: int,
    database_path: str | Path = DATABASE_PATH,
) -> None:
    followup = get_followup(followup_id, database_path)
    if followup is None or followup["status"] != "pending":
        return
    try:
        await application.bot.send_message(
            chat_id=followup["user_id"],
            text=FOLLOWUP_TEXT,
            reply_markup=build_followup_keyboard(followup_id),
        )
        clock = application.bot_data.get("clock")
        sent_at = clock() if callable(clock) else datetime.now(timezone.utc)
        if mark_followup_sent(followup_id, database_path, sent_at):
            logger.info("Follow-up status=sent jobs=1 errors=0")
    except Exception as exc:
        logger.warning(
            "Follow-up status=error jobs=0 errors=1 error_type=%s",
            type(exc).__name__,
        )
        scheduler = application.bot_data.get("scheduler")
        if scheduler is not None:
            retry_at = datetime.now(timezone.utc) + timedelta(minutes=15)
            schedule_followup_job(
                scheduler, application, followup_id, retry_at, database_path
            )


async def run_scheduled_daily_recommendations(application) -> None:
    path = application.bot_data.get("database_path", DATABASE_PATH)
    await run_daily_recommendations(application, database_path=path)


async def run_scheduled_weekly_summaries(application) -> None:
    path = application.bot_data.get("database_path", DATABASE_PATH)
    await run_weekly_summaries(application, database_path=path)


async def start_scheduler(application) -> None:
    scheduler = AsyncIOScheduler(timezone=INDIA_TIMEZONE)
    application.bot_data["scheduler"] = scheduler
    scheduler.add_job(
        run_scheduled_daily_recommendations,
        trigger=CronTrigger(hour=7, minute=0, timezone=INDIA_TIMEZONE),
        args=[application],
        id="daily-job-recommendations",
        replace_existing=True,
        coalesce=True,
        max_instances=1,
        misfire_grace_time=3600,
    )
    scheduler.add_job(
        run_scheduled_weekly_summaries,
        trigger=CronTrigger(
            day_of_week="sun",
            hour=19,
            minute=0,
            timezone=INDIA_TIMEZONE,
        ),
        args=[application],
        id="weekly-job-summary",
        replace_existing=True,
        coalesce=True,
        max_instances=1,
        misfire_grace_time=3600,
    )
    pending = get_pending_followups(
        application.bot_data.get("database_path", DATABASE_PATH)
    )
    for followup in pending:
        schedule_followup_job(
            scheduler,
            application,
            followup["followup_id"],
            followup["due_at"],
            application.bot_data.get("database_path", DATABASE_PATH),
        )
    scheduler.start()
    logger.info(
        "Scheduler started daily_at=07:00 timezone=Asia/Kolkata pending_followups=%d",
        len(pending),
    )


async def stop_scheduler(application) -> None:
    scheduler = application.bot_data.get("scheduler")
    if scheduler is not None and scheduler.running:
        scheduler.shutdown(wait=False)
