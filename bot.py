import asyncio
import logging
import sqlite3
from pathlib import Path

from dotenv import dotenv_values
from google import genai
from google.genai.errors import APIError
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.error import InvalidToken
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    ConversationHandler,
    MessageHandler,
    filters,
)

from database import (
    DATABASE_PATH,
    initialize_database,
    record_followup_response,
    record_sent_job,
    save_job_for_followup,
    save_profile_answer,
)
from gemini_agent import answer_user
from resume_parser import (
    MAX_RESUME_SIZE_BYTES,
    extract_resume_skills,
    extract_resume_text,
)
from scheduling import (
    build_save_keyboard,
    schedule_followup_job,
    start_scheduler,
    stop_scheduler,
)


SKILLS, CITY, REMOTE, JOB_TYPE = range(4)
ENV_PATH = Path(__file__).with_name(".env")
logger = logging.getLogger(__name__)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    del context
    if update.message is None:
        return ConversationHandler.END
    await update.message.reply_text("What skills do you have?")
    return SKILLS


async def receive_skills(update: Update, _context: ContextTypes.DEFAULT_TYPE) -> int:
    if update.message is None or update.effective_user is None:
        return ConversationHandler.END
    skills = (update.message.text or "").strip()
    if not skills:
        await update.message.reply_text("Please enter your skills.")
        return SKILLS
    save_profile_answer(update.effective_user.id, "skills", skills)
    await update.message.reply_text("Which city are you based in?")
    return CITY


async def receive_city(update: Update, _context: ContextTypes.DEFAULT_TYPE) -> int:
    if update.message is None or update.effective_user is None:
        return ConversationHandler.END
    city = (update.message.text or "").strip()
    if not city:
        await update.message.reply_text("Please enter your city.")
        return CITY
    save_profile_answer(update.effective_user.id, "city", city)
    keyboard = InlineKeyboardMarkup(
        [[
            InlineKeyboardButton("Yes", callback_data="remote:yes"),
            InlineKeyboardButton("No", callback_data="remote:no"),
        ]]
    )
    await update.message.reply_text("Are remote jobs okay?", reply_markup=keyboard)
    return REMOTE


async def receive_remote_choice(
    update: Update, _context: ContextTypes.DEFAULT_TYPE
) -> int:
    query = update.callback_query
    if query is None or update.effective_user is None:
        return ConversationHandler.END
    await query.answer()
    choice = query.data
    if choice not in {"remote:yes", "remote:no"}:
        return REMOTE
    save_profile_answer(update.effective_user.id, "remote_ok", choice == "remote:yes")
    keyboard = InlineKeyboardMarkup(
        [[
            InlineKeyboardButton("Internship", callback_data="job:internship"),
            InlineKeyboardButton("Full-time", callback_data="job:full_time"),
        ]]
    )
    await query.message.reply_text(
        "Are you looking for an internship or full-time work?",
        reply_markup=keyboard,
    )
    return JOB_TYPE


async def receive_job_type_choice(
    update: Update, _context: ContextTypes.DEFAULT_TYPE
) -> int:
    query = update.callback_query
    if query is None or update.effective_user is None:
        return ConversationHandler.END
    await query.answer()
    choice = query.data
    if choice not in {"job:internship", "job:full_time"}:
        return JOB_TYPE
    job_type = choice.removeprefix("job:")
    save_profile_answer(update.effective_user.id, "job_type", job_type)
    await query.message.reply_text("Thanks! Your job preferences have been saved.")
    return ConversationHandler.END


async def handle_job_chat(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    if update.message is None or update.effective_user is None:
        return
    client = context.application.bot_data.get("gemini_client")
    if client is None:
        await update.message.reply_text(
            "Job search chat is unavailable because GEMINI_API_KEY is not configured in .env."
        )
        return
    try:
        answer = await answer_user(
            client,
            context.application.bot_data["gemini_model"],
            update.effective_user.id,
            update.message.text or "",
            env_values=context.application.bot_data["job_provider_values"],
        )
    except APIError as exc:
        logger.warning("Gemini API request failed: %s", type(exc).__name__)
        await update.message.reply_text(
            "Gemini is temporarily unavailable. Please try again shortly."
        )
        return
    except Exception as exc:
        logger.warning(
            "Unexpected Gemini request failure: %s", type(exc).__name__
        )
        await update.message.reply_text(
            "I couldn't process that request right now. Please try again."
        )
        return
    reply_markup = build_save_keyboard(answer.searched_job_ids)
    if reply_markup is None:
        await update.message.reply_text(answer.text[:4000])
    else:
        await update.message.reply_text(
            answer.text[:4000], reply_markup=reply_markup
        )
    job_details = {
        job.get("job_id"): job
        for job in answer.recommended_jobs
        if isinstance(job.get("job_id"), str)
    }
    database_path = context.application.bot_data.get("database_path", DATABASE_PATH)
    for position, job_id in enumerate(answer.searched_job_ids):
        try:
            record_sent_job(
                update.effective_user.id,
                job_id,
                database_path,
                job_data=job_details.get(job_id),
                position=position,
            )
        except sqlite3.Error as exc:
            logger.warning(
                "Could not mark a delivered job as sent: %s", type(exc).__name__
            )


async def handle_save_job(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    query = update.callback_query
    user = update.effective_user
    if query is None or user is None:
        return
    job_id = (query.data or "").removeprefix("savejob:")
    if not job_id or job_id == query.data:
        await query.answer("That save action is not valid.", show_alert=True)
        return
    database_path = context.application.bot_data.get("database_path", DATABASE_PATH)
    try:
        followup = save_job_for_followup(user.id, job_id, database_path)
    except sqlite3.Error as exc:
        logger.warning("Job save failed error_type=%s", type(exc).__name__)
        await query.answer("I couldn't save that job right now.", show_alert=True)
        return
    if followup is None:
        await query.answer(
            "That job wasn't sent to this account and cannot be saved.",
            show_alert=True,
        )
        return

    if followup["status"] == "pending":
        scheduler = context.application.bot_data.get("scheduler")
        if scheduler is not None:
            try:
                schedule_followup_job(
                    scheduler,
                    context.application,
                    followup["followup_id"],
                    followup["due_at"],
                    database_path,
                )
            except Exception as exc:
                logger.warning(
                    "Follow-up scheduling failed error_type=%s", type(exc).__name__
                )
                await query.answer(
                    "The job was saved, but its reminder could not be scheduled.",
                    show_alert=True,
                )
                return
    await query.answer("Saved. I'll check in after two days.")


async def handle_followup_response(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    query = update.callback_query
    user = update.effective_user
    if query is None or user is None:
        return
    parts = (query.data or "").split(":")
    if len(parts) != 3 or parts[0] != "followup":
        await query.answer("That response is not valid.", show_alert=True)
        return
    try:
        followup_id = int(parts[1])
    except ValueError:
        await query.answer("That response is not valid.", show_alert=True)
        return
    response = {"yes": "yes_applied", "not_yet": "not_yet"}.get(parts[2])
    if response is None:
        await query.answer("That response is not valid.", show_alert=True)
        return
    database_path = context.application.bot_data.get("database_path", DATABASE_PATH)
    try:
        recorded = record_followup_response(
            followup_id,
            user.id,
            response,
            database_path,
        )
    except sqlite3.Error as exc:
        logger.warning("Follow-up response failed error_type=%s", type(exc).__name__)
        await query.answer("I couldn't record your response.", show_alert=True)
        return
    if recorded:
        logger.info("Follow-up response status=recorded errors=0")
        await query.answer("Response saved.")
    else:
        await query.answer(
            "This follow-up is unavailable or has already been answered.",
            show_alert=True,
        )


async def handle_unsupported_message(
    update: Update, _context: ContextTypes.DEFAULT_TYPE
) -> None:
    message = update.effective_message
    if message is not None:
        await message.reply_text(
            "I can help with text messages. Please send your request as text."
        )


async def handle_resume_document(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    message = update.message
    user = update.effective_user
    document = message.document if message is not None else None
    if message is None or user is None or document is None:
        return
    filename = (document.file_name or "").casefold()
    if document.mime_type != "application/pdf" and not filename.endswith(".pdf"):
        await message.reply_text("Please upload your resume as a PDF.")
        return
    if document.file_size is not None and document.file_size > MAX_RESUME_SIZE_BYTES:
        await message.reply_text(
            "That PDF is too large. Please upload a PDF smaller than 10 MB."
        )
        return
    try:
        telegram_file = await context.bot.get_file(document.file_id)
        pdf_data = bytes(await telegram_file.download_as_bytearray())
        resume_text = extract_resume_text(pdf_data)
        skills = extract_resume_skills(resume_text)
    except ValueError as exc:
        logger.info("Resume PDF rejected error_type=%s", type(exc).__name__)
        await message.reply_text(
            "I couldn't read that PDF. Please send a text-based, unencrypted PDF "
            "smaller than 10 MB."
        )
        return
    except Exception as exc:
        logger.warning("Resume PDF processing failed error_type=%s", type(exc).__name__)
        await message.reply_text(
            "I couldn't process that PDF right now. Please try again."
        )
        return
    if not skills:
        await message.reply_text(
            "I couldn't identify supported skills in that PDF. You can enter your "
            "skills as text instead."
        )
        return
    if context.user_data is None:
        await message.reply_text("Please try uploading your PDF again.")
        return
    context.user_data["pending_resume_skills"] = skills
    keyboard = InlineKeyboardMarkup(
        [[
            InlineKeyboardButton("Yes, save", callback_data="resume:confirm"),
            InlineKeyboardButton("No, cancel", callback_data="resume:cancel"),
        ]]
    )
    skill_list = "\n".join(f"- {skill}" for skill in skills)
    await message.reply_text(
        f"I found these skills in your resume:\n{skill_list}\n\nIs this correct?",
        reply_markup=keyboard,
    )


async def handle_resume_confirmation(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    query = update.callback_query
    user = update.effective_user
    if query is None or user is None:
        return
    if query.data == "resume:cancel":
        if context.user_data is not None:
            context.user_data.pop("pending_resume_skills", None)
        await query.answer("Resume skills were not saved.")
        await query.edit_message_text("Resume skills were not saved.")
        return
    if query.data != "resume:confirm" or context.user_data is None:
        await query.answer("Upload a resume before confirming.", show_alert=True)
        return
    skills = context.user_data.get("pending_resume_skills")
    if (
        not isinstance(skills, list)
        or not skills
        or not all(isinstance(skill, str) for skill in skills)
    ):
        await query.answer("Upload a resume before confirming.", show_alert=True)
        return
    database_path = context.application.bot_data.get("database_path", DATABASE_PATH)
    try:
        save_profile_answer(
            user.id,
            "skills",
            ", ".join(skills),
            database_path,
        )
    except sqlite3.Error as exc:
        logger.warning("Resume skills save failed error_type=%s", type(exc).__name__)
        await query.answer("I couldn't save the skills right now.", show_alert=True)
        return
    context.user_data.pop("pending_resume_skills", None)
    await query.answer("Skills saved.")
    await query.edit_message_text("Your resume skills have been saved to your profile.")


def register_handlers(application: Application) -> None:
    onboarding = ConversationHandler(
        entry_points=[CommandHandler("start", start)],
        states={
            SKILLS: [MessageHandler(filters.TEXT & ~filters.COMMAND, receive_skills)],
            CITY: [MessageHandler(filters.TEXT & ~filters.COMMAND, receive_city)],
            REMOTE: [CallbackQueryHandler(receive_remote_choice, pattern=r"^remote:")],
            JOB_TYPE: [CallbackQueryHandler(receive_job_type_choice, pattern=r"^job:")],
        },
        fallbacks=[],
        allow_reentry=True,
    )
    application.add_handler(onboarding)
    application.add_handler(
        MessageHandler(filters.Document.ALL, handle_resume_document)
    )
    application.add_handler(MessageHandler(filters.TEXT, handle_job_chat))
    application.add_handler(
        MessageHandler(filters.ALL & ~filters.TEXT, handle_unsupported_message)
    )
    application.add_handler(
        CallbackQueryHandler(handle_save_job, pattern=r"^savejob:")
    )
    application.add_handler(
        CallbackQueryHandler(handle_followup_response, pattern=r"^followup:")
    )
    application.add_handler(
        CallbackQueryHandler(handle_resume_confirmation, pattern=r"^resume:")
    )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    values = dotenv_values(ENV_PATH, interpolate=False)
    test_mode = (values.get("TEST_MODE") or "false").strip().casefold()
    if test_mode not in {"true", "false"}:
        raise RuntimeError("TEST_MODE must be set to true or false.")
    if test_mode == "true":
        from local_test_mode import run_local_test_mode

        asyncio.run(run_local_test_mode())
        return

    token = values.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is missing from the .env file.")

    initialize_database()
    application = (
        Application.builder()
        .token(token)
        .post_init(start_scheduler)
        .post_stop(stop_scheduler)
        .build()
    )
    gemini_key = values.get("GEMINI_API_KEY")
    application.bot_data["gemini_client"] = (
        genai.Client(api_key=gemini_key) if gemini_key else None
    )
    application.bot_data["gemini_model"] = (
        values.get("GEMINI_MODEL") or "gemini-3.1-flash-lite"
    )
    application.bot_data["job_provider_values"] = {
        "ADZUNA_APP_ID": values.get("ADZUNA_APP_ID"),
        "ADZUNA_APP_KEY": values.get("ADZUNA_APP_KEY"),
        "DEMO_MODE": values.get("DEMO_MODE") or "false",
    }
    application.bot_data["database_path"] = DATABASE_PATH
    register_handlers(application)
    try:
        application.run_polling()
    except InvalidToken:
        raise RuntimeError(
            "Telegram rejected TELEGRAM_BOT_TOKEN. Check its value in the .env file."
        ) from None


if __name__ == "__main__":
    main()
