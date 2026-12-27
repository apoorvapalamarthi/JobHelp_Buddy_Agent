import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from google.genai import types
from telegram.ext import ConversationHandler, MessageHandler

from database import (
    get_sent_job_ids,
    get_user,
    initialize_database,
    record_sent_job,
    save_profile_answer,
)
from bot import (
    handle_job_chat,
    handle_resume_confirmation,
    handle_resume_document,
    handle_unsupported_message,
    register_handlers,
)
from gemini_agent import GeminiAnswer, answer_user


class FakeMessage:
    def __init__(self, text: str | None = None) -> None:
        self.text = text
        self.document = None
        self.replies: list[str] = []
        self.reply_markups = []

    async def reply_text(self, text: str, **kwargs) -> None:
        self.replies.append(text)
        self.reply_markups.append(kwargs.get("reply_markup"))


class FakeCallbackQuery:
    def __init__(self, data: str) -> None:
        self.data = data
        self.answers = []
        self.edited_text = None

    async def answer(self, text: str = "", show_alert: bool = False) -> None:
        self.answers.append((text, show_alert))

    async def edit_message_text(self, text: str) -> None:
        self.edited_text = text


class HandlerRegistry:
    def __init__(self) -> None:
        self.handlers = []

    def add_handler(self, handler) -> None:
        self.handlers.append(handler)


class BotRoutingTests(unittest.TestCase):
    def test_onboarding_precedes_chat_and_unsupported_handlers(self) -> None:
        registry = HandlerRegistry()

        register_handlers(registry)

        self.assertIsInstance(registry.handlers[0], ConversationHandler)
        self.assertIsInstance(registry.handlers[1], MessageHandler)
        self.assertIs(registry.handlers[1].callback, handle_resume_document)
        self.assertIsInstance(registry.handlers[2], MessageHandler)
        self.assertIs(registry.handlers[2].callback, handle_job_chat)
        self.assertIsInstance(registry.handlers[3], MessageHandler)
        self.assertIs(registry.handlers[3].callback, handle_unsupported_message)

    def test_subsequent_text_is_sent_to_gemini_with_user_id(self) -> None:
        message = FakeMessage("Find me Python jobs")
        update = SimpleNamespace(
            message=message,
            effective_user=SimpleNamespace(id=71),
        )
        context = SimpleNamespace(
            application=SimpleNamespace(
                bot_data={
                    "gemini_client": object(),
                    "gemini_model": "test-model",
                    "job_provider_values": {},
                }
            )
        )
        answer = GeminiAnswer("Here are results.", [])

        with patch("bot.answer_user", new=AsyncMock(return_value=answer)) as agent:
            asyncio.run(handle_job_chat(update, context))

        agent.assert_awaited_once()
        self.assertEqual(agent.await_args.args[2:4], (71, "Find me Python jobs"))
        self.assertEqual(message.replies, ["Here are results."])

    def test_resume_skills_are_shown_and_saved_only_after_confirmation(self) -> None:
        class FakeTelegramFile:
            async def download_as_bytearray(self) -> bytearray:
                return bytearray(b"local PDF bytes")

        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "resume.db"
            initialize_database(db_path)
            user_id = 74
            message = FakeMessage()
            message.document = SimpleNamespace(
                file_id="document-id",
                file_name="resume.pdf",
                file_size=100,
                mime_type="application/pdf",
            )
            telegram_bot = SimpleNamespace(
                get_file=AsyncMock(return_value=FakeTelegramFile())
            )
            context = SimpleNamespace(
                bot=telegram_bot,
                user_data={},
                application=SimpleNamespace(bot_data={"database_path": db_path}),
            )
            update = SimpleNamespace(
                message=message,
                effective_user=SimpleNamespace(id=user_id),
            )

            with patch(
                "bot.extract_resume_text",
                return_value="Skills: Python, SQL, React",
            ):
                asyncio.run(handle_resume_document(update, context))

            self.assertIn("Python", message.replies[0])
            self.assertIn("SQL", message.replies[0])
            self.assertIn("React", message.replies[0])
            self.assertIn("Is this correct?", message.replies[0])
            self.assertIsNone(get_user(user_id, db_path))
            self.assertEqual(
                message.reply_markups[0].inline_keyboard[0][0].callback_data,
                "resume:confirm",
            )

            query = FakeCallbackQuery("resume:confirm")
            confirmation = SimpleNamespace(
                callback_query=query,
                effective_user=SimpleNamespace(id=user_id),
            )
            asyncio.run(handle_resume_confirmation(confirmation, context))

            self.assertEqual(get_user(user_id, db_path)["skills"], "Python, SQL, React")
            self.assertEqual(query.edited_text, "Your resume skills have been saved to your profile.")
            self.assertNotIn("pending_resume_skills", context.user_data)

    def test_cancelled_resume_skills_are_not_saved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "resume-cancel.db"
            initialize_database(db_path)
            context = SimpleNamespace(
                user_data={"pending_resume_skills": ["Python"]},
                application=SimpleNamespace(bot_data={"database_path": db_path}),
            )
            query = FakeCallbackQuery("resume:cancel")
            update = SimpleNamespace(
                callback_query=query,
                effective_user=SimpleNamespace(id=75),
            )

            asyncio.run(handle_resume_confirmation(update, context))

            self.assertIsNone(get_user(75, db_path))
            self.assertNotIn("pending_resume_skills", context.user_data)

    def test_search_to_telegram_renders_and_records_verified_recommendations(self) -> None:
        user_id = 73
        job = {
            "job_id": "adzuna:verified-1",
            "title": "Python Developer",
            "company": "Verified Company",
            "location": "Pune",
            "description": "Python development role",
            "url": "https://jobs.example/verified-1",
            "source": "Adzuna",
        }
        search_call = types.Content(
            role="model",
            parts=[
                types.Part.from_function_call(
                    name="search_jobs",
                    args={
                        "keywords": "Python",
                        "location": "Pune",
                        "remote_only": True,
                    },
                )
            ],
        )
        final_response = types.Content(
            role="model",
            parts=[
                types.Part.from_text(
                    text=json.dumps({
                        "recommendations": [
                            {
                                "job_id": job["job_id"],
                                "company": "Invented Company",
                                "url": "https://invented.example/job",
                            }
                        ]
                    })
                )
            ],
        )
        message = FakeMessage("Find Python jobs in Pune")
        update = SimpleNamespace(
            message=message,
            effective_user=SimpleNamespace(id=user_id),
        )
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "workflow.db"
            initialize_database(db_path)
            save_profile_answer(user_id, "skills", "Python", db_path)
            save_profile_answer(user_id, "remote_ok", True, db_path)
            context = SimpleNamespace(
                application=SimpleNamespace(
                    bot_data={
                        "gemini_client": object(),
                        "gemini_model": "test-model",
                        "job_provider_values": {},
                    }
                )
            )

            async def answer_with_test_database(
                client,
                model,
                requested_user_id,
                user_message,
                *,
                env_values,
            ):
                return await answer_user(
                    client,
                    model,
                    requested_user_id,
                    user_message,
                    env_values=env_values,
                    database_path=db_path,
                )

            with (
                patch(
                    "gemini_agent._generate",
                    side_effect=[
                        SimpleNamespace(candidates=[SimpleNamespace(content=search_call)]),
                        SimpleNamespace(candidates=[SimpleNamespace(content=final_response)]),
                    ],
                ) as generate,
                patch(
                    "gemini_agent.dispatch_tool",
                    new=AsyncMock(
                        return_value={"ok": True, "jobs": [job], "count": 1}
                    ),
                ) as dispatch,
                patch(
                    "bot.answer_user",
                    side_effect=answer_with_test_database,
                ),
                patch(
                    "bot.record_sent_job",
                    side_effect=lambda sent_user, job_id, *_args, **kwargs: record_sent_job(
                        sent_user,
                        job_id,
                        db_path,
                        **kwargs,
                    ),
                ),
                self.assertLogs("gemini_agent", level="INFO") as diagnostics,
            ):
                asyncio.run(handle_job_chat(update, context))

            self.assertIn("Python Developer", message.replies[0])
            self.assertIn("Verified Company", message.replies[0])
            self.assertIn(job["url"], message.replies[0])
            self.assertIn("Matched saved skills: Python.", message.replies[0])
            self.assertIn("Salary range: Not mentioned", message.replies[0])
            self.assertIn("Last date to apply: Not mentioned", message.replies[0])
            self.assertEqual(
                message.reply_markups[0].inline_keyboard[0][0].callback_data,
                f"savejob:{job['job_id']}",
            )
            self.assertNotIn("Invented Company", message.replies[0])
            self.assertNotIn("invented.example", message.replies[0])
            self.assertEqual(get_sent_job_ids(user_id, db_path), {job["job_id"]})
            self.assertFalse(dispatch.await_args.args[1]["remote_only"])
            follow_up_contents = generate.await_args_list[1].args[2]
            function_responses = [
                part.function_response.response
                for content in follow_up_contents
                for part in content.parts or []
                if part.function_response is not None
            ]
            self.assertTrue(
                any(
                    response.get("jobs", [{}])[0].get("job_id") == job["job_id"]
                    for response in function_responses
                )
            )
            diagnostic_output = "\n".join(diagnostics.output)
            self.assertIn("retrieved=1", diagnostic_output)
            self.assertIn("profile_matching_jobs=1", diagnostic_output)
            self.assertIn("Verified recommendations=1", diagnostic_output)
            self.assertNotIn("Verified Company", diagnostic_output)

    def test_unsupported_message_type_gets_a_helpful_reply(self) -> None:
        message = FakeMessage()
        update = SimpleNamespace(effective_message=message)

        asyncio.run(handle_unsupported_message(update, object()))

        self.assertIn("send your request as text", message.replies[0])

    def test_gemini_exception_details_are_not_written_to_logs(self) -> None:
        message = FakeMessage("hello")
        update = SimpleNamespace(
            message=message,
            effective_user=SimpleNamespace(id=72),
        )
        context = SimpleNamespace(
            application=SimpleNamespace(
                bot_data={
                    "gemini_client": object(),
                    "gemini_model": "test-model",
                    "job_provider_values": {},
                }
            )
        )

        with (
            patch(
                "bot.answer_user",
                new=AsyncMock(side_effect=RuntimeError("GEMINI_API_KEY=do-not-log")),
            ),
            self.assertLogs("bot", level="WARNING") as captured,
        ):
            asyncio.run(handle_job_chat(update, context))

        self.assertNotIn("do-not-log", "\n".join(captured.output))
        self.assertEqual(len(message.replies), 1)


if __name__ == "__main__":
    unittest.main()
