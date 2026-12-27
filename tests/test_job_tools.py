import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

from database import (
    get_preferences,
    initialize_database,
    record_sent_job,
    save_profile_answer,
)
from gemini_agent import _remote_only_for_request, answer_user
from job_tools import (
    FUNCTION_DECLARATIONS,
    _load_demo_jobs,
    _normalize_adzuna_job,
    _normalize_remotive_job,
    dispatch_tool,
    read_job_page,
    save_preference_tool,
    search_jobs,
)


class JobToolsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "tools.db"
        initialize_database(self.database_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_function_declarations_expose_exactly_three_tools(self) -> None:
        self.assertEqual(
            {tool["name"] for tool in FUNCTION_DECLARATIONS},
            {"search_jobs", "read_job_page", "save_preference"},
        )
        self.assertTrue(
            all(tool["parameters"]["type"] == "object" for tool in FUNCTION_DECLARATIONS)
        )

    def test_normalized_jobs_preserve_reported_salary_and_deadline_only(self) -> None:
        adzuna = _normalize_adzuna_job({
            "id": "salary-1",
            "title": "Python Developer",
            "redirect_url": "https://jobs.example/salary-1",
            "salary_min": 50000,
            "salary_max": 90000,
            "salary_currency": "INR",
            "salary_is_predicted": False,
            "application_deadline": "2026-12-31",
        })
        predicted = _normalize_adzuna_job({
            "id": "salary-2",
            "title": "Python Developer",
            "redirect_url": "https://jobs.example/salary-2",
            "salary_min": 50000,
            "salary_max": 90000,
            "salary_is_predicted": True,
        })
        remotive = _normalize_remotive_job({
            "id": "salary-3",
            "title": "Data Analyst",
            "url": "https://remotive.com/jobs/salary-3",
            "salary": "USD 70,000 - USD 90,000",
            "deadline": "2026-11-30",
        })

        self.assertEqual(adzuna["salary_range"], "₹50,000 - ₹90,000")
        self.assertEqual(adzuna["application_deadline"], "2026-12-31")
        self.assertIsNone(predicted["salary_range"])
        self.assertIsNone(predicted["application_deadline"])
        self.assertEqual(remotive["salary_range"], "USD 70,000 - USD 90,000")
        self.assertEqual(remotive["application_deadline"], "2026-11-30")

    def test_save_preference_normalizes_and_persists_per_user(self) -> None:
        result = save_preference_tool(
            41,
            {"key": "remote_only", "value": "Remote only"},
            self.database_path,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(get_preferences(41, self.database_path), {"remote_only": "true"})
        self.assertEqual(get_preferences(42, self.database_path), {})

    def test_remote_only_requires_an_explicit_request_or_saved_preference(self) -> None:
        self.assertFalse(
            _remote_only_for_request("Find Python jobs in India", {})
        )
        self.assertTrue(
            _remote_only_for_request("Find remote Python jobs", {})
        )
        self.assertFalse(
            _remote_only_for_request(
                "Find Python jobs; remote jobs are okay",
                {},
            )
        )
        self.assertTrue(
            _remote_only_for_request(
                "Find Python jobs",
                {"remote_only": "true"},
            )
        )
        self.assertFalse(
            _remote_only_for_request(
                "Find onsite Python jobs",
                {"remote_only": "true"},
            )
        )

    def test_tool_error_logs_do_not_include_exception_details(self) -> None:
        secret = "ADZUNA_APP_KEY=do-not-log"
        with (
            patch(
                "job_tools.search_jobs",
                new=AsyncMock(side_effect=RuntimeError(secret)),
            ),
            self.assertLogs("job_tools", level="WARNING") as captured,
        ):
            result = asyncio.run(
                dispatch_tool(
                    "search_jobs",
                    {},
                    user_id=45,
                    env_values={"ADZUNA_APP_KEY": "do-not-log"},
                    database_path=self.database_path,
                )
            )

        self.assertFalse(result["ok"])
        self.assertNotIn(secret, "\n".join(captured.output))
        self.assertNotIn("do-not-log", "\n".join(captured.output))

    def test_search_omits_jobs_already_sent_to_the_same_user(self) -> None:
        save_profile_answer(41, "skills", "Python", self.database_path)
        save_profile_answer(41, "city", "Pune", self.database_path)
        save_profile_answer(41, "remote_ok", True, self.database_path)
        save_profile_answer(41, "job_type", "full_time", self.database_path)
        remotive_calls = 0

        def responder(request: httpx.Request) -> httpx.Response:
            nonlocal remotive_calls
            if request.url.host == "api.adzuna.com":
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "id": "adz-1",
                                "title": "Python Developer",
                                "redirect_url": "https://jobs.example/jobs/adz-1",
                                "company": {"display_name": "Example"},
                                "location": {"display_name": "Pune"},
                                "contract_time": "full_time",
                                "description": "Remote fresher Python role",
                            }
                        ]
                    },
                )
            remotive_calls += 1
            return httpx.Response(
                200,
                json={
                    "jobs": [
                        {
                            "id": 202,
                            "title": "Junior Python Developer",
                            "url": "https://remotive.com/remote-jobs/software/202",
                            "company_name": "Remote Example",
                            "candidate_required_location": "India",
                            "job_type": "full_time",
                            "tags": ["Python"],
                            "description": "Remote entry-level role",
                        }
                    ]
                },
            )

        async def run_searches() -> tuple[dict, dict]:
            transport = httpx.MockTransport(responder)
            first = await search_jobs(
                41,
                {},
                env_values={"ADZUNA_APP_ID": "test", "ADZUNA_APP_KEY": "test"},
                database_path=self.database_path,
                transport=transport,
            )
            second = await search_jobs(
                41,
                {},
                env_values={"ADZUNA_APP_ID": "test", "ADZUNA_APP_KEY": "test"},
                database_path=self.database_path,
                transport=transport,
            )
            return first, second

        first, second = asyncio.run(run_searches())
        self.assertTrue(first["ok"])
        self.assertEqual(first["count"], 2)
        self.assertEqual(second["count"], 2)
        for job in first["jobs"]:
            record_sent_job(41, job["job_id"], self.database_path)
        third = asyncio.run(
            search_jobs(
                41,
                {},
                env_values={"ADZUNA_APP_ID": "test", "ADZUNA_APP_KEY": "test"},
                database_path=self.database_path,
                transport=httpx.MockTransport(responder),
            )
        )
        self.assertEqual(third["count"], 0)
        self.assertEqual(remotive_calls, 1)

    def test_search_uses_saved_profile_and_logs_counts_without_profile_values(self) -> None:
        save_profile_answer(46, "skills", "Python", self.database_path)
        save_profile_answer(46, "city", "Pune", self.database_path)
        save_profile_answer(46, "remote_ok", True, self.database_path)
        adzuna_params: dict[str, str] = {}
        remotive_requests = 0

        def responder(request: httpx.Request) -> httpx.Response:
            nonlocal remotive_requests
            if request.url.host == "api.adzuna.com":
                adzuna_params.update(dict(request.url.params))
                return httpx.Response(200, json={"results": []})
            remotive_requests += 1
            return httpx.Response(200, json={"jobs": []})

        with self.assertLogs("job_tools", level="INFO") as captured:
            result = asyncio.run(
                search_jobs(
                    46,
                    {},
                    env_values={
                        "ADZUNA_APP_ID": "test",
                        "ADZUNA_APP_KEY": "test",
                        "DEMO_MODE": "false",
                    },
                    database_path=self.database_path,
                    transport=httpx.MockTransport(responder),
                )
            )

        self.assertTrue(result["ok"])
        self.assertEqual(adzuna_params["what"], "Python")
        self.assertEqual(adzuna_params["where"], "Pune")
        self.assertEqual(remotive_requests, 1)
        log_output = "\n".join(captured.output)
        self.assertIn("source=Adzuna retrieved=0 matching=0", log_output)
        self.assertIn(
            "source=Remotive retrieved=0 normalized=0 in_region=0",
            log_output,
        )
        self.assertIn("duplicates_removed=0 matching_jobs=0 returned=0", log_output)
        self.assertNotIn("Python", log_output)
        self.assertNotIn("Pune", log_output)

    def test_demo_mode_uses_sample_data_without_calling_job_apis(self) -> None:
        save_profile_answer(47, "skills", "SQL", self.database_path)
        save_profile_answer(47, "city", "Pune", self.database_path)
        save_profile_answer(47, "remote_ok", True, self.database_path)
        request_count = 0

        def responder(request: httpx.Request) -> httpx.Response:
            nonlocal request_count
            request_count += 1
            return httpx.Response(500)

        with (
            patch(
                "job_tools._fetch_adzuna_jobs",
                new=AsyncMock(side_effect=AssertionError("Adzuna must not be called")),
            ) as adzuna,
            patch(
                "job_tools._fetch_remotive_jobs",
                new=AsyncMock(side_effect=AssertionError("Remotive must not be called")),
            ) as remotive,
        ):
            result = asyncio.run(
                search_jobs(
                    47,
                    {},
                    env_values={"DEMO_MODE": "true"},
                    database_path=self.database_path,
                    transport=httpx.MockTransport(responder),
                )
            )

        self.assertTrue(result["ok"])
        self.assertTrue(result["demo_mode"])
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["jobs"][0]["job_id"], "demo:data-analyst")
        self.assertTrue(result["jobs"][0]["is_demo"])
        self.assertEqual(result["jobs"][0]["source"], "Demo sample")
        self.assertTrue(result["jobs"][0]["url"].startswith("https://example.com/"))
        self.assertIn("not real job openings", result["notice"])
        self.assertEqual(request_count, 0)
        adzuna.assert_not_awaited()
        remotive.assert_not_awaited()

    def test_demo_dataset_contains_only_marked_sample_roles(self) -> None:
        jobs = _load_demo_jobs()

        self.assertEqual(
            {job["title"] for job in jobs},
            {
                "Python Developer",
                "Full Stack Developer",
                "AI/ML Intern",
                "Data Analyst",
            },
        )
        for job in jobs:
            self.assertTrue(job["is_demo"])
            self.assertEqual(job["source"], "Demo sample")
            self.assertTrue(job["skills"])
            self.assertIn("Fictional", job["company"])
            self.assertTrue(job["url"].startswith("https://example.com/demo-application/"))

    def test_demo_sample_is_labeled_in_gemini_recommendation(self) -> None:
        from google.genai import types
        from types import SimpleNamespace

        save_profile_answer(48, "skills", "Python", self.database_path)
        sample_job_id = "demo:python-developer"
        function_call = types.Content(
            role="model",
            parts=[
                types.Part.from_function_call(
                    name="search_jobs",
                    args={"keywords": "Python", "location": "India"},
                )
            ],
        )
        final_response = types.Content(
            role="model",
            parts=[
                types.Part.from_text(
                    text=json.dumps({
                        "recommendations": [{"job_id": sample_job_id}]
                    })
                )
            ],
        )
        with (
            patch(
                "gemini_agent._generate",
                side_effect=[
                    SimpleNamespace(candidates=[SimpleNamespace(content=function_call)]),
                    SimpleNamespace(candidates=[SimpleNamespace(content=final_response)]),
                ],
            ),
            patch(
                "job_tools._fetch_adzuna_jobs",
                new=AsyncMock(side_effect=AssertionError("Adzuna must not be called")),
            ) as adzuna,
            patch(
                "job_tools._fetch_remotive_jobs",
                new=AsyncMock(side_effect=AssertionError("Remotive must not be called")),
            ) as remotive,
        ):
            answer = asyncio.run(
                answer_user(
                    object(),
                    "test-model",
                    48,
                    "Find Python jobs",
                    env_values={"DEMO_MODE": "true"},
                    database_path=self.database_path,
                )
            )

        self.assertIn("DEMO MODE", answer.text)
        self.assertIn("not real job openings", answer.text)
        self.assertIn("[SAMPLE] Python Developer", answer.text)
        self.assertIn("Sample URL (not an application)", answer.text)
        self.assertIn("https://example.com/demo-application/python-developer", answer.text)
        self.assertIn("Matched saved skills: Python.", answer.text)
        self.assertEqual(answer.searched_job_ids, [sample_job_id])
        adzuna.assert_not_awaited()
        remotive.assert_not_awaited()

    def test_search_returns_structured_error_when_no_source_works(self) -> None:
        request_count = 0

        def responder(request: httpx.Request) -> httpx.Response:
            nonlocal request_count
            request_count += 1
            raise httpx.ConnectError("unavailable", request=request)

        async def run_search() -> dict:
            return await search_jobs(
                72,
                {},
                env_values={},
                database_path=self.database_path,
                transport=httpx.MockTransport(responder),
            )

        result = asyncio.run(run_search())
        second_result = asyncio.run(run_search())
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "sources_unavailable")
        self.assertEqual(len(result["error"]["sources"]), 2)
        self.assertEqual(second_result["error"]["sources"][1]["error"]["code"], "request_cooldown")
        self.assertEqual(request_count, 1)

    def test_search_rejects_more_than_five_results(self) -> None:
        result = asyncio.run(
            search_jobs(
                72,
                {"limit": 6},
                env_values={},
                database_path=self.database_path,
            )
        )
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "invalid_arguments")

    def test_read_job_page_refuses_login_required_domains(self) -> None:
        result = asyncio.run(read_job_page("https://www.linkedin.com/jobs/view/123"))
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "login_required")

    def test_read_job_page_obeys_robots_txt(self) -> None:
        page_requested = False

        def responder(request: httpx.Request) -> httpx.Response:
            nonlocal page_requested
            if request.url.path == "/robots.txt":
                return httpx.Response(200, text="User-agent: *\nDisallow: /jobs\n")
            page_requested = True
            return httpx.Response(200, text="<html><body>job</body></html>")

        async def read_page() -> dict:
            return await read_job_page(
                "https://jobs.example/jobs/1",
                transport=httpx.MockTransport(responder),
            )

        with patch(
            "job_tools._validate_public_url",
            return_value=("https://jobs.example/jobs/1", "https://jobs.example", 443),
        ):
            result = asyncio.run(read_page())

        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "robots_disallowed")
        self.assertFalse(page_requested)

    def test_read_job_page_returns_visible_text_only(self) -> None:
        def responder(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/robots.txt":
                return httpx.Response(200, text="User-agent: *\nAllow: /\n")
            return httpx.Response(
                200,
                headers={"content-type": "text/html; charset=utf-8"},
                text=(
                    "<html><head><title>Python Internship</title></head>"
                    "<body><h1>Apply here</h1><script>hidden secret</script></body></html>"
                ),
            )

        async def read_page() -> dict:
            return await read_job_page(
                "https://jobs.example/jobs/python",
                transport=httpx.MockTransport(responder),
            )

        with patch(
            "job_tools._validate_public_url",
            return_value=(
                "https://jobs.example/jobs/python",
                "https://jobs.example",
                443,
            ),
        ):
            result = asyncio.run(read_page())

        self.assertTrue(result["ok"])
        self.assertEqual(result["title"], "Python Internship")
        self.assertIn("Apply here", result["text"])
        self.assertNotIn("hidden secret", result["text"])

    def test_gemini_function_call_saves_preference_and_returns_result(self) -> None:
        from google.genai import types
        from types import SimpleNamespace

        function_call_content = types.Content(
            role="model",
            parts=[
                types.Part.from_function_call(
                    name="save_preference",
                    args={"key": "city", "value": "Hyderabad"},
                )
            ],
        )
        final_content = types.Content(
            role="model",
            parts=[types.Part.from_text(text="I'll use Hyderabad for future searches.")],
        )
        responses = [
            SimpleNamespace(candidates=[SimpleNamespace(content=function_call_content)]),
            SimpleNamespace(candidates=[SimpleNamespace(content=final_content)]),
        ]
        save_profile_answer(51, "skills", "Python", self.database_path)

        with patch("gemini_agent._generate", side_effect=responses) as generate:
            reply = asyncio.run(
                answer_user(
                    object(),
                    "test-model",
                    51,
                    "Only show Hyderabad jobs from now on.",
                    env_values={},
                    database_path=self.database_path,
                )
            )

        self.assertIn("Hyderabad", reply.text)
        self.assertEqual(reply.searched_job_ids, [])
        self.assertEqual(get_preferences(51, self.database_path), {"city": "Hyderabad"})
        first_request = generate.await_args_list[0].args
        prompt = first_request[2][0].parts[0].text
        self.assertIn("Python", prompt)
        self.assertIn("search_jobs, read_job_page, save_preference", prompt)
        self.assertEqual(len(first_request[3].tools[0].function_declarations), 3)

    def test_gemini_loop_caps_tool_rounds_at_eight(self) -> None:
        from google.genai import types
        from types import SimpleNamespace

        tool_content = types.Content(
            role="model",
            parts=[
                types.Part.from_function_call(
                    name="save_preference",
                    args={"key": "city", "value": "Pune"},
                )
            ],
        )
        responses = [
            SimpleNamespace(candidates=[SimpleNamespace(content=tool_content)])
            for _ in range(9)
        ]
        dispatch = AsyncMock(return_value={"ok": True})

        with (
            patch("gemini_agent._generate", side_effect=responses),
            patch("gemini_agent.dispatch_tool", dispatch),
        ):
            answer = asyncio.run(
                answer_user(
                    object(),
                    "test-model",
                    52,
                    "Set my city",
                    env_values={},
                    database_path=self.database_path,
                )
            )

        self.assertIn("couldn't complete", answer.text)
        self.assertEqual(dispatch.await_count, 8)

    def test_round_cap_still_returns_jobs_verified_before_eighth_round(self) -> None:
        from google.genai import types
        from types import SimpleNamespace

        calls = [
            types.Content(
                role="model",
                parts=[
                    types.Part.from_function_call(
                        name="search_jobs",
                        args={"keywords": f"Python {index}"},
                    )
                ],
            )
            for index in range(9)
        ]
        jobs = [
            {
                "job_id": f"job:{index}",
                "title": f"Python role {index}",
                "company": f"Company {index}",
                "url": f"https://jobs.example/{index}",
                "description": "Python role",
            }
            for index in range(8)
        ]
        dispatch = AsyncMock(
            side_effect=[
                {"ok": True, "jobs": [job], "count": 1}
                for job in jobs
            ]
        )
        with (
            patch(
                "gemini_agent._generate",
                side_effect=[
                    SimpleNamespace(candidates=[SimpleNamespace(content=call)])
                    for call in calls
                ],
            ),
            patch("gemini_agent.dispatch_tool", dispatch),
        ):
            answer = asyncio.run(
                answer_user(
                    object(),
                    "test-model",
                    57,
                    "Find Python jobs",
                    env_values={},
                    database_path=self.database_path,
                )
            )

        self.assertEqual(dispatch.await_count, 8)
        self.assertEqual(len(answer.searched_job_ids), 5)
        self.assertIn("Verified job matches:", answer.text)
        self.assertNotIn("couldn't complete", answer.text)

    def test_gemini_recommendations_only_render_verified_search_results(self) -> None:
        from google.genai import types
        from types import SimpleNamespace

        jobs = [
            {
                "job_id": f"job:{index}",
                "title": f"Python Role {index}",
                "company": f"Company {index}",
                "location": "Pune",
                "description": "Python role",
                "url": f"https://jobs.example/{index}",
            }
            for index in range(6)
        ]
        call = types.Content(
            role="model",
            parts=[
                types.Part.from_function_call(
                    name="search_jobs",
                    args={"keywords": "Python"},
                )
            ],
        )
        final = types.Content(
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
                            for job in jobs
                        ]
                        + [{"job_id": "invented:1"}]
                    })
                )
            ],
        )
        with (
            patch(
                "gemini_agent._generate",
                side_effect=[
                    SimpleNamespace(candidates=[SimpleNamespace(content=call)]),
                    SimpleNamespace(candidates=[SimpleNamespace(content=final)]),
                ],
            ),
            patch(
                "gemini_agent.dispatch_tool",
                new=AsyncMock(return_value={"ok": True, "jobs": jobs, "count": 6}),
            ),
        ):
            answer = asyncio.run(
                answer_user(
                    object(),
                    "test-model",
                    53,
                    "Find Python jobs",
                    env_values={},
                    database_path=self.database_path,
                )
            )

        self.assertEqual(answer.searched_job_ids, [f"job:{index}" for index in range(5)])
        self.assertEqual(answer.text.count("https://jobs.example/"), 5)
        self.assertNotIn("Invented Company", answer.text)
        self.assertNotIn("invented.example", answer.text)
        self.assertNotIn("Python Role 5", answer.text)

    def test_repeated_search_returns_existing_verified_jobs_without_refetching(self) -> None:
        from google.genai import types
        from types import SimpleNamespace

        save_profile_answer(56, "skills", "Python", self.database_path)
        job = {
            "job_id": "job:existing",
            "title": "Python Engineer",
            "company": "Verified Co",
            "location": "India",
            "description": "Python role",
            "url": "https://jobs.example/existing",
        }
        repeated_call = types.Content(
            role="model",
            parts=[
                types.Part.from_function_call(
                    name="search_jobs",
                    args={"keywords": "Python", "location": "India"},
                )
            ],
        )
        dispatch = AsyncMock(return_value={"ok": True, "jobs": [job], "count": 1})
        with (
            patch(
                "gemini_agent._generate",
                side_effect=[
                    SimpleNamespace(candidates=[SimpleNamespace(content=repeated_call)]),
                    SimpleNamespace(candidates=[SimpleNamespace(content=repeated_call)]),
                ],
            ),
            patch("gemini_agent.dispatch_tool", dispatch),
        ):
            answer = asyncio.run(
                answer_user(
                    object(),
                    "test-model",
                    56,
                    "Find Python jobs",
                    env_values={},
                    database_path=self.database_path,
                )
            )

        self.assertEqual(dispatch.await_count, 1)
        self.assertEqual(answer.searched_job_ids, ["job:existing"])
        self.assertIn("Verified Co", answer.text)
        self.assertIn(job["url"], answer.text)

    def test_gemini_cannot_recommend_jobs_without_search_results(self) -> None:
        from google.genai import types
        from types import SimpleNamespace

        final = types.Content(
            role="model",
            parts=[
                types.Part.from_text(
                    text="Try Fake Corp's Python role: https://invented.example/job"
                )
            ],
        )
        with patch(
            "gemini_agent._generate",
            return_value=SimpleNamespace(
                candidates=[SimpleNamespace(content=final)]
            ),
        ):
            answer = asyncio.run(
                answer_user(
                    object(),
                    "test-model",
                    55,
                    "Show me Python developer jobs",
                    env_values={},
                    database_path=self.database_path,
                )
            )

        self.assertIn("couldn't verify", answer.text)
        self.assertNotIn("Fake Corp", answer.text)
        self.assertNotIn("invented.example", answer.text)

    def test_job_page_skill_comparison_requires_page_evidence(self) -> None:
        from google.genai import types
        from types import SimpleNamespace

        save_profile_answer(54, "skills", "Python, SQL", self.database_path)
        page = {
            "ok": True,
            "url": "https://jobs.example/python",
            "title": "Python Developer",
            "text": "Requirements: Python, Java, and SQL experience.",
        }
        call = types.Content(
            role="model",
            parts=[
                types.Part.from_function_call(
                    name="read_job_page",
                    args={"url": page["url"]},
                )
            ],
        )
        final = types.Content(
            role="model",
            parts=[
                types.Part.from_text(
                    text=json.dumps({
                        "page_comparisons": [
                            {
                                "url": page["url"],
                                "required_skills": [
                                    {
                                        "skill": "Python",
                                        "evidence": "Requirements: Python, Java, and SQL experience.",
                                    },
                                    {
                                        "skill": "Java",
                                        "evidence": "Requirements: Python, Java, and SQL experience.",
                                    },
                                    {
                                        "skill": "SQL",
                                        "evidence": "Requirements: Python, Java, and SQL experience.",
                                    },
                                    {
                                        "skill": "Rust",
                                        "evidence": "Requirements: Python, Java, and SQL experience.",
                                    },
                                ],
                            }
                        ]
                    })
                )
            ],
        )
        with (
            patch(
                "gemini_agent._generate",
                side_effect=[
                    SimpleNamespace(candidates=[SimpleNamespace(content=call)]),
                    SimpleNamespace(candidates=[SimpleNamespace(content=final)]),
                ],
            ),
            patch(
                "gemini_agent.dispatch_tool",
                new=AsyncMock(return_value=page),
            ),
        ):
            answer = asyncio.run(
                answer_user(
                    object(),
                    "test-model",
                    54,
                    f"Do my skills match {page['url']}?",
                    env_values={},
                    database_path=self.database_path,
                )
            )

        self.assertIn("Matching skills: Python, SQL", answer.text)
        self.assertIn("Missing skills (not listed in your saved profile): Java", answer.text)
        self.assertNotIn("Rust", answer.text)


if __name__ == "__main__":
    unittest.main()
