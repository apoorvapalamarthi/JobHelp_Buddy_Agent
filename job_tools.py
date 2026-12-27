import asyncio
import html
import ipaddress
import json
import logging
import math
import re
import socket
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import httpx

from database import (
    DATABASE_PATH,
    cache_job_source,
    get_cached_job_source,
    get_preferences,
    get_sent_job_ids,
    get_user,
    save_preference as store_preference,
)


logger = logging.getLogger(__name__)
REMOTIVE_API_URL = "https://remotive.com/api/remote-jobs"
REMOTIVE_CACHE_TTL_SECONDS = 6 * 60 * 60
SAMPLE_JOBS_PATH = Path(__file__).with_name("sample_jobs.json")
DEMO_NOTICE = (
    "DEMO MODE: These are sample listings only, not real job openings. "
    "Sample URLs are placeholders and are not application links."
)
REQUEST_TIMEOUT_SECONDS = 12.0
USER_AGENT = "JobHelpBuddy/1.0"
MAX_PAGE_BYTES = 1_000_000
MAX_ROBOTS_BYTES = 100_000
MAX_PAGE_TEXT_CHARS = 15_000
LOGIN_REQUIRED_DOMAINS = ("linkedin.com", "naukri.com", "indeed.com")
PREFERENCE_KEYS = {"city", "remote_only", "job_type", "keywords"}


FUNCTION_DECLARATIONS: list[dict[str, Any]] = [
    {
        "name": "search_jobs",
        "description": (
            "Search jobs and internships in India using public APIs in live mode or "
            "clearly labeled local sample listings in demo mode. "
            "Uses the user's saved profile and preferences when arguments are omitted. "
            "The profile's remote_ok field means remote work is acceptable, not that "
            "results should be remote-only; set remote_only only for an explicit "
            "remote-only request or saved remote_only preference. "
            "Returns only jobs not previously sent to this user."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "keywords": {
                    "type": "string",
                    "description": "Skills or job keywords to search for.",
                },
                "location": {
                    "type": "string",
                    "description": "Indian city or region, such as Hyderabad or India.",
                },
                "job_type": {
                    "type": "string",
                    "enum": ["internship", "full_time"],
                    "description": "Whether to find internships or full-time jobs.",
                },
                "remote_only": {
                    "type": "boolean",
                    "description": "When true, return only jobs explicitly marked remote.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of results, from 1 to 5.",
                },
            },
        },
    },
    {
        "name": "read_job_page",
        "description": (
            "Read text from one public job page URL provided by the user. "
            "Respects the site's robots.txt and refuses login-required sites."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The single job-page URL supplied by the user.",
                }
            },
            "required": ["url"],
        },
    },
    {
        "name": "save_preference",
        "description": (
            "Save a job-search preference the user explicitly states for future searches. "
            "Use city for location, remote_only for remote-only choice, job_type for "
            "internship/full-time, or keywords for skills and job terms."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "key": {
                    "type": "string",
                    "enum": ["city", "remote_only", "job_type", "keywords"],
                },
                "value": {
                    "type": "string",
                    "description": (
                        "Preference value; remote_only must be true or false, and "
                        "job_type must be internship or full_time."
                    ),
                },
            },
            "required": ["key", "value"],
        },
    },
]


class _PageTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.text_parts: list[str] = []
        self.title_parts: list[str] = []
        self._hidden_depth = 0
        self._in_title = False
        self.has_password_field = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "noscript", "svg"}:
            self._hidden_depth += 1
        elif tag == "title":
            self._in_title = True
        elif tag == "input":
            self.has_password_field |= (
                (dict(attrs).get("type") or "").casefold() == "password"
            )

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript", "svg"} and self._hidden_depth:
            self._hidden_depth -= 1
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        text = data.strip()
        if text and not self._hidden_depth:
            self.text_parts.append(text)
            if self._in_title:
                self.title_parts.append(text)


def _error(code: str, message: str, **details: Any) -> dict[str, Any]:
    return {"ok": False, "error": {"code": code, "message": message, **details}}


def _clean_description(value: str | None, limit: int = 350) -> str:
    if not value:
        return ""
    text = re.sub(r"<[^>]*>", " ", html.unescape(value))
    return " ".join(text.split())[:limit]


def _is_remote(job: dict[str, Any]) -> bool:
    searchable = " ".join(
        str(job.get(key) or "")
        for key in ("title", "location", "description", "tags")
    ).casefold()
    return any(
        marker in searchable
        for marker in ("remote", "work from home", "work-from-home", "wfh")
    )


def _matches_job_type(job: dict[str, Any], job_type: str | None) -> bool:
    if job_type is None:
        return True
    title = str(job.get("title") or "").casefold()
    description = str(job.get("description") or "").casefold()
    contract = str(job.get("job_type") or job.get("contract_time") or "").casefold()
    is_internship = "intern" in f"{title} {description} {contract}"
    return is_internship if job_type == "internship" else not is_internship


def _format_salary_range(
    minimum: object,
    maximum: object,
    currency: object = None,
    predicted: object = False,
) -> str | None:
    if str(predicted).strip().casefold() in {"true", "1", "yes"}:
        return None
    if (
        isinstance(minimum, bool)
        or isinstance(maximum, bool)
        or not isinstance(minimum, (int, float))
        or not isinstance(maximum, (int, float))
        or not math.isfinite(minimum)
        or not math.isfinite(maximum)
        or minimum < 0
        or maximum < minimum
    ):
        return None
    if isinstance(currency, str) and currency.strip():
        unit = currency.strip().upper()
        prefix = {"INR": "₹", "USD": "$", "EUR": "€", "GBP": "£"}.get(
            unit, f"{unit} "
        )
    else:
        prefix = ""
    low = f"{minimum:,.0f}"
    high = f"{maximum:,.0f}"
    return f"{prefix}{low} - {prefix}{high}"


def _application_deadline(job: dict[str, Any]) -> str | None:
    for field in (
        "application_deadline",
        "application_end_date",
        "deadline",
        "closing_date",
        "last_date_to_apply",
        "apply_by",
        "expires_at",
        "expiration_date",
        "valid_until",
    ):
        value = job.get(field)
        if (
            isinstance(value, str)
            and value.strip()
            and value.strip().casefold()
            not in {"-", "n/a", "na", "none", "not mentioned", "not specified"}
        ):
            return value.strip()[:120]
    return None


def _normalize_adzuna_job(job: dict[str, Any]) -> dict[str, Any] | None:
    external_id = job.get("id")
    url = job.get("redirect_url")
    if external_id is None or not isinstance(url, str) or not url.startswith(("https://", "http://")):
        return None
    location = job.get("location") or {}
    company = job.get("company") or {}
    return {
        "job_id": f"adzuna:{external_id}",
        "title": str(job.get("title") or "Untitled job"),
        "company": str(company.get("display_name") or "Not specified"),
        "location": str(location.get("display_name") or "India"),
        "job_type": str(job.get("contract_time") or job.get("contract_type") or ""),
        "description": _clean_description(job.get("description")),
        "salary_range": _format_salary_range(
            job.get("salary_min"),
            job.get("salary_max"),
            job.get("salary_currency"),
            job.get("salary_is_predicted"),
        ),
        "application_deadline": _application_deadline(job),
        "url": url,
        "source": "Adzuna",
        "posted_at": str(job.get("created") or ""),
    }


def _normalize_remotive_job(job: dict[str, Any]) -> dict[str, Any] | None:
    external_id = job.get("id")
    url = job.get("url")
    if external_id is None or not isinstance(url, str) or not url.startswith("https://"):
        return None
    tags = job.get("tags") or []
    salary = job.get("salary")
    salary_range = (
        salary.strip()[:120]
        if isinstance(salary, str)
        and salary.strip()
        and salary.strip().casefold()
        not in {"-", "na", "n/a", "none", "not mentioned", "not specified"}
        else None
    )
    if salary_range is None:
        salary_range = _format_salary_range(
            job.get("salary_min"),
            job.get("salary_max"),
            job.get("salary_currency"),
            job.get("salary_is_predicted"),
        )
    return {
        "job_id": f"remotive:{external_id}",
        "title": str(job.get("title") or "Untitled job"),
        "company": str(job.get("company_name") or "Not specified"),
        "location": str(job.get("candidate_required_location") or "Remote"),
        "job_type": str(job.get("job_type") or ""),
        "description": _clean_description(job.get("description")),
        "tags": [str(tag) for tag in tags[:10]],
        "salary_range": salary_range,
        "application_deadline": _application_deadline(job),
        "url": url,
        "source": "Remotive",
        "posted_at": str(job.get("publication_date") or ""),
    }


def _remotive_location_matches_india(value: str) -> bool:
    location = value.casefold()
    return any(
        item in location
        for item in ("india", "worldwide", "anywhere", "apac", "asia")
    )


def _load_demo_jobs() -> list[dict[str, Any]]:
    try:
        payload = json.loads(SAMPLE_JOBS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Demo sample data load failed: %s", type(exc).__name__)
        raise ValueError("Demo sample data is unavailable.") from None
    if (
        not isinstance(payload, dict)
        or payload.get("demo_only") is not True
        or not isinstance(payload.get("jobs"), list)
    ):
        raise ValueError("Demo sample data does not have the required demo marker.")

    demo_jobs: list[dict[str, Any]] = []
    for sample in payload["jobs"]:
        if not isinstance(sample, dict) or sample.get("sample_only") is not True:
            raise ValueError("Every demo listing must be marked as sample data.")
        required_fields = (
            "id",
            "title",
            "company",
            "location",
            "description",
            "sample_application_url",
        )
        if any(
            not isinstance(sample.get(field), str) or not sample[field].strip()
            for field in required_fields
        ):
            raise ValueError("A demo listing is missing required fields.")
        skills = sample.get("skills")
        if (
            not isinstance(skills, list)
            or not skills
            or not all(isinstance(skill, str) and skill.strip() for skill in skills)
        ):
            raise ValueError("A demo listing has invalid skills.")
        sample_url = sample["sample_application_url"]
        parsed_url = urlsplit(sample_url)
        if (
            parsed_url.scheme != "https"
            or parsed_url.hostname != "example.com"
            or not parsed_url.path.startswith("/demo-application/")
        ):
            raise ValueError("A demo listing has an invalid sample URL.")
        job_type = sample.get("job_type")
        if job_type not in {"internship", "full_time"}:
            raise ValueError("A demo listing has an invalid job type.")
        demo_jobs.append({
            "job_id": f"demo:{sample['id']}",
            "title": sample["title"],
            "company": sample["company"],
            "location": sample["location"],
            "job_type": job_type,
            "description": sample["description"],
            "skills": skills,
            "tags": skills,
            "url": sample_url,
            "source": "Demo sample",
            "posted_at": "Sample data",
            "is_demo": True,
        })
    if not demo_jobs:
        raise ValueError("The demo sample file contains no listings.")
    return demo_jobs


def _search_demo_jobs(
    user_id: int,
    user: dict[str, Any],
    limit: int,
    keywords: str,
    location: str,
    job_type: str | None,
    remote_only: bool,
    database_path: str | Path,
) -> dict[str, Any]:
    try:
        demo_jobs = _load_demo_jobs()
    except ValueError:
        logger.warning("Demo job search failed: sample data is invalid or unavailable.")
        return _error(
            "demo_data_unavailable",
            "Sample job listings are unavailable.",
        )

    allow_remote = user.get("remote_ok") is not False and user.get("remote_ok") != 0
    keyword_terms = [
        term.casefold()
        for term in re.findall(r"[a-zA-Z0-9+#.]+", keywords)
        if len(term) > 1
    ]
    requested_location = location.casefold().strip()
    matching_jobs: list[dict[str, Any]] = []
    for job in demo_jobs:
        if not _matches_job_type(job, job_type):
            continue
        if remote_only and not _is_remote(job):
            continue
        if not allow_remote and _is_remote(job):
            continue
        job_location = job["location"].casefold()
        if (
            requested_location not in {"india", "in"}
            and requested_location not in job_location
            and not (allow_remote and _is_remote(job))
        ):
            continue
        searchable = " ".join(
            [
                job["title"],
                job["company"],
                job["description"],
                job["location"],
                *job["skills"],
            ]
        ).casefold()
        if keyword_terms and not any(term in searchable for term in keyword_terms):
            continue
        matching_jobs.append(job)

    already_sent = get_sent_job_ids(user_id, database_path)
    seen_ids = set(already_sent)
    duplicates_removed = 0
    unique_jobs: list[dict[str, Any]] = []
    for job in matching_jobs:
        if job["job_id"] in seen_ids:
            duplicates_removed += 1
            continue
        seen_ids.add(job["job_id"])
        unique_jobs.append(job)
    fresh_jobs = unique_jobs[:limit]
    logger.info(
        "Job search source=Demo sample retrieved=%d duplicates_removed=%d "
        "matching_jobs=%d returned=%d",
        len(demo_jobs),
        duplicates_removed,
        len(unique_jobs),
        len(fresh_jobs),
    )
    return {
        "ok": True,
        "jobs": fresh_jobs,
        "count": len(fresh_jobs),
        "errors": [],
        "demo_mode": True,
        "notice": DEMO_NOTICE,
    }


def _preferences_for_user(user_id: int, database_path: str | Path) -> tuple[dict, dict]:
    return (
        get_user(user_id, database_path) or {},
        get_preferences(user_id, database_path),
    )


def _validate_search_arguments(arguments: dict[str, Any]) -> tuple[int, str | None, str | None, bool | None]:
    limit = arguments.get("limit", 5)
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 5:
        raise ValueError("limit must be an integer from 1 to 5")
    keywords = arguments.get("keywords")
    location = arguments.get("location")
    job_type = arguments.get("job_type")
    remote_only = arguments.get("remote_only")
    if keywords is not None and (not isinstance(keywords, str) or len(keywords) > 120):
        raise ValueError("keywords must be a string of at most 120 characters")
    if location is not None and (not isinstance(location, str) or len(location) > 120):
        raise ValueError("location must be a string of at most 120 characters")
    if job_type is not None and (
        not isinstance(job_type, str)
        or job_type not in {"internship", "full_time"}
    ):
        raise ValueError("job_type must be internship or full_time")
    if remote_only is not None and not isinstance(remote_only, bool):
        raise ValueError("remote_only must be a boolean")
    return limit, keywords, location, remote_only


async def _fetch_remotive_jobs(
    client: httpx.AsyncClient,
    database_path: str | Path,
) -> list[dict[str, Any]]:
    cached = get_cached_job_source(
        "remotive",
        REMOTIVE_CACHE_TTL_SECONDS,
        database_path,
    )
    cached_jobs = _check_remotive_cache(cached)
    if cached_jobs is not None:
        return cached_jobs

    # Cache results in SQLite so restarts do not exceed Remotive's recommended rate.
    async with _REMOTIVE_LOCK:
        cached = get_cached_job_source(
            "remotive",
            REMOTIVE_CACHE_TTL_SECONDS,
            database_path,
        )
        cached_jobs = _check_remotive_cache(cached)
        if cached_jobs is not None:
            return cached_jobs
        cache_job_source("remotive", {"fetch_failed": True}, database_path)
        response = await client.get(REMOTIVE_API_URL)
        response.raise_for_status()
        payload = response.json()
        jobs = payload.get("jobs") if isinstance(payload, dict) else None
        if not isinstance(jobs, list):
            raise ValueError("Remotive returned an unexpected response.")
        valid_jobs = [job for job in jobs if isinstance(job, dict)]
        cache_job_source("remotive", valid_jobs, database_path)
        return valid_jobs


_REMOTIVE_LOCK = asyncio.Lock()


def _check_remotive_cache(cached: object) -> list[dict[str, Any]] | None:
    if isinstance(cached, list):
        return [job for job in cached if isinstance(job, dict)]
    if isinstance(cached, dict) and cached.get("fetch_failed"):
        raise RuntimeError("REMOTIVE_REQUEST_COOLDOWN")
    return None


async def _fetch_adzuna_jobs(
    client: httpx.AsyncClient,
    remote_only: bool,
    user: dict[str, Any],
    values: dict[str, str | None],
    keywords: str,
    location: str,
    job_type: str | None,
    limit: int,
) -> list[dict[str, Any]]:
    app_id = values.get("ADZUNA_APP_ID")
    app_key = values.get("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        raise RuntimeError("ADZUNA_CREDENTIALS_MISSING")

    query = keywords
    if job_type == "internship":
        query = f"{query} internship".strip()
    elif job_type == "full_time":
        query = f"{query} fresher".strip()
    params = {
        "app_id": app_id,
        "app_key": app_key,
        "results_per_page": min(max(limit * 3, 10), 30),
        "what": query or "fresher",
        "where": location or "India",
        "content-type": "application/json",
    }
    if job_type == "full_time":
        params["full_time"] = 1
    response = await client.get(
        "https://api.adzuna.com/v1/api/jobs/in/search/1",
        params=params,
    )
    response.raise_for_status()
    payload = response.json()
    results = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(results, list):
        raise ValueError("Adzuna returned an unexpected response.")

    normalized = []
    for raw_job in results:
        if not isinstance(raw_job, dict) or not _matches_job_type(raw_job, job_type):
            continue
        job = _normalize_adzuna_job(raw_job)
        if job is None:
            continue
        if remote_only and not _is_remote(job):
            continue
        if user.get("remote_ok") == 0 and not remote_only:
            if _is_remote(job):
                continue
        normalized.append(job)
    logger.info(
        "Job search source=Adzuna retrieved=%d matching=%d",
        len(results),
        len(normalized),
    )
    return normalized


async def search_jobs(
    user_id: int,
    arguments: dict[str, Any],
    *,
    env_values: dict[str, str | None],
    database_path: str | Path = DATABASE_PATH,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    try:
        limit, requested_keywords, requested_location, requested_remote_only = (
            _validate_search_arguments(arguments)
        )
    except ValueError as exc:
        return _error("invalid_arguments", str(exc))

    demo_mode_setting = (env_values.get("DEMO_MODE") or "false").strip().casefold()
    if demo_mode_setting not in {"true", "false"}:
        return _error(
            "invalid_configuration",
            "DEMO_MODE must be set to true or false.",
        )
    demo_mode = demo_mode_setting == "true"

    user, preferences = _preferences_for_user(user_id, database_path)
    keywords = (
        requested_keywords
        or preferences.get("keywords")
        or str(user.get("skills") or "")
        or "fresher"
    )
    location = (
        requested_location
        or preferences.get("city")
        or str(user.get("city") or "")
        or "India"
    )
    job_type = (
        arguments.get("job_type")
        or preferences.get("job_type")
        or user.get("job_type")
    )
    if job_type not in {None, "internship", "full_time"}:
        job_type = None
    if requested_remote_only is not None:
        remote_only = requested_remote_only
    else:
        remote_only = preferences.get("remote_only") == "true"
    allow_remote = remote_only or user.get("remote_ok") is not False and user.get("remote_ok") != 0

    if demo_mode:
        return _search_demo_jobs(
            user_id,
            user,
            limit,
            keywords,
            location,
            job_type,
            remote_only,
            database_path,
        )

    jobs: list[dict[str, Any]] = []
    source_errors: list[dict[str, Any]] = []
    successful_sources = 0
    async with httpx.AsyncClient(
        timeout=REQUEST_TIMEOUT_SECONDS,
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        follow_redirects=False,
        trust_env=False,
        transport=transport,
    ) as client:
        try:
            adzuna_jobs = await _fetch_adzuna_jobs(
                client,
                remote_only,
                user,
                env_values,
                keywords,
                location,
                job_type,
                limit,
            )
            successful_sources += 1
            jobs.extend(adzuna_jobs)
        except RuntimeError as exc:
            if str(exc) == "ADZUNA_CREDENTIALS_MISSING":
                logger.warning(
                    "Job search source=Adzuna error=missing_credentials"
                )
                source_errors.append({
                    "source": "Adzuna",
                    "error": {
                        "code": "missing_credentials",
                        "message": "Configure ADZUNA_APP_ID and ADZUNA_APP_KEY in .env to enable Adzuna.",
                    },
                })
            else:
                logger.warning(
                    "Adzuna job search failed: %s", type(exc).__name__
                )
                source_errors.append({
                    "source": "Adzuna",
                    "error": {"code": "provider_error", "message": "Adzuna search failed."},
                })
        except (httpx.HTTPError, ValueError, TypeError) as exc:
            logger.warning(
                "Job search source=Adzuna error_type=%s",
                type(exc).__name__,
            )
            source_errors.append({
                "source": "Adzuna",
                "error": {"code": "provider_error", "message": "Adzuna search failed."},
            })

        if allow_remote:
            try:
                remotive_jobs = await _fetch_remotive_jobs(client, database_path)
                successful_sources += 1
                remotive_normalized = 0
                remotive_in_region = 0
                remotive_type_matching = 0
                remotive_remote_matching = 0
                remotive_matching = 0
                keyword_terms = [
                    term.casefold()
                    for term in re.findall(r"[a-zA-Z0-9+#.]+", keywords)
                    if len(term) > 1
                ]
                for raw_job in remotive_jobs:
                    job = _normalize_remotive_job(raw_job)
                    if job is None:
                        continue
                    remotive_normalized += 1
                    if not _remotive_location_matches_india(job["location"]):
                        continue
                    remotive_in_region += 1
                    if not _matches_job_type(raw_job, job_type):
                        continue
                    remotive_type_matching += 1
                    if remote_only and not _is_remote(job):
                        continue
                    remotive_remote_matching += 1
                    searchable = " ".join(
                        [job["title"], job["company"], job["description"], *job["tags"]]
                    ).casefold()
                    if keyword_terms and not any(term in searchable for term in keyword_terms):
                        continue
                    jobs.append(job)
                    remotive_matching += 1
                logger.info(
                    "Job search source=Remotive retrieved=%d normalized=%d "
                    "in_region=%d type_matching=%d remote_matching=%d "
                    "keyword_matching=%d matching=%d",
                    len(remotive_jobs),
                    remotive_normalized,
                    remotive_in_region,
                    remotive_type_matching,
                    remotive_remote_matching,
                    remotive_matching,
                    remotive_matching,
                )
            except (httpx.HTTPError, ValueError, TypeError, OSError) as exc:
                logger.warning(
                    "Job search source=Remotive error_type=%s",
                    type(exc).__name__,
                )
                source_errors.append({
                    "source": "Remotive",
                    "error": {"code": "provider_error", "message": "Remotive search failed."},
                })
            except RuntimeError as exc:
                if str(exc) != "REMOTIVE_REQUEST_COOLDOWN":
                    raise
                logger.warning(
                    "Job search source=Remotive error=request_cooldown"
                )
                source_errors.append({
                    "source": "Remotive",
                    "error": {
                        "code": "request_cooldown",
                        "message": "Remotive was recently unavailable; retry after the cache interval.",
                    },
                })
        else:
            logger.info("Job search source=Remotive skipped=profile_setting")
            source_errors.append({
                "source": "Remotive",
                "error": {
                    "code": "preference_filter",
                    "message": "Skipped remote listings because remote jobs are not enabled for this profile.",
                },
            })

    if successful_sources == 0:
        return _error(
            "sources_unavailable",
            "No configured job sources could be searched.",
            sources=source_errors,
        )

    already_sent = get_sent_job_ids(user_id, database_path)
    unique_jobs = []
    seen_ids = set(already_sent)
    duplicates_removed = 0
    for job in jobs:
        job_id = job["job_id"]
        if job_id in seen_ids:
            duplicates_removed += 1
            continue
        seen_ids.add(job_id)
        unique_jobs.append(job)
    fresh_jobs = unique_jobs[:limit]
    logger.info(
        "Job search complete retrieved=%d duplicates_removed=%d "
        "matching_jobs=%d returned=%d",
        len(jobs),
        duplicates_removed,
        len(unique_jobs),
        len(fresh_jobs),
    )
    return {
        "ok": True,
        "jobs": fresh_jobs,
        "count": len(fresh_jobs),
        "errors": source_errors,
    }


def save_preference_tool(
    user_id: int,
    arguments: dict[str, Any],
    database_path: str | Path = DATABASE_PATH,
) -> dict[str, Any]:
    key = arguments.get("key")
    value = arguments.get("value")
    if not isinstance(key, str) or key not in PREFERENCE_KEYS or not isinstance(value, str):
        return _error("invalid_arguments", "Provide a supported preference key and string value.")
    value = value.strip()
    if not value or len(value) > 120:
        return _error("invalid_arguments", "Preference value must be 1 to 120 characters.")
    normalized = value
    if key == "remote_only":
        lowered = value.casefold()
        if lowered in {"true", "yes", "on", "remote only"}:
            normalized = "true"
        elif lowered in {"false", "no", "off", "not remote only"}:
            normalized = "false"
        else:
            return _error("invalid_arguments", "remote_only must be true or false.")
    elif key == "job_type":
        lowered = value.casefold().replace("-", "_").replace(" ", "_")
        if lowered not in {"internship", "full_time"}:
            return _error("invalid_arguments", "job_type must be internship or full_time.")
        normalized = lowered

    try:
        store_preference(user_id, key, normalized, database_path)
    except Exception as exc:
        logger.warning(
            "Could not save a user preference: %s", type(exc).__name__
        )
        return _error("database_error", "The preference could not be saved.")
    return {"ok": True, "saved": True, "key": key, "value": normalized}


def _is_login_required_domain(hostname: str) -> bool:
    host = hostname.casefold().rstrip(".")
    return any(host == domain or host.endswith(f".{domain}") for domain in LOGIN_REQUIRED_DOMAINS)


def _validate_public_url(url: str) -> tuple[str, str, int]:
    if len(url) > 2048:
        raise ValueError("The URL is too long.")
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Only public HTTP or HTTPS job links can be opened.")
    if parsed.username or parsed.password:
        raise ValueError("URLs containing embedded credentials are not allowed.")
    hostname = parsed.hostname.encode("idna").decode("ascii").casefold()
    if _is_login_required_domain(hostname):
        raise PermissionError("This site requires login and is not supported.")
    if hostname in {"localhost", "localhost.localdomain"} or hostname.endswith(".local"):
        raise ValueError("Local and private-network URLs are not allowed.")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if port not in {80, 443}:
        raise ValueError("Only standard HTTP and HTTPS ports are allowed.")

    try:
        literal_ip = ipaddress.ip_address(hostname)
    except ValueError:
        try:
            addresses = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
        except OSError as dns_error:
            raise ValueError("The job link host could not be resolved.") from dns_error
        resolved = {ipaddress.ip_address(item[4][0].split("%")[0]) for item in addresses}
        if not resolved or any(not address.is_global for address in resolved):
            raise ValueError("Local and private-network URLs are not allowed.")
    else:
        if not literal_ip.is_global:
            raise ValueError("Local and private-network URLs are not allowed.")
    origin = f"{parsed.scheme}://{parsed.netloc}"
    return url, origin, port


async def _page_is_allowed_by_robots(
    client: httpx.AsyncClient,
    url: str,
    origin: str,
) -> bool:
    robots_url = f"{origin}/robots.txt"
    async with client.stream("GET", robots_url) as response:
        if response.status_code == 404:
            return True
        if response.status_code != 200:
            return False
        robots_text = (
            await _read_limited_body(response, max_bytes=MAX_ROBOTS_BYTES)
        ).decode("utf-8", errors="replace")
    parser = RobotFileParser()
    parser.set_url(robots_url)
    parser.parse(robots_text.splitlines())
    return parser.can_fetch(USER_AGENT, url)


async def _read_limited_body(
    response: httpx.Response,
    max_bytes: int = MAX_PAGE_BYTES,
) -> bytes:
    chunks: list[bytes] = []
    size = 0
    async for chunk in response.aiter_bytes():
        size += len(chunk)
        if size > max_bytes:
            raise ValueError("The page is larger than the allowed size.")
        chunks.append(chunk)
    return b"".join(chunks)


async def read_job_page(
    url: str,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    if not isinstance(url, str):
        return _error("invalid_arguments", "url must be a string.")
    url = url.strip()
    if not url:
        return _error("invalid_arguments", "Provide one job-page URL.")
    try:
        async with httpx.AsyncClient(
            timeout=REQUEST_TIMEOUT_SECONDS,
            headers={"User-Agent": USER_AGENT, "Accept": "text/html,text/plain"},
            follow_redirects=False,
            trust_env=False,
            transport=transport,
        ) as client:
            current_url = url
            for redirect_count in range(4):
                try:
                    current_url, origin, _ = await asyncio.to_thread(
                        _validate_public_url, current_url
                    )
                except PermissionError:
                    return _error(
                        "login_required",
                        "This job site requires login and cannot be read.",
                    )
                except ValueError as exc:
                    return _error("blocked_url", str(exc))
                path_parts = {
                    part.casefold()
                    for part in urlsplit(current_url).path.split("/")
                    if part
                }
                if path_parts.intersection({"login", "signin", "sign-in", "auth"}):
                    return _error(
                        "login_required",
                        "This link points to a login or authentication page.",
                    )
                try:
                    allowed = await _page_is_allowed_by_robots(client, current_url, origin)
                except httpx.HTTPError:
                    return _error(
                        "robots_unavailable",
                        "Could not verify robots.txt, so the page was not fetched.",
                    )
                if not allowed:
                    return _error(
                        "robots_disallowed",
                        "The site's robots.txt does not allow this page to be fetched.",
                    )

                async with client.stream("GET", current_url) as response:
                    if response.status_code in {301, 302, 303, 307, 308}:
                        if redirect_count == 3:
                            return _error("too_many_redirects", "The job link redirects too many times.")
                        location = response.headers.get("location")
                        if not location:
                            return _error("invalid_redirect", "The job link returned an invalid redirect.")
                        current_url = urljoin(current_url, location)
                        continue
                    if response.status_code in {401, 403}:
                        return _error(
                            "login_required",
                            "This job page is not publicly accessible without login.",
                        )
                    if response.status_code != 200:
                        return _error(
                            "page_unavailable",
                            f"The job page returned HTTP {response.status_code}.",
                        )
                    content_type = response.headers.get("content-type", "").casefold()
                    if "text/html" not in content_type and "text/plain" not in content_type:
                        return _error(
                            "unsupported_content",
                            "The link does not return an HTML or plain-text page.",
                        )
                    body = await _read_limited_body(response)
                    page_text = body.decode(response.encoding or "utf-8", errors="replace")
                    if "text/plain" in content_type:
                        return {
                            "ok": True,
                            "url": current_url,
                            "title": "",
                            "text": page_text[:MAX_PAGE_TEXT_CHARS],
                        }
                    parser = _PageTextParser()
                    parser.feed(page_text)
                    if parser.has_password_field:
                        return _error(
                            "login_required",
                            "This job page appears to require login.",
                        )
                    return {
                        "ok": True,
                        "url": current_url,
                        "title": " ".join(parser.title_parts)[:300],
                        "text": " ".join(parser.text_parts)[:MAX_PAGE_TEXT_CHARS],
                    }
    except (httpx.TimeoutException, httpx.NetworkError):
        return _error("network_error", "The job page could not be reached.")
    except httpx.HTTPError:
        return _error("http_error", "The job page request failed.")
    except (OSError, UnicodeError, ValueError):
        return _error("page_error", "The job page could not be read.")
    return _error("page_error", "The job page could not be read.")


async def dispatch_tool(
    name: str,
    arguments: dict[str, Any],
    *,
    user_id: int,
    env_values: dict[str, str | None],
    database_path: str | Path = DATABASE_PATH,
) -> dict[str, Any]:
    safe_name = (
        name
        if name in {"search_jobs", "read_job_page", "save_preference"}
        else "unknown"
    )
    if not isinstance(arguments, dict):
        logger.warning(
            "Tool execution error tool=%s code=invalid_arguments",
            safe_name,
        )
        return _error("invalid_arguments", "Tool arguments must be an object.")
    try:
        if name == "search_jobs":
            result = await search_jobs(
                user_id,
                arguments,
                env_values=env_values,
                database_path=database_path,
            )
        elif name == "read_job_page":
            result = await read_job_page(arguments.get("url", ""))
        elif name == "save_preference":
            result = save_preference_tool(user_id, arguments, database_path)
        else:
            result = _error("unknown_tool", "Unsupported tool.")
    except Exception as exc:
        logger.warning(
            "Tool execution error tool=%s type=%s",
            safe_name,
            type(exc).__name__,
        )
        return _error("tool_failed", "The requested tool could not complete.")

    if not result.get("ok"):
        error = result.get("error")
        code = error.get("code") if isinstance(error, dict) else None
        safe_code = (
            code
            if isinstance(code, str) and re.fullmatch(r"[a-z0-9_]{1,48}", code)
            else "unknown"
        )
        logger.warning(
            "Tool execution error tool=%s code=%s",
            safe_name,
            safe_code,
        )
    return result
