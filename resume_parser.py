import io
import re

from pypdf import PdfReader


MAX_RESUME_SIZE_BYTES = 10 * 1024 * 1024
MAX_RESUME_PAGES = 30
MAX_RESUME_TEXT_CHARACTERS = 100_000
SKILL_TERMS = (
    "Machine Learning",
    "Deep Learning",
    "Data Analysis",
    "Data Science",
    "Power BI",
    "React Native",
    "Azure DevOps",
    "Project Management",
    "Financial Analysis",
    "Cybersecurity",
    "PostgreSQL",
    "JavaScript",
    "TypeScript",
    "TensorFlow",
    "Kubernetes",
    "PyTorch",
    "FastAPI",
    "Node.js",
    "C++",
    "C#",
    "Python",
    "Java",
    "SQL",
    "HTML",
    "CSS",
    "React",
    "Django",
    "Flask",
    "REST APIs",
    "GraphQL",
    "MongoDB",
    "MySQL",
    "Redis",
    "Angular",
    "Vue",
    "Spring",
    ".NET",
    "PHP",
    "Ruby",
    "Rust",
    "Kotlin",
    "Swift",
    "Flutter",
    "Figma",
    "Excel",
    "Tableau",
    "Pandas",
    "NumPy",
    "Statistics",
    "PySpark",
    "Hadoop",
    "AWS",
    "Azure",
    "GCP",
    "Docker",
    "Terraform",
    "Jenkins",
    "Git",
    "Linux",
    "Agile",
    "Scrum",
    "Selenium",
    "Playwright",
    "Jira",
    "Salesforce",
    "SAP",
    "SEO",
    "Accounting",
    "Marketing",
)
_SKILL_PATTERNS = [
    (
        skill,
        re.compile(
            rf"(?<![A-Za-z0-9]){re.escape(skill)}(?![A-Za-z0-9])",
            re.IGNORECASE,
        ),
    )
    for skill in sorted(SKILL_TERMS, key=len, reverse=True)
]


def extract_resume_text(pdf_data: bytes) -> str:
    if not pdf_data:
        raise ValueError("The PDF is empty.")
    if len(pdf_data) > MAX_RESUME_SIZE_BYTES:
        raise ValueError("The PDF exceeds the supported size.")
    reader = PdfReader(io.BytesIO(pdf_data), strict=False)
    if reader.is_encrypted:
        raise ValueError("The PDF is encrypted.")
    text_parts: list[str] = []
    character_count = 0
    for page_number in range(min(len(reader.pages), MAX_RESUME_PAGES)):
        page_text = reader.pages[page_number].extract_text() or ""
        remaining = MAX_RESUME_TEXT_CHARACTERS - character_count
        if remaining <= 0:
            break
        text_parts.append(page_text[:remaining])
        character_count += min(len(page_text), remaining)
    text = "\n".join(text_parts).strip()
    if not text:
        raise ValueError("The PDF contains no extractable text.")
    return text


def extract_resume_skills(resume_text: str) -> list[str]:
    matches: list[tuple[int, str]] = []
    for skill, pattern in _SKILL_PATTERNS:
        match = pattern.search(resume_text)
        if match is not None:
            matches.append((match.start(), skill))
    matches.sort(key=lambda item: item[0])

    skills: list[str] = []
    seen: set[str] = set()
    for _, skill in matches:
        key = skill.casefold()
        if key not in seen:
            skills.append(skill)
            seen.add(key)
        if len(skills) == 30:
            break
    return skills
