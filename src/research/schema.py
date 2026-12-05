"""Pydantic-compatible data models, strict JSON validation, and Sheet contract."""

from __future__ import annotations

import dataclasses as std_dataclasses
import json
import re
from datetime import datetime, timezone
from typing import Any, Literal, TypeVar, get_args, get_origin, get_type_hints

try:
    from pydantic import TypeAdapter, ValidationError as PydanticValidationError
    from pydantic.dataclasses import dataclass as pydantic_dataclass

    HAS_PYDANTIC = True
except ImportError:  # pragma: no cover - fallback for offline minimal environments
    TypeAdapter = None  # type: ignore[assignment]
    PydanticValidationError = ValueError  # type: ignore[assignment,misc]
    pydantic_dataclass = std_dataclasses.dataclass  # type: ignore[assignment]
    HAS_PYDANTIC = False


T = TypeVar("T")

RunMode = Literal["research-only", "dry-run", "live"]
EligibilityStatus = Literal["eligible", "ineligible", "unknown"]
ApplicationMethod = Literal["email", "portal", "unknown"]
RecordStatus = Literal[
    "qualified",
    "review",
    "rejected",
    "pending",
    "sending",
    "sent",
    "replied",
    "opted_out",
    "bounced",
    "error",
]

PROTECTED_STATUSES: frozenset[str] = frozenset(
    {"sent", "replied", "opted_out", "bounced"}
)

# Exact ordered worksheet schema preserving existing Companies columns + new fields.
EXISTING_COMPANIES_COLUMNS: tuple[str, ...] = (
    "Company",
    "Website",
    "Role",
    "Email",
    "Source",
    "Careers URL",
    "Discovered",
    "Approved",
    "Status",
    "Sent At",
)

ADDED_RESEARCH_COLUMNS: tuple[str, ...] = (
    "Job ID",
    "Match Score",
    "Match Reasons",
    "Evidence URL",
    "Verified At",
    "Provider",
    "Model",
    "Run ID",
    "Eligibility",
    "Application Method",
    "Error",
)

SHEET_COLUMNS: tuple[str, ...] = EXISTING_COMPANIES_COLUMNS + ADDED_RESEARCH_COLUMNS

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE
)


class SchemaValidationError(ValueError):
    """Raised when model output or pipeline payloads fail schema validation."""


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _require_non_empty(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise SchemaValidationError(f"{field_name} must be a non-empty string")


def _require_range(value: int, low: int, high: int, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not (low <= value <= high):
        raise SchemaValidationError(f"{field_name} must be an integer between {low} and {high}")


@pydantic_dataclass
class CandidateURL:
    """A bounded discovery queue item representing a candidate job posting."""

    url: str
    company: str
    source: str
    careers_url: str = ""
    website: str = ""
    job_id: str = ""
    title_hint: str = ""
    location_hint: str = ""
    posted_at: str = ""
    query: str = ""
    prefetched_text: str = ""
    prefetched_email: str = ""

    def __post_init__(self) -> None:
        _require_non_empty(self.url, "url")
        _require_non_empty(self.company, "company")
        _require_non_empty(self.source, "source")


@pydantic_dataclass
class FetchedPage:
    """Sanitized source page returned by fetch(url)."""

    url: str
    canonical_url: str
    status_code: int
    content_type: str
    title: str
    text: str
    emails_found: list[str]
    json_ld: dict[str, Any] | None = None
    fetched_at: str = std_dataclasses.field(default_factory=utc_now_iso)


@pydantic_dataclass
class JobExtraction:
    """Structured extraction output produced by the fast screening model."""

    company: str
    role: str
    job_id: str = ""
    is_open: bool = True
    eligibility: EligibilityStatus = "unknown"
    eligibility_evidence: str = ""
    location: str = ""
    location_evidence: str = ""
    posted_at: str = ""
    skills_matched: list[str] = std_dataclasses.field(default_factory=list)
    skills_evidence: str = ""
    contact_email: str = ""
    contact_evidence: str = ""
    application_method: ApplicationMethod = "unknown"
    summary: str = ""

    def __post_init__(self) -> None:
        _require_non_empty(self.company, "company")
        _require_non_empty(self.role, "role")
        if self.eligibility not in ("eligible", "ineligible", "unknown"):
            raise SchemaValidationError(f"Invalid eligibility: {self.eligibility}")
        if self.application_method not in ("email", "portal", "unknown"):
            raise SchemaValidationError(
                f"Invalid application_method: {self.application_method}"
            )
        if self.contact_email and not _EMAIL_RE.match(self.contact_email.strip()):
            raise SchemaValidationError(f"Invalid contact_email format: {self.contact_email}")


@pydantic_dataclass
class ScoreBreakdown:
    """Evidence-backed 100-point match score breakdown."""

    skills: int
    role_alignment: int
    eligibility: int
    location: int
    recency: int

    def __post_init__(self) -> None:
        _require_range(self.skills, 0, 40, "skills")
        _require_range(self.role_alignment, 0, 25, "role_alignment")
        _require_range(self.eligibility, 0, 20, "eligibility")
        _require_range(self.location, 0, 10, "location")
        _require_range(self.recency, 0, 5, "recency")

    @property
    def total(self) -> int:
        return (
            self.skills
            + self.role_alignment
            + self.eligibility
            + self.location
            + self.recency
        )


@pydantic_dataclass
class MatchEvaluation:
    """Final evidence-based match evaluation from Nemotron scoring."""

    is_open: bool
    eligibility: EligibilityStatus
    score_breakdown: ScoreBreakdown
    total_score: int
    skills_evidence: str
    role_evidence: str
    eligibility_evidence: str
    location_evidence: str
    recency_evidence: str
    match_reasons: list[str]
    recommended_status: Literal["qualified", "review", "rejected"]
    verified_contact_email: str = ""
    contact_evidence: str = ""
    application_method: ApplicationMethod = "portal"
    rejection_reason: str = ""

    def __post_init__(self) -> None:
        _require_range(self.total_score, 0, 100, "total_score")
        if self.eligibility not in ("eligible", "ineligible", "unknown"):
            raise SchemaValidationError(f"Invalid eligibility: {self.eligibility}")
        if self.recommended_status not in ("qualified", "review", "rejected"):
            raise SchemaValidationError(
                f"Invalid recommended_status: {self.recommended_status}"
            )
        if self.application_method not in ("email", "portal", "unknown"):
            raise SchemaValidationError(
                f"Invalid application_method: {self.application_method}"
            )
        if self.verified_contact_email and not _EMAIL_RE.match(
            self.verified_contact_email.strip()
        ):
            raise SchemaValidationError(
                f"Invalid verified_contact_email: {self.verified_contact_email}"
            )
        if self.total_score != self.score_breakdown.total:
            raise SchemaValidationError(
                f"total_score ({self.total_score}) does not match breakdown sum ({self.score_breakdown.total})"
            )


@pydantic_dataclass
class JobRecord:
    """Normalized pipeline job record mapped to the Google Sheet contract."""

    company: str
    website: str
    role: str
    email: str
    source: str
    careers_url: str
    discovered: str
    approved: str
    status: str
    sent_at: str
    job_id: str
    match_score: int
    match_reasons: str
    evidence_url: str
    verified_at: str
    provider: str
    model: str
    run_id: str
    eligibility: str
    application_method: str
    error: str = ""

    def to_sheet_row(self) -> list[str]:
        """Serialize record into exact SHEET_COLUMNS order."""
        return [
            self.company,
            self.website,
            self.role,
            self.email,
            self.source,
            self.careers_url,
            self.discovered,
            self.approved,
            self.status,
            self.sent_at,
            self.job_id,
            str(self.match_score),
            self.match_reasons,
            self.evidence_url,
            self.verified_at,
            self.provider,
            self.model,
            self.run_id,
            self.eligibility,
            self.application_method,
            self.error,
        ]

    @classmethod
    def from_sheet_row(cls, row: list[str]) -> "JobRecord":
        """Parse a row aligned to SHEET_COLUMNS."""
        padded = list(row) + [""] * max(0, len(SHEET_COLUMNS) - len(row))
        score_raw = padded[11].strip()
        score = int(score_raw) if score_raw.isdigit() else 0
        return cls(
            company=padded[0],
            website=padded[1],
            role=padded[2],
            email=padded[3],
            source=padded[4],
            careers_url=padded[5],
            discovered=padded[6],
            approved=padded[7],
            status=padded[8],
            sent_at=padded[9],
            job_id=padded[10],
            match_score=score,
            match_reasons=padded[12],
            evidence_url=padded[13],
            verified_at=padded[14],
            provider=padded[15],
            model=padded[16],
            run_id=padded[17],
            eligibility=padded[18],
            application_method=padded[19],
            error=padded[20],
        )


@pydantic_dataclass
class ResearchCheckpoint:
    """Durable cursor and deduplication state persisted across runs."""

    query_cursor: int = 0
    seen_urls: list[str] = std_dataclasses.field(default_factory=list)
    evaluated_keys: list[str] = std_dataclasses.field(default_factory=list)
    last_run_id: str = ""
    updated_at: str = std_dataclasses.field(default_factory=utc_now_iso)


@pydantic_dataclass
class RunMetrics:
    """Per-run execution telemetry for reporting and 7-day evaluation."""

    run_id: str
    run_url: str = ""
    mode: str = "research-only"
    status: str = "pending"  # completed | completed_zero_results | partial_failure | failed
    started_at: str = std_dataclasses.field(default_factory=utc_now_iso)
    finished_at: str = ""
    duration_seconds: float = 0.0
    queries_executed: int = 0
    fetched_pages: int = 0
    verified_jobs: int = 0
    matches: int = 0
    review_leads: int = 0
    rejected_jobs: int = 0
    duplicates: int = 0
    rows_written: int = 0
    actual_accepted_emails: int = 0
    dry_run_candidates: int = 0
    portal_only_leads: int = 0
    remaining_backlog: int = 0
    model_usage: dict[str, dict[str, int]] = std_dataclasses.field(default_factory=dict)
    errors: list[str] = std_dataclasses.field(default_factory=list)


def strip_json_fences(raw_text: str) -> str:
    """Strip optional markdown code fences surrounding a JSON response."""
    match = _CODE_FENCE_RE.match(raw_text.strip())
    if match:
        return match.group(1).strip()
    return raw_text.strip()


def _coerce_value(value: Any, target_type: Any, field_name: str) -> Any:
    """Validate and construct nested dataclass/list/literal values when Pydantic is absent."""
    origin = get_origin(target_type)
    args = get_args(target_type)

    if origin is Literal:
        if value not in args:
            raise SchemaValidationError(f"{field_name} must be one of {args}, got {value!r}")
        return value
    if origin is list:
        if not isinstance(value, list):
            raise SchemaValidationError(f"{field_name} must be a list")
        elem_type = args[0] if args else Any
        return [_coerce_value(item, elem_type, f"{field_name}[]") for item in value]
    if origin is dict:
        if not isinstance(value, dict):
            raise SchemaValidationError(f"{field_name} must be a dict")
        return value
    if std_dataclasses.is_dataclass(target_type):
        if not isinstance(value, dict):
            raise SchemaValidationError(f"{field_name} must be an object")
        return _construct_dataclass(target_type, value)
    if target_type is bool:
        if not isinstance(value, bool):
            raise SchemaValidationError(f"{field_name} must be a bool")
        return value
    if target_type is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise SchemaValidationError(f"{field_name} must be an int")
        return value
    if target_type is str:
        if not isinstance(value, str):
            raise SchemaValidationError(f"{field_name} must be a str")
        return value
    return value


def _construct_dataclass(cls: type[T], data: dict[str, Any]) -> T:
    hints = get_type_hints(cls)
    field_names = {f.name for f in std_dataclasses.fields(cls)}
    unknown = set(data.keys()) - field_names
    if unknown:
        raise SchemaValidationError(f"Unexpected fields for {cls.__name__}: {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for field in std_dataclasses.fields(cls):
        if field.name in data:
            kwargs[field.name] = _coerce_value(
                data[field.name], hints.get(field.name, Any), field.name
            )
        elif (
            field.default is std_dataclasses.MISSING
            and field.default_factory is std_dataclasses.MISSING
        ):
            raise SchemaValidationError(f"Missing required field {field.name} for {cls.__name__}")
    return cls(**kwargs)


def validate_model_json(model_cls: type[T], raw_text: str) -> T:
    """Parse and strictly validate LLM JSON output against a schema model."""
    cleaned = strip_json_fences(raw_text)
    if not cleaned:
        raise SchemaValidationError("Empty response when expecting JSON")
    if HAS_PYDANTIC and TypeAdapter is not None:
        try:
            adapter = TypeAdapter(model_cls)
            return adapter.validate_json(cleaned)
        except (PydanticValidationError, ValueError) as exc:
            raise SchemaValidationError(str(exc)) from exc
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise SchemaValidationError(f"Invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise SchemaValidationError("Top-level JSON value must be an object")
    return _construct_dataclass(model_cls, parsed)


def to_dict(obj: Any) -> Any:
    """Convert dataclasses recursively into JSON-serializable Python primitives."""
    if std_dataclasses.is_dataclass(obj):
        return std_dataclasses.asdict(obj)
    if isinstance(obj, list):
        return [to_dict(item) for item in obj]
    if isinstance(obj, dict):
        return {k: to_dict(v) for k, v in obj.items()}
    return obj
