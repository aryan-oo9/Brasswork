"""Shared data models and canonical constants for Brasswork."""

from dataclasses import dataclass, field

TAGS: tuple[str, ...] = (
    "woodworking",
    "electronics",
    "3d_printing",
    "laser_cutting",
    "textiles",
    "metalwork",
    "software",
    "repair",
)

CHECKS: tuple[str, ...] = (
    "area_open",
    "age",
    "induction",
    "availability",
)

RESULTS: tuple[str, ...] = (
    "pass",
    "fail",
    "unclear",
)

ACTIONS: tuple[str, ...] = (
    "book_induction",
    "ask_for_information",
    "decline",
)


@dataclass
class Reject:
    """Record of an input line rejected during ingestion."""

    line_number: int
    application_id: str
    reason: str


@dataclass
class Area:
    """Makerspace work area configuration and rules from areas.json."""

    area_id: str
    name: str
    min_age: int
    guardian_below: int
    induction: str
    open_slots: list[tuple[str, str, str]] = field(default_factory=list)
    status: str = "open"
    capacity: int | None = None
    closed_until: str | None = None
    note: str = ""


@dataclass
class Application:
    """Parsed makerspace application record with tolerant optional fields."""

    application_id: str
    line_number: int = 0
    submitted_at: str = ""
    channel: str = ""
    applicant_name: str = ""
    email: str = ""
    phone: str = ""
    date_of_birth: str = ""
    stated_age: int | None = None
    guardian: dict[str, str] | None = None
    requested_areas: list[str] = field(default_factory=list)
    availability_timezone: str | None = None
    availability_windows: list[dict[str, str]] = field(default_factory=list)
    availability_notes: str = ""
    experience: str = ""
    project_idea: str = ""
    inductions: list[dict[str, str]] = field(default_factory=list)
    emergency_contact: dict[str, str] | None = None
    issues: list[str] = field(default_factory=list)


@dataclass
class RuleResult:
    """Result of one deterministic rule check for one requested area."""

    application_id: str
    area_id: str
    check: str
    result: str
    detail: str
