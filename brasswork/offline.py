"""Deterministic rule-based offline drafter for Brasswork."""

from collections.abc import Mapping
import re
from typing import Any

from brasswork.models import TAGS, Application, Area

_SOURCE_FIELDS: tuple[tuple[str, str], ...] = (
    ("experience", "experience"),
    ("project_idea", "project_idea"),
    ("availability.notes", "availability_notes"),
)

_TAG_KEYWORDS: dict[str, tuple[str, ...]] = {
    "woodworking": (
        "woodworking",
        "woodwork",
        "woodshop",
        "wooden",
        "carpentry",
        "carpenter",
        "timber",
        "lumber",
        "joinery",
        "sawdust",
        "bookshelf",
        "workbench",
        "furniture",
        "wood",
    ),
    "electronics": (
        "electronics",
        "electronic",
        "solder",
        "soldering",
        "arduino",
        "pcb",
        "circuit",
        "circuits",
        "breadboard",
        "multimeter",
        "sensor",
        "sensors",
        "microcontroller",
        "led",
        "leds",
        "battery",
        "radio",
        "radios",
    ),
    "3d_printing": (
        "3d printing",
        "3d-printing",
        "3d printer",
        "3d printers",
        "3d print",
        "3d prints",
        "printer",
        "printers",
        "printing",
        "filament",
        "pla",
        "petg",
        "slicer",
        "cad",
    ),
    "laser_cutting": (
        "laser cutting",
        "laser-cutting",
        "laser cutter",
        "laser engraver",
        "laser",
        "acrylic",
    ),
    "textiles": (
        "textiles",
        "textile",
        "sewing",
        "sew",
        "sews",
        "knit",
        "knitting",
        "crochet",
        "embroidery",
        "embroider",
        "quilt",
        "quilting",
        "fabric",
        "pattern cutting",
        "overlocker",
        "tailoring",
    ),
    "metalwork": (
        "metalwork",
        "metalworking",
        "metal shop",
        "metal",
        "weld",
        "welding",
        "mig",
        "tig",
        "steel",
        "aluminium",
        "aluminum",
        "fabrication",
        "sheet metal",
        "forging",
        "brazing",
    ),
    "software": (
        "software",
        "python",
        "javascript",
        "typescript",
        "code",
        "coding",
        "programming",
        "programmer",
        "script",
        "scripts",
        "firmware",
        "automation",
        "dashboard",
        "micropython",
    ),
    "repair": (
        "repair",
        "repairs",
        "repairing",
        "fix",
        "fixes",
        "fixing",
        "broken",
        "mend",
        "mending",
    ),
}

_TAG_PATTERNS: dict[str, re.Pattern[str]] = {
    tag: re.compile(
        r"\b(?:" + "|".join(re.escape(kw) for kw in keywords) + r")\b",
        re.IGNORECASE,
    )
    for tag, keywords in _TAG_KEYWORDS.items()
}

_TAG_TO_AREA_ID: dict[str, str] = {
    "woodworking": "WOOD",
    "electronics": "ELEC",
    "3d_printing": "PRINT3D",
    "laser_cutting": "LASER",
    "textiles": "TEXT",
    "metalwork": "METAL",
}

_SENTENCE_RE = re.compile(r"[^.!?\n]+[.!?]?")
_CLAUSE_SPLIT_RE = re.compile(r"[,;]+|\b(?:but|so|however|instead|whereas)\b", re.IGNORECASE)
_NEGATION_RE = re.compile(
    r"\b(?:don't|do not|doesn't|does not|didn't|did not|never|not|no)\s+"
    r"(?:want|need|like|plan|intend|interested)\b"
    r"|\bno\s+interest\b"
    r"|\bday\s+job\b"
    r"|\bavoid(?:ing)?\b",
    re.IGNORECASE,
)


def _iter_sentences(text: str) -> list[str]:
    """Split text into trimmed exact-substring sentences."""
    sentences: list[str] = []
    for match in _SENTENCE_RE.finditer(text):
        sentence = match.group(0).strip()
        if sentence:
            sentences.append(sentence)
    return sentences


def _positive_clauses(sentence: str) -> list[str]:
    """Return non-negated clauses from a sentence."""
    clauses = [part.strip() for part in _CLAUSE_SPLIT_RE.split(sentence) if part.strip()]
    return [clause for clause in clauses if not _NEGATION_RE.search(clause)]


def draft_offline(
    app: Application,
    areas: Mapping[str, Area],
) -> dict[str, Any]:
    """Generate a raw deterministic draft dictionary using text fields only."""
    found_tags: list[str] = []
    seen_tags: set[str] = set()
    evidence: list[dict[str, str]] = []
    seen_evidence: set[tuple[str, str]] = set()

    field_values = {
        "experience": app.experience,
        "project_idea": app.project_idea,
        "availability.notes": app.availability_notes,
    }

    for field_name, _attr in _SOURCE_FIELDS:
        text = field_values[field_name]
        if not text:
            continue
        for sentence in _iter_sentences(text):
            positive_text = " ".join(_positive_clauses(sentence))
            if not positive_text:
                continue
            matched_in_sentence = False
            for tag in TAGS:
                if _TAG_PATTERNS[tag].search(positive_text):
                    matched_in_sentence = True
                    if tag not in seen_tags:
                        seen_tags.add(tag)
                        found_tags.append(tag)
            if matched_in_sentence:
                ev_key = (field_name, sentence)
                if ev_key not in seen_evidence:
                    seen_evidence.add(ev_key)
                    evidence.append({"field": field_name, "quote": sentence})

    suggested_areas: list[dict[str, str]] = []
    seen_area_ids: set[str] = set()
    for tag in found_tags:
        area_id = _TAG_TO_AREA_ID.get(tag)
        if area_id and area_id in areas and area_id not in seen_area_ids:
            seen_area_ids.add(area_id)
            area_name = areas[area_id].name
            suggested_areas.append(
                {
                    "area_id": area_id,
                    "reason": f"Applicant text matched '{tag}' ({area_name}).",
                }
            )

    if found_tags:
        tag_list = ", ".join(tag.replace("_", " ") for tag in found_tags)
        summary = f"Applicant describes interest or experience in {tag_list}."
    else:
        summary = (
            "Applicant submitted free-text responses with no matching workshop "
            "keywords."
        )

    questions: list[str] = []
    if not found_tags:
        questions.append(
            "Ask the applicant which workshop areas and tools they plan to use."
        )
    if app.availability_notes.strip():
        questions.append("Review the applicant's scheduling notes.")

    return {
        "application_id": app.application_id,
        "tags": found_tags,
        "summary": summary,
        "suggested_areas": suggested_areas,
        "evidence": evidence,
        "questions_for_staff": questions,
        "needs_review": False,
        "review_reasons": [],
    }
