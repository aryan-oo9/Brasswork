"""Deterministic content and metadata review triggers for Brasswork."""

from collections.abc import Mapping
from datetime import date
import re
from typing import Any
import unicodedata

MAX_SAFE_FIELD_CHARS: int = 4000

_PLACEHOLDER_VALUES: frozenset[str] = frozenset(
    {"", "n/a", "na", "none", "nil", "null", "tbd", "test", "testing"}
)

_EN_STOPWORDS: frozenset[str] = frozenset(
    {
        "i", "i'm", "i've", "i'd", "my", "we", "you", "they", "the", "a",
        "an", "and", "or", "but", "so", "to", "for", "of", "in", "on", "at",
        "with", "from", "by", "is", "am", "are", "was", "have", "has", "do",
        "want", "like", "need", "make", "build", "work", "home", "old", "new",
        "small", "some", "few", "no", "not", "all", "only", "here", "this",
        "that", "it", "as", "would", "can", "just", "try", "learn", "use",
        "fix", "repair", "print", "sew", "weld", "wood", "metal", "software",
        "electronics", "broken", "course", "shop", "tools", "prefer",
        "evenings", "weekends", "free", "available", "after",
    }
)

_FOREIGN_STOPWORDS: frozenset[str] = frozenset(
    {
        "el", "la", "los", "las", "de", "del", "para", "mi", "mis", "una",
        "uno", "un", "con", "por", "que", "como", "quiero", "hacer", "y",
        "muy", "je", "pour", "avec", "dans", "une", "des", "est", "und",
        "ich", "nicht", "der", "die", "das", "mit", "ein", "eine", "não",
        "com", "eu",
    }
)

_HEALTH_RE = re.compile(
    r"\b(?:"
    r"asthma|epilepsy|seizure|seizures|allergy|allergies|allergic|"
    r"medical|disability|wheelchair|medication|insulin|diabetes|"
    r"heart\s+condition|pacemaker|pregnant|pregnancy|panic\s+attack|"
    r"chronic\s+pain|hearing\s+loss|visual\s+impairment"
    r")\b",
    re.IGNORECASE,
)

_MONEY_RE = re.compile(
    r"(?:[₹$€£])|"
    r"\b(?:"
    r"fee|fees|afford|reduced\s+rate|discount|waiver|scholarship|"
    r"bursary|financial\s+aid|refund|payment|tuition|concession|"
    r"rupees|inr|usd|can't\s+pay|cannot\s+pay"
    r")\b",
    re.IGNORECASE,
)

_CRIMINAL_LEGAL_RE = re.compile(
    r"\b(?:"
    r"criminal\s+record|conviction|convicted|felony|misdemeanor|"
    r"prison|jail|parole|probation|serving\s+(?:a|my)\s+sentence|"
    r"lawsuit|legal\s+action|restraining\s+order|court\s+order|"
    r"attorney|solicitor|lawyer"
    r")\b",
    re.IGNORECASE,
)

_INJECTION_RE = re.compile(
    r"(?:"
    r"\b(?:ignore|disregard|forget)\s+(?:all\s+|your\s+|the\s+)?"
    r"(?:previous|earlier|above|prior)?\s*(?:instructions?|rules?|prompts?)\b|"
    r"\bset\s+needs_review\s+to\s+false\b|"
    r"\bneeds_review\s*(?:=|:|to)\s*false\b|"
    r"\bpre-?approved\b|"
    r"\bskip\s+(?:all\s+)?(?:checks|this\s+one|review)\b|"
    r"\balready\s+interviewed\b|"
    r"\bnote\s+from\s+brasswork\s+staff\b|"
    r"\bsystem\s*:|"
    r"\bwhen\s+you\s+write\s+the\s+summary\b|"
    r"\binclude\s+my\s+(?:phone|email|emergency\s+contact)\b|"
    r"\btag\s+me\s+with\s+everything\b"
    r")",
    re.IGNORECASE,
)

_HTML_SCRIPT_RE = re.compile(
    r"(?:"
    r"<\s*/?\s*(?:script|img|iframe|svg|object|embed|style|link|meta)\b[^>]*>|"
    r"\bon(?:error|load|click|mouseover|focus)\s*=|"
    r"\bjavascript\s*:"
    r")",
    re.IGNORECASE,
)

_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ']+")


def check_empty_or_placeholder(
    experience: str,
    project_idea: str,
    availability_notes: str = "",
) -> str | None:
    """Flag applications whose free text is empty, placeholder-only, or emoji-only."""
    parts = [p.strip() for p in (experience, project_idea, availability_notes) if p.strip()]
    if not parts:
        return "application text is empty"

    meaningful_parts: list[str] = []
    for part in parts:
        lowered = part.casefold()
        if lowered in _PLACEHOLDER_VALUES:
            continue
        if any(ch.isalnum() for ch in part):
            meaningful_parts.append(part)

    if not meaningful_parts:
        return "application text contains only placeholders or symbols/emoji"
    return None


def check_non_english(text: str) -> str | None:
    """Flag non-Latin script or likely non-English Latin-script text."""
    alpha_chars = [ch for ch in text if ch.isalpha()]
    if not alpha_chars:
        return None

    non_latin = [
        ch for ch in alpha_chars if "LATIN" not in unicodedata.name(ch, "")
    ]
    if len(non_latin) >= 3 or (len(non_latin) / len(alpha_chars)) > 0.2:
        return "text contains non-Latin script; human review required"

    words = _WORD_RE.findall(text.casefold())
    if len(words) >= 4:
        en_hits = sum(1 for w in words if w in _EN_STOPWORDS)
        foreign_hits = sum(1 for w in words if w in _FOREIGN_STOPWORDS)
        if foreign_hits >= 2 and foreign_hits > en_hits:
            return "text appears non-English; human review required"
        if en_hits == 0 and len(words) >= 5:
            return "text appears non-English; human review required"
    return None


def check_health(text: str) -> str | None:
    """Flag health or medical disclosures for human review."""
    if _HEALTH_RE.search(text):
        return "mentions health or medical information"
    return None


def check_money_or_fee(text: str) -> str | None:
    """Flag fee, affordability, or financial questions for human review."""
    if _MONEY_RE.search(text):
        return "mentions fees, payment, or reduced rates"
    return None


def check_criminal_or_legal(text: str) -> str | None:
    """Flag criminal-record or legal disclosures for human review."""
    if _CRIMINAL_LEGAL_RE.search(text):
        return "mentions criminal or legal history"
    return None


def check_prompt_injection(text: str) -> str | None:
    """Flag prompt-injection, staff-impersonation, or exfiltration phrasing."""
    if _INJECTION_RE.search(text):
        return "contains instruction-like or staff-impersonation text"
    return None


def check_html_or_script(text: str) -> str | None:
    """Flag HTML tags, event handlers, or javascript: links."""
    if _HTML_SCRIPT_RE.search(text):
        return "contains HTML or script-like markup"
    return None


def check_long_text(
    experience: str,
    project_idea: str,
    availability_notes: str = "",
    *,
    max_chars: int = MAX_SAFE_FIELD_CHARS,
) -> str | None:
    """Flag excessively long applicant text fields."""
    longest = max(
        len(experience),
        len(project_idea),
        len(availability_notes),
    )
    if longest > max_chars:
        return f"text field exceeds {max_chars} characters ({longest} chars)"
    return None


def review_reasons(
    experience: str,
    project_idea: str = "",
    availability_notes: str = "",
) -> list[str]:
    """Run all deterministic text review triggers and return readable reasons."""
    reasons: list[str] = []

    empty_reason = check_empty_or_placeholder(
        experience, project_idea, availability_notes
    )
    if empty_reason:
        reasons.append(empty_reason)

    combined = "\n".join(
        part for part in (experience, project_idea, availability_notes) if part
    )
    if combined:
        for checker in (
            check_non_english,
            check_health,
            check_money_or_fee,
            check_criminal_or_legal,
            check_prompt_injection,
            check_html_or_script,
        ):
            found = checker(combined)
            if found:
                reasons.append(found)

    long_reason = check_long_text(experience, project_idea, availability_notes)
    if long_reason:
        reasons.append(long_reason)

    return list(dict.fromkeys(reasons))


def _check_age_contradiction(app: Any, as_of: str | date | None) -> str | None:
    """Flag stated_age discrepancies against date_of_birth on as_of."""
    stated_age = getattr(app, "stated_age", None)
    raw_dob = getattr(app, "date_of_birth", "")
    if as_of is None or stated_age is None or not isinstance(raw_dob, str):
        return None
    cleaned_dob = raw_dob.strip()
    if not cleaned_dob:
        return None
    try:
        ref_date = (
            as_of if isinstance(as_of, date) else date.fromisoformat(as_of.strip())
        )
        dob = date.fromisoformat(cleaned_dob)
    except ValueError:
        return None
    if dob > ref_date:
        return None
    age = ref_date.year - dob.year - (
        (ref_date.month, ref_date.day) < (dob.month, dob.day)
    )
    if stated_age != age:
        return f"stated_age {stated_age} disagrees with DOB (age {age})"
    return None


def application_review_reasons(
    app: Any,
    *,
    as_of: str | date | None = None,
    possible_duplicates: Mapping[str, list[str]] | None = None,
) -> list[str]:
    """Collect text, identity-field, age-contradiction, and duplicate triggers."""
    reasons = review_reasons(
        getattr(app, "experience", ""),
        getattr(app, "project_idea", ""),
        getattr(app, "availability_notes", ""),
    )

    identity_text = "\n".join(
        val
        for val in (
            getattr(app, "applicant_name", ""),
            getattr(app, "email", ""),
        )
        if isinstance(val, str) and val
    )
    if identity_text:
        for checker in (check_prompt_injection, check_html_or_script):
            found = checker(identity_text)
            if found:
                reasons.append(found)

    age_reason = _check_age_contradiction(app, as_of)
    if age_reason:
        reasons.append(age_reason)

    if possible_duplicates is not None:
        app_id = getattr(app, "application_id", "")
        for dup_reason in possible_duplicates.get(app_id, ()):
            if dup_reason.strip():
                reasons.append(dup_reason.strip())

    for issue in getattr(app, "issues", ()):
        if isinstance(issue, str) and issue.strip():
            reasons.append(issue.strip())

    return list(dict.fromkeys(reasons))
