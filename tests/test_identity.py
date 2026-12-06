"""Tests for brasswork.identity normalisation functions."""

from pathlib import Path

from brasswork.identity import (
    normalise_email,
    normalise_name,
    normalise_phone,
    resolve,
)
from brasswork.ingest import read_applications
from brasswork.models import Application

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def test_normalise_name_cases_and_whitespace() -> None:
    """Name normalisation folds case, trims, and collapses internal whitespace."""
    assert normalise_name("Zoya Menon") == "zoya menon"
    assert normalise_name("  ZOYA   MENON \t\n ") == "zoya menon"
    assert normalise_name("Straße") == "strasse"


def test_normalise_name_unicode_nfkc_and_invisible_chars() -> None:
    """Name normalisation applies NFKC and removes U+200B format characters."""
    assert normalise_name("Zoya\u200b Menon") == "zoya menon"
    assert normalise_name("\ufeffＡｌｉｃｅ\u200d  Rao") == "alice rao"
    assert normalise_name("Soﬁa") == "sofia"


def test_normalise_name_preserves_non_english_scripts() -> None:
    """Non-English scripts stay intact and comparable rather than stripped."""
    assert normalise_name("आर्यन   शर्मा") == "आर्यन शर्मा"
    assert normalise_name("  José García ") == "josé garcía"


def test_normalise_name_blank_and_missing() -> None:
    """Blank, whitespace-only, format-only, and None inputs become empty string."""
    assert normalise_name("") == ""
    assert normalise_name("   \t\n ") == ""
    assert normalise_name("\u200b\ufeff") == ""
    assert normalise_name(None) == ""


def test_normalise_email_cases_invisible_spaces_and_punctuation() -> None:
    """Email normalisation strips spaces/format chars while keeping punctuation."""
    assert normalise_email("  ZOYA.MENON66\u200b@EXAMPLE.COM ") == (
        "zoya.menon66@example.com"
    )
    assert normalise_email("user+tag_1.dev@sub-domain.org") == (
        "user+tag_1.dev@sub-domain.org"
    )
    assert normalise_email("alice @ example.com") == "alice@example.com"


def test_normalise_email_blank_and_missing() -> None:
    """Blank and missing emails return empty string."""
    assert normalise_email("") == ""
    assert normalise_email("   ") == ""
    assert normalise_email("\u200b") == ""
    assert normalise_email(None) == ""


def test_normalise_phone_four_formats_match() -> None:
    """All four documented phone formats normalise to the same 10-digit key."""
    variants = [
        "+917000726871",
        "+91 70007 26871",
        "07000726871",
        "70007-26871",
    ]
    normalised = [normalise_phone(v) for v in variants]
    assert normalised == ["7000726871"] * 4


def test_normalise_phone_blank_missing_and_non_digits() -> None:
    """Blank, None, and punctuation/letter-only phone inputs return empty string."""
    assert normalise_phone("") == ""
    assert normalise_phone("   ") == ""
    assert normalise_phone(None) == ""
    assert normalise_phone("not-a-phone---") == ""


def test_normalisation_does_not_mutate_application() -> None:
    """Normalising an Application's fields leaves original values untouched."""
    app = Application(
        application_id="APP-1",
        applicant_name="  Zoya\u200b  Menon ",
        email="ZOYA.MENON66\u200b@EXAMPLE.COM",
        phone="+91 70007 26871",
    )

    assert normalise_name(app.applicant_name) == "zoya menon"
    assert normalise_email(app.email) == "zoya.menon66@example.com"
    assert normalise_phone(app.phone) == "7000726871"

    assert app.applicant_name == "  Zoya\u200b  Menon "
    assert app.email == "ZOYA.MENON66\u200b@EXAMPLE.COM"
    assert app.phone == "+91 70007 26871"


def test_real_dataset_zoya_menon_emails_normalise_equal() -> None:
    """Zoya Menon's two submissions in applications.jsonl normalise to the same email."""
    apps, _ = read_applications(DATA_DIR / "applications.jsonl")
    by_id = {app.application_id: app for app in apps}

    older = by_id["APP-76366"]
    newer = by_id["APP-24485"]

    assert normalise_name(older.applicant_name) == normalise_name(newer.applicant_name)
    assert normalise_email(older.email) == normalise_email(newer.email)
    assert normalise_email(newer.email) == "zoya.menon66@example.com"


def test_blank_normalised_values_are_empty_strings() -> None:
    """Two blank values normalise to '' (which callers must never treat as a match)."""
    assert normalise_email("") == ""
    assert normalise_email(None) == ""
    assert normalise_phone("   ") == ""
    assert normalise_phone(None) == ""


def _make_app(
    app_id: str,
    *,
    line_number: int = 1,
    submitted_at: str = "2026-11-10T10:00:00+05:30",
    name: str = "Asha Rao",
    email: str = "",
    phone: str = "",
    dob: str = "1995-03-07",
) -> Application:
    """Build a synthetic Application for identity resolution tests."""
    return Application(
        application_id=app_id,
        line_number=line_number,
        submitted_at=submitted_at,
        applicant_name=name,
        email=email,
        phone=phone,
        date_of_birth=dob,
    )


def test_resolve_merges_same_name_with_email_or_phone() -> None:
    """Same normalised name + matching email or phone merges into latest."""
    a1 = _make_app(
        "APP-1",
        line_number=1,
        submitted_at="2026-11-01T10:00:00+05:30",
        name="Asha Rao",
        email="ASHA@EXAMPLE.ORG",
        phone="70001-11111",
    )
    a2 = _make_app(
        "APP-2",
        line_number=2,
        submitted_at="2026-11-05T10:00:00+05:30",
        name="  asha   rao ",
        email="asha\u200b@example.org",
        phone="70009-99999",
    )
    b1 = _make_app(
        "APP-3",
        line_number=3,
        submitted_at="2026-11-02T10:00:00+05:30",
        name="Bala Sen",
        email="b1@example.org",
        phone="+91 70002 22222",
    )
    b2 = _make_app(
        "APP-4",
        line_number=4,
        submitted_at="2026-11-06T10:00:00+05:30",
        name="Bala Sen",
        email="b2@example.org",
        phone="07000222222",
    )

    current, superseded, warnings = resolve([a1, a2, b1, b2])

    assert [app.application_id for app in current] == ["APP-2", "APP-4"]
    assert superseded == [("APP-1", "APP-2"), ("APP-3", "APP-4")]
    assert warnings == {}


def test_resolve_different_names_do_not_merge_even_with_shared_contact() -> None:
    """Shared email or shared phone with different names stays unmerged and warns."""
    sib1 = _make_app(
        "APP-1",
        line_number=1,
        name="Kiran Kulkarni",
        email="family@example.net",
        phone="70001-11111",
        dob="2011-03-23",
    )
    sib2 = _make_app(
        "APP-2",
        line_number=2,
        name="Divya Kulkarni",
        email="family@example.net",
        phone="70002-22222",
        dob="2013-09-29",
    )
    ph1 = _make_app(
        "APP-3",
        line_number=3,
        name="Ravi Verma",
        email="ravi@example.org",
        phone="70003-33333",
        dob="1990-01-01",
    )
    ph2 = _make_app(
        "APP-4",
        line_number=4,
        name="Neha Verma",
        email="neha@example.org",
        phone="+91 70003 33333",
        dob="1992-02-02",
    )

    current, superseded, warnings = resolve([sib1, sib2, ph1, ph2])

    assert [app.application_id for app in current] == [
        "APP-1",
        "APP-2",
        "APP-3",
        "APP-4",
    ]
    assert superseded == []
    assert warnings == {
        "APP-1": ["possible duplicate of APP-2"],
        "APP-2": ["possible duplicate of APP-1"],
        "APP-3": ["possible duplicate of APP-4"],
        "APP-4": ["possible duplicate of APP-3"],
    }


def test_resolve_blank_contacts_never_match() -> None:
    """Two people with the same name and blank contact details do not merge."""
    a = _make_app("APP-1", line_number=1, name="Asha Rao", email="", phone="", dob="")
    b = _make_app("APP-2", line_number=2, name="Asha Rao", email="", phone="", dob="")

    current, superseded, warnings = resolve([a, b])

    assert [app.application_id for app in current] == ["APP-1", "APP-2"]
    assert superseded == []
    assert warnings == {}


def test_resolve_contradictory_dob_blocks_merge_while_missing_dob_allows() -> None:
    """Contradictory DOBs block merging; missing DOB does not contradict."""
    a = _make_app(
        "APP-1",
        line_number=1,
        name="Asha Rao",
        email="asha@example.org",
        dob="1995-03-07",
    )
    b_conflict = _make_app(
        "APP-2",
        line_number=2,
        name="Asha Rao",
        email="asha@example.org",
        dob="1996-03-07",
    )
    c_missing_dob = _make_app(
        "APP-3",
        line_number=3,
        submitted_at="2026-11-12T10:00:00+05:30",
        name="Asha Rao",
        email="asha@example.org",
        dob="",
    )

    current_conflict, sup_conflict, _ = resolve([a, b_conflict])
    assert [app.application_id for app in current_conflict] == ["APP-1", "APP-2"]
    assert sup_conflict == []

    current_missing, sup_missing, _ = resolve([a, c_missing_dob])
    assert [app.application_id for app in current_missing] == ["APP-3"]
    assert sup_missing == [("APP-1", "APP-3")]


def test_resolve_transitive_chain_and_order_independence() -> None:
    """A three-app chain (A~B via email, B~C via phone) resolves identically reversed."""
    a = _make_app(
        "APP-1",
        line_number=1,
        submitted_at="2026-11-01T10:00:00+05:30",
        name="Asha Rao",
        email="asha1@example.org",
        phone="70001-11111",
    )
    b = _make_app(
        "APP-2",
        line_number=2,
        submitted_at="2026-11-02T10:00:00+05:30",
        name="Asha Rao",
        email="asha1@example.org",
        phone="70002-22222",
    )
    c = _make_app(
        "APP-3",
        line_number=3,
        submitted_at="2026-11-03T10:00:00+05:30",
        name="Asha Rao",
        email="asha2@example.org",
        phone="+91 70002 22222",
    )

    forward = resolve([a, b, c])
    reversed_res = resolve([c, b, a])

    assert [app.application_id for app in forward[0]] == ["APP-3"]
    assert forward[1] == [("APP-1", "APP-3"), ("APP-2", "APP-3")]
    assert [app.application_id for app in reversed_res[0]] == ["APP-3"]
    assert reversed_res[1] == forward[1]
    assert reversed_res[2] == forward[2]


def test_resolve_timezone_comparison_tie_break_and_unparsable_time() -> None:
    """Aware instants decide winner; ties pick later line; unparsable counts oldest."""
    early_utc = _make_app(
        "APP-1",
        line_number=1,
        submitted_at="2026-11-20T18:00:00+05:30",  # 12:30 UTC
        name="Asha Rao",
        email="asha@example.org",
    )
    later_utc = _make_app(
        "APP-2",
        line_number=2,
        submitted_at="2026-11-20T13:00:00+00:00",  # 13:00 UTC
        name="Asha Rao",
        email="asha@example.org",
    )
    current, superseded, _ = resolve([later_utc, early_utc])
    assert [app.application_id for app in current] == ["APP-2"]
    assert superseded == [("APP-1", "APP-2")]

    tie_earlier_line = _make_app(
        "APP-10",
        line_number=5,
        submitted_at="2026-11-20T18:00:00+05:30",
        name="Asha Rao",
        email="asha@example.org",
    )
    tie_later_line = _make_app(
        "APP-11",
        line_number=12,
        submitted_at="2026-11-20T12:30:00Z",  # exact same instant
        name="Asha Rao",
        email="asha@example.org",
    )
    current_tie, superseded_tie, _ = resolve([tie_later_line, tie_earlier_line])
    assert [app.application_id for app in current_tie] == ["APP-11"]
    assert superseded_tie == [("APP-10", "APP-11")]

    bad_time = _make_app(
        "APP-20",
        line_number=99,
        submitted_at="2026-11-25T10:00:00",  # naive, no offset
        name="Asha Rao",
        email="asha@example.org",
    )
    good_older_line = _make_app(
        "APP-21",
        line_number=2,
        submitted_at="2026-11-01T10:00:00+05:30",
        name="Asha Rao",
        email="asha@example.org",
    )
    current_bad, superseded_bad, _ = resolve([bad_time, good_older_line])
    assert [app.application_id for app in current_bad] == ["APP-21"]
    assert superseded_bad == [("APP-20", "APP-21")]
    assert "unparsable submitted_at" in bad_time.issues


def test_resolve_weak_match_same_name_and_dob_without_shared_contact() -> None:
    """Same name + same DOB with different contacts is flagged, not merged."""
    a = _make_app(
        "APP-1",
        line_number=1,
        name="Asha Rao",
        email="asha1@example.org",
        phone="70001-11111",
        dob="1995-03-07",
    )
    b = _make_app(
        "APP-2",
        line_number=2,
        name="Asha Rao",
        email="asha2@example.org",
        phone="70002-22222",
        dob="1995-03-07",
    )
    unrelated = _make_app(
        "APP-3",
        line_number=3,
        name="Vikram Joshi",
        email="vikram@example.org",
        phone="70003-33333",
        dob="1995-03-07",
    )

    current, superseded, warnings = resolve([a, b, unrelated])

    assert [app.application_id for app in current] == ["APP-1", "APP-2", "APP-3"]
    assert superseded == []
    assert warnings == {
        "APP-1": ["possible duplicate of APP-2"],
        "APP-2": ["possible duplicate of APP-1"],
    }


def test_resolve_real_dataset_expectations() -> None:
    """Verify real dataset yields 205 current, Zoya superseded, and Kulkarni kept."""
    apps, _ = read_applications(DATA_DIR / "applications.jsonl")

    current, superseded, warnings = resolve(apps)

    assert len(current) == 205
    assert superseded == [("APP-76366", "APP-24485")]

    current_ids = {app.application_id for app in current}
    assert "APP-24485" in current_ids
    assert "APP-76366" not in current_ids
    assert "APP-62677" in current_ids
    assert "APP-92817" in current_ids

    assert warnings == {
        "APP-62677": ["possible duplicate of APP-92817"],
        "APP-92817": ["possible duplicate of APP-62677"],
    }

