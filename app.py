"""Streamlit staff review workspace for Brasswork (U11.0 master-detail UI)."""

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

from brasswork.models import ACTIONS, RESULTS
from brasswork.review_data import (
    ApplicationDetail,
    ReviewDataError,
    ReviewDataset,
    ReviewFilters,
    ReviewListItem,
    RuleCheckRow,
    compare_decision_fingerprints,
    compute_application_fingerprint,
    compute_draft_fingerprint,
    compute_review_analytics,
    filter_review_items,
    get_application_detail,
    load_review_data,
    parse_app_args,
    parse_db_arg,
)
from brasswork.store import (
    DecisionRecord,
    StoreError,
    StoreValidationError,
    add_decision,
    export_csv,
    history,
    init,
    latest,
)

NAV_DESTINATIONS: tuple[str, ...] = ("Review", "Analytics", "Decision History")

_NAV_CONTAINER_KEY = "brasswork_top_nav"
_LIST_CONTAINER_KEY = "brasswork_app_list"
_APP_LIST_HEIGHT_PX = 460

_WORKSPACE_CSS = f"""<style>
.st-key-{_NAV_CONTAINER_KEY} {{
    position: sticky;
    top: 0;
    z-index: 990;
    background-color: #161B22;
    border-bottom: 1px solid #2A313D;
    box-shadow: 0 -1rem 0 0 #0E1117, 0 4px 12px rgba(0, 0, 0, 0.35);
}}
.st-key-{_LIST_CONTAINER_KEY} {{
    max-height: 62vh;
    overflow-x: hidden;
}}
@media (max-width: 768px) {{
    .st-key-{_LIST_CONTAINER_KEY} {{
        max-height: 360px;
    }}
}}
</style>"""

_KEY_ACTIVE_NAV = "active_nav"
_KEY_SELECTED_APP = "selected_application_id"
_KEY_SEARCH_ID = "filter_search_id"
_KEY_NEEDS_REVIEW = "filter_needs_review"
_KEY_AREA_SCOPE = "filter_area_scope"
_KEY_AREAS = "filter_areas"
_KEY_TAGS = "filter_tags"
_KEY_RULE_OUTCOMES = "filter_rule_outcomes"
_KEY_PERSISTED_FILTERS = "persisted_filter_state"

_DEFAULT_FILTERS_STATE: dict[str, object] = {
    _KEY_SEARCH_ID: "",
    _KEY_NEEDS_REVIEW: "all",
    _KEY_AREA_SCOPE: "any",
    _KEY_AREAS: [],
    _KEY_TAGS: [],
    _KEY_RULE_OUTCOMES: [],
}

_RESULT_LABELS: dict[str, str] = {
    "pass": "[PASS] pass",
    "fail": "[FAIL] fail",
    "unclear": "[UNCLEAR] unclear",
}

_ACTION_LABELS: dict[str, str] = {
    "book_induction": "Book induction (book_induction)",
    "ask_for_information": "Ask for more information (ask_for_information)",
    "decline": "Decline (decline)",
}


def _init_session_state() -> None:
    """Initialise workspace navigation, selection, and persisted filter defaults."""
    if _KEY_ACTIVE_NAV not in st.session_state:
        st.session_state[_KEY_ACTIVE_NAV] = "Review"
    if _KEY_SELECTED_APP not in st.session_state:
        st.session_state[_KEY_SELECTED_APP] = None
    if _KEY_PERSISTED_FILTERS not in st.session_state:
        st.session_state[_KEY_PERSISTED_FILTERS] = {
            k: list(v) if isinstance(v, list) else v
            for k, v in _DEFAULT_FILTERS_STATE.items()
        }
    _sync_review_widget_defaults()


def _sync_review_widget_defaults() -> None:
    """Restore Review filter widget keys from persisted state when returning from other tabs."""
    persisted = st.session_state.get(_KEY_PERSISTED_FILTERS, _DEFAULT_FILTERS_STATE)
    for key, fallback in _DEFAULT_FILTERS_STATE.items():
        if key not in st.session_state:
            val = persisted.get(key, fallback)
            st.session_state[key] = list(val) if isinstance(val, list) else val


def _save_persisted_filters() -> None:
    """Snapshot current Review filter widget values across navigation switches."""
    st.session_state[_KEY_PERSISTED_FILTERS] = {
        _KEY_SEARCH_ID: str(st.session_state.get(_KEY_SEARCH_ID, "")),
        _KEY_NEEDS_REVIEW: str(st.session_state.get(_KEY_NEEDS_REVIEW, "all")),
        _KEY_AREA_SCOPE: str(st.session_state.get(_KEY_AREA_SCOPE, "any")),
        _KEY_AREAS: list(st.session_state.get(_KEY_AREAS, [])),
        _KEY_TAGS: list(st.session_state.get(_KEY_TAGS, [])),
        _KEY_RULE_OUTCOMES: list(st.session_state.get(_KEY_RULE_OUTCOMES, [])),
    }


def _reset_filters() -> None:
    """Reset search and all Review filters without clearing stored decisions."""
    for key, default in _DEFAULT_FILTERS_STATE.items():
        st.session_state[key] = list(default) if isinstance(default, list) else default
    st.session_state[_KEY_PERSISTED_FILTERS] = {
        k: list(v) if isinstance(v, list) else v
        for k, v in _DEFAULT_FILTERS_STATE.items()
    }


def _set_nav(destination: str) -> None:
    """Switch active top-level destination while retaining Review state."""
    if destination in NAV_DESTINATIONS:
        st.session_state[_KEY_ACTIVE_NAV] = destination


def _select_application(application_id: str) -> None:
    """Select an application from the master list to display in the detail panel."""
    if isinstance(application_id, str) and application_id.strip():
        st.session_state[_KEY_SELECTED_APP] = application_id.strip()


def _clear_selection() -> None:
    """Clear active application selection in the Review workspace."""
    st.session_state[_KEY_SELECTED_APP] = None


def items_to_table(items: list[ReviewListItem]) -> pd.DataFrame:
    """Convert PII-free ReviewListItem rows into a display DataFrame."""
    rows = [
        {
            "Application ID": item.application_id,
            "Needs Review": "Needs review" if item.needs_review else "OK",
            "Requested Areas": ", ".join(item.requested_areas) or "—",
            "Suggested Areas": ", ".join(item.suggested_areas) or "—",
            "Tags": ", ".join(item.tags) or "—",
            "Rule Checks": item.rule_summary,
            "Draft Source": item.source_label,
        }
        for item in items
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "Application ID",
            "Needs Review",
            "Requested Areas",
            "Suggested Areas",
            "Tags",
            "Rule Checks",
            "Draft Source",
        ],
    )


def rule_checks_to_table(checks: tuple[RuleCheckRow, ...]) -> pd.DataFrame:
    """Format persisted rule-check rows with text-only result indicators."""
    rows = [
        {
            "Area ID": row.area_id,
            "Check": row.check,
            "Result": _RESULT_LABELS.get(row.result, row.result),
            "Detail": row.detail,
        }
        for row in checks
    ]
    return pd.DataFrame(rows, columns=["Area ID", "Check", "Result", "Detail"])


def decisions_to_table(records: list[DecisionRecord]) -> pd.DataFrame:
    """Format append-only DecisionRecord history rows oldest-to-newest for one app."""
    rows = [
        {
            "ID": rec.id,
            "Action": _ACTION_LABELS.get(rec.action, rec.action),
            "Staff Name": rec.staff_name,
            "Recorded At (UTC)": rec.created_at,
            "Reason": rec.reason or "—",
            "Note": rec.note or "—",
        }
        for rec in records
    ]
    return pd.DataFrame(
        rows,
        columns=["ID", "Action", "Staff Name", "Recorded At (UTC)", "Reason", "Note"],
    )


def all_decisions_to_table(records: list[DecisionRecord]) -> pd.DataFrame:
    """Format global decision history with per-application Current vs Historical status."""
    latest_id_by_app: dict[str, int] = {}
    for rec in records:
        prev_id = latest_id_by_app.get(rec.application_id)
        if prev_id is None or rec.id > prev_id:
            latest_id_by_app[rec.application_id] = rec.id

    rows = [
        {
            "ID": rec.id,
            "Application ID": rec.application_id,
            "Status": (
                "Current"
                if rec.id == latest_id_by_app[rec.application_id]
                else "Historical"
            ),
            "Action": _ACTION_LABELS.get(rec.action, rec.action),
            "Staff Name": rec.staff_name,
            "Recorded At (UTC)": rec.created_at,
            "Reason": rec.reason or "—",
            "Note": rec.note or "—",
        }
        for rec in records
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "ID",
            "Application ID",
            "Status",
            "Action",
            "Staff Name",
            "Recorded At (UTC)",
            "Reason",
            "Note",
        ],
    )


def _load_app_decisions(
    application_id: str,
    db_path: Path,
) -> tuple[DecisionRecord | None, list[DecisionRecord], str | None]:
    """Read latest decision + chronological history without creating a DB on view."""
    if not db_path.exists():
        return None, [], None
    try:
        latest_record = latest(application_id, db_path=db_path)
        history_records = history(application_id, db_path=db_path)
    except StoreError as exc:
        return None, [], f"Could not load recorded decisions: {exc}"
    return latest_record, history_records, None


def _load_all_decisions(db_path: Path) -> tuple[list[DecisionRecord], str | None]:
    """Read complete decision history across all applications without creating a DB on view."""
    if not db_path.exists():
        return [], None
    try:
        records = history(db_path=db_path)
    except StoreError as exc:
        return [], f"Could not load recorded decisions: {exc}"
    return records, None


def _inject_workspace_css() -> None:
    """Inject narrowly scoped static CSS for sticky navigation and scrollable list sizing."""
    st.html(_WORKSPACE_CSS)


def _render_top_nav(dataset: ReviewDataset, active_nav: str) -> None:
    """Render sticky compact horizontal workspace header and primary navigation bar."""
    with st.container(key=_NAV_CONTAINER_KEY, border=True):
        nav_cols = st.columns([1.2, 1.2, 1.5, 4.1], gap="small")
        for col, destination in zip(nav_cols[:3], NAV_DESTINATIONS):
            is_active = destination == active_nav
            label = destination
            with col:
                st.button(
                    label,
                    key=f"nav_{destination.replace(' ', '_')}",
                    type="primary" if is_active else "secondary",
                    on_click=_set_nav,
                    args=(destination,),
                    width="stretch",
                )
        with nav_cols[3]:
            st.text(
                f"Brasswork Staff Review | Active view: {active_nav} | "
                f"Current: {len(dataset.items)} | Rejected: {dataset.rejected_count} | "
                f"Superseded: {dataset.superseded_count}"
            )


def _render_decision_section(detail: ApplicationDetail, db_path: Path) -> None:
    """Render U8.2 change-detection banner, latest decision, form, and append-only history."""
    with st.container(border=True):
        st.subheader("Staff Decision & History")
        header_box = st.container()
        form_box = st.container()
        history_box = st.container()

        app_fp = compute_application_fingerprint(detail)
        draft_fp = compute_draft_fingerprint(detail)

        save_success: str | None = None
        save_error: str | None = None
        app_key = detail.application_id

        with form_box:
            st.subheader("Record Staff Decision")
            st.text(
                "No decision is preselected. Select an action, provide your name "
                "(and a reason when declining), and click Save decision."
            )
            with st.form(key=f"decision_form_{app_key}", clear_on_submit=False):
                selected_action = st.radio(
                    "Decision action",
                    options=list(ACTIONS),
                    index=None,
                    format_func=lambda action: _ACTION_LABELS.get(action, action),
                    key=f"decision_action_{app_key}",
                )
                staff_input = st.text_input(
                    "Staff name",
                    key=f"decision_staff_{app_key}",
                )
                reason_input = st.text_area(
                    "Reason (required when declining)",
                    key=f"decision_reason_{app_key}",
                )
                note_input = st.text_area(
                    "Optional note",
                    key=f"decision_note_{app_key}",
                )
                submitted = st.form_submit_button("Save decision")

            if submitted:
                if selected_action is None:
                    save_error = (
                        "Select a decision action before saving "
                        "(no default action is preselected)."
                    )
                elif selected_action not in ACTIONS:
                    save_error = f"Unsupported decision action: {selected_action!r}."
                elif not staff_input.strip():
                    save_error = "Field 'staff_name' must be a non-empty string."
                elif selected_action == "decline" and not reason_input.strip():
                    save_error = (
                        "A non-empty 'reason' is required when recording a 'decline' decision."
                    )
                else:
                    try:
                        init(db_path)
                        saved = add_decision(
                            detail.application_id,
                            str(selected_action),
                            staff_name=staff_input,
                            reason=reason_input,
                            note=note_input,
                            app_fingerprint=app_fp,
                            draft_fingerprint=draft_fp,
                            db_path=db_path,
                        )
                        save_success = (
                            f"Saved decision '{saved.action}' at {saved.created_at} "
                            f"by {saved.staff_name} (record #{saved.id})."
                        )
                    except StoreValidationError as exc:
                        save_error = str(exc)
                    except StoreError as exc:
                        save_error = f"Database error — decision was NOT saved: {exc}"

            if save_success is not None:
                st.success(save_success)
            if save_error is not None:
                st.error(save_error)

        latest_record, history_records, load_error = _load_app_decisions(
            detail.application_id,
            db_path,
        )
        change_status = compare_decision_fingerprints(latest_record, detail)

        with header_box:
            if load_error is not None:
                st.error(load_error)

            if latest_record is None:
                if load_error is None:
                    st.info("No staff decisions recorded yet for this application.")
            else:
                if change_status.app_changed and change_status.draft_changed:
                    st.warning(
                        "Changed since last decision: both application content and generated draft "
                        "have changed since the latest recorded decision. Previous decisions remain in history."
                    )
                elif change_status.app_changed:
                    st.warning(
                        "Changed since last decision: application content has changed since the "
                        "latest recorded decision. Previous decisions remain in history."
                    )
                elif change_status.draft_changed:
                    st.warning(
                        "Changed since last decision: generated draft has changed since the "
                        "latest recorded decision. Previous decisions remain in history."
                    )
                elif change_status.has_legacy_missing:
                    st.info(
                        "Changed-since-decision detection is unavailable because the latest decision "
                        "has missing legacy fingerprint(s). Previous decisions remain in history."
                    )

                st.text("Latest Recorded Decision")
                st.text(
                    f"Action: {_ACTION_LABELS.get(latest_record.action, latest_record.action)} | "
                    f"Staff: {latest_record.staff_name} | "
                    f"Recorded At (UTC): {latest_record.created_at} | "
                    f"Record ID: #{latest_record.id}"
                )
                st.text(f"Reason: {latest_record.reason or '(none)'}")
                st.text(f"Note: {latest_record.note or '(none)'}")
                st.text(
                    "Previous decisions remain in history; recording a newer decision "
                    "appends a new row and never erases earlier ones."
                )

        with history_box:
            st.subheader("Decision History (Oldest to Newest)")
            if history_records:
                st.text(
                    f"{len(history_records)} decision record(s) recorded. "
                    "Previous decisions remain in history (ordered oldest to newest)."
                )
                st.dataframe(
                    decisions_to_table(history_records),
                    hide_index=True,
                    width="stretch",
                )
            elif load_error is None:
                st.text("Decision history is empty for this application.")


def _render_detail_panel(detail: ApplicationDetail, db_path: Path) -> None:
    """Render full structured right-panel details, rules, draft, evidence, and decision form."""
    if detail.drafted_by == "llm":
        model_label = detail.model or "llm"
        st.info(
            f"AI DRAFT ({model_label}) — NOT A DECISION. "
            "Staff must review the original text and record every decision."
        )
    else:
        st.warning(
            f"OFFLINE DRAFT ({detail.drafted_by}) — NOT A DECISION. "
            "Staff must review the original text and record every decision."
        )

    with st.container(border=True):
        st.subheader(f"Application Overview: {detail.application_id}")
        meta_col1, meta_col2 = st.columns(2)
        with meta_col1:
            st.text(f"Application ID: {detail.application_id}")
            st.text(f"Applicant Name: {detail.applicant_name or '(not provided)'}")
            st.text(
                f"Submitted At: {detail.submitted_at or '(not provided)'} | "
                f"Channel: {detail.channel or '(not provided)'}"
            )
            st.text(f"Draft Source: {detail.source_label}")
            if detail.replaces_ids:
                st.text(
                    "Supersedes earlier submission(s): " + ", ".join(detail.replaces_ids)
                )

        with meta_col2:
            requested_display = ", ".join(
                f"{aid} [{detail.area_labels[aid]}]" if aid in detail.area_labels else aid
                for aid in detail.requested_areas
            )
            suggested_display = ", ".join(
                item["area_id"] for item in detail.suggested_areas
            )
            st.text(f"Requested Areas: {requested_display or '(none)'}")
            st.text(f"Suggested Areas: {suggested_display or '(none)'}")
            st.text(f"Tags: {', '.join(detail.tags) or '(none)'}")
            st.text(
                f"Needs Human Review: {'Yes' if detail.needs_review else 'No'}"
            )

        if detail.review_reasons:
            st.text("Review Reasons:")
            for reason in detail.review_reasons:
                st.text(f"  - {reason}")
        else:
            st.text("Review Reasons: (none)")

    with st.container(border=True):
        st.subheader("Rule Checks (Deterministic Code Results)")
        if detail.rule_checks:
            st.dataframe(
                rule_checks_to_table(detail.rule_checks),
                hide_index=True,
                width="stretch",
            )
        else:
            st.info("No rule-check rows recorded for this application.")

    with st.container(border=True):
        st.subheader("Original Application vs. Generated Draft")
        col_src, col_draft = st.columns(2, gap="medium")

        with col_src:
            st.text("Original Applicant Text (untrusted, verbatim)")
            st.text("Field: experience")
            st.code(detail.experience if detail.experience else "(empty)", language=None)
            st.text("Field: project_idea")
            st.code(detail.project_idea if detail.project_idea else "(empty)", language=None)
            st.text("Field: availability.notes")
            st.code(
                detail.availability_notes if detail.availability_notes else "(empty)",
                language=None,
            )

            st.text("Availability & Induction Context")
            st.text(
                f"Timezone: {detail.availability_timezone or '(not specified)'} | "
                f"Guardian on record: {'Yes' if detail.has_guardian else 'No'}"
            )
            if detail.availability_windows:
                windows_str = "; ".join(
                    f"{w.get('day', '?')} {w.get('from', '?')}-{w.get('to', '?')}"
                    for w in detail.availability_windows
                )
                st.text(f"Availability Windows: {windows_str}")
            else:
                st.text("Availability Windows: (none)")

            if detail.inductions:
                ind_str = "; ".join(
                    f"{ind.get('induction', '?')} ({ind.get('completed_on', '?')})"
                    for ind in detail.inductions
                )
                st.text(f"Inductions on Record: {ind_str}")
            else:
                st.text("Inductions on Record: (none)")

        with col_draft:
            st.text("Draft Notes (AI / Offline generated, never authoritative)")
            st.text("Draft Summary")
            st.code(detail.summary if detail.summary else "(empty)", language=None)

            st.text("Suggested Area Reasons")
            if detail.suggested_areas:
                for item in detail.suggested_areas:
                    reason_text = item.get("reason", "") or "(no reason given)"
                    st.text(f"  - {item['area_id']}: {reason_text}")
            else:
                st.text("  (none)")

            st.text("Questions for Staff")
            if detail.questions_for_staff:
                for question in detail.questions_for_staff:
                    st.text(f"  - {question}")
            else:
                st.text("  (none)")

    with st.container(border=True):
        st.subheader("Evidence Traceability")
        if not detail.evidence:
            st.info("No evidence quotes were included in this draft.")
        else:
            for idx, ev in enumerate(detail.evidence, start=1):
                match_status = (
                    "Verified verbatim substring"
                    if ev.exact_match
                    else "Not an exact substring of the named source field"
                )
                st.text(f"Evidence {idx} — Source field: {ev.field} ({match_status})")
                q_col, s_col = st.columns(2)
                with q_col:
                    st.text("Draft Evidence Quote")
                    st.code(ev.quote if ev.quote else "(empty)", language=None)
                with s_col:
                    st.text(f"Original '{ev.field}' Text")
                    st.code(ev.source_text if ev.source_text else "(empty)", language=None)

    _render_decision_section(detail, db_path)


def _format_card_label(item: ReviewListItem, *, selected: bool) -> str:
    """Build compact high-contrast card text without decorative noise."""
    prefix = "[SELECTED] " if selected else ""
    review_cue = "NEEDS REVIEW" if item.needs_review else "OK"
    req_text = ", ".join(item.requested_areas) or "none"
    if item.rule_check_counts.get("fail", 0) > 0:
        rule_cue = "[FAIL]"
    elif item.rule_check_counts.get("unclear", 0) > 0:
        rule_cue = "[UNCLEAR]"
    else:
        rule_cue = "[PASS]"
    return (
        f"{prefix}{item.application_id}  |  {review_cue}\n"
        f"Req: {req_text}  |  {rule_cue} {item.rule_summary}"
    )


def _render_review_workspace(dataset: ReviewDataset, db_path: Path) -> None:
    """Render master-detail Review view: left filterable queue (~33%) + right detail (~67%)."""
    _sync_review_widget_defaults()

    left_col, right_col = st.columns([0.33, 0.67], gap="medium")

    with left_col:
        st.subheader("Applications")
        search_query = st.text_input(
            "Search by application ID",
            placeholder="e.g. APP-24485",
            key=_KEY_SEARCH_ID,
        )

        with st.expander("Filters", expanded=True):
            needs_review_choice = st.radio(
                "Needs review status",
                options=["all", "needs_review", "clear"],
                format_func=lambda v: {
                    "all": "All",
                    "needs_review": "Needs review",
                    "clear": "Not flagged",
                }[v],
                horizontal=True,
                key=_KEY_NEEDS_REVIEW,
            )
            area_scope = st.radio(
                "Area filter scope",
                options=["any", "requested", "suggested"],
                format_func=lambda v: {
                    "any": "Requested or suggested",
                    "requested": "Requested areas only",
                    "suggested": "Suggested areas only",
                }[v],
                key=_KEY_AREA_SCOPE,
            )
            selected_areas = st.multiselect(
                "Areas",
                options=list(dataset.available_areas),
                key=_KEY_AREAS,
            )
            selected_tags = st.multiselect(
                "Tags",
                options=list(dataset.available_tags),
                key=_KEY_TAGS,
            )
            selected_outcomes = st.multiselect(
                "Rule-check outcome",
                options=list(RESULTS),
                key=_KEY_RULE_OUTCOMES,
            )
            st.button(
                "Reset filters",
                on_click=_reset_filters,
                width="stretch",
                key="btn_reset_filters",
            )

        _save_persisted_filters()

        filters = ReviewFilters(
            needs_review=str(needs_review_choice),
            areas=tuple(selected_areas),
            area_scope=str(area_scope),
            tags=tuple(selected_tags),
            rule_outcomes=tuple(selected_outcomes),
            search_query=str(search_query),
        )
        matching = filter_review_items(dataset.items, filters)

        st.text(f"Showing {len(matching)} of {len(dataset.items)} current applications")

        selected_id = st.session_state.get(_KEY_SELECTED_APP)
        clean_selected_id = (
            selected_id.strip()
            if isinstance(selected_id, str) and selected_id.strip()
            else None
        )
        sel_row_left, sel_row_right = st.columns([0.65, 0.35], gap="small")
        with sel_row_left:
            st.text(
                f"Selected: {clean_selected_id}"
                if clean_selected_id is not None
                else "Selected: none"
            )
        with sel_row_right:
            if clean_selected_id is not None:
                st.button(
                    "Clear",
                    key="btn_clear_selection",
                    on_click=_clear_selection,
                    width="stretch",
                )

        with st.container(
            key=_LIST_CONTAINER_KEY,
            height=_APP_LIST_HEIGHT_PX,
            border=True,
        ):
            if not matching:
                st.info("No applications match the active search or filters.")
            else:
                for item in matching:
                    is_selected = item.application_id == clean_selected_id
                    st.button(
                        _format_card_label(item, selected=is_selected),
                        key=f"app_item_{item.application_id}",
                        type="primary" if is_selected else "secondary",
                        on_click=_select_application,
                        args=(item.application_id,),
                        width="stretch",
                    )

    with right_col:
        if clean_selected_id is None:
            with st.container(border=True):
                st.subheader("Application Details")
                st.info(
                    "Select an application from the left panel to inspect details, "
                    "eligibility rules, generated draft, evidence quotes, and record a decision."
                )
            return

        detail = get_application_detail(dataset, clean_selected_id)
        if detail is None:
            st.warning(
                f"Selected application '{clean_selected_id}' is not available in the current dataset."
            )
            return

        matching_ids = {item.application_id for item in matching}
        if clean_selected_id not in matching_ids:
            st.info(
                f"Selected application '{clean_selected_id}' is currently hidden by active search "
                "or filter criteria. Adjust filters on the left or pick another visible application."
            )

        _render_detail_panel(detail, db_path)


def _render_analytics_view(dataset: ReviewDataset) -> None:
    """Render aggregate queue overview, distributions, and full PII-free overview table."""
    st.subheader("Queue Analytics Overview")
    analytics = compute_review_analytics(dataset)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("Current Applications", analytics.total_current, border=True)
    with k2:
        st.metric("Needs Review", analytics.needs_review_count, border=True)
    with k3:
        st.metric("Not Flagged", analytics.not_flagged_count, border=True)
    with k4:
        st.metric("Apps With Rule Fail", analytics.apps_with_rule_fail, border=True)

    c_left, c_right = st.columns(2, gap="medium")
    with c_left:
        with st.container(border=True):
            st.subheader("Applications by Requested Area")
            if analytics.requested_area_counts:
                area_df = pd.DataFrame(
                    [
                        {"Area ID": area_id, "Applications": count}
                        for area_id, count in analytics.requested_area_counts
                    ]
                )
                st.bar_chart(area_df.set_index("Area ID"), height=240)
                st.dataframe(area_df, hide_index=True, width="stretch")
            else:
                st.info("No requested areas present in loaded dataset.")

    with c_right:
        with st.container(border=True):
            st.subheader("Deterministic Rule-Check Outcomes")
            rule_df = pd.DataFrame(
                [
                    {
                        "Outcome": outcome,
                        "Rule Check Rows": analytics.rule_row_counts.get(outcome, 0),
                    }
                    for outcome in RESULTS
                ]
            )
            st.bar_chart(rule_df.set_index("Outcome"), height=240)
            st.dataframe(rule_df, hide_index=True, width="stretch")

    s_left, s_right = st.columns(2, gap="medium")
    with s_left:
        with st.container(border=True):
            st.subheader("Draft Source Distribution")
            if analytics.draft_source_counts:
                source_df = pd.DataFrame(
                    [
                        {"Draft Source": src, "Drafts": count}
                        for src, count in analytics.draft_source_counts
                    ]
                )
                st.dataframe(source_df, hide_index=True, width="stretch")
            else:
                st.info("No drafts loaded.")

    with s_right:
        with st.container(border=True):
            st.subheader("Pipeline Exclusion & Review Summary")
            summary_df = pd.DataFrame(
                [
                    {"Measure": "Current drafted applications", "Count": analytics.total_current},
                    {"Measure": "Rejected input lines", "Count": analytics.rejected_count},
                    {"Measure": "Superseded earlier applications", "Count": analytics.superseded_count},
                    {"Measure": "Current apps with rule unclear", "Count": analytics.apps_with_rule_unclear},
                ]
            )
            st.dataframe(summary_df, hide_index=True, width="stretch")

    with st.container(border=True):
        st.subheader("All Current Applications (PII-Free Overview Table)")
        st.dataframe(
            items_to_table(list(dataset.items)),
            hide_index=True,
            width="stretch",
        )


def _render_decision_history_view(db_path: Path) -> None:
    """Render global SQLite decision history and CSV export without mutating records."""
    st.subheader("Recorded Staff Decision History")

    top_left, top_right = st.columns([0.7, 0.3], gap="medium")
    with top_left:
        st.text(
            f"Decision store: {db_path} | Append-only audit log across all applications. "
            "Exporting or viewing never creates or modifies database rows."
        )
    with top_right:
        try:
            csv_text = export_csv(db_path=db_path)
        except StoreError as exc:
            st.error(f"Could not prepare decisions.csv export: {exc}")
        else:
            st.download_button(
                label="Export decisions.csv",
                data=csv_text.encode("utf-8"),
                file_name="decisions.csv",
                mime="text/csv",
                key="btn_export_decisions_csv",
                width="stretch",
            )

    records, load_error = _load_all_decisions(db_path)
    if load_error is not None:
        st.error(load_error)
        return

    distinct_apps = len({rec.application_id for rec in records})
    historical_count = max(0, len(records) - distinct_apps)
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Total Recorded Decisions", len(records), border=True)
    with m2:
        st.metric("Applications Decided", distinct_apps, border=True)
    with m3:
        st.metric("Current Decisions", distinct_apps, border=True)
    with m4:
        st.metric("Historical Revisions", historical_count, border=True)

    if not records:
        st.info(
            "No staff decisions recorded yet in the configured database. "
            "Open an application in Review to record a decision, or export a header-only decisions.csv above."
        )
        return

    with st.container(border=True):
        st.subheader("Full Decision Audit Table (Oldest to Newest)")
        st.dataframe(
            all_decisions_to_table(records),
            hide_index=True,
            width="stretch",
        )


def render_app() -> None:
    """Render the Brasswork master-detail staff review workspace."""
    st.set_page_config(
        page_title="Brasswork Application Review",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    argv = sys.argv[1:]
    input_dir, output_dir = parse_app_args(argv)
    db_path = parse_db_arg(argv)

    try:
        dataset = load_review_data(input_dir, output_dir)
    except ReviewDataError as exc:
        st.title("Brasswork — Staff Application Review")
        st.error(str(exc))
        st.stop()
        return

    for warning_msg in dataset.warnings:
        st.warning(warning_msg)

    _init_session_state()

    active_nav = str(st.session_state.get(_KEY_ACTIVE_NAV, "Review"))
    if active_nav not in NAV_DESTINATIONS:
        active_nav = "Review"
        st.session_state[_KEY_ACTIVE_NAV] = active_nav

    _inject_workspace_css()
    _render_top_nav(dataset, active_nav)

    if active_nav == "Analytics":
        _render_analytics_view(dataset)
    elif active_nav == "Decision History":
        _render_decision_history_view(db_path)
    else:
        _render_review_workspace(dataset, db_path)


if __name__ == "__main__":
    render_app()
