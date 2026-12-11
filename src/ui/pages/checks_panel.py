"""
The "Checks" panel of a session: check-out and spot checks (CheckService).
Shown on Real-Time Attendance and in Session Details. Refreshes itself, so
a check that opens or closes on time, and who was seen, show up by themselves.
"""

from datetime import datetime
from typing import Any, Callable, Dict, Optional

import streamlit as st

from src.services.check_service import (
    DEFAULT_CHECKOUT_MINUTES, DEFAULT_SPOT_MINUTES, KIND_LABELS, MAX_CHECK_MINUTES, TIME_FORMAT, CheckError,
    CheckKind, CheckService, CheckStatus, VoidReason,
)
from src.ui.pages.login import current_user
from src.ui.language import dataframe
from src.utils.i18n import t, tm

REFRESH_SECONDS = 5
STATUS_LABELS = {
    CheckStatus.SCHEDULED: "🕒 Scheduled",
    CheckStatus.OPEN: "🟢 Running",
    CheckStatus.DONE: "✅ Done",
    CheckStatus.VOID: "✖️ Cancelled",
}
VOID_LABELS = {
    VoidReason.CANCELLED: "✖️ Cancelled",
    VoidReason.CAMERA_OFF: "📷 Didn't count (camera was off)",
    VoidReason.SESSION_CLOSED: "✖️ Session closed first",
    VoidReason.REPLACED: "✖️ Replaced by a check-out started by hand",
    VoidReason.SETTING_OFF: "✖️ Check-out was turned off",
}
KIND_ICONS = {CheckKind.CHECKOUT: "🚪", CheckKind.SPOT: "🔎"}
NO_END_TIME_NOTE = ("🚪 Check-out is on, but this session has **no end time**, so it can't start by itself. "
                    "It runs when you **close the session** (you'll be asked), or press **🚪 Start check-out now**.")


def status_text(check: Dict[str, Any]) -> str:
    if check['status'] == CheckStatus.VOID:
        return t(VOID_LABELS.get(check.get('void_reason'), STATUS_LABELS[CheckStatus.VOID]))
    return t(STATUS_LABELS.get(check['status'], check['status']))


def _hhmm(value: Optional[str]) -> str:
    try:
        return datetime.strptime(str(value)[:19], TIME_FORMAT).strftime('%H:%M')
    except (TypeError, ValueError):
        return "—"


def render_checks_panel(session: Dict[str, Any], key: str) -> None:
    """The checks of `session` (a dict with id, status, end_time); `key` keeps widget keys apart per page."""
    if session['status'] == 'closed':
        _render_check_list(session['id'], show_hidden_times=True)
        return
    _live_panel(session['id'], session['status'], session.get('end_time'), key)


@st.fragment(run_every=REFRESH_SECONDS)
def _live_panel(session_id: int, session_status: str, end_time: Optional[str], key: str) -> None:
    service = CheckService()
    st.markdown(t("#### 🔎 Check-out & spot checks"))
    st.caption(t("Students who checked in show their face again during a check. Anyone who checked in "
               "before a check and is not seen during it is marked **🚪 Left early**."))

    open_check = service.get_open_check(session_id)
    if open_check:
        _render_running(service, open_check, key)
    elif session_status == 'active':
        if not end_time and service.checkout_still_due(session_id):
            st.info(t(NO_END_TIME_NOTE))
        _render_start_buttons(service, session_id, end_time, key)
    else:
        st.caption(t("Checks can be started once the session is running; you can schedule one already."))

    _render_schedule(service, session_id, end_time, key)
    _render_check_list(session_id)


def _render_running(service: CheckService, check: Dict[str, Any], key: str) -> None:
    due = service.repository.count_due(check['session_id'], check['starts_at'])
    label = t(KIND_LABELS[check['kind']])
    closes = " " + t("The session **closes by itself** when it ends.") if check.get('close_session_after') else ""
    st.warning(t('{value} **{label} running until {hhmm}** - **{marked_count} of {due}** checked. '
                 'Keep the camera on.{closes}', value=KIND_ICONS[check['kind']], label=label, hhmm=_hhmm(check['ends_at']), marked_count=check['marked_count'], due=due, closes=closes))
    if not check.get('camera_seen_at'):
        st.caption(t("📷 The camera hasn't picked up this check yet (it takes up to 2 seconds). "
                   "If the camera stays off the whole time, the check doesn't count and nobody is marked Left early."))
    col_finish, col_cancel = st.columns(2)
    if col_finish.button(t("✅ Finish now"), key=f"{key}_finish_{check['id']}", width="stretch",
                         help=t("End it now; whoever was not seen is marked Left early")):
        try:
            flagged = service.finish_check_now(check['id'])
        except CheckError as e:
            st.error("❌ " + tm(e))
            return
        if flagged is None:
            st.toast(t("{label} didn't count: the camera wasn't running during it, so nobody was marked "
                       'Left early.', label=label), icon="📷")
        else:
            st.toast(t('{label} finished: {flagged} marked Left early.', label=label, flagged=flagged), icon="✅")
        st.rerun()
    if col_cancel.button(t("✖️ Cancel"), key=f"{key}_cancel_{check['id']}", width="stretch",
                         help=t("Stop it without marking anybody Left early")):
        _run(lambda: service.cancel_check(check['id']), t("{label} cancelled.", label=label))


def _render_start_buttons(service: CheckService, session_id: int, end_time: Optional[str], key: str) -> None:
    user = current_user() or {}
    col_minutes, col_spot, col_checkout = st.columns([1, 2, 2], vertical_alignment="bottom")
    minutes = int(col_minutes.number_input(t("Minutes"), 1, MAX_CHECK_MINUTES, DEFAULT_SPOT_MINUTES,
                                           key=f"{key}_spot_minutes"))
    if col_spot.button(t("🔎 Spot check now"), key=f"{key}_spot_now", type="primary", width="stretch"):
        _run(lambda: service.start_spot_check(session_id, minutes, user.get('full_name'), user.get('id')),
             t("🔎 Spot check started: students show their face again."))
    if col_checkout.button(t("🚪 Start check-out now"), key=f"{key}_checkout_now", width="stretch",
                           help=t("Until the session's end time; without an end time, for the minutes on the left")):
        _run(lambda: service.start_checkout_now(session_id, None if end_time else minutes,
                                                user.get('full_name'), user.get('id')),
             t("🚪 Check-out started."))


def _render_schedule(service: CheckService, session_id: int, end_time: Optional[str], key: str) -> None:
    user = current_user() or {}
    with st.popover(t("🕒 Schedule a spot check"), width="stretch"):
        when = st.radio(t("When"), ["random", "time"], key=f"{key}_when", horizontal=True,
                        format_func=lambda w: t("At a random time") if w == "random" else t("At a time I choose"),
                        help=t("A random time is not shown, so students can't guess it"))
        at_time = None
        if when == "time":
            at_time = st.time_input(t("Start at"), value=None, step=60, key=f"{key}_at")
        elif not end_time:
            st.caption(t("A random time needs the session's end time."))
        minutes = int(st.number_input(t("Minutes"), 1, MAX_CHECK_MINUTES, DEFAULT_SPOT_MINUTES, key=f"{key}_sched_min"))
        if st.button(t("Schedule"), key=f"{key}_schedule", type="primary", width="stretch"):
            if when == "time" and at_time is None:
                st.error(t("Choose a time."))
                return
            at = datetime.combine(datetime.now().date(), at_time) if at_time else None
            _run(lambda: service.schedule_spot_check(session_id, at=at, randomly=when == "random", minutes=minutes,
                                                     created_by=user.get('full_name'),
                                                     created_by_user_id=user.get('id')),
                 t("🕒 Spot check scheduled at a random time.") if when == "random" else t("🕒 Spot check scheduled."))


def _render_check_list(session_id: int, show_hidden_times: bool = False) -> None:
    service = CheckService()
    checks = service.list_checks(session_id)
    if not checks:
        st.caption(t("No checks in this session."))
        return
    rows = []
    for check in checks:
        hidden = check['is_random'] and check['status'] == CheckStatus.SCHEDULED and not show_hidden_times
        rows.append({
            'Check': f"{KIND_ICONS[check['kind']]} {t(KIND_LABELS[check['kind']])}"
                     + (" " + t("(random)") if check['is_random'] else "")
                     + (" " + t("(automatic)") if check['kind'] == CheckKind.CHECKOUT and not check['created_by'] else ""),
            'Time': t("hidden until it starts") if hidden else f"{_hhmm(check['starts_at'])} - {_hhmm(check['ends_at'])}",
            'Status': status_text(check),
            'Checked': (t("{marked} of {due}", marked=check['marked_count'], due=check['due_count'])
                        if check['status'] in (CheckStatus.OPEN, CheckStatus.DONE) else "—"),
        })
    dataframe(rows, hide_index=True, width="stretch")
    scheduled = [c for c in checks if c['status'] == CheckStatus.SCHEDULED]
    if scheduled and not show_hidden_times:
        labels = {c['id']: f"{t(KIND_LABELS[c['kind']])} #{c['id']}" for c in scheduled}
        col_pick, col_button = st.columns([3, 1], vertical_alignment="bottom")
        chosen = col_pick.selectbox(t("Scheduled check"), list(labels), format_func=labels.get,
                                    key=f"cancel_pick_{session_id}")
        if col_button.button(t("✖️ Cancel it"), key=f"cancel_scheduled_{session_id}", width="stretch"):
            _run(lambda: service.cancel_check(chosen), t("Scheduled check cancelled."))


def render_close_session(session: Dict[str, Any], key: str, close_now: Callable[[], None]) -> None:
    """
    The inside of a "Close session" popover. With check-out on and no
    check-out yet, offer to run it first and close by itself afterwards.
    `close_now` closes the session at once (each page has its own).
    """
    service = CheckService()
    session_id = session['id']
    user = current_user() or {}
    running = service.get_open_check(session_id)

    if running and running['kind'] == CheckKind.CHECKOUT:
        if running.get('close_session_after'):
            st.info(t('🚪 The session closes by itself when the check-out ends at **{hhmm}**.', hhmm=_hhmm(running['ends_at'])))
        else:
            st.write(t('🚪 A check-out is running until **{hhmm}**.', hhmm=_hhmm(running['ends_at'])))
            if st.button(t("🚪 Close when the check-out ends"), key=f"{key}_after", type="primary", width="stretch"):
                _close_after(service, session_id, None, user)
        if st.button(t("Close now"), key=f"{key}_now", width="stretch",
                     help=t("The check-out ends now: whoever was not seen yet is marked Left early")):
            close_now()
        return

    if service.checkout_still_due(session_id):
        st.write(t("🚪 **Check-out is on and hasn't run yet.** Run it first: students show their face before "
                 "leaving, and the session closes by itself when it ends. Anyone who doesn't show up is "
                 "marked Left early."))
        minutes = int(st.number_input(t("Check-out minutes"), 1, MAX_CHECK_MINUTES,
                                      int(session.get('checkout_minutes') or DEFAULT_CHECKOUT_MINUTES),
                                      key=f"{key}_minutes"))
        if st.button(t("🚪 Check-out now, then close"), key=f"{key}_checkout", type="primary", width="stretch"):
            _close_after(service, session_id, minutes, user)
        if st.button(t("Close now, without check-out"), key=f"{key}_skip", width="stretch",
                     help=t("Nobody is marked Left early for the check-out")):
            close_now()
        return

    st.write(t("Closing ends attendance for this session. It cannot be reopened."))
    if st.button(t("Close session"), key=f"{key}_close", type="primary", width="stretch"):
        close_now()


def _close_after(service: CheckService, session_id: int, minutes: Optional[int], user: Dict[str, Any]) -> None:
    try:
        check = service.start_checkout_then_close(session_id, minutes, user.get('full_name'), user.get('id'))
    except CheckError as e:
        st.error("❌ " + tm(e))
        return
    st.toast(t('🚪 Check-out running; the session closes by itself at {hhmm}.', hhmm=_hhmm(check['ends_at'])), icon="✅")
    st.rerun()


def _run(action, success: str) -> None:
    try:
        action()
    except CheckError as e:
        st.error("❌ " + tm(e))
        return
    st.toast(success, icon="✅")
    st.rerun(scope="fragment")
