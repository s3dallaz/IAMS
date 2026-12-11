"""
Courses & Sections page.

Tab 1 lists the courses (add, edit, deactivate, delete). Tab 2 opens one
course's sections and a section's class list (add students by search or by
pasting IDs, remove them). Tab 3 imports class lists from Excel / CSV
(checked and previewed first, saved in one transaction).
"""

import re
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from src.services.bulk_import_service import BulkImportError, _csv_bytes
from src.services.class_list_import_service import (
    ClassListImportPlan, apply_class_list_import, class_list_errors_csv,
    class_list_template_csv, plan_class_list_import, read_class_list_table,
)
from src.services.auth_service import ROLE_LABELS
from src.services.course_service import CourseService, CourseServiceError
from src.services.session_service import DB_DATETIME_FORMAT, SessionService, SessionStatus
from src.services.student_service import StudentService
from src.ui.pages.login import current_user
from src.utils.logger import get_logger
from src.ui.language import dataframe
from src.utils.i18n import t, tm

logger = get_logger(__name__)

TAB_COURSES = "📚 Courses"
TAB_SECTIONS = "👥 Sections & class lists"
TAB_IMPORT = "📥 Import class lists"
TABS_KEY = "courses_tab"
COURSE_SELECTOR_KEY = "courses_section_course"
SECTION_SELECTOR_KEY = "courses_section_section"
FLASH_KEY = "courses_flash"
TABLE_VERSION_KEY = "courses_table_version"
NAV_KEY = "navigation"                              # sidebar page (app.py)
PAGE_ATTENDANCE = "Real-Time Attendance"
CAMERA_SELECTOR_KEY = "realtime_session_selector"   # session picker of the camera page

CLASS_LIST_ROWS = 500     # rows of a class list shown at once (search finds the rest)
SEARCH_RESULTS = 50       # students offered when searching to add
PREVIEW_ROWS = 500        # rows per import preview table


def render_courses_sections():
    """Main function to render the Courses & Sections page."""
    st.title(t("📚 Courses & Sections"))
    st.markdown(t("A **course** (e.g. TM103) has one or more **sections** (e.g. A, B, Lab 1). "
                "Each section has an instructor and its own **class list** of students."))
    st.markdown("---")

    course_service = CourseService()
    student_service = StudentService()
    _show_flash()

    tab_courses, tab_sections, tab_import = st.tabs(
        [t(TAB_COURSES), t(TAB_SECTIONS), t(TAB_IMPORT)], key=TABS_KEY, on_change="rerun"
    )
    if tab_courses.open:
        with tab_courses:
            _render_courses_tab(course_service)
    if tab_sections.open:
        with tab_sections:
            _render_sections_tab(course_service, student_service)
    if tab_import.open:
        with tab_import:
            _render_import_tab(course_service, student_service)


# ============================================================================
# Tab 1: courses
# ============================================================================

def _render_courses_tab(course_service: CourseService):
    with st.expander(t("➕ Add a course"), expanded=False):
        with st.form(f"add_course_form_{_table_version()}"):
            c1, c2 = st.columns([1, 2])
            code = c1.text_input(t("Course code *"), placeholder=t("e.g. TM103"))
            name = c2.text_input(t("Course name *"), placeholder=t("e.g. Computer Organization"))
            department = st.text_input(t("Department"), placeholder=t("optional"))
            notes = st.text_input(t("Notes"), placeholder=t("optional"))
            if st.form_submit_button(t("Add course"), type="primary"):
                try:
                    course_service.create_course(code, name, department, notes)
                except CourseServiceError as e:
                    st.error("❌ " + tm(e))
                else:
                    _flash(t("✅ Course **{code}** added. Add its sections in **{tab}**.", code=code.strip(),
                             tab=t(TAB_SECTIONS)))
                    _bump_table_version()
                    st.rerun()

    courses = course_service.list_courses()
    if not courses:
        st.info(t("No courses yet. Add one above, or import class lists in the **📥 Import class lists** tab - "
                "courses and sections in the file are created for you."))
        return

    search = st.text_input(t("Search"), placeholder=t("Course code or name"), key="courses_search").strip().lower()
    if search:
        courses = [c for c in courses if search in c['course_code'].lower() or search in c['name'].lower()]
    if not courses:
        st.info(t("No courses match."))
        return

    st.caption(t('{n_courses} course(s). **Select a row** to edit, deactivate or delete it, or to '
                 'open its sections.', n_courses=len(courses)))
    event = dataframe(
        [{
            'Code': c['course_code'],
            'Name': c['name'],
            'Department': c['department'] or '—',
            'Sections': c['section_count'],
            'Students': c['student_count'],
            'Status': t("✅ Active") if c['is_active'] else t("⏸️ Inactive"),
        } for c in courses],
        width="stretch", hide_index=True, on_select="rerun", selection_mode="single-row",
        key=f"courses_table_{search}_{_table_version()}",
    )
    rows = event.selection.rows if event else []
    if rows and rows[0] < len(courses):
        _render_course_actions(course_service, courses[rows[0]])


def _render_course_actions(course_service: CourseService, course: Dict[str, Any]):
    st.markdown(f"#### ⚡ {course['course_code']} - {course['name']}")
    b1, b2, b3, b4 = st.columns(4)
    b1.button(t("👥 Open sections"), key=f"open_course_{course['id']}", type="primary",
              on_click=_open_course_sections, args=(course['id'],), width="stretch")
    edit = b2.toggle(t("✏️ Edit"), key=f"edit_course_{course['id']}")
    if course['is_active']:
        if b3.button(t("⏸️ Deactivate"), key=f"deact_course_{course['id']}", width="stretch",
                     help=t("Hidden when creating new sessions. Nothing is deleted.")):
            _run(lambda: course_service.set_course_active(course['id'], False),
                 t("⏸️ Course **{code}** deactivated.", code=course['course_code']))
    elif b3.button(t("▶️ Activate"), key=f"act_course_{course['id']}", width="stretch"):
        _run(lambda: course_service.set_course_active(course['id'], True),
             t("▶️ Course **{code}** activated.", code=course['course_code']))
    confirm = b4.toggle(t("🗑️ Delete"), key=f"del_course_{course['id']}")

    if edit:
        with st.form(f"edit_course_form_{course['id']}"):
            c1, c2 = st.columns([1, 2])
            code = c1.text_input(t("Course code *"), value=course['course_code'])
            name = c2.text_input(t("Course name *"), value=course['name'])
            department = st.text_input(t("Department"), value=course['department'] or "")
            notes = st.text_input(t("Notes"), value=course['notes'] or "")
            if st.form_submit_button(t("Save changes"), type="primary"):
                _run(lambda: course_service.update_course(course['id'], code, name, department, notes),
                     t("✅ Course **{code}** saved.", code=code.strip()))
    if confirm:
        st.warning(t('Delete **{course_code}** with its {section_count} section(s) and their class '
                     'lists? The students themselves are not deleted. This cannot be undone.', course_code=course['course_code'], section_count=course['section_count']))
        if st.button(t("Delete course"), key=f"confirm_del_course_{course['id']}", type="primary"):
            _run(lambda: course_service.delete_course(course['id']),
                 t("🗑️ Course **{code}** deleted.", code=course['course_code']))


def _open_course_sections(course_id: int):
    """'Open sections' callback: runs before the rerun, so the sections tab opens on this course."""
    st.session_state[COURSE_SELECTOR_KEY] = course_id
    st.session_state.pop(SECTION_SELECTOR_KEY, None)
    st.session_state[TABS_KEY] = t(TAB_SECTIONS)


# ============================================================================
# Tab 2: sections and class lists
# ============================================================================

def _render_sections_tab(course_service: CourseService, student_service: StudentService):
    courses = course_service.list_courses()
    if not courses:
        st.info(t('Add a course first in **{TAB_COURSES}**.', TAB_COURSES=t(TAB_COURSES)))
        return
    course_labels = {c['id']: f"{c['course_code']} - {c['name']}" + ("" if c['is_active'] else " " + t("(inactive)"))
                     for c in courses}
    if st.session_state.get(COURSE_SELECTOR_KEY) not in course_labels:
        # Open on the first active course that has sections (that is where "Start session now" is)
        st.session_state[COURSE_SELECTOR_KEY] = next(
            (c['id'] for c in courses if c['is_active'] and c['section_count']), courses[0]['id'])
    course_id = st.selectbox(t("Course"), options=list(course_labels), format_func=course_labels.get,
                             key=COURSE_SELECTOR_KEY)

    with st.expander(t("➕ Add a section to this course"), expanded=False):
        with st.form(f"add_section_form_{course_id}_{_table_version()}"):
            name = st.text_input(t("Section name *"), placeholder=t("e.g. A, B, Lab 1"))
            instructor_id, instructor = _instructor_fields(course_service, None, None)
            notes = st.text_input(t("Notes"), placeholder=t("optional, e.g. Sunday 10:00, Hall 3"))
            if st.form_submit_button(t("Add section"), type="primary"):
                try:
                    section_id = course_service.create_section(course_id, name, instructor, notes,
                                                               instructor_id=instructor_id)
                except CourseServiceError as e:
                    st.error("❌ " + tm(e))
                else:
                    st.session_state[SECTION_SELECTOR_KEY] = section_id
                    _flash(t("✅ Section **{name}** added. Now add its students below.", name=name.strip()))
                    _bump_table_version()
                    st.rerun()

    sections = course_service.list_sections(course_id=course_id)
    if not sections:
        st.info(t("This course has no sections yet. Add one above."))
        return
    section_labels = {s['id']: f"{s['name']} · {_instructor_label(s)} · "
                               + t("{count:,} student(s)", count=s['student_count'])
                               + ("" if s['is_active'] else " " + t("(inactive)"))
                      for s in sections}
    if st.session_state.get(SECTION_SELECTOR_KEY) not in section_labels:
        st.session_state[SECTION_SELECTOR_KEY] = sections[0]['id']
    section_id = st.selectbox(t("Section"), options=list(section_labels), format_func=section_labels.get,
                              key=SECTION_SELECTOR_KEY)
    section = next(s for s in sections if s['id'] == section_id)

    _render_start_now(section)
    _render_section_settings(course_service, section)
    st.markdown("---")
    _render_class_list(course_service, student_service, section)


def _render_start_now(section: Dict[str, Any]):
    """The instructor's quick start: a session for this section that starts now, then the camera page."""
    if not (section['is_active'] and section['course_is_active']):
        st.caption(t("⏸️ This section (or its course) is inactive, so no sessions can be started for it."))
        return
    running = [s for s in SessionService().get_all_sessions(status=SessionStatus.ACTIVE)
               if s.get('section_id') == section['id']]
    if running:
        session = running[0]
        col_text, col_button = st.columns([3, 1], vertical_alignment="center")
        col_text.success(t('🟢 Running now: #{id} {session_name}', id=session['id'], session_name=session['session_name']))
        col_button.button(t("📷 Open camera"), key=f"open_camera_{section['id']}", type="primary", width="stretch",
                          on_click=_open_camera, args=(session['id'],))
        return

    with st.popover(t("▶️ Start session now"), width="stretch"):
        if not section['student_count']:
            st.warning(t("The class list is empty, so nobody would be expected. Add students first."))
        st.caption(t('Starts a session for **{course_code} / {name}** right now. Only its '
                     '{student_count:,} student(s) are expected and marked by the camera.', course_code=section['course_code'], name=section['name'], student_count=section['student_count']))
        st.text_input(t("Session name"), key=f"start_now_name_{section['id']}",
                      placeholder=f"{section['course_code']} {section['name']} - {datetime.now():%d %b %H:%M}")
        col_end, col_late = st.columns(2)
        col_end.time_input(t("Ends at (optional)"), value=None, step=300, key=f"start_now_end_{section['id']}",
                           help=t("The session closes by itself at this time today. Empty: close it by hand."))
        col_late.number_input(t("Late after (minutes)"), min_value=0, max_value=120, value=15,
                              key=f"start_now_late_{section['id']}")
        st.checkbox(t("🚪 Check-out in the last 10 minutes (needs an end time)"), key=f"start_now_checkout_{section['id']}",
                    help=t("Everyone shows their face again before leaving; whoever checked in but doesn't is "
                         "marked Left early."))
        st.button(t("▶️ Start and open the camera page"), key=f"start_now_btn_{section['id']}", type="primary",
                  width="stretch", disabled=not section['student_count'],
                  on_click=_start_section_now, args=(section['id'],))


def _start_section_now(section_id: int):
    """'Start session now' callback: runs before the rerun, so it can switch to the camera page."""
    user = current_user()
    end = st.session_state.get(f"start_now_end_{section_id}")
    now = datetime.now()
    end_time = None
    if end is not None:
        end_dt = datetime.combine(now.date(), end)
        if end_dt <= now:
            _flash(t("❌ Not started: the end time has already passed."), "error")
            return
        end_time = end_dt.strftime(DB_DATETIME_FORMAT)
    try:
        session_id = SessionService().start_section_session(
            section_id,
            session_name=st.session_state.get(f"start_now_name_{section_id}"),
            end_time=end_time,
            late_threshold_minutes=int(st.session_state.get(f"start_now_late_{section_id}", 15)),
            created_by=user['full_name'] if user else None,
            created_by_user_id=user['id'] if user else None,
            checkout_enabled=bool(st.session_state.get(f"start_now_checkout_{section_id}")),
        )
    except Exception as e:
        logger.error(f"Could not start a session for section {section_id}: {e}")
        _flash(t("❌ Not started: {e}", e=e), "error")
        return
    logger.info(f"Session #{session_id} started now for section {section_id}")
    _open_camera(session_id)


def _open_camera(session_id: int):
    """Switch to the Real-Time Attendance page with this session selected (the camera starts by hand there)."""
    st.session_state[NAV_KEY] = PAGE_ATTENDANCE
    st.session_state[CAMERA_SELECTOR_KEY] = session_id


def _instructor_label(section: Dict[str, Any]) -> str:
    """'Dr. Sara Ali', 'Dr. Sara Ali (no account)' or 'no instructor'."""
    if not section.get('instructor_name'):
        return t("no instructor")
    return section['instructor_name'] + ("" if section.get('instructor_id') else " " + t("(no account)"))


def _instructor_fields(course_service: CourseService, current_id: Optional[int],
                       current_name: Optional[str]):
    """
    Inside a form: the instructor's account (they then see the section in
    My Classes and run its sessions), or a typed name for someone without an
    account. Returns (instructor_id or None, typed name).
    """
    accounts = {u['id']: u for u in course_service.user_repository.list_active_users()}
    options = [None] + list(accounts)
    c1, c2 = st.columns(2)
    instructor_id = c1.selectbox(
        t("Instructor account"), options, index=options.index(current_id) if current_id in accounts else 0,
        format_func=lambda i: t("— No account —") if i is None else
        f"{accounts[i]['full_name']} ({accounts[i]['username']}, {t(ROLE_LABELS[accounts[i]['role']])})",
        help=t("The instructor sees this section in My Classes and can start its sessions."))
    typed = c2.text_input(t("Or instructor name (no account)"),
                          value="" if current_id in accounts else (current_name or ""),
                          placeholder=t("e.g. Dr. Sara Ali"),
                          help=t("Only used when no account is chosen; this person can't sign in."))
    return instructor_id, typed


def render_start_now(section: Dict[str, Any]):
    """The quick start used by My Classes (same as on the sections tab)."""
    _render_start_now(section)


def _render_section_settings(course_service: CourseService, section: Dict[str, Any]):
    with st.expander(t('⚙️ Section {name} settings', name=section['name']), expanded=False):
        with st.form(f"edit_section_form_{section['id']}"):
            name = st.text_input(t("Section name *"), value=section['name'])
            instructor_id, instructor = _instructor_fields(course_service, section.get('instructor_id'),
                                                           section['instructor_name'])
            notes = st.text_input(t("Notes"), value=section['notes'] or "")
            if st.form_submit_button(t("Save changes"), type="primary"):
                _run(lambda: course_service.update_section(section['id'], name, instructor, notes,
                                                           instructor_id=instructor_id),
                     t("✅ Section **{name}** saved.", name=name.strip()))
        b1, b2 = st.columns(2)
        if section['is_active']:
            if b1.button(t("⏸️ Deactivate section"), key=f"deact_section_{section['id']}", width="stretch",
                         help=t("Hidden when creating new sessions. Its class list is kept.")):
                _run(lambda: course_service.set_section_active(section['id'], False),
                     t("⏸️ Section **{name}** deactivated.", name=section['name']))
        elif b1.button(t("▶️ Activate section"), key=f"act_section_{section['id']}", width="stretch"):
            _run(lambda: course_service.set_section_active(section['id'], True),
                 t("▶️ Section **{name}** activated.", name=section['name']))
        if b2.toggle(t("🗑️ Delete section"), key=f"del_section_{section['id']}"):
            st.warning(t('Delete section **{name}** and its class list of {student_count:,} student(s)? '
                         'The students themselves are not deleted.', name=section['name'], student_count=section['student_count']))
            if st.button(t("Delete section"), key=f"confirm_del_section_{section['id']}", type="primary"):
                st.session_state.pop(SECTION_SELECTOR_KEY, None)
                _run(lambda: course_service.delete_section(section['id']),
                     t("🗑️ Section **{name}** deleted.", name=section['name']))


def _render_class_list(course_service: CourseService, student_service: StudentService, section: Dict[str, Any]):
    total = section['student_count']
    st.markdown(t('#### 📋 Class list: {course_code} / {name} ({total:,} student(s))', course_code=section['course_code'], name=section['name'], total=total))

    # A key keeps the expander open while searching (each keystroke reruns the page)
    with st.expander(t("➕ Add students"), expanded=total == 0, key=f"add_students_open_{section['id']}"):
        _render_add_students(course_service, student_service, section)

    if not total:
        st.info(t("No students on this class list yet."))
        return

    search = st.text_input(t("Search the class list"), placeholder=t("Name or student ID"),
                           key=f"class_list_search_{section['id']}").strip()
    students = course_service.get_class_list(section['id'], search=search, limit=CLASS_LIST_ROWS)
    if not students:
        st.info(t("No student on this class list matches."))
        return
    shown = (t("Showing the first {count:,}; search to find others.", count=len(students)) + " "
             if len(students) == CLASS_LIST_ROWS else "")
    st.caption(t('{shown}**Select rows** to remove students from this class list.', shown=shown))
    event = dataframe(
        [{
            'Student ID': s['student_id'],
            'Name': s['name'],
            'Department': s['department'] or '—',
            'Status': t("✅ Active") if s['is_active'] else t("⏸️ Inactive"),
        } for s in students],
        width="stretch", hide_index=True, on_select="rerun", selection_mode="multi-row",
        key=f"class_list_table_{section['id']}_{search}_{_table_version()}",
    )
    selected = [students[i] for i in (event.selection.rows if event else []) if i < len(students)]

    c1, c2 = st.columns(2)
    if c1.button(t('➖ Remove {n_selected} selected', n_selected=len(selected)), key=f"remove_students_{section['id']}",
                 disabled=not selected, width="stretch"):
        _run(lambda: course_service.remove_students(section['id'], [s['student_db_id'] for s in selected]),
             t("➖ {count} student(s) removed from section **{name}**.", count=len(selected), name=section['name']))
    c2.download_button(
        t("⬇️ Download class list (CSV)"),
        _class_list_csv(course_service, section),
        file_name=f"class_list_{section['course_code']}_{section['name']}.csv".replace(" ", "_"),
        mime="text/csv", key=f"download_class_list_{section['id']}", width="stretch",
    )


def _render_add_students(course_service: CourseService, student_service: StudentService, section: Dict[str, Any]):
    on_list = course_service.get_class_list_student_ids(section['id'])

    st.markdown(t("**Search and pick**"))
    query = st.text_input(t("Find students"), placeholder=t("Name or student ID"),
                          key=f"add_search_{section['id']}").strip()
    if query:
        found = [s for s in student_service.search_students(query, limit=SEARCH_RESULTS) if s['id'] not in on_list]
        if not found:
            st.caption(t("No students found who aren't already on this class list."))
        else:
            labels = {s['id']: f"{s['student_id']} - {s['name']}" for s in found}
            picked = st.multiselect(t("Students to add"), options=list(labels), format_func=labels.get,
                                    key=f"add_pick_{section['id']}_{query}")
            if st.button(t('➕ Add {n_picked} student(s)', n_picked=len(picked)), key=f"add_picked_{section['id']}",
                         type="primary", disabled=not picked):
                _run(lambda: course_service.add_students(section['id'], picked),
                     t("➕ {count} student(s) added to section **{name}**.", count=len(picked), name=section['name']))

    st.markdown(t("**Or paste student IDs**"))
    pasted = st.text_area(t("Student IDs"), placeholder=t("2021001, 2021002 ... (commas, spaces or one per line)"),
                          key=f"add_paste_{section['id']}_{_table_version()}", height=100)
    ids = list(dict.fromkeys(part for part in re.split(r"[\s,;]+", pasted) if part))
    if st.button(t('➕ Add {n_ids} pasted ID(s)', n_ids=len(ids)), key=f"add_pasted_{section['id']}", disabled=not ids):
        _add_pasted_ids(course_service, student_service, section, ids)


def _add_pasted_ids(course_service: CourseService, student_service: StudentService,
                    section: Dict[str, Any], ids: List[str]):
    db_ids, missing = [], []
    for student_id in ids:
        student = student_service.get_student_by_student_id(student_id)
        if student:
            db_ids.append(student['id'])
        else:
            missing.append(student_id)
    try:
        added = course_service.add_students(section['id'], db_ids)
    except CourseServiceError as e:
        st.error("❌ " + tm(e))
        return
    message = t("➕ {count} student(s) added to section **{name}**.", count=added, name=section['name'])
    if len(db_ids) > added:
        message += " " + t("{count} were already on it.", count=len(db_ids) - added)
    if missing:
        message += " " + t("⚠️ Not in the Student Registry: {ids}", ids=", ".join(missing[:20])
                           + (" ..." if len(missing) > 20 else ""))
    _flash(message, "warning" if missing else "success")
    _bump_table_version()
    st.rerun()


def _class_list_csv(course_service: CourseService, section: Dict[str, Any]) -> bytes:
    rows = [{'course_code': section['course_code'], 'section': section['name'], 'student_id': s['student_id'],
             'name': s['name'], 'department': s['department']}
            for s in course_service.get_class_list(section['id'])]
    return _csv_bytes(['course_code', 'section', 'student_id', 'name', 'department'], rows)


# ============================================================================
# Tab 3: import class lists
# ============================================================================

def _render_import_tab(course_service: CourseService, student_service: StudentService):
    st.markdown(
        t("Upload an **Excel (.xlsx)** or **CSV** file with one row per student and section. "
        "Required columns: `course_code`, `section`, `student_id`. Optional: `course_name`, `instructor` "
        "(used when a course or section is new)."))
    st.caption(t("Courses and sections that don't exist yet are created. Students must already be in the "
               "Student Registry. Importing the same file again is safe, and nobody is removed by an import."))
    st.download_button(t("⬇️ Download template (CSV)"), class_list_template_csv(),
                       file_name="class_lists_template.csv", mime="text/csv", key="btn_class_list_template")

    if 'class_list_upload_key' not in st.session_state:
        st.session_state['class_list_upload_key'] = 0
    uploaded = st.file_uploader(t("Class lists"), type=["xlsx", "csv"],
                                key=f"class_list_file_{st.session_state['class_list_upload_key']}")

    result = st.session_state.get('class_list_result')
    if result:
        st.success(t("✅ Import finished: **{added:,}** student(s) added to class lists, {courses} new course(s), "
                     "{sections} new section(s).", added=result['added'], courses=result['courses'],
                     sections=result['sections'])
                   + (" " + t("{count:,} skipped.", count=result['skipped']) if result['skipped'] else "")
                   + (" " + t("{count:,} row(s) with errors not imported.", count=result['errors'])
                      if result['errors'] else ""))
    if uploaded is None:
        return
    st.session_state['class_list_result'] = None

    try:
        table, ignored = read_class_list_table(uploaded.getvalue(), uploaded.name)
        plan = plan_class_list_import(table, course_service, student_service, ignored)
    except BulkImportError as e:
        st.error("❌ " + tm(e))
        return
    if not plan.rows:
        st.warning(t("The file has headers but no rows."))
        return

    counts = plan.counts
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(t("➕ To add"), f"{counts['add']:,}")
    c2.metric(t("📚 New courses"), len(plan.new_courses))
    c3.metric(t("👥 New sections"), len(plan.new_sections))
    c4.metric(t("➖ Skipped"), f"{counts['skip']:,}", help=t("Already on the class list, or repeated in the file"))
    c5.metric(t("❌ Errors"), f"{counts['error']:,}")
    if plan.ignored_columns:
        st.info(t('These columns are not used and will be ignored: {join}', join=', '.join(plan.ignored_columns)))

    if counts['error']:
        st.markdown(t("#### ❌ Rows with errors (not imported)"))
        dataframe(_plan_table(plan, "error"), hide_index=True, width="stretch")
        st.download_button(t("⬇️ Download the rows with errors"), class_list_errors_csv(plan),
                           file_name="class_lists_errors.csv", mime="text/csv", key="btn_class_list_errors")
    if plan.new_courses or plan.new_sections:
        with st.expander(t('📚 New courses and sections ({n_items} / {n_items2})', n_items=len(plan.new_courses), n_items2=len(plan.new_sections))):
            if plan.new_courses:
                dataframe([{'Course code': c['course_code'], 'Name': c['name']} for c in plan.new_courses],
                             hide_index=True, width="stretch")
            if plan.new_sections:
                dataframe([{'Course': s['course_code'], 'Section': s['name'],
                               'Instructor': s['instructor_name'] or '—'} for s in plan.new_sections],
                             hide_index=True, width="stretch")
    if counts['add']:
        with st.expander(t('➕ Students to add ({add:,})', add=counts['add']), expanded=counts['add'] <= 20):
            dataframe(_plan_table(plan, "add"), hide_index=True, width="stretch")
    if counts['skip']:
        with st.expander(t('➖ Skipped rows ({skip:,})', skip=counts['skip'])):
            dataframe(_plan_table(plan, "skip"), hide_index=True, width="stretch")

    if st.button(t('✅ Import {add:,} student(s)', add=counts['add']), type="primary",
                 disabled=not (counts['add'] or plan.new_sections), key="btn_class_list_import"):
        try:
            outcome = apply_class_list_import(plan, course_service)
        except BulkImportError as e:
            st.error("❌ " + tm(e))
            return
        st.session_state['class_list_result'] = outcome
        st.session_state['class_list_upload_key'] += 1   # clear the uploader
        _bump_table_version()
        st.rerun()


def _plan_table(plan: ClassListImportPlan, action: str) -> pd.DataFrame:
    rows = []
    for row in plan.with_action(action)[:PREVIEW_ROWS]:
        item = {'Row': row.row_number, 'Course': row.course_code, 'Section': row.section,
                'Student ID': row.student_id, 'Name': row.student_name}
        if action == "error":
            item['Error'] = "; ".join(tm(error) for error in row.errors)
        elif action == "skip":
            item['Why'] = tm(row.note) if row.note else row.note
        rows.append(item)
    return pd.DataFrame(rows)


# ============================================================================
# Helpers
# ============================================================================

def _run(action, success: str):
    """Run a change, then show `success` after the rerun (or the error now)."""
    try:
        action()
    except CourseServiceError as e:
        st.error("❌ " + tm(e))
        return
    except Exception as e:
        logger.error(f"Courses & Sections action failed: {e}")
        st.error(t('❌ Something went wrong: {e}', e=e))
        return
    _flash(success)
    _bump_table_version()
    st.rerun()


def _flash(message: str, kind: str = "success"):
    """Show a message on the next run (st.rerun() would discard one shown now)."""
    st.session_state[FLASH_KEY] = (kind, message)


def _show_flash():
    flash = st.session_state.pop(FLASH_KEY, None)
    if flash:
        kind, message = flash
        getattr(st, kind)(message)


def _table_version() -> int:
    return st.session_state.get(TABLE_VERSION_KEY, 0)


def _bump_table_version():
    """New table / form keys after a change: no selection points at a row that moved."""
    st.session_state[TABLE_VERSION_KEY] = _table_version() + 1
