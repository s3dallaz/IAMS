"""
Statistics, Analytics & Reports UI Page for Intelligent Attendance Monitoring System.

Provides an analytical dashboard for:
1. System-wide Key Attendance Metrics (Present, Late, Absent, Attendance %, Punctuality %)
2. Visual Analytics & Charts (Status distribution, course comparisons, trends, most absences)
3. Student Attendance Analysis with history breakdown, CSV export, and PDF Report generation
4. Session / Course Statistics with attendance breakdown, CSV export, and PDF Report generation
5. Filterable Attendance History with multi-parameter search, date filtering, and CSV export

Absences follow the rule of Session Details (StatisticsService). Only the
open tab runs, and report files are built when their download button is
clicked, so the page stays quick with tens of thousands of students.
"""

import streamlit as st
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any

from src.services.attendance_service import marked_by_label
from src.services.statistics_service import StatisticsService
from src.services.report_service import ReportService
from src.services.student_service import StudentService
from src.services.session_service import SessionService
from src.ui.access import sees_everything, visible_sessions
from src.ui.pages.login import current_user
from src.utils.logger import get_logger
from src.ui.language import dataframe
from src.utils.i18n import current_language, t, tm, tr_frame

logger = get_logger(__name__)

TOP_ABSENT_STUDENTS = 20      # rows of the "most absences" table
STUDENT_SEARCH_RESULTS = 50   # students offered in the picker for a search
ABSENCE_NOTE = ("Absent = expected but not marked. Expected students of a session are its section's class "
                "list (or, for a session without a section, every active student registered before it "
                "started), plus anyone marked in it. Totals count closed sessions only.")
STATUS_LABELS = {'present': "✅ Present", 'late': "⏰ Late", 'absent': "❌ Absent"}
_service_marked_by_label = marked_by_label


def marked_by_label(marked_by, verified_by=None) -> str:
    """'Camera', 'Instructor', ... in the current language."""
    return tm(_service_marked_by_label(marked_by, verified_by))


def render_statistics_reports_page():
    """Main entry point to render the Statistics, Analytics & Reports page."""
    st.title(t("📊 Statistics, Analytics & Reports"))
    st.caption(t("Attendance insights, history, and export"))
    st.markdown("---")
    
    # Initialize Services without loading heavy CV models or camera
    stats_service = StatisticsService()
    report_service = ReportService(statistics_service=stats_service)
    student_service = StudentService()
    session_service = SessionService()
    
    # Instructors: their own sessions and their history only (the overview
    # and single students' records are school-wide)
    user = current_user()
    if not sees_everything(user):
        tab_session, tab_history = st.tabs([t("📅 My Sessions"), t("🔍 My Attendance History")],
                                           key="stats_tab_instructor", on_change="rerun")
        if tab_session.open:
            with tab_session:
                render_session_course_tab(stats_service, report_service, session_service, user)
        if tab_history.open:
            with tab_history:
                render_filterable_history_tab(stats_service, report_service, session_service, user)
        return

    # Top Level Navigation: only the open tab runs
    tab_dash, tab_student, tab_session, tab_history = st.tabs([
        t("📈 Overview Dashboard"),
        t("👤 Student Statistics"),
        t("📅 Session & Course Analytics"),
        t("🔍 Filterable History & Export")
    ], key="stats_tab", on_change="rerun")
    
    if tab_dash.open:
        with tab_dash:
            render_overview_dashboard(stats_service)
    
    if tab_student.open:
        with tab_student:
            render_student_statistics_tab(stats_service, report_service, student_service)
    
    if tab_session.open:
        with tab_session:
            render_session_course_tab(stats_service, report_service, session_service)
    
    if tab_history.open:
        with tab_history:
            render_filterable_history_tab(stats_service, report_service, session_service)


# ============================================================================
# Tab 1: Overview Dashboard
# ============================================================================

def render_overview_dashboard(stats_service: StatisticsService):
    """Render high-level attendance summary cards and visual analytics."""
    st.subheader(t("📈 System-Wide Attendance Overview"))
    
    stats = stats_service.get_overall_dashboard_stats()
    
    # 1. Metric Cards
    cols = st.columns(6)
    cols[0].metric(t("Total Students"), f"{stats['total_students']:,}")
    cols[1].metric(t("Total Sessions"), stats['total_sessions'],
                   help=t('{active_sessions} active, {closed_sessions} closed', active_sessions=stats['active_sessions'], closed_sessions=stats['closed_sessions']))
    cols[2].metric(t("Attendance Rate"), f"{stats['attendance_rate']}%",
                   help=t("Attended / expected, over closed sessions"))
    cols[3].metric(t("Present"), f"{stats['total_present']:,}", delta=t("{rate}% on time", rate=stats['punctuality_rate']))
    cols[4].metric(t("Late"), f"{stats['total_late']:,}", delta_color="inverse")
    cols[5].metric(t("Absent"), f"{stats['total_absent']:,}", help=t("In closed sessions"))
    st.caption(t(ABSENCE_NOTE))
    
    st.markdown("---")
    
    # 2. Visual Analytics & Charts
    col_ch1, col_ch2 = st.columns(2)
    
    with col_ch1:
        st.markdown(t("##### 🥧 Present vs Late"))
        present = stats['total_present']
        late = stats['total_late']
        if (present + late) > 0:
            status_df = pd.DataFrame({
                'Status': [t('Present'), t('Late')],
                'Count': [present, late]
            })
            st.bar_chart(tr_frame(status_df).set_index(t('Status')), color="#3b82f6")
        else:
            st.info(t("No attendance records to chart yet."))
    
    course_stats = stats_service.get_course_statistics()
    with col_ch2:
        st.markdown(t("##### 📚 Course Attendance Comparison"))
        if course_stats:
            c_df = pd.DataFrame(course_stats)
            c_df_plot = c_df[['course_code', 'present_count', 'late_count']].rename(
                columns={'course_code': 'Course', 'present_count': 'Present', 'late_count': 'Late'}
            ).set_index('Course')
            st.bar_chart(tr_frame(c_df_plot))
        else:
            st.info(t("No course attendance data available."))
    
    st.markdown("---")
    
    trend = stats_service.get_attendance_trend()
    session_stats = stats_service.get_all_sessions_statistics()
    col_trend, col_sessions = st.columns(2)
    with col_trend:
        st.markdown(t("##### Attendance trend"))
        if trend:
            trend_df = pd.DataFrame(trend).rename(
                columns={
                    'attendance_date': 'Date',
                    'present_count': 'Present',
                    'late_count': 'Late',
                }
            )
            st.line_chart(tr_frame(trend_df), x=t('Date'), y=[t('Present'), t('Late')])
        else:
            st.info(t("No recorded attendance trend yet."))
    with col_sessions:
        st.markdown(t("##### Session comparison"))
        if session_stats:
            session_df = pd.DataFrame(session_stats).rename(
                columns={'session_name': 'Session', 'total_marked': 'Recorded attendance'}
            )
            st.bar_chart(tr_frame(session_df), x=t('Session'), y=t('Recorded attendance'))
        else:
            st.info(t("No sessions available for comparison."))
    
    # 3. The students who miss the most (a short list, not every student)
    st.markdown(t("##### 🚩 Students With the Most Absences"))
    top_absent = stats_service.get_students_with_most_absences(TOP_ABSENT_STUDENTS)
    if top_absent:
        dataframe([{
            'Student ID': s['student_id'],
            'Name': s['name'],
            'Department': s['department'],
            'Absent': s['absent_count'],
            'Expected Sessions': s['expected_sessions'],
            'Attendance': f"{s['attendance_percentage']}%",
            'Present': s['present_count'],
            'Late': s['late_count'],
        } for s in top_absent], hide_index=True, width="stretch")
        st.caption(t('Top {n_top_absent} by absences in closed sessions. Look up any student in the '
                     '**👤 Student Statistics** tab.', n_top_absent=len(top_absent)))
    else:
        st.info(t("No absences in closed sessions yet."))


# ============================================================================
# Tab 2: Student Statistics
# ============================================================================

def render_student_statistics_tab(
    stats_service: StatisticsService,
    report_service: ReportService,
    student_service: StudentService
):
    """Render individual student attendance statistics with history and report export."""
    st.subheader(t("👤 Individual Student Attendance Analysis"))
    
    # Search first: a picker with every registered student would be too heavy
    query = st.text_input(t("Find a student"), placeholder=t("Name or student ID"), key="stats_student_search")
    if not query.strip():
        st.info(t("Type a name or student ID to find a student."))
        return
    
    students = student_service.search_students(query, limit=STUDENT_SEARCH_RESULTS)
    if not students:
        st.info(t("No student matches."))
        return
    
    student_options = {s['id']: t("{name} (ID: {id})", name=s['name'], id=s['student_id']) for s in students}
    
    selected_id = st.selectbox(
        t("Select Student to Analyze"),
        options=list(student_options.keys()),
        format_func=lambda x: student_options[x],
        key="stats_student_selector"
    )
    if len(students) == STUDENT_SEARCH_RESULTS:
        st.caption(t('Showing the first {STUDENT_SEARCH_RESULTS} matches — type more to narrow it '
                     'down.', STUDENT_SEARCH_RESULTS=STUDENT_SEARCH_RESULTS))
    
    if not selected_id:
        return
    
    stats = stats_service.get_student_statistics(selected_id)
    if not stats:
        st.warning(t("Could not calculate statistics for selected student."))
        return
    
    # Student Summary Header
    st.markdown(f"### **{stats['name']}** (`{stats['student_id']}`)")
    st.caption(t('Department: {department} | Status: {value}', department=stats['department'], value='Active' if stats['is_active'] else 'Inactive'))
    
    # Metrics Row
    m = st.columns(6)
    m[0].metric(t("Expected Sessions"), stats['expected_sessions'], help=t("Closed sessions held after registering"))
    m[1].metric(t("Present (On Time)"), stats['present_count'])
    m[2].metric(t("Late"), stats['late_count'])
    m[3].metric(t("Absent"), stats['absent_count'], help=t("Closed sessions missed"))
    m[4].metric(t("Attendance"), f"{stats['attendance_percentage']}%")
    m[5].metric(t("On-time Rate"), f"{stats['punctuality_percentage']}%")
    
    st.markdown("---")
    
    # Export Buttons: the files are built when clicked
    col_exp1, col_exp2 = st.columns(2)
    with col_exp1:
        st.download_button(
            label=t("📥 Download Student CSV Report"),
            data=lambda: report_service.export_student_summary_csv(stats),
            file_name=f"attendance_student_{stats['student_id']}.csv",
            mime="text/csv",
            on_click="ignore",
            key=f"btn_dl_csv_stu_{selected_id}"
        )
    with col_exp2:
        st.download_button(
            label=t("📄 Download Student PDF Report"),
            data=lambda lang=current_language(): report_service.generate_student_report_pdf(stats, language=lang),
            file_name=f"attendance_student_{stats['student_id']}.pdf",
            mime="application/pdf",
            on_click="ignore",
            key=f"btn_dl_pdf_stu_{selected_id}"
        )
    
    st.markdown("---")
    
    # History Table for this student: attended sessions, then the ones missed
    st.markdown(t("#### 📋 Attendance History"))
    table_data = [{
        'Session Name': r.get('session_name', '—'),
        'Course': r.get('course_code') or '—',
        'Status': t(STATUS_LABELS.get(r.get('status'), r.get('status'))),
        'Marked Time': format_datetime(r.get('marked_at')),
        'Confidence': f"{r.get('detection_confidence', 0):.2f}" if r.get('detection_confidence') is not None else '—',
        'Marked By': marked_by_label(r.get('marked_by'), r.get('verified_by')) or '—'
    } for r in stats.get('history', [])]
    table_data += [{
        'Session Name': r.get('session_name', '—'),
        'Course': r.get('course_code') or '—',
        'Status': t(STATUS_LABELS['absent']),
        'Marked Time': t("(session {start})", start=format_datetime(r.get('session_start_time'))),
        'Confidence': '—',
        'Marked By': '—'
    } for r in stats.get('missed_sessions', [])]
    if table_data:
        dataframe(table_data, hide_index=True, width="stretch")
    else:
        st.info(t("No attendance recorded for this student yet."))


# ============================================================================
# Tab 3: Session & Course Analytics
# ============================================================================

def render_session_course_tab(
    stats_service: StatisticsService,
    report_service: ReportService,
    session_service: SessionService,
    user: Optional[Dict[str, Any]] = None
):
    """
    Render session and course attendance statistics and document export.
    With an instructor `user`: their own sessions and sections only.
    """
    st.subheader(t("📅 Session & Course Attendance Analytics"))

    everything = user is None or sees_everything(user)
    sessions = session_service.get_all_sessions()
    if not everything:
        sessions = visible_sessions(user, sessions)
    if not sessions:
        st.info(t("No sessions created in system.") if everything else t("No sessions for your classes yet."))
        return
    
    # Narrow the session list to one section (sessions without one: "No section")
    section_labels = {}
    for s in sessions:
        if s.get('section_id'):
            section_labels[s['section_id']] = f"{s.get('course_code') or '—'} / {s['section_name']}"
    if section_labels:
        filter_options = ["all"] + sorted(section_labels, key=lambda i: section_labels[i].lower()) + ["none"]
        section_filter = st.selectbox(
            t("Course / section"), filter_options,
            format_func=lambda o: {"all": "All sessions", "none": "No section"}.get(o) or section_labels[o],
            key="stats_section_filter",
        )
        if section_filter == "none":
            sessions = [s for s in sessions if not s.get('section_id')]
        elif section_filter != "all":
            sessions = [s for s in sessions if s.get('section_id') == section_filter]
        if not sessions:
            st.info(t("No sessions match."))
            return

    session_options = {s['id']: f"#{s['id']} - {s['session_name']} ({s.get('course_code') or t('General')}"
                                + (f" / {s['section_name']})" if s.get('section_name') else ")")
                       for s in sessions}
    
    selected_sess_id = st.selectbox(
        t("Select Session to Inspect"),
        options=list(session_options.keys()),
        format_func=lambda x: session_options[x],
        key="stats_session_selector"
    )
    
    if not selected_sess_id:
        return
    
    sess_stats = stats_service.get_session_statistics(selected_sess_id)
    if not sess_stats:
        st.warning(t("Could not calculate statistics for selected session."))
        return
    
    # Session Header
    st.markdown(f"### **{sess_stats['session_name']}** (`{sess_stats['course_code']}`)")
    if sess_stats.get('section_name'):
        st.caption(t("Section **{section}**", section=sess_stats['section_name'])
                   + (f" · {sess_stats['instructor_name']}" if sess_stats.get('instructor_name') else "")
                   + " · " + t("only its class list is expected"))
    st.caption(t('Start Time: {format_datetime} | Status: {upper} | Late Cutoff: '
                 '{late_threshold_minutes} min', format_datetime=format_datetime(sess_stats['start_time']), upper=t(sess_stats['status'].capitalize()), late_threshold_minutes=sess_stats['late_threshold_minutes']))
    
    # Metrics: the same numbers as Session Management -> Session Details
    started = sess_stats['absence_supported']
    c = st.columns(7)
    c[6].metric(t("Left early"), sess_stats.get('left_early_count', 0),
                help=t("Checked in, but missed a check-out or spot check"))
    c[0].metric(t("Expected"), f"{sess_stats['expected_students']:,}" if started else "—")
    c[1].metric(t("Present"), sess_stats['present_count'])
    c[2].metric(t("Late"), sess_stats['late_count'])
    c[3].metric(t("Absent"), f"{sess_stats['absent_count']:,}" if started else "—")
    c[4].metric(t("Attendance"), f"{sess_stats['attendance_percentage']}%" if started else "—")
    c[5].metric(t("On-time Rate"), f"{sess_stats['punctuality_percentage']}%")
    if not started:
        st.caption(t("This session has not started yet."))
    elif sess_stats['status'] == 'active':
        st.caption(t("The session is still running: Absent means *not marked yet*."))
    
    st.markdown("---")
    
    # Export Buttons: the files are built when clicked
    col_e1, col_e2 = st.columns(2)
    with col_e1:
        st.download_button(
            label=t("📥 Download Session CSV Report"),
            data=lambda: report_service.export_session_summary_csv(sess_stats),
            file_name=f"attendance_session_{selected_sess_id}.csv",
            mime="text/csv",
            on_click="ignore",
            help=t("Every expected student: present, late and absent"),
            key=f"btn_dl_csv_sess_{selected_sess_id}"
        )
    with col_e2:
        st.download_button(
            label=t("📄 Download Session PDF Report"),
            data=lambda lang=current_language(): report_service.generate_session_report_pdf(sess_stats, language=lang),
            file_name=f"attendance_session_{selected_sess_id}.pdf",
            mime="application/pdf",
            on_click="ignore",
            key=f"btn_dl_pdf_sess_{selected_sess_id}"
        )
    
    st.markdown("---")
    
    # Records Table
    st.markdown(t("#### 👥 Marked Students in this Session"))
    records = sess_stats.get('records', [])
    if records:
        table_rows = []
        for r in records:
            table_rows.append({
                'Student ID': r.get('student_id', '—'),
                'Name': r.get('student_name', '—'),
                'Department': r.get('student_department', '—'),
                'Status': t("🚪 Left early") if r.get('left_early') else t(STATUS_LABELS.get(r.get('status'), r.get('status'))),
                'Marked Time': format_datetime(r.get('marked_at')),
                'Confidence': f"{r.get('detection_confidence', 0):.2f}" if r.get('detection_confidence') is not None else '—',
                'Liveness': f"{r.get('liveness_score', 0):.2f}" if r.get('liveness_score') is not None else '—',
                'Marked By': marked_by_label(r.get('marked_by'), r.get('verified_by')) or '—'
            })
        dataframe(table_rows, hide_index=True, width="stretch")
    else:
        st.info(t("No attendance records logged for this session yet."))
    if started:
        st.caption(t("Absent students are in the CSV report and in **Session Management → Session Details**."))
    
    if not everything:   # a course mixes several instructors' sections
        own_sections = {s['section_id'] for s in sessions if s.get('section_id')}
        section_stats = [r for r in stats_service.get_section_statistics() if r['section_id'] in own_sections]
        if section_stats:
            st.markdown(t("#### My sections"))
            dataframe([{
                'Course': r['course_code'], 'Section': r['section_name'], 'Class list': r['class_list_size'],
                'Sessions': r['total_sessions'], 'Present': r['present_count'], 'Late': r['late_count'],
                'Absent': r['absent_count'], 'Attendance %': r['attendance_rate'],
            } for r in section_stats], hide_index=True)
            st.caption(t(ABSENCE_NOTE))
        return

    st.markdown(t("#### Course summary"))
    course_stats = stats_service.get_course_statistics()
    if course_stats:
        course_rows = pd.DataFrame(course_stats).rename(
            columns={
                'course_code': 'Course',
                'total_sessions': 'Sessions',
                'total_marked': 'Recorded attendance',
                'present_count': 'Present',
                'late_count': 'Late',
                'absent_count': 'Absent',
                'attendance_rate': 'Attendance %',
            }
        )[['Course', 'Sessions', 'Recorded attendance', 'Present', 'Late', 'Absent', 'Attendance %']]
        dataframe(course_rows, hide_index=True)
        st.caption(t(ABSENCE_NOTE))
    else:
        st.info(t("No course data available."))

    section_stats = stats_service.get_section_statistics()
    if section_stats:
        st.markdown(t("#### Section summary"))
        dataframe([{
            'Course': r['course_code'],
            'Section': r['section_name'],
            'Instructor': r['instructor_name'] or '—',
            'Class list': r['class_list_size'],
            'Sessions': r['total_sessions'],
            'Present': r['present_count'],
            'Late': r['late_count'],
            'Absent': r['absent_count'],
            'Attendance %': r['attendance_rate'],
        } for r in section_stats], hide_index=True)


# ============================================================================
# Tab 4: Filterable Attendance History
# ============================================================================

def render_filterable_history_tab(
    stats_service: StatisticsService,
    report_service: ReportService,
    session_service: SessionService,
    user: Optional[Dict[str, Any]] = None
):
    """
    Render search and multi-parameter filterable history with CSV export.
    With an instructor `user`: records of their own sessions only.
    """
    everything = user is None or sees_everything(user)
    st.subheader(t("🔍 Searchable Attendance History"))
    st.markdown(t("Filter attendance records across students, courses, sessions, statuses, and date ranges."))
    
    # Filter Controls
    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        f_student_id = st.text_input(t("Filter Student ID"), placeholder="e.g., 2021001", key="hist_f_stu_id")
        f_student_name = st.text_input(t("Filter Student Name"), placeholder=t("e.g., John"), key="hist_f_stu_name")
    with col_f2:
        f_course = st.text_input(t("Filter Course Code"), placeholder=t("e.g., CS101"), key="hist_f_course")
        f_status = st.selectbox(t("Status"), ["All", "Present", "Late"], format_func=t, key="hist_f_status")
    with col_f3:
        all_sessions = session_service.get_all_sessions()
        if not everything:
            all_sessions = visible_sessions(user, all_sessions)
        sess_map = {s['id']: s['session_name'] for s in all_sessions}
        sess_options = ["All"] + list(sess_map.keys())
        f_session = st.selectbox(
            t("Session"),
            options=sess_options,
            format_func=lambda x: t("All Sessions") if x == "All" else f"#{x} - {sess_map[x]}",
            key="hist_f_session"
        )
        
        # Date Range Filter
        f_date_enable = st.checkbox(t("Filter by Date Range"), value=False, key="hist_f_date_enable")
        
    start_date_val = None
    end_date_val = None
    if f_date_enable:
        col_d1, col_d2 = st.columns(2)
        with col_d1:
            d_start = st.date_input(t("Start Date"), value=datetime.now().date() - timedelta(days=30), key="hist_d_start")
            start_date_val = d_start.strftime('%Y-%m-%d')
        with col_d2:
            d_end = st.date_input(t("End Date"), value=datetime.now().date(), key="hist_d_end")
            end_date_val = d_end.strftime('%Y-%m-%d')
    
    # Query filtered data through service
    session_id_param = None if f_session == "All" else int(f_session)
    status_param = None if f_status == "All" else f_status.lower()
    
    records = stats_service.get_filtered_history(
        student_id_str=f_student_id if f_student_id else None,
        student_name=f_student_name if f_student_name else None,
        course_code=f_course if f_course else None,
        session_id=session_id_param,
        status=status_param,
        start_date=start_date_val,
        end_date=end_date_val
    )
    if not everything:
        records = [r for r in records if r['session_id'] in sess_map]
    
    st.markdown("---")
    
    # Results Count & CSV Export
    col_res_hdr, col_res_btn = st.columns([3, 1])
    with col_res_hdr:
        st.markdown(t('#### Found **{n_records}** Record(s)', n_records=len(records)))
    with col_res_btn:
        if records:
            st.download_button(
                label=t("📥 Export to CSV"),
                data=lambda: report_service.export_attendance_history_csv(records),
                on_click="ignore",
                file_name=f"attendance_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                key="btn_export_history_csv"
            )
    
    if not records:
        st.info(t("No attendance records match the selected filters."))
        return
    
    # Table Display
    display_rows = []
    for r in records:
        display_rows.append({
            'Record ID': r['record_id'],
            'Student ID': r['student_id'],
            'Student Name': r['student_name'],
            'Course': r.get('course_code') or '—',
            'Session': r['session_name'],
            'Status': t("🚪 Left early") if r.get('left_early') else (t("✅ Present") if r['status'] == 'present' else t("⏰ Late")),
            'Marked At': format_datetime(r['marked_at']),
            'Confidence': f"{r.get('detection_confidence', 0):.2f}" if r.get('detection_confidence') is not None else '—',
            'Liveness': f"{r.get('liveness_score', 0):.2f}" if r.get('liveness_score') is not None else '—',
            'Marked By': marked_by_label(r.get('marked_by'), r.get('verified_by')) or '—'
        })
        
    dataframe(display_rows, hide_index=True)


def format_datetime(dt_string: Optional[str]) -> str:
    """Format a datetime string for clean display."""
    if not dt_string:
        return '—'
    try:
        dt = datetime.fromisoformat(dt_string.replace(' ', 'T'))
        return dt.strftime('%Y-%m-%d %H:%M')
    except Exception:
        return dt_string
