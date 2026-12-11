"""
Bulk Import view of the Student Registry.

Tab 1 imports students from an Excel / CSV file (checked and previewed first,
saved in one transaction). Tab 2 enrolls face photos from a ZIP file named by
student ID, with a progress bar and a downloadable report.
"""

import time

import pandas as pd
import streamlit as st

from src.services.bulk_import_service import (
    MAX_ZIP_PHOTOS,
    BulkImportError,
    StudentImportPlan,
    apply_student_import,
    import_face_zip,
    plan_student_import,
    read_student_table,
    student_errors_csv,
    student_template_csv,
)
from src.services.enrollment_service import EnrollmentService
from src.services.student_service import StudentService
from src.utils.logger import get_logger
from src.ui.language import dataframe
from src.utils.i18n import t, tm

logger = get_logger(__name__)

PREVIEW_ROWS = 500   # rows shown per preview table (the import itself has no such limit)


def recognition_data_progress_text(done: int, total: int) -> str:
    """Progress bar text while face samples are read into the recognition data (gallery cache)."""
    return t("Preparing recognition data: {done:,} / {total:,} face samples ({percent}%)",
             done=done, total=total, percent=done * 100 // total)


def render_bulk_import_view(student_service: StudentService, enrollment_service: EnrollmentService):
    """Bulk import page: students from Excel/CSV, then their face photos from a ZIP."""
    st.subheader(t("📥 Bulk Import"))
    if st.button(t("⬅️ Back to Student Directory"), key="btn_back_bulk"):
        st.session_state['current_view'] = 'directory'
        st.rerun()
    st.caption(t("Step 1: import the student list. Step 2: import their face photos. "
               "Both are safe to repeat - nothing is duplicated."))

    tab_students, tab_faces = st.tabs([t("1️⃣ Students (Excel / CSV)"), t("2️⃣ Face photos (ZIP)")])
    with tab_students:
        _render_student_import(student_service)
    with tab_faces:
        _render_face_import(student_service, enrollment_service)


# ============================================================================
# Tab 1: students from Excel / CSV
# ============================================================================

def _render_student_import(student_service: StudentService):
    st.markdown(
        t("Upload an **Excel (.xlsx)** or **CSV** file with one student per row. "
        "Required columns: `student_id`, `name`. Optional: `email`, `department`, `notes`.")
    )
    st.download_button(t("⬇️ Download template (CSV)"), student_template_csv(),
                       file_name="students_template.csv", mime="text/csv", key="btn_student_template")

    if 'bulk_students_upload_key' not in st.session_state:
        st.session_state['bulk_students_upload_key'] = 0
    uploaded = st.file_uploader(t("Student list"), type=["xlsx", "csv"],
                                key=f"bulk_students_file_{st.session_state['bulk_students_upload_key']}")

    result = st.session_state.get('bulk_students_result')
    if result:
        st.success(t("✅ Import finished: **{created}** new student(s) added, **{updated}** updated, "
                     "{unchanged} unchanged.", created=result['created'], updated=result['updated'],
                     unchanged=result['unchanged'])
                   + (" " + t("{count} row(s) with errors skipped.", count=result['errors']) if result['errors'] else ""))
    if uploaded is None:
        return
    st.session_state['bulk_students_result'] = None

    data = uploaded.getvalue()
    try:
        table, ignored = read_student_table(data, uploaded.name)
        plan = plan_student_import(table, student_service, ignored)
    except BulkImportError as e:
        st.error("❌ " + tm(e))
        return
    if not plan.rows:
        st.warning(t("The file has headers but no student rows."))
        return

    counts = plan.counts
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(t("🆕 New"), counts["create"])
    c2.metric(t("✏️ Updated"), counts["update"])
    c3.metric(t("➖ Unchanged"), counts["unchanged"])
    c4.metric(t("❌ Errors"), counts["error"])
    if plan.ignored_columns:
        st.info(t('These columns are not used and will be ignored: {join}', join=', '.join(plan.ignored_columns)))

    if counts["error"]:
        st.markdown(t("#### ❌ Rows with errors (not imported)"))
        dataframe(_rows_table(plan, "error", with_errors=True), hide_index=True, width="stretch")
        st.download_button(t("⬇️ Download the rows with errors"), student_errors_csv(plan),
                           file_name="students_errors.csv", mime="text/csv", key="btn_student_errors")
        st.caption(t("Fix them in the file and upload it again; the rows already imported stay as they are."))

    if counts["create"]:
        with st.expander(t('🆕 New students ({create})', create=counts['create']), expanded=counts["create"] <= 20):
            dataframe(_rows_table(plan, "create"), hide_index=True, width="stretch")
    update_existing = True
    if counts["update"]:
        with st.expander(t('✏️ Students whose details change ({update})', update=counts['update'])):
            dataframe(_rows_table(plan, "update", with_changes=True), hide_index=True, width="stretch")
        update_existing = st.checkbox(t("Update the details of existing students"), value=True,
                                      key="chk_bulk_update_existing",
                                      help=t("Off: only new students are added; existing ones are left as they are. "
                                           "Empty cells never erase existing details."))

    to_save = counts["create"] + (counts["update"] if update_existing else 0)
    if st.button(t('✅ Import {to_save} student(s)', to_save=to_save), type="primary", disabled=to_save == 0,
                 key="btn_bulk_import_students"):
        try:
            outcome = apply_student_import(plan, student_service, update_existing=update_existing)
        except BulkImportError as e:
            st.error("❌ " + tm(e))
            return
        st.session_state['bulk_students_result'] = outcome
        st.session_state['bulk_students_upload_key'] += 1   # clear the uploader
        st.rerun()


def _rows_table(plan: StudentImportPlan, action: str, with_errors: bool = False,
                with_changes: bool = False) -> pd.DataFrame:
    rows = []
    for row in plan.with_action(action)[:PREVIEW_ROWS]:
        item = {"Row": row.row_number, "Student ID": row.student_id, "Name": row.name,
                "Email": row.email or "", "Department": row.department or ""}
        if with_changes:
            item["Changes"] = ", ".join(row.changes)
        if with_errors:
            item["Problem"] = "; ".join(tm(error) for error in row.errors)
        rows.append(item)
    return pd.DataFrame(rows)


# ============================================================================
# Tab 2: face photos from a ZIP
# ============================================================================

def _render_face_import(student_service: StudentService, enrollment_service: EnrollmentService):
    st.markdown(
        t("Upload a **ZIP file** of face photos named after the student IDs "
        "(import the student list first):")
    )
    st.code("photos.zip\n"
            "├── 2021001.jpg          ← one photo per student\n"
            "├── 2021002.jpg\n"
            "├── 2021003_2.jpg        ← extra photos: _2, -2 or \" (2)\"\n"
            "└── 2021004/             ← or one folder per student\n"
            "    ├── front.jpg\n"
            "    └── side.jpg", language=None)
    st.caption(t("Use clear, front-facing photos with one face each. Large photos are fine; they are "
               "shrunk automatically. Keep this page open while the import runs."))
    st.caption(t('Each ZIP can be up to {get_option:,} MB with up to {MAX_ZIP_PHOTOS:,} photos; '
                 'split larger photo sets into several ZIPs.', get_option=st.get_option('server.maxUploadSize'), MAX_ZIP_PHOTOS=MAX_ZIP_PHOTOS))

    if 'bulk_faces_upload_key' not in st.session_state:
        st.session_state['bulk_faces_upload_key'] = 0
    uploaded = st.file_uploader(t("Face photos (ZIP)"), type=["zip"],
                                key=f"bulk_faces_file_{st.session_state['bulk_faces_upload_key']}")
    skip_existing = st.checkbox(
        t("Skip students who already have face data"), value=True, key="chk_bulk_skip_faces",
        help=t("On: only students without face data are enrolled, so running the same ZIP again "
             "continues where an interrupted import stopped. Off: the photos are added as extra samples."))

    if uploaded is not None and st.button(t("🚀 Start face import"), type="primary", key="btn_bulk_import_faces"):
        progress_bar = st.progress(0.0, text=t("Starting..."))
        started = time.time()

        def show_progress(done: int, total: int, current: str):
            if done == total or done % 5 == 0:
                text = t("{done} / {total} photos", done=done, total=total) + (f" - {current}" if current else "")
                progress_bar.progress(done / total if total else 1.0, text=text)

        def show_gallery_progress(done: int, total: int):
            progress_bar.progress(done / total, text=recognition_data_progress_text(done, total))

        try:
            report = import_face_zip(uploaded, enrollment_service, student_service,   # no in-memory copy
                                     skip_students_with_faces=skip_existing, progress=show_progress,
                                     gallery_progress=show_gallery_progress)
        except BulkImportError as e:
            st.error("❌ " + tm(e))
            return
        except Exception as e:
            logger.exception("Face ZIP import failed")
            st.error(t('❌ The import stopped: {e}. Photos enrolled so far are kept; run it again to '
                       'continue.', e=e))
            return
        st.session_state['bulk_faces_report'] = (report, time.time() - started)
        st.session_state['bulk_faces_upload_key'] += 1
        st.rerun()

    stored = st.session_state.get('bulk_faces_report')
    if stored:
        _render_face_report(*stored)


def _render_face_report(report, seconds: float):
    counts = report.counts
    st.success(t('✅ Face import finished in {seconds:.0f} s. The live attendance camera picks up '
                 'new faces within about 30 seconds.', seconds=seconds))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(t("✅ Enrolled"), counts["enrolled"])
    c2.metric(t("⚠️ Enrolled with warning"), counts["warnings"])
    c3.metric(t("⏭️ Skipped"), counts["skipped"])
    c4.metric(t("❌ Failed"), counts["failed"])

    problems = [r for r in report.results if r.status == "failed" or (r.status == "enrolled" and r.message)]
    if problems:
        st.markdown(t("#### Photos to check"))
        dataframe(pd.DataFrame([{"File": r.path, "Student ID": r.student_id,
                                    "Result": t("❌ failed") if r.status == "failed" else t("⚠️ enrolled"),
                                    "Reason": tm(r.message) if r.message else r.message}
                                   for r in problems[:PREVIEW_ROWS]]),
                     hide_index=True, width="stretch")
    if report.ignored_files:
        st.caption(t('{n_items} file(s) in the ZIP are not photos and were ignored (e.g. {value}).', n_items=len(report.ignored_files), value=report.ignored_files[0]))

    col_a, col_b = st.columns(2)
    with col_a:
        st.download_button(t("⬇️ Download the full report (CSV)"), report.report_csv(),
                           file_name="face_import_report.csv", mime="text/csv", key="btn_face_report")
    with col_b:
        if report.students_without_faces:
            st.download_button(t('⬇️ {n_items} active student(s) still without face data (CSV)', n_items=len(report.students_without_faces)), report.missing_faces_csv(),
                               file_name="students_without_faces.csv", mime="text/csv",
                               key="btn_missing_faces")
        else:
            st.markdown(t("🎉 Every active student has face data."))
