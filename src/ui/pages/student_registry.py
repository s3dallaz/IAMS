"""
Student Registry and Face Dataset Management UI Page.

Provides a clean, reliable, single-page Streamlit interface for:
1. Viewing all students in a live directory table with search, status filters, and instant action buttons.
2. Registering new students with immediate SQLite persistence, verification, and live directory updates.
3. Editing student profile information with direct feedback.
4. Deleting students safely with explicit confirmation (including cascade deletion of enrollments/attendance).
5. Managing student face datasets (continuous live preview, photo capture, approve/retake workflow, and reset dataset confirmation).
"""

import csv
import io

import config
import streamlit as st
import cv2
import numpy as np
import time
from datetime import datetime, timezone
from typing import Optional, List

from src.services.student_service import (
    StudentService,
    InvalidStudentDataError,
    DuplicateStudentError,
    StudentNotFoundError,
    StudentServiceError
)
from src.services.enrollment_service import (
    DuplicateFaceError,
    EnrollmentService,
    EnrollmentServiceError,
    FaceNeedsConfirmationError,
    InvalidFaceImageError
)
from src.computer_vision.camera_devices import CameraNotFoundError, create_camera
from src.computer_vision.camera_manager import CameraManager
from src.ui.pages.camera_picker import render_camera_picker
from src.ui.pages.bulk_import import recognition_data_progress_text, render_bulk_import_view
from src.utils.logger import get_logger
from src.ui.language import dataframe
from src.utils.i18n import t, tm

logger = get_logger(__name__)

DIRECTORY_PAGE_SIZE = 25   # students per page in the "Manage Students" action list


def release_registration_camera():
    """Ensure the registration camera is released and session state reset."""
    if st.session_state.get('reg_cam_manager') is not None:
        try:
            st.session_state['reg_cam_manager'].release()
        except Exception as e:
            logger.error(f"Error releasing registration camera: {e}")
        st.session_state['reg_cam_manager'] = None
    st.session_state['reg_cam_active'] = False
    st.session_state['captured_photo_preview'] = None
    st.session_state['camera_face_confirm'] = None


def render_student_registry():
    """Main entry point for Student Registry and Face Dataset Management."""
    st.title(t("👥 Student Registry & Face Management"))
    st.caption(t("Student Profiles, Face Dataset Enrollment & Appearance Management"))
    st.markdown("---")
    
    student_service = StudentService()
    enrollment_service = EnrollmentService()
    
    # Initialize state keys
    if 'current_view' not in st.session_state:
        st.session_state['current_view'] = 'directory'  # 'directory', 'add', 'edit', 'manage_face', 'bulk_import'
    if 'selected_student_id' not in st.session_state:
        st.session_state['selected_student_id'] = None
    if 'confirm_delete_id' not in st.session_state:
        st.session_state['confirm_delete_id'] = None
    if 'confirm_reset_face_id' not in st.session_state:
        st.session_state['confirm_reset_face_id'] = None
    if 'reg_cam_active' not in st.session_state:
        st.session_state['reg_cam_active'] = False
    if 'reg_cam_manager' not in st.session_state:
        st.session_state['reg_cam_manager'] = None
    if 'captured_photo_preview' not in st.session_state:
        st.session_state['captured_photo_preview'] = None
    if 'registry_feedback' not in st.session_state:
        st.session_state['registry_feedback'] = None
        
    # Show top feedback banner if set
    if st.session_state.get('registry_feedback'):
        fb_type, fb_msg = st.session_state['registry_feedback']
        if fb_type == 'success':
            st.success(fb_msg)
        elif fb_type == 'error':
            st.error(fb_msg)
        elif fb_type == 'info':
            st.info(fb_msg)
        st.session_state['registry_feedback'] = None

    # Route based on current_view
    view = st.session_state['current_view']
    
    if view == 'manage_face' and st.session_state.get('selected_student_id') is not None:
        render_manage_face_view(student_service, enrollment_service, st.session_state['selected_student_id'])
    elif view == 'edit' and st.session_state.get('selected_student_id') is not None:
        render_edit_student_view(student_service, st.session_state['selected_student_id'])
    elif view == 'add':
        render_add_student_view(student_service)
    elif view == 'bulk_import':
        render_bulk_import_view(student_service, enrollment_service)
    else:
        # Default view: Full Directory with Add expander and table actions
        render_directory_view(student_service, enrollment_service)


# ============================================================================
# Recognition data (gallery cache)
# ============================================================================

def render_recognition_data_panel(enrollment_service: EnrollmentService):
    """
    Whether the face samples are prepared for live attendance, with a button
    that prepares them (progress bar). Samples added here or by a bulk import
    are prepared automatically; a full preparation is needed on a new machine,
    after copying the data, or as a repair.
    """
    try:
        status = enrollment_service.gallery_cache_status()
    except Exception as e:
        logger.warning(f"Could not read the recognition data status: {e}")
        return
    samples, pending = status["samples"], status["pending"]
    if samples == 0:
        return

    col_msg, col_btn = st.columns([3, 1])
    with col_msg:
        if pending:
            st.warning(t('⚠️ **Recognition data needs preparing:** {pending:,} of {samples:,} face '
                         'samples are not prepared. Prepare them now - otherwise starting attendance does '
                         'it first (about a minute for 10,000 samples).', pending=pending, samples=samples))
        else:
            st.caption(t('✅ Recognition data ready: {samples:,} face samples. Attendance starts at once.', samples=samples))
    with col_btn:
        if pending:
            clicked = st.button(t("⚙️ Prepare recognition data"), type="primary", width="stretch",
                                key="btn_prepare_recognition_data")
        else:
            clicked = st.button(t("🔄 Rebuild recognition data"), width="stretch", key="btn_rebuild_recognition_data",
                                help=t("Reads every face sample again (repair). Takes about a minute for 10,000 samples."))
    if not clicked:
        return

    release_registration_camera()
    progress_bar = st.progress(0.0, text=t("Preparing recognition data..."))

    def show_progress(done: int, total: int):
        progress_bar.progress(done / total, text=recognition_data_progress_text(done, total))

    started = time.time()
    try:
        prepared = enrollment_service.prepare_recognition_data(progress=show_progress, rebuild=not pending)
    except Exception as e:
        logger.exception("Preparing the recognition data failed")
        st.error(t('❌ Could not prepare the recognition data: {e}', e=e))
        return
    st.session_state['registry_feedback'] = (
        'success', t("✅ Recognition data ready: {count:,} face samples prepared in {seconds:.0f} s.",
                     count=prepared, seconds=time.time() - started))
    st.rerun()


DUPLICATE_SCAN_ROWS = 500   # pairs shown in the table (the CSV has all of them)


def render_duplicate_faces_panel(student_service: StudentService, enrollment_service: EnrollmentService):
    """
    Scan every enrolled face against all the others for students who share a
    face (one person enrolled under two IDs, or a photo under the wrong ID).
    Live attendance rejects such faces as ambiguous, so neither is marked.
    """
    scan = st.session_state.get('duplicate_face_scan')
    with st.expander(t("🔎 Find students who share a face"), expanded=scan is not None):
        st.caption(t("Compares every enrolled face with all the others. A face enrolled under two student IDs "
                   "is not recognized at attendance, so neither student is marked present."))
        if st.button(t("🔎 Scan for duplicate faces"), key="btn_scan_duplicate_faces"):
            release_registration_camera()
            progress_bar = st.progress(0.0, text=t("Comparing faces..."))

            def show_progress(done: int, total: int):
                progress_bar.progress(done / total, text=t("Comparing faces: {percent}%", percent=done * 100 // total))

            started = time.time()
            try:
                pairs = enrollment_service.find_duplicate_faces(progress=show_progress)
            except Exception as e:
                logger.exception("Duplicate face scan failed")
                st.error(t('❌ The scan failed: {e}', e=e))
                return
            st.session_state['duplicate_face_scan'] = (pairs, time.time() - started)
            st.rerun()
        if scan is None:
            return

        pairs, seconds = scan
        if not pairs:
            st.success(t('✅ No students share a face (scanned in {seconds:.0f} s).', seconds=seconds))
            return
        same = sum(1 for pair in pairs if pair.same_face)
        st.warning(t('⚠️ **{n_pairs:,} pair(s) of students** have very similar faces ({same:,} almost '
                     'certainly the same person) - scanned in {seconds:.0f} s. Open the student whose '
                     'face data is wrong and use **Reset Face Dataset**, then enroll the right photo.', n_pairs=len(pairs), same=same, seconds=seconds))
        students = {s['student_id']: s for s in student_service.get_all_students(active_only=False)}

        def name(student_id: str) -> str:
            return students[student_id]['name'] if student_id in students else "?"

        rows = [{"Student A": pair.student_a, "Name A": name(pair.student_a),
                 "Student B": pair.student_b, "Name B": name(pair.student_b),
                 "Distance": round(pair.distance, 3),
                 "Verdict": t("⛔ Same face") if pair.same_face else t("⚠️ Similar")} for pair in pairs]
        dataframe(rows[:DUPLICATE_SCAN_ROWS], hide_index=True, width="stretch")
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(["student_a", "name_a", "student_b", "name_b", "distance", "verdict"])
        writer.writerows([r["Student A"], r["Name A"], r["Student B"], r["Name B"], r["Distance"],
                          "same face" if pair.same_face else "similar"] for r, pair in zip(rows, pairs))
        col_csv, col_pick, col_open = st.columns([1, 2, 1])
        col_csv.download_button(t("⬇️ All pairs (CSV)"), buffer.getvalue().encode("utf-8-sig"),
                                file_name="duplicate_faces.csv",
                                mime="text/csv", key="btn_duplicate_faces_csv")
        listed = sorted({sid for pair in pairs[:DUPLICATE_SCAN_ROWS] for sid in (pair.student_a, pair.student_b)
                         if sid in students})
        picked = col_pick.selectbox(t("Student"), listed, format_func=lambda sid: f"{sid} - {name(sid)}",
                                    key="select_duplicate_student", label_visibility="collapsed")
        if col_open.button(t("📸 Open face data"), key="btn_open_duplicate_student", disabled=not listed):
            st.session_state['duplicate_face_scan'] = None   # the data is about to change
            st.session_state['selected_student_id'] = students[picked]['id']
            st.session_state['current_view'] = 'manage_face'
            st.rerun()


# ============================================================================
# View 1: Main Directory & Student List
# ============================================================================

def render_directory_view(service: StudentService, enrollment_service: EnrollmentService):
    """Render the main directory list with quick actions (Edit, Manage Face, Delete, Activate/Deactivate)."""
    
    # Top Action Bar
    col_hdr, col_btn, col_bulk = st.columns([2, 1, 1])
    with col_hdr:
        st.subheader(t("📋 Student Directory"))
    with col_btn:
        if st.button(t("➕ Add New Student"), type="primary", width="stretch", key="btn_open_add_student"):
            release_registration_camera()
            st.session_state['current_view'] = 'add'
            st.rerun()
    with col_bulk:
        if st.button(t("📥 Bulk Import"), width="stretch", key="btn_open_bulk_import",
                     help=t("Add many students from Excel / CSV and their face photos from a ZIP")):
            release_registration_camera()
            st.session_state['current_view'] = 'bulk_import'
            st.rerun()

    render_recognition_data_panel(enrollment_service)
    render_duplicate_faces_panel(service, enrollment_service)

    # Search and Filter
    col_s1, col_s2 = st.columns([2, 1])
    with col_s1:
        search_query = st.text_input(
            t("Search by ID or Name"),
            placeholder=t("Type student ID or name..."),
            key="input_search_query"
        )
    with col_s2:
        status_filter = st.selectbox(
            t("Status Filter"),
            options=["All Students", "Active Students", "Inactive Students"], format_func=t,
            key="select_status_filter"
        )

    # Fetch students directly from SQLite
    try:
        if status_filter == "Active Students":
            students = service.get_all_students(active_only=True)
        elif status_filter == "Inactive Students":
            all_s = service.get_all_students(active_only=False)
            students = [s for s in all_s if s['is_active'] == 0]
        else:
            students = service.get_all_students(active_only=False)

        if search_query:
            q = search_query.strip().lower()
            students = [s for s in students if q in s['student_id'].lower() or q in s['name'].lower()]

        st.caption(t('Total: {n_students} student(s)', n_students=len(students)))

        if not students:
            st.info(t("No students found matching current criteria. Click **➕ Add New Student** above to register."))
            return

        # Overview Table (face sample counts of all students in one query)
        samples_counts = enrollment_service.get_all_samples_counts()
        table_rows = []
        for s in students:
            samples_cnt = samples_counts.get(s['id'], 0)
            face_status = (t("✅ {count} sample(s)", count=samples_cnt) if samples_cnt > 0
                           else t("⚠️ No face data"))
            table_rows.append({
                'ID': s['student_id'],
                'Name': s['name'],
                'Department': s['department'] or '—',
                'Status': t("Active") if s['is_active'] else t("Inactive"),
                'Face Dataset': face_status,
                'Enrolled At': format_datetime(s['enrolled_at'])
            })
        dataframe(table_rows, width="stretch", hide_index=True)

        st.markdown(t("#### ⚡ Manage Students"))
        
        # Confirmation box for delete if triggered
        del_target_id = st.session_state.get('confirm_delete_id')
        if del_target_id:
            del_student = service.get_student_by_id(del_target_id)
            if del_student:
                st.warning(t('⚠️ **Are you sure you want to permanently delete {name} '
                             '(`{student_id}`)?**\nThis will also remove all face samples and attendance '
                             'records.', name=del_student['name'], student_id=del_student['student_id']))
                col_d1, col_d2 = st.columns(2)
                with col_d1:
                    if st.button(t("❌ Cancel Deletion"), key="btn_cancel_delete", width="stretch"):
                        st.session_state['confirm_delete_id'] = None
                        st.rerun()
                with col_d2:
                    if st.button(t("🗑️ Yes, Delete Student"), type="primary", key="btn_confirm_delete", width="stretch"):
                        try:
                            # Clean up face samples folder first
                            enrollment_service.clear_student_face_dataset(del_target_id)
                            # Delete from database
                            service.delete_student(del_target_id)
                            st.session_state['confirm_delete_id'] = None
                            st.session_state['registry_feedback'] = ('success', t("✅ Student **{name}** deleted successfully.", name=del_student['name']))
                            st.rerun()
                        except Exception as e:
                            st.error(t('❌ Failed to delete student: {e}', e=e))
                st.markdown("---")

        # Action rows, a page at a time (hundreds of rows of buttons make the page slow)
        page_count = max(1, -(-len(students) // DIRECTORY_PAGE_SIZE))
        if page_count > 1:
            # A narrower search can leave the remembered page past the last one
            if st.session_state.get("input_directory_page", 1) > page_count:
                st.session_state["input_directory_page"] = page_count
            page = st.number_input(t('Page (of {page_count}, {DIRECTORY_PAGE_SIZE} students each)', page_count=page_count, DIRECTORY_PAGE_SIZE=DIRECTORY_PAGE_SIZE),
                                   min_value=1, max_value=page_count, step=1,
                                   key="input_directory_page")
        else:
            page = 1
        page_students = students[(page - 1) * DIRECTORY_PAGE_SIZE:page * DIRECTORY_PAGE_SIZE]
        for s in page_students:
            samples_cnt = samples_counts.get(s['id'], 0)
            face_badge = (t("📸 Manage Face ({count})", count=samples_cnt) if samples_cnt > 0
                          else t("📸 Add Face Data"))
            
            row_cols = st.columns([1.5, 2.5, 2, 1.5, 1.2, 0.8])
            row_cols[0].write(f"`{s['student_id']}`")
            row_cols[1].write(f"**{s['name']}**")
            
            with row_cols[2]:
                if st.button(face_badge, key=f"btn_face_{s['id']}", width="stretch"):
                    release_registration_camera()
                    st.session_state['selected_student_id'] = s['id']
                    st.session_state['current_view'] = 'manage_face'
                    st.rerun()
                    
            with row_cols[3]:
                if st.button(t("✏️ Edit"), key=f"btn_edit_{s['id']}", width="stretch"):
                    st.session_state['selected_student_id'] = s['id']
                    st.session_state['current_view'] = 'edit'
                    st.rerun()
                    
            with row_cols[4]:
                if st.button(t("🗑️ Delete"), key=f"btn_del_{s['id']}", width="stretch"):
                    st.session_state['confirm_delete_id'] = s['id']
                    st.rerun()
                    
            with row_cols[5]:
                if s['is_active']:
                    if st.button("✗", key=f"btn_deact_{s['id']}", help=t("Deactivate student")):
                        service.deactivate_student(s['id'])
                        st.rerun()
                else:
                    if st.button("✓", key=f"btn_act_{s['id']}", help=t("Activate student"), type="primary"):
                        service.activate_student(s['id'])
                        st.rerun()

    except Exception as e:
        logger.error(f"Error rendering student directory: {e}")
        st.error(t('❌ Error loading student directory: {e}', e=e))


# ============================================================================
# View 2: Add New Student
# ============================================================================

def render_add_student_view(service: StudentService):
    """Render Add Student form with immediate database insertion, verification, and return to directory."""
    st.subheader(t("➕ Register New Student"))
    st.markdown(t("Enter student information. The student will immediately be added to SQLite and available in the directory."))
    
    if st.button(t("⬅️ Back to Student Directory"), key="btn_back_add_top", width="content"):
        st.session_state['current_view'] = 'directory'
        st.rerun()
        
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    with col1:
        new_id = st.text_input(t("Student ID *"), placeholder="e.g., 2021001", key="input_new_student_id")
        new_name = st.text_input(t("Full Name *"), placeholder=t("e.g., Jane Doe"), key="input_new_name")
        new_email = st.text_input(t("Email Address"), placeholder=t("e.g., jane@example.com"), key="input_new_email")
    with col2:
        new_dept = st.text_input(t("Department / Major"), placeholder=t("e.g., Computer Science"), key="input_new_dept")
        new_notes = st.text_area(t("Notes"), placeholder=t("Additional student details (optional)"), key="input_new_notes")
        
    st.caption(t("* Required fields"))
    
    col_save, col_cancel = st.columns([1, 1])
    with col_save:
        if st.button(t("💾 Save Student Profile"), type="primary", width="stretch", key="btn_save_new_student"):
            if not new_id or not str(new_id).strip():
                st.error(t("❌ Student ID is required."))
                return
            if not new_name or not str(new_name).strip():
                st.error(t("❌ Student Name is required."))
                return
                
            clean_id = str(new_id).strip()
            clean_name = str(new_name).strip()
            clean_email = str(new_email).strip() if new_email and str(new_email).strip() else None
            clean_dept = str(new_dept).strip() if new_dept and str(new_dept).strip() else None
            clean_notes = str(new_notes).strip() if new_notes and str(new_notes).strip() else None
            
            try:
                # 1. Create and verify in database
                db_id = service.create_student(
                    student_id=clean_id,
                    name=clean_name,
                    email=clean_email,
                    department=clean_dept,
                    notes=clean_notes
                )
                
                # 2. Confirm record existence
                verified = service.get_student_by_id(db_id)
                if not verified:
                    st.error(t("❌ Database insertion failed verification."))
                    return
                    
                st.session_state['registry_feedback'] = (
                    'success',
                    t("✅ Student **{name}** (`{id}`) registered and confirmed in database!", name=clean_name, id=clean_id)
                )
                # Option to immediately manage face or return to directory
                st.session_state['selected_student_id'] = db_id
                st.session_state['current_view'] = 'manage_face'
                st.rerun()
                
            except DuplicateStudentError as e:
                st.error("❌ " + tm(e))
            except InvalidStudentDataError as e:
                st.error(t('❌ Validation error: {e}', e=e))
            except Exception as e:
                logger.error(f"Error creating student: {e}")
                st.error(t('❌ Failed to register student: {e}', e=e))

    with col_cancel:
        if st.button(t("Cancel"), width="stretch", key="btn_cancel_new_student"):
            st.session_state['current_view'] = 'directory'
            st.rerun()


# ============================================================================
# View 3: Edit Student Profile
# ============================================================================

def render_edit_student_view(service: StudentService, student_db_id: int):
    """Render Edit Profile view for a specific student."""
    student = service.get_student_by_id(student_db_id)
    if not student:
        st.error(t('Student with DB ID {student_db_id} not found.', student_db_id=student_db_id))
        if st.button(t("⬅️ Back to Student Directory"), key="btn_back_edit_notfound"):
            st.session_state['current_view'] = 'directory'
            st.rerun()
        return

    st.subheader(t('✏️ Edit Profile: {name} (`{student_id}`)', name=student['name'], student_id=student['student_id']))
    
    if st.button(t("⬅️ Back to Student Directory"), key="btn_back_edit_top", width="content"):
        st.session_state['current_view'] = 'directory'
        st.rerun()
        
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    with col1:
        edit_id = st.text_input(t("Student ID *"), value=student['student_id'], key="input_edit_id")
        edit_name = st.text_input(t("Full Name *"), value=student['name'], key="input_edit_name")
        edit_email = st.text_input(t("Email Address"), value=student['email'] or "", key="input_edit_email")
    with col2:
        edit_dept = st.text_input(t("Department"), value=student['department'] or "", key="input_edit_dept")
        edit_notes = st.text_area(t("Notes"), value=student['notes'] or "", key="input_edit_notes")
        
    st.caption(t("* Required fields"))
    
    col_save, col_cancel = st.columns([1, 1])
    with col_save:
        if st.button(t("💾 Save Changes"), type="primary", width="stretch", key="btn_save_edit_student"):
            if not edit_id or not str(edit_id).strip():
                st.error(t("❌ Student ID is required."))
                return
            if not edit_name or not str(edit_name).strip():
                st.error(t("❌ Student Name is required."))
                return
                
            try:
                service.update_student(
                    student_db_id=student_db_id,
                    student_id=str(edit_id).strip(),
                    name=str(edit_name).strip(),
                    email=str(edit_email).strip() if edit_email and str(edit_email).strip() else None,
                    department=str(edit_dept).strip() if edit_dept and str(edit_dept).strip() else None,
                    notes=str(edit_notes).strip() if edit_notes and str(edit_notes).strip() else None
                )
                st.session_state['registry_feedback'] = (
                    'success',
                    t("✅ Profile updated successfully for **{name}** (`{id}`)!", name=edit_name, id=edit_id)
                )
                st.session_state['current_view'] = 'directory'
                st.rerun()
            except Exception as e:
                logger.error(f"Error updating student: {e}")
                st.error(t('❌ Update failed: {e}', e=e))
                
    with col_cancel:
        if st.button(t("Cancel"), width="stretch", key="btn_cancel_edit_student"):
            st.session_state['current_view'] = 'directory'
            st.rerun()


# ============================================================================
# View 4: Manage Face Dataset
# ============================================================================

def render_manage_face_view(
    student_service: StudentService,
    enrollment_service: EnrollmentService,
    student_db_id: int
):
    """
    Render face dataset management:
    - View current enrolled samples count
    - Upload face sample image(s)
    - Continuous live camera preview with capture, freeze-frame review, approve, and retake
    - Camera stays open during preview/review/retake until user exits
    - Safe reset confirmation
    """
    student = student_service.get_student_by_id(student_db_id)
    if not student:
        st.error(t('Student #{student_db_id} not found.', student_db_id=student_db_id))
        if st.button(t("⬅️ Back to Student Directory")):
            st.session_state['current_view'] = 'directory'
            st.rerun()
        return

    st.subheader(t('📸 Manage Face Dataset: {name} (`{student_id}`)', name=student['name'], student_id=student['student_id']))
    
    if st.button(t("⬅️ Back to Student Directory"), key="btn_back_face_top", width="content"):
        release_registration_camera()
        st.session_state['confirm_reset_face_id'] = None
        st.session_state['current_view'] = 'directory'
        st.rerun()
        
    st.markdown("---")
    
    sample_count = enrollment_service.get_student_samples_count(student_db_id)
    coverage_info = enrollment_service.get_student_enrollment_coverage(student_db_id)
    
    # Status Card & Reset Button
    col_card1, col_card2 = st.columns([3, 1])
    with col_card1:
        st.markdown(t('**Managing Face Data For:** `{student_id}` — **{name}** ({value})', student_id=student['student_id'], name=student['name'], value=student['department'] or t('No Department')))
        if sample_count > 0:
            st.success(t('✅ **{sample_count} Active Face Sample(s)** enrolled in recognition gallery.', sample_count=sample_count))
            
            # Show angle coverage information
            angles_present = coverage_info['angles_present']
            if len(angles_present) >= 2:
                angle_icons = {"frontal": "🎯", "left": "👈", "right": "👉"}
                coverage_display = " ".join([f"{angle_icons.get(angle, '📐')} {angle.title()}" for angle in angles_present])
                st.info(t('📐 **Multi-Angle Coverage:** {coverage_display}', coverage_display=coverage_display))
            elif len(angles_present) == 1:
                missing_angles = []
                if not coverage_info['frontal']:
                    missing_angles.append(t("Frontal") + " 🎯")
                if not coverage_info['left']:
                    missing_angles.append(t("Left Turn") + " 👈")
                if not coverage_info['right']:
                    missing_angles.append(t("Right Turn") + " 👉")
                if missing_angles:
                    st.warning(t('⚠️ **Limited Angle Coverage.** Consider adding: {join}', join=', '.join(missing_angles)))
        else:
            st.warning(t("⚠️ **0 Face Samples.** This student cannot be recognized until at least one face sample is enrolled."))
            
    with col_card2:
        if sample_count > 0 and st.session_state.get('confirm_reset_face_id') != student_db_id:
            if st.button(t("🗑️ Reset Face Dataset"), help=t("Remove all face samples and re-enroll from scratch"), key="btn_init_reset_dataset"):
                st.session_state['confirm_reset_face_id'] = student_db_id
                st.rerun()

    # Reset Confirmation Warning Box
    if st.session_state.get('confirm_reset_face_id') == student_db_id:
        st.warning(t('⚠️ **Permanently delete all {sample_count} enrolled face samples for {name}?** '
                     'This action cannot be undone.', sample_count=sample_count, name=student['name']))
        col_res1, col_res2 = st.columns(2)
        with col_res1:
            if st.button(t("❌ Cancel Reset"), key="btn_cancel_reset_samples", width="stretch"):
                st.session_state['confirm_reset_face_id'] = None
                st.rerun()
        with col_res2:
            if st.button(t("🗑️ Yes, Delete All Samples"), type="primary", key="btn_confirm_reset_samples", width="stretch"):
                release_registration_camera()
                enrollment_service.clear_student_face_dataset(student_db_id)
                st.session_state['confirm_reset_face_id'] = None
                st.success(t('Face dataset reset successfully for **{name}**!', name=student['name']))
                st.rerun()
                
    st.markdown("---")
    
    # Enrollment Source Choice
    st.markdown(t("### 📥 Add / Update Face Samples"))
    enroll_method = st.radio(
        t("Choose Enrollment Method"),
        ["📁 Upload Image(s)", "📹 Take Photo with Live Camera"], format_func=t,
        horizontal=True,
        key="radio_face_enroll_method"
    )
    
    if enroll_method == "📁 Upload Image(s)":
        if st.session_state.get('reg_cam_active'):
            release_registration_camera()
            
        uploaded_files = st.file_uploader(
            t("Upload Clear Portrait Image(s)"),
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            help=t("Upload one or multiple images with clearly visible face"),
            key="file_uploader_samples"
        )
        
        render_upload_confirmations(enrollment_service, student, student_db_id)

        if uploaded_files:
            st.caption(t('{n_uploaded_files} file(s) selected', n_uploaded_files=len(uploaded_files)))
            if st.button(t("🔍 Process & Enroll Uploaded Faces"), type="primary", width="stretch", key="btn_process_uploaded"):
                with st.spinner(t("Analyzing and validating face samples...")):
                    success_count = 0
                    errors = []
                    refused = []
                    to_confirm = []

                    for f in uploaded_files:
                        file_bytes = np.asarray(bytearray(f.read()), dtype=np.uint8)
                        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                        
                        if img is None:
                            errors.append(f"{f.name}: " + t("Invalid image format"))
                            continue
                            
                        try:
                            enrollment_service.add_face_sample(
                                student_db_id=student_db_id,
                                face_image=img,
                                enrollment_method="upload"
                            )
                            success_count += 1
                        except DuplicateFaceError as e:
                            refused.append(f"{f.name}: {e}")
                        except FaceNeedsConfirmationError as e:
                            to_confirm.append({"name": f.name, "image": img, "message": str(e)})
                        except InvalidFaceImageError as e:
                            errors.append(f"{f.name}: {e}")
                        except Exception as e:
                            errors.append(f"{f.name}: {e}")
                            
                    # Kept in the session so they survive the rerun below
                    st.session_state['upload_face_results'] = (student_db_id, success_count, refused, errors)
                    st.session_state['upload_face_confirm'] = (student_db_id, to_confirm)
                    st.rerun()
                        
    elif enroll_method == "📹 Take Photo with Live Camera":
        st.markdown(t("#### Live Camera Capture — Multi-Angle Enrollment"))
        
        # Initialize multi-angle state
        if 'angle_capture_mode' not in st.session_state:
            st.session_state['angle_capture_mode'] = False
        if 'angle_capture_step' not in st.session_state:
            st.session_state['angle_capture_step'] = 0
        if 'angle_captured_samples' not in st.session_state:
            st.session_state['angle_captured_samples'] = []
        
        # Toggle for multi-angle mode
        use_multi_angle = st.checkbox(
            t("📐 Use Guided Multi-Angle Capture (Recommended for better recognition)"),
            value=False,
            key="chk_multi_angle_mode",
            help=t("Capture frontal, left, and right angle views for improved recognition at various head positions")
        )
        
        if use_multi_angle:
            st.session_state['angle_capture_mode'] = True
        else:
            st.session_state['angle_capture_mode'] = False
            st.session_state['angle_capture_step'] = 0
            st.session_state['angle_captured_samples'] = []
        
        # State A: Camera is OFF
        if not st.session_state.get('reg_cam_active', False):
            if st.session_state['angle_capture_mode']:
                angle_names = ["Frontal", "Left Turn", "Right Turn"]
                st.info(t('💡 Multi-angle mode will guide you through capturing: **{join}**',
                          join=', '.join(t(name) for name in angle_names)))
            else:
                st.info(t("💡 Click **Take Photo** to start live preview, position face, and capture."))
            
            render_camera_picker("reg_camera_picker")

            if st.button(t("📸 Take Photo"), type="primary", width="stretch", key="btn_start_enroll_camera"):
                cam = None
                try:
                    cam = create_camera(width=config.CAMERA_WIDTH or None, height=config.CAMERA_HEIGHT or None)
                except CameraNotFoundError as e:
                    st.error("❌ " + tm(e))
                if cam is None:
                    st.session_state['reg_cam_manager'] = None
                    st.session_state['reg_cam_active'] = False
                elif cam.open():
                    st.session_state['reg_cam_manager'] = cam
                    st.session_state['reg_cam_active'] = True
                    st.session_state['captured_photo_preview'] = None
                    if st.session_state['angle_capture_mode']:
                        st.session_state['angle_capture_step'] = 0
                        st.session_state['angle_captured_samples'] = []
                    st.rerun()
                else:
                    st.error(t("❌ Failed to open camera hardware. Ensure webcam is connected and not in use by another app."))
                    st.session_state['reg_cam_manager'] = None
                    st.session_state['reg_cam_active'] = False
        else:
            cam = st.session_state.get('reg_cam_manager')
            if cam is None or not cam.is_open():
                st.warning(t("Camera is not active."))
                release_registration_camera()
                if st.button(t("🔄 Open Camera Again"), width="stretch", key="btn_reopen_cam"):
                    st.rerun()
                return

            # Multi-angle capture mode
            is_multi_angle = st.session_state.get('angle_capture_mode', False)
            angle_steps = [
                {"name": "Frontal", "icon": "🎯", "instruction": "Look directly at the camera"},
                {"name": "Left Turn", "icon": "👈", "instruction": "Turn your head slightly to the LEFT"},
                {"name": "Right Turn", "icon": "👉", "instruction": "Turn your head slightly to the RIGHT"},
            ]
            current_step = st.session_state.get('angle_capture_step', 0)
            
            # Show multi-angle progress bar
            if is_multi_angle:
                captured_samples = st.session_state.get('angle_captured_samples', [])
                progress_cols = st.columns(len(angle_steps))
                for i, step in enumerate(angle_steps):
                    with progress_cols[i]:
                        if i < len(captured_samples):
                            st.markdown(f"✅ **{t(step['name'])}**")
                        elif i == current_step:
                            st.markdown(f"📸 **{t(step['name'])}**")
                        else:
                            st.markdown(f"⬜ {t(step['name'])}")

            # State B: A photo is captured and awaiting user approval/retake (CAMERA STAYS OPEN)
            if st.session_state.get('captured_photo_preview') is not None:
                captured_frame = st.session_state['captured_photo_preview']
                
                if is_multi_angle:
                    step_info = angle_steps[current_step] if current_step < len(angle_steps) else angle_steps[0]
                    st.markdown(t('##### 📸 {icon} {name} — Check your picture', icon=step_info['icon'], name=t(step_info['name'])))
                else:
                    st.markdown(t("##### 📸 Photo Preview — Check your picture"))
                    
                mirrored_captured = cv2.flip(captured_frame, 1)
                st.image(
                    cv2.cvtColor(mirrored_captured, cv2.COLOR_BGR2RGB),
                    caption=t("Captured Frame Preview"),
                    width="stretch"
                )
                
                confirm_message = st.session_state.get('camera_face_confirm')
                if confirm_message:
                    st.warning("⚠️ " + tm(confirm_message))
                col_app, col_ret = st.columns(2)
                with col_app:
                    approve_label = t("✓ Approve / Use Photo")
                    if is_multi_angle:
                        approve_label = t("✓ Approve {name}", name=t(angle_steps[current_step]['name']))
                    if confirm_message:
                        approve_label = t("⚠️ Enroll anyway")
                    if st.button(approve_label, type="primary", width="stretch", key="btn_approve_captured"):
                        with st.spinner(t("Validating face and saving embedding...")):
                            try:
                                # Validate and enroll the unmirrored original frame
                                # Determine view angle for multi-angle mode
                                view_angle = "unknown"
                                if is_multi_angle and current_step < len(angle_steps):
                                    angle_name = angle_steps[current_step]['name']
                                    if angle_name == "Frontal":
                                        view_angle = "frontal"
                                    elif angle_name == "Left Turn":
                                        view_angle = "left"
                                    elif angle_name == "Right Turn":
                                        view_angle = "right"
                                
                                enrollment_service.add_face_sample(
                                    student_db_id=student_db_id,
                                    face_image=captured_frame,
                                    enrollment_method="camera",
                                    view_angle=view_angle,
                                    confirmed=bool(confirm_message)
                                )
                                st.session_state['captured_photo_preview'] = None
                                st.session_state['camera_face_confirm'] = None

                                if is_multi_angle:
                                    # Track this angle as captured
                                    captured_samples = st.session_state.get('angle_captured_samples', [])
                                    captured_samples.append(angle_steps[current_step]['name'])
                                    st.session_state['angle_captured_samples'] = captured_samples
                                    
                                    next_step = current_step + 1
                                    if next_step < len(angle_steps):
                                        st.session_state['angle_capture_step'] = next_step
                                        st.success(t('✅ {name} enrolled! Next: **{name2}**', name=t(angle_steps[current_step]['name']), name2=t(angle_steps[next_step]['name'])))
                                    else:
                                        st.success(t('✅ All {n_angle_steps} angles enrolled for **{name}**! Multi-angle enrollment '
                                                     'complete.', n_angle_steps=len(angle_steps), name=student['name']))
                                        st.session_state['angle_capture_step'] = 0
                                        st.session_state['angle_captured_samples'] = []
                                else:
                                    st.success(t('✅ Face sample approved and enrolled for **{name}**!', name=student['name']))
                                st.rerun()
                            except FaceNeedsConfirmationError as e:
                                st.session_state['camera_face_confirm'] = str(e)
                                st.rerun()
                            except DuplicateFaceError as e:
                                st.error(t('⛔ Not enrolled: {e}', e=e))
                            except InvalidFaceImageError as e:
                                st.error(t('❌ Validation failed: {e}', e=e))
                            except Exception as e:
                                st.error(t('❌ Error saving sample: {e}', e=e))
                                
                with col_ret:
                    if st.button(t("↻ Retake"), width="stretch", key="btn_retake_captured"):
                        # Discard frame and return immediately to live streaming without reopening camera
                        st.session_state['captured_photo_preview'] = None
                        st.session_state['camera_face_confirm'] = None
                        st.rerun()
                        
                st.markdown("---")
                if st.button(t("⏹️ Stop / Close Camera"), width="stretch", key="btn_stop_cam_on_preview"):
                    release_registration_camera()
                    st.rerun()
                return

            # State C: Live Camera Streaming Preview
            # Show current angle instruction for multi-angle mode
            if is_multi_angle and current_step < len(angle_steps):
                step_info = angle_steps[current_step]
                st.info(t('{icon} **Step {value}/{n_angle_steps}: {name}** — {instruction}', icon=step_info['icon'], value=current_step + 1, n_angle_steps=len(angle_steps), name=t(step_info['name']), instruction=t(step_info['instruction'])))
            
            col_cap, col_cancel = st.columns(2)
            with col_cap:
                capture_clicked = st.button(t("📸 Capture Photo"), type="primary", width="stretch", key="btn_capture_frame_now")
            with col_cancel:
                cancel_clicked = st.button(t("⏹️ Stop / Close Camera"), width="stretch", key="btn_stop_cam_streaming")

            if cancel_clicked:
                release_registration_camera()
                st.rerun()

            if capture_clicked:
                success, frame = cam.read_frame()
                if success and frame is not None:
                    # Freeze captured frame in state for approval without releasing the camera
                    st.session_state['captured_photo_preview'] = frame.copy()
                    st.rerun()
                else:
                    st.error(t("❌ Failed to grab frame from camera."))
                return

            # Live preview placeholder
            video_placeholder = st.empty()
            
            # Show live caption with angle instruction
            if is_multi_angle and current_step < len(angle_steps):
                step_info = angle_steps[current_step]
                live_caption = t("Live Feed — {instruction} and click 'Capture Photo'",
                                 instruction=t(step_info['instruction']))
            else:
                live_caption = t("Live Camera Feed — Center face and click 'Capture Photo' above")
            
            frame_count = 0
            max_frames_per_run = 150  # ~5 seconds of smooth 30fps streaming per cycle
            
            try:
                while frame_count < max_frames_per_run:
                    if not st.session_state.get('reg_cam_active', False) or st.session_state.get('captured_photo_preview') is not None:
                        break
                        
                    success, frame = cam.read_frame()
                    if not success or frame is None:
                        video_placeholder.warning(t("⚠️ Waiting for camera frame..."))
                        time.sleep(0.05)
                        continue
                        
                    # Smooth horizontally mirrored preview for natural user experience
                    mirrored_preview = cv2.flip(frame, 1)
                    video_placeholder.image(
                        cv2.cvtColor(mirrored_preview, cv2.COLOR_BGR2RGB),
                        caption=live_caption,
                        width="stretch"
                    )
                    
                    time.sleep(0.033)
                    frame_count += 1
                    
                # Re-trigger run to keep live stream active seamlessly
                if st.session_state.get('reg_cam_active', False) and st.session_state.get('captured_photo_preview') is None:
                    st.rerun()
                    
            except Exception as e:
                logger.error(f"Error in enrollment camera loop: {e}")
                video_placeholder.error(t('❌ Camera error: {e}', e=e))
                release_registration_camera()


def render_upload_confirmations(enrollment_service: EnrollmentService, student: dict, student_db_id: int):
    """
    The outcome of the last upload for this student: enrolled count, refused
    faces (already enrolled for someone else) and the faces waiting for an
    "Enroll anyway" / "Don't enroll" decision.
    """
    results = st.session_state.get('upload_face_results')
    if results and results[0] == student_db_id:
        _, success_count, refused, errors = results
        if success_count:
            st.success(t('✅ Successfully enrolled **{success_count}** face sample(s) for **{name}**!', success_count=success_count, name=student['name']))
        for message in refused:
            st.error(t('⛔ Not enrolled - {message}', message=message))
        for message in errors:
            st.warning("⚠️ " + tm(message))
        st.session_state['upload_face_results'] = None

    pending = st.session_state.get('upload_face_confirm')
    if not pending or pending[0] != student_db_id or not pending[1]:
        return
    st.markdown(t("#### ⚠️ Check these photos before enrolling them"))
    for n, item in enumerate(list(pending[1])):
        with st.container(border=True):
            col_img, col_msg = st.columns([1, 3])
            col_img.image(cv2.cvtColor(item["image"], cv2.COLOR_BGR2RGB), width="stretch")
            with col_msg:
                st.markdown(f"**{item['name']}**")
                st.warning(item["message"])
                col_yes, col_no = st.columns(2)
                enroll = col_yes.button(t("⚠️ Enroll anyway"), key=f"btn_confirm_upload_{n}", width="stretch")
                skip = col_no.button(t("✖ Don't enroll"), key=f"btn_skip_upload_{n}", width="stretch")
        if enroll or skip:
            pending[1].remove(item)
            if enroll:
                try:
                    enrollment_service.add_face_sample(student_db_id=student_db_id, face_image=item["image"],
                                                       enrollment_method="upload", confirmed=True)
                    st.session_state['registry_feedback'] = (
                        'success', t("✅ {file} enrolled for **{name}**.", file=item['name'], name=student['name']))
                except Exception as e:
                    st.session_state['registry_feedback'] = ('error', f"❌ {item['name']}: {tm(e)}")
            st.rerun()


# Backward compatibility helpers for tests
def render_student_list_tab(service: StudentService, enrollment_service: EnrollmentService):
    render_directory_view(service, enrollment_service)

def render_add_student_tab(student_service: StudentService, enrollment_service: EnrollmentService):
    render_add_student_view(student_service)

def render_face_dataset_tab(student_service: StudentService, enrollment_service: EnrollmentService):
    sel_id = st.session_state.get('selected_student_id')
    if sel_id is not None:
        render_manage_face_view(student_service, enrollment_service, sel_id)
    else:
        all_s = student_service.get_all_students(active_only=True)
        if all_s:
            render_manage_face_view(student_service, enrollment_service, all_s[0]['id'])
        else:
            st.info(t("No students registered."))

def render_edit_student_tab(service: StudentService):
    sel_id = st.session_state.get('selected_student_id')
    if sel_id is not None:
        render_edit_student_view(service, sel_id)
    else:
        all_s = service.get_all_students(active_only=False)
        if all_s:
            render_edit_student_view(service, all_s[0]['id'])
        else:
            st.info(t("No students registered."))

def format_datetime(dt_string: Optional[str]) -> str:
    """
    Format a database-default timestamp (enrolled_at) for display. SQLite's
    CURRENT_TIMESTAMP is UTC, so it is shown converted to local time.
    """
    if not dt_string:
        return '—'
    try:
        dt = datetime.fromisoformat(dt_string.replace(' ', 'T'))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone().strftime('%Y-%m-%d %H:%M')
    except Exception:
        return dt_string
