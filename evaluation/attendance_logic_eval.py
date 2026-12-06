"""Exercise attendance and manual-correction services against a database copy only."""

import sqlite3
import sys
from pathlib import Path

from src.services.attendance_service import AttendanceService, InvalidAttendanceDataError
from src.services.session_service import SessionService, SessionStatus
from src.services.student_service import StudentService


def main(db_path: Path) -> None:
    if not db_path.is_file():
        raise SystemExit(f"database copy not found: {db_path}")

    students = StudentService(db_path)
    sessions = SessionService(db_path)
    attendance = AttendanceService(db_path)

    before_id = students.create_student("EVAL_20261122_A", "Evaluation Before")
    after_id = students.create_student("EVAL_20261122_B", "Evaluation After")
    session_id = sessions.create_session(
        "EVALUATION ONLY - attendance logic",
        "2026-11-22 10:00:00",
        late_threshold_minutes=10,
        status=SessionStatus.ACTIVE,
    )
    print(f"session_id={session_id} start=2026-11-22 10:00:00 late_threshold_minutes=10")

    before_record = attendance.record_attendance(
        session_id, before_id, marked_at="2026-11-22 10:09:00", marked_by="evaluation"
    )
    after_record = attendance.record_attendance(
        session_id, after_id, marked_at="2026-11-22 10:11:00", marked_by="evaluation"
    )
    print(f"before_threshold={attendance.get_attendance(before_record)}")
    print(f"after_threshold={attendance.get_attendance(after_record)}")

    try:
        attendance.record_attendance(
            session_id, 999999999, marked_at="2026-11-22 10:11:00", marked_by="evaluation"
        )
    except InvalidAttendanceDataError as error:
        print(f"unknown_student_result={type(error).__name__}: {error}")
    else:
        raise AssertionError("Unknown student unexpectedly created attendance")

    original = attendance.get_attendance(after_record)
    returned_id = attendance.set_attendance_manually(session_id, after_id, "present", changed_by="evaluation")
    corrected = attendance.get_attendance(returned_id)
    print(f"manual_original={original}")
    print(f"manual_corrected={corrected}")

    with sqlite3.connect(db_path) as connection:
        rows = connection.execute(
            "SELECT at, category, action, summary, session_id, target_id "
            "FROM activity_log WHERE session_id = ? ORDER BY id", (session_id,)
        ).fetchall()
    print(f"audit_rows={rows}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m evaluation.attendance_logic_eval PATH_TO_DATABASE_COPY")
    main(Path(sys.argv[1]))
