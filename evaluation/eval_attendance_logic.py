"""
Test 6 - Attendance logic (Present / Late / Absent, line rule, manual
correction, check-out and spot checks).

Runs the real service classes against a NEW, empty evaluation database
(evaluation/results/attendance_logic_eval.db). The real database is never
opened. Every case has an expected result written before the run; the script
prints and saves expected vs actual.

    .venv\\Scripts\\python.exe -m evaluation.eval_attendance_logic
"""

import csv
import sqlite3
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from src.database.schema import initialize_database  # noqa: E402
from src.services.attendance_service import (  # noqa: E402
    AttendanceService, DuplicateAttendanceError, InvalidAttendanceDataError,
    SessionNotAcceptingAttendanceError)
from src.services.activity_log import ActivityLog  # noqa: E402
from src.services.check_service import CheckError, CheckService  # noqa: E402
from src.services.course_service import CourseService  # noqa: E402
from src.services.session_service import SessionService, SessionStatus  # noqa: E402
from src.services.student_service import StudentService  # noqa: E402

OUT = ROOT / "evaluation" / "results"
DB = OUT / "attendance_logic_eval.db"
T = lambda s: datetime.strptime(s, "%Y-%m-%d %H:%M:%S")  # noqa: E731

rows = []


def case(group, name, expected, actual):
    ok = str(expected) == str(actual)
    rows.append({"group": group, "case": name, "expected": expected, "actual": actual, "pass": ok})
    print(f"[{'PASS' if ok else 'FAIL'}] {group:<12} {name:<62} expected={expected!s:<26} actual={actual}")


def expect_error(fn, err):
    try:
        fn()
    except err as e:  # noqa: F841
        return err.__name__
    except Exception as e:  # pragma: no cover - reported as a failure
        return f"{type(e).__name__}"
    return "no error"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(DB) + suffix)
        if p.exists():
            p.unlink()
    assert initialize_database(DB)

    students, sessions = StudentService(DB), SessionService(DB)
    attendance, checks, courses = AttendanceService(DB), CheckService(DB), CourseService(DB)

    # A class of 20 students in one section
    ids = [students.create_student(f"EV{i:03d}", f"Eval Student {i:02d}") for i in range(1, 21)]
    course_id = courses.create_course("EVAL101", "Evaluation Course")
    section_id = courses.create_section(course_id, "S1")
    courses.add_students(section_id, ids)
    with sqlite3.connect(DB) as con:   # the class list existed the day before the sessions
        con.execute("UPDATE section_students SET added_at = '2026-11-27 08:00:00'")

    start = "2026-11-28 10:00:00"          # late threshold 10 min -> late from 10:10:00
    sid = sessions.create_session("EVAL session", start, end_time="2026-11-28 11:30:00",
                                  late_threshold_minutes=10, status=SessionStatus.ACTIVE,
                                  section_id=section_id)
    grace = config.LATE_LINE_GRACE_MINUTES
    G = "status"

    def mark(i, marked, arrived=None, line=None):
        rid = attendance.record_attendance(sid, ids[i], marked_at=marked, arrived_at=arrived,
                                           line_since=line, marked_by="evaluation")
        return attendance.get_attendance(rid)["status"]

    # --- Present / late by time --------------------------------------------------------
    case(G, "marked 09:58 (before start)", "present", mark(0, "2026-11-28 09:58:00"))
    case(G, "marked 10:00:00 (at start)", "present", mark(1, "2026-11-28 10:00:00"))
    case(G, "marked 10:09:59 (1 s before late time)", "present", mark(2, "2026-11-28 10:09:59"))
    case(G, "marked 10:10:00 (exactly at late time)", "late", mark(3, "2026-11-28 10:10:00"))
    case(G, "marked 10:25:00", "late", mark(4, "2026-11-28 10:25:00"))
    # --- First seen by the camera (arrival) ----------------------------------------------
    case("arrival", "first seen 10:09:30, liveness done 10:10:20", "present",
         mark(5, "2026-11-28 10:10:20", arrived="2026-11-28 10:09:30"))
    case("arrival", "arrival later than mark is ignored (10:12 vs 10:05)", "present",
         mark(6, "2026-11-28 10:05:00", arrived="2026-11-28 10:12:00"))
    # --- Line at the camera ---------------------------------------------------------------
    case("line", f"line began 10:08, reached camera 10:13 (grace {grace:g} min)", "present",
         mark(7, "2026-11-28 10:13:00", line="2026-11-28 10:08:00"))
    case("line", "line began 10:08, reached camera 10:16 (past grace)", "late",
         mark(8, "2026-11-28 10:16:00", line="2026-11-28 10:08:00"))
    case("line", "line began 10:11 (after late time)", "late",
         mark(9, "2026-11-28 10:12:00", line="2026-11-28 10:11:00"))
    # --- Refusals -------------------------------------------------------------------------
    case("refusal", "second mark of the same student", "DuplicateAttendanceError",
         expect_error(lambda: mark(0, "2026-11-28 10:30:00"), DuplicateAttendanceError))
    case("refusal", "student that does not exist", "InvalidAttendanceDataError",
         expect_error(lambda: attendance.record_attendance(sid, 999999, marked_at="2026-11-28 10:30:00"),
                      InvalidAttendanceDataError))
    sched = sessions.create_session("EVAL scheduled", "2026-11-29 10:00:00", status=SessionStatus.SCHEDULED,
                                    section_id=section_id)
    case("refusal", "mark in a session that has not started", "SessionNotAcceptingAttendanceError",
         expect_error(lambda: attendance.record_attendance(sched, ids[0], marked_at="2026-11-29 10:01:00"),
                      SessionNotAcceptingAttendanceError))
    # --- Absent (roster) ------------------------------------------------------------------
    # 10 of the 20 listed students were marked; the other 10 are absent.
    counts = attendance.get_session_roster_counts(sid)
    case("absent", "roster: present (6 of the 10 marked)", 6, counts["present"])
    case("absent", "roster: late (4 of the 10 marked)", 4, counts["late"])
    case("absent", "roster: absent = 20 listed - 10 marked", 10, counts["absent"])
    newcomer = students.create_student("EV999", "Added after the start")
    courses.add_students(section_id, [newcomer])          # added now, i.e. after 10:00
    counts = attendance.get_session_roster_counts(sid)
    case("absent", "student added to the list after the start is not absent", 10, counts["absent"])

    # --- Spot check: camera on, 8 of 10 due students seen -------------------------------
    now = T("2026-11-28 10:40:00")
    spot = checks.start_spot_check(sid, minutes=5, now=now)
    checks.camera_saw(spot, now=now)
    for i in range(8):                                     # students 0..7 show up, 8 and 9 do not
        checks.record_mark(spot, ids[i], now=T("2026-11-28 10:42:00"))
    flagged = checks.finish_check_now(spot, now=T("2026-11-28 10:45:00"))
    case("spot check", "10 due, 8 seen -> flagged left early", 2, flagged)
    case("spot check", "flagged students still count as attended", 10,
         sum(1 for r in attendance.get_session_attendance(sid) if r["status"] in ("present", "late")))

    # --- Spot check that the camera never saw -> void ------------------------------------
    spot2 = checks.start_spot_check(sid, minutes=5, now=T("2026-11-28 10:50:00"))
    res = checks.finish_check_now(spot2, now=T("2026-11-28 10:55:00"))
    case("spot check", "camera off the whole check -> not counted", None, res)
    case("spot check", "the void check flags nobody", 2, attendance.count_left_early(sid))
    spot3 = checks.start_spot_check(sid, minutes=5, now=T("2026-11-28 10:56:00"))
    checks.cancel_check(spot3)
    case("spot check", "a cancelled check flags nobody", 2, attendance.count_left_early(sid))
    case("spot check", "second check while one is open is refused", "CheckError",
         expect_error(lambda: (checks.start_spot_check(sid, minutes=5, now=T("2026-11-28 10:57:00")),
                               checks.start_spot_check(sid, minutes=5, now=T("2026-11-28 10:58:00"))),
                      CheckError))
    for c in checks.list_checks(sid):
        if c["status"] == "open":
            checks.cancel_check(c["id"])

    # --- Late arrival after the spot check, then check-out -----------------------------
    case("check-out", "student arriving 11:00 is late", "late", mark(12, "2026-11-28 11:00:00"))
    co = checks.start_checkout_now(sid, minutes=10, now=T("2026-11-28 11:20:00"))
    checks.camera_saw(co, now=T("2026-11-28 11:20:00"))
    for i in (0, 1, 2, 3, 5, 6, 7, 12):                   # 4, 8, 9 do not check out
        checks.record_mark(co, ids[i], now=T("2026-11-28 11:25:00"))
    checks_list = {c["id"]: c for c in checks.list_checks(sid)}
    case("check-out", "students due at check-out (10 + late arrival)", 11, checks_list[co]["due_count"])
    flagged = checks.finish_check_now(co, now=T("2026-11-28 11:30:00"))
    case("check-out", "newly flagged (8 and 9 were flagged already)", 1, flagged)
    case("check-out", "total left early in the session", 3, attendance.count_left_early(sid))
    checks_list = {c["id"]: c for c in checks.list_checks(sid)}
    case("check-out", "check statuses: spot / camera-off / cancelled / check-out",
         "done/void/void/done", "/".join(checks_list[c]["status"] for c in (spot, spot2, spot3, co)))

    # --- Manual correction (own session, so its real-clock times do not mix with A) -----
    sid_b = sessions.create_session("EVAL manual", "2026-11-28 08:00:00", late_threshold_minutes=10,
                                    status=SessionStatus.ACTIVE, section_id=section_id)
    rid = attendance.record_attendance(sid_b, ids[0], marked_at="2026-11-28 08:30:00", marked_by="evaluation")
    case("manual", "camera mark at 08:30 is late", "late", attendance.get_attendance(rid)["status"])
    rid = attendance.set_attendance_manually(sid_b, ids[0], "present", changed_by="evaluation")
    case("manual", "late -> present by hand", "present", attendance.get_attendance(rid)["status"])
    rid = attendance.set_attendance_manually(sid_b, ids[1], "late", changed_by="evaluation")
    case("manual", "absent -> late by hand (camera missed the student)", "late",
         attendance.get_attendance(rid)["status"])
    attendance.set_attendance_manually(sid_b, ids[2], "present", changed_by="evaluation")
    attendance.set_attendance_manually(sid_b, ids[2], "absent", changed_by="evaluation")
    case("manual", "present -> absent by hand removes the record", False, attendance.attendance_exists(sid_b, ids[2]))
    counts = attendance.get_session_roster_counts(sid_b)
    case("manual", "roster after corrections: present/late/absent", "1/1/18",
         f"{counts['present']}/{counts['late']}/{counts['absent']}")
    case("manual", "corrections written to the activity log (3 changes)", True,
         ActivityLog(DB).count(session_id=sid_b) >= 3)

    # --- Save -------------------------------------------------------------------------------
    with open(OUT / "attendance_logic_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    passed = sum(r["pass"] for r in rows)
    summary = {"cases": len(rows), "passed": passed, "failed": len(rows) - passed,
               "late_threshold_minutes": 10, "line_grace_minutes": grace,
               "run_at": datetime.now().isoformat(timespec="seconds")}
    (OUT / "attendance_logic_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
