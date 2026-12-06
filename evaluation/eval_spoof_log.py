"""
Test 3a - Recorded evidence of blocked spoof attempts in data/logs/app.log.

The log is read only. Steps:
1. Lines written by automated tests are dropped: every pytest / unit-test run
   creates temporary databases ("Initializing database: ...\\Temp\\..."), so a
   line within TEST_WINDOW_S seconds of such a line is test output.
2. The remaining "Spoof suspected ... marking blocked" lines are linked to the
   live camera session that was running ("Vision engine running for session
   #N" / "Session N set.").
3. Consecutive lines of the same session less than GAP_S seconds apart are one
   attempt (one face held in front of the camera).
4. Each attempt gets one attack type (strongest evidence wins):
   phone detected > TV / laptop detected > photo/screen frames (MiniFASNet).
   The identity the recogniser gave the face (from the "SPOOF CHECK" lines of
   that time) says whether the face was an enrolled student or Unknown.
5. Outcome: the attempt "ended in a mark" if a real-time attendance record
   was written in the same session from the attempt start to OUTCOME_S
   seconds after its last line, and "recheck passed" if the spoof flag was
   lifted by the recheck (a real face that scored low on a few frames).

    .venv\\Scripts\\python.exe -m evaluation.eval_spoof_log
"""

import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "data" / "logs" / "app.log"
OUT = ROOT / "evaluation" / "results"
TEST_WINDOW_S = 3
GAP_S = 15
OUTCOME_S = 30
END_BEFORE = "2026-11-28 13:47:25"   # later lines come from the evaluation runs themselves, not from daily use

TS = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) - ([\w.]+) - (\w+) - (.*)$")
TEMP_DB = re.compile(r"Initializing database: .*\\(Temp|tmp)\\", re.I)
ENGINE = re.compile(r"Vision engine running for session #(\d+)")
SESSION_SET = re.compile(r"^Session (\d+) set\.")
STOPPED = re.compile(r"Vision engine stopped")
SPOOF = re.compile(r"^Spoof suspected: (.*)")
CHECK = re.compile(r"^SPOOF CHECK: identity=(\S+)")
MARK = re.compile(r"^Real-time attendance recorded: Student (\S+) \(DB: (\d+)\) in session (\d+)")
RECHECK_OK = re.compile(r"^Spoof recheck passed")
RECHECK_FAIL = re.compile(r"^Spoof recheck failed")


def parse(t):
    return datetime.strptime(t, "%Y-%m-%d %H:%M:%S")


def attack_type(reasons):
    text = " ".join(reasons).lower()
    if "cell phone" in text:
        return "phone detected"
    if "on a tv" in text or "on a laptop" in text:
        return "TV / laptop screen detected"
    return "photo/screen frames (MiniFASNet)"


def main(gap_s=GAP_S, write=True):
    events, temp_secs = [], set()
    with open(LOG, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = TS.match(line.rstrip("\n"))
            if not m:
                continue
            t, logger, level, msg = m.groups()
            if t >= END_BEFORE:
                break
            if TEMP_DB.search(msg):
                temp_secs.add(t)
                continue
            if ("Spoof" in msg or "SPOOF CHECK" in msg or "Vision engine" in msg or "Session " in msg
                    or "Real-time attendance recorded" in msg):
                events.append((t, logger, msg))
    temp_times = sorted(parse(t).timestamp() for t in temp_secs)

    import bisect

    def near_test(ts):
        i = bisect.bisect_left(temp_times, ts - TEST_WINDOW_S)
        return i < len(temp_times) and temp_times[i] <= ts + TEST_WINDOW_S

    session, spoof_lines, checks, marks, rechecks = None, [], [], [], []
    dropped_test = 0
    for t, logger, msg in events:
        ts = parse(t).timestamp()
        test = near_test(ts)
        if (m := ENGINE.search(msg)) and not test:
            session = int(m.group(1))
        elif (m := SESSION_SET.match(msg)) and not test:
            session = int(m.group(1))
        elif STOPPED.search(msg) and not test:
            pass
        elif m := SPOOF.match(msg):
            if test:
                dropped_test += 1
            else:
                spoof_lines.append((ts, t, session, m.group(1)))
        elif (m := CHECK.match(msg)) and not test:
            checks.append((ts, session, m.group(1)))
        elif (m := MARK.match(msg)) and not test:
            marks.append((ts, int(m.group(3)), m.group(1)))
        elif (RECHECK_OK.match(msg) or RECHECK_FAIL.match(msg)) and not test:
            rechecks.append((ts, session, "passed" if RECHECK_OK.match(msg) else "failed"))

    # Group into attempts
    attempts = []
    for ts, t, sess, reason in spoof_lines:
        a = attempts[-1] if attempts else None
        if a and a["session"] == sess and ts - a["last_ts"] <= gap_s:
            a["last_ts"], a["end"] = ts, t
            a["reasons"].append(reason)
        else:
            attempts.append({"session": sess, "start": t, "end": t, "first_ts": ts, "last_ts": ts,
                             "reasons": [reason]})
    for a in attempts:
        lo, hi = a["first_ts"] - 2, a["last_ts"] + 2
        ids = {c[2] for c in checks if lo <= c[0] <= hi and c[1] == a["session"]}
        a["identity"] = ("Unknown" if ids == {"Unknown"} else "enrolled student" if ids - {"Unknown"} else
                         "not logged")
        a["type"] = attack_type(a["reasons"])
        a["lines"] = len(a["reasons"])
        a["recheck"] = ",".join(sorted({r[2] for r in rechecks if lo <= r[0] <= hi + OUTCOME_S
                                         and r[1] == a["session"]})) or "-"
        a["mark_after"] = any(a["first_ts"] <= m[0] <= a["last_ts"] + OUTCOME_S and m[1] == a["session"]
                              for m in marks)
    if not write:
        return attempts

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "spoof_log_attempts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["attempt", "session", "start", "end", "lines", "attack_type", "identity",
                    "recheck", "attendance_marked_within_30s"])
        for i, a in enumerate(attempts, 1):
            w.writerow([i, a["session"], a["start"], a["end"], a["lines"], a["type"], a["identity"],
                        a["recheck"], a["mark_after"]])

    def count(key, value):
        return sum(1 for a in attempts if a[key] == value)

    types = sorted({a["type"] for a in attempts})
    summary = {
        "log_first_line_date": events[0][0][:10] if events else None,
        "spoof_lines_total": len(spoof_lines) + dropped_test,
        "spoof_lines_from_tests_dropped": dropped_test,
        "spoof_lines_live": len(spoof_lines),
        "live_date_range": [spoof_lines[0][1], spoof_lines[-1][1]] if spoof_lines else None,
        "attempts": len(attempts), "gap_seconds": gap_s,
        "live_sessions_with_attempts": len({a["session"] for a in attempts}),
        "days_with_attempts": len({a["start"][:10] for a in attempts}),
        "by_type": {t: count("type", t) for t in types},
        "by_identity": {i: count("identity", i) for i in ("enrolled student", "Unknown", "not logged")},
        "type_x_identity": {t: {i: sum(1 for a in attempts if a["type"] == t and a["identity"] == i)
                                for i in ("enrolled student", "Unknown", "not logged")} for t in types},
        "attempts_with_recheck_passed": sum(1 for a in attempts if "passed" in a["recheck"]),
        "attempts_followed_by_a_mark_within_30s": sum(a["mark_after"] for a in attempts),
        "marks_after_by_type": {t: sum(1 for a in attempts if a["type"] == t and a["mark_after"]) for t in types},
        "marks_after_and_recheck_passed": sum(1 for a in attempts if a["mark_after"] and "passed" in a["recheck"]),
        "gap_sensitivity": {g: len(main(g, write=False)) for g in (5, 10, 15, 30, 60)},
    }
    (OUT / "spoof_log_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return attempts


if __name__ == "__main__":
    sys.exit(0 if main() is not None else 1)
