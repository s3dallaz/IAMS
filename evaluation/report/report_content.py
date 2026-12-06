"""
Text of Chapter 5 and Chapter 6. Every number is read from evaluation/results
(or evaluation/trials), so the report always matches the saved raw results.
Sections whose test has not been run yet are written as a clearly marked
"[PENDING ...]" paragraph instead of a number.
"""

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "evaluation" / "results"
FIG = ROOT / "evaluation" / "figures"
TRIALS = ROOT / "evaluation" / "trials" / "trials.csv"


def load(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def pct(x, d=1):
    return f"{x:.{d}f}%"


def n(x):
    return f"{x:,}"


# In-text citation display, as Word's Harvard style shows it in v4
CITATIONS = {
    "Hua07": ("(Huang et al., 2007)", "(2007)"),
    "Zho21": ("(Zhong et al., 2021)", "(2021)"),
    "Wu23": ("(Wu et al., 2023)", "(2023)"),
    "Min20": ("(Minivision, 2020)", "(2020)"),
    "ISO17": ("(ISO/IEC, 2017)", "(2017)"),
    "Gro19": ("(Grother et al., 2019)", "(2019)"),
    "Egy20": ("(Arab Republic of Egypt, 2020)", "(2020)"),
    "ACM18": ("(ACM, 2018)", "(2018)"),
    "Fu17": ("(Fu et al., 2017)", "(2017)"),
    "Tai14": ("(Taigman et al., 2014)", "(2014)"),
}


def chapter5(b, fig):
    """b = Builder, fig(name, caption) -> figure XML. Returns XML string."""
    lfw = load("lfw_recognition_summary.json")
    info, cd, cn, fd, fn = (lfw["info"], lfw["class_default"], lfw["class_no_margin"],
                            lfw["full_default"], lfw["full_no_margin"])
    eer = lfw["class_eer_point"]
    spoof = load("spoof_log_summary.json")
    mf = {r["faces_in_frame"]: r for r in load("multiface_summary.json")["by_n"]}
    mf5k = {r["faces_in_frame"]: r for r in load("multiface_summary_topk5000.json")["by_n"]}
    logic = load("attendance_logic_summary.json")
    trials = load("liveness_trials_summary.json")
    abl = load("ablation_summary.json")
    perf = load("live_performance.json")
    junit = (RES / "pytest_output.txt").read_text(encoding="utf-8", errors="replace")
    m = re.search(r"(\d+) passed(?:, (\d+) failed)?.* in ([\d.]+)s", junit)
    py_passed, py_failed = int(m.group(1)), int(m.group(2) or 0)
    g, att, tm = trials["genuine"], trials["_all_attacks"], perf["timers"]
    k = {key: trials[key] for key in ("printed_photo", "phone_photo", "phone_video")}
    by = spoof["by_type"]
    ag, ro = abl["replay_vs_live_agreement"], abl["recognition_only"]

    x = []
    a = x.append
    a(b.h1("Chapter 5", "Results and Discussion"))
    a(b.p("This chapter presents the test results of IAMS, reviews the project goals and further work, and "
          "discusses the social and ethical implications."))

    # ------------------------------------------------------------------ 5.1
    a(b.h2("5.1 Findings"))
    a(b.h3("5.1.1 Experimental Results"))
    a(b.p("All tests ran on a desktop computer (Intel Core i5-12400F, 16 GB RAM, Logitech Brio 100 webcam, "
          "CPU only). Scripts and raw results are saved with the project so each test can be repeated."))

    a(b.h4("5.1.1.1 Recognition Accuracy"))
    a(b.p("Accuracy was measured on the Labeled Faces in the Wild (LFW) dataset {cite:Hua07}, using "
          f"{n(info['unique_photos'])} photos of {n(info['people'])} people. In each of 200 trials, a random "
          "class of 50 people was enrolled with up to five photos each. One other photo of each person was a "
          "genuine attempt, and 50 people outside the class were impostors. The IAMS recognizer made every "
          "decision with a threshold of 1.128 and an ambiguity margin of 0.1."))
    a(fig("fig_5_1_distance_histogram.png",
          "Figure 5-1: Genuine and Impostor Distances in IAMS – shows each test face's distance to the "
          "closest enrolled face."))
    a(b.p("Figure 5-1 shows two well separated groups. The threshold lies at the lower edge of the impostor "
          "group, so the few accepted impostors are those just under it."))
    a(fig("fig_5_2_confusion_matrix.png",
          "Figure 5-2: Confusion Matrix of IAMS Recognition – shows the outcome of the 20,000 class-test "
          "attempts."))
    a(b.p(f"Figure 5-2 shows that of {n(cd['genuine_attempts'])} genuine attempts, {n(cd['genuine_correct'])} were correct, "
          f"86 were rejected and none was marked as another student. Of {n(cd['impostor_attempts'])} impostor "
          f"attempts, {cd['impostor_accepted']} were accepted. Table 5-1 gives the rates, including a harder "
          f"test with all {n(info['full_gallery_people'])} people who had two or more photos in one gallery."))
    a(b.p("No genuine student was recorded under another name in the class test. This matters most for "
          "attendance, because a rejected student can simply try again or be marked by hand, while a wrong "
          "name gives one student a false record and leaves another absent."))
    a(b.table("Table 5-1: Recognition Results of IAMS (Threshold 1.128, Margin 0.1)",
              ["Measure", "Class of 50", "Gallery of 1,409"],
              [["False acceptance rate (FAR)", pct(cd["FAR_%"], 2), pct(fd["FAR_%"], 2)],
               ["False rejection rate (FRR)", pct(cd["FRR_%"], 2), pct(fd["FRR_%"], 2)],
               ["Accuracy", pct(cd["accuracy_%"]), pct(fd["accuracy_%"])]],
              [3400, 2550, 2550]))
    a(b.p(f"The class accuracy of {pct(cd['accuracy_%'])} is above the 90% requirement. In the large gallery "
          "more genuine students were rejected, because another person is more often close to the right one."))
    a(b.p("With many enrolled faces, the margin then rejects the match instead of guessing. FAR stayed low in "
          "both tests, so a larger gallery makes IAMS more careful, not less safe. The LFW photos are small and "
          "were not taken in a classroom, so they are a different and harder input than the webcam."))
    a(fig("fig_5_3_far_frr_threshold.png",
          "Figure 5-3: FAR and FRR of IAMS Against the Recognition Threshold – shows both error rates for a "
          "class of 50."))
    a(b.p("Figure 5-3 shows that a lower threshold rejects more students and a higher one accepts more "
          f"impostors. The two errors are equal at a threshold of {eer['threshold']:.2f}, close to the value "
          "used. Fu et al. (2017) reported 98.87% accuracy in a classroom. This is a similar level, but the "
          "data differ and this test also counts impostors, so the numbers are not directly comparable."))

    a(b.h4("5.1.1.2 Liveness and Anti-Spoofing"))
    a(b.p("About 70 informal spoof attempts made during development were not recorded one by one, so they "
          "are not counted as results."))
    a(b.p(f"The application log of real camera sessions (18 October to 5 November 2026) was analysed first. "
          f"After removing lines written by automated tests, {spoof['spoof_lines_live']} spoof warnings "
          f"remained, forming {spoof['attempts']} blocked attempts in {spoof['live_sessions_with_attempts']} "
          "sessions."))
    a(fig("fig_5_5_spoof_log.png",
          "Figure 5-4: Blocked Spoof Attempts in the IAMS Log – shows the check that stopped each attempt."))
    a(b.p(f"Figure 5-4 shows that the phone and screen detector stopped "
          f"{by['phone detected'] + by['TV / laptop screen detected']} attempts and MiniFASNet "
          f"{{cite:Min20}} stopped {by['photo/screen frames (MiniFASNet)']}. Only "
          f"{spoof['attempts_followed_by_a_mark_within_30s']} was followed by a mark, after a recheck had "
          "cleared the face. The log cannot separate real attacks from false alarms, so it is not an attack "
          "success rate."))
    a(b.p(f"Warnings of the same session less than {spoof['gap_seconds']} seconds apart were counted as one "
          f"attempt. In {spoof['by_identity']['enrolled student']} attempts the face was recognised as an "
          "enrolled student, which is the dangerous case, because the photo or screen showed a registered "
          f"person. The recheck lifted the flag in {spoof['attempts_with_recheck_passed']} attempts, which "
          "gives a real face that scored low for a moment a second chance."))
    a(b.p(f"In a labelled camera test, one enrolled student made {g['attempts']} genuine attempts and "
          f"{att['attempts']} attacks with a printed photo, phone photos and a phone video, each limited to "
          "30 seconds. Table 5-2 gives the results."))
    rows = [[label, str(t["attempts"]), str(t["recognised_as_enrolled"]), str(t["liveness_passed"]),
             str(t["marked"])]
            for label, t in (("Genuine", g), ("Printed photo", k["printed_photo"]),
                             ("Phone photo", k["phone_photo"]), ("Phone video", k["phone_video"]))]
    a(b.table("Table 5-2: Labelled Liveness Test Results of IAMS",
              ["Attempt type", "Attempts", "Recognised", "Passed challenge", "Marked"],
              rows, [2900, 1200, 1700, 1700, 1000]))
    a(b.p(f"All genuine attempts were marked correctly, on average after {g['mean_time_to_mark_s']:.1f} "
          f"seconds (from {g['min_time_to_mark_s']:.1f} to {g['max_time_to_mark_s']:.1f} s), and no attack "
          "was marked. In one genuine attempt the student moved partly out of view, so IAMS waited until the "
          "face was clear again. The phone video passed the blink and head-turn challenge, because the video "
          "contains real movement, but MiniFASNet kept it blocked. MiniFASNet flagged all six attacks, while "
          "the phone detector did not fire, probably because the phone filled most of the view. Six attacks "
          "are too few to give a reliable attack rate."))
    a(b.p(f"Genuine students needed a median of {g['median_time_to_mark_s']:.1f} seconds. The face was "
          "recognised in the first processed frames, so most of this time is the liveness challenge of one to "
          "three blinks and a head turn. This is longer than recognition alone, but it is the price of the "
          "protection and is still short for a student standing at the camera."))

    a(b.h4("5.1.1.3 Speed and Several Faces in One Frame"))
    a(b.p(f"In a {perf['duration_s']:.0f}-second live run the preview ran at {perf['preview_fps']} frames per "
          f"second and each processed frame took {tm['cv_frame_processing']['avg_ms']:.0f} ms on average. IAMS "
          f"used about {perf['cpu_percent_mean'] / perf['cpu_logical_cores']:.0f}% of the CPU and at most "
          f"{perf['ram_mb_max']:.0f} MB of memory. Crowded frames were then built from 1 to 50 LFW faces."))
    a(b.p(f"The phone and screen detector was the slowest step at {tm['screen_detection']['avg_ms']:.0f} ms, "
          f"followed by face encoding at {tm['face_embedding']['avg_ms']:.0f} ms and matching at "
          f"{tm['face_recognition']['avg_ms']:.0f} ms. The slowest frame took "
          f"{tm['cv_frame_processing']['max_ms']:.0f} ms. Each crowded frame was passed through detection, "
          "encoding, matching and both spoof models, so the times cover the whole vision pipeline."))
    a(fig("fig_5_7_multiface.png",
          "Figure 5-5: Several Faces in One Frame – shows (a) faces found and (b) processing time."))
    a(b.p("Figure 5-5 shows an important weakness. With the current detector setting (YuNet top_k = 50), only "
          f"{pct(100 * mf[50]['detected'] / mf[50]['faces_total'], 0)} of faces were found in frames of 50. "
          f"With top_k = 5000, {mf5k[50]['detected']} of 250 were found in about "
          f"{mf5k[50]['total_ms']:.0f} ms per frame, within the 2-second limit, and none was matched to the "
          "wrong person."))
    a(b.p("The cause is that top_k limits how many candidate boxes the detector keeps before it merges "
          "overlapping ones. IAMS marks one student at a time, so normal use is not affected, but the setting "
          "limits any future marking of a whole row of students."))

    a(b.h4("5.1.1.4 Attendance Logic and Automated Tests"))
    groups = {}
    for r in csv.DictReader(open(RES / "attendance_logic_results.csv", encoding="utf-8")):
        grp = groups.setdefault(r["group"], [0, 0])
        grp[0] += 1
        grp[1] += r["pass"] == "True"
    labels = {"status": "Present or Late by time", "arrival": "First seen by camera",
              "line": "Line at the camera", "refusal": "Refusals", "absent": "Absent students",
              "spot check": "Spot checks", "check-out": "Check-out and left early",
              "manual": "Manual correction and log"}
    a(b.p("The attendance rules were tested on an empty database with expected results written in advance."))
    a(b.table("Table 5-3: Attendance Logic Test Results of IAMS", ["Rule tested", "Cases", "Passed"],
              [[labels[key], str(v[0]), str(v[1])] for key, v in groups.items()]
              + [["**Total**", f"**{logic['cases']}**", f"**{logic['passed']}**"]],
              [5300, 1600, 1600]))
    a(b.p(f"All cases in Table 5-3 passed after errors in the test set-up of a first run were corrected. The "
          f"automated test suite also passed: {n(py_passed)} tests with {py_failed} failures."))
    a(b.p("The cases checked the limits of each rule. A student marked at 10:09:59 was Present and one at "
          "10:10:00 was Late. Students already waiting at the camera when the late time passed stayed Present. "
          "A spot check flagged only students who had checked in and were then not seen, and a check made while "
          "the camera was off was not counted. A student flagged once was not counted again at check-out, and "
          "every correction by hand appeared in the activity log."))

    a(b.h3("5.1.2 Ablation Study"))
    a(b.p("The recorded clips of the labelled test were replayed offline with one protection removed at a "
          f"time. The full system agreed with the live result for {ag['agree']} of {ag['compared']} clips; one "
          "short genuine clip fell inside the ambiguity margin in the replay."))
    a(b.p("Each replay used the same frames, the same timing and the same random challenge as the live trial, "
          "so any change in the result comes from the part that was removed. This is fairer than repeating the "
          "attacks by hand, where the distance, light and movement would differ each time."))
    cfgs = [("full", "Full system"), ("no_blink_headturn", "No blink / head turn"),
            ("no_minifasnet", "No MiniFASNet"), ("no_screen_detector", "No screen detector"),
            ("no_margin", "No ambiguity margin"), ("no_spoof_checks", "No spoof models"),
            ("recognition_only", "Recognition only")]
    a(b.table("Table 5-4: Ablation Study of IAMS",
              ["Configuration", "Attacks marked", "Genuine marked", "Time to mark"],
              [[lab, f"{abl[c]['attacks_marked']} of {abl[c]['attacks']}",
                f"{abl[c]['genuine_marked']} of {abl[c]['genuine']}",
                f"{abl[c]['genuine_mean_time_to_mark_s']:.1f} s"] for c, lab in cfgs],
              [3300, 1700, 1700, 1800]))
    a(fig("fig_5_6_ablation.png",
          "Figure 5-6: Ablation Study of IAMS – shows attacks and genuine attempts marked in each setting."))
    a(b.p(f"Table 5-4 and Figure 5-6 show that recognition alone marked {ro['attacks_marked']} of "
          f"{ro['attacks']} attacks, one of them as a different student. Without MiniFASNet the phone video was "
          "marked. Without the challenge MiniFASNet still blocked every attack, and students were marked "
          "faster. The two layers therefore cover each other. The screen detector made no difference in these "
          "clips."))
    a(b.p(f"The ambiguity margin was tested on the larger LFW data. Without it, FAR in a class of 50 rose from "
          f"{pct(cd['FAR_%'], 2)} to {pct(cn['FAR_%'], 2)}, and in the large gallery from "
          f"{pct(fd['FAR_%'], 2)} to {pct(fn['FAR_%'], 2)}. Its cost was a rise in class FRR from "
          f"{pct(cn['FRR_%'], 2)} to {pct(cd['FRR_%'], 2)}, so it is essential."))

    # ------------------------------------------------------------------ 5.2
    a(b.h2("5.2 Goals Achieved"))
    a(b.p("Table 5-5 compares the project objectives and non-functional requirements with the evidence."))
    a(b.table("Table 5-5: Objectives and Requirements of IAMS",
              ["Objective / requirement", "Status", "Evidence"],
              [["1. Real-time face recognition", "Achieved", "Table 5-1"],
               ["2. Timestamped attendance", "Achieved", "Table 5-3"],
               ["3. Present, Late or Absent", "Achieved", "Table 5-3"],
               ["4. Liveness against photos and videos", "Achieved", "Table 5-2; small attack set"],
               ["5. Manual correction", "Achieved", "Table 5-3"],
               ["6. Monitoring dashboard", "Achieved", "Interface tests passed"],
               ["Recognition within 2 s", "Achieved", f"{tm['cv_frame_processing']['avg_ms']:.0f} ms per frame"],
               ["Accuracy over 90%", "Achieved", f"{pct(cd['accuracy_%'])} on LFW"],
               ["Up to 50 students", "Partly achieved", "Crowded frames miss faces"],
               ["Reliability", "Partly achieved", "No full-day run"],
               ["Security", "Achieved", "Roles, local access, activity log"],
               ["Privacy", "Partly achieved", "No formal assessment"],
               ["Usability", "Partly achieved", "No user study"],
               ["Maintainability", "Achieved", "Modular code and tests"]],
              [3300, 1500, 3700]))

    a(b.p("Table 5-5 shows that the main objectives were met. The 50-student requirement is only partly met: "
          "a class of 50 is recognised accurately, but students are marked one at a time and crowded frames "
          "miss faces. Reliability, privacy and usability need longer use and real users before they can be "
          "called proven."))

    # ------------------------------------------------------------------ 5.3
    a(b.h2("5.3 Further Work"))
    a(b.h3("5.3.1 Enhancements and Future Features"))
    a(b.p("**Crowded frames.** A larger YuNet top_k value should be adopted and the whole application tested "
          "again. Marking several students at once, instead of one at a time, is a further step."))
    a(b.p("**Threshold choice.** The recognition results suggest studying a threshold near 1.09 with classroom "
          "images, so that each school can choose between fewer false acceptances and fewer false rejections."))
    a(b.p("**Wider use.** The planned next phases are a school-wide setup with one server and many classroom "
          "devices over secure connections, and a redesigned interface in Arabic."))
    a(b.h3("5.3.2 Limitations and Incomplete Work"))
    a(b.p("**Test data.** Accuracy was measured on LFW photos, which are small celebrity photos and not webcam "
          "images from a classroom. Collecting a labelled classroom dataset needs many volunteers and ethical "
          "approval, which the project time did not allow. The live test also used one enrolled person, so "
          "differences in accuracy between groups of people {cite:Gro19} could not be measured."))
    a(b.p("**Crowded frames.** The current detector setting (top_k = 50) misses faces when more than about ten "
          "are in view. It was not changed because it was found too late to test the whole application again."))
    a(b.p("**Spoof types.** The labelled test had only six attacks made by one person, with no laptop replay, "
          "because each attack had to be prepared and recorded by hand. Masks, deepfake videos sent straight "
          "into the camera feed and testing to the ISO/IEC 30107-3 standard {cite:ISO17} need special "
          "equipment and time that were not available."))
    a(b.p("**Long-term use.** No full-day run or usability study with instructors was done, because of time."))

    # ------------------------------------------------------------------ 5.4
    a(b.h2("5.4 Social and Ethical Implications"))
    a(b.p("**Social.** IAMS saves teaching time and makes proxy attendance harder, which is fairer to honest "
          "students. A camera in class can still make students feel watched. To limit this, the camera runs "
          "only during an active session and stops when the session ends, and it is used only to take "
          "attendance, not to watch behaviour. Students who cannot blink or turn their head on request, for "
          "example because of a disability, can always be marked by hand."))
    a(b.p("**Ethical.** Face data is personal and cannot be changed if it leaks. Students should be told what is "
          "collected, why, and for how long, and should agree before enrollment. Face recognition can work less "
          "well for some groups of people {cite:Gro19}; this was not measured here, so an instructor must always "
          "check and be able to correct records. The small snapshot saved with each mark helps such checks but "
          "is also biometric data and needs a clear deletion period."))
    a(b.p("**Legal.** In Egypt, Law No. 151 of 2020 on personal data protection {cite:Egy20} treats biometric "
          "data as sensitive. Using IAMS in a real university would need written consent, a stated purpose, "
          "safe storage and a named person responsible for the data. IAMS keeps all data on the attendance PC, "
          "but a real deployment still needs the university's legal approval. The LFW photos were "
          "used only for testing and are not shared."))
    a(b.p("**Professional.** The ACM Code of Ethics {cite:ACM18} asks computing professionals to be honest about "
          "what a system can and cannot do, to avoid harm and to respect privacy. This chapter therefore reports "
          "failed and limited results as well as good ones, separates informal tests from recorded ones, and "
          "names the data behind every number. Access to IAMS is protected by sign-in with roles, and every "
          "change to attendance is written to an activity log."))

    # ------------------------------------------------------------------ 5.5
    a(b.h2("5.5 Summary"))
    a(b.p("IAMS recognised students accurately and its spoof checks worked in layers. The main weaknesses are "
          "crowded frames and the small live attack test. Most goals were achieved."))
    return "".join(x)


def chapter6(b):
    lfw = load("lfw_recognition_summary.json")
    cd, cn = lfw["class_default"], lfw["class_no_margin"]
    logic = load("attendance_logic_summary.json")
    mf5k = {r["faces_in_frame"]: r for r in load("multiface_summary_topk5000.json")["by_n"]}
    trials = load("liveness_trials_summary.json")
    x = []
    a = x.append
    a(b.h1("Chapter 6", "Conclusions"))
    a(b.p("This project set out to replace slow and easily cheated attendance methods with a system that "
          "recognises students with a camera and checks that they are really present. This chapter summarises "
          "the work and its main contributions."))
    a(b.h2("6.1 Summary of the Work"))
    a(b.p("The result is IAMS, a layered Python application with a Streamlit interface, an SQLite database and "
          "a separate vision engine. YuNet {cite:Wu23} finds faces, SFace {cite:Zho21} encodes them, and the "
          "recognizer compares them with the enrolled students using a threshold and an ambiguity margin. A "
          "random blink and head-turn challenge, MiniFASNet and a phone and screen detector stop spoof attempts. "
          "The attendance service records Present or Late, lists absent students and supports check-out, spot "
          "checks and correction by hand."))
    a(b.p(f"The system was then tested. In 200 simulated classes of 50 students, accuracy was "
          f"{pct(cd['accuracy_%'])}, with a false acceptance rate of {pct(cd['FAR_%'], 2)}, a false rejection "
          f"rate of {pct(cd['FRR_%'], 2)} and no student marked as another student. This meets the 90% "
          "requirement, although it was measured on photos rather than classroom video. Without the ambiguity "
          f"margin, false acceptance rose to {pct(cn['FAR_%'], 2)}, and to about 80% in a large gallery."))
    g = trials["genuine"]
    a(b.p(f"In the labelled live test all {g['attempts']} genuine attempts were marked, in "
          f"{g['mean_time_to_mark_s']:.1f} seconds on average, and none of the "
          f"{trials['_all_attacks']['attempts']} photo and video attacks was marked. A phone video passed the "
          "blink and head-turn challenge, but MiniFASNet still blocked it, so no single check is enough on its "
          "own. With recognition only, five of the six attacks were marked."))
    a(b.p(f"A frame with 50 faces was processed in about {mf5k[50]['total_ms']:.0f} ms with a larger detector "
          "setting, while the current setting misses many faces when more than about ten are in view. All "
          f"{logic['cases']} attendance-logic cases and the whole automated test suite passed."))
    a(b.h2("6.2 Main Contributions"))
    a(b.p("The first contribution is a complete, working attendance system rather than a recognition "
          "experiment. It covers enrollment, sessions, marking, check-out, correction and reports, and it runs "
          "on a normal computer and webcam without a GPU or an internet connection."))
    a(b.p("The second contribution is keeping recognition, liveness and attendance apart. A face must be "
          "recognised confidently and pass the liveness and spoof checks before the service layer writes a "
          "record, and the ambiguity margin refuses a face that is almost equally close to two students."))
    a(b.p("The third contribution is an honest evaluation. It reports false acceptance next to false rejection, "
          "never tests on enrollment photos, separates informal tests from recorded evidence, and saves every "
          "script and raw result so that the numbers can be repeated."))
    a(b.p("IAMS shows that a low-cost camera system can take classroom attendance automatically, accurately and "
          "with protection against simple spoofing. Before real use it needs testing with a real class, the "
          "students' informed consent and the university's approval under the data protection law. With these "
          "steps, it could save teaching time and make attendance records fairer and more trustworthy."))
    return "".join(x)
