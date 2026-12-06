# 2-Minute Project Video: Intelligent Attendance Monitoring System

## Part 1: Tests to show on screen (in this order)

1. **Start the app.** Double-click `run.bat`. The browser opens at localhost:8501.
2. **Sign in.** Show the login page and the role system (Instructor, Admin, IT).
3. **Home page.** Show the setup steps, the live "Today" cards, and the 14-day chart.
4. **Add a student.** Student Registry: add one student by hand.
5. **Bulk import.** Upload a small Excel/CSV student file and show the preview.
6. **Courses & Sections.** Add a course and a section, then add students to the class list.
7. **Create a session.** Session Management: create a *Scheduled* session with an end time.
8. **Live attendance.** Real-Time Attendance: press *Start Attendance Stream*. Show a real face being recognized. Blink and turn your head.
9. **Spoof test (optional).** Hold up a photo or a phone screen. Show that it is not marked.
10. **Session details.** Show the student list (Present / Late / Absent) and the saved photo.
11. **Manual fix.** Double-click one student's Status and change it. Show the change is saved.
12. **Statistics.** Show the attendance rates and download one CSV or PDF report.
13. **Activity Log.** Admin/IT only: show the log, then close the app.

Keep the camera test short. If time runs out, skip tests 5, 9 and 13.

---

## Part 2: Transcript (about 2 minutes, roughly 250 words)

**[0:00 – 0:15] Intro**

Hello. This is my graduation project, the Intelligent Attendance Monitoring System. It uses computer vision to take student attendance with a camera, so the instructor does not need to call names.

**[0:15 – 0:35] Sign-in and setup**

The system runs fully on one computer. It needs no internet and no API key. Users sign in with a role: Instructor, Admin, or IT. Passwords are stored as secure hashes, and an account locks after five wrong tries. Let me open the app.

**[0:35 – 0:55] Home and sessions**

The home page shows the setup steps, today's sessions with live counts, and a chart for the last 14 days. Sessions can be scheduled. They start and close by themselves, even when no page is open. Instructors see only their own classes.

**[0:55 – 1:15] Students and classes**

I can add a student by hand, or import a whole list from Excel or CSV. I can also upload face photos as a ZIP file. Each course section has a class list, so the system knows exactly which students to expect.

**[1:15 – 1:40] Live attendance**

Now the camera. The system recognizes the face, then checks that it is a real, live person. The student must blink and turn their head. Photos and phone screens are rejected by anti-spoofing models. Each mark is saved as present or late, with a small photo.

**[1:40 – 1:55] Corrections and reports**

If the camera misses someone, the instructor changes the status by hand, and the change is recorded. Statistics show attendance rates and absences, with CSV and PDF export. An activity log shows who did what, and when.

**[1:55 – 2:00] Closing**

That was the Intelligent Attendance Monitoring System. Thank you for watching.
