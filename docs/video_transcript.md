# Video Transcript: Intelligent Attendance Monitoring System (IAMS)

**Intro**

Hello, this is my graduation project, the Intelligent Attendance Monitoring System. It uses computer vision to take student attendance with a camera, so the instructor does not need to call names manually.

**Home page**

The home page shows the setup steps, today's sessions with live counts, and a chart for the last 14 days. Sessions can be scheduled. They start and close by themselves, even when no page is open.

**Real-Time Attendance**

Here we start the attendance stream with one button. Students in front of the camera are recognized and marked. The page shows who attended, their status, and every other detail we need.

**Session Management**

This is where we create and manage sessions. We can create a session as scheduled, so it starts at its set time without the instructor starting it by hand. The sessions list shows every existing session. In Session Details and Records, we can see the full list of students and who attended.

**Student Registry**

We add students from here. We can add them one by one, or use bulk import to add many students at once.

**Courses & Sections**

We create courses here and link each section to its instructor. We also add students to a section's class list, so only those students are marked for that section.

**Statistics & Reports**

This page shows dashboards and graphs of who attended and who did not. We can download reports from here.

**Activity Log**

The activity log shows everything that happened: who did what, and when they did it.

**Accounts and roles**

There are three types of users: IT, Admin, and Instructor. Each one has its own permissions. Instructors see only their own classes.

**Closing**

That was my project, IAMS. Thank you for watching.

**How it runs and signs in**

The system runs fully on one computer. It needs no internet and no API key. Users sign in with their role: Instructor, Admin, or IT. Passwords are stored as secure hashes, and an account locks after 5 wrong tries.
