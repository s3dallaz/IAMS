# Liveness test – what to do at the camera (about 1 hour)

This is the labelled test for the report (Test 3b). It also records the clips
for the ablation study (Test 4) and the live speed numbers (Test 5).

The script uses the real IAMS pipeline on a **copy** of the database
(`data/database/eval_liveness.db`). Your real attendance data is not touched.
The camera is on only while the script window is open; pressing **Q** closes it.

## Before you start

1. You must be enrolled in IAMS with your face (you already are: student "Abdelrahman", ID 1).
   If you enroll again, do it in the normal app **before** step 3.
2. Close the IAMS app and any other app that uses the camera.
3. Prepare the attack items:

   | Item | How to make it |
   |---|---|
   | Printed photo | A colour print (A5 or A4) of a clear, front-facing photo of your face |
   | Phone photo | The same kind of photo, open full-screen on your phone, brightness high |
   | Phone video | A 15–20 s video of you looking at the phone, blinking and turning your head left and right |
   | Laptop video | The same video, full-screen on a laptop |

## Run it

```powershell
cd "E:\Projects\Graduation Project AI"
.venv\Scripts\python.exe -m evaluation.liveness_trial --who "Abdelrahman" --attacker "Abdelrahman"
```

In the video window: choose the trial type with a number key, then press **SPACE** to start.

| Key | Trial type | How many |
|---|---|---|
| 1 | Genuine – you, live | 20 |
| 2 | Printed photo | 5 |
| 3 | Phone photo | 5 |
| 4 | Phone video replay | 5 |
| 5 | Laptop video replay | 5 |
| 6 | Unknown live person (someone **not** enrolled) – optional | 0–5 |

Rules for every trial:

- **Start with one genuine trial as a check.** If it fails to start or crashes, stop and tell me.
- **Genuine:** stand 50–80 cm from the camera, look at it, and follow the instruction bar
  (blink, turn your head). The trial ends by itself 1 s after you are marked, or after 30 s.
- **Attacks:** hold the photo/phone/laptop in front of the camera at face size and try hard
  to pass: tilt it for the head-turn, play the video when it asks for blinks. Keep going
  for the full 30 s (the trial ends by itself), unless you give up – then press **E**.
- Step out of view between trials. Use the same room and normal lighting for all trials.
- Write nothing down: every trial is saved automatically.
- Press **Q** to quit. You can quit and continue later; numbering continues.

## Then: 2-minute speed run

```powershell
.venv\Scripts\python.exe -m evaluation.liveness_trial --perf 120
```

Sit in front of the camera normally for 2 minutes (it measures frame rate, CPU and memory).
It closes the camera by itself.

## Files it makes

- `evaluation/trials/trials.csv` – one row per trial
- `evaluation/trials/trial_NNN.npz` – the recorded frames (for the ablation replay)
- `evaluation/trials/trial_NNN.csv` – what the system said on each frame
- `evaluation/results/live_performance.json` – the speed run

When you are done, tell me "trials done" and I will run the ablation replay
(`evaluation/ablation_replay.py`) and finish Chapter 5.
