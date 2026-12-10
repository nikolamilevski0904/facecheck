# FaceCheck AI

Face check-in for a class, with three decision bands: **Accept** (attendance recorded), **Review** (the professor confirms in class) and **Reject** (manual check-in route). Course project for *Introduction to Artificial Intelligence* (ECS-609, SEEU). Author: Nikola Milevski.

- **AI component:** dlib's pretrained ResNet face-embedding model (128-d), cosine similarity to each enrolled student's average embedding.
- **Non-AI baseline:** OpenCV LBPH (Local Binary Pattern Histograms), on the same detected and aligned faces.
- **Privacy:** the database stores pseudonymous IDs and embeddings only. It never stores photos. Saving confirmed check-in photos is a separate opt-in (see below), and those files live outside the project. Enrollment requires recorded consent, and withdrawing a person removes their embeddings and saved check-in photos.

## Install (Windows, macOS or Linux, Python 3.10+)

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt   # downloads ~100 MB of pretrained model files
python -m pytest -q               # writes results/test_log.csv
```

## Data layout (not included in the repo: personal data)

```
FaceCheck_data/
  enrolled/P01/enroll/*.jpg        # session A: ~5 photos, good light
  enrolled/P01/test/normal_1.jpg   # session B: normal_1-4, dim_1-2, angle_1-2, acc_1, far_1
  strangers/S01/test/*.jpg         # people never enrolled (for false-accept testing)
```

Every person must sign `docs/CONSENT_FORM.md` first. Keep the list that links names to IDs outside this folder.

## Collecting photos

**Before taking any photo, the person must sign `docs/CONSENT_FORM.md`.**

Find the camera index (each camera gets a 2-second preview), then capture. Replace `1` with your index.

```bash
python scripts/capture.py --list-cameras
python scripts/capture.py --camera 1 --person P01 --group enrolled --split enroll
python scripts/capture.py --camera 1 --person P01 --group enrolled --split test
python scripts/capture.py --camera 1 --person S01 --group strangers --split test
```

Take the `enroll` and `test` photos in **different sessions** (a different day, or a different room or lighting). Otherwise the test results look better than they would in real use.

Photos are saved to `C:\Users\User\Desktop\FaceCheck_data` (change with `--out`; it must be outside the project folder). They are personal data: do not upload, copy into the project or commit them.

Keys: **SPACE** capture after a 3-second countdown, **R** retake the previous shot, **S** skip, **O** overwrite an existing file, **Q**/**Esc** quit. The preview is mirrored; saved photos are not.

Each photo is checked for exactly one detectable face. If the check fails, **R** retakes, **S** discards and skips, and **K** keeps the photo anyway. For `dim_*` and `far_*` shots a warning is expected, and **SPACE** keeps the photo.

## Run the experiment (Weeks 4–5 results)

```bash
python scripts/run_experiment.py --data path/to/FaceCheck_data
```

It writes the following to `results/`:

| File | What it contains |
|---|---|
| `manifest.csv` | Every image, its split and condition, and whether a face was detected |
| `thresholds.json` | Accept/review thresholds, calibrated on enrollment photos only |
| `calibration_scores.json` | Same-person and different-person scores used for calibration |
| `predictions.csv` | Raw per-photo results for both methods (frozen test, run once) |
| `metrics.json` | All KPIs, confidence intervals, per-condition and robustness results |
| `figures/*.png` | Charts used in the presentations |

Until `run_experiment.py` has written calibrated thresholds, the app uses placeholder thresholds (accept 0.93, review 0.90) and its results are **demo only**. The app pages no longer say so (decision D22); `enroll_folder.py` still prints it. Restart the app after calibrating.

## Run the demo app

```bash
python scripts/enroll_folder.py --data path/to/FaceCheck_data --reset
python -m facecheck.app            # http://127.0.0.1:5050
```

First set the admin password in your own terminal: `python scripts/set_password.py`. Sign in as `PROF` with that password and open a session. On the check-in page, allow camera access, look at the camera and click **Check in** (an external camera is preselected; you can change it in the list). "Upload a photo instead" is the fallback. Review items appear under "Review queue".

The question is a convenience against honest mistakes, **not a security control**: an impostor can press Yes. When a face is accepted, the app asks **"Is this you?"**. Attendance is recorded only after **Yes**; **No** records nothing and writes an audit entry.

To show names instead of codes, create `Desktop\FaceCheck_names.json` (or point `FACECHECK_NAMES` at another file), for example `{"P01": "Full Name"}`. Keep it outside the project and the photo folder, and list only people who have agreed to have their name shown. The current consent form says names will not appear, so change it before adding volunteers.

The app uses port 5050 because Windows can reserve Flask's usual port 5000 (`netsh interface ipv4 show excludedportrange protocol=tcp`). `python -m flask --app facecheck.app run --port 5050` does the same.

### Adaptive templates: experimental, not evaluated (off by default)

**Experimental, not evaluated.** Risk: one false accept can add a stranger's face to a profile (*template poisoning*), after which that stranger is more likely to be accepted. The check against the original enrollment limits gradual drift but does not prevent this, because a false accept can pass it too.

It is **off** for everyone unless the app is started with the environment variable `FACECHECK_ADAPTIVE=1` (PowerShell: `$env:FACECHECK_ADAPTIVE="1"`). While off, no check-in photo is saved and face codes learned earlier are not used.

When switched on, for codes listed in `Desktop\FaceCheck_photo_consent.json`, for example `["P01"]`, every check-in recorded after **Yes** saves the photo to `Desktop\FaceCheck_checkins\<ID>\` and adds its face code to that person's profile. A photo is only used if it also matches the original enrollment, and at most 10 of the newest check-in codes are used. The current consent form does not cover this, so add it to the form before listing a volunteer.

Do not copy these photos into `FaceCheck_data`: they would contaminate the experiment. `enroll_folder.py --reset` discards the learned face codes (the photo files stay).

To withdraw a person (face codes and saved check-in photos): `python scripts/withdraw.py P02`. Delete their folders in `FaceCheck_data` too. Delete everything when the course ends.

### Admin and schedule

`PROF` is the admin: only a signed-in admin can open sessions, use the review queue and see everyone's attendance. A salted password hash is stored in `Desktop\FaceCheck_admin.json` (outside the project). Five wrong passwords lock sign-in for a minute, and the admin is signed out after 30 idle minutes. To reset a forgotten password, run the script again. Students still sign in without a password (prototype).

The home page shows the weekly schedule from `facecheck/data/schedule.csv`. The admin can open a session straight from one of today's classes.

### Class tools (admin)

- **Open session:** the course is suggested from the schedule (running class, or one starting within 30 minutes). The **head-turn liveness check** is **off** by default (decision D23) and can be ticked per session: the student looks straight, then turns to a randomly chosen side. Photo upload is disabled in those sessions. Without it, a printed photo or a phone showing an enrolled student's face can check that student in. Sessions opened from the schedule have it off too. It does not stop video replay or a swap to a second photo.
- **Hands-free:** tick it on the check-in screen to start a check-in when a face appears. It still asks "Is this you?".
- **Class list:** present and absent, manual check-in with a reason, close the session early, export CSV.
- **Students:** add a student without face data (manual check-in only), or enroll a face in the browser from 5 photos with consent. These photos are not saved, so collect experiment data with `scripts/capture.py`.
- **Speed:** `python scripts/measure_speed.py --data <folder of photos>`. Measured before and after the detection speed-up: `docs/speed_before_after.md`.

## Project structure

```
facecheck/validate.py      input validation (type, size, brightness)
facecheck/vision.py        detection, alignment, embedding (pretrained dlib)
facecheck/recognizers.py   AI recogniser, LBPH baseline, three-band decisions
facecheck/service.py       sessions, check-in, review queue, manual route, roles, audit log
facecheck/db.py            SQLite schema (embeddings only)
facecheck/evaluation.py    calibration policy and metrics (unit-tested)
facecheck/app.py           Flask demo UI
scripts/                   experiment, figures, enrollment
tests/                     pytest suite -> results/test_log.csv
docs/                      consent form, decision, defect and AI-use logs, presentation notes
```

## Known limitations

- The sample is small (about 6–8 people), so results are indicative only and do not show fairness across demographic groups.
- Liveness is a simple head-turn check, optional per session. Without it a printed photo may be accepted; with it, video replay or photo swapping can still pass.
- Students sign in with a user picker and no password; only the admin has one. It is a prototype only, served over plain HTTP on this computer.
