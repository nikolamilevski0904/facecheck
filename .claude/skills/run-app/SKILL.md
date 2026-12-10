---
name: run-app
description: Start, restart or stop the FaceCheck web app locally so it can be tried in the browser. Use when asked to run, open, start, restart or test the app, or after changing Python files or templates.
---

# Run the app

1. Stop an app instance you started earlier in this session, if one is still running.
2. Start it in the background from the project root (Windows). Port 5000 is reserved by
   Windows on this machine, so always use 5050:
   `.venv\Scripts\python.exe -m flask --app facecheck.app run --port 5050`
3. Check that http://127.0.0.1:5050/ answers 200, then give the user that address.

## Notes for the user
- The app does not reload on its own: restart it after any change to Python files or templates.
- A check-in session keeps the head-turn setting it was opened with. After changing that
  setting, open a NEW session to see the difference.
- Hands-free mode (checkbox on the check-in page) checks in when a face is seen twice in a row.
- The admin password is set by the user in their own terminal:
  `! .venv\Scripts\python.exe scripts\set_password.py` (never type or store it yourself).

## Rules
- Do not change code to make the app start; report the error instead.
- Do not open, view or save any photo.
