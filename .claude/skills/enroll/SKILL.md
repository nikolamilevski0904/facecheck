---
name: enroll
description: Enroll people from the FaceCheck photo dataset into the app's database, or rebuild the database from the dataset. Use when asked to enroll, add students from the photo folder, or reset the demo database.
---

# Enroll from the dataset folder

Reads `<data>\enrolled\<ID>\enroll\*.jpg|png` for every person folder.

1. If the data folder was not given, ask for it. It is outside this repository.
2. Run the dataset-check skill on it first and report photos that would fail.
3. Ask the user whether signed consent is on file for every person folder. Do not continue without a yes.
4. Run from the project root:
   `.venv\Scripts\python.exe scripts\enroll_folder.py --data "<folder>"`
5. Report, per person code, how many photos were enrolled and which were skipped (with error code),
   and whether the thresholds are calibrated.
6. Tell the user to restart the app (run-app skill) so it loads the new face codes.

## --reset
`--reset` DELETES `facecheck.db`: all attendance, sessions, review items and the audit log,
not only face codes. Use it only when the user explicitly asks for a reset, after saying what
will be lost and getting a yes. Without `--reset`, running the script again for the same
people adds their photos a second time (duplicate face codes).

## Rules
- Do not open, view or copy any photo. Use person codes only, never names.
- Do not edit the dataset or the thresholds.
