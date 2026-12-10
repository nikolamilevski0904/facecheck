---
name: capture
description: Help the user take dataset photos with the webcam (guided capture for enroll/test photos and strangers). Use when asked to take, capture or add photos for a person, or to fill what the dataset check says is missing.
---

# Guided capture

Capture opens a webcam window and needs the person in front of the camera, so the USER runs it.

1. List the cameras (safe to run yourself):
   `.venv\Scripts\python.exe scripts\capture.py --list-cameras`
2. Work out what is needed from the dataset-check skill output: person code (P01-P99 enrolled,
   S01-S99 strangers), group (`enrolled` or `strangers`) and split (`enroll` or `test`).
   Strangers only get `test` photos.
3. Give the user the exact command to type in the prompt, prefixed with `!`, e.g.:
   `! .venv\Scripts\python.exe scripts\capture.py --camera 1 --person P02 --group enrolled --split enroll`
   Photos go to the default folder outside the project (C:\Users\User\Desktop\FaceCheck_data)
   unless `--out` is given; it must stay outside the project folder.
4. Remind the user: enroll and test photos of the same person should be taken on different days
   (the dataset check warns about same-day pairs), and consent must be signed first.
5. Afterwards, run the dataset-check skill again.

## Rules
- Never run a capture yourself and never open, view or copy any photo.
- Use person codes only, never names.
