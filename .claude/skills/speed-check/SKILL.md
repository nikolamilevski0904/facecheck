---
name: speed-check
description: Measure how fast a FaceCheck check-in is processed, and compare uncommitted changes with the last commit. Use when asked how fast check-in is, whether a change made it faster or slower, or for before/after timings.
---

# Speed check

1. If the photo folder was not given, ask for it (it is outside this repository,
   e.g. the user's FaceCheck_demo or FaceCheck_data folder).
2. Run the tests first: `.venv\Scripts\python.exe -m pytest -q`. Stop and report if any fail.
3. AFTER (current files):
   `.venv\Scripts\python.exe scripts\measure_speed.py --data "<folder>"`
4. BEFORE (last commit), only for the changed files that affect speed, e.g.:
   `git stash push -q -- <file> <file>` → rerun the command → `git stash pop -q`.
   Flags go BEFORE `--`. Then confirm with `git diff --stat` that every change is back.
5. Timings drift on this laptop: run AFTER and BEFORE alternately, twice each, and report all runs.
6. If the user wants a record, append to `results/speed_before_after.md`: date, folder name,
   photo count, failed count, and the raw output lines.

## Rules
- Report only measured numbers. Do not round them into claims ("2x faster") without the numbers.
- If the max or 95th percentile is far above the median, say so; one slow photo often explains it.
- Do not open, view or copy any photo. Do not commit.
- A speed change to detection can change accuracy: also compare match scores old vs new
  on the same photos before calling it safe.
