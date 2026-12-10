---
name: dataset-check
description: Check whether the FaceCheck photo dataset is ready for the experiment. Use when asked what photos or people are still missing, if the data is ready, or before running run_experiment.py.
---

# Dataset check

1. If the data folder was not given, ask for it. It is outside this repository.
2. Run from the project root (Windows):
   `.venv\Scripts\python.exe scripts\check_dataset.py --data "<folder>"`
3. Report, in this order:
   - READY or NOT READY
   - what is missing, per person code (P01, ...)
   - photos that failed, with the error code
   - warnings, especially enroll and test photos taken on the same day

## Rules
- Do not open, view or copy any photo. The script output is enough.
- Use person codes only, never names.
- Do not edit the dataset, the database or the thresholds.
- Do not run run_experiment.py unless asked.
