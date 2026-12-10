---
name: experiment
description: Run the FaceCheck controlled experiment (LBPH baseline vs pretrained embedding), calibrate the thresholds and make the report figures. Use when asked to run the experiment, calibrate thresholds, get accuracy results or regenerate figures.
---

# Experiment

1. If the data folder was not given, ask for it. It is outside this repository.
2. Run the dataset-check skill on it. If it is NOT READY, stop and report what is missing.
3. Before running, tell the user it OVERWRITES in `results\`: `thresholds.json` (the app then
   uses these thresholds), `manifest.csv`, `calibration_scores.json`, `predictions.csv`,
   `metrics.json`. Ask for a yes.
4. Run from the project root:
   `.venv\Scripts\python.exe scripts\run_experiment.py --data "<folder>"`
5. Figures (written to `results\figures\`):
   `.venv\Scripts\python.exe scripts\make_figures.py`
6. Report from `results\metrics.json` only: the numbers for both methods, the chosen
   thresholds, and how many people and photos were used. Restart the app (run-app skill)
   so it loads the new thresholds.

## Rules
- The protocol is fixed (see the docstring of run_experiment.py): never change thresholds,
  splits or code after seeing test results to improve the numbers. Report results as they are.
- Run it once per dataset version; if asked to rerun, say why a rerun is needed.
- Report only measured numbers. Do not open, view or copy any photo. Use person codes only.
