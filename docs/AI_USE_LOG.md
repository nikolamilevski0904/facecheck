# AI-use log

The course requires disclosure of AI use: the tool, its purpose, the prompt or action, what was accepted or changed, and how it was checked.

| Date | Tool | Purpose | What it produced | What I accepted / changed | How it was checked |
|---|---|---|---|---|---|
| 2026-12-03 | Claude (Anthropic) | Reshape the project idea so it is original, and plan the evaluation | Three-band decision design, stranger testing, LBPH baseline, calibration protocol | Kept face recognition (my idea); chose to use photos of my own volunteers | Compared against course decks (ML Foundations, Computer Vision) |
| 2026-12-03 | Claude (Anthropic) | Write the prototype code, tests and experiment scripts | All files in `facecheck/`, `scripts/`, `tests/` | *to fill in: what you changed* | 43 automated tests (`results/test_log.csv`); experiment outputs |
| 2026-12-03 | Claude (Anthropic) | Draft the weekly presentation decks | Week 1–7 slides | *to fill in* | Every number in the slides traced to `results/metrics.json` |
| 2026-12-04 | Claude (Claude Code) | Add webcam capture tool, redesigned web app, confirmation step, opt-in photo learning, admin password, schedule, liveness check, class list, export, browser enrollment, hands-free mode | `scripts/capture.py` and other new scripts, changes in `facecheck/` and `tests/`, consent form and log updates, presentation notes | *to fill in: what you changed* | 68 automated tests; headless browser checks with a fake camera; manual check-ins on my laptop |

*Before submitting: read every module, run it yourself, fill in the "accepted / changed" column honestly, and be ready to explain each decision in `DECISION_LOG.md`.*
