# Presentation notes

## Demo script (about 3 minutes)
1. Sign in as `PROF`. Show the schedule and open a session with the liveness check on.
2. Check in: look straight, turn when asked, answer **Yes**. Point at the similarity bar.
3. Hold up a photo of yourself. Expected: the head-turn check fails. Rehearse this first; it has not been tested with a real print or phone screen.
4. Open a session **without** the liveness check and repeat step 3. The photo may be accepted. This is why the check exists.
5. Show the class list, mark an opted-out student present with a reason, export the CSV.

## The three bands
| Similarity | Decision | Who decides |
|---|---|---|
| at or above the accept threshold | Accept, after "Is this you?" | Student confirms |
| between review and accept | Review | Professor, in person |
| below the review threshold | Reject | Manual check-in route |

Thresholds in the app are defaults (0.93 / 0.90) until `run_experiment.py` calibrates them.

## What liveness does not stop
Video replay, swapping in a second photo of the turned head, bending a print, 3-D masks.

## Speed
Processing one saved 1080p photo (load, detect, embed, match) on this laptop, 2026-12-04:
median about 1.0 s over 10 photos with 1 person enrolled. An earlier run under other load measured 2.3 s.
The liveness check adds the head-turn prompt (about 4 s) and a second photo to process.
Re-measure with `python scripts/measure_speed.py --data <folder>`.

## Fairness and conditions (fill in only from `results/metrics.json`)
| Condition | Photos (n) | Rank-1, AI | Rank-1, LBPH | Auto check-in, AI |
|---|---|---|---|---|
| normal | | | | |
| dim | | | | |
| angle | | | | |
| glasses or hat | | | | |
| far | | | | |

Say plainly: the sample is small, so this cannot show fairness across demographic groups.

## Still to do before presenting
- Signed consent forms, then at least 3 enrolled people and some strangers.
- `python scripts/run_experiment.py --data <FaceCheck_data>`
- Replace the demo admin password.
