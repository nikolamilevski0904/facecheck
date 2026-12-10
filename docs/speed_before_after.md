# Check-in processing speed: before / after

Date: 2026-12-10
Command: `.venv\Scripts\python.exe scripts\measure_speed.py --data "<Desktop>\FaceCheck_demo"`
Photo folder: FaceCheck_demo (10 photos, 1 person, test split)
Change measured: `facecheck/vision.py` (detector upsample 0 first, retry with 1 only if no face).
The `checkin.js` timing change (shorter prompts and countdown) is not measured by this script.

| | Photos timed | Failed (no usable face) | Median | 95th percentile | Max |
|---|---|---|---|---|---|
| Before (commit 9f32b37) | 10 | 0 | 1019 ms | 1068 ms | 1071 ms |
| After (uncommitted change) | 10 | 0 | 599 ms | 623 ms | 625 ms |

Raw output, before:
```
10 photos timed, 0 without a usable face
median 1019 ms, 95th percentile 1068 ms, max 1071 ms
```

Raw output, after:
```
10 photos timed, 0 without a usable face
median 599 ms, 95th percentile 623 ms, max 625 ms
```

## Round 2 (same day): quick detection on an 800 px copy, front photo processed once in liveness mode

Same command and folder (10 photos, 0 failed in every run). New and committed (9f32b37) code were run alternately, twice each:

| Run | Median | 95th percentile | Max |
|---|---|---|---|
| New, run 1 | 506 ms | 918 ms | 1227 ms |
| Committed, run 1 | 1049 ms | 1113 ms | 1152 ms |
| New, run 2 | 515 ms | 949 ms | 1224 ms |
| Committed, run 2 | 1009 ms | 1050 ms | 1076 ms |

The 95th percentile and max of the new code come from one photo (far_1), whose face is too small for the quick pass; it falls back to the same upsampled pass as the committed code (detection 760 ms vs about 570 ms committed). The other 9 photos: detection about 60 ms.

Accuracy, new vs committed detection on the same 10 photos: embedding cosine similarity 0.9965 to 1.0000; match score difference -0.0060 to +0.0003; all 10 still matched P01. Two-face test images built from these photos: same outcome as the committed code (2 refused as multiple_faces, 1 accepted under the existing dominant-face rule).
