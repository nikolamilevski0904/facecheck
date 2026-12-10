# Defect log

Only defects that actually occurred are recorded here.

| # | Found by | Defect | Fix | Retest |
|---|---|---|---|---|
| F1 | `test_large_photo_is_downscaled` | Test bug, not app bug: the 4000×3000 test image was random noise, which JPEG-compresses to more than 8 MB, so validation correctly rejected it as `too_large` and the test failed. | Test now uses a smooth gradient image, which compresses like a real photo. | 43/43 tests pass |
| F2 | Figure check | Legends overlapped the top bars in the per-condition and robustness charts. | Legend moved above the plot area. | Figures re-rendered and checked |
| F3 | User: camera window black | `capture.py` requested MJPG before setting the resolution, so the USB camera stayed on uncompressed video (about 1 frame/s at 1080p, black). | MJPG is now requested after the size. | 3 runs: 1920x1080 MJPG, 25 fps, no black frames |
| F4 | Repeated camera probes | `capture.py` could silently fall back to 720p because the camera is slow to restart after a resolution change. | Wait up to 5 s for the next frame. | 5/5 runs at 1920x1080 |
| F5 | Headless browser test | Web check-in button became active before the video had real frames; a 2x2 pixel image was sent. | Button waits for a real frame size plus 1.5 s. | Browser test sent a 1920x1080 frame |
| F6 | Review during UI rewrite | HTML typed into the course name was shown unescaped. | Pages moved to auto-escaping templates. | `test_pages_render_and_escape_input` |
| F7 | Review when adding the password | The session signing key was hard-coded, so a login cookie could be forged. | Key is random and stored outside the project. | Checked by reading the code; no dedicated test |
| F8 | Review during feature freeze | The app applied default thresholds without telling the user they were never calibrated. | Every page shows "Thresholds not calibrated yet - demo only" unless the thresholds in use come from calibration; `enroll_folder.py` prints it too. | Full suite 79/79 pass; served page checked after restart |
| F9 | `test_gallery_comes_only_from_enroll_photos` (first run) | Test bug, not app bug: the placeholder path for synthetic images was one folder short, so the stub crashed. | Corrected the placeholder path. | 79/79 tests pass |
| F10 | User: app did not start | Windows reserves TCP port 5000 on this laptop ("access forbidden" on start). | `python -m facecheck.app` now uses port 5050; README updated. | App answered on 5050 |

## Reported, not reproduced (awaiting live test)

| # | Report | Investigation (2026-12-04) | Status |
|---|---|---|---|
| R1 | Liveness: turned-head photo pairs pass in only one direction; mirroring mismatch suspected | No mismatch found: only the on-screen preview is flipped; grabbed and saved frames are not (checked with a fake browser camera). New 3-D geometry tests for left and right turns passed on the first run, so no code was changed. All saved turned pairs measure the same sign (pass "left" only), expected if both were turned the same way; the direction turned is not remembered. `enroll_1`/`enroll_2` (instructed "slightly left") moved -0.060, too small to pass either way and within the spread of straight photos. | Open: live test with a real face |
| R2 | App exited with code 5 during a hands-free check-in, no error printed (2026-12-10 10:26) | Log ended after a normal face probe; no traceback, so the cause is unknown and may be the terminal that ran it. | Open: watch for a repeat |
