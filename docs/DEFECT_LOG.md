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
