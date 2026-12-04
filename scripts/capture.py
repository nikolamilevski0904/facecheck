"""Guided webcam capture for the FaceCheck photo dataset.

Usage:
  python scripts/capture.py --list-cameras
  python scripts/capture.py --camera 1 --person P01 --group enrolled --split enroll

Files go to <out>/<group>/<person>/<split>/<shot>.jpg, the layout that
scripts/run_experiment.py reads. Photos are personal data: <out> must stay
outside the project folder."""
from __future__ import annotations

import argparse
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import dlib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from facecheck import vision  # noqa: E402
from facecheck.validate import InputError, load_image_path  # noqa: E402

DEFAULT_OUT = r"C:\Users\User\Desktop\FaceCheck_data"
RESOLUTIONS = [(1920, 1080), (1280, 720)]
JPEG_QUALITY = 95
COUNTDOWN_S = 3
WINDOW = "FaceCheck capture"
DISPLAY_WIDTH = 1280
BOX_EVERY = 5                # run the preview face box on every Nth frame
BOX_DETECT_WIDTH = 480       # ... on a small copy, so the preview stays smooth

GREEN, RED, YELLOW, WHITE = (80, 220, 80), (60, 60, 255), (0, 220, 255), (255, 255, 255)


@dataclass(frozen=True)
class Shot:
    name: str
    instruction: str


ENROLL_SHOTS = [
    Shot("enroll_1", "Look at the camera"),
    Shot("enroll_2", "Turn head slightly left"),
    Shot("enroll_3", "Turn head slightly right"),
    Shot("enroll_4", "Tilt head slightly up"),
    Shot("enroll_5", "Neutral again, look at the camera"),
]

TEST_SHOTS = [
    *[Shot(f"normal_{i}", "Look at the camera, normal light") for i in range(1, 5)],
    *[Shot(f"dim_{i}", "Turn off the main light / dim the room") for i in range(1, 3)],
    *[Shot(f"angle_{i}", "Light back on. Turn head ~30 degrees") for i in range(1, 3)],
    Shot("acc_1", "Put on glasses or a hat"),
    Shot("far_1", "Step back ~2 m"),
]


# ---------- shot list / filename logic (no camera needed) ----------

def shots_for(split: str) -> list[Shot]:
    return {"enroll": ENROLL_SHOTS, "test": TEST_SHOTS}[split]


def validate_args(person: str, group: str, split: str) -> None:
    if not re.fullmatch(r"[PS](0[1-9]|[1-9][0-9])", person or ""):
        raise ValueError(f"--person must look like P01-P99 or S01-S99, got {person!r}")
    if group not in ("enrolled", "strangers"):
        raise ValueError("--group must be enrolled or strangers")
    if split not in ("enroll", "test"):
        raise ValueError("--split must be enroll or test")
    if group == "strangers" and split != "test":
        raise ValueError("strangers are never enrolled: use --split test")


def validate_out(out: str | Path) -> Path:
    p = Path(out).resolve()
    if p == ROOT or ROOT in p.parents:
        raise ValueError(f"--out must be outside the project folder (photos are personal data): {p}")
    return p


def shot_path(out: str | Path, group: str, person: str, split: str, shot: str) -> Path:
    return Path(out) / group / person / split / f"{shot}.jpg"


def warning_expected(shot: str) -> bool:
    """Hard conditions where a failed face check is a legitimate test result."""
    return shot.startswith(("dim_", "far_"))


def check_image(path: Path) -> str:
    """'ok' or the error code, using the same loader and detector as the project."""
    try:
        vision.detect_single_face(load_image_path(path))
    except InputError as e:
        return e.code
    return "ok"


def write_jpeg(path: Path, bgr: np.ndarray) -> None:
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise OSError("could not encode JPEG")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.tobytes())


class CaptureSession:
    """Walks through the shot list. A new capture is written to <out>/.pending and
    only moved into place once accepted, so a failed retake never destroys a photo.

    States: 'aim' (ready to shoot), 'exists' (file already there), 'review'
    (face check failed, waiting for a decision) and 'done'."""

    def __init__(self, out, group: str, person: str, split: str,
                 check: Callable[[Path], str] = check_image):
        validate_args(person, group, split)
        self.out, self.group, self.person, self.split = Path(out), group, person, split
        self.check = check
        self.shots = shots_for(split)
        self.results: dict[str, tuple[bool, str]] = {}     # shot -> (saved, check)
        self.written: set[str] = set()                     # saved during this run
        self.overwrite_ok: set[str] = set()
        self.pending: Path | None = None
        self.pending_code = ""
        self.message, self.colour = "", WHITE
        self._go(0)

    @property
    def shot(self) -> Shot:
        return self.shots[self.index]

    def path(self, name: str) -> Path:
        return shot_path(self.out, self.group, self.person, self.split, name)

    def _go(self, index: int) -> None:
        self.index = index
        if index >= len(self.shots):
            self.state = "done"
            return
        name = self.shot.name
        blocked = self.path(name).exists() and name not in self.written | self.overwrite_ok
        self.state = "exists" if blocked else "aim"

    def capture(self, frame: np.ndarray) -> None:
        """Save an (unmirrored) camera frame for the current shot and check it."""
        if self.state != "aim":
            return
        name = self.shot.name
        self.pending = self.out / ".pending" / f"{self.person}_{self.split}_{name}.jpg"
        write_jpeg(self.pending, frame)
        self.pending_code = self.check(self.pending)
        if self.pending_code == "ok":
            self.message, self.colour = f"{name}: OK - 1 face   (R = retake)", GREEN
            self._keep()
        else:
            self.message, self.colour = f"{name}: {self.pending_code}", RED
            self.state = "review"

    def _keep(self) -> None:
        name = self.shot.name
        final = self.path(name)
        if final.exists() and name not in self.written | self.overwrite_ok:
            self._discard()                                # appeared since we last looked
            self.state = "exists"
            return
        final.parent.mkdir(parents=True, exist_ok=True)
        os.replace(self.pending, final)
        self.pending = None
        self.written.add(name)
        self.overwrite_ok.discard(name)
        self.results[name] = (True, self.pending_code)
        self._cleanup()
        self._go(self.index + 1)

    def _discard(self) -> None:
        if self.pending is not None:
            self.pending.unlink(missing_ok=True)
            self.pending = None
        self._cleanup()

    def _cleanup(self) -> None:
        try:
            (self.out / ".pending").rmdir()
        except OSError:
            pass                                           # missing or not empty

    def _record_unsaved(self, check: str) -> None:
        if self.shot.name not in self.written:             # keep the record of an earlier save
            self.results[self.shot.name] = (False, check)

    def key(self, k: str) -> None:
        """Handle R / S / O / K, and SPACE while reviewing a failed check."""
        if self.state == "done":
            return
        if self.state == "review":
            lenient = warning_expected(self.shot.name)
            if k == "r" or (k == " " and not lenient):
                self._discard()
                self.state, self.message = "aim", ""
            elif (k == " " and lenient) or (k == "k" and not lenient):
                self.message, self.colour = f"{self.shot.name}: kept with {self.pending_code}", YELLOW
                self._keep()
            elif k == "s":
                self._record_unsaved(self.pending_code)
                self._discard()
                self.message = ""
                self._go(self.index + 1)
        elif k == "r":
            if self.index == 0:
                self.message, self.colour = "No previous shot to retake", YELLOW
            else:
                self.message = ""
                self._go(self.index - 1)
        elif k == "s":
            self._record_unsaved("skipped, existing file kept" if self.path(self.shot.name).exists()
                                 else "skipped")
            self.message = ""
            self._go(self.index + 1)
        elif k == "o" and self.state == "exists":
            self.overwrite_ok.add(self.shot.name)
            self.state, self.message = "aim", ""

    def close(self) -> None:
        """Quit: an undecided capture is thrown away."""
        if self.state == "review":
            self._record_unsaved(self.pending_code)
        self._discard()

    def summary(self) -> str:
        lines = [f"{'shot':<10} {'saved':<6} check"]
        for s in self.shots:
            saved, check = self.results.get(s.name, (False, "not taken"))
            check = "OK - 1 face" if check == "ok" else check
            lines.append(f"{s.name:<10} {'yes' if saved else 'no':<6} {check}")
        return "\n".join(lines)


# ---------- camera ----------

def read_frame(cap, timeout_s: float = 5.0) -> np.ndarray | None:
    """Next frame, waiting while a USB camera restarts after a resolution change."""
    end = time.monotonic() + timeout_s
    while True:
        ok, frame = cap.read()
        if ok and frame is not None:
            return frame
        if time.monotonic() >= end:
            return None
        time.sleep(0.05)


def set_best_resolution(cap) -> tuple[int, int] | None:
    """Try 1920x1080 then 1280x720; return the size of the frames actually delivered."""
    size = None
    for w, h in RESOLUTIONS:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        # MJPG must be set AFTER the size, or DirectShow stays on uncompressed YUY2,
        # which is about 1 fps (black preview) at 1080p over USB
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        frame = read_frame(cap)
        if frame is None:
            continue
        size = (frame.shape[1], frame.shape[0])
        if size == (w, h):
            break
    return size


def fit_width(img: np.ndarray, width: int) -> np.ndarray:
    h, w = img.shape[:2]
    return img if w == width else cv2.resize(img, (width, round(h * width / w)))


def list_cameras() -> None:
    found = 0
    for i in range(6):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        try:
            if not cap.isOpened():
                continue
            first = read_frame(cap)
            if first is None:
                print(f"Camera {i}: opens but delivers no frames (in use by another app?)")
                continue
            found += 1
            best = set_best_resolution(cap)
            best_text = f"{best[0]}x{best[1]}" if best else "unknown"
            print(f"Camera {i}: default {first.shape[1]}x{first.shape[0]}, highest {best_text}", flush=True)
            title = f"Camera {i}"
            end = time.monotonic() + 2.0
            while time.monotonic() < end:
                ok, frame = cap.read()
                if ok:
                    cv2.imshow(title, fit_width(cv2.flip(frame, 1), 960))
                cv2.waitKey(1)
            cv2.destroyAllWindows()
            cv2.waitKey(1)
        finally:
            cap.release()
    if not found:
        print("No working camera found at indices 0-5. Check the USB cable and "
              "Windows Settings > Privacy & security > Camera.")


# ---------- preview UI ----------

def put_text(img: np.ndarray, text: str, y: int, scale: float = 1.0, colour=WHITE) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (w, _), _ = cv2.getTextSize(text, font, scale, 2)
    scale *= min(1.0, (img.shape[1] - 40) / max(w, 1))     # shrink long lines to fit
    cv2.putText(img, text, (20, y), font, scale, (0, 0, 0), 6, cv2.LINE_AA)
    cv2.putText(img, text, (20, y), font, scale, colour, 2, cv2.LINE_AA)


def preview_boxes(detector, view: np.ndarray) -> list[tuple[int, int, int, int]]:
    scale = BOX_DETECT_WIDTH / view.shape[1]
    small = cv2.cvtColor(fit_width(view, BOX_DETECT_WIDTH), cv2.COLOR_BGR2RGB)
    return [(int(r.left() / scale), int(r.top() / scale), int(r.right() / scale), int(r.bottom() / scale))
            for r in detector(np.ascontiguousarray(small), 0)]


def draw_overlay(view: np.ndarray, s: CaptureSession, countdown: int | None) -> None:
    h = view.shape[0]
    put_text(view, f"{s.person} {s.split}   {s.index + 1}/{len(s.shots)}   {s.shot.name}", 45, 1.3)
    put_text(view, s.shot.instruction, 100, 1.5, YELLOW)
    if s.message:
        put_text(view, s.message, h - 70, 1.1, s.colour)
    if countdown is not None:
        cv2.putText(view, str(countdown), (view.shape[1] // 2 - 60, h // 2 + 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 6, WHITE, 12, cv2.LINE_AA)
        hint = "Hold still...   Q = quit"
    elif s.state == "exists":
        put_text(view, "exists - press O to overwrite or S to skip", h // 2, 1.2, RED)
        hint = "O = overwrite   S = skip   R = previous shot   Q = quit"
    elif s.state == "review" and warning_expected(s.shot.name):
        put_text(view, "Warning is expected for this shot", h // 2, 1.2, YELLOW)
        hint = "SPACE = keep photo   R = retake   S = discard and skip   Q = quit"
    elif s.state == "review":
        put_text(view, "Retake?", h // 2, 1.5, RED)
        hint = "SPACE/R = retake   K = keep anyway   S = discard and skip   Q = quit"
    else:
        hint = "SPACE = capture   R = retake previous   S = skip   Q = quit"
    put_text(view, hint, h - 25, 0.8)


def run_capture(camera: int, session: CaptureSession) -> int:
    cap = cv2.VideoCapture(camera, cv2.CAP_DSHOW)
    try:
        size = set_best_resolution(cap) if cap.isOpened() else None
        if size is None:
            print(f"Cannot read from camera {camera}. Run --list-cameras and close other camera apps.")
            return 1
        print(f"Camera {camera}: capturing at {size[0]}x{size[1]}")
        if size not in RESOLUTIONS:
            print("Warning: this camera did not accept 1920x1080 or 1280x720. Is it the right one?")
        print("Loading face models ...")
        vision._models()
        box_detector = dlib.get_frontal_face_detector()
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)

        deadline, boxes, still, n = None, [], None, 0
        while session.state != "done":
            frame = read_frame(cap)
            if frame is None:
                print("Camera stopped delivering frames (unplugged?).")
                break
            if deadline is not None and time.monotonic() >= deadline:
                deadline = None
                still = frame.copy()
                session.capture(frame)                     # raw frame: not mirrored, no overlay
                if session.state == "done":
                    break
            reviewing = session.state == "review"
            view = fit_width(cv2.flip(still if reviewing else frame, 1), DISPLAY_WIDTH)
            if not reviewing:
                if n % BOX_EVERY == 0:
                    boxes = preview_boxes(box_detector, view)
                for left, top, right, bottom in boxes:
                    cv2.rectangle(view, (left, top), (right, bottom), GREEN, 2)
            n += 1
            countdown = None if deadline is None else max(1, math.ceil(deadline - time.monotonic()))
            draw_overlay(view, session, countdown)
            cv2.imshow(WINDOW, view)

            code = cv2.waitKey(1) & 0xFF
            k = chr(code).lower() if code != 255 else ""
            if k == "q" or code == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if deadline is not None:
                continue                                   # only quit during the countdown
            if k == " " and session.state == "aim":
                deadline = time.monotonic() + COUNTDOWN_S
                session.message = ""
            elif k:
                session.key(k)
    except KeyboardInterrupt:
        print("Interrupted.")
    finally:
        session.close()
        cap.release()
        cv2.destroyAllWindows()
    print(f"\n{session.person} / {session.group} / {session.split}")
    print(session.summary())
    print(f"Folder: {session.path(session.shots[0].name).parent}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Guided webcam capture for FaceCheck.")
    ap.add_argument("--list-cameras", action="store_true", help="probe camera indices 0-5")
    ap.add_argument("--camera", type=int, help="camera index from --list-cameras")
    ap.add_argument("--person", help="pseudonymous ID: P01-P99 or S01-S99")
    ap.add_argument("--group", choices=["enrolled", "strangers"])
    ap.add_argument("--split", choices=["enroll", "test"])
    ap.add_argument("--out", default=DEFAULT_OUT, help="dataset folder (default: %(default)s)")
    a = ap.parse_args(argv)

    if a.list_cameras:
        list_cameras()
        return 0
    if a.camera is None or not (a.person and a.group and a.split):
        ap.error("--camera, --person, --group and --split are required (or use --list-cameras)")
    try:
        validate_args(a.person, a.group, a.split)
        out = validate_out(a.out)
    except ValueError as e:
        ap.error(str(e))
    if a.person[0] != {"enrolled": "P", "strangers": "S"}[a.group]:
        print(f"Warning: {a.person} in group '{a.group}' is unusual (P = enrolled, S = strangers).")
    return run_capture(a.camera, CaptureSession(out, a.group, a.person, a.split))


if __name__ == "__main__":
    sys.exit(main())
