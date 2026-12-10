"""Central configuration. Thresholds are NOT hand-picked here: they are
selected on enrollment-session data by scripts/run_experiment.py and saved
to results/thresholds.json, which the app loads at start-up."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DB_PATH = ROOT / "facecheck.db"
THRESHOLDS_FILE = RESULTS / "thresholds.json"
# Optional {"P01": "Full Name"} map for on-screen display. Personal data: kept outside the
# project and the photo folder; the database itself only knows the codes.
NAMES_FILE = Path(os.environ.get("FACECHECK_NAMES", Path.home() / "Desktop" / "FaceCheck_names.json"))

# Input validation limits
ALLOWED_EXT = {".jpg", ".jpeg", ".png"}
MAX_BYTES = 8 * 1024 * 1024          # 8 MB
MIN_SIDE_PX = 120                    # smaller images are rejected
MIN_FACE_PX = 60                     # detected face box must be at least this wide
MAX_LONG_SIDE = 1280                 # images are downscaled to this before detection
DETECT_LONG_SIDE = 800               # quick first detection pass runs on a copy this size
MIN_MEAN_BRIGHTNESS = 25             # 0-255; darker images rejected as "too dark"

# EXPERIMENTAL, NOT EVALUATED: saving confirmed check-in photos and adding their face codes to
# profiles ("adaptive templates"). Risk: one false accept can add a stranger's face to a profile
# (template poisoning). OFF unless the environment variable FACECHECK_ADAPTIVE is exactly "1";
# even then only for codes listed in PHOTO_CONSENT_FILE, e.g. ["P01"]. While off, nothing is
# saved and face codes learned earlier are not used.
ADAPTIVE_TEMPLATES = os.environ.get("FACECHECK_ADAPTIVE") == "1"
PHOTO_CONSENT_FILE = Path(os.environ.get("FACECHECK_PHOTO_CONSENT",
                                         Path.home() / "Desktop" / "FaceCheck_photo_consent.json"))
CHECKIN_PHOTOS = Path(os.environ.get("FACECHECK_CHECKINS", Path.home() / "Desktop" / "FaceCheck_checkins"))
MAX_LEARNED = 10                     # newest check-in face codes used per person, besides enrollment

# Admin (professor) password hash and session key, written by scripts/set_password.py
ADMIN_FILE = Path(os.environ.get("FACECHECK_ADMIN", Path.home() / "Desktop" / "FaceCheck_admin.json"))
ADMIN_IDLE_MIN = 30                  # admin is signed out after this much inactivity
MIN_PASSWORD_LEN = 8

SCHEDULE_FILE = ROOT / "facecheck" / "data" / "schedule.csv"

# Check-in session
CHECKIN_WINDOW_MIN = 10              # minutes a session accepts check-ins


@dataclass
class Thresholds:
    """Decision bands on cosine similarity (higher = more similar).
    sim >= accept           -> ACCEPT (attendance recorded)
    review <= sim < accept  -> REVIEW (professor decides)
    sim < review            -> REJECT (unknown / not recognised)
    LBPH uses distance (lower = more similar), stored separately."""
    ai_accept: float = 0.93
    ai_review: float = 0.90
    lbph_accept: float = 60.0
    lbph_review: float = 80.0
    source: str = "default (not yet calibrated)"

    @property
    def calibrated(self) -> bool:
        """True only for thresholds written by run_experiment.py's calibration."""
        return str(self.source).startswith("calibrated on ")

    def save(self, path: Path = THRESHOLDS_FILE) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path = THRESHOLDS_FILE) -> "Thresholds":
        if path.exists():
            return cls(**json.loads(path.read_text()))
        return cls()
