"""Enroll every person in <data>/enrolled/<ID>/enroll into the demo database.
Usage: python scripts/enroll_folder.py --data /path/to/FaceCheck_data [--reset]
Assumes signed consent is on file for every folder you include."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from facecheck import config, db  # noqa: E402
from facecheck.service import FaceCheck  # noqa: E402
from facecheck.validate import InputError  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--reset", action="store_true")
a = ap.parse_args()
if a.reset and config.DB_PATH.exists():
    config.DB_PATH.unlink()
con = db.connect(config.DB_PATH)
if con.execute("SELECT 1 FROM person WHERE id='PROF'").fetchone() is None:
    db.add_person(con, "PROF", "professor")
fc = FaceCheck(con)
for pdir in sorted((Path(a.data) / "enrolled").iterdir()):
    files = sorted(f for f in (pdir / "enroll").glob("*") if f.suffix.lower() in config.ALLOWED_EXT)
    ok = 0
    for f in files:
        try:
            ok += fc.enroll(pdir.name, [(f.read_bytes(), f.name)], consent=True)
        except InputError as e:
            print(f"  skip {pdir.name}/{f.name}: {e.code}")
    print(f"{pdir.name}: {ok}/{len(files)} photos enrolled")
print("thresholds in use:", fc.th)
if not fc.th.calibrated:
    print("Thresholds not calibrated yet - demo only")
