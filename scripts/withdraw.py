"""Right to withdraw: remove a person's face codes, attendance and saved check-in photos.
Usage: python scripts/withdraw.py P02"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from facecheck import config, db  # noqa: E402
from facecheck.service import FaceCheck  # noqa: E402

if len(sys.argv) != 2:
    sys.exit("Usage: python scripts/withdraw.py <ID>")
fc = FaceCheck(db.connect(config.DB_PATH))
fc.withdraw(sys.argv[1], "PROF")
print(f"{sys.argv[1]} removed from the database and saved check-in photos. Restart the app,")
print("and delete this person's folders in FaceCheck_data and their entries in the two Desktop JSON files.")
