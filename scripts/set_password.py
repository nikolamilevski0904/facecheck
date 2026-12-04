"""Set or change the admin (PROF) password. Run it in your own terminal; typing is hidden.
Usage: python scripts/set_password.py"""
from __future__ import annotations

import getpass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from facecheck import auth, config  # noqa: E402

first = getpass.getpass(f"New admin password (min {config.MIN_PASSWORD_LEN} characters): ")
if first != getpass.getpass("Repeat it: "):
    sys.exit("The passwords do not match. Nothing changed.")
try:
    auth.set_password(first)
except ValueError as e:
    sys.exit(f"{e} Nothing changed.")
print(f"Saved a password hash to {config.ADMIN_FILE}")
