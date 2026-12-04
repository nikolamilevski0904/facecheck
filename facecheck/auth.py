"""Admin password. Only a salted hash is stored, in a file outside the project.
With no file there is no default password: admin sign-in is simply refused."""
from __future__ import annotations

import json
import secrets
import time

from werkzeug.security import check_password_hash, generate_password_hash

from . import config

MAX_TRIES, LOCK_S = 5, 60


def _read() -> dict:
    try:
        data = json.loads(config.ADMIN_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def is_configured() -> bool:
    return bool(_read().get("password_hash"))


def set_password(password: str) -> None:
    if len(password) < config.MIN_PASSWORD_LEN:
        raise ValueError(f"Use at least {config.MIN_PASSWORD_LEN} characters.")
    config.ADMIN_FILE.write_text(json.dumps(
        {"password_hash": generate_password_hash(password), "secret_key": secrets.token_hex(32)}),
        encoding="utf-8")


def secret_key() -> str:
    """Key that signs login cookies. Random if no password has been set yet."""
    return _read().get("secret_key") or secrets.token_hex(32)


class Gate:
    """Password check with a short lock after repeated failures."""

    def __init__(self):
        self.failures, self.locked_until = 0, 0.0

    def check(self, password: str) -> str | None:
        """None if the password is right, otherwise the reason it was refused."""
        if not is_configured():
            return "No admin password is set yet. Run: python scripts/set_password.py"
        if time.monotonic() < self.locked_until:
            return "Too many wrong passwords. Wait a minute and try again."
        if check_password_hash(_read()["password_hash"], password):
            self.failures = 0
            return None
        self.failures += 1
        if self.failures >= MAX_TRIES:
            self.failures, self.locked_until = 0, time.monotonic() + LOCK_S
        return "Wrong password."
