"""Weekly class schedule, read from data/schedule.csv."""
from __future__ import annotations

import csv
from datetime import datetime

from . import config

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def load() -> list[dict]:
    try:
        with open(config.SCHEDULE_FILE, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except OSError:
        return []


def label(row: dict) -> str:
    """Session title for a class."""
    return f"{row['course']} ({row['type']}) · room {row['room']}"


def suggest(now: datetime, soon_min: int = 30) -> str | None:
    """Title of the class running now, or starting within soon_min minutes."""
    w = week(now)
    if w["current"]:
        return label(w["current"])
    here = now.weekday() * 1440 + now.hour * 60 + now.minute
    nxt = w["upcoming"]
    return label(nxt) if nxt and 0 <= nxt["from"] - here <= soon_min else None


def week(now: datetime) -> dict:
    """Classes grouped by day, each marked 'now', 'next' or ''; plus the total ECTS."""
    here = now.weekday() * 1440 + now.hour * 60 + now.minute
    rows = load()
    for r in rows:
        day = DAYS.index(r["day"]) * 1440
        (h1, m1), (h2, m2) = (map(int, r[k].split(":")) for k in ("start", "end"))
        r["from"], r["to"] = day + h1 * 60 + m1, day + h2 * 60 + m2
        r["mark"] = "now" if r["from"] <= here < r["to"] else ""
        r["label"] = label(r)
    rows.sort(key=lambda r: r["from"])
    upcoming = next((r for r in rows if r["from"] > here), rows[0] if rows else None)
    if upcoming and not upcoming["mark"]:
        upcoming["mark"] = "next"
    days = [{"name": d, "today": i == now.weekday(), "classes": [r for r in rows if r["day"] == d]}
            for i, d in enumerate(DAYS)]
    return {"days": [d for d in days if d["classes"]],
            "ects": sum({r["code"]: float(r["ects"]) for r in rows}.values()),
            "current": next((r for r in rows if r["mark"] == "now"), None), "upcoming": upcoming}
