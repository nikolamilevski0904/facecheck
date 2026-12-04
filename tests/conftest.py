"""Writes results/test_log.csv (test id, category, what it checks, result, ms) after every run."""
from __future__ import annotations

import csv
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_rows: list[dict] = []


def pytest_runtest_logreport(report):
    if report.when == "call" or (report.when == "setup" and report.outcome != "passed"):
        item_doc = getattr(report, "_doc", "")
        _rows.append({"test": report.nodeid.split("::")[-1],
                      "file": report.nodeid.split("::")[0].split("/")[-1],
                      "checks": item_doc,
                      "category": getattr(report, "_cat", ""),
                      "result": report.outcome.upper(),
                      "ms": round(report.duration * 1000, 1)})


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    rep._doc = (item.function.__doc__ or "").strip().replace("\n", " ")
    m = item.get_closest_marker("cat")
    rep._cat = m.args[0] if m else ""


def pytest_configure(config):
    config.addinivalue_line("markers", "cat(name): test category for the test log")


def pytest_sessionfinish(session, exitstatus):
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    with open(out / "test_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run_utc", "file", "test", "category", "checks", "result", "ms"])
        w.writeheader()
        ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for r in _rows:
            w.writerow({"run_utc": ts, **r})


@pytest.fixture(autouse=True)
def no_real_personal_files(monkeypatch, tmp_path):
    """Tests must never read, write or delete the real names, consent list or saved photos."""
    from facecheck import config
    monkeypatch.setattr(config, "NAMES_FILE", tmp_path / "names.json")
    monkeypatch.setattr(config, "PHOTO_CONSENT_FILE", tmp_path / "photo_consent.json")
    monkeypatch.setattr(config, "CHECKIN_PHOTOS", tmp_path / "checkins")
    monkeypatch.setattr(config, "ADMIN_FILE", tmp_path / "admin.json")
    monkeypatch.setattr(config, "ADAPTIVE_TEMPLATES", False)


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


@pytest.fixture
def basis():
    """Orthogonal synthetic 'embeddings' for 3 people (no real faces needed)."""
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.normal(size=(128, 128)))
    return {f"P0{i+1}": unit(q[:, i]) for i in range(3)}, unit(q[:, 10])
