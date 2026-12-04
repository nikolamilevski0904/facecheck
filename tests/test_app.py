"""Web UI: the 'is this you?' step. Recognition is stubbed with synthetic vectors."""
import importlib
import io
import json
import sys
from datetime import datetime

import cv2
import numpy as np
import pytest

from facecheck import auth, config, db, schedule, service
from facecheck.config import Thresholds

PHOTO = cv2.imencode(".jpg", np.full((200, 200, 3), 128, np.uint8))[1].tobytes()


@pytest.fixture
def web(basis, monkeypatch, tmp_path):
    people, _ = basis
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "web.db")       # never the real database
    monkeypatch.setattr(config, "NAMES_FILE", tmp_path / "names.json")
    monkeypatch.setattr(service.vision, "detect_single_face", lambda img: object())
    monkeypatch.setattr(service.vision, "embed", lambda img, face: people["P01"])
    sys.modules.pop("facecheck.app", None)
    webapp = importlib.import_module("facecheck.app")
    db.add_person(webapp.con, "PROF", "professor")
    db.add_person(webapp.con, "P01", "student")
    db.add_embedding(webapp.con, "P01", people["P01"], "synthetic")
    webapp.fc.th = Thresholds(ai_accept=0.93, ai_review=0.90)
    webapp.fc.reload()
    sid = webapp.fc.open_session("PROF", "AI")
    client = webapp.app.test_client()

    def shoot():
        return client.post(f"/checkin/{sid}", data={"photo": (io.BytesIO(PHOTO), "camera.jpg")}).get_json()

    def answer(token, is_me, session_id=sid):
        return client.post(f"/checkin/{session_id}/confirm", json={"token": token, "is_me": is_me}).get_json()

    def count():
        return webapp.con.execute("SELECT COUNT(*) FROM attendance").fetchone()[0]

    yield webapp, client, shoot, answer, count
    webapp.con.close()
    sys.modules.pop("facecheck.app", None)


@pytest.mark.cat("oversight")
def test_recorded_only_after_yes(web):
    """A recognised face is shown by name and recorded only after 'yes'; the token works once."""
    _, _, shoot, answer, count = web
    config.NAMES_FILE.write_text(json.dumps({"P01": "Alex Sample"}), encoding="utf-8")
    r = shoot()
    assert r["status"] == "confirm" and r["name"] == "Alex Sample" and count() == 0
    assert answer(r["token"], True)["status"] == "recorded" and count() == 1
    assert answer(r["token"], True)["code"] == "expired"
    assert shoot()["status"] == "already"


@pytest.mark.cat("oversight")
def test_no_records_nothing_and_is_audited(web):
    """Answering 'no' records no attendance, leaves an audit entry; without a names file the code shows."""
    webapp, _, shoot, answer, count = web
    r = shoot()
    assert r["name"] == "P01"
    assert answer(r["token"], False)["code"] == "identity_denied" and count() == 0
    assert webapp.con.execute("SELECT COUNT(*) FROM audit_log WHERE action='identity_denied'").fetchone()[0] == 1


@pytest.mark.cat("access")
def test_confirmation_cannot_be_forged_or_reused_late(web):
    """Unknown, wrong-session and expired tokens record nothing."""
    webapp, _, shoot, answer, count = web
    assert answer("made-up", True)["code"] == "expired"
    assert answer(shoot()["token"], True, session_id=999)["code"] == "expired"
    token = shoot()["token"]
    sid, pid, score, _, sample = webapp.pending[token]
    webapp.pending[token] = (sid, pid, score, 0.0, sample)
    assert answer(token, True)["code"] == "expired" and count() == 0


@pytest.mark.cat("access")
def test_pages_render_and_escape_input(web):
    """All pages render; a course name containing HTML is shown as text; students cannot review."""
    _, client, _, _, _ = web
    assert client.get("/review").status_code == 403
    auth.set_password("test-password-1")
    client.post("/login", data={"user": "PROF", "password": "test-password-1"})
    client.post("/session", data={"course": "<script>x</script>"})
    for url in ("/", "/login", "/checkin/1", "/report/1", "/review"):
        assert client.get(url).status_code == 200, url
    home = client.get("/").get_data(as_text=True)
    assert "<script>x" not in home and "&lt;script&gt;x" in home
    client.post("/login", data={"user": "P01"})
    assert client.post("/session", data={"course": "AI"}).status_code == 403


@pytest.mark.cat("access")
def test_admin_needs_password(web):
    """No password set, no password or a wrong one never signs in; only a hash is stored."""
    _, client, _, _, _ = web
    assert client.post("/login", data={"user": "PROF", "password": ""}).status_code == 403
    auth.set_password("test-password-1")
    assert "test-password-1" not in config.ADMIN_FILE.read_text()
    for data in ({"user": "PROF"}, {"user": "PROF", "password": "wrong-password"}):
        assert client.post("/login", data=data).status_code == 403
    assert client.post("/session", data={"course": "AI"}).status_code == 403
    assert client.get("/review").status_code == 403
    assert client.post("/login", data={"user": "PROF", "password": "test-password-1"}).status_code == 302
    assert client.get("/review").status_code == 200
    client.post("/logout")
    assert client.get("/review").status_code == 403


@pytest.mark.cat("access")
def test_admin_lock_and_idle_timeout(web):
    """Repeated wrong passwords lock sign-in briefly; an idle admin is signed out."""
    webapp, client, _, _, _ = web
    auth.set_password("test-password-1")
    good = {"user": "PROF", "password": "test-password-1"}
    for _ in range(auth.MAX_TRIES):
        client.post("/login", data={"user": "PROF", "password": "nope"})
    assert client.post("/login", data=good).status_code == 403
    webapp.gate.locked_until = 0
    assert client.post("/login", data=good).status_code == 302
    with client.session_transaction() as s:
        s["seen"] -= config.ADMIN_IDLE_MIN * 60 + 1
    assert client.get("/review").status_code == 403


@pytest.mark.cat("normal")
def test_schedule_marks_current_and_next_class():
    """The timetable highlights the running class, otherwise the next one, wrapping over the weekend."""
    at = schedule.week(datetime(2026, 12, 3, 10, 30))          # Thursday
    assert at["current"]["code"] == "ECS-609" and at["current"]["type"] == "Practice"
    after = schedule.week(datetime(2026, 12, 4, 15, 0))        # Friday afternoon
    assert after["current"] is None and after["upcoming"]["day"] == "Monday"
    assert after["ects"] == 30 and [d["name"] for d in after["days"] if d["today"]] == ["Friday"]
