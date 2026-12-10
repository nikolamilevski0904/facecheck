"""Liveness, class list, manual check-in, export, browser enrollment, hands-free probe."""
import io
from datetime import datetime

import numpy as np
import pytest

from facecheck import auth, config, liveness, schedule, service
from facecheck.validate import InputError
from test_app import PHOTO, web  # noqa: F401
from test_service import fc, near  # noqa: F401


def face(nose_x):
    """5 landmarks of a face whose eyes are 100 px apart and nose is nose_x px off centre."""
    return np.array([(40, 100), (60, 100), (140, 100), (160, 100), (100 + nose_x, 150)], float)


@pytest.mark.cat("boundary")
def test_head_turn_rules():
    """Only a turn to the requested side passes; a flat photo turned sideways does not."""
    front, left = liveness.offset(face(0)), liveness.offset(face(14))
    assert liveness.judge(front, left, "left") is None
    assert liveness.judge(front, left, "right") is not None
    assert liveness.judge(front, liveness.offset(face(-14)), "right") is None
    assert liveness.judge(front, liveness.offset(face(5)), "left") is not None
    assert liveness.judge(left, left * 2, "left") is not None             # first photo not straight
    flat = face(3)
    squeezed = flat * np.array([0.7, 1.0])                                # flat print turned sideways
    assert liveness.judge(liveness.offset(flat), liveness.offset(squeezed), "left") is not None


@pytest.mark.cat("exceptional")
def test_liveness_session_cannot_be_skipped(fc, monkeypatch):
    """In a liveness session a single photo is refused, and a failed turn records nothing."""
    sid = fc.open_session("PROF", "AI", require_turn=True)
    assert fc.check_in(sid, PHOTO, "x.jpg").code == "liveness_required"
    monkeypatch.setattr(service.liveness, "verify_turned", lambda *a: "no turn")
    fc.queue.append(near(fc.people["P01"], 0.97))      # even a matching face is not recorded
    assert fc.check_in(sid, PHOTO, "x.jpg", turn=(PHOTO, "left")).code == "liveness_failed"
    assert fc.con.execute("SELECT COUNT(*) FROM attendance").fetchone()[0] == 0
    monkeypatch.setattr(service.liveness, "verify_turned", lambda *a: None)
    fc.queue.append(near(fc.people["P01"], 0.97))
    assert fc.check_in(sid, PHOTO, "x.jpg", turn=(PHOTO, "left")).status == "recorded"


@pytest.mark.cat("oversight")
def test_roster_manual_close(fc):
    """Opted-out students can be added and marked present; a closed session takes no face check-ins."""
    fc.add_student("PROF", "P09")
    sid = fc.open_session("PROF", "AI")
    assert fc.manual_checkin("PROF", sid, "P09", "opted out")
    rows = {r["person_id"]: r for r in fc.roster("PROF", sid)}
    assert rows["P09"]["method"] == "manual" and not rows["P09"]["has_face"] and rows["P01"]["method"] is None
    for pid in ("P55", "PROF"):
        with pytest.raises(InputError):
            fc.manual_checkin("PROF", sid, pid, "x")
    fc.close_session("PROF", sid)
    assert fc.check_in(sid, PHOTO, "x.jpg").code == "session_closed"
    with pytest.raises(service.AccessError):
        fc.roster("P01", sid)


@pytest.mark.cat("boundary")
def test_review_queue_not_flooded(fc):
    """Repeated uncertain attempts keep a single pending review item."""
    sid = fc.open_session("PROF", "AI")
    for _ in range(3):
        fc.queue.append(near(fc.people["P02"], 0.915))
        assert fc.check_in(sid, PHOTO, "x.jpg").status == "review"
    assert fc.con.execute("SELECT COUNT(*) FROM review_item").fetchone()[0] == 1


@pytest.mark.cat("privacy")
def test_enrollment_is_all_or_nothing(fc):
    """One bad photo means nothing is stored for the new student."""
    fc.queue.append(fc.stranger)
    with pytest.raises(InputError):
        fc.enroll("P07", [(PHOTO, "a.jpg"), (b"junk", "b.jpg")], consent=True)
    assert fc.con.execute("SELECT COUNT(*) FROM person WHERE id='P07'").fetchone()[0] == 0


def login(client):
    auth.set_password("test-password-1")
    client.post("/login", data={"user": "PROF", "password": "test-password-1"})


def photos(n):
    return [(io.BytesIO(PHOTO), f"{i}.jpg") for i in range(n)]


@pytest.mark.cat("access")
def test_admin_pages_and_export(web):
    """Class list, students and export are admin only; the CSV neutralises formulas."""
    webapp, client, _, _, _ = web
    urls = ("/students", "/class/1", "/class/1/attendance.csv")
    assert [client.get(u).status_code for u in urls] == [403, 403, 403]
    assert client.post("/students/enroll", data={}).status_code == 403
    login(client)
    config.NAMES_FILE.write_text('{"P01": "=HYPERLINK(1)"}')
    assert [client.get(u).status_code for u in urls] == [200, 200, 200]
    text = client.get("/class/1/attendance.csv").get_data(as_text=True)
    assert "'=HYPERLINK(1)" in text and "absent" in text
    client.post("/class/1/manual", data={"person": "P01", "reason": "camera"})
    assert "present" in client.get("/class/1/attendance.csv").get_data(as_text=True)
    client.post("/class/1/close")
    assert webapp.con.execute("SELECT status FROM session").fetchone()[0] == "closed"


@pytest.mark.cat("privacy")
def test_browser_enrollment(web):
    """Needs all photos and consent; the name is saved only with agreement; no photo is written."""
    _, client, _, _, _ = web
    login(client)

    def enroll(n, **fields):
        data = {"person": "P02", "name": "Sam", "photos": photos(n), **fields}
        return client.post("/students/enroll", data=data).get_json()

    assert not enroll(5)["ok"] and not enroll(4, consent="on")["ok"]
    assert enroll(5, consent="on")["ok"] and not config.NAMES_FILE.exists()
    assert enroll(5, consent="on", name_ok="on")["ok"] and "Sam" in config.NAMES_FILE.read_text()
    assert not config.CHECKIN_PHOTOS.exists()


@pytest.mark.cat("privacy")
def test_probe_writes_nothing(web):
    """The hands-free probe only says whether a face is there."""
    webapp, client, _, _, _ = web
    before = webapp.con.total_changes
    r = client.post("/checkin/1/probe", data={"photo": photos(1)[0]}).get_json()
    assert r == {"face": True} and webapp.con.total_changes == before


@pytest.mark.cat("access")
def test_challenge_is_single_use(web, monkeypatch):
    """A liveness challenge from the server works once; a made-up one is ignored."""
    webapp, client, _, _, _ = web
    monkeypatch.setattr(service.liveness, "verify_turned", lambda *a: None)
    sid = webapp.fc.open_session("PROF", "AI", require_turn=True)
    key = client.post(f"/checkin/{sid}/challenge").get_json()["challenge"]

    def send(k):
        data = {"photo": photos(1)[0], "turn": photos(1)[0], "challenge": k}
        return client.post(f"/checkin/{sid}", data=data).get_json()

    assert send("made-up")["code"] == "liveness_required"
    assert send(key)["status"] == "confirm"
    assert send(key)["code"] == "liveness_required"


@pytest.mark.cat("normal")
def test_session_suggested_from_schedule():
    """The running class, or one starting within 30 minutes, is suggested."""
    assert schedule.suggest(datetime(2026, 12, 3, 9, 15)).startswith("Introduction to Artificial Intelligence (Lecture)")
    assert schedule.suggest(datetime(2026, 12, 7, 9, 40)).startswith("Mobile")
    assert schedule.suggest(datetime(2026, 12, 4, 18, 0)) is None
