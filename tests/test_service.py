"""Workflow tests. Face detection/embedding are replaced by stubs returning
synthetic vectors, so these tests check the workflow, not recognition quality."""
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np
import pytest

from facecheck import config, db, service
from facecheck.config import Thresholds
from facecheck.service import AccessError, FaceCheck
from facecheck.validate import InputError

PHOTO = cv2.imencode(".jpg", np.full((200, 200, 3), 128, np.uint8))[1].tobytes()


@pytest.fixture
def fc(basis, monkeypatch, tmp_path):
    people, stranger = basis
    queue = []
    monkeypatch.setattr(service.vision, "detect_single_face", lambda img: object())
    monkeypatch.setattr(service.vision, "embed", lambda img, face: queue.pop(0))
    con = db.connect(tmp_path / "t.db")
    db.add_person(con, "PROF", "professor")
    app = FaceCheck(con, Thresholds(ai_accept=0.93, ai_review=0.90))
    for pid, v in people.items():
        queue.append(v)
        app.enroll(pid, [(PHOTO, "a.jpg")], consent=True)
    app.queue, app.people, app.stranger = queue, people, stranger
    return app


def near(v, sim):
    """A unit vector with exact cosine `sim` to v."""
    rng = np.random.default_rng(7)
    r = rng.normal(size=128).astype(np.float32)
    r -= (r @ v) * v
    r /= np.linalg.norm(r)
    return (sim * v + np.sqrt(1 - sim ** 2) * r).astype(np.float32)


@pytest.mark.cat("normal")
def test_valid_checkin_recorded(fc):
    """Enrolled student with high similarity -> attendance recorded once, with audit entry."""
    sid = fc.open_session("PROF", "AI")
    fc.queue.append(near(fc.people["P01"], 0.97))
    r = fc.check_in(sid, PHOTO, "x.jpg")
    assert r.status == "recorded" and r.person_id == "P01"
    assert fc.con.execute("SELECT COUNT(*) FROM attendance").fetchone()[0] == 1
    assert fc.con.execute("SELECT COUNT(*) FROM audit_log WHERE action='checkin_face'").fetchone()[0] == 1


@pytest.mark.cat("exceptional")
def test_duplicate_checkin_not_double_counted(fc):
    """Second check-in by the same student in the same session -> 'already', still 1 record."""
    sid = fc.open_session("PROF", "AI")
    for _ in range(3):
        fc.queue.append(near(fc.people["P01"], 0.97))
    results = [fc.check_in(sid, PHOTO, "x.jpg").status for _ in range(3)]
    assert results == ["recorded", "already", "already"]
    assert fc.con.execute("SELECT COUNT(*) FROM attendance").fetchone()[0] == 1


@pytest.mark.cat("boundary")
def test_uncertain_match_goes_to_review(fc):
    """Similarity between review and accept thresholds -> review queue, NO attendance yet."""
    sid = fc.open_session("PROF", "AI")
    fc.queue.append(near(fc.people["P02"], 0.915))
    r = fc.check_in(sid, PHOTO, "x.jpg")
    assert r.status == "review"
    assert fc.con.execute("SELECT COUNT(*) FROM attendance").fetchone()[0] == 0
    assert fc.con.execute("SELECT status FROM review_item").fetchone()[0] == "pending"


@pytest.mark.cat("exceptional")
def test_stranger_rejected(fc):
    """Face not matching anyone enrolled -> rejected with a manual-route message."""
    sid = fc.open_session("PROF", "AI")
    fc.queue.append(fc.stranger)
    r = fc.check_in(sid, PHOTO, "x.jpg")
    assert r.status == "rejected" and r.code == "not_recognised"
    assert fc.con.execute("SELECT COUNT(*) FROM attendance").fetchone()[0] == 0


@pytest.mark.cat("exceptional")
def test_expired_session_rejected(fc):
    """Check-in after the 10-minute window closes is rejected ('session_closed')."""
    t0 = datetime.now(timezone.utc)
    sid = fc.open_session("PROF", "AI", minutes=10, at=t0)
    r = fc.check_in(sid, PHOTO, "x.jpg", at=t0 + timedelta(minutes=11))
    assert r.code == "session_closed"


@pytest.mark.cat("boundary")
def test_checkin_at_last_second_of_window(fc):
    """Check-in exactly at closing time is still accepted."""
    t0 = datetime.now(timezone.utc)
    sid = fc.open_session("PROF", "AI", minutes=10, at=t0)
    fc.queue.append(near(fc.people["P03"], 0.97))
    assert fc.check_in(sid, PHOTO, "x.jpg", at=t0 + timedelta(minutes=10)).status == "recorded"


@pytest.mark.cat("exceptional")
def test_unknown_session_rejected(fc):
    """A non-existent session id is rejected, not crashed."""
    assert fc.check_in(999, PHOTO, "x.jpg").code == "session_closed"


@pytest.mark.cat("invalid input")
def test_invalid_upload_rejected_in_workflow(fc):
    """Corrupt upload in a live session returns the validation reason, nothing stored."""
    sid = fc.open_session("PROF", "AI")
    r = fc.check_in(sid, b"garbage", "x.jpg")
    assert r.status == "rejected" and r.code == "unreadable"


@pytest.mark.cat("access")
def test_student_cannot_open_session(fc):
    """A student account cannot open a check-in session."""
    with pytest.raises(AccessError):
        fc.open_session("P01", "AI")


@pytest.mark.cat("access")
def test_student_sees_only_own_attendance(fc):
    """Report for a student contains only their own record; professor sees all."""
    sid = fc.open_session("PROF", "AI")
    for p in ("P01", "P02"):
        fc.queue.append(near(fc.people[p], 0.97))
        fc.check_in(sid, PHOTO, "x.jpg")
    assert [r["person_id"] for r in fc.attendance("P01", sid)] == ["P01"]
    assert len(fc.attendance("PROF", sid)) == 2


@pytest.mark.cat("oversight")
def test_professor_approves_review_with_reason(fc):
    """Professor approval of a review item creates attendance (method='review') and an audit entry."""
    sid = fc.open_session("PROF", "AI")
    fc.queue.append(near(fc.people["P02"], 0.915))
    item = fc.check_in(sid, PHOTO, "x.jpg").extra["review_id"]
    fc.decide_review("PROF", item, True, "Verified in class")
    row = fc.con.execute("SELECT person_id, method FROM attendance").fetchone()
    assert tuple(row) == ("P02", "review")
    assert fc.con.execute("SELECT COUNT(*) FROM audit_log WHERE action='review_approve'").fetchone()[0] == 1


@pytest.mark.cat("oversight")
def test_professor_can_correct_wrong_candidate(fc):
    """If the system's guess is wrong, the professor approves for the correct student."""
    sid = fc.open_session("PROF", "AI")
    fc.queue.append(near(fc.people["P02"], 0.915))
    item = fc.check_in(sid, PHOTO, "x.jpg").extra["review_id"]
    fc.decide_review("PROF", item, True, "It was P03, checked ID", person_id="P03")
    assert fc.con.execute("SELECT person_id FROM attendance").fetchone()[0] == "P03"


@pytest.mark.cat("oversight")
def test_review_requires_reason_and_professor(fc):
    """Decisions without a reason, or by a student, are refused."""
    sid = fc.open_session("PROF", "AI")
    fc.queue.append(near(fc.people["P02"], 0.915))
    item = fc.check_in(sid, PHOTO, "x.jpg").extra["review_id"]
    with pytest.raises(InputError):
        fc.decide_review("PROF", item, True, "  ")
    with pytest.raises(AccessError):
        fc.decide_review("P02", item, True, "it's me")


@pytest.mark.cat("oversight")
def test_manual_checkin_fallback(fc):
    """Manual check-in by professor works (camera failure / student opts out) and is not duplicated."""
    sid = fc.open_session("PROF", "AI")
    assert fc.manual_checkin("PROF", sid, "P03", "Phone broken") is True
    assert fc.manual_checkin("PROF", sid, "P03", "Again") is False


@pytest.mark.cat("privacy")
def test_enrollment_requires_consent(fc):
    """Enrollment without recorded consent is refused."""
    with pytest.raises(InputError) as e:
        fc.enroll("P09", [(PHOTO, "a.jpg")], consent=False)
    assert e.value.code == "no_consent"


@pytest.mark.cat("privacy")
def test_withdrawal_deletes_embeddings(fc):
    """Deleting a person removes all their embeddings (right to withdraw)."""
    db.delete_person(fc.con, "P01", "PROF")
    n = fc.con.execute("SELECT COUNT(*) FROM embedding WHERE person_id='P01'").fetchone()[0]
    assert n == 0


@pytest.mark.cat("privacy")
def test_no_raw_images_in_database(fc):
    """The database stores 128-float embeddings only (512 bytes), never image bytes."""
    sizes = {len(r[0]) for r in fc.con.execute("SELECT vector FROM embedding")}
    assert sizes == {128 * 4}


def confirmed(fc, emb, is_me=True):
    """One check-in through the 'is this you?' step."""
    sid = fc.open_session("PROF", "AI")
    fc.queue.append(emb)
    r = fc.check_in(sid, PHOTO, "x.jpg", ask_confirm=True)
    return fc.confirm_checkin(sid, r.person_id, r.score, is_me, sample=r.extra["sample"])


def saved_photos():
    return list(config.CHECKIN_PHOTOS.rglob("*.jpg"))


def learned(fc):
    return fc.con.execute("SELECT COUNT(*) FROM embedding WHERE model=?", (service.LEARNED_NAME,)).fetchone()[0]


@pytest.mark.cat("privacy")
def test_no_photo_saved_without_consent_or_after_no(fc):
    """Nothing is saved or learned without photo consent, or when the student answers 'no'."""
    assert confirmed(fc, near(fc.people["P01"], 0.97)).status == "recorded"
    config.PHOTO_CONSENT_FILE.write_text('["P01"]')
    confirmed(fc, near(fc.people["P01"], 0.97), is_me=False)
    confirmed(fc, near(fc.people["P02"], 0.97))                    # P02 is not on the list
    assert saved_photos() == [] and learned(fc) == 0


@pytest.mark.cat("normal")
def test_confirmed_checkin_saved_and_learned_with_cap(fc, monkeypatch):
    """Switched on and with consent, each confirmed check-in saves a photo; only the newest codes are used."""
    monkeypatch.setattr(config, "ADAPTIVE_TEMPLATES", True)
    monkeypatch.setattr(config, "MAX_LEARNED", 2)
    config.PHOTO_CONSENT_FILE.write_text('["P01"]')
    for _ in range(3):
        assert confirmed(fc, near(fc.people["P01"], 0.97)).extra["saved"] is True
    assert len(saved_photos()) == 3 and learned(fc) == 2


@pytest.mark.cat("boundary")
def test_profile_cannot_drift_from_enrollment(fc, monkeypatch):
    """A face accepted only thanks to learned codes, but far from enrollment, is not learned."""
    monkeypatch.setattr(config, "ADAPTIVE_TEMPLATES", True)
    config.PHOTO_CONSENT_FILE.write_text('["P01"]')
    far = near(fc.people["P01"], 0.90)
    db.add_embedding(fc.con, "P01", far, service.LEARNED_NAME)
    fc.reload()
    r = confirmed(fc, far)
    assert r.status == "recorded" and r.extra["saved"] is False and saved_photos() == []


@pytest.mark.cat("privacy")
def test_withdrawal_deletes_saved_photos(fc, monkeypatch):
    """Withdrawing removes face codes and saved check-in photos."""
    monkeypatch.setattr(config, "ADAPTIVE_TEMPLATES", True)
    config.PHOTO_CONSENT_FILE.write_text('["P01"]')
    confirmed(fc, near(fc.people["P01"], 0.97))
    fc.withdraw("P01", "PROF")
    assert saved_photos() == [] and learned(fc) == 0


@pytest.mark.cat("privacy")
def test_adaptive_templates_off_by_default(fc):
    """Even with photo consent nothing is saved, and previously learned codes are ignored."""
    config.PHOTO_CONSENT_FILE.write_text('["P01"]')
    assert confirmed(fc, near(fc.people["P01"], 0.97)).extra["saved"] is False
    assert saved_photos() == [] and learned(fc) == 0
    db.add_embedding(fc.con, "P01", fc.stranger, service.LEARNED_NAME)       # a "poisoned" profile
    fc.reload()
    sid = fc.open_session("PROF", "AI")
    fc.queue.append(fc.stranger)
    assert fc.check_in(sid, PHOTO, "x.jpg").code == "not_recognised"
