"""Check-in workflow: session -> validated image -> face -> embedding ->
three-band decision -> attendance record or professor review queue."""
from __future__ import annotations

import json
import re
import shutil
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np

from . import config, db, liveness
from .config import Thresholds
from .recognizers import ACCEPT, REVIEW, EmbeddingRecognizer
from .validate import InputError, load_image_bytes
from . import vision

MODEL_NAME = "dlib_face_recognition_resnet_model_v1"
LEARNED_NAME = MODEL_NAME + "+checkin"       # marks face codes added from confirmed check-ins


def may_save_photos(pid: str) -> bool:
    if not config.ADAPTIVE_TEMPLATES:
        return False
    try:
        allowed = json.loads(config.PHOTO_CONSENT_FILE.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return False                         # no consent list: nothing is ever saved
    return isinstance(allowed, list) and pid in allowed


class AccessError(PermissionError):
    pass


@dataclass
class CheckInResult:
    status: str               # recorded | already | confirm | review | rejected | error
    message: str
    person_id: str | None = None
    score: float | None = None
    code: str | None = None
    ms: float = 0.0
    extra: dict = field(default_factory=dict)


class FaceCheck:
    def __init__(self, con: sqlite3.Connection, thresholds: Thresholds | None = None):
        self.con = con
        self.th = thresholds or Thresholds.load()
        self.rec: EmbeddingRecognizer | None = None
        self.reload()

    # ---------- enrollment ----------
    def reload(self) -> None:
        embs = db.load_embeddings(self.con, exclude_model=None if config.ADAPTIVE_TEMPLATES else LEARNED_NAME)
        self.rec = EmbeddingRecognizer().fit(embs) if embs else None

    def enroll(self, pid: str, images: list[tuple[bytes, str]], consent: bool) -> int:
        if not consent:
            raise InputError("no_consent", "Enrollment requires signed consent.")
        row = self.con.execute("SELECT role FROM person WHERE id=?", (pid,)).fetchone()
        if row is not None and row["role"] != "student":
            raise InputError("bad_id", "Only students can be enrolled.")
        vectors = []                                   # check every photo before storing anything
        for data, name in images:
            img = load_image_bytes(data, name)
            vectors.append(vision.embed(img, vision.detect_single_face(img)))
        if row is None:
            db.add_person(self.con, pid, "student", consent=True)
        else:                                          # e.g. added earlier for manual check-in only
            self.con.execute("UPDATE person SET consent=1 WHERE id=?", (pid,))
        for v in vectors:
            db.add_embedding(self.con, pid, v, MODEL_NAME)
        db.audit(self.con, "system", "enroll", f"{pid} images={len(vectors)}")
        self.con.commit()
        self.reload()
        return len(vectors)

    def add_student(self, actor: str, pid: str) -> None:
        """A student without face data (opted out, or not yet enrolled): manual check-in only."""
        self._require_professor(actor)
        if not re.fullmatch(r"P(0[1-9]|[1-9][0-9])", pid):
            raise InputError("bad_id", "Student codes look like P01 to P99.")
        if self.con.execute("SELECT 1 FROM person WHERE id=?", (pid,)).fetchone():
            raise InputError("exists", f"{pid} already exists.")
        db.add_person(self.con, pid, "student", consent=False)

    # ---------- sessions ----------
    def _require_professor(self, actor: str) -> None:
        r = self.con.execute("SELECT role FROM person WHERE id=?", (actor,)).fetchone()
        if r is None or r["role"] != "professor":
            raise AccessError("Only a professor can do this.")

    def open_session(self, actor: str, course: str, minutes: int = config.CHECKIN_WINDOW_MIN,
                     at: datetime | None = None, require_turn: bool = False) -> int:
        self._require_professor(actor)
        t0 = at or datetime.now(timezone.utc)
        cur = self.con.execute(
            "INSERT INTO session(course, opened_by, opened_at, closes_at, status) VALUES (?,?,?,?, 'open')",
            (course, actor, t0.isoformat(), (t0 + timedelta(minutes=minutes)).isoformat()))
        if require_turn:
            self.con.execute("INSERT INTO session_liveness(session_id) VALUES (?)", (cur.lastrowid,))
        db.audit(self.con, actor, "open_session", f"id={cur.lastrowid} course={course} liveness={int(require_turn)}")
        self.con.commit()
        return int(cur.lastrowid)

    def _session_open(self, sid: int, at: datetime | None) -> bool:
        r = self.con.execute("SELECT status, closes_at FROM session WHERE id=?", (sid,)).fetchone()
        if r is None or r["status"] != "open":
            return False
        t = at or datetime.now(timezone.utc)
        return t <= datetime.fromisoformat(r["closes_at"])

    def needs_turn(self, sid: int) -> bool:
        return self.con.execute("SELECT 1 FROM session_liveness WHERE session_id=?", (sid,)).fetchone() is not None

    def close_session(self, actor: str, sid: int) -> None:
        self._require_professor(actor)
        self.con.execute("UPDATE session SET status='closed' WHERE id=?", (sid,))
        db.audit(self.con, actor, "close_session", f"id={sid}")
        self.con.commit()

    def roster(self, actor: str, sid: int) -> list[dict]:
        """Every student, present or absent, for one session."""
        self._require_professor(actor)
        return [dict(r) for r in self.con.execute(
            """SELECT p.id AS person_id, p.consent, a.method, a.score, a.created_at,
                      EXISTS(SELECT 1 FROM embedding e WHERE e.person_id=p.id) AS has_face
               FROM person p LEFT JOIN attendance a ON a.person_id=p.id AND a.session_id=?
               WHERE p.role='student' ORDER BY p.id""", (sid,))]

    # ---------- check-in ----------
    def check_in(self, sid: int, data: bytes, filename: str, at: datetime | None = None,
                 ask_confirm: bool = False, turn: tuple[bytes, str] | None = None) -> CheckInResult:
        """With ask_confirm, an accepted match is NOT recorded yet: the result has status
        'confirm' and the caller records it with confirm_checkin()."""
        t0 = time.perf_counter()
        res = self._check_in(sid, data, filename, at, ask_confirm, turn)
        res.ms = (time.perf_counter() - t0) * 1000
        return res

    def _check_in(self, sid, data, filename, at, ask_confirm, turn) -> CheckInResult:
        if not self._session_open(sid, at):
            return CheckInResult("rejected", "This check-in session is closed or does not exist.", code="session_closed")
        if self.rec is None:
            return CheckInResult("error", "No students enrolled yet.", code="no_gallery")
        live = self.needs_turn(sid)
        if live and turn is None:
            return CheckInResult("rejected", "This session needs the live head-turn check. Use the camera.",
                                 code="liveness_required")
        try:
            img = load_image_bytes(data, filename)
            face = vision.detect_single_face(img)
        except InputError as e:
            if live:
                return self._liveness_failed(sid, turn[1], e.message)
            return CheckInResult("rejected", e.message, code=e.code)
        emb = vision.embed(img, face)
        if live:                                 # the front photo is processed once, for both checks
            why = liveness.verify_turned(face, emb, turn[0], turn[1], self.th.ai_review)
            if why:
                return self._liveness_failed(sid, turn[1], why)
        m = self.rec.match(emb, self.th.ai_accept, self.th.ai_review)
        if m.decision == ACCEPT:
            if ask_confirm and not self._attended(sid, m.person_id):
                return CheckInResult("confirm", "Please confirm your identity.", m.person_id, m.score,
                                     extra={"sample": (data, emb)})
            return self._record_face(sid, m.person_id, m.score)
        if m.decision == REVIEW:
            waiting = self.con.execute("SELECT id FROM review_item WHERE session_id=? AND candidate=? "
                                       "AND status='pending'", (sid, m.person_id)).fetchone()
            if waiting:                          # repeated attempts must not flood the queue
                return CheckInResult("review", "Not sure it's you. The professor will confirm in class.",
                                     None, m.score, code="review", extra={"review_id": waiting["id"]})
            cur = self.con.execute(
                "INSERT INTO review_item(session_id, candidate, score, status, created_at) VALUES (?,?,?, 'pending', ?)",
                (sid, m.person_id, m.score, db.now()))
            db.audit(self.con, "system", "to_review", f"item={cur.lastrowid} cand={m.person_id} sim={m.score:.3f}")
            self.con.commit()
            return CheckInResult("review", "Not sure it's you. The professor will confirm in class.",
                                 None, m.score, code="review", extra={"review_id": cur.lastrowid})
        return CheckInResult("rejected", "Face not recognised. Ask the professor for manual check-in.",
                             None, m.score, code="not_recognised")

    def _liveness_failed(self, sid: int, asked: str, why: str) -> CheckInResult:
        db.audit(self.con, "system", "liveness_failed", f"s={sid} asked={asked}")
        self.con.commit()
        return CheckInResult("rejected", why, code="liveness_failed")

    def _attended(self, sid: int, pid: str) -> bool:
        return self.con.execute("SELECT 1 FROM attendance WHERE session_id=? AND person_id=?",
                                (sid, pid)).fetchone() is not None

    def _record_face(self, sid: int, pid: str, score: float) -> CheckInResult:
        try:
            self.con.execute(
                "INSERT INTO attendance(person_id, session_id, method, score, created_at) VALUES (?,?,?,?,?)",
                (pid, sid, "face", score, db.now()))
        except sqlite3.IntegrityError:
            return CheckInResult("already", "You are already checked in for this session.",
                                 pid, score, code="duplicate")
        db.audit(self.con, "system", "checkin_face", f"{pid} s={sid} sim={score:.3f}")
        self.con.commit()
        return CheckInResult("recorded", f"Attendance recorded for {pid}.", pid, score)

    def confirm_checkin(self, sid: int, pid: str, score: float, is_me: bool,
                        sample: tuple[bytes, np.ndarray] | None = None) -> CheckInResult:
        """The student's answer to 'is this you?'. pid, score and sample must come from
        check_in(), never from the client."""
        if is_me:
            res = self._record_face(sid, pid, score)
            if res.status == "recorded" and sample is not None:
                res.extra["saved"] = self._learn(sid, pid, *sample)
            return res
        db.audit(self.con, "system", "identity_denied", f"{pid} s={sid} sim={score:.3f}")
        self.con.commit()
        return CheckInResult("rejected", "Nothing was recorded. Try again, or ask the professor "
                             "for manual check-in.", code="identity_denied")

    # ---------- learning from confirmed check-ins ----------
    def _learn(self, sid: int, pid: str, data: bytes, emb: np.ndarray) -> bool:
        """Save the photo and add its face code. Only with photo consent, and only if the face
        also matches the ORIGINAL enrollment, so the profile cannot drift step by step."""
        if not may_save_photos(pid):
            return False
        rows = self.con.execute("SELECT vector FROM embedding WHERE person_id=? AND model=?",
                                (pid, MODEL_NAME)).fetchall()
        if not rows:
            return False
        anchor = np.mean([np.frombuffer(r["vector"], dtype=np.float32) for r in rows], axis=0)
        if float(emb @ (anchor / np.linalg.norm(anchor))) < self.th.ai_accept:
            return False
        ext = ".png" if data.startswith(b"\x89PNG") else ".jpg"
        folder = config.CHECKIN_PHOTOS / pid
        try:
            folder.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            with open(folder / f"{stamp}_s{sid}{ext}", "xb") as out:       # never overwrites
                out.write(data)
        except OSError as e:                          # attendance is already recorded; report only
            db.audit(self.con, "system", "photo_save_failed", f"{pid} s={sid} {type(e).__name__}")
            self.con.commit()
            return False
        db.add_embedding(self.con, pid, emb, LEARNED_NAME)
        self.con.execute(
            "DELETE FROM embedding WHERE person_id=? AND model=? AND id NOT IN "
            "(SELECT id FROM embedding WHERE person_id=? AND model=? ORDER BY id DESC LIMIT ?)",
            (pid, LEARNED_NAME, pid, LEARNED_NAME, config.MAX_LEARNED))
        db.audit(self.con, "system", "learned_from_checkin", f"{pid} s={sid}")
        self.con.commit()
        self.reload()
        return True

    def withdraw(self, pid: str, actor: str) -> None:
        """Right to withdraw: removes the person, their face codes and saved check-in photos."""
        db.delete_person(self.con, pid, actor)
        folder = config.CHECKIN_PHOTOS / pid
        if folder.exists():
            shutil.rmtree(folder)
        self.reload()

    # ---------- human oversight ----------
    def decide_review(self, actor: str, item_id: int, approve: bool, reason: str,
                      person_id: str | None = None) -> None:
        self._require_professor(actor)
        if not reason.strip():
            raise InputError("no_reason", "A reason is required.")
        it = self.con.execute("SELECT * FROM review_item WHERE id=?", (item_id,)).fetchone()
        if it is None or it["status"] != "pending":
            raise InputError("bad_item", "Review item not found or already decided.")
        pid = person_id or it["candidate"]
        self.con.execute("UPDATE review_item SET status=?, decided_by=?, reason=? WHERE id=?",
                         ("approved" if approve else "rejected", actor, reason, item_id))
        if approve:
            self.con.execute(
                "INSERT OR IGNORE INTO attendance(person_id, session_id, method, score, created_at) VALUES (?,?,?,?,?)",
                (pid, it["session_id"], "review", it["score"], db.now()))
        db.audit(self.con, actor, "review_" + ("approve" if approve else "reject"),
                 f"item={item_id} person={pid} reason={reason}")
        self.con.commit()

    def manual_checkin(self, actor: str, sid: int, pid: str, reason: str) -> bool:
        """Fallback when the camera fails or the student refuses face check-in."""
        self._require_professor(actor)
        if not reason.strip():
            raise InputError("no_reason", "A reason is required.")
        if not self.con.execute("SELECT 1 FROM person WHERE id=? AND role='student'", (pid,)).fetchone():
            raise InputError("bad_id", "Unknown student.")
        if not self.con.execute("SELECT 1 FROM session WHERE id=?", (sid,)).fetchone():
            raise InputError("bad_session", "Unknown session.")
        cur = self.con.execute(
            "INSERT OR IGNORE INTO attendance(person_id, session_id, method, score, created_at) VALUES (?,?,?,NULL,?)",
            (pid, sid, "manual", db.now()))
        db.audit(self.con, actor, "manual_checkin", f"{pid} s={sid} reason={reason}")
        self.con.commit()
        return cur.rowcount == 1

    def attendance(self, actor: str, sid: int) -> list[dict]:
        r = self.con.execute("SELECT role FROM person WHERE id=?", (actor,)).fetchone()
        if r is None:
            raise AccessError("Unknown user.")
        q = "SELECT person_id, method, score, created_at FROM attendance WHERE session_id=?"
        args: tuple = (sid,)
        if r["role"] == "student":                     # students see only their own record
            q += " AND person_id=?"
            args = (sid, actor)
        return [dict(x) for x in self.con.execute(q, args)]
