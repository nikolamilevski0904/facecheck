"""Flask demo UI.
Run:  python -m facecheck.app   then open http://127.0.0.1:5000
Demo login is a simple user picker (prototype only, no passwords)."""
from __future__ import annotations

import csv
import io
import json
import re
import secrets
import threading
import time
from datetime import datetime, timezone
from functools import wraps

from flask import Flask, Response, jsonify, redirect, render_template, request, session, url_for

from . import auth, config, db, liveness, schedule, vision
from .service import AccessError, CheckInResult, FaceCheck, may_save_photos
from .validate import InputError, load_image_bytes

app = Flask(__name__)
app.secret_key = auth.secret_key()
app.config.update(SESSION_COOKIE_SAMESITE="Lax")
gate = auth.Gate()
con = db.connect(config.DB_PATH)
fc = FaceCheck(con)
# load the face models now (about 0.6 s), not during the first student's check-in
threading.Thread(target=vision._models, daemon=True).start()

CONFIRM_TTL_S = 60
# token -> (session id, person id, score, expiry, (photo, face code)). Kept in memory on the
# server so the browser cannot choose who gets recorded or what is learned.
pending: dict[str, tuple] = {}
CHALLENGE_TTL_S = 30
challenges: dict[str, tuple[int, str, float]] = {}       # id -> (session, direction, expiry)
ENROLL_PHOTOS = 5


def names() -> dict[str, str]:
    try:
        data = json.loads(config.NAMES_FILE.read_text(encoding="utf-8-sig"))
        return {str(k): str(v) for k, v in data.items()}
    except (OSError, ValueError, AttributeError):
        return {}                                            # no names file: show codes only


def role_of(user: str) -> str | None:
    r = con.execute("SELECT role FROM person WHERE id=?", (user,)).fetchone()
    return r["role"] if r else None


def session_view(row) -> dict:
    closes = datetime.fromisoformat(row["closes_at"])
    return {"id": row["id"], "course": row["course"], "closes_iso": row["closes_at"],
            "closes": closes.astimezone().strftime("%H:%M"),
            "day": datetime.fromisoformat(row["opened_at"]).astimezone().strftime("%d %b"),
            "open": row["status"] == "open" and datetime.now(timezone.utc) <= closes}


@app.before_request
def expire_idle_admin():
    if request.endpoint == "static" or role_of(session.get("user", "")) != "professor":
        return
    now = time.time()
    if now - session.get("seen", 0) > config.ADMIN_IDLE_MIN * 60:
        session.clear()
    else:
        session["seen"] = now


@app.context_processor
def common():
    user = session.get("user", "")
    role = role_of(user)
    return {"user": user, "user_name": names().get(user, user), "role": role,
            "role_label": "admin" if role == "professor" else role,
            "thresholds": fc.th}


def notice(message: str, status: int = 200):
    return render_template("notice.html", message=message), status


def admin_only(view):
    @wraps(view)
    def guarded(*args, **kwargs):
        if role_of(session.get("user", "")) != "professor":
            return notice("Only a professor can do this.", 403)
        return view(*args, **kwargs)
    return guarded


def session_row(sid: int):
    return con.execute("SELECT * FROM session WHERE id=?", (sid,)).fetchone()


def look_for_face(data: bytes) -> str:
    """'ok' or the validation code. Detection only: nothing is recognised, stored or logged."""
    try:
        vision.detect_single_face(load_image_bytes(data, "frame.jpg"))
    except InputError as e:
        return e.code
    return "ok"


@app.route("/")
def index():
    rows = con.execute("SELECT * FROM session ORDER BY id DESC LIMIT 6").fetchall()
    waiting = con.execute("SELECT COUNT(*) FROM review_item WHERE status='pending'").fetchone()[0]
    return render_template("index.html", sessions=[session_view(r) for r in rows], waiting=waiting,
                           timetable=schedule.week(datetime.now()),
                           suggested=schedule.suggest(datetime.now()))


@app.route("/login", methods=["GET", "POST"])
def login():
    error, status = None, 200
    if request.method == "POST":
        user = request.form.get("user", "")
        role = role_of(user)
        if role == "professor":
            error, status = gate.check(request.form.get("password", "")), 403
            db.audit(con, user, "admin_login_failed" if error else "admin_login")
            con.commit()
        elif role is None:
            error, status = "Unknown user.", 400
        if not error:
            session.clear()
            session.update(user=user, seen=time.time())
            return redirect(url_for("index"))
    people = con.execute("SELECT id, role FROM person ORDER BY role, id").fetchall()
    return render_template("login.html", people=people, names=names(), error=error,
                           configured=auth.is_configured()), status


@app.post("/logout")
def logout():
    session.clear()
    return redirect(url_for("index"))


@app.post("/session")
def open_session():
    try:
        sid = fc.open_session(session.get("user", ""), request.form.get("course", "Intro to AI")[:120],
                              require_turn=request.form.get("liveness") == "on")
    except AccessError as e:
        return notice(str(e), 403)
    return redirect(url_for("checkin", sid=sid))


def result_json(r: CheckInResult, **extra):
    name = names().get(r.person_id, r.person_id) if r.person_id else None
    return jsonify(status=r.status, code=r.code, message=r.message, person=r.person_id, name=name,
                   score=None if r.score is None else round(r.score, 3), **extra)


@app.route("/checkin/<int:sid>", methods=["GET", "POST"])
def checkin(sid):
    if request.method == "POST":
        f = request.files.get("photo")
        if f is None or f.filename == "":
            return result_json(CheckInResult("error", "Please choose a photo."))
        turn = None
        asked = challenges.pop(request.form.get("challenge", ""), None)
        second = request.files.get("turn")
        if second and asked and asked[0] == sid and asked[2] >= time.monotonic():
            turn = (second.read(), asked[1])
        r = fc.check_in(sid, f.read(), f.filename, ask_confirm=True, turn=turn)
        extra = {"ms": round(r.ms)}
        if r.status == "confirm":
            now = time.monotonic()
            for old in [t for t, p in pending.items() if p[3] < now]:
                del pending[old]
            extra["token"] = secrets.token_urlsafe(16)
            extra["will_save"] = may_save_photos(r.person_id)
            pending[extra["token"]] = (sid, r.person_id, r.score, now + CONFIRM_TTL_S, r.extra["sample"])
        return result_json(r, **extra)
    row = con.execute("SELECT * FROM session WHERE id=?", (sid,)).fetchone()
    if row is None:
        return notice("This check-in session does not exist.", 404)
    return render_template("checkin.html", s=session_view(row), th=fc.th, turn=fc.needs_turn(sid))


@app.post("/checkin/<int:sid>/challenge")
def challenge(sid):
    now = time.monotonic()
    for old in [c for c, v in challenges.items() if v[2] < now]:
        del challenges[old]
    key, direction = secrets.token_urlsafe(12), secrets.choice(liveness.DIRECTIONS)
    challenges[key] = (sid, direction, now + CHALLENGE_TTL_S)
    return jsonify(challenge=key, direction=direction)


@app.post("/checkin/<int:sid>/probe")
def probe(sid):
    """Hands-free mode asks 'is anyone there?'."""
    row, f = session_row(sid), request.files.get("photo")
    if row is None or not session_view(row)["open"] or f is None:
        return jsonify(face=False)
    return jsonify(face=look_for_face(f.read()) == "ok")


@app.route("/class/<int:sid>")
@admin_only
def class_view(sid):
    row = session_row(sid)
    if row is None:
        return notice("This session does not exist.", 404)
    people = fc.roster(session["user"], sid)
    for p in people:
        p["time"] = datetime.fromisoformat(p["created_at"]).astimezone().strftime("%H:%M") if p["created_at"] else ""
    return render_template("class.html", s=session_view(row), people=people, names=names(),
                           present=sum(1 for p in people if p["method"]))


@app.post("/class/<int:sid>/manual")
@admin_only
def manual(sid):
    try:
        fc.manual_checkin(session["user"], sid, request.form.get("person", ""), request.form.get("reason", ""))
    except InputError as e:
        return notice(e.message, 400)
    return redirect(url_for("class_view", sid=sid))


@app.post("/class/<int:sid>/close")
@admin_only
def close(sid):
    fc.close_session(session["user"], sid)
    return redirect(url_for("class_view", sid=sid))


@app.route("/class/<int:sid>/attendance.csv")
@admin_only
def export(sid):
    row = session_row(sid)
    if row is None:
        return notice("This session does not exist.", 404)

    def safe(value):                              # stop spreadsheets treating text as a formula
        text = "" if value is None else str(value)
        return "'" + text if text.startswith(("=", "+", "-", "@")) else text

    known, out = names(), io.StringIO()
    w = csv.writer(out)
    w.writerow(["session", "course", "code", "name", "status", "method", "similarity", "time_utc"])
    for p in fc.roster(session["user"], sid):
        w.writerow([safe(v) for v in (sid, row["course"], p["person_id"], known.get(p["person_id"], ""),
                                      "present" if p["method"] else "absent", p["method"],
                                      None if p["score"] is None else f"{p['score']:.3f}", p["created_at"])])
    db.audit(con, session["user"], "export_attendance", f"s={sid}")
    con.commit()
    return Response("\ufeff" + out.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=attendance_session_{sid}.csv"})


def save_name(pid: str, name: str) -> None:
    data = {}
    if config.NAMES_FILE.exists():
        data = json.loads(config.NAMES_FILE.read_text(encoding="utf-8-sig"))   # never overwrite a broken file
    data[pid] = name
    config.NAMES_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


@app.route("/students")
@admin_only
def students():
    rows = con.execute("""SELECT p.id, COUNT(e.id) AS faces FROM person p LEFT JOIN embedding e ON e.person_id=p.id
                          WHERE p.role='student' GROUP BY p.id ORDER BY p.id""").fetchall()
    return render_template("students.html", rows=rows, names=names(), needed=ENROLL_PHOTOS)


@app.post("/students/add")
@admin_only
def add_student():
    try:
        fc.add_student(session["user"], request.form.get("person", "").strip())
    except InputError as e:
        return notice(e.message, 400)
    return redirect(url_for("students"))


@app.post("/students/probe")
@admin_only
def enroll_probe():
    f = request.files.get("photo")
    return jsonify(code=look_for_face(f.read()) if f else "empty")


@app.post("/students/enroll")
@admin_only
def enroll():
    pid, name = request.form.get("person", "").strip(), request.form.get("name", "").strip()[:80]
    files = request.files.getlist("photos")
    try:
        if not re.fullmatch(r"P(0[1-9]|[1-9][0-9])", pid):
            raise InputError("bad_id", "Student codes look like P01 to P99.")
        if len(files) != ENROLL_PHOTOS:
            raise InputError("count", f"Take all {ENROLL_PHOTOS} photos first.")
        fc.enroll(pid, [(f.read(), "enroll.jpg") for f in files], consent=request.form.get("consent") == "on")
    except InputError as e:
        return jsonify(ok=False, message=e.message)
    message = f"{pid} enrolled from {len(files)} photos. The photos were not saved."
    if name and request.form.get("name_ok") == "on":
        try:
            save_name(pid, name)
        except (OSError, ValueError, TypeError):
            message += " The name could not be saved: check the names file."
    db.audit(con, session["user"], "enroll_web", pid)
    con.commit()
    return jsonify(ok=True, message=message)


@app.post("/checkin/<int:sid>/confirm")
def confirm(sid):
    body = request.get_json(silent=True) or {}
    item = pending.pop(str(body.get("token", "")), None)
    if item is None or item[0] != sid or item[3] < time.monotonic():
        return result_json(CheckInResult("error", "That confirmation expired. Please check in again.",
                                         code="expired"))
    r = fc.confirm_checkin(sid, item[1], item[2], body.get("is_me") is True, sample=item[4])
    return result_json(r, saved=r.extra.get("saved", False))


@app.route("/review", methods=["GET", "POST"])
def review():
    user = session.get("user", "")
    if role_of(user) != "professor":
        return notice("Only a professor can do this.", 403)
    if request.method == "POST":
        try:
            fc.decide_review(user, int(request.form["item"]), request.form["act"] == "approve",
                             request.form.get("reason", ""), request.form.get("person") or None)
        except Exception as e:  # AccessError / InputError
            return notice(str(e), 400)
        return redirect(url_for("review"))
    items = con.execute("SELECT * FROM review_item WHERE status='pending' ORDER BY id").fetchall()
    return render_template("review.html", items=items, names=names())


@app.route("/report/<int:sid>")
def report(sid):
    try:
        rows = fc.attendance(session.get("user", ""), sid)
    except AccessError as e:
        return notice(str(e), 403)
    for r in rows:
        r["time"] = datetime.fromisoformat(r["created_at"]).astimezone().strftime("%H:%M:%S")
    row = con.execute("SELECT * FROM session WHERE id=?", (sid,)).fetchone()
    return render_template("report.html", rows=rows, names=names(), sid=sid,
                           s=session_view(row) if row else None)


if __name__ == "__main__":
    app.run(debug=False, port=5050)              # Windows may reserve Flask's default 5000
