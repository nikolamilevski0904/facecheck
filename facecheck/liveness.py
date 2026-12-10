"""Head-turn liveness challenge.

The student looks straight, then turns their head to a randomly chosen side. The turn is
measured as the sideways offset of the nose from the midpoint between the eyes, relative
to the eye distance. On a real (3-D) head the nose sticks out, so the offset changes when
the head turns. On a flat printed photo that is rotated, both lengths shrink together and
the ratio barely moves.

Limits: this does NOT stop a video replay, a swap to a second photo of the turned head,
or a 3-D mask."""
from __future__ import annotations

import numpy as np

from . import vision
from .validate import InputError, load_image_bytes

DIRECTIONS = ("left", "right")       # the student's own left / right
FRONT_MAX = 0.08                     # |offset| of the straight-ahead photo
MIN_TURN = 0.10                      # required change towards the requested side


def offset(points: np.ndarray) -> float:
    """points: dlib 5-point landmarks (0-1 one eye, 2-3 other eye, 4 under the nose).
    Positive = the nose moved towards the right of the (unmirrored) image."""
    a, b = points[[0, 1]].mean(0), points[[2, 3]].mean(0)
    if a[0] > b[0]:
        a, b = b, a
    eyes = b - a
    return float((points[4] - (a + b) / 2) @ eyes / (eyes @ eyes))


def judge(front: float, turned: float, direction: str) -> str | None:
    """None if the movement passes, otherwise what the student should do differently."""
    if direction not in DIRECTIONS:
        raise ValueError("unknown direction")
    if abs(front) > FRONT_MAX:
        return "Look straight at the camera for the first photo."
    # an unmirrored camera sees the subject's left on the image's right
    moved = (turned - front) * (1 if direction == "left" else -1)
    if moved < MIN_TURN:
        return f"The head turn to your {direction} was not detected. Turn a bit further."
    return None


def face_offset(face: vision.Face) -> float:
    return offset(np.array([(face.shape.part(i).x, face.shape.part(i).y) for i in range(5)], dtype=float))


def _look(data: bytes):
    img = load_image_bytes(data, "frame.jpg")
    face = vision.detect_single_face(img)
    return face_offset(face), vision.embed(img, face)


def verify(front: bytes, turned: bytes, direction: str, same_person_min: float) -> str | None:
    """None if both photos show the same person turning the requested way."""
    try:
        img = load_image_bytes(front, "frame.jpg")
        face = vision.detect_single_face(img)
    except InputError as e:
        return e.message
    return verify_turned(face, vision.embed(img, face), turned, direction, same_person_min)


def verify_turned(front_face: vision.Face, emb_front: np.ndarray, turned: bytes, direction: str,
                  same_person_min: float) -> str | None:
    """Like verify(), for a front photo the caller has already processed (saves a second pass)."""
    off_front = face_offset(front_face)
    try:
        off_turned, emb_turned = _look(turned)
    except InputError as e:
        return e.message
    if float(emb_front @ emb_turned) < same_person_min:
        return "The two photos do not look like the same person."
    return judge(off_front, off_turned, direction)
