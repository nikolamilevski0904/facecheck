"""Face detection, alignment and embedding (pretrained dlib models).

AI component: dlib's ResNet-based face recognition model (pretrained; maps an
aligned 150x150 face to a 128-d vector so that same-person faces are close).
We do NOT train it; we use transfer of its learned representation and only
calibrate the decision thresholds on our own enrollment data."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import dlib
import face_recognition_models as frm
import numpy as np

from . import config
from .validate import InputError, LoadedImage


@dataclass
class Face:
    box: tuple[int, int, int, int]   # left, top, right, bottom
    shape: object                    # dlib full_object_detection (5 landmarks)


@lru_cache(maxsize=1)
def _models():
    detector = dlib.get_frontal_face_detector()                      # HOG + linear SVM
    sp = dlib.shape_predictor(frm.pose_predictor_five_point_model_location())
    rec = dlib.face_recognition_model_v1(frm.face_recognition_model_location())
    return detector, sp, rec


def detect_single_face(img: LoadedImage) -> Face:
    """Return exactly one face or raise an InputError (no_face / multiple_faces / face_too_small)."""
    detector, sp, _ = _models()
    rects = detector(img.rgb, 1)                 # upsample once for small/far faces
    if len(rects) == 0:
        raise InputError("no_face", "No face detected. Face the camera in good light.")
    if len(rects) > 1:
        # keep the dominant face only if it is clearly larger (someone in the background)
        areas = sorted((r.width() * r.height(), i) for i, r in enumerate(rects))
        if areas[-1][0] < 2.0 * areas[-2][0]:
            raise InputError("multiple_faces", "More than one face in the image. Only you should be in the photo.")
        rects = [rects[areas[-1][1]]]
    r = rects[0]
    if r.width() < config.MIN_FACE_PX:
        raise InputError("face_too_small", "Face is too small. Move closer to the camera.")
    shape = sp(img.rgb, r)
    return Face(box=(r.left(), r.top(), r.right(), r.bottom()), shape=shape)


def embed(img: LoadedImage, face: Face) -> np.ndarray:
    """128-d embedding, L2-normalised so cosine similarity = dot product."""
    _, _, rec = _models()
    v = np.asarray(rec.compute_face_descriptor(img.rgb, face.shape, 1), dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-12)


def aligned_gray_crop(img: LoadedImage, face: Face, size: int = 112) -> np.ndarray:
    """Aligned grayscale face chip for the LBPH baseline (same detector + alignment
    as the AI path, so the comparison isolates the recognition method)."""
    chip = dlib.get_face_chip(img.rgb, face.shape, size=size)
    gray = cv2.cvtColor(np.asarray(chip), cv2.COLOR_RGB2GRAY)
    return cv2.equalizeHist(gray)
