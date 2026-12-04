"""Input validation. Every rejection returns a reason the student can act on."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import config


class InputError(ValueError):
    """Raised when an input image cannot be processed. `code` is stable for tests/logs."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class LoadedImage:
    rgb: np.ndarray          # H x W x 3, uint8, RGB
    gray: np.ndarray         # H x W, uint8


def load_image_bytes(data: bytes, filename: str = "upload.jpg") -> LoadedImage:
    ext = Path(filename).suffix.lower()
    if ext not in config.ALLOWED_EXT:
        raise InputError("bad_type", f"File type '{ext or 'none'}' not allowed. Use JPG or PNG.")
    if len(data) == 0:
        raise InputError("empty", "The file is empty.")
    if len(data) > config.MAX_BYTES:
        raise InputError("too_large", "The file is larger than 8 MB.")
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise InputError("unreadable", "The file is not a readable image.")
    h, w = bgr.shape[:2]
    if min(h, w) < config.MIN_SIDE_PX:
        raise InputError("too_small", f"Image is {w}x{h}px; minimum side is {config.MIN_SIDE_PX}px.")
    # downscale large phone photos: faster, and detection does not need 12 MP
    scale = config.MAX_LONG_SIDE / max(h, w)
    if scale < 1:
        bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if gray.mean() < config.MIN_MEAN_BRIGHTNESS:
        raise InputError("too_dark", "Image is too dark. Move to better light and try again.")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return LoadedImage(rgb=np.ascontiguousarray(rgb), gray=gray)


def load_image_path(path: str | Path) -> LoadedImage:
    p = Path(path)
    if not p.exists():
        raise InputError("missing", f"File not found: {p.name}")
    return load_image_bytes(p.read_bytes(), p.name)
