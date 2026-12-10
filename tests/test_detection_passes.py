"""Detection fallback: quick pass on a smaller copy, then full size, then upsampled.
A fake detector that "sees" faces of at least 80 px replaces the HOG detector, so these
tests check the pass logic, not detection quality."""
import dlib
import numpy as np
import pytest

from facecheck import config, vision

FULL = 1280                                         # photo width, as after validation


class FakeDetector:
    """Faces are given as (left, width) in full-size pixels; it finds those at least 80 px wide
    in the image it gets (twice as wide when upsampled)."""

    def __init__(self, faces):
        self.faces, self.calls = faces, []

    def __call__(self, img, upsample):
        self.calls.append((img.shape[1], upsample))
        s = img.shape[1] / FULL
        out = []
        for left, w in self.faces:
            if w * s * (2 ** upsample) >= vision.HOG_MIN_PX:
                l, ww = round(left * s), round(w * s)
                out.append(dlib.rectangle(l, 100, l + ww - 1, 100 + ww - 1))
        return out


def photo(width=FULL):
    return np.zeros((width * 9 // 16, width, 3), np.uint8)


def widths(rects):
    return sorted(r.width() for r in rects)


@pytest.mark.cat("normal")
def test_near_face_uses_only_the_quick_pass():
    """A face close to the camera is found on the small copy alone, and its box is scaled back."""
    det = FakeDetector([(500, 250)])
    rects = vision._find_faces(det, photo())
    assert det.calls == [(config.DETECT_LONG_SIDE, 0)]
    assert abs(widths(rects)[0] - 250) <= 2


@pytest.mark.cat("boundary")
def test_medium_face_falls_back_to_full_size():
    """A face too small to trust on the small copy is detected again at full size."""
    det = FakeDetector([(500, 140)])
    rects = vision._find_faces(det, photo())
    assert det.calls == [(config.DETECT_LONG_SIDE, 0), (FULL, 0)]
    assert widths(rects) == [140]


@pytest.mark.cat("boundary")
def test_far_face_falls_back_to_upsampled():
    """A far face that only the upsampled pass can see is still found."""
    det = FakeDetector([(500, 70)])
    rects = vision._find_faces(det, photo())
    assert det.calls == [(config.DETECT_LONG_SIDE, 0), (FULL, 0), (FULL, 1)]
    assert widths(rects) == [70]


@pytest.mark.cat("normal")
def test_small_probe_frame_skips_the_quick_pass():
    """Frames already smaller than the quick-pass size go straight to the full-size pass."""
    det = FakeDetector([(200, 150)])
    vision._find_faces(det, photo(640))
    assert det.calls[0] == (640, 0)


@pytest.mark.cat("exceptional")
@pytest.mark.parametrize("main", range(60, 420, 7))
def test_second_face_that_matters_is_never_missed(main):
    """Whichever pass is used, a second face over 70% of the main face's width (the size that
    makes detect_single_face refuse the photo) is found too."""
    second = int(np.ceil(0.71 * main))
    det = FakeDetector([(100, main), (700, second)])
    assert len(vision._find_faces(det, photo())) == 2
