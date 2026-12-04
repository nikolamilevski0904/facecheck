import cv2
import numpy as np
import pytest

from facecheck import vision
from facecheck.validate import InputError, load_image_bytes


def jpg(img):
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def noise_img(h=300, w=300, base=128):
    rng = np.random.default_rng(1)
    return np.clip(rng.normal(base, 30, (h, w, 3)), 0, 255).astype(np.uint8)


def expect_code(code, data, name="x.jpg"):
    with pytest.raises(InputError) as e:
        load_image_bytes(data, name)
    assert e.value.code == code


@pytest.mark.cat("invalid input")
def test_rejects_wrong_extension():
    """A .gif/.pdf upload is rejected with reason 'bad_type'."""
    expect_code("bad_type", jpg(noise_img()), "photo.pdf")


@pytest.mark.cat("invalid input")
def test_rejects_empty_file():
    """An empty (0-byte) file is rejected with reason 'empty'."""
    expect_code("empty", b"")


@pytest.mark.cat("invalid input")
def test_rejects_corrupt_bytes():
    """Random bytes named .jpg are rejected as 'unreadable', no crash."""
    expect_code("unreadable", b"not really a jpeg" * 50)


@pytest.mark.cat("invalid input")
def test_rejects_too_large():
    """A file over 8 MB is rejected before decoding ('too_large')."""
    expect_code("too_large", b"0" * (8 * 1024 * 1024 + 1))


@pytest.mark.cat("boundary")
def test_rejects_tiny_image():
    """A 100x100 image (below 120 px minimum side) is rejected ('too_small')."""
    expect_code("too_small", jpg(noise_img(100, 100)))


@pytest.mark.cat("boundary")
def test_accepts_minimum_size():
    """A 120x120 image (exactly the minimum) is accepted by validation."""
    img = load_image_bytes(jpg(noise_img(120, 120)))
    assert img.rgb.shape[:2] == (120, 120)


@pytest.mark.cat("invalid input")
def test_rejects_too_dark():
    """A nearly black image is rejected with an actionable 'too_dark' message."""
    expect_code("too_dark", jpg(np.full((300, 300, 3), 8, np.uint8)))


@pytest.mark.cat("normal")
def test_large_photo_is_downscaled():
    """A 4000x3000 phone photo is downscaled to <=1280 px long side."""
    # smooth gradient: a realistic photo compresses to a few MB; pure noise would exceed 8 MB
    grad = np.tile(np.linspace(40, 220, 4000, dtype=np.uint8), (3000, 1))
    img = load_image_bytes(jpg(np.dstack([grad] * 3)))
    assert max(img.rgb.shape[:2]) == 1280


@pytest.mark.cat("invalid input")
def test_no_face_in_image():
    """An image without a face returns 'no_face' (real dlib detector, not a mock)."""
    img = load_image_bytes(jpg(noise_img(400, 400)))
    with pytest.raises(InputError) as e:
        vision.detect_single_face(img)
    assert e.value.code == "no_face"
