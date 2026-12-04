"""Which way is 'left'? A 3-D head is projected into an UNMIRRORED camera image, so the
expected sign comes from geometry, not from the code under test."""
from pathlib import Path

import numpy as np
import pytest

from facecheck import liveness

# Head coordinates (mm) as the camera sees a person facing it: x towards the right of the
# image (that is the PERSON'S LEFT side), y down, z towards the camera.
HEAD = np.array([(-45, 0, 0), (-18, 0, 0), (18, 0, 0), (45, 0, 0), (0, 45, 30)], float)


def camera_view(turn_deg: float, mirrored: bool = False) -> np.ndarray:
    """Landmarks in pixels. Positive turn = the person turns their head to THEIR left."""
    t = np.radians(turn_deg)
    x = HEAD[:, 0] * np.cos(t) + HEAD[:, 2] * np.sin(t)
    if mirrored:
        x = -x
    return np.stack([960 + 4 * x, 540 + 4 * HEAD[:, 1]], axis=1)


def passes(turn_deg, asked, mirrored=False):
    front = liveness.offset(camera_view(0, mirrored))
    return liveness.judge(front, liveness.offset(camera_view(turn_deg, mirrored)), asked) is None


@pytest.mark.cat("boundary")
@pytest.mark.parametrize("angle", [20, 30])
def test_each_real_turn_passes_only_its_own_direction(angle):
    """A turn to the person's left passes 'left' only; to their right passes 'right' only."""
    assert passes(angle, "left") and not passes(angle, "right")
    assert passes(-angle, "right") and not passes(-angle, "left")
    assert not passes(0, "left") and not passes(0, "right")


@pytest.mark.cat("normal")
def test_instruction_preview_and_frame_use_one_convention():
    """'left' is shown with a left arrow, only the on-screen picture is flipped, grabbed frames are not."""
    static = Path(liveness.__file__).parent / "static"
    assert "c.direction === 'left' ? '← Turn your head LEFT ' : 'Turn your head RIGHT → '" in (
        static / "checkin.js").read_text(encoding="utf-8")
    assert ".stage video, .stage canvas" in (static / "style.css").read_text(encoding="utf-8")
    grab = (static / "camera.js").read_text(encoding="utf-8")
    assert "drawImage(video, 0, 0" in grab and ".scale(" not in grab


@pytest.mark.cat("boundary")
def test_mirrored_frames_would_swap_directions():
    """Guard: if frames were ever mirrored before the check, left and right would swap."""
    assert passes(30, "right", mirrored=True) and not passes(30, "left", mirrored=True)
