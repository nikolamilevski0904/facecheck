"""Shot-list, filename and no-silent-overwrite logic of scripts/capture.py (no camera needed)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import capture  # noqa: E402
import run_experiment  # noqa: E402

FRAME = np.full((240, 320, 3), 128, dtype=np.uint8)      # flat grey, no real faces needed


@pytest.mark.cat("capture")
def test_shot_list_and_filenames_match_experiment_layout(tmp_path):
    """Shot files land where run_experiment scans and map to the right condition."""
    assert [s.name for s in capture.shots_for("enroll")] == [f"enroll_{i}" for i in range(1, 6)]
    names = [s.name for s in capture.shots_for("test")]
    assert names == ["normal_1", "normal_2", "normal_3", "normal_4", "dim_1", "dim_2",
                     "angle_1", "angle_2", "acc_1", "far_1"]
    for name in names:
        capture.write_jpeg(capture.shot_path(tmp_path, "enrolled", "P01", "test", name), FRAME)
    rows = run_experiment.scan(tmp_path)
    assert sorted(r["file"] for r in rows) == sorted(f"P01/test/{n}.jpg" for n in names)
    assert all(r["condition"] == r["file"].split("/")[-1].split("_")[0] for r in rows)


@pytest.mark.cat("capture")
def test_argument_validation(tmp_path):
    """Bad IDs, enrolling a stranger and an output folder inside the project are refused."""
    for ok in ("P01", "P99", "S01", "S10"):
        capture.validate_args(ok, "enrolled", "test")
    for bad in ("P00", "P1", "P100", "X01", "p01", "P01 ", "../P01", ""):
        with pytest.raises(ValueError):
            capture.validate_args(bad, "enrolled", "test")
    with pytest.raises(ValueError):
        capture.validate_args("S01", "strangers", "enroll")
    with pytest.raises(ValueError):
        capture.validate_out(capture.ROOT / "photos")
    assert capture.validate_out(tmp_path) == tmp_path.resolve()


@pytest.mark.cat("capture")
def test_existing_file_needs_explicit_overwrite(tmp_path):
    """An existing shot is only replaced after O, and not by a discarded capture."""
    target = capture.shot_path(tmp_path, "enrolled", "P01", "enroll", "enroll_1")
    target.parent.mkdir(parents=True)
    target.write_bytes(b"original")

    s = capture.CaptureSession(tmp_path, "enrolled", "P01", "enroll", check=lambda p: "no_face")
    assert s.state == "exists"
    s.capture(FRAME)                                      # ignored until O or S
    assert target.read_bytes() == b"original"
    s.key("o")
    s.capture(FRAME)
    assert s.state == "review" and target.read_bytes() == b"original"
    s.key("s")
    assert target.read_bytes() == b"original" and s.index == 1
    assert not (tmp_path / ".pending").exists()


@pytest.mark.cat("capture")
def test_failed_check_keep_and_retake_rules(tmp_path):
    """SPACE keeps a warned dim/far photo but retakes a failed normal one; R goes back."""
    s = capture.CaptureSession(tmp_path, "enrolled", "P01", "test", check=lambda p: "no_face")
    s.capture(FRAME)
    s.key(" ")                                            # normal_1: SPACE means retake
    assert s.state == "aim" and s.index == 0 and not s.path("normal_1").exists()
    for _ in range(4):
        s.key("s")
    s.capture(FRAME)
    s.key(" ")                                            # dim_1: SPACE keeps it
    assert s.path("dim_1").exists() and s.results["dim_1"] == (True, "no_face") and s.index == 5
    s.key("r")
    assert s.shot.name == "dim_1" and s.state == "aim"
    s.capture(FRAME)
    s.close()                                             # quitting keeps the earlier save
    assert s.path("dim_1").exists() and s.results["dim_1"][0]
    assert not (tmp_path / ".pending").exists()
