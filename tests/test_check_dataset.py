"""Dataset readiness rules, with face detection stubbed (file content decides the result)."""
import os
import sys
from datetime import datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import check_dataset  # noqa: E402

DAY_A, DAY_B = datetime(2026, 12, 1, 12).timestamp(), datetime(2026, 12, 3, 12).timestamp()


def photo(root, rel, status="ok", when=DAY_A):
    f = root / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(status)
    os.utime(f, (when, when))


@pytest.fixture(autouse=True)
def stub_detection(monkeypatch):
    monkeypatch.setattr(check_dataset, "status_of", lambda path: Path(path).read_text())


def complete(root):
    for p in ("P01", "P02", "P03"):
        for i in (1, 2):
            photo(root, f"enrolled/{p}/enroll/enroll_{i}.jpg")
        photo(root, f"enrolled/{p}/test/normal_1.jpg", when=DAY_B)
    photo(root, "strangers/S01/test/normal_1.jpg", when=DAY_B)


@pytest.mark.cat("normal")
def test_complete_dataset_is_ready(tmp_path, capsys):
    """Three people with usable enroll photos, test photos and a stranger -> READY, no warnings."""
    complete(tmp_path)
    assert check_dataset.main(["--data", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "\nREADY" in out and "WARNING" not in out


@pytest.mark.cat("boundary")
@pytest.mark.parametrize("break_it, reason", [
    (lambda r: (r / "enrolled/P03/enroll/enroll_2.jpg").write_text("no_face"), "found 2"),
    (lambda r: (r / "enrolled/P02/test/normal_1.jpg").unlink(), "P02 has no test photos"),
    (lambda r: (r / "strangers/S01/test/normal_1.jpg").unlink(), "stranger"),
])
def test_each_missing_requirement_blocks(tmp_path, capsys, break_it, reason):
    """Any one missing requirement gives NOT READY and says which."""
    complete(tmp_path)
    break_it(tmp_path)
    assert check_dataset.main(["--data", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "NOT READY" in out and reason in out


@pytest.mark.cat("normal")
def test_failures_listed_and_same_day_warned(tmp_path, capsys):
    """Failing photos are listed with their code; same-day enroll and test files are flagged."""
    complete(tmp_path)
    photo(tmp_path, "enrolled/P01/test/dim_1.jpg", "too_dark", when=DAY_A)
    check_dataset.main(["--data", str(tmp_path)])
    out = capsys.readouterr().out
    assert "enrolled/P01/test/dim_1.jpg: too_dark" in out
    assert "P01: enroll and test files dated the same day (2026-12-01)" in out and "P02: enroll and test" not in out
