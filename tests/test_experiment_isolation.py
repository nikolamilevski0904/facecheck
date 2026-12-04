"""run_experiment must build its galleries only from <data>/enrolled/<ID>/enroll photos."""
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from facecheck import config
from facecheck.validate import LoadedImage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import run_experiment  # noqa: E402


@pytest.mark.cat("privacy")
def test_gallery_comes_only_from_enroll_photos(tmp_path, monkeypatch):
    """A whole run with stubbed vision: no database, no check-in photos, galleries from enroll only."""
    data, out = tmp_path / "data", tmp_path / "out"
    people = ["P01", "P02", "P03"]
    files = [data / "enrolled" / p / "enroll" / f"enroll_{i}.jpg" for p in people for i in (1, 2, 3)]
    files += [data / "enrolled" / p / "test" / "normal_1.jpg" for p in people]
    files += [data / "strangers" / "S01" / "test" / "normal_1.jpg"]
    decoys = [config.CHECKIN_PHOTOS / "P01" / "checkin.jpg", data / "enrolled" / "P01" / "checkins" / "x.jpg",
              data / "P01" / "enroll" / "y.jpg"]
    for f in files + decoys:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"stub")

    loaded, origin, fitted = [], {}, []

    def load(path):
        loaded.append(Path(path))
        img = LoadedImage(rgb=np.zeros((130, 130, 3), np.uint8), gray=np.zeros((130, 130), np.uint8))
        img.path = Path(path)
        return img

    def remember(array, img):
        origin[array.tobytes()] = getattr(img, "path", None)
        return array

    def embed(img, face):
        path = getattr(img, "path", Path("P09/test/synthetic.jpg"))   # corrupted copies
        rng = np.random.default_rng(abs(hash(str(path))) % 2**32)
        v = rng.normal(0, 0.1, 128).astype(np.float32)
        v[int(path.parent.parent.name[1:])] += 3.0          # same person -> similar vectors
        return remember(v / np.linalg.norm(v), img)

    def crop(img, face):
        rng = np.random.default_rng(abs(hash(str(getattr(img, "path", "")))) % 2**32)
        return remember(rng.integers(0, 255, (112, 112)).astype(np.uint8), img)

    def spy(cls):
        class Spy(cls):
            def fit(self, gallery):
                fitted.extend(origin[x.tobytes()] for v in gallery.values() for x in v)
                return super().fit(gallery)
        return Spy

    def no_database(*args, **kwargs):
        raise AssertionError("the experiment must not open a database")

    monkeypatch.setattr(run_experiment, "load_image_path", load)
    monkeypatch.setattr(run_experiment.vision, "detect_single_face", lambda img: object())
    monkeypatch.setattr(run_experiment.vision, "embed", embed)
    monkeypatch.setattr(run_experiment.vision, "aligned_gray_crop", crop)
    monkeypatch.setattr(run_experiment, "EmbeddingRecognizer", spy(run_experiment.EmbeddingRecognizer))
    monkeypatch.setattr(run_experiment, "LBPHRecognizer", spy(run_experiment.LBPHRecognizer))
    monkeypatch.setattr("sqlite3.connect", no_database)
    monkeypatch.setitem(sys.modules, "make_figures", types.SimpleNamespace(main=lambda out: None))
    monkeypatch.setattr(sys, "argv", ["run_experiment.py", "--data", str(data), "--out", str(out)])

    run_experiment.main()

    assert set(loaded) == set(files)                        # nothing outside the dataset layout
    assert fitted and all(p is not None and p.parent.name == "enroll" and data in p.parents for p in fitted)
    assert set(fitted) == {f for f in files if f.parent.name == "enroll"}
