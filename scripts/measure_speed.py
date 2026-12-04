"""Time one check-in's processing (load, detect, embed, match) on local photos. Read-only.
Usage: python scripts/measure_speed.py --data path/to/photos"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from facecheck import config, db, vision  # noqa: E402
from facecheck.recognizers import EmbeddingRecognizer  # noqa: E402
from facecheck.validate import InputError, load_image_path  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="folder with photos (searched recursively)")
a = ap.parse_args()
files = sorted(f for f in Path(a.data).rglob("*") if f.suffix.lower() in config.ALLOWED_EXT)
if not files:
    sys.exit("No photos found.")
con = sqlite3.connect(f"file:{config.DB_PATH.as_posix()}?mode=ro", uri=True)
con.row_factory = sqlite3.Row
rec = EmbeddingRecognizer().fit(db.load_embeddings(con))
vision._models()                                    # model loading is not part of a check-in
times, failed = [], 0
for f in files:
    t0 = time.perf_counter()
    try:
        img = load_image_path(f)
        rec.best(vision.embed(img, vision.detect_single_face(img)))
    except InputError:
        failed += 1
        continue
    times.append((time.perf_counter() - t0) * 1000)
if not times:
    sys.exit("No photo had a usable face.")
print(f"{len(times)} photos timed, {failed} without a usable face")
print(f"median {np.median(times):.0f} ms, 95th percentile {np.percentile(times, 95):.0f} ms, max {max(times):.0f} ms")
