"""Is the dataset ready for run_experiment.py? Read-only: prints counts, file names and error
codes, never the photos. Does not run the experiment.
Usage: python scripts/check_dataset.py --data C:\\path\\to\\FaceCheck_data"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from facecheck import vision  # noqa: E402
from facecheck.validate import InputError, load_image_path  # noqa: E402
from run_experiment import scan  # noqa: E402  (same file selection as the experiment)

MIN_PEOPLE, MIN_ENROLL = 3, 2


def status_of(path: str) -> str:
    try:
        vision.detect_single_face(load_image_path(path))
    except InputError as e:
        return e.code
    return "ok"


def day_of(path: str) -> date:
    return date.fromtimestamp(Path(path).stat().st_mtime)


def examine(root: Path) -> tuple[list[dict], list[str], list[str]]:
    """(photo rows, reasons the dataset is not ready, warnings)."""
    rows = scan(root)
    for r in rows:
        r["status"] = status_of(r["path"])
    problems, warnings = [], []
    enrolled = sorted({r["person"] for r in rows if r["group"] == "enrolled"})
    qualified = []
    for p in enrolled:
        own = [r for r in rows if r["group"] == "enrolled" and r["person"] == p]
        usable = sum(r["split"] == "enroll" and r["status"] == "ok" for r in own)
        tests = [r for r in own if r["split"] == "test"]
        if usable >= MIN_ENROLL:
            qualified.append(p)
            if not tests:
                problems.append(f"{p} has no test photos")
        else:
            warnings.append(f"{p} has {usable} usable enroll photo(s); run_experiment.py leaves this person out")
        same = {day_of(r["path"]) for r in own if r["split"] == "enroll"} & {day_of(r["path"]) for r in tests}
        if same:
            days = ", ".join(sorted(d.isoformat() for d in same))
            warnings.append(f"{p}: enroll and test files dated the same day ({days}): likely the same session")
    if len(qualified) < MIN_PEOPLE:
        problems.insert(0, f"need >= {MIN_PEOPLE} enrolled people with >= {MIN_ENROLL} usable enroll photos, "
                           f"found {len(qualified)}")
    if not any(r["group"] == "strangers" and r["split"] == "test" for r in rows):
        problems.append("need >= 1 stranger with test photos")
    for p in sorted({r["person"] for r in rows if r["group"] == "strangers"} & set(enrolled)):
        warnings.append(f"{p} is both in enrolled and in strangers")
    if any(r["group"] == "strangers" and r["split"] == "enroll" for r in rows):
        warnings.append("strangers must not have enroll photos")
    return rows, problems, warnings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check a FaceCheck dataset without running the experiment.")
    ap.add_argument("--data", required=True)
    root = Path(ap.parse_args(argv).data)
    if not root.is_dir():
        print(f"NOT READY: folder not found: {root}")
        return 1
    rows, problems, warnings = examine(root)
    for group in ("enrolled", "strangers"):
        print(f"{group}: {len({r['person'] for r in rows if r['group'] == group})} people")
    print("\nperson  group      split   photos  usable  by condition")
    for key in sorted({(r["group"], r["person"], r["split"]) for r in rows}):
        own = [r for r in rows if (r["group"], r["person"], r["split"]) == key]
        conditions = ", ".join(f"{c} {n}" for c, n in sorted(Counter(r["condition"] for r in own).items()))
        print(f"{key[1]:<7} {key[0]:<10} {key[2]:<7} {len(own):>6}  {sum(r['status'] == 'ok' for r in own):>6}  {conditions}")
    failed = [r for r in rows if r["status"] != "ok"]
    print(f"\nphotos failing validation or face detection: {len(failed)}")
    for r in failed:
        print(f"  {r['group']}/{r['file']}: {r['status']}")
    for w in warnings:
        print(f"WARNING: {w}")
    print("\nREADY for run_experiment.py" if not problems else "\nNOT READY for run_experiment.py")
    for p in problems:
        print(f"  - {p}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
