"""Controlled experiment: LBPH baseline vs pretrained embedding (AI).

Usage:  python scripts/run_experiment.py --data /path/to/FaceCheck_data

Protocol (fixed before looking at test results):
 1. Enrollment photos (session A) build the gallery for BOTH methods.
 2. Thresholds are calibrated ONLY on session-A photos:
    genuine  = leave-one-photo-out similarity to the person's own template,
    impostor = leave-one-PERSON-out best similarity to everyone else's template.
 3. Test photos (session B, different day/room) and strangers (never enrolled)
    are scored exactly once with the frozen thresholds.
 4. Same detector, same alignment, same images for both methods, so the
    comparison isolates the recognition step.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from facecheck import vision  # noqa: E402
from facecheck.config import RESULTS, Thresholds  # noqa: E402
from facecheck.evaluation import (calibrate_distance, calibrate_similarity, grouped_bootstrap_ci,  # noqa: E402
                                  outcome, summarize)
from facecheck.recognizers import EmbeddingRecognizer, LBPHRecognizer, band_distance, band_similarity  # noqa: E402
from facecheck.validate import InputError, LoadedImage, load_image_path  # noqa: E402

CONDITIONS = ["normal", "dim", "angle", "acc", "far"]
EXTS = {".jpg", ".jpeg", ".png"}


def condition_of(name: str) -> str:
    stem = Path(name).stem.lower()
    for c in CONDITIONS:
        if stem.startswith(c):
            return c
    return "other"


def scan(root: Path) -> list[dict]:
    rows = []
    for group in ("enrolled", "strangers"):
        gdir = root / group
        if not gdir.exists():
            continue
        for pdir in sorted(p for p in gdir.iterdir() if p.is_dir()):
            for split in ("enroll", "test"):
                sdir = pdir / split
                if not sdir.exists():
                    continue
                for f in sorted(sdir.iterdir()):
                    if f.suffix.lower() in EXTS:
                        rows.append({"person": pdir.name, "group": group, "split": split,
                                     "condition": "enroll" if split == "enroll" else condition_of(f.name),
                                     "path": str(f), "file": f"{pdir.name}/{split}/{f.name}"})
    return rows


def process(rows: list[dict]) -> None:
    """Detect, embed and crop every image once; failures are kept as data."""
    for r in rows:
        t0 = time.perf_counter()
        try:
            img = load_image_path(r["path"])
            face = vision.detect_single_face(img)
            r["detect_ms"] = (time.perf_counter() - t0) * 1000
            t1 = time.perf_counter()
            r["emb"] = vision.embed(img, face)
            r["emb_ms"] = (time.perf_counter() - t1) * 1000
            r["crop"] = vision.aligned_gray_crop(img, face)
            r["status"] = "ok"
        except InputError as e:
            r["status"] = e.code
        r["_img"] = None


def corrupt(gray: np.ndarray, kind: str, seed: int) -> np.ndarray:
    """Synthetic deployment shifts applied to already-aligned crops / RGB images."""
    rng = np.random.default_rng(seed)
    x = gray.astype(np.float32)
    if kind == "dark":
        x = 255 * (x / 255) ** 2.2 * 0.6
    elif kind == "blur":
        x = cv2.GaussianBlur(x, (0, 0), 3)
    elif kind == "noise":
        x = x + rng.normal(0, 25, x.shape)
    elif kind == "mask":                       # lower half occluded (mask/scarf)
        h = x.shape[0]
        x[int(h * 0.55):, ...] = 40
    return np.clip(x, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=str(RESULTS))
    args = ap.parse_args()
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    rows = scan(Path(args.data))
    if not rows:
        sys.exit("No images found. Expected enrolled/<ID>/enroll|test and strangers/<ID>/test.")
    print(f"found {len(rows)} images; processing ...")
    process(rows)

    # ---------- manifest + data card ----------
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "person", "group", "split", "condition", "status"])
        for r in rows:
            w.writerow([r["file"], r["person"], r["group"], r["split"], r["condition"], r["status"]])

    enroll = [r for r in rows if r["group"] == "enrolled" and r["split"] == "enroll" and r["status"] == "ok"]
    by_person = defaultdict(list)
    for r in enroll:
        by_person[r["person"]].append(r)
    people = sorted(p for p, v in by_person.items() if len(v) >= 2)
    if len(people) < 3:
        sys.exit("Need at least 3 enrolled people with >=2 usable enroll photos each.")

    # ---------- calibration on session A only ----------
    ai_gen, ai_imp, lb_gen, lb_imp = [], [], [], []
    for p in people:
        own = by_person[p]
        for i, r in enumerate(own):                      # leave-one-photo-out genuine
            rest = [o for j, o in enumerate(own) if j != i]
            t = np.mean([o["emb"] for o in rest], axis=0)
            ai_gen.append(float(r["emb"] @ (t / np.linalg.norm(t))))
        others = {q: by_person[q] for q in people if q != p}
        ai_g = EmbeddingRecognizer().fit({q: [o["emb"] for o in v] for q, v in others.items()})
        lb_g = LBPHRecognizer().fit({q: [o["crop"] for o in v] for q, v in others.items()})
        for r in own:                                    # leave-one-person-out impostor
            ai_imp.append(ai_g.best(r["emb"])[1])
            lb_imp.append(lb_g.best(r["crop"])[1])
        for i, r in enumerate(own):                      # LBPH genuine, leave-one-photo-out
            rest = {q: [o["crop"] for o in by_person[q]] for q in people if q != p}
            rest[p] = [o["crop"] for j, o in enumerate(own) if j != i]
            m = LBPHRecognizer().fit(rest)
            pid, d = m.best(r["crop"])
            lb_gen.append(d if pid == p else np.nan)
    lb_gen_clean = [d for d in lb_gen if not np.isnan(d)]
    ai_acc, ai_rev = calibrate_similarity(np.array(ai_gen), np.array(ai_imp))
    lb_acc, lb_rev = calibrate_distance(np.array(lb_gen_clean), np.array(lb_imp))
    th = Thresholds(ai_accept=round(ai_acc, 4), ai_review=round(ai_rev, 4),
                    lbph_accept=round(lb_acc, 2), lbph_review=round(lb_rev, 2),
                    source=f"calibrated on {len(enroll)} enrollment photos of {len(people)} people")
    th.save(out / "thresholds.json")
    json.dump({"ai_genuine": ai_gen, "ai_impostor": ai_imp, "lbph_genuine": lb_gen_clean, "lbph_impostor": lb_imp},
              open(out / "calibration_scores.json", "w"))
    print("thresholds:", th)

    # ---------- frozen test ----------
    ai = EmbeddingRecognizer().fit({p: [o["emb"] for o in by_person[p]] for p in people})
    lb = LBPHRecognizer().fit({p: [o["crop"] for o in by_person[p]] for p in people})
    tests = [r for r in rows if r["split"] == "test" and (r["group"] == "strangers" or r["person"] in people)]
    preds = []
    for r in tests:
        enrolled = r["group"] == "enrolled"
        base = {"file": r["file"], "person": r["person"], "enrolled": enrolled, "condition": r["condition"]}
        if r["status"] != "ok":
            for meth in ("AI", "LBPH"):
                preds.append({**base, "method": meth, "pred": "", "score": "", "decision": "NO_FACE",
                              "outcome": "no_face", "rank1_correct": False if enrolled else None,
                              "ms": None, "status": r["status"]})
            continue
        t0 = time.perf_counter(); pid, s = ai.best(r["emb"]); t_ai = (time.perf_counter() - t0) * 1000
        d = band_similarity(s, th.ai_accept, th.ai_review)
        preds.append({**base, "method": "AI", "pred": pid, "score": round(s, 4), "decision": d,
                      "outcome": outcome(enrolled, r["person"], pid, d),
                      "rank1_correct": (pid == r["person"]) if enrolled else None,
                      "ms": r["detect_ms"] + r["emb_ms"] + t_ai, "status": "ok"})
        t0 = time.perf_counter(); pid, s = lb.best(r["crop"]); t_lb = (time.perf_counter() - t0) * 1000
        d = band_distance(s, th.lbph_accept, th.lbph_review)
        preds.append({**base, "method": "LBPH", "pred": pid, "score": round(s, 2), "decision": d,
                      "outcome": outcome(enrolled, r["person"], pid, d),
                      "rank1_correct": (pid == r["person"]) if enrolled else None,
                      "ms": r["detect_ms"] + t_lb, "status": "ok"})

    with open(out / "predictions.csv", "w", newline="") as f:
        keys = ["file", "person", "enrolled", "condition", "method", "pred", "score", "decision", "outcome",
                "rank1_correct", "ms", "status"]
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for p in preds:
            w.writerow({k: (round(p[k], 1) if k == "ms" and p[k] is not None else p[k]) for k in keys})

    metrics = {}
    for meth in ("AI", "LBPH"):
        mp = [p for p in preds if p["method"] == meth]
        s = summarize(mp)
        enr = [p for p in mp if p["enrolled"]]
        s["rank1_ci95_by_person"] = grouped_bootstrap_ci([float(p["rank1_correct"]) for p in enr],
                                                         [p["person"] for p in enr])
        s["auto_checkin_ci95_by_person"] = grouped_bootstrap_ci(
            [float(p["outcome"] == "correct_accept") for p in enr], [p["person"] for p in enr])
        s["by_condition"] = {}
        for c in CONDITIONS + ["other"]:
            cp = [p for p in enr if p["condition"] == c]
            if cp:
                s["by_condition"][c] = {"n": len(cp),
                                        "rank1": float(np.mean([p["rank1_correct"] for p in cp])),
                                        "auto": float(np.mean([p["outcome"] == "correct_accept" for p in cp])),
                                        "review": float(np.mean([p["outcome"] == "review" for p in cp]))}
        metrics[meth] = s

    # ---------- robustness on aligned crops / embeddings of 'normal' test photos ----------
    rob = {"AI": {}, "LBPH": {}}
    normal = [r for r in tests if r["group"] == "enrolled" and r["status"] == "ok" and r["condition"] == "normal"]
    for kind in ["clean", "dark", "blur", "noise", "mask"]:
        a_ok, l_ok, a_auto, l_auto, n = 0, 0, 0, 0, 0
        for k, r in enumerate(normal):
            img = load_image_path(r["path"])
            if kind == "clean":
                rgb = img.rgb
            else:
                rgb = np.stack([corrupt(img.rgb[..., ch], kind, k) for ch in range(3)], axis=-1)
            li = LoadedImage(rgb=np.ascontiguousarray(rgb), gray=cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
            n += 1
            try:
                face = vision.detect_single_face(li)
            except InputError:
                continue                                    # counts as failure for both
            pid, s = ai.best(vision.embed(li, face))
            a_ok += pid == r["person"]; a_auto += (pid == r["person"] and s >= th.ai_accept)
            pid, d = lb.best(vision.aligned_gray_crop(li, face))
            l_ok += pid == r["person"]; l_auto += (pid == r["person"] and d <= th.lbph_accept)
        if n:
            rob["AI"][kind] = {"n": n, "rank1": a_ok / n, "auto": a_auto / n}
            rob["LBPH"][kind] = {"n": n, "rank1": l_ok / n, "auto": l_auto / n}
    metrics["robustness"] = rob
    metrics["thresholds"] = th.__dict__
    metrics["data"] = {
        "people_enrolled": len(people),
        "strangers": len({r["person"] for r in rows if r["group"] == "strangers"}),
        "images_total": len(rows),
        "enroll_usable": len(enroll),
        "detect_fail": {k: sum(1 for r in rows if r["status"] == k) for k in {r["status"] for r in rows} if k != "ok"},
    }
    json.dump(metrics, open(out / "metrics.json", "w"), indent=2, default=float)
    print(json.dumps({m: {k: v for k, v in metrics[m].items() if not isinstance(v, dict)} for m in ("AI", "LBPH")},
                     indent=2, default=float))

    import make_figures  # noqa: E402
    make_figures.main(out)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
