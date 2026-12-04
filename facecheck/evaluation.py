"""Pure evaluation functions (no I/O), so they can be unit-tested with synthetic scores."""
from __future__ import annotations

import numpy as np

from .recognizers import ACCEPT, REVIEW, REJECT


def calibrate_similarity(genuine: np.ndarray, impostor: np.ndarray, margin: float = 0.01) -> tuple[float, float]:
    """Choose bands for a similarity score (higher = more similar).
    Policy (false accept costs more than false reject):
      accept = highest impostor score + margin  -> zero calibration false accepts
      review = 95th percentile of impostor scores -> ~5% of strangers go to review, rest rejected
    """
    impostor = np.asarray(impostor, float)
    accept = float(impostor.max() + margin)
    review = float(np.percentile(impostor, 95))
    return accept, min(review, accept)


def calibrate_distance(genuine: np.ndarray, impostor: np.ndarray, margin: float = 1.0) -> tuple[float, float]:
    """Same policy for a distance score (lower = more similar)."""
    impostor = np.asarray(impostor, float)
    accept = float(impostor.min() - margin)
    review = float(np.percentile(impostor, 5))
    return accept, max(review, accept)


def outcome(is_enrolled: bool, true_id: str | None, pred_id: str | None, decision: str) -> str:
    """Map one prediction to an outcome category used in every table."""
    if decision == "NO_FACE":
        return "no_face"
    if is_enrolled:
        if decision == ACCEPT:
            return "correct_accept" if pred_id == true_id else "wrong_person_accept"
        if decision == REVIEW:
            return "review"
        return "false_reject"
    # stranger (not enrolled)
    if decision == ACCEPT:
        return "stranger_accept"
    if decision == REVIEW:
        return "stranger_review"
    return "correct_reject"


def summarize(rows: list[dict]) -> dict:
    """rows: dicts with keys enrolled(bool), outcome(str), rank1_correct(bool|None), ms(float)."""
    enr = [r for r in rows if r["enrolled"]]
    stg = [r for r in rows if not r["enrolled"]]
    ne, ns = len(enr), len(stg)

    def frac(items, *names):
        return (sum(r["outcome"] in names for r in items) / len(items)) if items else float("nan")

    rank = [r["rank1_correct"] for r in enr if r["rank1_correct"] is not None]
    ms = [r["ms"] for r in rows if r.get("ms") is not None and r["outcome"] != "no_face"]
    out = {
        "n_enrolled_attempts": ne,
        "n_stranger_attempts": ns,
        "rank1_accuracy": float(np.mean(rank)) if rank else float("nan"),
        "auto_checkin_rate": frac(enr, "correct_accept"),
        "wrong_person_accept_rate": frac(enr, "wrong_person_accept"),
        "review_rate_enrolled": frac(enr, "review"),
        "false_reject_rate": frac(enr, "false_reject", "no_face"),
        "no_face_rate_enrolled": frac(enr, "no_face"),
        "stranger_accept_rate": frac(stg, "stranger_accept"),
        "stranger_review_rate": frac(stg, "stranger_review"),
        "stranger_reject_rate": frac(stg, "correct_reject", "no_face"),
        "median_ms": float(np.median(ms)) if ms else float("nan"),
        "mean_ms": float(np.mean(ms)) if ms else float("nan"),
    }
    # Selective risk (CV deck): error rate among cases the system decided on its own
    auto = [r for r in rows if r["outcome"] in
            ("correct_accept", "wrong_person_accept", "false_reject", "stranger_accept", "correct_reject")]
    wrong = [r for r in auto if r["outcome"] in ("wrong_person_accept", "false_reject", "stranger_accept")]
    out["coverage"] = len(auto) / len(rows) if rows else float("nan")
    out["selective_error"] = len(wrong) / len(auto) if auto else float("nan")
    return out


def bootstrap_ci(values: list[float] | np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    v = np.asarray(values, float)
    if len(v) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n, len(v)), replace=True).mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def grouped_bootstrap_ci(values: list[float], groups: list[str], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """Resample people, not photos: photos of the same person are not independent."""
    rng = np.random.default_rng(seed)
    g = np.asarray(groups)
    v = np.asarray(values, float)
    uniq = np.unique(g)
    if len(uniq) == 0:
        return float("nan"), float("nan")
    idx = {u: np.where(g == u)[0] for u in uniq}
    stats = []
    for _ in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        sel = np.concatenate([idx[p] for p in pick])
        stats.append(v[sel].mean())
    return float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))
