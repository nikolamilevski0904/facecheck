import numpy as np
import pytest

from facecheck.evaluation import calibrate_distance, calibrate_similarity, outcome, summarize
from facecheck.recognizers import (ACCEPT, REJECT, REVIEW, EmbeddingRecognizer, LBPHRecognizer,
                                   band_distance, band_similarity)


@pytest.mark.cat("boundary")
@pytest.mark.parametrize("sim,expected", [(0.95, ACCEPT), (0.93, ACCEPT), (0.9299, REVIEW),
                                          (0.90, REVIEW), (0.8999, REJECT)])
def test_similarity_bands(sim, expected):
    """Similarity exactly at a threshold falls in the higher band; just below falls to the next."""
    assert band_similarity(sim, accept=0.93, review=0.90) == expected


@pytest.mark.cat("boundary")
@pytest.mark.parametrize("d,expected", [(10, ACCEPT), (60, ACCEPT), (60.01, REVIEW), (80, REVIEW), (80.01, REJECT)])
def test_distance_bands(d, expected):
    """LBPH distance bands mirror the similarity bands (lower = better)."""
    assert band_distance(d, accept=60, review=80) == expected


@pytest.mark.cat("invalid input")
def test_inverted_thresholds_rejected():
    """A misconfiguration with review > accept raises instead of silently accepting."""
    with pytest.raises(ValueError):
        band_similarity(0.9, accept=0.8, review=0.85)


@pytest.mark.cat("normal")
def test_embedding_recognizer_identifies(basis):
    """Template matching returns the right person for a slightly noisy embedding."""
    people, _ = basis
    rec = EmbeddingRecognizer().fit({p: [v] for p, v in people.items()})
    rng = np.random.default_rng(3)
    q = people["P02"] + rng.normal(0, 0.02, 128).astype(np.float32)
    pid, sim = rec.best(q / np.linalg.norm(q))
    assert pid == "P02" and sim > 0.9


@pytest.mark.cat("exceptional")
def test_stranger_gets_low_similarity(basis):
    """An embedding unlike every enrolled template is rejected."""
    people, stranger = basis
    rec = EmbeddingRecognizer().fit({p: [v] for p, v in people.items()})
    assert rec.match(stranger, 0.93, 0.90).decision == REJECT


@pytest.mark.cat("normal")
def test_lbph_identifies_texture():
    """LBPH baseline trains and identifies two clearly different synthetic textures."""
    rng = np.random.default_rng(0)
    a = [np.clip(rng.normal(60, 10, (112, 112)), 0, 255).astype(np.uint8) for _ in range(3)]
    b = [np.tile(np.uint8([0, 255]), (112, 56)) for _ in range(3)]
    rec = LBPHRecognizer().fit({"A": a, "B": b})
    assert rec.best(b[0])[0] == "B"


@pytest.mark.cat("normal")
def test_calibration_has_zero_calibration_false_accepts():
    """Chosen accept threshold accepts none of the calibration impostor scores."""
    rng = np.random.default_rng(0)
    gen, imp = rng.normal(0.96, 0.01, 50), rng.normal(0.85, 0.03, 200)
    acc, rev = calibrate_similarity(gen, imp)
    assert (imp >= acc).sum() == 0 and rev <= acc
    dacc, drev = calibrate_distance(rng.normal(40, 5, 50), rng.normal(90, 8, 200))
    assert dacc <= drev


@pytest.mark.cat("normal")
def test_outcome_mapping():
    """Each (enrolled?, prediction, decision) maps to exactly one reported outcome."""
    assert outcome(True, "P01", "P01", ACCEPT) == "correct_accept"
    assert outcome(True, "P01", "P02", ACCEPT) == "wrong_person_accept"
    assert outcome(True, "P01", "P01", REVIEW) == "review"
    assert outcome(True, "P01", "P01", REJECT) == "false_reject"
    assert outcome(False, None, "P01", ACCEPT) == "stranger_accept"
    assert outcome(False, None, "P01", REJECT) == "correct_reject"
    assert outcome(True, "P01", None, "NO_FACE") == "no_face"


@pytest.mark.cat("normal")
def test_summary_metrics_match_hand_count():
    """Metric code matches a hand-computed example (4 enrolled + 2 stranger attempts)."""
    rows = [
        {"enrolled": True, "outcome": "correct_accept", "rank1_correct": True, "ms": 100},
        {"enrolled": True, "outcome": "review", "rank1_correct": True, "ms": 100},
        {"enrolled": True, "outcome": "false_reject", "rank1_correct": False, "ms": 100},
        {"enrolled": True, "outcome": "correct_accept", "rank1_correct": True, "ms": 300},
        {"enrolled": False, "outcome": "correct_reject", "rank1_correct": None, "ms": 100},
        {"enrolled": False, "outcome": "stranger_accept", "rank1_correct": None, "ms": 100},
    ]
    s = summarize(rows)
    assert s["auto_checkin_rate"] == 0.5
    assert s["rank1_accuracy"] == 0.75
    assert s["stranger_accept_rate"] == 0.5
    assert s["review_rate_enrolled"] == 0.25
    assert s["coverage"] == 5 / 6
    assert s["selective_error"] == 2 / 5
    assert s["median_ms"] == 100
