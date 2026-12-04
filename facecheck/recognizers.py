"""The two recognisers compared in the experiment, behind one interface.

Both return (best_person_id, score) and a decision in {ACCEPT, REVIEW, REJECT}.
- EmbeddingRecognizer (AI):  cosine similarity to each enrolled person's
  mean embedding (template). Higher = more similar.
- LBPHRecognizer (baseline): OpenCV Local Binary Pattern Histograms, a
  classical hand-crafted texture method. Lower distance = more similar.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

ACCEPT, REVIEW, REJECT = "ACCEPT", "REVIEW", "REJECT"


@dataclass
class Match:
    person_id: str | None
    score: float
    decision: str


def band_similarity(sim: float, accept: float, review: float) -> str:
    """Three-band decision for a similarity score (higher is better)."""
    if not (review <= accept):
        raise ValueError("review threshold must be <= accept threshold")
    if sim >= accept:
        return ACCEPT
    if sim >= review:
        return REVIEW
    return REJECT


def band_distance(dist: float, accept: float, review: float) -> str:
    """Three-band decision for a distance score (lower is better)."""
    if not (accept <= review):
        raise ValueError("accept distance must be <= review distance")
    if dist <= accept:
        return ACCEPT
    if dist <= review:
        return REVIEW
    return REJECT


class EmbeddingRecognizer:
    name = "AI: dlib ResNet embedding + cosine"

    def __init__(self):
        self.ids: list[str] = []
        self.templates: np.ndarray | None = None

    def fit(self, embeddings: dict[str, list[np.ndarray]]) -> "EmbeddingRecognizer":
        self.ids = sorted(embeddings)
        T = []
        for pid in self.ids:
            m = np.mean(np.stack(embeddings[pid]), axis=0)
            T.append(m / (np.linalg.norm(m) + 1e-12))
        self.templates = np.stack(T)
        return self

    def scores(self, emb: np.ndarray) -> np.ndarray:
        return self.templates @ emb            # cosine (both unit-norm)

    def best(self, emb: np.ndarray) -> tuple[str, float]:
        s = self.scores(emb)
        i = int(np.argmax(s))
        return self.ids[i], float(s[i])

    def match(self, emb: np.ndarray, accept: float, review: float) -> Match:
        pid, sim = self.best(emb)
        return Match(pid, sim, band_similarity(sim, accept, review))


class LBPHRecognizer:
    name = "Baseline: OpenCV LBPH"

    def __init__(self):
        self.model = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
        self.labels: list[str] = []

    def fit(self, crops: dict[str, list[np.ndarray]]) -> "LBPHRecognizer":
        self.labels = sorted(crops)
        X, y = [], []
        for i, pid in enumerate(self.labels):
            for c in crops[pid]:
                X.append(c)
                y.append(i)
        self.model.train(X, np.array(y, dtype=np.int32))
        return self

    def best(self, crop: np.ndarray) -> tuple[str, float]:
        label, dist = self.model.predict(crop)
        return self.labels[label], float(dist)

    def match(self, crop: np.ndarray, accept: float, review: float) -> Match:
        pid, dist = self.best(crop)
        return Match(pid, dist, band_distance(dist, accept, review))
