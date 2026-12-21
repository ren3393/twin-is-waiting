"""Turns generic embeddings into a "same animal" measure and scores it."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh


def normalize(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)


@dataclass(frozen=True)
class Projection:
    mean: np.ndarray
    matrix: np.ndarray

    def apply(self, vectors: np.ndarray) -> np.ndarray:
        return normalize((normalize(vectors) - self.mean) @ self.matrix)


def fit(first: np.ndarray, second: np.ndarray, size: int, shrink: float) -> Projection:
    """Linear discriminant analysis with one class per animal and two photos each.

    Directions that change between two photos of one animal (pose, background) are damped, and those that
    differ between animals (coat, face) are kept. It is a closed formula, so it needs no tuning loop.
    """
    first, second = normalize(first), normalize(second)
    mean = np.concatenate([first, second]).mean(0)
    difference, centre = (first - second) / np.sqrt(2), (first + second) / np.sqrt(2) - np.sqrt(2) * mean
    within, between = difference.T @ difference / len(first), centre.T @ centre / len(first)
    within = (1 - shrink) * within + shrink * np.trace(within) / len(within) * np.eye(len(within))
    values, vectors = eigh(between, within)
    chosen = np.argsort(values)[::-1][:size]
    return Projection(mean.astype(np.float32), vectors[:, chosen].astype(np.float32))


def ranks(queries: np.ndarray, gallery: np.ndarray) -> np.ndarray:
    """Place of the right animal (0 is first) when row i of both belongs to the same animal."""
    similarity = queries @ gallery.T
    return (similarity > similarity.diagonal()[:, None]).sum(1)


def same_group(queries: np.ndarray, gallery: np.ndarray, groups: np.ndarray, smallest: int = 5) -> tuple[float, float, int]:
    """Recall@1 when every candidate comes from the same rescuer, and so often from the same room, next to chance.

    A model that recognizes backgrounds instead of animals falls to chance here.
    """
    hits, chances = [], []
    for group in np.unique(groups):
        rows = np.flatnonzero(groups == group)
        if len(rows) >= smallest:
            hits.extend(ranks(queries[rows], gallery[rows]) == 0)
            chances.extend([1 / len(rows)] * len(rows))
    return (float(np.mean(hits)), float(np.mean(chances)), len(hits)) if hits else (0.0, 0.0, 0)


def recall(places: np.ndarray, top: int) -> float:
    return float((places < top).mean())
