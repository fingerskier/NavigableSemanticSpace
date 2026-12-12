"""How much of the reference geometry and of the curated hierarchy survives a projection."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.manifold import trustworthiness

from .data import Vocabulary
from .project import dequantize, quantize


def _knn(dist: np.ndarray, k: int) -> np.ndarray:
    d = dist.copy()
    np.fill_diagonal(d, np.inf)
    return np.argsort(d, 1)[:, :k]


def cosine_dist(x: np.ndarray) -> np.ndarray:
    return 1 - x @ x.T


def euclid_dist(z: np.ndarray) -> np.ndarray:
    sq = (z * z).sum(1)
    return np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * z @ z.T, 0))


def knn_recall(d_ref: np.ndarray, d_low: np.ndarray, k: int = 10) -> float:
    a, b = _knn(d_ref, k), _knn(d_low, k)
    return float(np.mean([len(set(a[i]) & set(b[i])) / k for i in range(len(a))]))


def family_precision(d: np.ndarray, vocab: Vocabulary, k: int = 5) -> float:
    """Of each concept's k nearest neighbours, the share that are its parent, child or sibling."""
    nn = _knn(d, k)
    return float(np.mean([len(set(nn[i]) & vocab.family(i)) / k for i in range(len(vocab))]))


def domain_purity(d: np.ndarray, vocab: Vocabulary, k: int = 10) -> float:
    nn = _knn(d, k)
    dom = np.array([vocab.domain(i) for i in range(len(vocab))])
    return float(np.mean(dom[nn] == dom[:, None]))


def evaluate(x_ref: np.ndarray, z: np.ndarray, vocab: Vocabulary, bits: int = 8) -> dict:
    d_ref, d_low = cosine_dist(x_ref), euclid_dist(z)
    iu = np.triu_indices(len(z), 1)
    q = quantize(z, bits)
    zq = dequantize(q, bits)
    d_q = euclid_dist(zq)
    uniq = len({row.tobytes() for row in q})
    step = 2 / ((1 << bits) - 1)
    nn_dist = np.sort(d_low + np.eye(len(z)) * 1e9, 1)[:, 0]
    return {
        "knn_recall@10": knn_recall(d_ref, d_low, 10),
        "trustworthiness@10": float(trustworthiness(x_ref, z, n_neighbors=10, metric="cosine")),
        "spearman": float(spearmanr(d_ref[iu], d_low[iu]).statistic),
        "family_p@5": family_precision(d_low, vocab, 5),
        "domain_purity@10": domain_purity(d_low, vocab, 10),
        "collisions": len(z) - uniq,
        "knn_recall@10_quantized": knn_recall(d_ref, d_q, 10),
        "median_nn_gap_steps": float(np.median(nn_dist) / step),
    }


def reference_scores(x_ref: np.ndarray, vocab: Vocabulary) -> dict:
    d = cosine_dist(x_ref)
    return {"family_p@5": family_precision(d, vocab, 5), "domain_purity@10": domain_purity(d, vocab, 10)}
