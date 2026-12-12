"""Experiment 002 - explicit versus learned versus hybrid geometry, all in four dimensions.

    uv run python experiments/002-axes/run.py
"""
import json
from pathlib import Path

import numpy as np

from nss.data import load_lexicon, load_vocabulary
from nss.embed import embed
from nss.metrics import _knn, euclid_dist, evaluate
from nss.project import explicit_directions, fit_explicit, fit_hybrid, fit_neural, fit_pca

HERE = Path(__file__).parent
vocab = load_vocabulary()
lex = load_lexicon(20000, set(vocab.labels))
X_lex, X_voc = embed(lex, "lex"), embed(vocab.labels, "vocab")
labels = np.array(vocab.labels)

spaces = {
    "explicit": fit_explicit(X_lex),
    "hybrid": fit_hybrid(X_lex, 4, ["concrete", "animate"]),
    "pca": fit_pca(X_lex, 4, isotropic=False),
    "neural": fit_neural(X_lex, 4, epochs=400),
}
out = {"spaces": {}}
for name, proj in spaces.items():
    z = proj.encode(X_voc)
    axes = []
    for a, axis_name in enumerate(proj.names):
        order = np.argsort(z[:, a])
        axes.append({"axis": axis_name, "low": labels[order[:8]].tolist(), "high": labels[order[-8:]][::-1].tolist()})
    out["spaces"][name] = {"metrics": evaluate(X_voc, z, vocab), "axes": axes,
                           "axis_correlation": np.corrcoef(z.T).round(3).tolist()}
    print(name, json.dumps(out["spaces"][name]["metrics"]))

# Are the four named directions actually distinct? (cosine between direction vectors)
e = explicit_directions(["concrete", "dynamic", "animate", "positive"])
out["explicit_direction_cosines"] = (e.T @ e).round(3).tolist()

# How much variance of the reference space do four axes hold?
xc = X_lex - X_lex.mean(0)
total = (xc**2).sum()
out["variance_explained"] = {
    "explicit": float(((xc @ np.linalg.qr(e)[0]) ** 2).sum() / total),
    "pca": float(((xc @ spaces["pca"].W) ** 2).sum() / total),
}

# Consistency: do independently trained neural spaces agree on who is near whom?
def nn_sets(z):
    return [set(r) for r in _knn(euclid_dist(z), 10)]

runs = [nn_sets(fit_neural(X_lex, 4, epochs=400, seed=s).encode(X_voc)) for s in (1, 2, 3)]
jac = [np.mean([len(a & b) / len(a | b) for a, b in zip(runs[i], runs[j])]) for i, j in ((0, 1), (0, 2), (1, 2))]
out["neural_seed_consistency_jaccard@10"] = float(np.mean(jac))

# Generalisation: the vocabulary above was never seen while fitting. Compare with fitting on it.
both = np.concatenate([X_lex, X_voc])
out["generalisation"] = {
    "neural_unseen_knn_recall@10": out["spaces"]["neural"]["metrics"]["knn_recall@10"],
    "neural_seen_knn_recall@10": evaluate(X_voc, fit_neural(both, 4, epochs=400).encode(X_voc), vocab)["knn_recall@10"],
    "pca_unseen_knn_recall@10": out["spaces"]["pca"]["metrics"]["knn_recall@10"],
    "pca_seen_knn_recall@10": evaluate(X_voc, fit_pca(both, 4, isotropic=False).encode(X_voc), vocab)["knn_recall@10"],
}
(HERE / "results.json").write_text(json.dumps(out, indent=1))
for k in ("explicit_direction_cosines", "variance_explained", "neural_seed_consistency_jaccard@10", "generalisation"):
    print(k, out[k])
for name, s in out["spaces"].items():
    for ax in s["axes"]:
        print(name, ax["axis"], "LOW", ax["low"][:6], "HIGH", ax["high"][:6])
