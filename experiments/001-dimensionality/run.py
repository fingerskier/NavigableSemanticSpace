"""Experiment 001 - dimensional sufficiency.

How much of a 384-d sentence-embedding geometry survives in 2..64 dimensions, for a
held-out controlled vocabulary, under three projections fitted on a background lexicon?

    uv run python experiments/001-dimensionality/run.py
"""
import json
from pathlib import Path

import numpy as np

from nss.data import load_lexicon, load_vocabulary
from nss.embed import embed
from nss.metrics import evaluate, reference_scores
from nss.project import dequantize, fit_neural, fit_pca, fit_random, quantize

DIMS = [2, 3, 4, 6, 8, 16, 32, 64]
HERE = Path(__file__).parent

vocab = load_vocabulary()
lex = load_lexicon(20000, set(vocab.labels))
X_lex, X_voc = embed(lex, "lex"), embed(vocab.labels, "vocab")
ref = reference_scores(X_voc, vocab)
rows = []
for d in DIMS:
    fits = {"random": fit_random(X_lex, d), "pca": fit_pca(X_lex, d), "neural": fit_neural(X_lex, d)}
    for name, proj in fits.items():
        z = proj.encode(X_voc)
        row = {"dims": d, "method": name, **evaluate(X_voc, z, vocab)}
        if name == "neural":
            # Round trip through 8-bit addresses and the NN decoder: is the decoded embedding
            # closer to the original word than to any other word (vocabulary + lexicon)?
            pool = np.concatenate([X_voc, X_lex])
            xhat = proj.decode(dequantize(quantize(z)))
            row["roundtrip_top1"] = float(np.mean((xhat @ pool.T).argmax(1) == np.arange(len(z))))
            row["roundtrip_cos"] = float(np.mean((xhat * X_voc).sum(1)))
            zl = quantize(proj.encode(X_lex))
            row["lexicon_collisions"] = len(zl) - len({r.tobytes() for r in zl})
        rows.append(row)
        print(json.dumps(row))

(HERE / "results.json").write_text(json.dumps({"reference_384d": ref, "n_vocab": len(vocab), "n_lexicon": len(lex), "rows": rows}, indent=1))
print("reference", ref)
