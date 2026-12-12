"""Frozen sentence encoder (the high-dimensional reference geometry)."""
from __future__ import annotations

import hashlib

import numpy as np

from . import CACHE

MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # 384-d; same weights run in-browser via transformers.js
_model = None


def embed(texts: list[str], tag: str = "") -> np.ndarray:
    """L2-normalised embeddings, cached on disk by content hash."""
    global _model
    key = hashlib.sha1(("\n".join(texts) + MODEL).encode()).hexdigest()[:16]
    path = CACHE / f"emb_{tag}_{key}.npy"
    if path.exists():
        return np.load(path)
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(MODEL)
    x = _model.encode(texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False)
    x = np.asarray(x, dtype=np.float32)
    CACHE.mkdir(exist_ok=True)
    np.save(path, x)
    return x
