"""The canonical 4-D learned space used by experiments 003/004 and shipped to the explorer."""
from __future__ import annotations

import torch

from . import CACHE
from .data import load_lexicon, load_vocabulary
from .embed import embed
from .project import AutoEncoder, Neural, fit_neural

EPOCHS = 400


def canonical(d: int = 4) -> Neural:
    """Trained on the background lexicon only; the controlled vocabulary is never seen."""
    path = CACHE / f"canonical{d}.pt"
    if path.exists():
        model = AutoEncoder(d)
        model.load_state_dict(torch.load(path))
        model.eval().to("cuda" if torch.cuda.is_available() else "cpu")
        return Neural(model, [f"n{i + 1}" for i in range(d)])
    vocab = load_vocabulary()
    proj = fit_neural(embed(load_lexicon(20000, set(vocab.labels)), "lex"), d, epochs=EPOCHS)
    torch.save(proj.model.state_dict(), path)
    return proj
