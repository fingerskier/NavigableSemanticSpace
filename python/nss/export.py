"""Write the data the browser explorer loads: landmarks, four alternative 4-D spaces, encoders.

    uv run python -m nss.export
"""
from __future__ import annotations

import json

import numpy as np

from . import ROOT
from .data import load_lexicon, load_relations, load_triples, load_vocabulary
from .embed import MODEL, embed
from .project import fit_explicit, fit_hybrid, fit_pca, quantize
from .space import canonical

OUT = ROOT / "packages" / "explorer" / "public" / "data"
LEXICON_SIZE = 12000  # most frequent background words shipped as decode targets


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    vocab = load_vocabulary()
    lex_all = load_lexicon(20000, set(vocab.labels))
    X_lex, X_voc = embed(lex_all, "lex"), embed(vocab.labels, "vocab")
    lex = lex_all[:LEXICON_SIZE]
    neural = canonical()
    spaces = {
        "neural": (neural, "Learned", "Autoencoder trained to keep neighbours near. Best geometry, axes have no names."),
        "explicit": (fit_explicit(X_lex), "Explicit", "Four named axes, each the difference between two sets of pole words."),
        "hybrid": (fit_hybrid(X_lex, 4, ["concrete", "animate"]), "Hybrid", "Two named axes plus the two strongest directions they miss."),
        "pca": (fit_pca(X_lex, 4, isotropic=False), "PCA", "The four directions of greatest variance. Linear baseline."),
    }
    meta, coords, projectors = [], {}, {}
    for sid, (proj, name, desc) in spaces.items():
        meta.append({"id": sid, "name": name, "description": desc, "axes": proj.names})
        coords[sid] = quantize(proj.encode(X_voc)).tolist()
        quantize(proj.encode(X_lex[:LEXICON_SIZE])).tofile(OUT / f"lexicon.{sid}.bin")
        if sid != "neural":
            projectors[sid] = {"kind": "linear", "mean": proj.mean.round(6).tolist(),
                               "W": proj.W.round(6).tolist(), "scale": proj.scale.round(6).tolist()}
    # Neural encoder weights: three dense layers, float32, row-major [out, in] then bias.
    layers, blobs = [], []
    for layer in (neural.model.enc[0], neural.model.enc[2], neural.model.enc[4]):
        w = layer.weight.detach().cpu().numpy().astype("<f4")
        b = layer.bias.detach().cpu().numpy().astype("<f4")
        layers.append({"in": w.shape[1], "out": w.shape[0]})
        blobs += [w.tobytes(), b.tobytes()]
    (OUT / "encoder.neural.bin").write_bytes(b"".join(blobs))
    projectors["neural"] = {"kind": "mlp", "layers": layers, "activation": "gelu", "output": "tanh", "weights": "encoder.neural.bin"}

    rel = load_relations()
    code = {r["id"]: r["code"] for r in rel}
    vi = vocab.index
    space = {
        "version": "0.1",
        "dimensions": 4,
        "bits": 8,
        "embedder": MODEL,
        "spaces": meta,
        "landmarks": [{"label": l, "parent": p, "depth": d, "domain": vocab.domain(i)}
                      for i, (l, p, d) in enumerate(zip(vocab.labels, vocab.parent, vocab.depth))],
        "coords": coords,
        "relations": rel,
        "triples": [[vi[s], code[r], vi[t]] for s, r, t in load_triples()],
        "lexiconSize": len(lex),
    }
    (OUT / "space.json").write_text(json.dumps(space, separators=(",", ":")))
    (OUT / "lexicon.json").write_text(json.dumps(lex, separators=(",", ":")))
    (OUT / "projectors.json").write_text(json.dumps(projectors, separators=(",", ":")))
    # Parity fixture for the TypeScript encoder tests.
    probe = ["motor", "friction", "the motor is overheating", "a river in the forest", "justice"]
    fixture = {"texts": probe, "embeddings": embed(probe, "fixture").round(6).tolist(),
               "coords": {sid: quantize(p.encode(embed(probe, "fixture"))).tolist() for sid, (p, _, _) in spaces.items()}}
    (ROOT / "packages" / "core" / "test").mkdir(parents=True, exist_ok=True)
    (ROOT / "packages" / "core" / "test" / "fixture.json").write_text(json.dumps(fixture))
    for f in sorted(OUT.iterdir()):
        print(f"{f.stat().st_size:>9}  {f.name}")


if __name__ == "__main__":
    main()
