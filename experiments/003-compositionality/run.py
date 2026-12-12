"""Experiment 003 - compositional meaning: one point versus a structure, at a stated bit budget.

Part A  How far apart does a sentence embedding place a proposition and its reversal / negation?
Part B  Can (subject, relation, object, polarity) be read back out of a single sentence vector?
        A probe is trained on random propositions and tested on held-out real ones, with the
        vector kept at full precision and squeezed to k principal components at 8 bits each.
        The NSS structure for the same proposition is 2 landmarks x 32 bits + 8 bits = 72 bits
        and is decoded by nearest-landmark lookup.

    uv run python experiments/003-compositionality/run.py
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from nss import SEED
from nss.data import load_relations, load_vocabulary
from nss.embed import embed
from nss.project import dequantize, quantize
from nss.propositions import minimal_pairs, render
from nss.space import canonical

HERE = Path(__file__).parent
rng = np.random.default_rng(SEED)
vocab = load_vocabulary()
relations = load_relations()
rel_by_id = {r["id"]: r for r in relations}
rel_ids = [r["id"] for r in relations]
vi = vocab.index
pairs = minimal_pairs()
out = {}

# ---- Part A: minimal-pair similarity -------------------------------------------------
kinds = ["reversed", "negated", "negated_reversed"]
emb = {k: embed([p[k]["text"] for p in pairs if k in p], f"mp_{k}") for k in kinds}
orig_all = embed([p["original"]["text"] for p in pairs], "mp_original")
directed = np.array(["reversed" in p for p in pairs])
sims = {
    "reversed": (orig_all[directed] * emb["reversed"]).sum(1),
    "negated": (orig_all * emb["negated"]).sum(1),
    "negated_reversed": (orig_all[directed] * emb["negated_reversed"]).sum(1),
}
perm = rng.permutation(len(orig_all))
sims["unrelated"] = (orig_all * orig_all[perm]).sum(1)[perm != np.arange(len(perm))]
out["A_cosine_to_original"] = {k: {"mean": float(v.mean()), "p05": float(np.quantile(v, 0.05)), "p95": float(np.quantile(v, 0.95))} for k, v in sims.items()}
# Nearest neighbour of each original among every other sentence: how often is it a minimal pair?
pool_text = [p[k]["text"] for p in pairs for k in p]
pool_owner = np.array([i for i, p in enumerate(pairs) for _ in p])
pool_kind = np.array([k for p in pairs for k in p])
P = embed(pool_text, "mp_pool")
S = orig_all @ P.T
S[np.arange(len(pairs)), np.flatnonzero(pool_kind == "original")] = -1  # mask self
nn_idx = S.argmax(1)
is_own = pool_owner[nn_idx] == np.arange(len(pairs))
out["A_nearest_neighbour_is"] = {k: float(np.mean(is_own & (pool_kind[nn_idx] == k))) for k in kinds} | {"other_proposition": float(np.mean(~is_own))}
print(json.dumps(out, indent=1))

# ---- Part B: probing a single vector for its structure ------------------------------
test_props = [p[k]["prop"] for p in pairs for k in p]
held = {(s, r, t) for s, r, t, _ in test_props}
train_props = []
while len(train_props) < 60000:
    s, t = rng.choice(len(vocab), 2, replace=False)
    r = rel_ids[rng.integers(len(rel_ids))]
    prop = (vocab.labels[s], r, vocab.labels[t], bool(rng.integers(2)))
    if prop[:3] not in held:
        train_props.append(prop)


def targets(props):
    return torch.tensor([[vi[s], rel_ids.index(r), vi[t], int(n)] for s, r, t, n in props])


Xtr = embed([render(p, rel_by_id) for p in train_props], "probe_train")
Xte = embed([render(p, rel_by_id) for p in test_props], "probe_test")
Ytr, Yte = targets(train_props), targets(test_props)
HEADS = [len(vocab), len(rel_ids), len(vocab), 2]
dev = "cuda" if torch.cuda.is_available() else "cpu"


def probe(xtr: np.ndarray, xte: np.ndarray) -> dict:
    torch.manual_seed(SEED)
    net = nn.Sequential(nn.Linear(xtr.shape[1], 2048), nn.GELU(), nn.Linear(2048, sum(HEADS))).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    a, y = torch.from_numpy(xtr).to(dev), Ytr.to(dev)
    for _ in range(40):
        for idx in torch.randperm(len(a), device=dev).split(512):
            logits = net(a[idx]).split(HEADS, 1)
            loss = sum(nn.functional.cross_entropy(l, y[idx, h]) for h, l in enumerate(logits))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.no_grad():
        pred = torch.stack([l.argmax(1) for l in net(torch.from_numpy(xte).to(dev)).split(HEADS, 1)], 1).cpu()
    ok = pred == Yte
    return {"subject": ok[:, 0].float().mean().item(), "relation": ok[:, 1].float().mean().item(),
            "object": ok[:, 2].float().mean().item(), "polarity": ok[:, 3].float().mean().item(),
            "exact": ok.all(1).float().mean().item()}


rows = [{"representation": "sentence vector, 384 x float32", "bits": 384 * 32, **probe(Xtr, Xte)}]
mean = Xtr.mean(0)
_, _, vt = np.linalg.svd(Xtr - mean, full_matrices=False)
for k in (4, 9, 16, 32, 64, 128):
    ztr, zte = (Xtr - mean) @ vt[:k].T, (Xte - mean) @ vt[:k].T
    scale = 3 * ztr.std(0).max()
    q = lambda z: dequantize(quantize(z / scale))
    rows.append({"representation": f"sentence vector, {k} PCs x 8 bit", "bits": 8 * k, **probe(q(ztr), q(zte))})
    print(json.dumps(rows[-1]))

# NSS structure: quantised 4-D address per landmark, relation code + polarity + direction in one byte.
proj = canonical()
addr = quantize(proj.encode(embed(vocab.labels, "vocab")))
z = dequantize(addr)


def nss_decode(prop):
    s, r, t, n = prop
    back = [int(((z - z[vi[c]]) ** 2).sum(1).argmin()) for c in (s, t)]  # nearest landmark to each address
    return (vocab.labels[back[0]], r, vocab.labels[back[1]], n)


exact = float(np.mean([nss_decode(p) == p for p in test_props]))
rows.append({"representation": "NSS structure, 2 x 4-D 8-bit address + relation byte", "bits": 72,
             "subject": exact, "relation": 1.0, "object": exact, "polarity": 1.0, "exact": exact})
id_bits = int(np.ceil(np.log2(len(vocab)))) * 2 + int(np.ceil(np.log2(len(rel_ids)))) + 1
rows.append({"representation": "knowledge-graph triple, integer ids", "bits": id_bits,
             "subject": 1.0, "relation": 1.0, "object": 1.0, "polarity": 1.0, "exact": 1.0})
out["B_probe"] = {"n_train": len(train_props), "n_test": len(test_props), "rows": rows}
(HERE / "results.json").write_text(json.dumps(out, indent=1))
for r in rows:
    print(f"{r['bits']:>6} bits  exact={r['exact']:.3f} subj={r['subject']:.3f} rel={r['relation']:.3f} obj={r['object']:.3f} pol={r['polarity']:.3f}  {r['representation']}")
