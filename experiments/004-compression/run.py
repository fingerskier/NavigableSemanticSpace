"""Experiment 004 - semantic compression, and what coordinates buy over arbitrary identifiers.

Part A  Size of the same propositions in six formats (bytes and LLM tokens), plus dictionary cost.
Part B  Resolution: keep only the top b bits of each address component. What does the receiver get?
Part C  Channel noise: flip bits at random. How wrong, semantically, is the decoded concept?
        Both compared against integer ids (random order, and hierarchy/DFS order).
Part D  Open vocabulary: words absent from the dictionary, sent as addresses anyway.

    uv run python experiments/004-compression/run.py
"""
import json
import re
from pathlib import Path

import numpy as np
import tiktoken

from nss import SEED
from nss.data import load_lexicon, load_relations, load_triples, load_vocabulary
from nss.embed import embed
from nss.project import quantize
from nss.propositions import render
from nss.space import canonical

HERE = Path(__file__).parent
rng = np.random.default_rng(SEED)
vocab = load_vocabulary()
N = len(vocab)
vi = vocab.index
relations = load_relations()
rel = {r["id"]: r for r in relations}
triples = load_triples()
enc = tiktoken.get_encoding("cl100k_base")
tok = lambda s: len(enc.encode(s))
out = {}

# ---- Part A: size ---------------------------------------------------------------------
STOP = {"is", "a", "an", "the", "of", "in", "for", "to", "kind"}


def shorthand(text: str) -> str:
    words = [w for w in text.split() if w not in STOP]
    return " ".join(w[0] + re.sub(r"[aeiou]", "", w[1:]) for w in words)


addr = quantize(canonical().encode(embed(vocab.labels, "vocab")))
formats = {k: {"bytes": [], "tokens": []} for k in
           ["natural language", "orthographic shorthand", "semantic shorthand", "NSS as JSON text"]}
for s, r, t in triples:
    nl = render((s, r, t, False), rel)
    js = json.dumps({"l": [addr[vi[s]].tolist(), addr[vi[t]].tolist()], "c": [[0, 1, rel[r]["code"]]]}, separators=(",", ":"))
    for name, text in (("natural language", nl), ("orthographic shorthand", shorthand(nl)),
                       ("semantic shorthand", f"{s} >{r}> {t}"), ("NSS as JSON text", js)):
        formats[name]["bytes"].append(len(text.encode()))
        formats[name]["tokens"].append(tok(text))
table = [{"format": k, "bytes": float(np.mean(v["bytes"])), "tokens": float(np.mean(v["tokens"]))} for k, v in formats.items()]
id_bits = 2 * int(np.ceil(np.log2(N))) + int(np.ceil(np.log2(len(relations)))) + 1
table += [
    {"format": "sentence embedding, 384 x float32", "bytes": 1536.0, "tokens": None},
    {"format": "sentence embedding, 384 x int8", "bytes": 384.0, "tokens": None},
    {"format": "NSS binary (2 counts + 2 x 4-byte address + 3-byte connection)", "bytes": 13.0, "tokens": None},
    {"format": "knowledge-graph ids (bit-packed)", "bytes": id_bits / 8, "tokens": None},
]
dictionary = sum(len(l.encode()) + 1 + 4 for l in vocab.labels) + sum(len(r["template"].encode()) + 2 for r in relations)
nl_bytes = table[0]["bytes"]
out["A_size"] = {"table": table, "dictionary_bytes": dictionary,
                 "break_even_messages_vs_natural_language": dictionary / (nl_bytes - 13.0),
                 "example": {"text": render(triples[0] + (False,), rel), "shorthand": shorthand(render(triples[0] + (False,), rel))}}

# ---- shared decoders ------------------------------------------------------------------
X = embed(vocab.labels, "vocab")
cos = X @ X.T
dom = np.array([vocab.domain(i) for i in range(N)])
fam = [vocab.family(i) | {i} for i in range(N)]
anc = [set(vocab.ancestors(i)) | {i} for i in range(N)]
A = addr.astype(np.int32)


def nearest(points: np.ndarray) -> np.ndarray:
    return ((points[:, None, :] - A[None]) ** 2).sum(-1).argmin(1)


def dfs_order() -> np.ndarray:
    return np.arange(N)  # concepts.txt is already written in depth-first order


ID_BITS = int(np.ceil(np.log2(N)))
ids = {"ids, random order": rng.permutation(N), "ids, hierarchy order": dfs_order()}


def score(true: np.ndarray, got: np.ndarray) -> dict:
    return {"exact": float(np.mean(true == got)), "mean_cosine": float(cos[true, got].mean()),
            "same_family": float(np.mean([g in fam[t] for t, g in zip(true, got)])),
            "same_domain": float(np.mean(dom[true] == dom[got])),
            # abstraction proper: the receiver got the concept itself or something more general
            "self_or_ancestor": float(np.mean([g in anc[t] for t, g in zip(true, got)]))}


# ---- Part B: resolution by truncation --------------------------------------------------
everyone = np.arange(N)
rows = []
for bits in (8, 6, 5, 4, 3, 2, 1):
    drop = 8 - bits
    centre = ((A >> drop) << drop) + ((1 << drop) >> 1)  # receiver assumes the middle of the cell
    rows.append({"scheme": "4-D address", "bits_per_concept": 4 * bits, **score(everyone, nearest(centre))})
for name, code in ids.items():
    inv = np.argsort(code)
    for bits in (9, 8, 7, 6, 5, 4, 3):
        drop = ID_BITS - bits
        guess = np.minimum(((code >> drop) << drop) + ((1 << drop) >> 1), N - 1)
        rows.append({"scheme": name, "bits_per_concept": bits, **score(everyone, inv[guess])})
out["B_resolution"] = rows

# ---- Part C: bit-flip noise ------------------------------------------------------------
TRIALS = 200
noise = []
for p in (0.005, 0.02, 0.05, 0.1):
    true = np.tile(everyone, TRIALS)
    flips = rng.random((len(true), 4, 8)) < p
    mask = (flips * (1 << np.arange(8))).sum(-1)
    noise.append({"scheme": "4-D address (32 bits)", "bit_error_rate": p, **score(true, nearest(A[true] ^ mask))})
    for name, code in ids.items():
        inv = np.argsort(code)
        m = ((rng.random((len(true), ID_BITS)) < p) * (1 << np.arange(ID_BITS))).sum(-1)
        got = code[true] ^ m
        got = np.where(got < N, got, rng.integers(N, size=len(got)))  # invalid id: receiver can only guess
        noise.append({"scheme": f"{name} ({ID_BITS} bits)", "bit_error_rate": p, **score(true, inv[got])})
out["C_noise"] = noise
out["chance"] = score(everyone, rng.permutation(N))

# ---- Part D: concepts the dictionary has never seen ------------------------------------
# Two senders, both holding the sentence encoder, meet a word that is not a landmark.
#   coordinate sender: projects the word to 4-D and sends the address (no landmark table needed);
#                      the receiver takes the nearest landmark.
#   id sender:         also holds the landmark table, picks the nearest landmark in the full
#                      384-d space, and sends its 9-bit id. This is "best_possible" below.
lex = load_lexicon(20000, set(vocab.labels))[:3000]
XL = embed(lex, "lex3000")
sim = XL @ X.T
got = nearest(quantize(canonical().encode(XL)).astype(np.int32))
rows_d = np.arange(len(lex))
out["D_open_vocabulary"] = {
    "n_unseen_words": len(lex),
    "cosine_to_decoded_landmark": float(sim[rows_d, got].mean()),
    "cosine_to_best_possible_landmark": float(sim.max(1).mean()),
    "cosine_to_random_landmark": float(sim.mean()),
    "decoded_is_best_landmark": float(np.mean(got == sim.argmax(1))),
    "decoded_in_top10_landmarks": float(np.mean([g in r for g, r in zip(got, np.argsort(-sim, 1)[:, :10])])),
    "examples": [{"word": lex[i], "decoded": vocab.labels[got[i]], "best": vocab.labels[sim[i].argmax()]} for i in range(0, 3000, 250)],
}

(HERE / "results.json").write_text(json.dumps(out, indent=1))
for r in table:
    print(f"{r['bytes']:>8.1f} B  {r['tokens'] if r['tokens'] is None else round(r['tokens'], 1)!s:>6} tok  {r['format']}")
print("dictionary", dictionary, "break-even", out["A_size"]["break_even_messages_vs_natural_language"], out["A_size"]["example"])
for r in rows + noise:
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
print("chance", out["chance"])
print(json.dumps(out["D_open_vocabulary"], indent=1))
