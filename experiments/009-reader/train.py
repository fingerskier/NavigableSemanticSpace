"""Experiment 009, part 2 - train a small sentence -> structure reader and score it.

The reader is MiniLM (22M parameters, fine-tuned) with two proposition slots. Each slot gives a
relation (or "none"), a negation flag, and a source and target concept. The concept is read out
four ways from the same slot vector, so they can be compared on equal terms:

    ids      487-way classification
    emb      a 384-d vector, decoded to the nearest label in MiniLM space
    bytes    the 4-D address as four 8-bit digits, decoded to the nearest landmark
    xyz      the 4-D coordinate by regression, decoded to the nearest landmark

    uv run python experiments/009-reader/train.py             # three seeds -> results.json
    uv run python experiments/009-reader/train.py breakdown   # how the saved reader fails -> breakdown.json
    uv run python experiments/009-reader/train.py no-real     # one run on synthetic sentences only -> ablation_no_real.json
"""
import importlib.util
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from nss import SEED
from nss.data import load_relations, load_vocabulary, normalize_relation
from nss.embed import MODEL, embed
from nss.project import dequantize, quantize
from nss.space import canonical

HERE = Path(__file__).parent
DATA = HERE / "data"
E8 = HERE.parent / "008-llm-encoder"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
K = 2
HEADS = ["ids", "emb", "bytes", "xyz"]
SEEDS = [SEED, SEED + 1, SEED + 2]
EPOCHS = 12

vocab = load_vocabulary()
vi = vocab.index
relations = load_relations()
rel = {r["id"]: r for r in relations}
REL = [r["id"] for r in relations]
NONE = len(REL)
V = len(vocab)

lab_emb = torch.tensor(embed(vocab.labels, "vocab"), device=DEV)
addr = quantize(canonical().encode(embed(vocab.labels, "vocab")))  # (V, 4) bytes: the landmark addresses
coords = torch.tensor(dequantize(addr), dtype=torch.float32, device=DEV)
addr_t = torch.tensor(addr.astype(np.int64), device=DEV)


def canon(p) -> tuple:
    s, r, t, neg = p
    r = normalize_relation(vocab, s, r, t)
    if not rel[r]["directed"]:
        s, t = sorted((s, t))
    return (s, r, t, bool(neg))


# ---- data ----------------------------------------------------------------------------
def load_sets():
    rows = [json.loads(l) for l in (DATA / "synthetic.jsonl").read_text().splitlines()]
    order = np.random.default_rng(SEED).permutation(len(rows))  # the same order corpus.py check reads back
    test = [rows[k] for k in order[:1000]]
    dev = [rows[k] for k in order[1000:1500]]
    train = [rows[k] for k in order[1500:]]

    real = [json.loads(l) for l in (DATA / "real.jsonl").read_text().splitlines()]
    real_pos = [r for r in real if r["props"]]
    empties = [r for r in real if r["props"] == []]
    half = len(empties) // 2
    silver = []  # two of three readers agree: used for training only, never for testing
    for r in real:
        if r["props"] is None:
            sets = [frozenset(map(tuple, v)) for v in r["readings"].values()]
            top = max(set(sets), key=sets.count)
            if sets.count(top) == 2:
                silver.append({**r, "props": sorted(map(list, top))})
    train += empties[:half] + silver

    items = {it["id"]: it for it in json.loads((E8 / "items.json").read_text())}
    sents = json.loads((E8 / "sentences.json").read_text())
    e8 = [{"id": f"{w}/{i}", "text": s, "props": items[i]["props"]} for w, m in sents.items() for i, s in m.items()]
    tests = {"synthetic": test, "real_stated": real_pos, "real_nothing": empties[half:], "exp008": e8}
    # No test sentence may be trained on: the same short sentence is sometimes written for two items.
    key = lambda r: re.sub(r"\W+", " ", r["text"].lower()).strip()
    held = {key(r) for rows_ in tests.values() for r in rows_}
    n_train, n_dev = len(train), len(dev)
    train = [r for r in train if key(r) not in held]
    dev = [r for r in dev if key(r) not in held]
    dropped = {"training rows dropped as copies of a test sentence": n_train - len(train), "development rows dropped likewise": n_dev - len(dev)}
    seen = {canon(p)[:3] for r in train for p in r["props"][:K]}  # only what the loss is given
    for rows_ in tests.values():  # novel: none of the sentence's (source, relation, target) triples occurs in training
        for r in rows_:
            r["novel"] = not any(canon(p)[:3] in seen for p in r["props"])
    count = lambda f: sum(1 for r in train if f(r))
    return train, dev, tests, {"synthetic_train": count(lambda r: r["id"].startswith("y")),
                               "real_train_stating_nothing": count(lambda r: r["id"].startswith("r") and not r["props"]),
                               "real_train_with_propositions": count(lambda r: r["id"].startswith("r") and bool(r["props"])),
                               "development": len(dev), **dropped}


tok = AutoTokenizer.from_pretrained(MODEL)


def encode(rows: list[dict]):
    x = tok([r["text"] for r in rows], padding=True, truncation=True, max_length=72, return_tensors="pt")
    g = {k: torch.zeros(len(rows), K, dtype=torch.long) for k in ("rel", "neg", "s", "t", "sym")}
    g["rel"] += NONE
    for b, r in enumerate(rows):
        for k, p in enumerate(r["props"][:K]):
            s, rr, t, neg = p
            g["rel"][b, k], g["neg"][b, k], g["s"][b, k], g["t"][b, k] = REL.index(rr), int(neg), vi[s], vi[t]
            g["sym"][b, k] = int(not rel[rr]["directed"])
    return {k: v.to(DEV) for k, v in x.items()}, {k: v.to(DEV) for k, v in g.items()}


# ---- model ---------------------------------------------------------------------------
class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = AutoModel.from_pretrained(MODEL)
        self.queries = nn.Parameter(torch.randn(K * 3, 384) * 0.02)  # per slot: relation, source, target
        self.dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(384, 6, 1024, dropout=0.1, batch_first=True), 2)
        self.rel = nn.Linear(384, NONE + 1)
        self.neg = nn.Linear(384, 1)
        self.ids = nn.Linear(384, V)
        self.emb = nn.Linear(384, 384)
        self.bytes = nn.Linear(384, 4 * 256)
        self.xyz = nn.Sequential(nn.Linear(384, 256), nn.GELU(), nn.Linear(256, 4))

    def forward(self, x):
        h = self.enc(**x).last_hidden_state
        q = self.dec(self.queries.expand(len(h), -1, -1), h, memory_key_padding_mask=~x["attention_mask"].bool())
        q = q.view(len(h), K, 3, 384)
        r, c = q[:, :, 0], q[:, :, 1:]  # c: (B, K, 2 roles, 384)
        return {"rel": self.rel(r), "neg": self.neg(r).squeeze(-1), "ids": self.ids(c),
                "emb": F.normalize(self.emb(c), dim=-1), "bytes": self.bytes(c).view(*c.shape[:3], 4, 256), "xyz": torch.tanh(self.xyz(c))}


def concept_loss(o, i: int, role: int, gold: torch.Tensor) -> torch.Tensor:
    """Loss of slot i's concept output for one role against gold concept ids, all four read-outs. (B,)"""
    out = F.cross_entropy(o["ids"][:, i, role], gold, reduction="none")
    out = out + (1 - (o["emb"][:, i, role] * lab_emb[gold]).sum(-1))
    out = out + F.cross_entropy(o["bytes"][:, i, role].reshape(-1, 256), addr_t[gold].reshape(-1), reduction="none").view(-1, 4).mean(1)
    return out + 25 * ((o["xyz"][:, i, role] - coords[gold]) ** 2).mean(-1)


def loss_fn(o, g) -> torch.Tensor:
    cost = {}
    for i in range(K):
        for j in range(K):
            c = F.cross_entropy(o["rel"][:, i], g["rel"][:, j], reduction="none")
            there = (g["rel"][:, j] != NONE).float()
            straight = concept_loss(o, i, 0, g["s"][:, j]) + concept_loss(o, i, 1, g["t"][:, j])
            swapped = concept_loss(o, i, 0, g["t"][:, j]) + concept_loss(o, i, 1, g["s"][:, j])
            concept = torch.where(g["sym"][:, j].bool(), torch.minimum(straight, swapped), straight)  # symmetric: either order
            negation = F.binary_cross_entropy_with_logits(o["neg"][:, i], g["neg"][:, j].float(), reduction="none")
            cost[i, j] = c + there * (concept + negation)
    return torch.minimum(cost[0, 0] + cost[1, 1], cost[0, 1] + cost[1, 0]).mean()  # the slots are a set


@torch.no_grad()
def predict(model, rows: list[dict]) -> dict[str, list[set]]:
    model.eval()
    out = {h: [] for h in HEADS}
    for a in range(0, len(rows), 128):
        x, _ = encode(rows[a:a + 128])
        o = model(x)
        r = o["rel"].argmax(-1).cpu()
        neg = (o["neg"] > 0).cpu()
        pick = {
            "ids": o["ids"].argmax(-1),
            "emb": (o["emb"] @ lab_emb.T).argmax(-1),
            "bytes": torch.cdist(dequant(o["bytes"].argmax(-1)).flatten(0, 2), coords).argmin(-1).view(o["xyz"].shape[:3]),
            "xyz": torch.cdist(o["xyz"].flatten(0, 2), coords).argmin(-1).view(o["xyz"].shape[:3]),
        }
        for h in HEADS:
            c = pick[h].cpu()
            for b in range(len(r)):
                props = set()
                for k in range(K):
                    if r[b, k] != NONE and c[b, k, 0] != c[b, k, 1]:
                        props.add(canon((vocab.labels[c[b, k, 0]], REL[r[b, k]], vocab.labels[c[b, k, 1]], bool(neg[b, k]))))
                out[h].append(props)
    return out


def dequant(q: torch.Tensor) -> torch.Tensor:
    """Address bytes -> coordinates."""
    return q.float() / 255 * 2 - 1  # as nss.project.dequantize


def exact(preds: list[set], rows: list[dict]) -> list[bool]:
    return [p == {canon(x) for x in r["props"]} for p, r in zip(preds, rows)]


def train_one(seed: int, train: list[dict], dev: list[dict]) -> Reader:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Reader().to(DEV)
    params = [{"params": model.enc.parameters(), "lr": 5e-5},
              {"params": [p for n, p in model.named_parameters() if not n.startswith("enc.")], "lr": 5e-4}]
    opt = torch.optim.AdamW(params, weight_decay=0.01)
    steps = EPOCHS * (len(train) // 64 + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[5e-5, 5e-4], total_steps=steps, pct_start=0.1)
    for ep in range(EPOCHS):
        model.train()
        order = rng.permutation(len(train))
        total = 0.0
        for a in range(0, len(order), 64):
            x, g = encode([train[k] for k in order[a:a + 64]])
            loss = loss_fn(model(x), g)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item()
        if ep % 3 == 2 or ep == EPOCHS - 1:
            p = predict(model, dev)
            print(f"seed {seed} epoch {ep + 1} loss {total / (len(order) / 64):.3f} dev " + " ".join(f"{h} {np.mean(exact(p[h], dev)):.3f}" for h in HEADS), flush=True)
    return model


def rule_baseline(rows: list[dict]) -> list[set]:
    spec = importlib.util.spec_from_file_location("exp008", E8 / "run.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    got = m.rule_reader({"x": {r["id"]: r["text"] for r in rows}})["x"]
    return [{canon(p) for p in got[r["id"]] if p[0] != p[2]} for r in rows]


def no_real():
    """One run trained on synthetic sentences only: does training on real 'states nothing' sentences cause the silence on real text?"""
    train, dev, tests, _ = load_sets()
    train = [r for r in train if r["id"].startswith("y")]
    model = train_one(SEEDS[0], train, dev)
    out = {"training_rows": len(train), "seed": SEEDS[0]}
    for name, rows in tests.items():
        p = predict(model, rows)["ids"]
        out[name] = {"exact": round(float(np.mean(exact(p, rows))), 4), "returned nothing": round(float(np.mean([not x for x in p])), 4)}
    (HERE / "ablation_no_real.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def breakdown():
    """How the first seed's saved reader (ids read-out) fails on each test set: silent, partly right, or wrong."""
    _, _, tests, _ = load_sets()
    model = Reader().to(DEV)
    model.load_state_dict(torch.load(HERE.parent.parent / ".cache" / "reader009.pt"))
    out = {}
    for name, rows in tests.items():
        p = predict(model, rows)["ids"]
        gold = [{canon(x) for x in r["props"]} for r in rows]
        n = len(rows)
        out[name] = {"exact": round(sum(a == b for a, b in zip(p, gold)) / n, 4),
                     "returned nothing": round(sum(not a for a in p) / n, 4),
                     "returned something, at least one proposition right": round(sum(bool(a & b) for a, b in zip(p, gold)) / n, 4),
                     "returned something, none right": round(sum(bool(a) and not (a & b) for a, b in zip(p, gold)) / n, 4)}
    (HERE / "breakdown.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    if sys.argv[1:] == ["no-real"]:
        return no_real()
    if sys.argv[1:] == ["breakdown"]:
        return breakdown()
    train, dev, tests, sizes = load_sets()
    print(sizes, {k: len(v) for k, v in tests.items()}, flush=True)
    groups = {
        "synthetic": lambda r: ["all", f'style:{r["style"]}', f'props:{len(r["props"])}', "novel" if r["novel"] else "seen", f'writer:{r["writer"]}'],
        "real_stated": lambda r: ["all", "novel" if r["novel"] else "seen"], "real_nothing": lambda r: ["all"],
        "exp008": lambda r: ["all", f'props:{len(r["props"])}', "novel" if r["novel"] else "seen"],
    }
    runs = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))  # test -> head -> group -> [score per seed]
    examples = {}
    for seed in SEEDS:
        model = train_one(seed, train, dev)
        for name, rows in tests.items():
            p = predict(model, rows)
            for h in HEADS:
                by = defaultdict(list)
                for ok, r in zip(exact(p[h], rows), rows):
                    for gname in groups[name](r):
                        by[gname].append(ok)
                pairs = [{frozenset(x[:1] + x[2:3]) for x in a} == {frozenset((x[0], x[2])) for x in r["props"]} for a, r in zip(p[h], rows)]
                by["concept pairs right, relation ignored"] = pairs
                for gname, v in by.items():
                    runs[name][h][gname].append(float(np.mean(v)))
            if seed == SEEDS[0]:
                examples[name] = [{"text": r["text"], "gold": r["props"], "ids": sorted(map(list, p["ids"][k])), "bytes": sorted(map(list, p["bytes"][k]))}
                                  for k, r in enumerate(rows[:400]) if p["ids"][k] != {canon(x) for x in r["props"]}][:25]
        if seed == SEEDS[0]:
            torch.save({k: v for k, v in model.state_dict().items()}, HERE.parent.parent / ".cache" / "reader009.pt")
        del model
        torch.cuda.empty_cache()

    out = {"training_rows": sizes, "test_rows": {k: len(v) for k, v in tests.items()}, "seeds": len(SEEDS), "epochs": EPOCHS,
           "parameters_millions": 0, "reader": {}, "rule_based": {}}
    for name in tests:
        out["reader"][name] = {h: {g: {"mean": round(float(np.mean(v)), 4), "min": round(min(v), 4), "max": round(max(v), 4)}
                                   for g, v in sorted(runs[name][h].items())} for h in HEADS}
        out["rule_based"][name] = round(float(np.mean(exact(rule_baseline(tests[name]), tests[name]))), 4)
    check = DATA / "synthetic_check.json"
    if check.exists():
        ok = json.loads(check.read_text())["ok"]
        hit = [ok[r["id"]] for r in tests["synthetic"] if r["id"] in ok]
        out["large_model_read_back_on_synthetic_test"] = {"exact": round(float(np.mean(hit)), 4), "n": len(hit)}
    out["parameters_millions"] = round(sum(p.numel() for p in Reader().parameters()) / 1e6, 1)
    out["errors_first_seed_ids_head"] = examples
    (HERE / "results.json").write_text(json.dumps(out, indent=1))
    for name in tests:
        print(name, {h: out["reader"][name][h]["all"]["mean"] for h in HEADS}, "rules", out["rule_based"][name])
    print(json.dumps(out["reader"]["synthetic"]["ids"], indent=0))


if __name__ == "__main__":
    sys.exit(main())
