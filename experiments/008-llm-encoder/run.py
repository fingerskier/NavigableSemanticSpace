"""Experiment 008 - large models as the text <-> structure encoder, measured as a round trip.

A writer model is given a known structure (one or two propositions over the controlled
vocabulary) and writes one natural English sentence. A reader model is given only that
sentence, the vocabulary and the relation list, and returns a structure. Every writer-reader
pair is scored against the structure the writer started from. The rule-based reader from
@nss/core is scored on the same sentences as a baseline.

The models are the locally installed agent CLIs (claude, codex, agy), called headlessly on
their own logins; see python/nss/agents.py. Their answers are cached in ./cache, so

    uv run python experiments/008-llm-encoder/run.py

rescoring from the cache makes no model calls. Delete ./cache to run the models again.
"""
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from nss import ROOT, SEED
from nss.agents import AGENTS, ask
from nss.data import load_triples, load_vocabulary, normalize_relation
from nss.embed import embed

HERE = Path(__file__).parent
CACHE = HERE / "cache"
BATCH = 20
PER_RELATION = 12
N_DOUBLE = 40

vocab = load_vocabulary()
# The relation set as it was when the models ran. The shared set has since changed (see README).
relations = json.loads((HERE / "relations.snapshot.json").read_text())["relations"]
rel = {r["id"]: r for r in relations}
labels = set(vocab.labels)


# ---- gold items ----------------------------------------------------------------------
def build_items() -> list[dict]:
    rng = np.random.default_rng(SEED)
    triples = load_triples()
    by_rel: dict[str, list] = defaultdict(list)
    for t in triples:
        by_rel[t[1]].append(t)
    # is_a comes from the tree, not from triples.tsv.
    by_rel["is_a"] = [(vocab.labels[i], "is_a", vocab.labels[p]) for i, p in enumerate(vocab.parent) if p >= 0]
    items = []
    for r in relations:
        pool = by_rel[r["id"]]
        for n, k in enumerate(rng.permutation(len(pool))[:PER_RELATION]):
            s, _, t = pool[k]
            kind = ["original", "negated", "reversed", "original"][n % 4]
            if kind == "reversed" and not r["directed"]:
                kind = "original"
            if kind == "reversed":
                s, t = t, s
            items.append({"kind": kind, "props": [[s, r["id"], t, kind == "negated"]]})
    # Two propositions that share a landmark: a r1 b, b r2 c.
    starts: dict[str, list] = defaultdict(list)
    for t in triples:
        starts[t[0]].append(t)
    chains = [(p, q) for p in triples for q in starts[p[2]] if q[2] != p[0]]
    for n, k in enumerate(rng.permutation(len(chains))[:N_DOUBLE]):
        p, q = chains[k]
        neg = n % 4 == 3
        items.append({"kind": "double_negated" if neg else "double", "props": [[*p, False], [*q, neg]]})
    order = rng.permutation(len(items))  # so a batch is not all one relation
    return [{"id": f"s{n:03d}", **items[k]} for n, k in enumerate(order)]


# ---- prompts -------------------------------------------------------------------------
REL_LINES = "\n".join(f'- {r["id"]}: "{r["template"]}"' + ("" if r["directed"] else "  (symmetric)") for r in relations)

WRITE_SCHEMA = {
    "type": "object",
    "properties": {"items": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "string"}, "sentence": {"type": "string"}},
        "required": ["id", "sentence"], "additionalProperties": False}}},
    "required": ["items"], "additionalProperties": False,
}
READ_SCHEMA = {
    "type": "object",
    "properties": {"items": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "string"}, "propositions": {"type": "array", "items": {
            "type": "object",
            "properties": {"source": {"type": "string"}, "relation": {"type": "string"},
                           "target": {"type": "string"}, "negated": {"type": "boolean"}},
            "required": ["source", "relation", "target", "negated"], "additionalProperties": False}}},
        "required": ["id", "propositions"], "additionalProperties": False}}},
    "required": ["items"], "additionalProperties": False,
}


def notation(p) -> str:
    s, r, t, neg = p
    return f"{'NOT ' if neg else ''}({s}) --{r}--> ({t})"


def write_prompt(batch: list[dict]) -> str:
    lines = "\n".join(f'{it["id"]}: ' + " ; ".join(notation(p) for p in it["props"]) for it in batch)
    return f"""This is a text-only task. Do not use tools or read files.

Each item below is one or two claims written in a notation: (source) --relation--> (target), with NOT in front when the claim is denied. The relations mean:
{REL_LINES}

For each item, write ONE natural English sentence that states exactly the item's claims, the way a person would put it in a note, a manual or a conversation.
- Do not copy the quoted relation wording mechanically; phrase it as you naturally would.
- Refer to each concept naturally: inflect it, add articles, or use an everyday synonym if that reads better, as long as a reader could still tell which concept is meant.
- State the claims as given, in the given direction, even when a claim is false or odd. Do not correct, hedge or comment.
- Add no other claims. An item with two claims is still one sentence.

Items:
{lines}

Return every item id with its sentence."""


def read_prompt(batch: list[tuple[str, str]]) -> str:
    lines = "\n".join(f"{i}: {s}" for i, s in batch)
    return f"""This is a text-only task. Do not use tools or read files.

Turn each sentence below into the propositions it states. A proposition is (source, relation, target, negated).
- source and target must each be copied exactly from the concept list below; pick the concept the sentence means.
- relation must be one of the relation ids below. The quoted pattern shows which side is the source ({{s}}) and which the target ({{t}}).
- negated is true when the sentence denies the claim.
- Record what the sentence says, in the direction it says it, even if the claim is false or odd. Do not correct it.
- Most sentences state one proposition; some state two. Do not add propositions the sentence does not state.

Relations:
{REL_LINES}

Concepts:
{", ".join(vocab.labels)}

Sentences:
{lines}

Return every sentence id with its propositions."""


def ids_match(want: list[str]):
    def check(answer: dict) -> str | None:
        got = [it["id"] for it in answer["items"]]
        return None if sorted(got) == sorted(want) else f"ids do not match the request: {got[:3]}"
    return check


def batches(xs: list) -> list[list]:
    return [xs[i:i + BATCH] for i in range(0, len(xs), BATCH)]


# ---- model calls ---------------------------------------------------------------------
def run_models(items: list[dict]):
    models: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = [(a, pool.submit(ask, a, write_prompt(b), WRITE_SCHEMA, CACHE / "write", ids_match([it["id"] for it in b]))) for a in AGENTS for b in batches(items)]
        sentences: dict[str, dict[str, str]] = {a: {} for a in AGENTS}
        for a, job in jobs:
            out = job.result()
            models[a] = out["model"]
            for it in out["answer"]["items"]:
                sentences[a][it["id"]] = it["sentence"].strip()
        for a in AGENTS:
            missing = [it["id"] for it in items if it["id"] not in sentences[a]]
            assert not missing, f"{a} wrote no sentence for {missing}"
        print("sentences written", flush=True)

        jobs = []
        for reader in AGENTS:
            for writer in AGENTS:
                for b in batches([(it["id"], sentences[writer][it["id"]]) for it in items]):
                    jobs.append((reader, writer, pool.submit(ask, reader, read_prompt(b), READ_SCHEMA, CACHE / "read", ids_match([i for i, _ in b]))))
        readings: dict[str, dict[str, dict[str, list]]] = {r: {w: {} for w in AGENTS} for r in AGENTS}
        for n, (reader, writer, job) in enumerate(jobs):
            out = job.result()
            assert out["model"] == models[reader], f"{reader} read with {out['model']} but wrote with {models[reader]}"
            for it in out["answer"]["items"]:
                readings[reader][writer][it["id"]] = [[p["source"], p["relation"], p["target"], p["negated"]] for p in it["propositions"]]
            if n % 9 == 8:
                print(f"read {n + 1}/{len(jobs)} batches", flush=True)
    return models, sentences, readings


# ---- rule-based baseline -------------------------------------------------------------
def rule_reader(sentences: dict[str, dict[str, str]]) -> dict[str, dict[str, list]]:
    """@nss/core parseText, then each phrase snapped to the nearest vocabulary label in MiniLM space."""
    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(tmp) / "core.mjs"
        subprocess.run(["npx", "esbuild", "packages/core/src/index.ts", "--bundle", "--format=esm", f"--outfile={bundle}", "--log-level=error"], cwd=ROOT, check=True)
        script = (
            f'import {{ parseText }} from "{bundle}";'
            'import fs from "node:fs";'
            'const { relations, sentences } = JSON.parse(fs.readFileSync(0, "utf8"));'
            "const out = {};"
            "for (const [w, m] of Object.entries(sentences)) { out[w] = {}; for (const [id, s] of Object.entries(m)) out[w][id] = parseText(s, relations); }"
            "console.log(JSON.stringify(out));"
        )
        runner = Path(tmp) / "run.mjs"
        runner.write_text(script)
        p = subprocess.run(["node", str(runner)], input=json.dumps({"relations": relations, "sentences": sentences}), capture_output=True, text=True, check=True)
    parsed = json.loads(p.stdout)
    code_to_id = {r["code"]: r["id"] for r in relations}
    phrases = sorted({c[k] for m in parsed.values() for cs in m.values() for c in cs for k in ("source", "target")})
    lab = embed(vocab.labels, "vocab")
    near = dict(zip(phrases, (vocab.labels[i] for i in (embed(phrases, "rule008") @ lab.T).argmax(1)))) if phrases else {}
    return {w: {i: [[near[c["source"]], code_to_id[c["relation"]], near[c["target"]], c["negated"]] for c in cs] for i, cs in m.items()} for w, m in parsed.items()}


# ---- scoring -------------------------------------------------------------------------
def canon(p) -> tuple:
    s, r, t, neg = p
    s, t = s.strip().lower(), t.strip().lower()
    if r in rel and not rel[r]["directed"]:
        s, t = sorted((s, t))
    return (s, r, t, bool(neg))


def classify(gold: list[tuple], preds: list[tuple]) -> list[tuple[list[str], tuple | None]]:
    """For each gold proposition: (what went wrong, the prediction it was compared with).

    Gold and predictions are paired one to one: exact matches first, then each remaining gold
    with the closest remaining prediction. A gold with no prediction left is "missing".
    """
    left = list(preds)
    out: list = [None] * len(gold)
    for k, g in enumerate(gold):
        if g in left:
            left.remove(g)
            out[k] = ([], g)
    for k, (gs, gr, gt, gn) in enumerate(gold):
        if out[k] is not None:
            continue
        if not left:
            out[k] = (["missing"], None)
            continue
        best = max(left, key=lambda p: ({p[0], p[2]} == {gs, gt}) * 4 + (p[0] == gs) + (p[2] == gt) + (p[1] == gr) + (p[3] == gn))
        left.remove(best)
        ps, pr, pt, pn = best
        why = []
        if {ps, pt} != {gs, gt}:
            why.append("concept")
        elif (ps, pt) != (gs, gt):
            why.append("direction")
        if pr != gr:
            why.append("relation")
        if pn != gn:
            why.append("negation")
        out[k] = (why, best)
    return out


def score(items: list[dict], reading: dict[str, list]) -> dict:
    exact = Counter()
    total = Counter()
    errors = Counter()
    by_relation = defaultdict(lambda: [0, 0])
    confusions = Counter()
    n_props = invalid = extra = 0
    for it in items:
        gold = [canon(p) for p in it["props"]]
        raw = reading.get(it["id"], [])
        invalid += sum(p[0].strip().lower() not in labels or p[2].strip().lower() not in labels or p[1] not in rel for p in raw)
        preds = [canon(p) for p in raw]
        ok = set(gold) == set(preds)
        group = "double" if len(gold) == 2 else it["kind"]
        for g in ("all", group):
            total[g] += 1
            exact[g] += ok
        extra += len(preds) > len(gold)
        for g, (why, got) in zip(gold, classify(gold, preds)):
            n_props += 1
            by_relation[g[1]][0] += not why
            by_relation[g[1]][1] += 1
            for w in why:
                errors[w] += 1
            if "relation" in why and "concept" not in why:
                confusions[f"{g[1]} -> {got[1]}"] += 1
    return {
        "exact": {g: round(exact[g] / total[g], 4) for g in total},
        "n": dict(total),
        "proposition_exact": round(sum(a for a, _ in by_relation.values()) / n_props, 4),
        "errors_per_100_propositions": {k: round(100 * v / n_props, 2) for k, v in sorted(errors.items())},
        "by_relation": {r: round(a / b, 4) for r, (a, b) in sorted(by_relation.items())},
        "relation_confusions": dict(confusions.most_common(8)),
        "invalid_propositions": invalid,
        "items_with_extra_propositions": extra,
    }


def main():
    # The gold items are frozen with the cached answers; they are rebuilt only for a fresh run.
    if (HERE / "items.json").exists():
        items = json.loads((HERE / "items.json").read_text())
    else:
        items = build_items()
        (HERE / "items.json").write_text(json.dumps(items, indent=1))
    models, sentences, readings = run_models(items)
    readings["rules"] = rule_reader(sentences)
    (HERE / "sentences.json").write_text(json.dumps(sentences, indent=1))
    (HERE / "readings.json").write_text(json.dumps(readings))

    readers = [*AGENTS, "rules"]
    pair = {r: {w: score(items, readings[r][w]) for w in AGENTS} for r in readers}
    pooled = {r: score([{**it, "id": f"{w}/{it['id']}"} for w in AGENTS for it in items],
                       {f"{w}/{i}": v for w in AGENTS for i, v in readings[r][w].items()}) for r in readers}
    # Majority vote of the three model readers, per sentence.
    vote = {}
    for w in AGENTS:
        vote[w] = {}
        for it in items:
            sets = [frozenset(canon(p) for p in readings[r][w].get(it["id"], [])) for r in AGENTS]
            top, n = Counter(sets).most_common(1)[0]
            vote[w][it["id"]] = [list(p) for p in top] if n >= 2 else []
    pooled["vote"] = score([{**it, "id": f"{w}/{it['id']}"} for w in AGENTS for it in items],
                           {f"{w}/{i}": v for w in AGENTS for i, v in vote[w].items()})
    agree = np.mean([len({frozenset(canon(p) for p in readings[r][w].get(it["id"], [])) for r in AGENTS}) == 1 for w in AGENTS for it in items])

    # The same readings, with causes/produces settled by the target-type rule on both sides.
    def ruled(props):
        return [[p[0], normalize_relation(vocab, p[0].strip().lower(), p[1], p[2].strip().lower()), p[2], p[3]] for p in props]

    with_rule = {r: score([{**it, "id": f"{w}/{it['id']}", "props": ruled(it["props"])} for w in AGENTS for it in items],
                          {f"{w}/{i}": ruled(v) for w in AGENTS for i, v in readings[r][w].items()})["exact"] for r in readers}

    words = {w: round(float(np.mean([len(s.split()) for s in sentences[w].values()])), 2) for w in AGENTS}
    nbytes = {w: round(float(np.mean([len(s.encode()) for s in sentences[w].values()])), 2) for w in AGENTS}
    def names_all(sentence: str, it: dict, whole: bool) -> bool:
        text = sentence.lower()
        return all(re.search(rf"\b{re.escape(c)}\b", text) if whole else c in text for p in it["props"] for c in (p[0], p[2]))

    coverage = {w: {k: round(float(np.mean([names_all(sentences[w][it["id"]], it, whole) for it in items])), 4)
                    for k, whole in (("whole_word", True), ("substring", False))} for w in AGENTS}
    out = {
        "models": models,
        "sentences_naming_every_concept_label": coverage,
        "items": {"total": len(items), "by_kind": dict(Counter(it["kind"] for it in items)), "propositions": sum(len(it["props"]) for it in items)},
        "sentence_mean_words": words,
        "sentence_mean_bytes": nbytes,
        "exact_by_reader_then_writer": {r: {w: pair[r][w]["exact"]["all"] for w in AGENTS} for r in readers},
        "pooled_by_reader": pooled,
        "exact_with_target_type_rule": with_rule,
        "all_three_readers_agree": round(float(agree), 4),
        "pairs": pair,
    }
    (HERE / "results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("models", "items", "sentence_mean_words", "exact_by_reader_then_writer", "all_three_readers_agree")}, indent=1))
    for r in pooled:
        p = pooled[r]
        print(r, p["exact"], p["errors_per_100_propositions"], p["relation_confusions"])


if __name__ == "__main__":
    sys.exit(main())
