"""Experiment 009, part 1 - build the sentence -> structure corpus.

    uv run python experiments/009-reader/corpus.py synthetic [n]   # structures -> sentences, written by the models
    uv run python experiments/009-reader/corpus.py real [n]        # public-domain sentences, labelled by the models
    uv run python experiments/009-reader/corpus.py check [n]       # a second model reads back a sample of the synthetic set

Model answers are cached in .cache/009 (not committed: thousands of calls), so every command
can be stopped and resumed. What is committed is the corpus itself, in ./data.
"""
import json
import re
import sys
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from nss import CACHE, SEED
from nss.agents import AGENTS, ask
from nss.data import load_relations, load_triples, load_vocabulary, normalize_relation

HERE = Path(__file__).parent
DATA = HERE / "data"
CALLS = CACHE / "009"
BATCH = 25
WORKERS = 6

vocab = load_vocabulary()
relations = load_relations()
rel = {r["id"]: r for r in relations}
REL_IDS = [r["id"] for r in relations]
REL_LINES = "\n".join(
    f'- {r["id"]}: "{r["template"]}"' + ("" if r["directed"] else "  (symmetric)") + (f'  [{r["note"]}]' if r.get("note") else "")
    for r in relations
)

# Project Gutenberg, public domain in the USA: expository science and technology.
BOOKS = {
    28553: "How it Works (Williams)",
    16593: "General Science (Clark)",
    14474: "The Chemical History of a Candle (Faraday)",
    1228: "On the Origin of Species (Darwin)",
    30155: "Relativity (Einstein)",
}
# Labels too general to mark a sentence as being about a concept.
VAGUE = set(
    "entity thing relation part state property process event quantity time space whole one being matter form kind use work "
    "change act action end cause effect order power point line number way body person place group set unit fact".split()
)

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

STYLES = {
    "plain": "a short, direct statement",
    "inverted": "a sentence that mentions the TARGET of the first claim before its source (passive voice, or a reordered clause), without changing which is which",
    "wordy": "a longer sentence of 14 to 25 words, as in a manual or textbook, with some surrounding detail that adds no new claim about the listed concepts",
    "loose": "a conversational sentence that refers to at least one concept by an everyday synonym or a short description instead of its exact name",
}


def canon(p) -> tuple:
    s, r, t, neg = p
    s, t = s.strip().lower(), t.strip().lower()
    r = normalize_relation(vocab, s, r, t)
    if r in rel and not rel[r]["directed"]:
        s, t = sorted((s, t))
    return (s, r, t, bool(neg))


def valid(p) -> bool:
    return p[0] in vocab.index and p[2] in vocab.index and p[1] in rel and p[0] != p[2]


def ids_match(want: list[str]):
    def check(answer: dict) -> str | None:
        got = [it["id"] for it in answer["items"]]
        return None if sorted(got) == sorted(want) else f"ids do not match the request: {got[:3]}"
    return check


def batches(xs: list, n: int = BATCH) -> list[list]:
    return [xs[i:i + n] for i in range(0, len(xs), n)]


def run_jobs(jobs: list[tuple], what: str) -> list[tuple]:
    """jobs: (tag, agent, prompt, schema, cache dir, check). Returns (tag, result) for those that succeeded."""
    done, failed = [], 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(ask, a, prompt, schema, cache, check): tag for tag, a, prompt, schema, cache, check in jobs}
        for n, f in enumerate(as_completed(futures), 1):
            try:
                done.append((futures[f], f.result()))
            except RuntimeError as e:
                failed += 1
                print(f"  failed: {str(e)[:160]}", flush=True)
            if n % 20 == 0 or n == len(futures):
                print(f"{what}: {n}/{len(futures)} calls, {failed} failed", flush=True)
    return done


# ---- synthetic: structure -> sentence ------------------------------------------------
def build_structures(n: int) -> list[dict]:
    rng = np.random.default_rng(SEED + 9)
    triples = load_triples()
    tree = [(vocab.labels[i], "is_a", vocab.labels[p]) for i, p in enumerate(vocab.parent) if p >= 0]
    labels = [l for l in vocab.labels if l != "entity"]

    def prop() -> list:
        if rng.random() < 0.35:  # an asserted triple, sometimes turned round
            pool = triples if rng.random() < 0.8 else tree
            s, r, t = pool[rng.integers(len(pool))]
            if rel[r]["directed"] and rng.random() < 0.3:
                s, t = t, s
        else:  # any two concepts, any relation: mostly false, which is the point
            s, t = rng.choice(labels, 2, replace=False)
            r = REL_IDS[rng.integers(len(REL_IDS))]
        s, t = str(s), str(t)
        return [s, normalize_relation(vocab, s, r, t), t, bool(rng.random() < 0.2)]

    styles = list(STYLES)
    out = []
    for k in range(n):
        first = prop()
        props = [first]
        if rng.random() < 0.3:
            second = prop()
            if rng.random() < 0.6:  # share a concept with the first
                second[0] = first[2] if rng.random() < 0.5 else first[0]
                second[1] = normalize_relation(vocab, second[0], second[1], second[2])
            if second[0] != second[2] and canon(second)[:3] != canon(first)[:3]:
                props.append(second)
        out.append({"id": f"y{k:05d}", "writer": AGENTS[k % len(AGENTS)], "style": styles[int(rng.integers(len(styles)))], "props": props})
    return out


def notation(p) -> str:
    s, r, t, neg = p
    return f"{'NOT ' if neg else ''}({s}) --{r}--> ({t})"


def write_prompt(batch: list[dict]) -> str:
    lines = "\n".join(f'{it["id"]} [{it["style"]}]: ' + " ; ".join(notation(p) for p in it["props"]) for it in batch)
    styles = "\n".join(f"- {k}: {v}" for k, v in STYLES.items())
    return f"""This is a text-only task. Do not use tools or read files.

Each item below is one or two claims written in a notation: (source) --relation--> (target), with NOT in front when the claim is denied. The relations mean:
{REL_LINES}

For each item, write ONE natural English sentence that states exactly the item's claims.
- Each item names a style in square brackets:
{styles}
- Do not copy the quoted relation wording mechanically; vary your phrasing from item to item.
- A reader must still be able to tell which concept is meant and which side of the relation it is on.
- State the claims as given, in the given direction, even when a claim is false or absurd. Do not correct, hedge or comment.
- Add no other claims about these concepts. An item with two claims is still one sentence.

Items:
{lines}

Return every item id with its sentence."""


def read_prompt(batch: list[tuple[str, str]], real: bool) -> str:
    lines = "\n".join(f"{i}: {s}" for i, s in batch)
    scope = (
        "- These sentences come from books. Many state nothing that fits: return an empty list for those. Record a proposition only when the sentence itself clearly states that relation between two listed concepts; do not infer from background knowledge, and do not stretch a relation to fit.\n"
        if real else
        "- Most sentences state one proposition; some state two. Do not add propositions the sentence does not state.\n"
    )
    return f"""This is a text-only task. Do not use tools or read files.

Turn each sentence below into the propositions it states. A proposition is (source, relation, target, negated).
- source and target must each be copied exactly from the concept list below; pick the concept the sentence means.
- relation must be one of the relation ids below. The quoted pattern shows which side is the source ({{s}}) and which the target ({{t}}).
- negated is true when the sentence denies the claim.
- Record what the sentence says, in the direction it says it, even if the claim is false or odd. Do not correct it.
{scope}
Relations:
{REL_LINES}

Concepts:
{", ".join(vocab.labels)}

Sentences:
{lines}

Return every sentence id with its propositions."""


def synthetic(n: int):
    items = build_structures(n)
    jobs = []
    for a in AGENTS:
        for b in batches([it for it in items if it["writer"] == a]):
            jobs.append((None, a, write_prompt(b), WRITE_SCHEMA, CALLS / "write", ids_match([it["id"] for it in b])))
    text = {}
    for _, out in run_jobs(jobs, "write"):
        for it in out["answer"]["items"]:
            text[it["id"]] = re.sub(r"\s+", " ", it["sentence"]).strip()
    # A writer that ran out of quota leaves items unwritten: hand those to the other two in turn.
    left = [it for it in items if not text.get(it["id"])]
    if left:
        stand_ins = [a for a in AGENTS if a not in {it["writer"] for it in left}] or AGENTS
        for k, it in enumerate(left):
            it["writer"], it["stand_in"] = stand_ins[k % len(stand_ins)], True
        jobs = [(None, a, write_prompt(b), WRITE_SCHEMA, CALLS / "write", ids_match([it["id"] for it in b]))
                for a in stand_ins for b in batches([it for it in left if it["writer"] == a])]
        print(f"{len(left)} items unwritten; handing them to {stand_ins}")
        for _, out in run_jobs(jobs, "write again"):
            for it in out["answer"]["items"]:
                text[it["id"]] = re.sub(r"\s+", " ", it["sentence"]).strip()
    rows = [{**it, "text": text[it["id"]]} for it in items if text.get(it["id"])]
    DATA.mkdir(exist_ok=True)
    (DATA / "synthetic.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"synthetic: {len(rows)} of {len(items)} items written", Counter(r["writer"] for r in rows), Counter(r["style"] for r in rows))


def check(n: int):
    """A model other than the writer reads back a sample; how often does the gold structure return?"""
    rows = [json.loads(l) for l in (DATA / "synthetic.jsonl").read_text().splitlines()]
    rng = np.random.default_rng(SEED)
    sample = [rows[k] for k in rng.permutation(len(rows))[:n]]
    jobs = []
    # The reader is never the writer. Gemini is left out as a reader: its quota ran out part-way.
    reader = {"claude": "codex", "codex": "claude", "agy": "claude"}
    for a in ("claude", "codex"):
        mine = [r for r in sample if reader[r["writer"]] == a]
        for b in batches(mine):
            jobs.append((None, a, read_prompt([(r["id"], r["text"]) for r in b], real=False), READ_SCHEMA, CALLS / "check", ids_match([r["id"] for r in b])))
    got = {}
    for _, out in run_jobs(jobs, "check"):
        for it in out["answer"]["items"]:
            got[it["id"]] = {canon((p["source"], p["relation"], p["target"], p["negated"])) for p in it["propositions"]}
    by = defaultdict(lambda: [0, 0])
    wrong, ok_by_id = [], {}
    for r in sample:
        if r["id"] not in got:
            continue
        ok = got[r["id"]] == {canon(p) for p in r["props"]}
        ok_by_id[r["id"]] = ok
        for key in ("all", f'style:{r["style"]}', f'writer:{r["writer"]}', f'props:{len(r["props"])}'):
            by[key][0] += ok
            by[key][1] += 1
        if not ok:
            wrong.append({"id": r["id"], "text": r["text"], "gold": r["props"], "read": sorted(map(list, got[r["id"]]))})
    out = {"read_back": {k: {"exact": round(a / b, 4), "n": b} for k, (a, b) in sorted(by.items())}, "ok": ok_by_id, "wrong": wrong}
    (DATA / "synthetic_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["read_back"], indent=1))


# ---- real: sentence -> structure -----------------------------------------------------
def book_text(book: int) -> str:
    path = CACHE / "gutenberg" / f"{book}.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(f"https://www.gutenberg.org/cache/epub/{book}/pg{book}.txt", headers={"User-Agent": "research-script"})
        path.write_bytes(urllib.request.urlopen(req, timeout=60).read())
    t = path.read_text(errors="ignore")
    a, b = t.find("*** START"), t.find("*** END")
    return t[t.find("\n", a):b]


def candidates() -> list[dict]:
    """Clean sentences that mention at least two specific vocabulary concepts."""
    labs = [l for l in vocab.labels if l not in VAGUE]
    pat = re.compile(r"\b(" + "|".join(sorted(map(re.escape, labs), key=len, reverse=True)) + r")(?:s|es)?\b")
    out, seen = [], set()
    for book in BOOKS:
        for para in re.split(r"\n\s*\n", book_text(book)):
            para = re.sub(r"\s+", " ", para).strip()
            if len(para) < 40 or para.isupper():
                continue
            for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", para):
                n = len(s.split())
                if not (5 <= n <= 28) or not s[0].isupper() or s[-1] not in ".!?" or re.search(r"[\[\]_\"]|Fig\.|FIG\.|\d{3}", s) or s in seen:
                    continue
                seen.add(s)
                found = list(dict.fromkeys(m.group(1) for m in pat.finditer(s.lower())))
                if len(found) >= 2:
                    out.append({"book": book, "text": s})
    rng = np.random.default_rng(SEED)
    return [{"id": f"r{n:05d}", **out[k]} for n, k in enumerate(rng.permutation(len(out)))]


def real(n: int):
    cands = candidates()
    print(f"candidates: {len(cands)} sentences from {len(BOOKS)} books; labelling {min(n, len(cands))}")
    cands = cands[:n]
    jobs = []
    for a in AGENTS:
        for b in batches(cands):
            jobs.append((a, a, read_prompt([(c["id"], c["text"]) for c in b], real=True), READ_SCHEMA, CALLS / "real", ids_match([c["id"] for c in b])))
    got: dict[str, dict[str, frozenset]] = defaultdict(dict)
    for a, out in run_jobs(jobs, "label"):
        for it in out["answer"]["items"]:
            props = [(p["source"].strip().lower(), p["relation"], p["target"].strip().lower(), p["negated"]) for p in it["propositions"]]
            got[it["id"]][a] = frozenset(canon(p) for p in props) if all(valid(p) for p in props) else None
    rows, stats = [], Counter()
    for c in cands:
        g = got.get(c["id"], {})
        if len(g) < len(AGENTS):
            stats["not labelled by all three"] += 1
            continue
        sets = list(g.values())
        stats["labelled"] += 1
        if any(s is None for s in sets):
            stats["a reader used a label outside the vocabulary"] += 1
            continue
        unanimous = len(set(sets)) == 1
        stats["unanimous"] += unanimous
        stats["unanimous and empty"] += unanimous and not sets[0]
        stats["unanimous with propositions"] += unanimous and bool(sets[0])
        stats["two of three agree"] += (not unanimous) and Counter(sets).most_common(1)[0][1] == 2
        rows.append({**c, "props": sorted(map(list, sets[0])) if unanimous else None,
                     "readings": {a: sorted(map(list, s)) for a, s in g.items()}})
    DATA.mkdir(exist_ok=True)
    (DATA / "real.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (DATA / "real_stats.json").write_text(json.dumps({"books": BOOKS, "candidates": len(candidates()), **stats}, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else {"synthetic": 15000, "real": 100000, "check": 1000}[cmd]
    {"synthetic": synthetic, "real": real, "check": check}[cmd](n)
