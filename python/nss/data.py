"""Controlled vocabulary, relations and background lexicon."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from . import CACHE, DATA

DOMAIN_DEPTH = 2  # entity > physical object > [artifact]: the level used as "domain"


@dataclass
class Vocabulary:
    labels: list[str]
    parent: list[int]  # index of parent, -1 for the root
    depth: list[int]

    def __len__(self) -> int:
        return len(self.labels)

    @property
    def index(self) -> dict[str, int]:
        return {label: i for i, label in enumerate(self.labels)}

    def ancestors(self, i: int) -> list[int]:
        out = []
        while self.parent[i] >= 0:
            i = self.parent[i]
            out.append(i)
        return out

    def domain(self, i: int) -> int:
        """Ancestor (or self) at DOMAIN_DEPTH; shallower nodes are their own domain."""
        chain = [i] + self.ancestors(i)
        for j in chain:
            if self.depth[j] == DOMAIN_DEPTH:
                return j
        return i

    def family(self, i: int) -> set[int]:
        """Parent, children and siblings: the concepts one is-a step (or a shared parent) away."""
        p = self.parent[i]
        fam = {j for j in range(len(self)) if self.parent[j] == i}
        if p >= 0:
            fam.add(p)
            fam |= {j for j in range(len(self)) if self.parent[j] == p}
        fam.discard(i)
        return fam


def load_vocabulary() -> Vocabulary:
    labels, parent, depth = [], [], []
    stack: list[int] = []
    for raw in (DATA / "vocabulary" / "concepts.txt").read_text().splitlines():
        if not raw.strip() or raw.startswith("#"):
            continue
        d = (len(raw) - len(raw.lstrip(" "))) // 2
        del stack[d:]
        labels.append(raw.strip())
        parent.append(stack[-1] if stack else -1)
        depth.append(d)
        stack.append(len(labels) - 1)
    assert len(set(labels)) == len(labels), "duplicate labels"
    return Vocabulary(labels, parent, depth)


MAKES = {"causes", "produces"}


def normalize_relation(vocab: Vocabulary, s: str, r: str, t: str) -> str:
    """Settle causes against produces by what the target is (Experiment 008).

    English uses "generates", "creates", "gives off" for both, so the wording cannot separate
    them. The target can: a physical thing that gets made is *produced*; an event, state,
    quantity or anything else abstract is *caused*. Labels outside the vocabulary are left alone.
    """
    if r not in MAKES or t not in vocab.index:
        return r
    i = vocab.index[t]
    chain = {vocab.labels[j] for j in [i, *vocab.ancestors(i)]}
    return "produces" if "physical object" in chain else "causes"


def load_relations() -> list[dict]:
    return json.loads((DATA / "vocabulary" / "relations.json").read_text())["relations"]


def load_triples() -> list[tuple[str, str, str]]:
    out = []
    for line in (DATA / "vocabulary" / "triples.tsv").read_text().splitlines():
        if line and not line.startswith("#"):
            s, r, t = line.split("\t")
            out.append((s, r, t))
    vocab = load_vocabulary()
    bad = [x for x in out if normalize_relation(vocab, *x) != x[1]]
    assert not bad, f"causes/produces must follow the target-type rule: {bad}"
    assert len(set(out)) == len(out), "duplicate triples"
    return out


def load_lexicon(size: int = 20000, exclude: set[str] | None = None) -> list[str]:
    """Background lexicon: the most frequent WordNet lemmas (SemCor counts), 1-2 words.

    Used to train projections and as the open-vocabulary decode target. Anything in
    `exclude` (the controlled vocabulary) is dropped so the vocabulary stays held out.
    """
    cache = CACHE / f"lexicon_{size}.json"
    if cache.exists():
        words = json.loads(cache.read_text())
    else:
        import nltk

        nltk.download("wordnet", quiet=True)
        from nltk.corpus import wordnet as wn

        counts: dict[str, int] = {}
        for syn in wn.all_synsets():
            if syn.pos() not in "nvas":
                continue
            for lemma in syn.lemmas():
                name = lemma.name().replace("_", " ").lower()
                if not name.replace(" ", "").isalpha() or name.count(" ") > 1 or len(name) < 3:
                    continue
                counts[name] = counts.get(name, 0) + lemma.count()
        # Frequency first; the zero-count tail is ordered by hash so it is not alphabetical.
        def order(kv):
            return (-kv[1], hashlib.sha1(kv[0].encode()).hexdigest())

        words = [w for w, _ in sorted(counts.items(), key=order)][:size]
        CACHE.mkdir(exist_ok=True)
        cache.write_text(json.dumps(words))
    exclude = exclude or set()
    return [w for w in words if w not in exclude]
