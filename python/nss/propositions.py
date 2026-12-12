"""Controlled proposition corpus: (source, relation, target, negated) rendered through templates."""
from __future__ import annotations

from .data import load_relations, load_triples

Prop = tuple[str, str, str, bool]


def render(p: Prop, relations: dict[str, dict] | None = None) -> str:
    relations = relations or {r["id"]: r for r in load_relations()}
    s, r, t, neg = p
    return relations[r]["negated" if neg else "template"].format(s=s, t=t)


def minimal_pairs() -> list[dict]:
    """Each asserted triple with its reversal, negation and negated reversal."""
    rel = {r["id"]: r for r in load_relations()}
    out = []
    for s, r, t in load_triples():
        variants = {"original": (s, r, t, False), "negated": (s, r, t, True)}
        if rel[r]["directed"]:
            variants["reversed"] = (t, r, s, False)
            variants["negated_reversed"] = (t, r, s, True)
        out.append({k: {"prop": v, "text": render(v, rel)} for k, v in variants.items()})
    return out
