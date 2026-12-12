import type { Relation, SemanticStructure } from "./types.ts";

/** A relation found in text, with the noun phrases either side still unresolved. */
export interface ParsedClause {
  source: string;
  relation: number;
  target: string;
  negated: boolean;
}

const ARTICLES = /^(the|a|an|some|any|this|that|these|those|its|their)\s+/;
const cleanPhrase = (s: string) => {
  let out = s.trim().replace(/[.,;:!?]+$/g, "").trim();
  while (ARTICLES.test(out)) out = out.replace(ARTICLES, "");
  return out;
};

const escape = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/** Middle of a template: "{s} does not cause {t}" -> "does not cause". */
const middle = (template: string) => template.replace("{s}", "").replace("{t}", "").trim();

interface Pattern {
  re: RegExp;
  relation: number;
  negated: boolean;
  length: number;
}

function patterns(relations: Relation[]): Pattern[] {
  const out: Pattern[] = [];
  for (const r of relations) {
    const add = (phrase: string, negated: boolean) =>
      out.push({ re: new RegExp(`^(.+?)\\s+${escape(phrase)}\\s+(.+)$`), relation: r.code, negated, length: phrase.length });
    for (const p of [middle(r.template), ...r.phrases]) add(p, false);
    add(middle(r.negated), true);
  }
  // Longest phrase first, so "is not used for" wins over "is" + anything shorter.
  return out.sort((a, b) => b.length - a.length);
}

/**
 * Controlled-English reader. Splits on sentence and clause boundaries, then looks for one
 * relation phrase per clause. "X because of Y" and "X due to Y" read as "Y causes X".
 * It does not understand English; it recognises the relation vocabulary. Phrases either
 * side are returned as text for the encoder to locate.
 */
export function parseText(text: string, relations: Relation[]): ParsedClause[] {
  const pats = patterns(relations);
  const causes = relations.find((r) => r.id === "causes");
  const clauses = text
    .toLowerCase()
    .split(/[.;\n]+|\s+and\s+(?=\S+\s+\S)|,\s*/)
    .map((c) => c.trim())
    .filter(Boolean);
  const out: ParsedClause[] = [];
  for (const clause of clauses) {
    // "heat is caused by friction", "heat is not caused by friction": passive, optional copula and negation.
    const passive = causes && clause.match(/^(.+?)\s+(?:(?:is|are|was|were)\s+)?(not\s+)?(?:caused by|due to)\s+(.+)$/);
    if (passive) {
      out.push({ source: cleanPhrase(passive[3]), relation: causes.code, target: cleanPhrase(passive[1]), negated: !!passive[2] });
      continue;
    }
    const because = causes && clause.match(/^(.+?)\s+(?:because of|because)\s+(.+)$/);
    if (because) {
      out.push({ source: cleanPhrase(because[2]), relation: causes.code, target: cleanPhrase(because[1]), negated: false });
      continue;
    }
    for (const p of pats) {
      const m = clause.match(p.re);
      if (m) {
        out.push({ source: cleanPhrase(m[1]), relation: p.relation, target: cleanPhrase(m[2]), negated: p.negated });
        break;
      }
    }
  }
  return out;
}

/** Structure -> English, one sentence per connection. `name` turns a landmark index into a label. */
export function renderStructure(s: SemanticStructure, relations: Relation[], name: (landmark: number) => string): string[] {
  const byCode = new Map(relations.map((r) => [r.code, r]));
  return s.connections.map((c) => {
    const r = byCode.get(c.relation);
    if (!r) return `${name(c.source)} ?${c.relation}? ${name(c.target)}`;
    return (c.negated ? r.negated : r.template).replace("{s}", name(c.source)).replace("{t}", name(c.target));
  });
}
