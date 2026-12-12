import type { Relation, SemanticStructure } from "./types.ts";

/** Number of connected components, ignoring edge direction. */
export function componentCount(s: SemanticStructure): number {
  const root = s.landmarks.map((_, i) => i);
  const find = (v: number): number => (root[v] === v ? v : (root[v] = find(root[v])));
  for (const e of s.connections) root[find(e.source)] = find(e.target);
  return new Set(root.map((_, i) => find(i))).size;
}

/**
 * Shape signature: a label that is equal for any two structures with the same relational
 * form, whatever landmarks they mention. Weisfeiler-Leman colour refinement over typed,
 * directed edges, plus the component count.
 *
 * It is a filter, not a proof. Different signatures mean different forms. Equal signatures
 * mean "probably the same form": colour refinement cannot separate some regular graphs
 * (two triangles from one hexagon would collide without the component count, and other
 * such pairs remain). Confirm a match with a real isomorphism test when it matters.
 * (README 6.2; Experiment 006.)
 */
export function shapeSignature(s: SemanticStructure, relations?: Relation[]): string {
  const n = s.landmarks.length;
  const undirected = new Set((relations ?? []).filter((r) => !r.directed).map((r) => r.code));
  let colour: string[] = new Array(n).fill("o");
  for (let round = 0; round < Math.max(1, n); round++) {
    const next = colour.map((c, i) => {
      const parts: string[] = [];
      for (const e of s.connections) {
        const tag = `${e.relation}${e.negated ? "!" : ""}`;
        const sym = undirected.has(e.relation);
        if (e.source === i) parts.push(`${sym ? "~" : ">"}${tag}:${colour[e.target]}`);
        if (e.target === i) parts.push(`${sym ? "~" : "<"}${tag}:${colour[e.source]}`);
      }
      return `(${c}|${parts.sort().join(",")})`;
    });
    // Compress colours to short names so strings do not grow exponentially.
    const names = new Map([...new Set(next)].sort().map((v, k) => [v, `c${k}`]));
    const compressed = next.map((v) => names.get(v)!);
    const stable = new Set(compressed).size === new Set(colour).size;
    colour = compressed;
    if (stable && round > 0) break;
  }
  // Final label: multiset of edges described by endpoint colours.
  const edges = s.connections.map((e) => {
    const sym = undirected.has(e.relation);
    const ends = [colour[e.source], colour[e.target]];
    if (sym) ends.sort();
    return `${ends[0]}${sym ? "~" : ">"}${e.relation}${e.negated ? "!" : ""}>${ends[1]}`;
  });
  return `${n}/${componentCount(s)}[${[...colour].sort().join(",")}]{${edges.sort().join(",")}}`;
}

/** Same form with the relation types erased: "a chain of three", "a fork", "a cycle". */
export function skeletonSignature(s: SemanticStructure): string {
  return shapeSignature({ ...s, connections: s.connections.map((c) => ({ source: c.source, target: c.target, relation: 0 })) });
}

export function hasCycle(s: SemanticStructure): boolean {
  const out = new Map<number, number[]>();
  for (const e of s.connections) out.set(e.source, [...(out.get(e.source) ?? []), e.target]);
  const state = new Array(s.landmarks.length).fill(0);
  const visit = (v: number): boolean => {
    if (state[v] === 1) return true;
    if (state[v] === 2) return false;
    state[v] = 1;
    for (const w of out.get(v) ?? []) if (visit(w)) return true;
    state[v] = 2;
    return false;
  };
  return s.landmarks.some((_, i) => visit(i));
}

/** Merge two structures, identifying landmarks that share an address. (Operator: Compose.) */
export function compose(a: SemanticStructure, b: SemanticStructure): SemanticStructure {
  const landmarks = a.landmarks.map((l) => [...l] as typeof l);
  const key = (l: ArrayLike<number>) => `${l[0]},${l[1]},${l[2]},${l[3]}`;
  const index = new Map(landmarks.map((l, i) => [key(l), i]));
  const remap = b.landmarks.map((l) => {
    const k = key(l);
    if (!index.has(k)) {
      index.set(k, landmarks.length);
      landmarks.push([...l] as typeof l);
    }
    return index.get(k)!;
  });
  const seen = new Set<string>();
  const connections = [...a.connections, ...b.connections.map((c) => ({ ...c, source: remap[c.source], target: remap[c.target] }))].filter((c) => {
    const k = `${c.source}>${c.relation}${c.negated ? "!" : ""}>${c.target}`;
    return seen.has(k) ? false : (seen.add(k), true);
  });
  return { landmarks, connections };
}
