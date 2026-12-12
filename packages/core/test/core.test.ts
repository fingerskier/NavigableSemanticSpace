import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  coarsen, compose, decodeStructure, dequantize, encodeStructure, fromBase64, fromHex, hasCycle, linearProjector,
  mlpProjector, nearest, parseText, quantize, renderStructure, shapeSignature, skeletonSignature, toBase64, toHex,
  type Relation, type SemanticStructure,
} from "../src/index.ts";

const data = new URL("../../explorer/public/data/", import.meta.url);
const space = JSON.parse(readFileSync(new URL("space.json", data), "utf8"));
const projectors = JSON.parse(readFileSync(new URL("projectors.json", data), "utf8"));
const fixture = JSON.parse(readFileSync(new URL("./fixture.json", import.meta.url), "utf8"));
const relations: Relation[] = space.relations;
const code = (id: string) => relations.find((r) => r.id === id)!.code;

describe("geometry", () => {
  it("quantises and restores within half a step", () => {
    const c = [-1, -0.3337, 0.5, 1];
    const back = dequantize(quantize(c));
    back.forEach((v, i) => expect(Math.abs(v - c[i])).toBeLessThanOrEqual(1 / 255));
    expect(quantize([-5, 5, 0, 0])).toEqual([0, 255, 128, 0].map((v, i) => (i === 3 ? 128 : v)));
  });
  it("hex addresses round-trip", () => {
    expect(fromHex(toHex([0, 15, 128, 255]))).toEqual([0, 15, 128, 255]);
    expect(() => fromHex("xyz")).toThrow();
  });
  it("coarsen keeps the cell and is the identity at 8 bits", () => {
    expect(coarsen([201, 7, 64, 255], 8)).toEqual([201, 7, 64, 255]);
    expect(coarsen([201, 7, 64, 255], 2)).toEqual([224, 32, 96, 224]);
  });
  it("finds nearest rows in order", () => {
    const table = Uint8Array.from([0, 0, 0, 0, 10, 0, 0, 0, 3, 4, 0, 0]);
    expect(nearest(table, [0, 0, 0, 0], 3).map((n) => [n.index, n.distance])).toEqual([[0, 0], [2, 5], [1, 10]]);
    expect(nearest(table, [0, 0, 0, 0], 1, 0)[0].index).toBe(2);
  });
});

describe("codec", () => {
  const s: SemanticStructure = {
    landmarks: [[1, 2, 3, 4], [250, 251, 252, 253], [9, 9, 9, 9]],
    connections: [{ source: 0, target: 1, relation: 2 }, { source: 2, target: 0, relation: 11, negated: true }],
  };
  it("a single proposition is 13 bytes", () => {
    expect(encodeStructure({ landmarks: s.landmarks.slice(0, 2), connections: s.connections.slice(0, 1) }).length).toBe(13);
  });
  it("round-trips, also through base64", () => {
    expect(decodeStructure(encodeStructure(s))).toEqual(s);
    expect(decodeStructure(fromBase64(toBase64(encodeStructure(s))))).toEqual(s);
  });
  it("rejects malformed input", () => {
    expect(() => decodeStructure(Uint8Array.from([2, 1, 0, 0, 0, 0]))).toThrow();
    expect(() => decodeStructure(Uint8Array.from([1, 1, 0, 0, 0, 0, 0, 5, 2]))).toThrow();
    expect(() => encodeStructure({ landmarks: [[0, 0, 0, 0]], connections: [{ source: 0, target: 3, relation: 1 }] })).toThrow();
    const two = [[0, 0, 0, 0], [1, 1, 1, 1]] as any;
    for (const relation of [-1, 128, 1.5, NaN]) expect(() => encodeStructure({ landmarks: two, connections: [{ source: 0, target: 1, relation }] })).toThrow();
    expect(() => encodeStructure({ landmarks: two, connections: [{ source: -1, target: 1, relation: 1 }] })).toThrow();
    expect(() => encodeStructure({ landmarks: [[0, 0, 0, 256]], connections: [] })).toThrow();
    expect(() => encodeStructure({ landmarks: [[0, 0, 0.5, 1]], connections: [] })).toThrow();
  });
});

describe("topology", () => {
  const A = [1, 1, 1, 1] as const, B = [2, 2, 2, 2] as const, C = [3, 3, 3, 3] as const, D = [4, 4, 4, 4] as const;
  const chain = (x: any, y: any, z: any, rel: number): SemanticStructure => ({
    landmarks: [x, y, z],
    connections: [{ source: 0, target: 1, relation: rel }, { source: 1, target: 2, relation: rel }],
  });
  it("direction changes the shape; vocabulary does not", () => {
    const ab: SemanticStructure = { landmarks: [[...A], [...B]], connections: [{ source: 0, target: 1, relation: 2 }] };
    const ba: SemanticStructure = { landmarks: [[...A], [...B]], connections: [{ source: 1, target: 0, relation: 2 }] };
    expect(shapeSignature(ab)).toBe(shapeSignature(ba)); // same form: one thing causes another
    expect(shapeSignature(chain(A, B, C, 2))).toBe(shapeSignature(chain(D, C, A, 2)));
    const fork: SemanticStructure = { landmarks: [[...A], [...B], [...C]], connections: [{ source: 0, target: 1, relation: 2 }, { source: 0, target: 2, relation: 2 }] };
    expect(shapeSignature(chain(A, B, C, 2))).not.toBe(shapeSignature(fork));
  });
  it("relation type matters to shape but not to skeleton", () => {
    expect(shapeSignature(chain(A, B, C, 2))).not.toBe(shapeSignature(chain(A, B, C, 3)));
    expect(skeletonSignature(chain(A, B, C, 2))).toBe(skeletonSignature(chain(A, B, C, 3)));
  });
  it("is independent of landmark order", () => {
    const s1 = chain(A, B, C, 2);
    const s2: SemanticStructure = { landmarks: [[...C], [...A], [...B]], connections: [{ source: 2, target: 0, relation: 2 }, { source: 1, target: 2, relation: 2 }] };
    expect(shapeSignature(s1)).toBe(shapeSignature(s2));
  });
  it("separates one four-cycle from two two-cycles", () => {
    const e = (source: number, target: number) => ({ source, target, relation: 2 });
    const pts = [[...A], [...B], [...C], [...D]] as any;
    const ring: SemanticStructure = { landmarks: pts, connections: [e(0, 1), e(1, 2), e(2, 3), e(3, 0)] };
    const pairs: SemanticStructure = { landmarks: pts, connections: [e(0, 1), e(1, 0), e(2, 3), e(3, 2)] };
    expect(shapeSignature(ring)).not.toBe(shapeSignature(pairs));
  });
  it("detects cycles", () => {
    expect(hasCycle(chain(A, B, C, 2))).toBe(false);
    const loop = chain(A, B, C, 2);
    loop.connections.push({ source: 2, target: 0, relation: 2 });
    expect(hasCycle(loop)).toBe(true);
  });
  it("compose merges shared landmarks and drops duplicate connections", () => {
    const ab: SemanticStructure = { landmarks: [[...A], [...B]], connections: [{ source: 0, target: 1, relation: 2 }] };
    const bc: SemanticStructure = { landmarks: [[...B], [...C]], connections: [{ source: 0, target: 1, relation: 2 }] };
    const both = compose(ab, bc);
    expect(both.landmarks.length).toBe(3);
    expect(shapeSignature(both)).toBe(shapeSignature(chain(A, B, C, 2)));
    expect(compose(ab, ab)).toEqual(ab);
  });
});

describe("language", () => {
  it("reads controlled English", () => {
    expect(parseText("Friction causes heat.", relations)).toEqual([{ source: "friction", relation: code("causes"), target: "heat", negated: false }]);
    expect(parseText("the vaccine does not prevent infection", relations)).toEqual([{ source: "vaccine", relation: code("prevents"), target: "infection", negated: true }]);
    expect(parseText("A hammer is used for building construction", relations)[0]).toMatchObject({ source: "hammer", relation: code("used_for") });
  });
  it("reads 'because of' as reversed causation", () => {
    expect(parseText("The motor is overheating because of friction.", relations)).toEqual([
      { source: "friction", relation: code("causes"), target: "motor is overheating", negated: false },
    ]);
  });
  it("reads passive causation, with and without negation", () => {
    expect(parseText("heat is caused by friction", relations)).toEqual([{ source: "friction", relation: code("causes"), target: "heat", negated: false }]);
    expect(parseText("Heat is not caused by friction.", relations)).toEqual([{ source: "friction", relation: code("causes"), target: "heat", negated: true }]);
    expect(parseText("failure due to wear", relations)[0]).toMatchObject({ source: "wear", target: "failure", negated: false });
  });
  it("splits several clauses", () => {
    const out = parseText("friction causes heat; heat causes expansion and lubrication prevents friction", relations);
    expect(out.map((c) => `${c.source}>${c.relation}>${c.target}`)).toEqual([
      `friction>${code("causes")}>heat`, `heat>${code("causes")}>expansion`, `lubrication>${code("prevents")}>friction`,
    ]);
  });
  it("renders structures back to sentences", () => {
    const s: SemanticStructure = { landmarks: [[0, 0, 0, 0], [1, 1, 1, 1]], connections: [{ source: 0, target: 1, relation: code("causes") }, { source: 1, target: 0, relation: code("prevents"), negated: true }] };
    expect(renderStructure(s, relations, (i) => ["friction", "heat"][i])).toEqual(["friction causes heat", "heat does not prevent friction"]);
  });
});

describe("projectors match the Python lab", () => {
  const buf = readFileSync(new URL("encoder.neural.bin", data));
  const weights = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
  for (const id of Object.keys(projectors)) {
    it(id, () => {
      const p = projectors[id].kind === "mlp" ? mlpProjector(projectors[id], weights) : linearProjector(projectors[id]);
      fixture.embeddings.forEach((e: number[], i: number) => {
        const got = quantize(p.encode(e));
        got.forEach((v, j) => expect(Math.abs(v - fixture.coords[id][i][j])).toBeLessThanOrEqual(1));
      });
    });
  }
});
