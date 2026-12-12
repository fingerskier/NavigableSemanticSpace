import type { Coordinate } from "./types.ts";

/** Maps a 384-d sentence embedding to a coordinate in [-1, 1]^4. */
export interface Projector {
  encode(embedding: ArrayLike<number>): Coordinate;
}

export interface LinearSpec {
  kind: "linear";
  mean: number[];
  W: number[][]; // [384][4]
  scale: number[];
}

export interface MlpSpec {
  kind: "mlp";
  layers: { in: number; out: number }[];
  activation: "gelu";
  output: "tanh";
  weights: string;
}

export type ProjectorSpec = LinearSpec | MlpSpec;

export function linearProjector(spec: LinearSpec): Projector {
  return {
    encode(x) {
      const z = [0, 0, 0, 0];
      for (let i = 0; i < spec.mean.length; i++) {
        const v = x[i] - spec.mean[i];
        const row = spec.W[i];
        for (let j = 0; j < 4; j++) z[j] += v * row[j];
      }
      return z.map((v, j) => Math.min(1, Math.max(-1, v / spec.scale[j]))) as Coordinate;
    },
  };
}

// Abramowitz & Stegun 7.1.26; absolute error below 1.5e-7, far under one quantisation step.
function erf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const a = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * a);
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
  return sign * y;
}
const gelu = (x: number) => 0.5 * x * (1 + erf(x / Math.SQRT2));

/** Dense layers stored as float32: weights row-major [out][in], then bias, layer after layer. */
export function mlpProjector(spec: MlpSpec, weights: Float32Array): Projector {
  let offset = 0;
  const layers = spec.layers.map((l) => {
    const w = weights.subarray(offset, offset + l.in * l.out);
    offset += l.in * l.out;
    const b = weights.subarray(offset, offset + l.out);
    offset += l.out;
    return { ...l, w, b };
  });
  if (offset !== weights.length) throw new Error("weight file does not match layer sizes");
  return {
    encode(x) {
      let h = Float32Array.from(x as ArrayLike<number>);
      layers.forEach((l, li) => {
        const next = new Float32Array(l.out);
        for (let o = 0; o < l.out; o++) {
          let s = l.b[o];
          const base = o * l.in;
          for (let i = 0; i < l.in; i++) s += l.w[base + i] * h[i];
          next[o] = li === layers.length - 1 ? Math.tanh(s) : gelu(s);
        }
        h = next;
      });
      return Array.from(h) as Coordinate;
    },
  };
}
