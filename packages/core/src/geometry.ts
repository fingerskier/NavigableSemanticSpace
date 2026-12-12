import type { Address, Coordinate } from "./types.ts";

const LEVELS = 255;

export function quantize(c: ArrayLike<number>): Address {
  const q = (v: number) => Math.round(((Math.min(1, Math.max(-1, v)) + 1) / 2) * LEVELS);
  return [q(c[0]), q(c[1]), q(c[2]), q(c[3])];
}

export function dequantize(a: ArrayLike<number>): Coordinate {
  const d = (v: number) => (v / LEVELS) * 2 - 1;
  return [d(a[0]), d(a[1]), d(a[2]), d(a[3])];
}

/** Euclidean distance between two addresses, in quantisation steps. */
export function distance(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < 4; i++) s += (a[i] - b[i]) ** 2;
  return Math.sqrt(s);
}

export function toHex(a: ArrayLike<number>): string {
  return Array.from({ length: 4 }, (_, i) => a[i].toString(16).padStart(2, "0")).join("");
}

export function fromHex(hex: string): Address {
  if (!/^[0-9a-f]{8}$/i.test(hex)) throw new Error(`not a 32-bit address: ${hex}`);
  return [0, 2, 4, 6].map((i) => parseInt(hex.slice(i, i + 2), 16)) as Address;
}

/**
 * Reduce resolution: keep the top `bits` of each component and return the centre of
 * the resulting cell. `bits = 8` is the identity. (README section 7.)
 */
export function coarsen(a: ArrayLike<number>, bits: number): Address {
  if (bits >= 8) return [a[0], a[1], a[2], a[3]];
  const drop = 8 - bits;
  const c = (v: number) => ((v >> drop) << drop) + ((1 << drop) >> 1);
  return [c(a[0]), c(a[1]), c(a[2]), c(a[3])];
}

export interface Neighbour {
  index: number;
  distance: number;
}

/**
 * k nearest points to `target` in a flat table of addresses (4 bytes per row).
 * Brute force: the tables here are tens of thousands of rows at most.
 */
export function nearest(table: ArrayLike<number>, target: ArrayLike<number>, k = 1, skip = -1): Neighbour[] {
  const n = table.length / 4;
  const best: Neighbour[] = [];
  for (let i = 0; i < n; i++) {
    if (i === skip) continue;
    let s = 0;
    for (let j = 0; j < 4; j++) s += (table[i * 4 + j] - target[j]) ** 2;
    if (best.length < k || s < best[best.length - 1].distance) {
      let p = best.length;
      while (p > 0 && best[p - 1].distance > s) p--;
      best.splice(p, 0, { index: i, distance: s });
      if (best.length > k) best.pop();
    }
  }
  for (const b of best) b.distance = Math.sqrt(b.distance);
  return best;
}
