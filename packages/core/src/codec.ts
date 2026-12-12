import type { Address, SemanticConnection, SemanticStructure } from "./types.ts";

/**
 * Binary wire format, version 0.
 *
 *   byte 0        number of landmarks  L (0..255)
 *   byte 1        number of connections C (0..255)
 *   4 x L bytes   landmark addresses, one byte per axis
 *   3 x C bytes   source index, target index, flags
 *                 flags: bit 7 = negated, bits 0..6 = relation code
 *
 * A single "A relation B" proposition is 2 + 8 + 3 = 13 bytes. The receiver needs the
 * space's landmark table and relation table (the shared dictionary) to read it.
 */
export function encodeStructure(s: SemanticStructure): Uint8Array {
  const L = s.landmarks.length;
  const C = s.connections.length;
  if (L > 255 || C > 255) throw new Error("structure too large for wire format v0");
  const byte = (v: number) => Number.isInteger(v) && v >= 0 && v <= 255;
  for (const a of s.landmarks) if (a.length !== 4 || !a.every(byte)) throw new Error("address components must be integers 0..255");
  const out = new Uint8Array(2 + 4 * L + 3 * C);
  out[0] = L;
  out[1] = C;
  s.landmarks.forEach((a, i) => out.set(a, 2 + 4 * i));
  s.connections.forEach((c, i) => {
    if (!Number.isInteger(c.relation) || c.relation < 0 || c.relation > 127) throw new Error("relation code must be an integer 0..127");
    if (![c.source, c.target].every((v) => Number.isInteger(v) && v >= 0 && v < L)) throw new Error("connection refers to a missing landmark");
    out.set([c.source, c.target, (c.negated ? 0x80 : 0) | c.relation], 2 + 4 * L + 3 * i);
  });
  return out;
}

export function decodeStructure(bytes: Uint8Array): SemanticStructure {
  const L = bytes[0];
  const C = bytes[1];
  if (bytes.length !== 2 + 4 * L + 3 * C) throw new Error("truncated or malformed structure");
  const landmarks: Address[] = [];
  for (let i = 0; i < L; i++) landmarks.push(Array.from(bytes.subarray(2 + 4 * i, 6 + 4 * i)) as Address);
  const connections: SemanticConnection[] = [];
  for (let i = 0; i < C; i++) {
    const o = 2 + 4 * L + 3 * i;
    if (bytes[o] >= L || bytes[o + 1] >= L) throw new Error("connection refers to a missing landmark");
    const c: SemanticConnection = { source: bytes[o], target: bytes[o + 1], relation: bytes[o + 2] & 0x7f };
    if (bytes[o + 2] & 0x80) c.negated = true;
    connections.push(c);
  }
  return { landmarks, connections };
}

export function toBase64(bytes: Uint8Array): string {
  let s = "";
  for (const b of bytes) s += String.fromCharCode(b);
  return btoa(s).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

export function fromBase64(text: string): Uint8Array {
  const s = atob(text.replace(/-/g, "+").replace(/_/g, "/"));
  return Uint8Array.from(s, (ch) => ch.charCodeAt(0));
}
